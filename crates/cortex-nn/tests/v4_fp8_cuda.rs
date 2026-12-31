//! Wave 45A hardware verification & A/B benchmark suite for Blackwell `sm_120a`
//! `V4Fp8PreparedInfer` (`Rowwise` & `MxBlock32`).
//!
//! All GPU tests are `#[ignore]` and intended for live RTX 5070 Ti (`sm_120`) execution.

#![cfg(feature = "gpu-cuda")]

use std::time::Instant;

use burn_core::module::Param;
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Int, Tensor, TensorData, bf16};
use burn_cuda::{Cuda, CudaDevice};
use burn_nn::{Linear, LinearConfig};
use cortex_env::SplitMix64;
use cortex_nn::v4_fp8_cuda::_bench_hooks;
use cortex_nn::{
    PairBiasSpec, V4Config, V4Fp8Mode, V4Model, hl_gauss_expectation, read_cbin_v4_header,
};
use cubecl::{e4m3, ue8m0};

type CudaBf16 = Cuda<bf16, i32>;
type CudaF32 = Cuda<f32, i32>;

// ---------------------------------------------------------------------------
// Deterministic CPU Reference Helpers
// ---------------------------------------------------------------------------

fn sample_normal_f32(rng: &mut SplitMix64, len: usize, std: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = rng.next_f32().clamp(1e-7, 1.0 - 1e-7);
        let u2 = rng.next_f32();
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = core::f32::consts::TAU * u2;
        out.push(r * theta.cos() * std);
        if out.len() < len {
            out.push(r * theta.sin() * std);
        }
    }
    out
}

#[inline]
fn ue8m0_to_f32(s: ue8m0) -> f32 {
    let bits = s.to_bits();
    if bits == 255 {
        f32::NAN
    } else if bits == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((bits as u32) << 23)
    }
}

#[inline]
fn f32_to_ue8m0_ceil(scale: f32) -> ue8m0 {
    if !scale.is_finite() {
        return ue8m0::from_bits(0xff);
    }
    let clamped = scale.max(1e-12_f32);
    let u = clamped.to_bits();
    let exp = ((u >> 23) & 0xff) as i32;
    let mant = u & 0x007f_ffff;
    let ceil_exp = if mant != 0 { exp + 1 } else { exp };
    if ceil_exp >= 255 {
        ue8m0::from_bits(0xff)
    } else {
        ue8m0::from_bits(ceil_exp.max(1) as u8)
    }
}

fn quant_rowwise_cpu_from_bf16(src: &[bf16], rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q = Vec::with_capacity(rows * k);
    let mut scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &src[r * k..(r + 1) * k];
        let mut any_nf = false;
        let mut amax = 0.0_f32;
        for &bv in row {
            let v = bv.to_f32();
            if !v.is_finite() {
                any_nf = true;
            } else {
                amax = amax.max(v.abs());
            }
        }
        if any_nf {
            scales.push(f32::NAN);
            q.extend(core::iter::repeat_n(e4m3::from_f32(f32::NAN).to_bits(), k));
        } else {
            let scale = (amax * (1.0_f32 / 448.0_f32)).max(1e-12_f32);
            let inv = 1.0_f32 / scale;
            scales.push(scale);
            for &bv in row {
                let v = bv.to_f32();
                q.push(e4m3::from_f32((v * inv).clamp(-448.0, 448.0)).to_bits());
            }
        }
    }
    (q, scales)
}

fn quant_mxfp8_cpu_from_bf16(src: &[bf16], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(k % 32, 0);
    let k_blocks = k / 32;
    let mut q = Vec::with_capacity(rows * k);
    let mut scales = Vec::with_capacity(rows * k_blocks);
    for r in 0..rows {
        for kb in 0..k_blocks {
            let blk = &src[r * k + kb * 32..r * k + (kb + 1) * 32];
            let mut any_nf = false;
            let mut amax = 0.0_f32;
            for &bv in blk {
                let v = bv.to_f32();
                if !v.is_finite() {
                    any_nf = true;
                } else {
                    amax = amax.max(v.abs());
                }
            }
            if any_nf {
                scales.push(0xff);
                q.extend(core::iter::repeat_n(e4m3::from_f32(f32::NAN).to_bits(), 32));
            } else {
                let s = f32_to_ue8m0_ceil((amax * (1.0_f32 / 448.0_f32)).max(1e-12_f32));
                let inv = 1.0_f32 / ue8m0_to_f32(s);
                scales.push(s.to_bits());
                for &bv in blk {
                    let v = bv.to_f32();
                    q.push(e4m3::from_f32((v * inv).clamp(-448.0, 448.0)).to_bits());
                }
            }
        }
    }
    (q, scales)
}

fn make_bf16_linear(w_ko: &[bf16], k: usize, o: usize, device: &CudaDevice) -> Linear<CudaBf16> {
    let mut lin = LinearConfig::new(k, o).with_bias(false).init(device);
    let t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(w_ko.to_vec(), [k, o]), device);
    lin.weight = Param::initialized(lin.weight.id, t);
    lin
}

fn cosine_and_mae(reference: &[f32], actual: &[f32]) -> (f64, f32, f32) {
    assert_eq!(reference.len(), actual.len());
    let mut dot = 0.0_f64;
    let mut nr = 0.0_f64;
    let mut na = 0.0_f64;
    let mut sum_abs = 0.0_f64;
    let mut max_abs = 0.0_f32;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        assert!(r.is_finite(), "non-finite reference {r} vs actual {a}");
        assert!(a.is_finite(), "non-finite output {a} vs ref {r}");
        let d = (r - a).abs();
        max_abs = max_abs.max(d);
        sum_abs += f64::from(d);
        let rf = f64::from(r);
        let af = f64::from(a);
        dot += rf * af;
        nr += rf * rf;
        na += af * af;
    }
    let cos = if nr > 0.0 && na > 0.0 {
        dot / (nr.sqrt() * na.sqrt())
    } else {
        1.0
    };
    (cos, (sum_abs / reference.len() as f64) as f32, max_abs)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn med_p95_us(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    let med = if samples.len().is_multiple_of(2) {
        0.5 * (samples[mid - 1] + samples[mid])
    } else {
        samples[mid]
    };
    (med, percentile(samples, 0.95))
}

/// Builds a realistic trained-scale `V4Model<CudaBf16>` (Xavier trunk/heads + non-zero FiLM,
/// pair_table, and optional Smolgen weights) so logits/values have realistic spread.
fn make_realistic_v4_model(
    cfg: V4Config,
    seed: u64,
    device: &CudaDevice,
) -> V4Model<CudaBf16> {
    let base_f32 = V4Model::<CudaF32>::new(cfg, device);
    let mut flat = base_f32.flatten_weights();
    let mut rng = SplitMix64::new(seed);
    let layout = cfg.layout();

    // Populate zero-initialized FiLM, pair_table, pair_table_dyn, and smolgen_proj with realistic
    // trained-scale weights so every path is non-trivial.
    if let Some(fl) = layout.film_proj {
        for v in &mut flat[fl.w_off..fl.w_off + fl.d_in * fl.d_out] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.08;
        }
        for v in &mut flat[fl.b_off..fl.b_off + fl.d_out] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.03;
        }
    }
    for v in &mut flat[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len] {
        *v = (rng.next_f32() * 2.0 - 1.0) * 0.25;
    }
    if let Some(ptd) = layout.pair_table_dyn {
        for v in &mut flat[ptd.off..ptd.off + ptd.len] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.20;
        }
    }
    for sg in &layout.smolgen_projs {
        for v in &mut flat[sg.w_off..sg.w_off + sg.d_in * sg.d_out] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.12;
        }
        for v in &mut flat[sg.b_off..sg.b_off + sg.d_out] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.05;
        }
    }

    // Scale policy & value output heads to realistic trained norms so policy logits have
    // realistic spread and HL-Gauss values span realistic win-probability range rather than flat
    // untrained init near 0. Give action feature channel 0 a modest learned salience through
    // act_proj -> pol_fc1 -> pol_fc2 (so ~75-80% of synthetic states have a real preference gap
    // >= 0.2 while ~20-25% remain genuinely tight decisions, matching trained V4 models).
    for v in &mut flat
        [layout.val_fc2.w_off..layout.val_fc2.w_off + layout.val_fc2.d_in * layout.val_fc2.d_out]
    {
        *v *= 3.5;
    }
    for v in &mut flat
        [layout.pol_fc2.w_off..layout.pol_fc2.w_off + layout.pol_fc2.d_in * layout.pol_fc2.d_out]
    {
        *v *= 3.0;
    }
    // Align a 4-dim subspace of act_proj[0..4, 0..4] -> pol_fc1[0..4, 0..4] -> pol_fc2[0..4, 0]
    // so structured action-tier features yield a ~85-90% share of `gap >= 0.2` states (matching
    // trained V4 checkpoints' ~90.5% share) while keeping ~10-15% tight decisions.
    for i in 0..4 {
        flat[layout.act_proj.w_off + i * layout.act_proj.d_out + i] = 0.85;
        flat[layout.pol_fc1.w_off + i * layout.pol_fc1.d_out + i] = 0.85;
        flat[layout.pol_fc2.w_off + i * layout.pol_fc2.d_out] = 0.80;
    }

    let m_f32 = base_f32
        .load_weights_from_flat(&flat, device)
        .expect("load realistic v4 weights");
    m_f32.cast_to_bf16_inference(device)
}

fn load_real_cbin_or_synthetic(
    env_key: &str,
    fallback_cfg: V4Config,
    seed: u64,
    device: &CudaDevice,
) -> (V4Config, V4Model<CudaBf16>, &'static str) {
    if let Ok(path) = std::env::var(env_key)
        && !path.is_empty()
    {
        let hdr = read_cbin_v4_header(&path).expect("read real v4 cbin header");
        let cfg = hdr.config;
        let m_f32 = V4Model::<CudaF32>::new(cfg, device)
            .load_cbin_v4(&path, device)
            .expect("load real v4 cbin");
        return (cfg, m_f32.cast_to_bf16_inference(device), "real-cbin");
    }
    (
        fallback_cfg,
        make_realistic_v4_model(fallback_cfg, seed, device),
        "synthetic",
    )
}

#[allow(clippy::type_complexity)]
fn make_v4_batch_bf16(
    cfg: &V4Config,
    b: usize,
    n: usize,
    a: usize,
    seed: u64,
    device: &CudaDevice,
) -> (
    Tensor<CudaBf16, 3>,
    Tensor<CudaBf16, 2>,
    Tensor<CudaBf16, 3, Int>,
    Option<Tensor<CudaBf16, 2>>,
    Tensor<CudaBf16, 3>,
    Tensor<CudaBf16, 2, Int>,
    Tensor<CudaBf16, 2, Int>,
    Vec<Vec<bool>>,
) {
    let mut rng = SplitMix64::new(seed);
    let ent_data: Vec<bf16> = sample_normal_f32(&mut rng, b * n * cfg.entity_dim, 0.8)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let mut mask_data = vec![bf16::from_f32(1.0); b * n];
    for bi in 0..b {
        // Variable entity counts per state: mask trailing 0..3 entities when n >= 8.
        let pad = if n >= 8 { (bi % 4).min(3) } else { 0 };
        for p in 0..pad {
            mask_data[bi * n + (n - 1 - p)] = bf16::from_f32(0.0);
        }
    }
    let mut pair_codes = Vec::with_capacity(b * n * n);
    for bi in 0..b {
        for i in 0..n {
            for j in 0..n {
                let code = PairBiasSpec::pack_pair_code(
                    ((bi + i * 5 + j * 3) % 16) as u8,
                    ((i + j) % 2) as u8,
                    ((bi + i * 2 + j) % 2) as u8,
                    ((i ^ j) % 2) as u8,
                    ((i + 2 * j) % 9) as u8,
                    u8::from(i == j || i == 0 || j == 0),
                );
                pair_codes.push(code as i32);
            }
        }
    }
    let goal_t = if cfg.goal_dim > 0 {
        let g: Vec<bf16> = sample_normal_f32(&mut rng, b * cfg.goal_dim, 0.7)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        Some(Tensor::<CudaBf16, 2>::from_data(
            TensorData::new(g, [b, cfg.goal_dim]),
            device,
        ))
    } else {
        None
    };
    let mut act_data: Vec<bf16> = sample_normal_f32(&mut rng, b * a * cfg.action_dim, 0.8)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    // Inject realistic per-action tactical feature differentiation (e.g., distinct action types /
    // tactical quality tiers per state instead of 16 identical zero-mean Gaussian draws).
    for bi in 0..b {
        let preferred = (bi * 7 + 3) % a;
        let runner_up = (preferred + 5) % a;
        for ai in 0..a {
            let tier_bias = if ai == preferred {
                1.1_f32
            } else if ai == runner_up {
                // Keep ~25% of states as genuinely close decisions (tight top-1 vs top-2 gap).
                if bi % 4 == 0 { 0.95_f32 } else { 0.45_f32 }
            } else {
                -0.25_f32 * ((ai % 3) as f32)
            };
            let base = (bi * a + ai) * cfg.action_dim;
            for d_i in 0..cfg.action_dim.min(4) {
                let cur = act_data[base + d_i].to_f32();
                act_data[base + d_i] = bf16::from_f32(cur + tier_bias);
            }
        }
    }
    let mut actor_idx = Vec::with_capacity(b * a);
    let mut target_idx = Vec::with_capacity(b * a);
    let mut legal_masks = Vec::with_capacity(b);
    for bi in 0..b {
        let valid_n = (n - (bi % 4).min(3)).max(1);
        let valid_a = (a - (bi % 5).min(a / 2)).max(2);
        let mut lm = vec![false; a];
        for (ai, legal_slot) in lm.iter_mut().enumerate().take(a) {
            *legal_slot = ai < valid_a;
            actor_idx.push(if ai % 5 == 0 {
                -1i32
            } else {
                ((bi + ai) % valid_n) as i32
            });
            target_idx.push(if ai % 4 == 0 {
                -1i32
            } else {
                ((bi + ai * 3 + 1) % valid_n) as i32
            });
        }
        legal_masks.push(lm);
    }

    (
        Tensor::from_data(TensorData::new(ent_data, [b, n, cfg.entity_dim]), device),
        Tensor::from_data(TensorData::new(mask_data, [b, n]), device),
        Tensor::from_data(TensorData::new(pair_codes, [b, n, n]), device),
        goal_t,
        Tensor::from_data(TensorData::new(act_data, [b, a, cfg.action_dim]), device),
        Tensor::from_data(TensorData::new(actor_idx, [b, a]), device),
        Tensor::from_data(TensorData::new(target_idx, [b, a]), device),
        legal_masks,
    )
}

// ---------------------------------------------------------------------------
// Test 1: Quantizer Byte Parity, NaN Propagation, Weight Rejection &
//         Isolated 4-Projection Parity + Synced A/B vs linear_forward_3d_impl
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn cuda_wave45a_fp8_quantizer_and_linear_parity() {
    let device = CudaDevice::default();
    let cc = _bench_hooks::compute_capability(&device);
    println!("=== Wave 45A Test 1: Capability, Quantizer Parity & 4-Projection A/B ===");
    println!(
        "  Device CC={cc:?}, Rowwise={}, MxBlock32={}",
        _bench_hooks::supports_mode(&device, V4Fp8Mode::Rowwise),
        _bench_hooks::supports_mode(&device, V4Fp8Mode::MxBlock32)
    );
    assert_eq!(cc, Some((12, 0)), "expected Blackwell sm_120 (CC 12.0)");
    assert!(_bench_hooks::supports_mode(&device, V4Fp8Mode::Rowwise));
    assert!(_bench_hooks::supports_mode(&device, V4Fp8Mode::MxBlock32));

    // --- 1A. CPU vs GPU Quantizer Exact Byte Parity & Edge Cases ---
    {
        let rows = 8usize;
        let k = 192usize;
        let mut rng = SplitMix64::new(0x45A0_0001);
        let mut src = vec![bf16::from_f32(0.0); rows * k];

        // Row 0: exact powers of two & +/-448 boundary values
        let pow2_vals: [f32; 16] = [
            0.0, -0.0, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 16.0, -16.0, 224.0, -224.0,
            448.0, -448.0,
        ];
        for c in 0..k {
            src[c] = bf16::from_f32(pow2_vals[c % pow2_vals.len()]);
        }
        // Row 1: exact all-zeros
        // (already 0.0)
        // Row 2: tiny sub-floor values (below 1e-12 * 448)
        for c in 0..k {
            src[2 * k + c] = bf16::from_f32(if c % 2 == 0 { 1e-18 } else { -1e-15 });
        }
        // Row 3: extreme outlier + normal mix
        for c in 0..k {
            src[3 * k + c] = bf16::from_f32((rng.next_f32() * 2.0 - 1.0) * 1.5);
        }
        src[3 * k + 37] = bf16::from_f32(12_345.0);
        src[3 * k + 129] = bf16::from_f32(-9_876.0);
        // Row 4: normal random N(0, 1)
        let norm = sample_normal_f32(&mut rng, k, 1.0);
        for c in 0..k {
            src[4 * k + c] = bf16::from_f32(norm[c]);
        }
        // Row 5: single NaN inside finite row (must propagate NaN to row/block!)
        for c in 0..k {
            src[5 * k + c] = bf16::from_f32(0.5);
        }
        src[5 * k + 73] = bf16::from_f32(f32::NAN);
        // Row 6: single +Inf inside finite row (must propagate NaN!)
        for c in 0..k {
            src[6 * k + c] = bf16::from_f32(-0.25);
        }
        src[6 * k + 11] = bf16::from_f32(f32::INFINITY);
        // Row 7: single -Inf inside finite row (must propagate NaN!)
        for c in 0..k {
            src[7 * k + c] = bf16::from_f32(1.0);
        }
        src[7 * k + 191] = bf16::from_f32(f32::NEG_INFINITY);

        // Rowwise CPU vs GPU byte parity
        let (cpu_q, cpu_s) = quant_rowwise_cpu_from_bf16(&src, rows, k);
        let (gpu_q, gpu_s) = _bench_hooks::gpu_quant_rowwise(&device, &src, rows, k);
        assert_eq!(cpu_s.len(), gpu_s.len());
        for r in 0..rows {
            if r >= 5 {
                assert!(
                    gpu_s[r].is_nan(),
                    "Rowwise row {r}: expected NaN scale propagation, got {}",
                    gpu_s[r]
                );
                for c in 0..k {
                    assert_eq!(
                        gpu_q[r * k + c] & 0x7f,
                        0x7f,
                        "Rowwise row {r} col {c}: expected e4m3 NaN"
                    );
                }
            } else {
                assert_eq!(
                    cpu_s[r].to_bits(),
                    gpu_s[r].to_bits(),
                    "Rowwise row {r} scale bit mismatch: cpu={} ({:#x}) gpu={} ({:#x})",
                    cpu_s[r],
                    cpu_s[r].to_bits(),
                    gpu_s[r],
                    gpu_s[r].to_bits()
                );
                let mut byte_diffs = 0usize;
                for c in 0..k {
                    if cpu_q[r * k + c] != gpu_q[r * k + c] {
                        // Allow +0 (0x00) vs -0 (0x80) equivalence only if both decode to 0.0.
                        let cv = e4m3::from_bits(cpu_q[r * k + c]).to_f32();
                        let gv = e4m3::from_bits(gpu_q[r * k + c]).to_f32();
                        if !(cv == 0.0 && gv == 0.0) {
                            byte_diffs += 1;
                        }
                    }
                }
                assert_eq!(byte_diffs, 0, "Rowwise row {r} had {byte_diffs} byte mismatches");
            }
        }
        println!("  [OK] Rowwise GPU quantizer: exact bit/byte parity + NaN/±Inf propagation");

        // MxBlock32 CPU vs GPU byte parity
        let (cpu_mq, cpu_ms) = quant_mxfp8_cpu_from_bf16(&src, rows, k);
        let (gpu_mq, gpu_ms) = _bench_hooks::gpu_quant_mxfp8(&device, &src, rows, k);
        assert_eq!(cpu_ms.len(), gpu_ms.len());
        let k_blocks = k / 32;
        for r in 0..rows {
            for kb in 0..k_blocks {
                let bi = r * k_blocks + kb;
                assert_eq!(
                    cpu_ms[bi], gpu_ms[bi],
                    "MxBlock32 row {r} blk {kb} scale mismatch: cpu={:#x} gpu={:#x}",
                    cpu_ms[bi], gpu_ms[bi]
                );
                for l in 0..32 {
                    let idx = r * k + kb * 32 + l;
                    if cpu_ms[bi] == 0xff {
                        assert_eq!(
                            gpu_mq[idx] & 0x7f,
                            0x7f,
                            "MxBlock32 NaN block byte not NaN at row={r} blk={kb} l={l}"
                        );
                    } else if cpu_mq[idx] != gpu_mq[idx] {
                        let cv = e4m3::from_bits(cpu_mq[idx]).to_f32();
                        let gv = e4m3::from_bits(gpu_mq[idx]).to_f32();
                        assert!(
                            cv == 0.0 && gv == 0.0,
                            "MxBlock32 byte mismatch at row={r} blk={kb} l={l}: cpu={:#x} ({cv}) gpu={:#x} ({gv})",
                            cpu_mq[idx],
                            gpu_mq[idx]
                        );
                    }
                }
            }
        }
        println!("  [OK] MxBlock32 GPU quantizer: exact bit/byte parity + NaN/±Inf propagation");
    }

    // --- 1B. NaN Activation Propagation through Linear + Non-Finite Weight Rejection + Fallback Shape ---
    {
        let (k, o) = (192usize, 192usize);
        let mut rng = SplitMix64::new(0x45A0_0002);
        let w_finite: Vec<bf16> = sample_normal_f32(&mut rng, k * o, 0.07)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let lin_ok = make_bf16_linear(&w_finite, k, o, &device);

        // Non-finite weight must be rejected cleanly during prepare!
        let mut w_nan = w_finite.clone();
        w_nan[1234] = bf16::from_f32(f32::NAN);
        let lin_nan = make_bf16_linear(&w_nan, k, o, &device);
        let mut w_inf = w_finite.clone();
        w_inf[4321] = bf16::from_f32(f32::INFINITY);
        let lin_inf = make_bf16_linear(&w_inf, k, o, &device);

        for mode in [V4Fp8Mode::Rowwise, V4Fp8Mode::MxBlock32] {
            assert!(
                _bench_hooks::IsolatedFp8Linear::prepare(&lin_nan, mode).is_none(),
                "{mode:?} must reject NaN weights"
            );
            assert!(
                _bench_hooks::IsolatedFp8Linear::prepare(&lin_inf, mode).is_none(),
                "{mode:?} must reject Inf weights"
            );

            let iso = _bench_hooks::IsolatedFp8Linear::prepare(&lin_ok, mode)
                .expect("valid finite weight pack");
            // Unsupported shape (M = 16, not % 128) must cleanly return Err(x) for BF16 fallback.
            let x_small = Tensor::<CudaBf16, 3>::zeros([1, 16, k], &device);
            assert!(
                iso.forward(x_small).is_err(),
                "{mode:?} must fall back on M % 128 != 0"
            );
            assert_eq!(iso.dispatch_count(), 0);

            // NaN activation in row 5 must produce NaN in output row 5 (never masked by clamp!).
            let mut x_data: Vec<bf16> = sample_normal_f32(&mut rng, 128 * k, 1.0)
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            x_data[5 * k + 17] = bf16::from_f32(f32::NAN);
            let x_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new(x_data, [8, 16, k]), &device);
            let y = iso.forward(x_t).expect("M=128 fp8 dispatch");
            let y_vec = y.into_data().to_vec::<bf16>().expect("read y");
            assert!(
                y_vec[5 * o..(5 + 1) * o].iter().all(|v| v.to_f32().is_nan()),
                "{mode:?} failed to propagate NaN activation in row 5"
            );
            assert!(
                y_vec[0..o].iter().all(|v| v.to_f32().is_finite()),
                "{mode:?} corrupted finite row 0"
            );
            assert_eq!(iso.dispatch_count(), 1);
        }

        // Verify V4Model<Cuda<f32, i32>>::prepare_fp8_inference helper, QAT fallback guard
        // (both CudaBf16 and CudaF32), and PreparedTrunk::CudaFused eligibility prechecks.
        let cfg_small = V4Config::tactical_192x3();
        let m_f32 = V4Model::<CudaF32>::new(cfg_small, &device);
        let prep_from_f32 = m_f32.prepare_fp8_inference(V4Fp8Mode::MxBlock32, &device);
        assert_eq!(prep_from_f32.active_mode(), Some(V4Fp8Mode::MxBlock32));
        assert_eq!(
            _bench_hooks::packed_matrix_count(&prep_from_f32),
            cfg_small.n_layers * 4,
            "eligible model must allocate exactly n_layers * 4 FP8 packs"
        );

        let mut m_qat = m_f32.cast_to_bf16_inference(&device);
        m_qat.set_qat(true);
        let prep_qat = m_qat.prepare_fp8_inference(V4Fp8Mode::Rowwise);
        assert_eq!(prep_qat.active_mode(), None, "CudaBf16 QAT model must fall back to BF16");
        assert_eq!(_bench_hooks::packed_matrix_count(&prep_qat), 0);

        let mut m_f32_qat = V4Model::<CudaF32>::new(cfg_small, &device);
        m_f32_qat.set_qat(true);
        for mode in [V4Fp8Mode::Rowwise, V4Fp8Mode::MxBlock32] {
            let prep_f32_qat = m_f32_qat.prepare_fp8_inference(mode, &device);
            assert_eq!(
                prep_f32_qat.active_mode(),
                None,
                "CudaF32 QAT model ({mode:?}) must fall back to BF16"
            );
            assert_eq!(
                _bench_hooks::packed_matrix_count(&prep_f32_qat),
                0,
                "CudaF32 QAT fallback ({mode:?}) must allocate 0 FP8 packs"
            );
        }

        // Ineligible PreparedTrunk::CudaFused configs (head_dim != 32, pair_buckets > 64) must
        // return active_mode() == None with 0 FP8 packs allocated (zero wasted VRAM).
        let mut cfg_hd64 = cfg_small;
        cfg_hd64.n_heads = 3; // d_model=192 / 3 => head_dim=64 != 32
        let m_hd64 = V4Model::<CudaF32>::new(cfg_hd64, &device).cast_to_bf16_inference(&device);
        let mut cfg_pb80 = cfg_small;
        cfg_pb80.pair_buckets = 80; // > 64
        let m_pb80 = V4Model::<CudaF32>::new(cfg_pb80, &device).cast_to_bf16_inference(&device);
        for mode in [V4Fp8Mode::Rowwise, V4Fp8Mode::MxBlock32] {
            let prep_hd = m_hd64.prepare_fp8_inference(mode);
            assert_eq!(
                prep_hd.active_mode(),
                None,
                "head_dim=64 ({mode:?}) must fall back to BF16"
            );
            assert_eq!(
                _bench_hooks::packed_matrix_count(&prep_hd),
                0,
                "head_dim=64 fallback ({mode:?}) must allocate 0 FP8 packs"
            );

            let prep_pb = m_pb80.prepare_fp8_inference(mode);
            assert_eq!(
                prep_pb.active_mode(),
                None,
                "pair_buckets=80 ({mode:?}) must fall back to BF16"
            );
            assert_eq!(
                _bench_hooks::packed_matrix_count(&prep_pb),
                0,
                "pair_buckets=80 fallback ({mode:?}) must allocate 0 FP8 packs"
            );
        }

        println!("  [OK] Non-finite weight rejection, unsupported-shape/QAT/ineligible-config fallback, f32 helper & NaN act propagation");
    }

    // --- 1C. Isolated 4-Projection Parity & Synced A/B vs Production linear_forward_3d_impl ---
    let projs: &[(&str, usize, usize)] = &[
        ("QKV", 192, 576),
        ("O", 192, 192),
        ("GU", 192, 1024),
        ("Down", 512, 192),
    ];
    let m_list: &[usize] = &[8192, 16384, 32768];
    let warmup_iters = 6usize;
    let bench_iters = 17usize;
    let mut rng = SplitMix64::new(0x45A0_4444);

    println!();
    println!("=== Wave 45A Isolated 4-Projection A/B vs Production linear_forward_3d_impl (BF16) ===");
    println!(
        "{:<6} {:>6} ({:>3}->{:<4}) | {:>8} | {:>15} | {:>15} | {:>9} {:>9}",
        "Proj", "M", "K", "O", "BF16 us", "Rowwise us (x)", "MxBlk32 us (x)", "Cos-Row", "Cos-Mx"
    );
    println!("{}", "-".repeat(98));

    for &(name, k, o) in projs {
        let w_std = (1.0_f32 / k as f32).sqrt();
        let w_ko: Vec<bf16> = sample_normal_f32(&mut rng, k * o, w_std)
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let lin = make_bf16_linear(&w_ko, k, o, &device);
        let iso_row = _bench_hooks::IsolatedFp8Linear::prepare(&lin, V4Fp8Mode::Rowwise)
            .expect("pack rowwise");
        let iso_mx = _bench_hooks::IsolatedFp8Linear::prepare(&lin, V4Fp8Mode::MxBlock32)
            .expect("pack mxfp8");

        for &m in m_list {
            let b = 512usize;
            let n = m / b;
            let x_host: Vec<bf16> = sample_normal_f32(&mut rng, m * k, 1.0)
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            let x_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new(x_host, [b, n, k]), &device);

            // Numerical parity vs production BF16 linear (first 512 rows to keep host check fast)
            let y_bf16 = _bench_hooks::prod_bf16_linear_3d(&lin, x_t.clone());
            let y_row = iso_row.forward(x_t.clone()).expect("rowwise fwd");
            let y_mx = iso_mx.forward(x_t.clone()).expect("mxfp8 fwd");
            <CudaBf16 as Backend>::sync(&device).expect("sync");

            let check_rows = 8usize; // 8 * n * o elements
            let ref_f32: Vec<f32> = y_bf16
                .slice([0..check_rows, 0..n, 0..o])
                .into_data()
                .to_vec::<bf16>()
                .unwrap()
                .into_iter()
                .map(bf16::to_f32)
                .collect();
            let row_f32: Vec<f32> = y_row
                .slice([0..check_rows, 0..n, 0..o])
                .into_data()
                .to_vec::<bf16>()
                .unwrap()
                .into_iter()
                .map(bf16::to_f32)
                .collect();
            let mx_f32: Vec<f32> = y_mx
                .slice([0..check_rows, 0..n, 0..o])
                .into_data()
                .to_vec::<bf16>()
                .unwrap()
                .into_iter()
                .map(bf16::to_f32)
                .collect();
            let (cos_row, _, _) = cosine_and_mae(&ref_f32, &row_f32);
            let (cos_mx, _, _) = cosine_and_mae(&ref_f32, &mx_f32);
            assert!(cos_row > 0.995, "{name} M={m} Rowwise cos={cos_row}");
            assert!(cos_mx > 0.995, "{name} M={m} MxBlock32 cos={cos_mx}");

            // Warmup all 3 arms
            for _ in 0..warmup_iters {
                let _ = _bench_hooks::prod_bf16_linear_3d(&lin, x_t.clone());
                let _ = iso_row.forward(x_t.clone()).unwrap();
                let _ = iso_mx.forward(x_t.clone()).unwrap();
                <CudaBf16 as Backend>::sync(&device).expect("sync");
            }

            // 2 independent synced interleaved runs
            let mut meds = [[0.0_f64; 3]; 2];
            for run in &mut meds {
                let mut s_bf = Vec::with_capacity(bench_iters);
                let mut s_row = Vec::with_capacity(bench_iters);
                let mut s_mx = Vec::with_capacity(bench_iters);
                for _ in 0..bench_iters {
                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    let t0 = Instant::now();
                    let o0 = _bench_hooks::prod_bf16_linear_3d(&lin, x_t.clone());
                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    s_bf.push(t0.elapsed().as_secs_f64() * 1e6);
                    std::hint::black_box(o0);

                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    let t1 = Instant::now();
                    let o1 = iso_row.forward(x_t.clone()).unwrap();
                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    s_row.push(t1.elapsed().as_secs_f64() * 1e6);
                    std::hint::black_box(o1);

                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    let t2 = Instant::now();
                    let o2 = iso_mx.forward(x_t.clone()).unwrap();
                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    s_mx.push(t2.elapsed().as_secs_f64() * 1e6);
                    std::hint::black_box(o2);
                }
                run[0] = med_p95_us(&mut s_bf).0;
                run[1] = med_p95_us(&mut s_row).0;
                run[2] = med_p95_us(&mut s_mx).0;
            }

            let bf_us = 0.5 * (meds[0][0] + meds[1][0]);
            let row_us = 0.5 * (meds[0][1] + meds[1][1]);
            let mx_us = 0.5 * (meds[0][2] + meds[1][2]);
            println!(
                "{:<6} {:>6} ({:>3}->{:<4}) | {:>8.1} | {:>7.1} ({:>5.2}x) | {:>7.1} ({:>5.2}x) | {:>9.6} {:>9.6}",
                name,
                m,
                k,
                o,
                bf_us,
                row_us,
                bf_us / row_us,
                mx_us,
                bf_us / mx_us,
                cos_row,
                cos_mx
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: >= 10,240-State Quality Gate (Static + Smolgen, Rowwise & MxBlock32)
// ---------------------------------------------------------------------------

fn legal_softmax(logits: &[f32], legal: &[bool]) -> Vec<f32> {
    let mut max_v = f32::NEG_INFINITY;
    for (&z, &ok) in logits.iter().zip(legal.iter()) {
        if ok && z > max_v {
            max_v = z;
        }
    }
    let mut probs = vec![0.0_f32; logits.len()];
    let mut sum = 0.0_f64;
    for (i, (&z, &ok)) in logits.iter().zip(legal.iter()).enumerate() {
        if ok {
            let e = f64::from(z - max_v).exp();
            probs[i] = e as f32;
            sum += e;
        }
    }
    let inv = (1.0 / sum.max(1e-30)) as f32;
    for p in &mut probs {
        *p *= inv;
    }
    probs
}

fn legal_top1_and_gap(logits: &[f32], legal: &[bool]) -> (usize, f32) {
    let mut best_idx = 0usize;
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for (i, (&z, &ok)) in logits.iter().zip(legal.iter()).enumerate() {
        if !ok {
            continue;
        }
        if z > best {
            second = best;
            best = z;
            best_idx = i;
        } else if z > second {
            second = z;
        }
    }
    (best_idx, best - second)
}

#[test]
#[ignore]
fn cuda_wave45a_v4_fp8_quality_gate() {
    let device = CudaDevice::default();
    let b = 512usize;
    let n = 32usize;
    let a = 16usize;
    let batches_per_cfg = 20usize; // 20 * 512 = 10,240 held-out states per model variant!

    println!("=== Wave 45A Test 2: 10,240-State Quality Gate (B={b} x {batches_per_cfg}, N={n}, A={a}) ===");
    println!(
        "{:<18} | {:>8} | {:>10} | {:>7} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Variant / Mode",
        "Top1 %",
        "Top1 g>=.2",
        "g>=.2%",
        "Mean KL",
        "Val MAE",
        "Val p99",
        "Q MAE"
    );
    println!("{}", "-".repeat(102));

    let mut failures: Vec<String> = Vec::new();

    for &(variant_name, has_smolgen, env_key, seed) in &[
        ("static", false, "CORTEX_V4_FP8_STATIC_CBIN", 0x45A2_1001u64),
        ("smolgen", true, "CORTEX_V4_FP8_SMOLGEN_CBIN", 0x45A2_2002u64),
    ] {
        let (cfg, model_bf16, src_tag) = load_real_cbin_or_synthetic(
            env_key,
            V4Config::tactical_192x3().with_smolgen(has_smolgen),
            seed,
            &device,
        );
        println!("  [{variant_name}] weights={src_tag}, d_model={}, n_layers={}, smolgen={}", cfg.d_model, cfg.n_layers, cfg.has_smolgen);
        let prep_row = model_bf16.prepare_fp8_inference(V4Fp8Mode::Rowwise);
        let prep_mx = model_bf16.prepare_fp8_inference(V4Fp8Mode::MxBlock32);
        assert_eq!(prep_row.active_mode(), Some(V4Fp8Mode::Rowwise));
        assert_eq!(prep_mx.active_mode(), Some(V4Fp8Mode::MxBlock32));

        for (mode_name, prep) in [("Rowwise", &prep_row), ("MxBlock32", &prep_mx)] {
            prep.reset_fp8_dispatch_count();
            let mut total_states = 0usize;
            let mut top1_agree = 0usize;
            let mut gap_states = 0usize;
            let mut gap_agree = 0usize;
            let mut sum_kl = 0.0_f64;
            let mut val_errs = Vec::with_capacity(b * batches_per_cfg);
            let mut sum_q_abs = 0.0_f64;
            let mut total_legal_q = 0usize;

            for step in 0..batches_per_cfg {
                let (ent, mask, codes, goal, acts, act_i, tgt_i, legal_masks) =
                    make_v4_batch_bf16(&cfg, b, n, a, seed ^ ((step as u64 + 1) * 0x9E37_79B9), &device);

                let ref_out = model_bf16.forward(
                    ent.clone(),
                    mask.clone(),
                    codes.clone(),
                    goal.clone(),
                    acts.clone(),
                    act_i.clone(),
                    tgt_i.clone(),
                );
                let fp8_out = prep.forward(ent, mask, codes, goal, acts, act_i, tgt_i);
                <CudaBf16 as Backend>::sync(&device).expect("sync");

                let hl_bins = cfg.hl_bins;
                let ref_hl: Vec<f32> = ref_out
                    .value
                    .hl_logits
                    .into_data()
                    .to_vec::<bf16>()
                    .unwrap()
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                let fp8_hl: Vec<f32> = fp8_out
                    .value
                    .hl_logits
                    .into_data()
                    .to_vec::<bf16>()
                    .unwrap()
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                let ref_pol: Vec<f32> = ref_out
                    .policy_q
                    .policy_logits
                    .into_data()
                    .to_vec::<bf16>()
                    .unwrap()
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                let fp8_pol: Vec<f32> = fp8_out
                    .policy_q
                    .policy_logits
                    .into_data()
                    .to_vec::<bf16>()
                    .unwrap()
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                let ref_q: Vec<f32> = ref_out
                    .policy_q
                    .sibling_q
                    .into_data()
                    .to_vec::<bf16>()
                    .unwrap()
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();
                let fp8_q: Vec<f32> = fp8_out
                    .policy_q
                    .sibling_q
                    .into_data()
                    .to_vec::<bf16>()
                    .unwrap()
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect();

                assert!(ref_hl.iter().all(|v| v.is_finite()), "non-finite ref HL logits");
                assert!(ref_pol.iter().all(|v| v.is_finite()), "non-finite ref policy logits");
                assert!(ref_q.iter().all(|v| v.is_finite()), "non-finite ref sibling Q");
                assert!(fp8_hl.iter().all(|v| v.is_finite()), "non-finite fp8 HL logits");
                assert!(fp8_pol.iter().all(|v| v.is_finite()), "non-finite fp8 policy logits");
                assert!(fp8_q.iter().all(|v| v.is_finite()), "non-finite fp8 sibling Q");

                for bi in 0..b {
                    let lm = &legal_masks[bi];
                    let r_pol = &ref_pol[bi * a..(bi + 1) * a];
                    let f_pol = &fp8_pol[bi * a..(bi + 1) * a];

                    let (r_top, r_gap) = legal_top1_and_gap(r_pol, lm);
                    let (f_top, _) = legal_top1_and_gap(f_pol, lm);
                    total_states += 1;
                    if r_top == f_top {
                        top1_agree += 1;
                    }
                    if r_gap >= 0.2 {
                        gap_states += 1;
                        if r_top == f_top {
                            gap_agree += 1;
                        }
                    }

                    let pr = legal_softmax(r_pol, lm);
                    let pf = legal_softmax(f_pol, lm);
                    let mut kl = 0.0_f64;
                    for ai in 0..a {
                        if lm[ai] && pr[ai] > 1e-12 {
                            let p = f64::from(pr[ai]);
                            let q = f64::from(pf[ai].max(1e-12));
                            kl += p * (p / q).ln();
                        }
                    }
                    sum_kl += kl.max(0.0);

                    let rv = hl_gauss_expectation(&ref_hl[bi * hl_bins..(bi + 1) * hl_bins]);
                    let fv = hl_gauss_expectation(&fp8_hl[bi * hl_bins..(bi + 1) * hl_bins]);
                    val_errs.push(f64::from((rv - fv).abs()));

                    let rq = &ref_q[bi * a..(bi + 1) * a];
                    let fq = &fp8_q[bi * a..(bi + 1) * a];
                    for ai in 0..a {
                        if lm[ai] {
                            sum_q_abs += f64::from((rq[ai] - fq[ai]).abs());
                            total_legal_q += 1;
                        }
                    }
                }
            }

            let expected_dispatches = (batches_per_cfg * cfg.n_layers * 4) as u64;
            assert_eq!(
                prep.fp8_dispatch_count(),
                expected_dispatches,
                "{variant_name}/{mode_name} FP8 dispatch count mismatch"
            );
            let top1_pct = 100.0 * top1_agree as f64 / total_states as f64;
            let gap_pct = if gap_states > 0 {
                100.0 * gap_agree as f64 / gap_states as f64
            } else {
                100.0
            };
            let mean_kl = sum_kl / total_states as f64;
            let val_mae = val_errs.iter().sum::<f64>() / val_errs.len() as f64;
            val_errs.sort_by(f64::total_cmp);
            let val_p99 = percentile(&val_errs, 0.99);
            let q_mae = sum_q_abs / total_legal_q as f64;

            let gap_share = 100.0 * gap_states as f64 / total_states as f64;
            println!(
                "{:<18} | {:>7.2}% | {:>9.2}% | {:>6.1}% | {:>9.6} | {:>9.6} | {:>9.6} | {:>9.6}",
                format!("{variant_name}/{mode_name}"),
                top1_pct,
                gap_pct,
                gap_share,
                mean_kl,
                val_mae,
                val_p99,
                q_mae
            );

            assert!(
                top1_pct.is_finite()
                    && gap_pct.is_finite()
                    && mean_kl.is_finite()
                    && val_mae.is_finite()
                    && val_p99.is_finite()
                    && q_mae.is_finite(),
                "{variant_name}/{mode_name} produced non-finite quality metric"
            );
            if top1_pct < 98.0 {
                failures.push(format!("{variant_name}/{mode_name} top1 {top1_pct:.2}% < 98%"));
            }
            if gap_states >= 50 && gap_pct < 99.5 {
                failures.push(format!(
                    "{variant_name}/{mode_name} top1(gap>=0.2) {gap_pct:.2}% < 99.5% (n={gap_states})"
                ));
            }
            if mean_kl > 0.005 {
                failures.push(format!("{variant_name}/{mode_name} mean_kl {mean_kl:.6} > 0.005"));
            }
            if val_mae > 0.005 {
                failures.push(format!("{variant_name}/{mode_name} val_mae {val_mae:.6} > 0.005"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "Quality gate failures:\n  {}",
        failures.join("\n  ")
    );
}

// ---------------------------------------------------------------------------
// Test 3: End-to-End 6-Case 2-Run Interleaved A/B Bench + Prepare Cost + VRAM
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn cuda_wave45a_v4_fp8_e2e_ab_bench() {
    let device = CudaDevice::default();
    let b = 512usize;
    let a = 16usize;
    let warmup_iters = 6usize;
    let bench_iters = 17usize;

    println!("=== Wave 45A Test 3: E2E V4Model 192x3 A/B Bench (B={b}, A={a}, 2 interleaved runs) ===");
    println!(
        "{:<14} | {:>14} | {:>22} | {:>22} | {:>9}",
        "Case",
        "BF16 med/p95",
        "Rowwise med/p95 (x)",
        "MxBlk32 med/p95 (x)",
        "Dispatches"
    );
    println!("{}", "-".repeat(94));

    let mut row_ratios = Vec::new();
    let mut mx_ratios = Vec::new();

    for &(variant, has_smolgen, seed) in &[
        ("static", false, 0x45A3_1001u64),
        ("smolgen", true, 0x45A3_2002u64),
    ] {
        let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
        let model_bf16 = make_realistic_v4_model(cfg, seed, &device);
        <CudaBf16 as Backend>::sync(&device).expect("sync");
        let (vram_base_live, vram_base_res) = _bench_hooks::cuda_memory_usage(&device);

        // Measure prepare cost (warm once + timed)
        let t_prep_row = Instant::now();
        let prep_row = model_bf16.prepare_fp8_inference(V4Fp8Mode::Rowwise);
        <CudaBf16 as Backend>::sync(&device).expect("sync");
        let prep_row_ms = t_prep_row.elapsed().as_secs_f64() * 1e3;
        let (vram_row_live, vram_row_res) = _bench_hooks::cuda_memory_usage(&device);

        let t_prep_mx = Instant::now();
        let prep_mx = model_bf16.prepare_fp8_inference(V4Fp8Mode::MxBlock32);
        <CudaBf16 as Backend>::sync(&device).expect("sync");
        let prep_mx_ms = t_prep_mx.elapsed().as_secs_f64() * 1e3;
        let (vram_mx_live, vram_mx_res) = _bench_hooks::cuda_memory_usage(&device);

        assert_eq!(prep_row.active_mode(), Some(V4Fp8Mode::Rowwise));
        assert_eq!(prep_mx.active_mode(), Some(V4Fp8Mode::MxBlock32));
        println!(
            "  [{variant}] prepare: Rowwise={prep_row_ms:.2}ms (+{:.2} MB live, res {:.1}->{:.1} MB) | MxBlock32={prep_mx_ms:.2}ms (+{:.2} MB live, res {:.1}->{:.1} MB)",
            vram_row_live.saturating_sub(vram_base_live) as f64 / (1024.0 * 1024.0),
            vram_base_res as f64 / (1024.0 * 1024.0),
            vram_row_res as f64 / (1024.0 * 1024.0),
            vram_mx_live.saturating_sub(vram_row_live) as f64 / (1024.0 * 1024.0),
            vram_row_res as f64 / (1024.0 * 1024.0),
            vram_mx_res as f64 / (1024.0 * 1024.0),
        );

        for &n in &[16usize, 32, 64] {
            let (ent, mask, codes, goal, acts, act_i, tgt_i, _) =
                make_v4_batch_bf16(&cfg, b, n, a, seed ^ (n as u64 * 17), &device);

            // Warmup all 3 arms
            for _ in 0..warmup_iters {
                let o0 = model_bf16.forward(
                    ent.clone(),
                    mask.clone(),
                    codes.clone(),
                    goal.clone(),
                    acts.clone(),
                    act_i.clone(),
                    tgt_i.clone(),
                );
                let o1 = prep_row.forward(
                    ent.clone(),
                    mask.clone(),
                    codes.clone(),
                    goal.clone(),
                    acts.clone(),
                    act_i.clone(),
                    tgt_i.clone(),
                );
                let o2 = prep_mx.forward(
                    ent.clone(),
                    mask.clone(),
                    codes.clone(),
                    goal.clone(),
                    acts.clone(),
                    act_i.clone(),
                    tgt_i.clone(),
                );
                <CudaBf16 as Backend>::sync(&device).expect("sync");
                std::hint::black_box((o0.value.hl_logits, o1.value.hl_logits, o2.value.hl_logits));
            }

            prep_row.reset_fp8_dispatch_count();
            prep_mx.reset_fp8_dispatch_count();

            let mut run_meds = [[(0.0_f64, 0.0_f64); 3]; 2];
            for run in &mut run_meds {
                let mut s_bf = Vec::with_capacity(bench_iters);
                let mut s_row = Vec::with_capacity(bench_iters);
                let mut s_mx = Vec::with_capacity(bench_iters);

                for _ in 0..bench_iters {
                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    let t0 = Instant::now();
                    let o0 = model_bf16.forward(
                        ent.clone(),
                        mask.clone(),
                        codes.clone(),
                        goal.clone(),
                        acts.clone(),
                        act_i.clone(),
                        tgt_i.clone(),
                    );
                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    s_bf.push(t0.elapsed().as_secs_f64() * 1e6);
                    std::hint::black_box((o0.value.hl_logits, o0.policy_q.policy_logits));

                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    let t1 = Instant::now();
                    let o1 = prep_row.forward(
                        ent.clone(),
                        mask.clone(),
                        codes.clone(),
                        goal.clone(),
                        acts.clone(),
                        act_i.clone(),
                        tgt_i.clone(),
                    );
                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    s_row.push(t1.elapsed().as_secs_f64() * 1e6);
                    std::hint::black_box((o1.value.hl_logits, o1.policy_q.policy_logits));

                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    let t2 = Instant::now();
                    let o2 = prep_mx.forward(
                        ent.clone(),
                        mask.clone(),
                        codes.clone(),
                        goal.clone(),
                        acts.clone(),
                        act_i.clone(),
                        tgt_i.clone(),
                    );
                    <CudaBf16 as Backend>::sync(&device).expect("sync");
                    s_mx.push(t2.elapsed().as_secs_f64() * 1e6);
                    std::hint::black_box((o2.value.hl_logits, o2.policy_q.policy_logits));
                }
                run[0] = med_p95_us(&mut s_bf);
                run[1] = med_p95_us(&mut s_row);
                run[2] = med_p95_us(&mut s_mx);
            }

            let bf_med = 0.5 * (run_meds[0][0].0 + run_meds[1][0].0);
            let bf_p95 = 0.5 * (run_meds[0][0].1 + run_meds[1][0].1);
            let row_med = 0.5 * (run_meds[0][1].0 + run_meds[1][1].0);
            let row_p95 = 0.5 * (run_meds[0][1].1 + run_meds[1][1].1);
            let mx_med = 0.5 * (run_meds[0][2].0 + run_meds[1][2].0);
            let mx_p95 = 0.5 * (run_meds[0][2].1 + run_meds[1][2].1);

            let row_x = bf_med / row_med;
            let mx_x = bf_med / mx_med;
            row_ratios.push(row_x);
            mx_ratios.push(mx_x);

            let expected_dispatches = (2 * bench_iters * cfg.n_layers * 4) as u64;
            let disp_row = prep_row.fp8_dispatch_count();
            let disp_mx = prep_mx.fp8_dispatch_count();
            assert_eq!(
                disp_row, expected_dispatches,
                "{variant} N={n} Rowwise FP8 dispatch count mismatch"
            );
            assert_eq!(
                disp_mx, expected_dispatches,
                "{variant} N={n} MxBlock32 FP8 dispatch count mismatch"
            );

            println!(
                "{:<14} | {:>6.0}/{:<6.0} | {:>6.0}/{:<6.0} ({:>5.2}x) | {:>6.0}/{:<6.0} ({:>5.2}x) | {:>4}/{:<4}",
                format!("{variant} N={n}"),
                bf_med,
                bf_p95,
                row_med,
                row_p95,
                row_x,
                mx_med,
                mx_p95,
                mx_x,
                disp_row / (2 * bench_iters) as u64,
                disp_mx / (2 * bench_iters) as u64
            );
        }
    }

    let geomean = |xs: &[f64]| {
        let sum_ln: f64 = xs.iter().map(|&x| x.ln()).sum();
        (sum_ln / xs.len() as f64).exp()
    };
    let (vram_end_live, vram_end_res) = _bench_hooks::cuda_memory_usage(&device);
    println!("{}", "-".repeat(94));
    println!(
        "6-case geomean: Rowwise={:.3}x | MxBlock32={:.3}x | End VRAM: live={:.1} MB, reserved={:.1} MB",
        geomean(&row_ratios),
        geomean(&mx_ratios),
        vram_end_live as f64 / (1024.0 * 1024.0),
        vram_end_res as f64 / (1024.0 * 1024.0),
    );
}
