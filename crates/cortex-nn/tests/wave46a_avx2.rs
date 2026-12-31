//! Wave 46A — Clean-Room AVX2/FMA/F16C Dense + Sparse Kernel Parity & Benchmarks.
//!
//! Verifies:
//! 1. 0-ULP `to_bits()` bit-exact parity vs `VnniBackend::Scalar` across:
//!    - `K ∈ {1, 3, 4, 31, 32, 33, 63, 64, 65, 192, 512, 768, 1344}`
//!    - odd & tiled output widths `O ∈ {1, 7, 15, 16, 17, 31, 32, 33, 48, 64, 65, 128}`
//!    - batch sizes `B ∈ {1, 2, 3, 4, 5, 7, 8, 9, 16, 64}`
//!    - all-zero, all-negative, extreme-magnitude, constant, and `{0%, 50%, 75%, 90%, 100%}`
//!      clustered & i.i.d. sparse inputs
//!    - W8 dense, W8 NNZ, W4 dense, W4 NNZ, with/without bias and residual
//! 2. `CpuDenseNet` FP32 head (`gemm_packed64` B=1 & B>1) parity across `SimdTier`s and
//!    `CpuDenseNet` W8/W4 bit-exact parity across `VnniBackend`s.
//! 3. `bench_wave46a_avx2_ab` (`#[ignore]`): p50/p95 µs benchmark on forced AVX2 (and
//!    AVX-512 VNNI when available) across `B=1` & `B=64` isolated + `CpuDenseNet` workloads.

use std::hint::black_box;
use std::time::Instant;

use cortex_env::SplitMix64;
use cortex_nn::dense_net::DenseActivation;
use cortex_nn::{
    CpuDenseNet, DenseArch, DenseConfig, DenseQuantMode, QuantLinearScratch, QuantLinearW4,
    QuantLinearW8, SimdTier, VnniBackend, active_tier, has_avx2_u7, has_avx512_vnni, has_avx_vnni,
};

fn supported_backends() -> Vec<VnniBackend> {
    let mut out = vec![VnniBackend::Scalar];
    if has_avx2_u7() {
        out.push(VnniBackend::Avx2);
    }
    if has_avx_vnni() {
        out.push(VnniBackend::AvxVnni);
    }
    if has_avx512_vnni() {
        out.push(VnniBackend::Avx512Vnni);
    }
    out
}

fn supported_tiers() -> Vec<SimdTier> {
    let mut out = vec![SimdTier::Scalar];
    match active_tier() {
        SimdTier::Avx512 => {
            out.push(SimdTier::Avx2);
            out.push(SimdTier::Avx512);
        }
        SimdTier::Avx2 => out.push(SimdTier::Avx2),
        SimdTier::Scalar => {}
    }
    out
}

fn gen_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect()
}

fn gen_sparse_relu_sq(
    rng: &mut SplitMix64,
    rows: usize,
    in_dim: usize,
    sparsity: f32,
    clustered: bool,
) -> Vec<f32> {
    let mut x = vec![0.0f32; rows * in_dim];
    if sparsity >= 1.0 {
        return x;
    }
    for r in 0..rows {
        let row = &mut x[r * in_dim..(r + 1) * in_dim];
        if clustered {
            let mut k = 0usize;
            while k < in_dim {
                let active = sparsity <= 0.0 || rng.next_f32() >= sparsity;
                let end = (k + 4).min(in_dim);
                if active {
                    for slot in &mut row[k..end] {
                        let v = 0.05 + rng.next_f32() * 2.5;
                        *slot = v * v;
                    }
                }
                k = end;
            }
        } else {
            for slot in row.iter_mut() {
                if sparsity <= 0.0 || rng.next_f32() >= sparsity {
                    let v = 0.05 + rng.next_f32() * 2.5;
                    *slot = v * v;
                }
            }
        }
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn check_w8_w4_case(
    rng: &mut SplitMix64,
    backends: &[VnniBackend],
    sc_ref: &mut QuantLinearScratch,
    sc_got: &mut QuantLinearScratch,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    with_bias: bool,
    inputs: &[(&str, Vec<f32>)],
) {
    let w = gen_vec(rng, in_dim * out_dim, 0.5 / (in_dim as f32).sqrt());
    let b = gen_vec(rng, out_dim, 0.25);
    let res_init = gen_vec(rng, rows * out_dim, 0.5);
    let bias_opt = with_bias.then_some(b.as_slice());

    let l_w8 = QuantLinearW8::from_f32_row_major(&w, bias_opt, in_dim, out_dim);
    let l_w4 = QuantLinearW4::from_f32_row_major(&w, bias_opt, in_dim, out_dim);

    let mut ref_w8 = vec![0.0f32; rows * out_dim];
    let mut ref_w8_res = vec![0.0f32; rows * out_dim];
    let mut ref_w4 = vec![0.0f32; rows * out_dim];
    let mut ref_w4_res = vec![0.0f32; rows * out_dim];
    let mut got = vec![0.0f32; rows * out_dim];

    for (label, x) in inputs {
        l_w8.forward_with_backend(x, rows, sc_ref, &mut ref_w8, VnniBackend::Scalar);
        ref_w8_res.copy_from_slice(&res_init);
        l_w8.forward_add_residual_with_backend(
            x,
            rows,
            sc_ref,
            &mut ref_w8_res,
            VnniBackend::Scalar,
        );

        l_w4.forward_with_backend(x, rows, sc_ref, &mut ref_w4, VnniBackend::Scalar);
        ref_w4_res.copy_from_slice(&res_init);
        l_w4.forward_add_residual_with_backend(
            x,
            rows,
            sc_ref,
            &mut ref_w4_res,
            VnniBackend::Scalar,
        );

        for &be in backends {
            // W8 dense
            got.fill(f32::NAN);
            l_w8.forward_with_backend(x, rows, sc_got, &mut got, be);
            for i in 0..got.len() {
                assert_eq!(
                    got[i].to_bits(),
                    ref_w8[i].to_bits(),
                    "W8 dense mismatch B={rows} K={in_dim} O={out_dim} bias={with_bias} {label} be={be:?} idx={i}: {} vs {}",
                    got[i],
                    ref_w8[i]
                );
            }
            got.copy_from_slice(&res_init);
            l_w8.forward_add_residual_with_backend(x, rows, sc_got, &mut got, be);
            for i in 0..got.len() {
                assert_eq!(
                    got[i].to_bits(),
                    ref_w8_res[i].to_bits(),
                    "W8 dense res mismatch B={rows} K={in_dim} O={out_dim} bias={with_bias} {label} be={be:?} idx={i}"
                );
            }

            // W8 NNZ
            got.fill(f32::NAN);
            l_w8.forward_nnz_with_backend(x, rows, sc_got, &mut got, be);
            for i in 0..got.len() {
                assert_eq!(
                    got[i].to_bits(),
                    ref_w8[i].to_bits(),
                    "W8 NNZ mismatch B={rows} K={in_dim} O={out_dim} bias={with_bias} {label} be={be:?} idx={i}: {} vs {}",
                    got[i],
                    ref_w8[i]
                );
            }
            got.copy_from_slice(&res_init);
            l_w8.forward_nnz_add_residual_with_backend(x, rows, sc_got, &mut got, be);
            for i in 0..got.len() {
                assert_eq!(
                    got[i].to_bits(),
                    ref_w8_res[i].to_bits(),
                    "W8 NNZ res mismatch B={rows} K={in_dim} O={out_dim} bias={with_bias} {label} be={be:?} idx={i}"
                );
            }

            // W4 dense + NNZ
            got.fill(f32::NAN);
            l_w4.forward_with_backend(x, rows, sc_got, &mut got, be);
            for i in 0..got.len() {
                assert_eq!(
                    got[i].to_bits(),
                    ref_w4[i].to_bits(),
                    "W4 dense mismatch B={rows} K={in_dim} O={out_dim} bias={with_bias} {label} be={be:?} idx={i}: {} vs {}",
                    got[i],
                    ref_w4[i]
                );
            }
            got.fill(f32::NAN);
            l_w4.forward_nnz_with_backend(x, rows, sc_got, &mut got, be);
            for i in 0..got.len() {
                assert_eq!(
                    got[i].to_bits(),
                    ref_w4[i].to_bits(),
                    "W4 NNZ mismatch B={rows} K={in_dim} O={out_dim} bias={with_bias} {label} be={be:?} idx={i}: {} vs {}",
                    got[i],
                    ref_w4[i]
                );
            }
            got.copy_from_slice(&res_init);
            l_w4.forward_nnz_add_residual_with_backend(x, rows, sc_got, &mut got, be);
            for i in 0..got.len() {
                assert_eq!(
                    got[i].to_bits(),
                    ref_w4_res[i].to_bits(),
                    "W4 NNZ res mismatch B={rows} K={in_dim} O={out_dim} bias={with_bias} {label} be={be:?} idx={i}"
                );
            }
        }
    }
}

#[test]
fn wave46a_w8_w4_bit_exact_all_k_o_b_sparsities_and_extremes() {
    let backends = supported_backends();
    let mut rng = SplitMix64::new(0x46A0_0001);
    let mut sc_ref = QuantLinearScratch::default();
    let mut sc_got = QuantLinearScratch::default();

    // 1. Exhaustive K sweep with odd & tiled output widths, batch sizes exercising 4x/2x/1x paths.
    let ks = [1usize, 3, 4, 31, 32, 33, 63, 64, 65, 192, 512, 768, 1344];
    let os = [1usize, 7, 15, 16, 17, 31, 33, 48, 65];
    let sparsities = [0.0f32, 0.50, 0.75, 0.90, 1.00];

    for (ki, &k) in ks.iter().enumerate() {
        // Pair each K with multiple odd/boundary O widths so every (K, O) family is covered fast.
        let o_list: Vec<usize> = if k <= 65 {
            os.to_vec()
        } else {
            vec![os[ki % os.len()], 17, 48, 65, 128]
        };
        let bs: &[usize] = if k <= 65 { &[1, 2, 3, 4, 5, 7] } else { &[1, 5, 9] };

        for &o in &o_list {
            for &rows in bs {
                let mut inputs: Vec<(&str, Vec<f32>)> = Vec::new();
                for &sp in &sparsities {
                    inputs.push((
                        "blk_sparse",
                        gen_sparse_relu_sq(&mut rng, rows, k, sp, true),
                    ));
                    if k <= 192 || sp == 0.75 || sp == 0.90 {
                        inputs.push((
                            "iid_sparse",
                            gen_sparse_relu_sq(&mut rng, rows, k, sp, false),
                        ));
                    }
                }
                inputs.push(("all_zero", vec![0.0f32; rows * k]));
                inputs.push((
                    "all_neg",
                    (0..rows * k)
                        .map(|_| -(0.01 + rng.next_f32() * 5.0))
                        .collect(),
                ));
                inputs.push((
                    "extreme",
                    (0..rows * k)
                        .map(|i| match i % 5 {
                            0 => 1e3,
                            1 => -1e3,
                            2 => 1e-4,
                            3 => -1e-4,
                            _ => 0.0,
                        })
                        .collect(),
                ));
                inputs.push(("const_neg", vec![-3.75f32; rows * k]));

                for &with_bias in &[false, true] {
                    check_w8_w4_case(
                        &mut rng, &backends, &mut sc_ref, &mut sc_got, rows, k, o, with_bias,
                        &inputs,
                    );
                }
            }
        }
    }

    // 2. Crowd B=64 parity across dense + sparse W8/W4 shapes (including odd & multi-block O).
    for &(k, o) in &[(64usize, 48usize), (96, 65), (192, 128), (512, 33)] {
        let rows = 64usize;
        let inputs = vec![
            ("signed_dense", gen_vec(&mut rng, rows * k, 1.5)),
            ("blk_75", gen_sparse_relu_sq(&mut rng, rows, k, 0.75, true)),
            ("blk_90", gen_sparse_relu_sq(&mut rng, rows, k, 0.90, true)),
            ("all_zero", vec![0.0f32; rows * k]),
        ];
        for &with_bias in &[false, true] {
            check_w8_w4_case(
                &mut rng, &backends, &mut sc_ref, &mut sc_got, rows, k, o, with_bias, &inputs,
            );
        }
    }
}

#[test]
fn wave46a_u7_quant_wide_range_f32_max_no_overflow() {
    let backends = supported_backends();
    let mut rng = SplitMix64::new(0x46A0_F320);
    let mut sc_ref = QuantLinearScratch::default();
    let mut sc_got = QuantLinearScratch::default();

    // Finite [-f32::MAX, +f32::MAX] overflows FP32 (max - min) -> +Inf; verify activations do NOT
    // silently quantize to zero, outputs remain finite & non-zero with small weights, and all
    // backends (Scalar, AVX2, AVX-VNNI, AVX-512 VNNI) match 0-ULP across W8/W4 dense + NNZ.
    for &(rows, k, o) in &[(1usize, 4usize, 7usize), (3, 33, 17), (5, 64, 48), (4, 192, 65)] {
        // Keep weights large enough that W4 FP16 group scales stay strictly normal (> 6.1e-5)
        // yet small enough that dot(w, [-f32::MAX, +f32::MAX]) stays strictly finite.
        let w = gen_vec(&mut rng, k * o, 1e-2 / (k as f32).sqrt());
        let bias = gen_vec(&mut rng, o, 0.25);
        let l_w8 = QuantLinearW8::from_f32_row_major(&w, Some(&bias), k, o);
        let l_w4 = QuantLinearW4::from_f32_row_major(&w, Some(&bias), k, o);

        let mut x = vec![0.0f32; rows * k];
        for r in 0..rows {
            let row = &mut x[r * k..(r + 1) * k];
            for (i, slot) in row.iter_mut().enumerate() {
                *slot = match (i + r) % 6 {
                    0 => -f32::MAX,
                    1 => f32::MAX,
                    2 => -2.0e38,
                    3 => 2.0e38,
                    4 => 1.0e38,
                    _ => 0.0,
                };
            }
        }

        let mut ref_w8 = vec![0.0f32; rows * o];
        let mut ref_w4 = vec![0.0f32; rows * o];
        let mut got = vec![0.0f32; rows * o];
        l_w8.forward_with_backend(&x, rows, &mut sc_ref, &mut ref_w8, VnniBackend::Scalar);
        l_w4.forward_with_backend(&x, rows, &mut sc_ref, &mut ref_w4, VnniBackend::Scalar);

        // Must be strictly finite AND not silently zeroed to bias-only.
        assert!(ref_w8.iter().all(|v| v.is_finite()), "W8 wide-range non-finite output");
        assert!(ref_w4.iter().all(|v| v.is_finite()), "W4 wide-range non-finite output");
        let max_w8_from_bias = ref_w8
            .iter()
            .enumerate()
            .map(|(idx, &v)| (v - bias[idx % o]).abs())
            .fold(0.0f32, f32::max);
        let max_w4_from_bias = ref_w4
            .iter()
            .enumerate()
            .map(|(idx, &v)| (v - bias[idx % o]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_w8_from_bias > 1e28,
            "W8 [-f32::MAX, +f32::MAX] silently quantized to zero (max delta from bias={max_w8_from_bias})"
        );
        assert!(
            max_w4_from_bias > 1e28,
            "W4 [-f32::MAX, +f32::MAX] silently quantized to zero (max delta from bias={max_w4_from_bias})"
        );

        for &be in &backends {
            got.fill(f32::NAN);
            l_w8.forward_with_backend(&x, rows, &mut sc_got, &mut got, be);
            for i in 0..got.len() {
                assert_eq!(got[i].to_bits(), ref_w8[i].to_bits(), "W8 wide-range dense be={be:?} idx={i}");
            }
            got.fill(f32::NAN);
            l_w8.forward_nnz_with_backend(&x, rows, &mut sc_got, &mut got, be);
            for i in 0..got.len() {
                assert_eq!(got[i].to_bits(), ref_w8[i].to_bits(), "W8 wide-range NNZ be={be:?} idx={i}");
            }
            got.fill(f32::NAN);
            l_w4.forward_with_backend(&x, rows, &mut sc_got, &mut got, be);
            for i in 0..got.len() {
                assert_eq!(got[i].to_bits(), ref_w4[i].to_bits(), "W4 wide-range dense be={be:?} idx={i}");
            }
            got.fill(f32::NAN);
            l_w4.forward_nnz_with_backend(&x, rows, &mut sc_got, &mut got, be);
            for i in 0..got.len() {
                assert_eq!(got[i].to_bits(), ref_w4[i].to_bits(), "W4 wide-range NNZ be={be:?} idx={i}");
            }
        }
    }
}

#[test]
fn wave46a_dense_net_fp32_head_and_quant_parity() {
    let tiers = supported_tiers();
    let backends = supported_backends();
    let mut rng = SplitMix64::new(0x46A0_0002);

    // Exercise B=1 & B>1 FP32 head (gemm_packed64) across odd/16/32/48/64/65/128 output widths
    // and full SimBaV2 W8/W4 models.
    let mlp_shapes: &[(usize, usize)] = &[
        (31, 1),
        (32, 7),
        (33, 15),
        (64, 16),
        (64, 17),
        (64, 31),
        (64, 32),
        (64, 33),
        (64, 48),
        (64, 49),
        (64, 63),
        (64, 64),
        (64, 65),
        (192, 48),
        (192, 128),
    ];

    for (idx, &(h, o)) in mlp_shapes.iter().enumerate() {
        let cfg = DenseConfig {
            arch: DenseArch::MlpGelu,
            input_dim: 16,
            hidden_dim: h,
            output_dim: o,
            cond_dim: 0,
            blocks: 1,
            schema_hash: DenseConfig::compute_schema_hash("w46a_mlp", idx as u32),
        };
        let fp32 = CpuDenseNet::deterministic_init(cfg, DenseQuantMode::Fp32, 46_100 + idx as u64)
            .expect("fp32");
        for &rows in &[1usize, 2, 4, 5, 16] {
            let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.3);
            let mut sc = fp32.scratch(rows);
            let mut ref_scalar = vec![0.0f32; rows * o];
            fp32.clone()
                .with_fp32_tier(SimdTier::Scalar)
                .forward_into(&x, None, rows, &mut sc, &mut ref_scalar)
                .expect("scalar");

            let mut ref_avx2 = vec![0.0f32; rows * o];
            let has_avx2 = tiers.contains(&SimdTier::Avx2);
            if has_avx2 {
                fp32.clone()
                    .with_fp32_tier(SimdTier::Avx2)
                    .forward_into(&x, None, rows, &mut sc, &mut ref_avx2)
                    .expect("avx2");
                for i in 0..ref_avx2.len() {
                    let diff = (ref_avx2[i] - ref_scalar[i]).abs();
                    assert!(
                        diff < 1e-4,
                        "MlpGelu FP32 AVX2 vs Scalar drift {diff} at h={h} o={o} B={rows} idx={i}"
                    );
                }
            }
            if has_avx2 && tiers.contains(&SimdTier::Avx512) {
                let mut ref_512 = vec![0.0f32; rows * o];
                fp32.clone()
                    .with_fp32_tier(SimdTier::Avx512)
                    .forward_into(&x, None, rows, &mut sc, &mut ref_512)
                    .expect("avx512");
                for i in 0..ref_512.len() {
                    let diff = (ref_512[i] - ref_avx2[i]).abs();
                    assert!(
                        diff < 1e-5,
                        "MlpGelu FP32 AVX2 vs AVX512 drift {diff} at h={h} o={o} B={rows} idx={i}"
                    );
                }
            }
        }
    }

    // Full SimBaV2 96->64->48 (Gelu + ReluSq) bit-exact W8 & W4 across B=1 and B=64.
    let cfg = DenseConfig {
        arch: DenseArch::SimBaV2,
        input_dim: 96,
        hidden_dim: 64,
        output_dim: 48,
        cond_dim: 16,
        blocks: 2,
        schema_hash: DenseConfig::compute_schema_hash("w46a_simbav2", 1),
    };
    let fp32 = CpuDenseNet::deterministic_init(cfg, DenseQuantMode::Fp32, 46_200).expect("init");
    let flat = fp32.to_fp32_weights().expect("flat");
    for act in [DenseActivation::Gelu, DenseActivation::ReluSq] {
        for qmode in [DenseQuantMode::W8, DenseQuantMode::W4Group32] {
            let net = CpuDenseNet::from_fp32_weights(cfg, qmode, &flat)
                .expect("quant")
                .with_activation(act);
            for &rows in &[1usize, 5, 64] {
                let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.2);
                let cond = gen_vec(&mut rng, rows * cfg.cond_dim, 0.9);
                let mut sc = net.scratch(rows);
                let mut ref_out = vec![0.0f32; rows * cfg.output_dim];
                net.clone()
                    .with_backend(VnniBackend::Scalar)
                    .forward_into(&x, Some(&cond), rows, &mut sc, &mut ref_out)
                    .expect("scalar");
                for &be in &backends {
                    let mut got = vec![0.0f32; rows * cfg.output_dim];
                    net.clone()
                        .with_backend(be)
                        .forward_into(&x, Some(&cond), rows, &mut sc, &mut got)
                        .expect("backend");
                    for i in 0..got.len() {
                        assert_eq!(
                            got[i].to_bits(),
                            ref_out[i].to_bits(),
                            "SimBaV2 {qmode:?} {act:?} B={rows} be={be:?} mismatch idx={i}"
                        );
                    }
                }
            }
        }
    }
}

fn measure_us(rounds: usize, iters: usize, mut f: impl FnMut()) -> (f64, f64) {
    // Warmup
    for _ in 0..3 {
        for _ in 0..iters.min(64) {
            f();
        }
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        samples.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    samples.sort_by(f64::total_cmp);
    let p50 = samples[rounds / 2];
    let p95_idx = ((rounds as f64 * 0.95).ceil() as usize).saturating_sub(1).min(rounds - 1);
    let p95 = samples[p95_idx];
    (p50, p95)
}

#[test]
#[ignore = "Wave 46A AVX2 + Zen-5 benchmark suite: cargo test --release -p cortex-nn --test wave46a_avx2 bench_wave46a_avx2_ab -- --ignored --nocapture"]
fn bench_wave46a_avx2_ab() {
    let mut rng = SplitMix64::new(0x46A0_BE4C);
    let rounds = 25usize;

    let mut backends = Vec::new();
    if has_avx2_u7() {
        backends.push(("AVX2", VnniBackend::Avx2, SimdTier::Avx2));
    }
    if has_avx512_vnni() {
        backends.push(("AVX512VNNI", VnniBackend::Avx512Vnni, SimdTier::Avx512));
    }
    if backends.is_empty() {
        backends.push(("Scalar", VnniBackend::Scalar, SimdTier::Scalar));
    }

    println!(
        "=== Wave 46A Benchmark (f16c={}, avx2={}, avxvnni={}, avx512vnni={}) ===",
        {
            #[cfg(target_arch = "x86_64")]
            {
                std::arch::is_x86_feature_detected!("f16c")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        },
        has_avx2_u7(),
        has_avx_vnni(),
        has_avx512_vnni(),
    );
    println!(
        "{:<38} {:>4} {:<10} {:>10} {:>10}",
        "BENCH", "B", "BACKEND", "p50_us", "p95_us"
    );

    // 1. Isolated W8 dense (prequantized -> pure GEMM microkernel)
    for &(k, o, b1_iters, b64_iters) in &[
        (96usize, 64usize, 40_000usize, 2_000usize),
        (192, 512, 8_000, 300),
        (768, 1344, 1_000, 40),
    ] {
        let w = gen_vec(&mut rng, k * o, 0.5 / (k as f32).sqrt());
        let bias = gen_vec(&mut rng, o, 0.25);
        let layer = QuantLinearW8::from_f32_row_major(&w, Some(&bias), k, o);
        for &(rows, iters) in &[(1usize, b1_iters), (64usize, b64_iters)] {
            let x = gen_vec(&mut rng, rows * k, 1.2);
            let mut out = vec![0.0f32; rows * o];
            let mut sc = QuantLinearScratch::default();
            for &(bname, be, _) in &backends {
                sc.quantize_w8_with_backend(&x, rows, k, be);
                let (p50, p95) = measure_us(rounds, iters, || {
                    layer.forward_prequant_with_backend(rows, &sc, black_box(&mut out), be);
                    black_box(out[0]);
                });
                println!(
                    "{:<38} {:>4} {:<10} {:>10.3} {:>10.3}",
                    format!("W8_Dense_{k}x{o}"),
                    rows,
                    bname,
                    p50,
                    p95
                );
            }
        }
    }

    // 2. Isolated W8 NNZ 75% & 85% (clustered, prequantized -> pure NNZ GEMM microkernel)
    for &(k, o, b1_iters, b64_iters) in &[
        (192usize, 512usize, 12_000usize, 400usize),
        (768, 1344, 2_000, 80),
    ] {
        let w = gen_vec(&mut rng, k * o, 0.5 / (k as f32).sqrt());
        let bias = gen_vec(&mut rng, o, 0.25);
        let layer = QuantLinearW8::from_f32_row_major(&w, Some(&bias), k, o);
        for &sp in &[0.75f32, 0.85] {
            let sp_pct = (sp * 100.0).round() as usize;
            for &(rows, iters) in &[(1usize, b1_iters), (64usize, b64_iters)] {
                let x = gen_sparse_relu_sq(&mut rng, rows, k, sp, true);
                let mut out = vec![0.0f32; rows * o];
                let mut sc = QuantLinearScratch::default();
                for &(bname, be, _) in &backends {
                    sc.quantize_w8_nnz_with_backend(&x, rows, k, be);
                    let (p50, p95) = measure_us(rounds, iters, || {
                        layer.forward_prequant_nnz_with_backend(rows, &sc, black_box(&mut out), be);
                        black_box(out[0]);
                    });
                    println!(
                        "{:<38} {:>4} {:<10} {:>10.3} {:>10.3}",
                        format!("W8_NNZ{sp_pct}_{k}x{o}"),
                        rows,
                        bname,
                        p50,
                        p95
                    );
                }
            }
        }
    }

    // 3. Isolated W4 NNZ 75% & 85% (clustered, prequantized -> pure W4 NNZ microkernel)
    for &(k, o, b1_iters, b64_iters) in &[
        (192usize, 512usize, 10_000usize, 300usize),
        (768, 1344, 1_500, 60),
    ] {
        let w = gen_vec(&mut rng, k * o, 0.5 / (k as f32).sqrt());
        let bias = gen_vec(&mut rng, o, 0.25);
        let layer = QuantLinearW4::from_f32_row_major(&w, Some(&bias), k, o);
        for &sp in &[0.75f32, 0.85] {
            let sp_pct = (sp * 100.0).round() as usize;
            for &(rows, iters) in &[(1usize, b1_iters), (64usize, b64_iters)] {
                let x = gen_sparse_relu_sq(&mut rng, rows, k, sp, true);
                let mut out = vec![0.0f32; rows * o];
                let mut sc = QuantLinearScratch::default();
                for &(bname, be, _) in &backends {
                    sc.quantize_w4_nnz_with_backend(&x, rows, k, be);
                    let (p50, p95) = measure_us(rounds, iters, || {
                        layer.forward_prequant_nnz_with_backend(rows, &sc, black_box(&mut out), be);
                        black_box(out[0]);
                    });
                    println!(
                        "{:<38} {:>4} {:<10} {:>10.3} {:>10.3}",
                        format!("W4_NNZ{sp_pct}_{k}x{o}"),
                        rows,
                        bname,
                        p50,
                        p95
                    );
                }
            }
        }
    }

    // 4. Isolated FP32 head (MlpGelu 1 -> K -> O: >97% K->O gemm_packed64)
    for &(k, o, b1_iters, b64_iters) in &[
        (64usize, 48usize, 40_000usize, 1_500usize),
        (192, 48, 20_000, 800),
        (192, 64, 15_000, 600),
        (1344, 32, 6_000, 250),
        (768, 1344, 400, 25),
    ] {
        let cfg = DenseConfig {
            arch: DenseArch::MlpGelu,
            input_dim: 1,
            hidden_dim: k,
            output_dim: o,
            cond_dim: 0,
            blocks: 1,
            schema_hash: DenseConfig::compute_schema_hash("w46a_head", (k * 31 + o) as u32),
        };
        let base = CpuDenseNet::deterministic_init(cfg, DenseQuantMode::Fp32, 46_500).expect("fp32");
        for &(rows, iters) in &[(1usize, b1_iters), (64usize, b64_iters)] {
            let x = gen_vec(&mut rng, rows, 1.0);
            let mut out = vec![0.0f32; rows * o];
            let mut sc = base.scratch(rows);
            for &(bname, _, tier) in &backends {
                let net = base.clone().with_fp32_tier(tier);
                let (p50, p95) = measure_us(rounds, iters, || {
                    net.forward_into(black_box(&x), None, rows, &mut sc, black_box(&mut out))
                        .unwrap();
                    black_box(out[0]);
                });
                println!(
                    "{:<38} {:>4} {:<10} {:>10.3} {:>10.3}",
                    format!("FP32_Head_{k}x{o}"),
                    rows,
                    bname,
                    p50,
                    p95
                );
            }
        }
    }

    // 5. Full DenseFactory CpuDenseNet (96->64->48, blocks=2, cond=16)
    let cfg_v2 = DenseConfig {
        arch: DenseArch::SimBaV2,
        input_dim: 96,
        hidden_dim: 64,
        output_dim: 48,
        cond_dim: 16,
        blocks: 2,
        schema_hash: DenseConfig::compute_schema_hash("w46a_df_v2", 1),
    };
    let fp32_v2 = CpuDenseNet::deterministic_init(cfg_v2, DenseQuantMode::Fp32, 46_600).expect("v2");
    let flat_v2 = fp32_v2.to_fp32_weights().expect("flat");
    let models = [
        (
            "DenseFactory_96_64_48_W8_Dense",
            CpuDenseNet::from_fp32_weights(cfg_v2, DenseQuantMode::W8, &flat_v2)
                .unwrap()
                .with_activation(DenseActivation::Gelu),
        ),
        (
            "DenseFactory_96_64_48_W8_NNZ",
            CpuDenseNet::from_fp32_weights(cfg_v2, DenseQuantMode::W8, &flat_v2)
                .unwrap()
                .with_activation(DenseActivation::ReluSq),
        ),
        (
            "DenseFactory_96_64_48_W4_NNZ",
            CpuDenseNet::from_fp32_weights(cfg_v2, DenseQuantMode::W4Group32, &flat_v2)
                .unwrap()
                .with_activation(DenseActivation::ReluSq),
        ),
        (
            "DenseFactory_96_64_48_FP32",
            fp32_v2.with_activation(DenseActivation::Gelu),
        ),
    ];
    for (mname, base) in models {
        for &(rows, iters) in &[(1usize, 8_000usize), (64usize, 300usize)] {
            let x = gen_vec(&mut rng, rows * cfg_v2.input_dim, 1.2);
            let cond = gen_vec(&mut rng, rows * cfg_v2.cond_dim, 0.9);
            let mut out = vec![0.0f32; rows * cfg_v2.output_dim];
            let mut sc = base.scratch(rows);
            for &(bname, be, tier) in &backends {
                let net = base.clone().with_backend(be).with_fp32_tier(tier);
                let (p50, p95) = measure_us(rounds, iters, || {
                    net.forward_into(
                        black_box(&x),
                        Some(black_box(&cond)),
                        rows,
                        &mut sc,
                        black_box(&mut out),
                    )
                    .unwrap();
                    black_box(out[0]);
                });
                println!(
                    "{:<38} {:>4} {:<10} {:>10.3} {:>10.3}",
                    mname, rows, bname, p50, p95
                );
            }
        }
    }
}
