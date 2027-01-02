//! Wave 46B verification & interleaved Zen-5 benchmark suite for bounded working-set
//! 4-row strip streaming in `CpuSpatial2dNet`:
//! - 100% `to_bits()` bit-exact parity against unchunked full-frame reference across all
//!   edge shapes, batches, channels, FiLM conditioning, boundaries, step modes, and precisions
//! - Exact `Spatial2dScratch::ram_bytes()` reduction proof (`26 MiB -> ~4.47 MiB`, `-82.8%`)
//! - 256-step finite-volume mass conservation (`< 1e-5` relative drift)
//! - Counting `#[global_allocator]` `--release` zero-alloc proof (`0 allocs / 0 bytes`)
//! - 2-run interleaved full-frame vs 4-row strip streaming benchmark (`#[ignore]`)

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cortex_env::SplitMix64;
use cortex_nn::spatial2d::Spatial2dStepMode;
use cortex_nn::{
    CpuSpatial2dNet, SimdTier, Spatial2dBoundary, Spatial2dConfig, Spatial2dQuantMode,
    Spatial2dScratch, VnniBackend, has_avx2_u7, has_avx512_vnni, has_avx_vnni,
};

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

fn record_alloc(bytes: usize) {
    let _ = TRACK.try_with(|cell| {
        if let Some((cnt, tot)) = cell.get() {
            cell.set(Some((cnt + 1, tot + bytes)));
        }
    });
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn make_cfg(
    channels: usize,
    blocks: usize,
    cond_dim: usize,
    boundary: Spatial2dBoundary,
    step_mode: Spatial2dStepMode,
) -> Spatial2dConfig {
    let mut cfg = Spatial2dConfig {
        channels,
        blocks,
        cond_dim,
        boundary,
        step_mode,
        schema_hash: 0,
    };
    cfg.schema_hash = cfg.compute_schema_hash("wave46b");
    cfg
}

fn make_active_weights(cfg: &Spatial2dConfig, seed: u64, pw_scale: f32) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let c = cfg.channels;
    let mut flat = Vec::with_capacity(cfg.param_count());
    if cfg.cond_dim > 0 {
        let film_out = cfg.blocks * 2 * c;
        let f_bound = 0.25 / (cfg.cond_dim as f32).sqrt();
        for _ in 0..(cfg.cond_dim * film_out) {
            flat.push((rng.next_f32() * 2.0 - 1.0) * f_bound);
        }
        for _ in 0..film_out {
            flat.push((rng.next_f32() * 2.0 - 1.0) * 0.1);
        }
    }
    let dw_bound = 0.35;
    for blk_idx in 0..cfg.blocks {
        let out_c = if cfg.step_mode == Spatial2dStepMode::ConservativeFlux
            && blk_idx + 1 == cfg.blocks
        {
            4 * c
        } else {
            c
        };
        let pw_bound = pw_scale / (c as f32).sqrt();
        for _ in 0..(9 * c) {
            flat.push((rng.next_f32() * 2.0 - 1.0) * dw_bound);
        }
        for _ in 0..c {
            flat.push((rng.next_f32() * 2.0 - 1.0) * 0.05);
        }
        for _ in 0..(c * out_c) {
            flat.push((rng.next_f32() * 2.0 - 1.0) * pw_bound);
        }
        for _ in 0..out_c {
            flat.push((rng.next_f32() * 2.0 - 1.0) * 0.05);
        }
    }
    assert_eq!(flat.len(), cfg.param_count());
    flat
}

fn gen_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect()
}

fn assert_bit_exact(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "{ctx}: non-finite at idx {i}: stream={x}, ref={y}"
        );
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{ctx}: bit mismatch at idx {i}: stream={x} (0x{:08x}) != ref={y} (0x{:08x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

fn max_rel_mass_drift(init: &[f32], cur: &[f32], b: usize, h: usize, w: usize, c: usize) -> f64 {
    let hw = h * w;
    let img = hw * c;
    let mut max_rel = 0.0f64;
    for bi in 0..b {
        for ch in 0..c {
            let mut m0 = 0.0f64;
            let mut mt = 0.0f64;
            for p in 0..hw {
                let idx = bi * img + p * c + ch;
                assert!(init[idx].is_finite() && cur[idx].is_finite());
                m0 += init[idx] as f64;
                mt += cur[idx] as f64;
            }
            let denom = m0.abs().max(1e-6);
            max_rel = max_rel.max((mt - m0).abs() / denom);
        }
    }
    max_rel
}

fn supported_simd_tiers() -> Vec<SimdTier> {
    let mut tiers = vec![SimdTier::Scalar];
    for t in [SimdTier::Avx2, SimdTier::Avx512] {
        if t.is_supported_on_host() {
            tiers.push(t);
        }
    }
    tiers
}

fn supported_vnni_backends() -> Vec<VnniBackend> {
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

#[test]
fn wave46b_bitwise_parity_all_shapes_modes_precisions() {
    let shapes = [
        (1usize, 1usize),
        (1, 9),
        (9, 1),
        (2, 2),
        (3, 5),
        (4, 4),
        (5, 3),
        (5, 7),
        (7, 13),
        (9, 8),
        (16, 16),
    ];
    let channels = [3usize, 8, 16, 32, 64];
    let batches = [1usize, 3];
    let conds = [0usize, 8];
    let boundaries = [Spatial2dBoundary::ZeroPad, Spatial2dBoundary::ClampEdge];
    let step_modes = [
        Spatial2dStepMode::DirectResidual,
        Spatial2dStepMode::ConservativeFlux,
    ];
    let quants = [
        Spatial2dQuantMode::Fp32,
        Spatial2dQuantMode::PointwiseW8,
        Spatial2dQuantMode::PointwiseW4,
    ];

    let mut rng = SplitMix64::new(46_200);
    let mut checked_cases = 0usize;

    for &step_mode in &step_modes {
        for &boundary in &boundaries {
            for &cond_dim in &conds {
                for &c in &channels {
                    for &blocks in &[1usize, 2] {
                        let cfg = make_cfg(c, blocks, cond_dim, boundary, step_mode);
                        let weights = make_active_weights(
                            &cfg,
                            46_201 + (c as u64) * 31 + (blocks as u64) * 7 + (cond_dim as u64),
                            0.25,
                        );
                        for &quant in &quants {
                            let net = CpuSpatial2dNet::from_fp32_weights(cfg, &weights, quant)
                                .expect("build net");
                            // Reuse one streaming scratch across varying shapes to verify dynamic resize safety.
                            let mut sc_stream = net.scratch();
                            let mut sc_full = net.scratch();

                            for &b in &batches {
                                let cond = (cond_dim > 0).then(|| gen_vec(&mut rng, b * cond_dim, 0.8));
                                for &(h, w) in &shapes {
                                    // Keep test runtime crisp while covering every shape on every axis:
                                    // full cartesian on C in {3, 16, 64}; sample shapes on C in {8, 32}
                                    if matches!(c, 8 | 32)
                                        && !matches!(
                                            (h, w),
                                            (1, 1) | (1, 9) | (9, 1) | (4, 4) | (5, 7) | (9, 8) | (16, 16)
                                        )
                                    {
                                        continue;
                                    }
                                    let x = gen_vec(&mut rng, b * h * w * c, 1.0);
                                    let mut out_stream = vec![f32::NAN; x.len()];
                                    let mut out_ref = vec![f32::NAN; x.len()];

                                    net.forward_into(
                                        &x,
                                        b,
                                        h,
                                        w,
                                        cond.as_deref(),
                                        &mut out_stream,
                                        &mut sc_stream,
                                    )
                                    .expect("stream forward");
                                    net.forward_into_full_frame_ref(
                                        &x,
                                        b,
                                        h,
                                        w,
                                        cond.as_deref(),
                                        &mut out_ref,
                                        &mut sc_full,
                                    )
                                    .expect("full-frame ref forward");

                                    let ctx = format!(
                                        "{step_mode:?} {boundary:?} {quant:?} blk={blocks} cond={cond_dim} B={b} {h}x{w}x{c}"
                                    );
                                    assert_bit_exact(&out_stream, &out_ref, &ctx);
                                    checked_cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Explicit SIMD tier & VNNI backend matrix on strip-crossing shapes.
    for &step_mode in &step_modes {
        for &c in &[3usize, 16] {
            let cfg = make_cfg(c, 2, 8, Spatial2dBoundary::ClampEdge, step_mode);
            let weights = make_active_weights(&cfg, 46_999 + c as u64, 0.25);
            let (b, h, w) = (2usize, 9usize, 8usize);
            let x = gen_vec(&mut rng, b * h * w * c, 1.0);
            let cond = gen_vec(&mut rng, b * 8, 0.7);

            for tier in supported_simd_tiers() {
                let net = CpuSpatial2dNet::from_fp32_weights(cfg, &weights, Spatial2dQuantMode::Fp32)
                    .unwrap()
                    .with_fp32_tier(tier);
                let mut out_s = vec![0.0f32; x.len()];
                let mut out_r = vec![0.0f32; x.len()];
                let mut sc_s = net.scratch_for(b, h, w);
                let mut sc_r = net.scratch();
                net.forward_into(&x, b, h, w, Some(&cond), &mut out_s, &mut sc_s)
                    .unwrap();
                net.forward_into_full_frame_ref(&x, b, h, w, Some(&cond), &mut out_r, &mut sc_r)
                    .unwrap();
                assert_bit_exact(&out_s, &out_r, &format!("tier={tier:?} {step_mode:?} C={c}"));
                checked_cases += 1;
            }

            for &q in &[Spatial2dQuantMode::PointwiseW8, Spatial2dQuantMode::PointwiseW4] {
                for backend in supported_vnni_backends() {
                    let net = CpuSpatial2dNet::from_fp32_weights(cfg, &weights, q)
                        .unwrap()
                        .with_backend(backend);
                    let mut out_s = vec![0.0f32; x.len()];
                    let mut out_r = vec![0.0f32; x.len()];
                    let mut sc_s = net.scratch_for(b, h, w);
                    let mut sc_r = net.scratch();
                    net.forward_into(&x, b, h, w, Some(&cond), &mut out_s, &mut sc_s)
                        .unwrap();
                    net.forward_into_full_frame_ref(&x, b, h, w, Some(&cond), &mut out_r, &mut sc_r)
                        .unwrap();
                    assert_bit_exact(
                        &out_s,
                        &out_r,
                        &format!("backend={backend:?} {q:?} {step_mode:?} C={c}"),
                    );
                    checked_cases += 1;
                }
            }
        }
    }

    // Zero-element edge cases must succeed cleanly without allocating or panicking.
    let cfg0 = make_cfg(16, 2, 0, Spatial2dBoundary::ZeroPad, Spatial2dStepMode::ConservativeFlux);
    let net0 = CpuSpatial2dNet::deterministic_init(cfg0, Spatial2dQuantMode::PointwiseW8, 7).unwrap();
    let mut sc0 = Spatial2dScratch::for_shape(&cfg0, Spatial2dQuantMode::PointwiseW8, 0, 16, 16);
    assert_eq!(sc0.ram_bytes(), 0);
    net0.forward_into(&[], 0, 16, 16, None, &mut [], &mut sc0).unwrap();
    net0.forward_into(&[], 1, 0, 16, None, &mut [], &mut sc0).unwrap();
    net0.forward_into(&[], 1, 16, 0, None, &mut [], &mut sc0).unwrap();
    assert_eq!(sc0.ram_bytes(), 0);

    eprintln!("[wave46b parity] verified {checked_cases} cases with 0-bit (to_bits) mismatch");
}

#[test]
fn wave47b_fused_dw_and_simd_tier_0ulp_parity() {
    let mut rng = SplitMix64::new(47_200);
    let tiers = supported_simd_tiers();
    let heights = [5usize, 7, 17];
    let mut checked = 0usize;

    for &step_mode in &[
        Spatial2dStepMode::DirectResidual,
        Spatial2dStepMode::ConservativeFlux,
    ] {
        for &boundary in &[Spatial2dBoundary::ZeroPad, Spatial2dBoundary::ClampEdge] {
            for &blocks in &[1usize, 2, 3] {
                let cfg = make_cfg(16, blocks, 8, boundary, step_mode);
                let weights = make_active_weights(
                    &cfg,
                    47_201 + (blocks as u64) * 19 + (step_mode.to_u8() as u64) * 97,
                    0.2,
                );
                for &quant in &[
                    Spatial2dQuantMode::Fp32,
                    Spatial2dQuantMode::PointwiseW8,
                    Spatial2dQuantMode::PointwiseW4,
                ] {
                    let base = CpuSpatial2dNet::from_fp32_weights(cfg, &weights, quant).unwrap();
                    for &tier in &tiers {
                        let net = base.clone().with_fp32_tier(tier);
                        let mut sc_s = net.scratch();
                        let mut sc_r = net.scratch();
                        for &h in &heights {
                            let (b, w, c) = (2usize, 8usize, 16usize);
                            let x = gen_vec(&mut rng, b * h * w * c, 1.0);
                            let cond = gen_vec(&mut rng, b * 8, 0.7);
                            let mut out_s = vec![f32::NAN; x.len()];
                            let mut out_r = vec![f32::NAN; x.len()];
                            net.forward_into(&x, b, h, w, Some(&cond), &mut out_s, &mut sc_s)
                                .unwrap();
                            net.forward_into_full_frame_ref(
                                &x,
                                b,
                                h,
                                w,
                                Some(&cond),
                                &mut out_r,
                                &mut sc_r,
                            )
                            .unwrap();
                            assert_bit_exact(
                                &out_s,
                                &out_r,
                                &format!(
                                    "wave47b {tier:?} {step_mode:?} {boundary:?} {quant:?} blk={blocks} {h}x{w}x{c}"
                                ),
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    eprintln!("[wave47b parity] verified {checked} fused-DW + SIMD-tier cases with 0-bit mismatch");
}

#[test]
fn wave46b_ram_bytes_reduction_proof() {
    const MIB: f64 = (1024 * 1024) as f64;
    let cases = [
        (256usize, 256usize, 16usize),
        (64, 64, 64),
        (64, 64, 32),
        (32, 32, 16),
    ];

    eprintln!("\n=== Wave 46B Spatial2dScratch ram_bytes() Before (Full-Frame) vs After (4-Row Strip) ===");
    eprintln!(
        "{:<10} | {:<16} | {:<11} | {:>10} | {:>10} | {:>8}",
        "Shape", "StepMode", "Quant", "Full MiB", "Strip MiB", "Delta"
    );

    for (h, w, c) in cases {
        let mut rng = SplitMix64::new(46_300 + (h * w * c) as u64);
        let x = gen_vec(&mut rng, h * w * c, 0.5);
        let mut out = vec![0.0f32; x.len()];

        for (step_label, step_mode) in [
            ("DirectResidual", Spatial2dStepMode::DirectResidual),
            ("ConservativeFlux", Spatial2dStepMode::ConservativeFlux),
        ] {
            let cfg = make_cfg(c, 2, 0, Spatial2dBoundary::ZeroPad, step_mode);
            for (q_label, quant) in [
                ("FP32", Spatial2dQuantMode::Fp32),
                ("PointwiseW8", Spatial2dQuantMode::PointwiseW8),
                ("PointwiseW4", Spatial2dQuantMode::PointwiseW4),
            ] {
                let net = CpuSpatial2dNet::deterministic_init(cfg, quant, 46_301).unwrap();
                let mut sc_full = net.scratch();
                let mut sc_stream = net.scratch();
                let sc_pre = net.scratch_for(1, h, w);

                net.forward_into_full_frame_ref(&x, 1, h, w, None, &mut out, &mut sc_full)
                    .unwrap();
                net.forward_into(&x, 1, h, w, None, &mut out, &mut sc_stream)
                    .unwrap();

                // Pre-allocated scratch_for() must match lazy warmed scratch() capacity exactly.
                assert_eq!(
                    sc_pre.ram_bytes(),
                    sc_stream.ram_bytes(),
                    "scratch_for() mismatch on {h}x{w}x{c} {step_label} {q_label}"
                );

                let full_b = sc_full.ram_bytes();
                let strip_b = sc_stream.ram_bytes();
                let pct = (strip_b as f64 - full_b as f64) / (full_b as f64) * 100.0;
                eprintln!(
                    "{:<10} | {:<16} | {:<11} | {:>10.3} | {:>10.3} | {:>+7.1}%",
                    format!("{h}x{w}x{c}"),
                    step_label,
                    q_label,
                    full_b as f64 / MIB,
                    strip_b as f64 / MIB,
                    pct
                );

                assert!(
                    strip_b < full_b,
                    "expected strip scratch < full scratch on {h}x{w}x{c} {step_label} {q_label}: {strip_b} vs {full_b}"
                );

                if h == 256
                    && w == 256
                    && c == 16
                    && step_mode == Spatial2dStepMode::ConservativeFlux
                {
                    if quant == Spatial2dQuantMode::Fp32 {
                        assert_eq!(full_b, 20 * 1024 * 1024);
                        assert!(
                            strip_b <= 5 * 1024 * 1024,
                            "256x256x16 Flux FP32 scratch exceeded 5 MiB: {strip_b}"
                        );
                    } else {
                        assert_eq!(full_b, 26 * 1024 * 1024);
                        assert!(
                            strip_b <= 5 * 1024 * 1024,
                            "256x256x16 Flux {q_label} scratch exceeded 5 MiB: {strip_b}"
                        );
                        let reduction = 1.0 - (strip_b as f64 / full_b as f64);
                        assert!(
                            reduction >= 0.80,
                            "expected >= 80% scratch reduction on 256x256x16 Flux {q_label}, got {:.2}%",
                            reduction * 100.0
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn wave46b_256step_mass_conservation() {
    let mut rng = SplitMix64::new(46_400);
    let mut worst_drift = 0.0f64;

    for &(b, h, w, c, blocks) in &[(2usize, 16usize, 16usize, 16usize, 2usize), (2, 13, 19, 7, 1)] {
        for &boundary in &[Spatial2dBoundary::ZeroPad, Spatial2dBoundary::ClampEdge] {
            let cfg = make_cfg(c, blocks, 8, boundary, Spatial2dStepMode::ConservativeFlux);
            // Small PW scale keeps 256-step rollout bounded & numerically well-conditioned.
            let weights = make_active_weights(&cfg, 46_401 + c as u64, 0.03);
            let cond = gen_vec(&mut rng, b * 8, 0.5);
            // Positive-mean initial field so total mass M(0) is well-conditioned for relative error.
            let x0: Vec<f32> = (0..b * h * w * c)
                .map(|_| 0.5 + rng.next_f32())
                .collect();

            for &quant in &[
                Spatial2dQuantMode::Fp32,
                Spatial2dQuantMode::PointwiseW8,
                Spatial2dQuantMode::PointwiseW4,
            ] {
                let net = CpuSpatial2dNet::from_fp32_weights(cfg, &weights, quant).unwrap();
                let mut cur = x0.clone();
                let mut next = vec![0.0f32; x0.len()];
                let mut sc = net.scratch_for(b, h, w);

                let mut ref_cur = x0.clone();
                let mut ref_next = vec![0.0f32; x0.len()];
                let mut sc_ref = net.scratch();

                for _step in 0..256 {
                    net.forward_into(&cur, b, h, w, Some(&cond), &mut next, &mut sc)
                        .unwrap();
                    core::mem::swap(&mut cur, &mut next);

                    net.forward_into_full_frame_ref(
                        &ref_cur,
                        b,
                        h,
                        w,
                        Some(&cond),
                        &mut ref_next,
                        &mut sc_ref,
                    )
                    .unwrap();
                    core::mem::swap(&mut ref_cur, &mut ref_next);
                }

                assert_bit_exact(
                    &cur,
                    &ref_cur,
                    &format!("256-step rollout {boundary:?} {quant:?} {h}x{w}x{c}"),
                );
                let drift = max_rel_mass_drift(&x0, &cur, b, h, w, c);
                worst_drift = worst_drift.max(drift);
                assert!(
                    drift < 1e-5,
                    "256-step mass drift {drift:.3e} >= 1e-5 for {boundary:?} {quant:?} {h}x{w}x{c}"
                );
            }
        }
    }

    eprintln!("[wave46b 256-step conservation] max_rel_mass_drift={worst_drift:.3e} (< 1e-5)");
}

fn check_zero_alloc_case(
    shape: (usize, usize, usize, usize),
    cond_dim: usize,
    boundary: Spatial2dBoundary,
    step_mode: Spatial2dStepMode,
    quant: Spatial2dQuantMode,
    prealloc: bool,
) {
    let (b, h, w, c) = shape;
    let cfg = make_cfg(c, 2, cond_dim, boundary, step_mode);
    let net = CpuSpatial2dNet::deterministic_init(cfg, quant, 46_500 + c as u64).unwrap();
    let mut rng = SplitMix64::new(46_501);
    let x = gen_vec(&mut rng, b * h * w * c, 1.0);
    let cond = (cond_dim > 0).then(|| gen_vec(&mut rng, b * cond_dim, 0.5));
    let mut out = vec![0.0f32; x.len()];

    let mut scratch = if prealloc {
        net.scratch_for(b, h, w)
    } else {
        let mut sc = net.scratch();
        net.forward_into(&x, b, h, w, cond.as_deref(), &mut out, &mut sc)
            .unwrap();
        sc
    };

    TRACK.with(|cell| cell.set(Some((0, 0))));
    let mut sink = 0.0f32;
    let iters = if h >= 256 { 2 } else { 4 };
    for _ in 0..iters {
        net.forward_into(
            black_box(&x),
            b,
            h,
            w,
            cond.as_deref().map(black_box),
            &mut out,
            &mut scratch,
        )
        .unwrap();
        sink += black_box(out[0]) + black_box(out[out.len() - 1]);
    }
    let (allocs, bytes) = TRACK.with(|cell| cell.replace(None).unwrap());
    assert!(sink.is_finite());
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "expected (0 allocs, 0 bytes) for B={b} {h}x{w}x{c} cond={cond_dim} {boundary:?} {step_mode:?} {quant:?} prealloc={prealloc}, got ({allocs}, {bytes})"
    );
}

#[test]
fn wave46b_zero_alloc_all_modes_and_256x256() {
    for &step_mode in &[
        Spatial2dStepMode::DirectResidual,
        Spatial2dStepMode::ConservativeFlux,
    ] {
        for &quant in &[
            Spatial2dQuantMode::Fp32,
            Spatial2dQuantMode::PointwiseW8,
            Spatial2dQuantMode::PointwiseW4,
        ] {
            for &prealloc in &[false, true] {
                // Full 256x256x16 zero-alloc verification (both scratch_for and lazy warmed).
                check_zero_alloc_case(
                    (1, 256, 256, 16),
                    8,
                    Spatial2dBoundary::ZeroPad,
                    step_mode,
                    quant,
                    prealloc,
                );
            }
            // Edge shapes, odd channels, B > 1, ClampEdge.
            for &(b, h, w, c, cond_dim, boundary) in &[
                (1usize, 1usize, 1usize, 3usize, 0usize, Spatial2dBoundary::ZeroPad),
                (1, 1, 9, 8, 8, Spatial2dBoundary::ClampEdge),
                (1, 9, 1, 16, 0, Spatial2dBoundary::ZeroPad),
                (3, 5, 7, 3, 8, Spatial2dBoundary::ClampEdge),
                (2, 9, 8, 32, 8, Spatial2dBoundary::ZeroPad),
            ] {
                check_zero_alloc_case((b, h, w, c), cond_dim, boundary, step_mode, quant, true);
            }
        }
    }
}

fn percentile_ms(samples: &mut [f64], p: f64) -> f64 {
    samples.sort_by(f64::total_cmp);
    let idx = (((samples.len() - 1) as f64) * p).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

#[test]
#[ignore = "Release Zen-5 2-run interleaved A/B benchmark (run with RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn --test wave46b_spatial_stream -- --ignored --nocapture)"]
fn bench_wave46b_spatial_stream() {
    const MIB: f64 = (1024 * 1024) as f64;
    let mut rng = SplitMix64::new(46_900);
    let shapes = [
        (32usize, 32usize, 16usize, 80usize),
        (64, 64, 32, 40),
        (64, 64, 64, 24),
        (256, 256, 16, 16),
    ];

    eprintln!(
        "\n=== Wave 46B 2-Run Interleaved Zen-5 Benchmark (Full-Frame vs 4-Row Strip, blocks=2, cond=8, ZeroPad, B=1) ==="
    );
    eprintln!(
        "{:<10} | {:<16} | {:<11} | {:>9} | {:>9} | {:>9} | {:>9} | {:>8} | {:>9} | {:>9}",
        "Shape",
        "StepMode",
        "Quant",
        "Full p50",
        "Strm p50",
        "Full p95",
        "Strm p95",
        "p50 d%",
        "Full MiB",
        "Strm MiB"
    );

    for (h, w, c, samples) in shapes {
        let x = gen_vec(&mut rng, h * w * c, 1.0);
        let cond = gen_vec(&mut rng, 8, 0.5);
        let mut out_full = vec![0.0f32; x.len()];
        let mut out_stream = vec![0.0f32; x.len()];

        for (step_label, step_mode) in [
            ("DirectResidual", Spatial2dStepMode::DirectResidual),
            ("ConservativeFlux", Spatial2dStepMode::ConservativeFlux),
        ] {
            let cfg = make_cfg(c, 2, 8, Spatial2dBoundary::ZeroPad, step_mode);
            let weights = make_active_weights(&cfg, 46_901 + c as u64, 0.25);

            for (q_label, quant) in [
                ("FP32", Spatial2dQuantMode::Fp32),
                ("PointwiseW8", Spatial2dQuantMode::PointwiseW8),
                ("PointwiseW4", Spatial2dQuantMode::PointwiseW4),
            ] {
                let net = CpuSpatial2dNet::from_fp32_weights(cfg, &weights, quant).unwrap();
                let mut sc_full = net.scratch();
                let mut sc_stream = net.scratch();

                // Warmup + verify bit-exact parity before timing.
                for _ in 0..4 {
                    net.forward_into_full_frame_ref(
                        &x,
                        1,
                        h,
                        w,
                        Some(&cond),
                        &mut out_full,
                        &mut sc_full,
                    )
                    .unwrap();
                    net.forward_into(&x, 1, h, w, Some(&cond), &mut out_stream, &mut sc_stream)
                        .unwrap();
                }
                assert_bit_exact(
                    &out_stream,
                    &out_full,
                    &format!("bench {h}x{w}x{c} {step_label} {q_label}"),
                );

                let mut full_run_p50 = [0.0f64; 2];
                let mut strm_run_p50 = [0.0f64; 2];
                let mut full_run_p95 = [0.0f64; 2];
                let mut strm_run_p95 = [0.0f64; 2];
                let mut t_full = vec![0.0f64; samples];
                let mut t_strm = vec![0.0f64; samples];
                let half_s = samples / 2;

                // 2 runs of A-B-B-A block interleaving: cancels thermal/turbo drift while
                // keeping each variant in its own steady-state cache (no artificial cross-eviction).
                for run in 0..2 {
                    let mut sink = 0.0f32;
                    let order = if run == 0 {
                        [false, true, true, false]
                    } else {
                        [true, false, false, true]
                    };
                    let mut f_idx = 0usize;
                    let mut s_idx = 0usize;
                    for is_stream in order {
                        if is_stream {
                            for _ in 0..2 {
                                net.forward_into(
                                    black_box(&x),
                                    1,
                                    h,
                                    w,
                                    Some(black_box(&cond)),
                                    &mut out_stream,
                                    &mut sc_stream,
                                )
                                .unwrap();
                            }
                            for _ in 0..half_s {
                                let t1 = Instant::now();
                                net.forward_into(
                                    black_box(&x),
                                    1,
                                    h,
                                    w,
                                    Some(black_box(&cond)),
                                    &mut out_stream,
                                    &mut sc_stream,
                                )
                                .unwrap();
                                t_strm[s_idx] = t1.elapsed().as_secs_f64() * 1000.0;
                                s_idx += 1;
                                sink += black_box(out_stream[0]);
                            }
                        } else {
                            for _ in 0..2 {
                                net.forward_into_full_frame_ref(
                                    black_box(&x),
                                    1,
                                    h,
                                    w,
                                    Some(black_box(&cond)),
                                    &mut out_full,
                                    &mut sc_full,
                                )
                                .unwrap();
                            }
                            for _ in 0..half_s {
                                let t0 = Instant::now();
                                net.forward_into_full_frame_ref(
                                    black_box(&x),
                                    1,
                                    h,
                                    w,
                                    Some(black_box(&cond)),
                                    &mut out_full,
                                    &mut sc_full,
                                )
                                .unwrap();
                                t_full[f_idx] = t0.elapsed().as_secs_f64() * 1000.0;
                                f_idx += 1;
                                sink += black_box(out_full[0]);
                            }
                        }
                    }
                    assert!(sink.is_finite());
                    full_run_p50[run] = percentile_ms(&mut t_full, 0.50);
                    strm_run_p50[run] = percentile_ms(&mut t_strm, 0.50);
                    full_run_p95[run] = percentile_ms(&mut t_full, 0.95);
                    strm_run_p95[run] = percentile_ms(&mut t_strm, 0.95);
                }

                // Report median (mean of 2 runs) for p50/p95 + per-run breakdown.
                let f_p50 = 0.5 * (full_run_p50[0] + full_run_p50[1]);
                let s_p50 = 0.5 * (strm_run_p50[0] + strm_run_p50[1]);
                let f_p95 = 0.5 * (full_run_p95[0] + full_run_p95[1]);
                let s_p95 = 0.5 * (strm_run_p95[0] + strm_run_p95[1]);
                let delta_pct = (s_p50 - f_p50) / f_p50 * 100.0;
                eprintln!(
                    "{:<10} | {:<16} | {:<11} | {:>9.4} | {:>9.4} | {:>9.4} | {:>9.4} | {:>+7.2}% | {:>9.3} | {:>9.3}  [r1:{:.4}/{:.4} r2:{:.4}/{:.4}]",
                    format!("{h}x{w}x{c}"),
                    step_label,
                    q_label,
                    f_p50,
                    s_p50,
                    f_p95,
                    s_p95,
                    delta_pct,
                    sc_full.ram_bytes() as f64 / MIB,
                    sc_stream.ram_bytes() as f64 / MIB,
                    full_run_p50[0],
                    strm_run_p50[0],
                    full_run_p50[1],
                    strm_run_p50[1]
                );
            }
        }
    }
}
