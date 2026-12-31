//! Comprehensive parity, orientation, finite-difference gradient, `.cbin` (`CSP2` v1),
//! W8 envelope, rollout stability, and `#[ignore]` Zen-5 60 Hz microbenchmark suite for
//! `spatial2d` + `spatial2d_burn`.

use std::hint::black_box;
use std::time::Instant;

use cortex_env::SplitMix64;
use cortex_nn::{
    CBIN_SPATIAL2D_HEADER_BYTES, CBIN_SPATIAL2D_LAYOUT_NHWC, CBIN_SPATIAL2D_MAGIC,
    CBIN_SPATIAL2D_VERSION, CpuSpatial2dNet, SimdTier, Spatial2dBoundary, Spatial2dConfig,
    Spatial2dQuantMode, VnniBackend, has_avx2_u7, has_avx512_vnni, has_avx_vnni,
    parse_spatial2d_cbin_header, read_spatial2d_cbin_header, silu_f32,
};

fn supported_simd_tiers() -> Vec<SimdTier> {
    let mut tiers = vec![SimdTier::Scalar];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            tiers.push(SimdTier::Avx2);
        }
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            tiers.push(SimdTier::Avx512);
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

fn gen_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect()
}

fn make_cfg(
    channels: usize,
    blocks: usize,
    cond_dim: usize,
    boundary: Spatial2dBoundary,
    tag: &str,
) -> Spatial2dConfig {
    let mut cfg = Spatial2dConfig {
        channels,
        blocks,
        cond_dim,
        boundary,
        schema_hash: 0,
    };
    cfg.schema_hash = cfg.compute_schema_hash(tag);
    cfg
}

/// Generates deterministic flat FP32 weights with active (non-zero) FiLM weights when `cond_dim > 0`.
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
    let pw_bound = pw_scale / (c as f32).sqrt();
    for _ in 0..cfg.blocks {
        for _ in 0..(9 * c) {
            flat.push((rng.next_f32() * 2.0 - 1.0) * dw_bound);
        }
        for _ in 0..c {
            flat.push((rng.next_f32() * 2.0 - 1.0) * 0.05);
        }
        for _ in 0..(c * c) {
            flat.push((rng.next_f32() * 2.0 - 1.0) * pw_bound);
        }
        for _ in 0..c {
            flat.push((rng.next_f32() * 2.0 - 1.0) * 0.05);
        }
    }
    assert_eq!(flat.len(), cfg.param_count());
    flat
}

/// Direct f64 reference implementation of the exact Spatial2dBlock contract for ground-truth checks.
#[allow(clippy::too_many_arguments)]
fn reference_forward_f64(
    cfg: &Spatial2dConfig,
    weights: &[f32],
    input: &[f32],
    b: usize,
    h: usize,
    w: usize,
    cond: Option<&[f32]>,
) -> Vec<f32> {
    let c = cfg.channels;
    let mut cur = 0usize;
    let film_out = if cfg.cond_dim > 0 {
        cfg.blocks * 2 * c
    } else {
        0
    };
    let (film_w, film_b) = if cfg.cond_dim > 0 {
        let fw = &weights[cur..cur + cfg.cond_dim * film_out];
        cur += cfg.cond_dim * film_out;
        let fb = &weights[cur..cur + film_out];
        cur += film_out;
        (Some(fw), Some(fb))
    } else {
        (None, None)
    };

    let mut film_vals = vec![0.0f64; b * film_out];
    if let (Some(fw), Some(fb), Some(cd)) = (film_w, film_b, cond) {
        for bi in 0..b {
            for o in 0..film_out {
                let mut acc = fb[o] as f64;
                for k in 0..cfg.cond_dim {
                    acc += (cd[bi * cfg.cond_dim + k] as f64) * (fw[k * film_out + o] as f64);
                }
                film_vals[bi * film_out + o] = acc;
            }
        }
    }

    let mut state: Vec<f64> = input.iter().map(|&v| v as f64).collect();
    let img_elems = h * w * c;

    for blk_idx in 0..cfg.blocks {
        let dw_w = &weights[cur..cur + 9 * c];
        cur += 9 * c;
        let dw_b = &weights[cur..cur + c];
        cur += c;
        let pw_w = &weights[cur..cur + c * c];
        cur += c * c;
        let pw_b = &weights[cur..cur + c];
        cur += c;

        let mut z = vec![0.0f64; b * img_elems];
        for bi in 0..b {
            let img_off = bi * img_elems;
            for y in 0..h {
                for x in 0..w {
                    for ch in 0..c {
                        let mut acc = dw_b[ch] as f64;
                        for ky in 0..3usize {
                            let ny = y as isize + ky as isize - 1;
                            let sy = match cfg.boundary {
                                Spatial2dBoundary::ZeroPad => {
                                    if ny < 0 || ny >= h as isize {
                                        continue;
                                    }
                                    ny as usize
                                }
                                Spatial2dBoundary::ClampEdge => ny.clamp(0, (h - 1) as isize) as usize,
                            };
                            for kx in 0..3usize {
                                let nx = x as isize + kx as isize - 1;
                                let sx = match cfg.boundary {
                                    Spatial2dBoundary::ZeroPad => {
                                        if nx < 0 || nx >= w as isize {
                                            continue;
                                        }
                                        nx as usize
                                    }
                                    Spatial2dBoundary::ClampEdge => {
                                        nx.clamp(0, (w - 1) as isize) as usize
                                    }
                                };
                                let x_val = state[img_off + (sy * w + sx) * c + ch];
                                let w_val = dw_w[(ky * 3 + kx) * c + ch] as f64;
                                acc += x_val * w_val;
                            }
                        }
                        if cfg.cond_dim > 0 {
                            let f_base = bi * film_out + blk_idx * 2 * c;
                            let g = film_vals[f_base + ch];
                            let bt = film_vals[f_base + c + ch];
                            acc = (1.0 + g) * acc + bt;
                        }
                        let sig = 1.0 / (1.0 + (-acc).exp());
                        z[img_off + (y * w + x) * c + ch] = acc * sig;
                    }
                }
            }
        }

        let pixels = b * h * w;
        for p in 0..pixels {
            for oc in 0..c {
                let mut acc = pw_b[oc] as f64;
                for ic in 0..c {
                    acc += z[p * c + ic] * (pw_w[ic * c + oc] as f64);
                }
                state[p * c + oc] += acc;
            }
        }
    }
    assert_eq!(cur, weights.len());
    state.into_iter().map(|v| v as f32).collect()
}

#[test]
fn spatial2d_impulse_corner_asymmetric_orientation_and_constant_field() {
    // 1. Asymmetric 3x3 kernel with unique weights k = 1..=9 for offsets (-1,-1)..(+1,+1),
    //    PW1x1 = identity, zero biases -> output(y,x) - input(y,x) == silu(cross_corr(y,x)).
    let cfg_zero = make_cfg(1, 1, 0, Spatial2dBoundary::ZeroPad, "orient_zero");
    let cfg_clamp = make_cfg(1, 1, 0, Spatial2dBoundary::ClampEdge, "orient_clamp");
    // dw_w[9, 1]: k=0..9 has value (k+1) * 0.1 -> unique per (dy, dx)!
    let mut weights = Vec::with_capacity(cfg_zero.param_count());
    for k in 0..9 {
        weights.push((k + 1) as f32 * 0.1);
    }
    weights.push(0.0); // dw_b
    weights.push(1.0); // pw_w = I
    weights.push(0.0); // pw_b

    // 5x5 impulse at center (2, 2) = 1.0:
    // Output at (2 - dy, 2 - dx) samples impulse at offset (dy, dx), so weight k = (dy+1)*3+(dx+1)!
    let h = 5usize;
    let w = 5usize;
    let mut impulse = vec![0.0f32; h * w];
    impulse[2 * w + 2] = 1.0;

    let net_zero =
        CpuSpatial2dNet::from_fp32_weights(cfg_zero, &weights, Spatial2dQuantMode::Fp32).unwrap();
    let mut sc = net_zero.scratch();
    let mut out = vec![0.0f32; h * w];
    net_zero
        .forward_into(&impulse, 1, h, w, None, &mut out, &mut sc)
        .unwrap();

    for oy in 0..h {
        for ox in 0..w {
            let delta = out[oy * w + ox] - impulse[oy * w + ox];
            let dy = 2isize - oy as isize;
            let dx = 2isize - ox as isize;
            let expected_z = if (-1..=1).contains(&dy) && (-1..=1).contains(&dx) {
                let k = ((dy + 1) * 3 + (dx + 1)) as usize;
                (k + 1) as f32 * 0.1
            } else {
                0.0
            };
            let expected = silu_f32(expected_z);
            assert!(
                (delta - expected).abs() < 1e-6,
                "impulse orientation mismatch at ({oy},{ox}): got {delta}, expected {expected}"
            );
        }
    }

    // 2. Corner impulse at (0, 0) = 2.0 comparing ZeroPad vs ClampEdge.
    let mut corner = vec![0.0f32; 3 * 3];
    corner[0] = 2.0;
    let net_clamp =
        CpuSpatial2dNet::from_fp32_weights(cfg_clamp, &weights, Spatial2dQuantMode::Fp32).unwrap();
    let mut out_z = vec![0.0f32; 9];
    let mut out_c = vec![0.0f32; 9];
    net_zero
        .forward_into(&corner, 1, 3, 3, None, &mut out_z, &mut sc)
        .unwrap();
    net_clamp
        .forward_into(&corner, 1, 3, 3, None, &mut out_c, &mut sc)
        .unwrap();

    // At (0, 0):
    // - ZeroPad hits only center tap k=4 (0.5) -> z = 2.0 * 0.5 = 1.0
    // - ClampEdge maps (-1,-1), (-1,0), (0,-1), (0,0) all to (0,0) -> k in {0,1,3,4} -> sum = 0.1+0.2+0.4+0.5 = 1.2 -> z = 2.4
    let dz00 = out_z[0] - corner[0];
    let dc00 = out_c[0] - corner[0];
    assert!((dz00 - silu_f32(1.0)).abs() < 1e-6, "ZeroPad corner (0,0): {dz00}");
    assert!((dc00 - silu_f32(2.4)).abs() < 1e-6, "ClampEdge corner (0,0): {dc00}");

    // 3. Constant field X = 1.5 everywhere:
    //    - ClampEdge must produce IDENTICAL output at every pixel (corner, edge, interior)!
    //    - ZeroPad must differ between corners (4 taps), edges (6 taps), and interior (9 taps).
    let const_in = vec![1.5f32; 4 * 4];
    let mut cz = vec![0.0f32; 16];
    let mut cc = vec![0.0f32; 16];
    net_zero
        .forward_into(&const_in, 1, 4, 4, None, &mut cz, &mut sc)
        .unwrap();
    net_clamp
        .forward_into(&const_in, 1, 4, 4, None, &mut cc, &mut sc)
        .unwrap();
    let expected_clamp = 1.5 + silu_f32(1.5 * 4.5); // sum(0.1..=0.9) = 4.5
    for (idx, &v) in cc.iter().enumerate() {
        assert!(
            (v - expected_clamp).abs() < 1e-5,
            "ClampEdge constant field mismatch at idx {idx}: {v} vs {expected_clamp}"
        );
    }
    assert!((cz[0] - cz[5]).abs() > 1e-2, "ZeroPad corner vs interior should differ");
    assert!((cz[5] - expected_clamp).abs() < 1e-5, "ZeroPad interior matches full 9-tap sum");
}

#[test]
fn spatial2d_shapes_simd_tiers_and_vnni_backends_parity() {
    let mut rng = SplitMix64::new(43_100);
    let tiers = supported_simd_tiers();
    let backends = supported_vnni_backends();

    let shapes = [
        (1usize, 1usize),
        (1, 7),
        (7, 1),
        (2, 2),
        (2, 3),
        (3, 2),
        (3, 3),
        (7, 7),
        (16, 16),
    ];
    let channels_list = [3usize, 8, 16, 32, 64];
    let mut max_fp32_vs_f64 = 0.0f32;
    let mut max_tier_drift = 0.0f32;

    for &c in &channels_list {
        for &cond_dim in &[0usize, 8] {
            for &boundary in &[Spatial2dBoundary::ZeroPad, Spatial2dBoundary::ClampEdge] {
                let cfg = make_cfg(c, 2, cond_dim, boundary, "grid_parity");
                let weights = make_active_weights(&cfg, 900 + c as u64 * 17 + cond_dim as u64, 0.4);
                let net_fp =
                    CpuSpatial2dNet::from_fp32_weights(cfg, &weights, Spatial2dQuantMode::Fp32)
                        .unwrap();
                let net_w8 = CpuSpatial2dNet::from_fp32_weights(
                    cfg,
                    &weights,
                    Spatial2dQuantMode::PointwiseW8,
                )
                .unwrap();

                let mut sc_fp = net_fp.scratch();
                let mut sc_w8 = net_w8.scratch();

                for &(h, w) in &shapes {
                    // Keep test runtime crisp while covering every shape across all (C, cond, boundary).
                    let b = if h * w <= 49 { 2 } else { 1 };
                    let x = gen_vec(&mut rng, b * h * w * c, 1.0);
                    let cond = (cond_dim > 0).then(|| gen_vec(&mut rng, b * cond_dim, 1.0));

                    // Scalar FP32 vs f64 reference
                    let ref_f64 = reference_forward_f64(&cfg, &weights, &x, b, h, w, cond.as_deref());
                    let scalar_fp = net_fp.clone().with_fp32_tier(SimdTier::Scalar);
                    let mut out_scalar = vec![0.0f32; x.len()];
                    scalar_fp
                        .forward_into(&x, b, h, w, cond.as_deref(), &mut out_scalar, &mut sc_fp)
                        .unwrap();

                    let err_ref = out_scalar
                        .iter()
                        .zip(ref_f64.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    max_fp32_vs_f64 = max_fp32_vs_f64.max(err_ref);
                    assert!(
                        err_ref < 5e-5,
                        "FP32 scalar vs f64 ref drift={err_ref} (c={c}, cond={cond_dim}, {boundary:?}, {h}x{w})"
                    );

                    // All supported SimdTiers match Scalar closely (exact FP32)
                    for &tier in &tiers {
                        let tnet = net_fp.clone().with_fp32_tier(tier);
                        let mut out_t = vec![0.0f32; x.len()];
                        tnet.forward_into(&x, b, h, w, cond.as_deref(), &mut out_t, &mut sc_fp)
                            .unwrap();
                        let td = out_t
                            .iter()
                            .zip(out_scalar.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        max_tier_drift = max_tier_drift.max(td);
                        assert!(
                            td < 1e-5,
                            "SimdTier::{tier:?} vs Scalar drift={td} (c={c}, {h}x{w})"
                        );
                    }

                    // PointwiseW8: 0-ULP bit-exact across ALL VnniBackends (holding fp32_tier=Scalar
                    // for DW/SiLU/FiLM, and also active fp32_tier)
                    let w8_ref_net = net_w8
                        .clone()
                        .with_fp32_tier(SimdTier::Scalar)
                        .with_backend(VnniBackend::Scalar);
                    let mut w8_ref = vec![0.0f32; x.len()];
                    w8_ref_net
                        .forward_into(&x, b, h, w, cond.as_deref(), &mut w8_ref, &mut sc_w8)
                        .unwrap();
                    for &be in &backends {
                        let bnet = net_w8
                            .clone()
                            .with_fp32_tier(SimdTier::Scalar)
                            .with_backend(be);
                        let mut out_be = vec![0.0f32; x.len()];
                        bnet.forward_into(&x, b, h, w, cond.as_deref(), &mut out_be, &mut sc_w8)
                            .unwrap();
                        for (idx, (a, b)) in out_be.iter().zip(w8_ref.iter()).enumerate() {
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "W8 VnniBackend::{be:?} vs Scalar bit mismatch at {idx} (c={c}, {h}x{w})"
                            );
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "[spatial2d parity] max_fp32_vs_f64={max_fp32_vs_f64:.3e} | max_simd_tier_drift={max_tier_drift:.3e} | W8 VNNI=0-ULP"
    );
}

#[test]
fn spatial2d_cbin_roundtrip_and_corruption_rejection() {
    let mut rng = SplitMix64::new(43_200);
    for &boundary in &[Spatial2dBoundary::ZeroPad, Spatial2dBoundary::ClampEdge] {
        for &cond_dim in &[0usize, 8] {
            for &quant in &[Spatial2dQuantMode::Fp32, Spatial2dQuantMode::PointwiseW8] {
                let cfg = make_cfg(16, 2, cond_dim, boundary, "cbin_rt");
                let weights = make_active_weights(&cfg, 777 + cond_dim as u64, 0.35);
                let net = CpuSpatial2dNet::from_fp32_weights(cfg, &weights, quant).unwrap();

                let bytes = net.to_cbin_bytes().expect("to_cbin_bytes");
                let hdr = parse_spatial2d_cbin_header(&bytes).expect("parse header");
                assert_eq!(hdr.version, CBIN_SPATIAL2D_VERSION);
                assert_eq!(hdr.quant_mode, quant);
                assert_eq!(hdr.layout, CBIN_SPATIAL2D_LAYOUT_NHWC);
                assert_eq!(hdr.config, cfg);
                assert_eq!(
                    bytes.len() as u64,
                    CBIN_SPATIAL2D_HEADER_BYTES as u64 + hdr.payload_len
                );

                // Disk save + header read + reload
                let path = std::env::temp_dir().join(format!(
                    "cortex_spatial2d_rt_{:?}_{cond_dim}_{:?}.cbin",
                    boundary, quant
                ));
                net.save_cbin(&path).expect("save_cbin");
                let disk_hdr = read_spatial2d_cbin_header(&path).expect("read header");
                assert_eq!(disk_hdr, hdr);
                let loaded =
                    CpuSpatial2dNet::load_cbin(&path, Some(cfg.schema_hash)).expect("load_cbin");
                let _ = std::fs::remove_file(&path);

                let x = gen_vec(&mut rng, 2 * 5 * 6 * cfg.channels, 1.0);
                let cond = (cond_dim > 0).then(|| gen_vec(&mut rng, 2 * cond_dim, 1.0));
                let mut sc = net.scratch();
                let mut out_a = vec![0.0f32; x.len()];
                let mut out_b = vec![0.0f32; x.len()];
                net.forward_into(&x, 2, 5, 6, cond.as_deref(), &mut out_a, &mut sc)
                    .unwrap();
                loaded
                    .forward_into(&x, 2, 5, 6, cond.as_deref(), &mut out_b, &mut sc)
                    .unwrap();
                for (a, b) in out_a.iter().zip(out_b.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "CSP2 reload must be bit-identical");
                }
                if quant == Spatial2dQuantMode::Fp32 {
                    assert_eq!(loaded.to_fp32_weights().unwrap(), weights);
                } else {
                    assert!(loaded.to_fp32_weights().is_err());
                }
            }
        }
    }

    // Negative / corruption checks
    let cfg = make_cfg(8, 2, 4, Spatial2dBoundary::ZeroPad, "corrupt");
    let weights = make_active_weights(&cfg, 123, 0.3);
    let net_fp = CpuSpatial2dNet::from_fp32_weights(cfg, &weights, Spatial2dQuantMode::Fp32).unwrap();
    let net_w8 =
        CpuSpatial2dNet::from_fp32_weights(cfg, &weights, Spatial2dQuantMode::PointwiseW8).unwrap();
    let valid_fp = net_fp.to_cbin_bytes().unwrap();
    let valid_w8 = net_w8.to_cbin_bytes().unwrap();
    assert_eq!(&valid_fp[0..4], &CBIN_SPATIAL2D_MAGIC);

    // Schema hash mismatch
    assert!(CpuSpatial2dNet::from_cbin_bytes(&valid_fp, Some(cfg.schema_hash ^ 1)).is_err());

    // Bad magic
    let mut bad = valid_fp.clone();
    bad[0] = b'X';
    assert!(CpuSpatial2dNet::from_cbin_bytes(&bad, None).is_err());

    // Bad version
    let mut bad = valid_fp.clone();
    bad[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert!(CpuSpatial2dNet::from_cbin_bytes(&bad, None).is_err());

    // Bad boundary / quant / layout / reserved / flags
    for (byte_idx, bad_val) in [(8usize, 9u8), (9, 9), (10, 1), (11, 1), (12, 1), (28, 1)] {
        let mut b = valid_fp.clone();
        b[byte_idx] = bad_val;
        assert!(
            CpuSpatial2dNet::from_cbin_bytes(&b, None).is_err(),
            "byte {byte_idx}={bad_val} must be rejected"
        );
    }

    // Truncated / trailing bytes
    assert!(CpuSpatial2dNet::from_cbin_bytes(&valid_fp[..valid_fp.len() - 4], None).is_err());
    let mut extra = valid_fp.clone();
    extra.push(0);
    assert!(CpuSpatial2dNet::from_cbin_bytes(&extra, None).is_err());

    // Non-finite weight in FP32 payload (first float after 48-byte header)
    let mut nan_fp = valid_fp.clone();
    nan_fp[48..52].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(CpuSpatial2dNet::from_cbin_bytes(&nan_fp, None).is_err());
    let mut inf_fp = valid_fp.clone();
    inf_fp[48..52].copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert!(CpuSpatial2dNet::from_cbin_bytes(&inf_fp, None).is_err());

    // Non-finite scale in W8 payload (after FiLM + block0 DW)
    let film_bytes = (cfg.cond_dim * (cfg.blocks * 2 * cfg.channels) + cfg.blocks * 2 * cfg.channels) * 4;
    let dw_bytes = (10 * cfg.channels) * 4;
    let scale_off = CBIN_SPATIAL2D_HEADER_BYTES + film_bytes + dw_bytes;
    let mut nan_w8 = valid_w8.clone();
    nan_w8[scale_off..scale_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(CpuSpatial2dNet::from_cbin_bytes(&nan_w8, None).is_err());

    // Non-finite weights rejected by constructor
    let mut bad_w = weights.clone();
    bad_w[0] = f32::NAN;
    assert!(CpuSpatial2dNet::from_fp32_weights(cfg, &bad_w, Spatial2dQuantMode::Fp32).is_err());
    bad_w[0] = f32::NEG_INFINITY;
    assert!(
        CpuSpatial2dNet::from_fp32_weights(cfg, &bad_w, Spatial2dQuantMode::PointwiseW8).is_err()
    );

    // Non-finite inputs / cond rejected by forward_into
    let mut sc = net_fp.scratch();
    let mut out = vec![0.0f32; 4 * 4 * cfg.channels];
    let mut x = vec![0.5f32; 4 * 4 * cfg.channels];
    let mut c_in = vec![0.1f32; cfg.cond_dim];
    x[7] = f32::NAN;
    assert!(net_fp.forward_into(&x, 1, 4, 4, Some(&c_in), &mut out, &mut sc).is_err());
    x[7] = f32::INFINITY;
    assert!(net_fp.forward_into(&x, 1, 4, 4, Some(&c_in), &mut out, &mut sc).is_err());
    x[7] = 0.5;
    c_in[2] = f32::NAN;
    assert!(net_fp.forward_into(&x, 1, 4, 4, Some(&c_in), &mut out, &mut sc).is_err());
    // Missing / unexpected cond rejected
    assert!(net_fp.forward_into(&x, 1, 4, 4, None, &mut out, &mut sc).is_err());
}

#[test]
fn spatial2d_w8_envelope_compression_and_16step_rollout_stability() {
    let mut rng = SplitMix64::new(43_300);
    let cfg = make_cfg(64, 2, 8, Spatial2dBoundary::ClampEdge, "rollout64");
    let weights = make_active_weights(&cfg, 2026, 0.2);

    let net_fp = CpuSpatial2dNet::from_fp32_weights(cfg, &weights, Spatial2dQuantMode::Fp32).unwrap();
    let net_w8 =
        CpuSpatial2dNet::from_fp32_weights(cfg, &weights, Spatial2dQuantMode::PointwiseW8).unwrap();

    // Verify weight byte reduction at C=64 (without FiLM: ~63% serialized savings; with FiLM still >55%)
    let cfg_nofilm = make_cfg(64, 2, 0, Spatial2dBoundary::ZeroPad, "size64");
    let fp_payload = cfg_nofilm.expected_payload_len(Spatial2dQuantMode::Fp32).unwrap();
    let w8_payload = cfg_nofilm
        .expected_payload_len(Spatial2dQuantMode::PointwiseW8)
        .unwrap();
    let savings = 1.0 - (w8_payload as f64 / fp_payload as f64);
    assert!(
        savings > 0.60,
        "expected >60% payload reduction at C=64, got {:.1}% ({w8_payload} vs {fp_payload})",
        savings * 100.0
    );

    // W8 accuracy envelope vs FP32 on 16x16x64
    let h = 16usize;
    let w = 16usize;
    let x0 = gen_vec(&mut rng, h * w * cfg.channels, 1.0);
    let cond = gen_vec(&mut rng, cfg.cond_dim, 0.5);
    let mut sc_fp = net_fp.scratch();
    let mut sc_w8 = net_w8.scratch();
    let mut out_fp = vec![0.0f32; x0.len()];
    let mut out_w8 = vec![0.0f32; x0.len()];
    net_fp
        .forward_into(&x0, 1, h, w, Some(&cond), &mut out_fp, &mut sc_fp)
        .unwrap();
    net_w8
        .forward_into(&x0, 1, h, w, Some(&cond), &mut out_w8, &mut sc_w8)
        .unwrap();

    let mut sum_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&a, &b) in out_fp.iter().zip(out_w8.iter()) {
        let af = a as f64;
        let bf = b as f64;
        sum_abs += (af - bf).abs();
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    let mae = sum_abs / out_fp.len() as f64;
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(mae < 0.01, "W8 MAE too high: {mae}");
    assert!(cos > 0.999, "W8 cosine similarity too low: {cos}");

    // 16-step autoregressive rollout stability (small residual update scale keeps field bounded)
    let mut cur_fp = x0.clone();
    let mut cur_w8 = x0;
    let mut nxt_fp = vec![0.0f32; cur_fp.len()];
    let mut nxt_w8 = vec![0.0f32; cur_w8.len()];
    for step in 0..16 {
        net_fp
            .forward_into(&cur_fp, 1, h, w, Some(&cond), &mut nxt_fp, &mut sc_fp)
            .unwrap();
        net_w8
            .forward_into(&cur_w8, 1, h, w, Some(&cond), &mut nxt_w8, &mut sc_w8)
            .unwrap();
        let max_fp = nxt_fp.iter().copied().fold(0.0f32, |m, v| m.max(v.abs()));
        let max_w8 = nxt_w8.iter().copied().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            nxt_fp.iter().all(|v| v.is_finite()) && max_fp < 50.0,
            "FP32 rollout unstable at step {step}: max={max_fp}"
        );
        assert!(
            nxt_w8.iter().all(|v| v.is_finite()) && max_w8 < 50.0,
            "W8 rollout unstable at step {step}: max={max_w8}"
        );
        core::mem::swap(&mut cur_fp, &mut nxt_fp);
        core::mem::swap(&mut cur_w8, &mut nxt_w8);
    }
    let rollout_mae: f64 = cur_fp
        .iter()
        .zip(cur_w8.iter())
        .map(|(&a, &b)| (a as f64 - b as f64).abs())
        .sum::<f64>()
        / cur_fp.len() as f64;
    assert!(
        rollout_mae < 0.15,
        "16-step rollout FP32 vs W8 drift too large: {rollout_mae}"
    );
    eprintln!(
        "[spatial2d W8] C=64 payload_savings={:.1}% | 1-step MAE={mae:.5} cos={cos:.6} | 16-step rollout MAE={rollout_mae:.5}",
        savings * 100.0
    );
}

#[cfg(feature = "burn-ndarray")]
mod burn_parity {
    use super::*;
    use burn_autodiff::Autodiff;
    use burn_core::module::Param;
    use burn_core::tensor::{Tensor, TensorData};
    use burn_ndarray::NdArray;
    use cortex_nn::Spatial2dBurn;

    type TestB = Autodiff<NdArray<f32>>;

    #[test]
    fn spatial2d_burn_vs_cpu_forward_parity_and_export() {
        let device = Default::default();
        let mut rng = SplitMix64::new(43_400);
        let mut max_err_overall = 0.0f32;

        let cases = [
            (3usize, 1usize, 0usize, Spatial2dBoundary::ZeroPad, 1usize, 1usize),
            (3, 2, 8, Spatial2dBoundary::ClampEdge, 2, 3),
            (8, 2, 0, Spatial2dBoundary::ZeroPad, 3, 2),
            (16, 2, 8, Spatial2dBoundary::ZeroPad, 7, 7),
            (32, 2, 8, Spatial2dBoundary::ClampEdge, 16, 16),
            (64, 2, 0, Spatial2dBoundary::ZeroPad, 7, 5),
        ];

        for (c, blocks, cond_dim, boundary, h, w) in cases {
            let cfg = make_cfg(c, blocks, cond_dim, boundary, "burn_fwd");
            let base = Spatial2dBurn::<TestB>::new(cfg, &device);

            // Verify identity FiLM zero-init on fresh Spatial2dBurn::new
            if let Some(ref fl) = base.film_linear {
                let fw = fl.weight.val().into_data().to_vec::<f32>().unwrap();
                let fb = fl.bias.as_ref().unwrap().val().into_data().to_vec::<f32>().unwrap();
                assert!(fw.iter().all(|&v| v == 0.0), "FiLM weight must be zero-init");
                assert!(fb.iter().all(|&v| v == 0.0), "FiLM bias must be zero-init");
            }

            // Load active non-zero weights (including active FiLM) and verify flatten roundtrip.
            let active_w = make_active_weights(&cfg, 555 + c as u64, 0.35);
            let model = base.load_from_fp32_weights(&active_w, &device).unwrap();
            assert_eq!(model.flatten_weights(), active_w);

            let cpu_fp = model.export_cpu(Spatial2dQuantMode::Fp32).unwrap();
            let path = std::env::temp_dir().join(format!(
                "cortex_spatial2d_burn_{c}_{cond_dim}_{:?}.cbin",
                boundary
            ));
            model
                .save_cbin(&path, Spatial2dQuantMode::PointwiseW8)
                .unwrap();
            let disk_w8 = CpuSpatial2dNet::load_cbin(&path, Some(cfg.schema_hash)).unwrap();
            let _ = std::fs::remove_file(&path);
            let mem_w8 = model.export_cpu(Spatial2dQuantMode::PointwiseW8).unwrap();

            let b = 2usize;
            let x = gen_vec(&mut rng, b * h * w * c, 1.0);
            let cond = (cond_dim > 0).then(|| gen_vec(&mut rng, b * cond_dim, 1.0));

            let x_t = Tensor::<TestB, 4>::from_data(TensorData::new(x.clone(), [b, h, w, c]), &device);
            let c_t = cond.as_ref().map(|cv| {
                Tensor::<TestB, 2>::from_data(TensorData::new(cv.clone(), [b, cond_dim]), &device)
            });

            let burn_out = model
                .forward(x_t, c_t)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let mut cpu_out = vec![0.0f32; x.len()];
            let mut sc = cpu_fp.scratch();
            cpu_fp
                .forward_into(&x, b, h, w, cond.as_deref(), &mut cpu_out, &mut sc)
                .unwrap();

            let max_err = burn_out
                .iter()
                .zip(cpu_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_err_overall = max_err_overall.max(max_err);
            assert!(
                max_err < 2e-5,
                "Burn vs CpuSpatial2dNet(Fp32) drift={max_err} (c={c}, cond={cond_dim}, {boundary:?}, {h}x{w})"
            );

            // save_cbin(W8) == export_cpu(W8) bit-exact
            let mut out_mem = vec![0.0f32; x.len()];
            let mut out_disk = vec![0.0f32; x.len()];
            let mut sc_w8 = mem_w8.scratch();
            mem_w8
                .forward_into(&x, b, h, w, cond.as_deref(), &mut out_mem, &mut sc_w8)
                .unwrap();
            disk_w8
                .forward_into(&x, b, h, w, cond.as_deref(), &mut out_disk, &mut sc_w8)
                .unwrap();
            for (a, b) in out_mem.iter().zip(out_disk.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        eprintln!("[spatial2d burn vs cpu] max_abs_err={max_err_overall:.3e}");
    }

    #[test]
    fn spatial2d_burn_central_finite_difference_gradients() {
        let device = Default::default();
        let mut rng = SplitMix64::new(43_500);
        let eps = 1e-3f32;

        for &boundary in &[Spatial2dBoundary::ZeroPad, Spatial2dBoundary::ClampEdge] {
            let cfg = make_cfg(4, 2, 3, boundary, "fd_grad");
            let weights = make_active_weights(&cfg, 888, 0.3);
            let model = Spatial2dBurn::<TestB>::new(cfg, &device)
                .load_from_fp32_weights(&weights, &device)
                .unwrap();

            let (b, h, w, c) = (2usize, 4usize, 4usize, cfg.channels);
            let x = gen_vec(&mut rng, b * h * w * c, 0.8);
            let cond = gen_vec(&mut rng, b * cfg.cond_dim, 0.8);
            let target = gen_vec(&mut rng, x.len(), 0.5);

            // Analytical Autodiff gradients for dX, dCond, dW_dw, dW_pw
            let x_t = Tensor::<TestB, 4>::from_data(TensorData::new(x.clone(), [b, h, w, c]), &device)
                .require_grad();
            let c_t = Tensor::<TestB, 2>::from_data(
                TensorData::new(cond.clone(), [b, cfg.cond_dim]),
                &device,
            )
            .require_grad();
            let tgt_t =
                Tensor::<TestB, 4>::from_data(TensorData::new(target.clone(), [b, h, w, c]), &device);

            let pred = model.forward(x_t.clone(), Some(c_t.clone()));
            let diff = pred - tgt_t;
            let loss = (diff.clone() * diff).mean();
            let grads = loss.backward();

            let gx = x_t.grad(&grads).expect("dX").into_data().to_vec::<f32>().unwrap();
            let gc = c_t.grad(&grads).expect("dCond").into_data().to_vec::<f32>().unwrap();
            let g_dw0 = model.blocks[0]
                .dw
                .weight
                .grad(&grads)
                .expect("dW_dw0")
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let g_pw0 = model.blocks[0]
                .pw
                .weight
                .grad(&grads)
                .expect("dW_pw0")
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let g_film = model
                .film_linear
                .as_ref()
                .unwrap()
                .weight
                .grad(&grads)
                .expect("dW_film")
                .into_data()
                .to_vec::<f32>()
                .unwrap();

            let eval_loss_f64 = |w_vec: &[f32], x_vec: &[f32], c_vec: &[f32]| -> f64 {
                let out = reference_forward_f64(&cfg, w_vec, x_vec, b, h, w, Some(c_vec));
                let sum_sq: f64 = out
                    .iter()
                    .zip(target.iter())
                    .map(|(&p, &t)| {
                        let d = p as f64 - t as f64;
                        d * d
                    })
                    .sum();
                sum_sq / out.len() as f64
            };

            // 1. Check dX (sample interior & corner pixels)
            let mut max_dx = 0.0f32;
            for idx in [0usize, 3, (w + 1) * c + 2, (2 * w + 3) * c + 1, x.len() - 1] {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[idx] += eps;
                xm[idx] -= eps;
                let fd = ((eval_loss_f64(&weights, &xp, &cond) - eval_loss_f64(&weights, &xm, &cond))
                    / (2.0 * eps as f64)) as f32;
                let err = (gx[idx] - fd).abs();
                max_dx = max_dx.max(err);
                assert!(err < 5e-4, "{boundary:?} dX[{idx}]: ad={} vs fd={fd} (err={err})", gx[idx]);
            }

            // 2. Check dCond (all elements)
            let mut max_dc = 0.0f32;
            for idx in 0..cond.len() {
                let mut cp = cond.clone();
                let mut cm = cond.clone();
                cp[idx] += eps;
                cm[idx] -= eps;
                let fd = ((eval_loss_f64(&weights, &x, &cp) - eval_loss_f64(&weights, &x, &cm))
                    / (2.0 * eps as f64)) as f32;
                let err = (gc[idx] - fd).abs();
                max_dc = max_dc.max(err);
                assert!(err < 5e-4, "{boundary:?} dCond[{idx}]: ad={} vs fd={fd}", gc[idx]);
            }

            // 3. Check dW_dw0 (mapping Burn [C,1,3,3] -> canonical [9,C] after film params)
            let film_out = cfg.blocks * 2 * c;
            let dw0_off = cfg.cond_dim * film_out + film_out;
            let mut max_ddw = 0.0f32;
            for ch in 0..c {
                for k in [0usize, 2, 4, 6, 8] {
                    let flat_idx = dw0_off + k * c + ch;
                    let burn_idx = ch * 9 + k;
                    let mut wp = weights.clone();
                    let mut wm = weights.clone();
                    wp[flat_idx] += eps;
                    wm[flat_idx] -= eps;
                    let fd = ((eval_loss_f64(&wp, &x, &cond) - eval_loss_f64(&wm, &x, &cond))
                        / (2.0 * eps as f64)) as f32;
                    let err = (g_dw0[burn_idx] - fd).abs();
                    max_ddw = max_ddw.max(err);
                    assert!(
                        err < 5e-4,
                        "{boundary:?} dW_dw0[ch={ch},k={k}]: ad={} vs fd={fd}",
                        g_dw0[burn_idx]
                    );
                }
            }

            // 4. Check dW_pw0
            let pw0_off = dw0_off + 10 * c;
            let mut max_dpw = 0.0f32;
            for idx in 0..(c * c) {
                let mut wp = weights.clone();
                let mut wm = weights.clone();
                wp[pw0_off + idx] += eps;
                wm[pw0_off + idx] -= eps;
                let fd = ((eval_loss_f64(&wp, &x, &cond) - eval_loss_f64(&wm, &x, &cond))
                    / (2.0 * eps as f64)) as f32;
                let err = (g_pw0[idx] - fd).abs();
                max_dpw = max_dpw.max(err);
                assert!(err < 5e-4, "{boundary:?} dW_pw0[{idx}]: ad={} vs fd={fd}", g_pw0[idx]);
            }

            // 5. Sanity-check dW_film
            assert!(g_film.iter().all(|v| v.is_finite()));
            eprintln!(
                "[spatial2d FD {boundary:?}] max_dX={max_dx:.3e} max_dCond={max_dc:.3e} max_dDW={max_ddw:.3e} max_dPW={max_dpw:.3e}"
            );
        }
    }

    struct AdamWState {
        m: Vec<f32>,
        v: Vec<f32>,
    }

    fn adamw_step_param<const D: usize>(
        p: &mut Param<Tensor<TestB, D>>,
        grads: &<TestB as burn_core::tensor::backend::AutodiffBackend>::Gradients,
        st: &mut AdamWState,
        step: u32,
        lr: f32,
        wd: f32,
        device: &burn_ndarray::NdArrayDevice,
    ) {
        let g_t = p.grad(grads).expect("expected gradient");
        let g = g_t.into_data().to_vec::<f32>().unwrap();
        assert!(g.iter().all(|v| v.is_finite()), "non-finite grad in AdamW");
        let old = p.val();
        let dims = old.dims();
        let mut vals = old.into_data().to_vec::<f32>().unwrap();
        if st.m.is_empty() {
            st.m.resize(vals.len(), 0.0);
            st.v.resize(vals.len(), 0.0);
        }
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        for i in 0..vals.len() {
            st.m[i] = b1 * st.m[i] + (1.0 - b1) * g[i];
            st.v[i] = b2 * st.v[i] + (1.0 - b2) * g[i] * g[i];
            let mh = st.m[i] / bc1;
            let vh = st.v[i] / bc2;
            vals[i] = vals[i] * (1.0 - lr * wd) - lr * mh / (vh.sqrt() + eps);
        }
        let next = Tensor::<TestB, D>::from_data(TensorData::new(vals, dims), device).require_grad();
        *p = Param::initialized(p.id, next);
    }

    #[test]
    fn spatial2d_burn_3step_adamw_training_smoke() {
        let device = Default::default();
        let mut rng = SplitMix64::new(43_600);
        let cfg = make_cfg(8, 2, 4, Spatial2dBoundary::ZeroPad, "adamw_smoke");
        let mut model = Spatial2dBurn::<TestB>::new(cfg, &device);

        let (b, h, w, c) = (4usize, 6usize, 6usize, cfg.channels);
        let x = Tensor::<TestB, 4>::from_data(
            TensorData::new(gen_vec(&mut rng, b * h * w * c, 1.0), [b, h, w, c]),
            &device,
        );
        let cond = Tensor::<TestB, 2>::from_data(
            TensorData::new(gen_vec(&mut rng, b * cfg.cond_dim, 1.0), [b, cfg.cond_dim]),
            &device,
        );
        let y = Tensor::<TestB, 4>::from_data(
            TensorData::new(gen_vec(&mut rng, b * h * w * c, 1.0), [b, h, w, c]),
            &device,
        );

        let mut film_w_st = AdamWState { m: vec![], v: vec![] };
        let mut film_b_st = AdamWState { m: vec![], v: vec![] };
        let mut blk_st: Vec<[AdamWState; 4]> = (0..cfg.blocks)
            .map(|_| {
                [
                    AdamWState { m: vec![], v: vec![] },
                    AdamWState { m: vec![], v: vec![] },
                    AdamWState { m: vec![], v: vec![] },
                    AdamWState { m: vec![], v: vec![] },
                ]
            })
            .collect();

        let mut losses = [0.0f32; 3];
        for (i, slot) in losses.iter_mut().enumerate() {
            let step = (i + 1) as u32;
            let pred = model.forward(x.clone(), Some(cond.clone()));
            let diff = pred - y.clone();
            let loss = (diff.clone() * diff).mean();
            let lv = loss.clone().into_data().to_vec::<f32>().unwrap()[0];
            assert!(lv.is_finite(), "non-finite loss at step {step}: {lv}");
            *slot = lv;

            let grads = loss.backward();
            let fl = model.film_linear.as_mut().unwrap();
            adamw_step_param(&mut fl.weight, &grads, &mut film_w_st, step, 0.05, 0.01, &device);
            adamw_step_param(
                fl.bias.as_mut().unwrap(),
                &grads,
                &mut film_b_st,
                step,
                0.05,
                0.0,
                &device,
            );
            for (blk, sts) in model.blocks.iter_mut().zip(blk_st.iter_mut()) {
                adamw_step_param(&mut blk.dw.weight, &grads, &mut sts[0], step, 0.05, 0.01, &device);
                adamw_step_param(
                    blk.dw.bias.as_mut().unwrap(),
                    &grads,
                    &mut sts[1],
                    step,
                    0.05,
                    0.0,
                    &device,
                );
                adamw_step_param(&mut blk.pw.weight, &grads, &mut sts[2], step, 0.05, 0.01, &device);
                adamw_step_param(
                    blk.pw.bias.as_mut().unwrap(),
                    &grads,
                    &mut sts[3],
                    step,
                    0.05,
                    0.0,
                    &device,
                );
            }
        }
        assert!(
            losses[2] < losses[0],
            "Spatial2dBurn 3-step AdamW loss did not drop: {losses:?}"
        );
        eprintln!("[spatial2d AdamW 3-step] losses={losses:?}");
    }
}

#[test]
#[ignore = "Release Zen-5 1T 60 Hz CPU microbenchmark (run with --release -- --ignored --nocapture)"]
fn bench_spatial2d_60hz_zen5_cpu() {
    let mut rng = SplitMix64::new(43_900);
    let shapes = [
        (32usize, 32usize, 16usize, 400usize),
        (64, 64, 32, 120),
        (64, 64, 64, 60),
    ];

    eprintln!(
        "\n=== Spatial2d 60 Hz Zen-5 1T Benchmark (blocks=2, cond_dim=8, ZeroPad, 2 runs) ==="
    );
    eprintln!(
        "{:<12} | {:<11} | {:>10} | {:>10} | {:>9} | {:>9} | {:>8}",
        "Shape", "Mode", "Run1 (ms)", "Run2 (ms)", "FPS", "60Hz %", "RAM (KB)"
    );

    for (h, w, c, iters) in shapes {
        let cfg = make_cfg(c, 2, 8, Spatial2dBoundary::ZeroPad, "bench");
        let weights = make_active_weights(&cfg, 999 + c as u64, 0.25);
        let x = gen_vec(&mut rng, h * w * c, 1.0);
        let cond = gen_vec(&mut rng, cfg.cond_dim, 0.5);
        let mut out = vec![0.0f32; x.len()];

        for (label, quant) in [
            ("FP32", Spatial2dQuantMode::Fp32),
            ("PointwiseW8", Spatial2dQuantMode::PointwiseW8),
        ] {
            let net = CpuSpatial2dNet::from_fp32_weights(cfg, &weights, quant).unwrap();
            let mut sc = net.scratch();
            // Warmup
            for _ in 0..8 {
                net.forward_into(&x, 1, h, w, Some(&cond), &mut out, &mut sc)
                    .unwrap();
            }

            let mut ms_runs = [0.0f64; 2];
            for slot in &mut ms_runs {
                let t0 = Instant::now();
                let mut sink = 0.0f32;
                for _ in 0..iters {
                    net.forward_into(
                        black_box(&x),
                        1,
                        h,
                        w,
                        Some(black_box(&cond)),
                        &mut out,
                        &mut sc,
                    )
                    .unwrap();
                    sink += black_box(out[0]);
                }
                assert!(sink.is_finite());
                *slot = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            }
            let best_ms = ms_runs[0].min(ms_runs[1]);
            let fps = 1000.0 / best_ms;
            let budget_pct = (best_ms / (1000.0 / 60.0)) * 100.0;
            let ram_kb = net.ram_bytes() as f64 / 1024.0;
            eprintln!(
                "{:<12} | {:<11} | {:>10.4} | {:>10.4} | {:>9.1} | {:>8.2}% | {:>8.1}",
                format!("{h}x{w}x{c}"),
                label,
                ms_runs[0],
                ms_runs[1],
                fps,
                budget_pct,
                ram_kb
            );
        }
    }
}
