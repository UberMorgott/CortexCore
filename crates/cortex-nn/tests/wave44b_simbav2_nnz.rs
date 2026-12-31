//! Wave 44B verification & Zen-5 benchmarks:
//! - Part B1: `DenseActivation::ReluSq` + Stockfish-NNUE NNZ Activation-Sparse `W8/u7` &
//!   `W4Group32/u7` VNNI kernels (0-ULP bit-exact parity across all backends, sparsities, dims).
//! - Part B2: `DenseArch::SimBaV2` hyperspherical RL architecture (CPU FP32/W8/W4 parity,
//!   `.cbin` roundtrip, Burn autodiff finite-difference gradients, unit-sphere weight projection,
//!   and matched-seed `SimBaFilm` vs `SimBaV2` convergence smoke test).
//! - Part B3: `FactorizedModulator` (`W0 x + U(g(c) ⊙ V x)`) exact parity + overhead bench.

use cortex_env::SplitMix64;
use cortex_nn::dense_net::{
    CBIN_DENSE_FLAG_ACT_RELU_SQ, CBIN_DENSE_HEADER_BYTES, CBIN_DENSE_VERSION, DenseActivation,
};
use cortex_nn::dense_quant::{FactorizedModulator, MAX_SAFE_W8_IN_DIM};
use cortex_nn::{
    CpuDenseNet, DenseArch, DenseConfig, DenseQuantMode, QuantLinearScratch, QuantLinearW4,
    QuantLinearW8, SimdTier, VnniBackend, active_tier, active_vnni_backend, has_avx2_u7,
    has_avx512_vnni, has_avx_vnni, parse_dense_cbin_header,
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

fn max_abs_diff_finite(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut best = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "max_abs_diff_finite: non-finite element at index {i}: a={x}, b={y}"
        );
        let d = (x - y).abs();
        if d > best {
            best = d;
        }
    }
    best
}

fn gen_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
        .collect()
}

/// Generates non-negative `ReLU²`-like sparse activations.
/// When `clustered == true`, zeros occur in 4-element chunk groups (modeling neuron-grouped /
/// Stockfish-NNUE ReLU² sparsity); when `clustered == false`, elements are i.i.d. sparse.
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

// ---------------------------------------------------------------------------
// Part B1: 0-ULP Bit-Exact NNZ W8 & W4 Parity across All Backends/Sparsities/Dims
// ---------------------------------------------------------------------------

#[test]
fn wave44b_nnz_w8_w4_bit_exact_all_backends_sparsities_and_dims() {
    let backends = supported_backends();
    let shapes: &[(usize, usize, usize)] = &[
        (1, 13, 7),
        (3, 19, 17),
        (2, 33, 31),
        (1, 63, 65),
        (4, 96, 128),
        (1, 192, 512),
        (4, 512, 192),
        (1, 768, 1344),
    ];
    let sparsities = [0.0f32, 0.50, 0.75, 0.90, 1.00];

    let mut rng = SplitMix64::new(44_1001);
    let mut sc_dense = QuantLinearScratch::default();
    let mut sc_nnz = QuantLinearScratch::default();

    for &(rows, in_dim, out_dim) in shapes {
        let w = gen_vec(&mut rng, in_dim * out_dim, 0.5 / (in_dim as f32).sqrt());
        let b = gen_vec(&mut rng, out_dim, 0.25);
        let res_init = gen_vec(&mut rng, rows * out_dim, 0.5);

        for &with_bias in &[false, true] {
            let bias_opt = with_bias.then_some(b.as_slice());
            let l_w8 = QuantLinearW8::from_f32_row_major(&w, bias_opt, in_dim, out_dim);
            let l_w4 = QuantLinearW4::from_f32_row_major(&w, bias_opt, in_dim, out_dim);

            // Build input suite: all 5 sparsity levels (both i.i.d. and clustered),
            // signed dense inputs (x_min < 0), and constant non-zero rows (inv_scale == 0).
            let mut inputs: Vec<(&'static str, Vec<f32>)> = Vec::new();
            for &sp in &sparsities {
                inputs.push(("iid_sparse", gen_sparse_relu_sq(&mut rng, rows, in_dim, sp, false)));
                inputs.push(("blk_sparse", gen_sparse_relu_sq(&mut rng, rows, in_dim, sp, true)));
            }
            inputs.push(("signed_dense", gen_vec(&mut rng, rows * in_dim, 1.5)));
            inputs.push(("const_pos", vec![1.25f32; rows * in_dim]));

            for (label, x) in &inputs {
                let mut ref_w8 = vec![0.0f32; rows * out_dim];
                let mut ref_w8_res = res_init.clone();
                l_w8.forward_with_backend(x, rows, &mut sc_dense, &mut ref_w8, VnniBackend::Scalar);
                l_w8.forward_add_residual_with_backend(
                    x,
                    rows,
                    &mut sc_dense,
                    &mut ref_w8_res,
                    VnniBackend::Scalar,
                );

                let mut ref_w4 = vec![0.0f32; rows * out_dim];
                let mut ref_w4_res = res_init.clone();
                l_w4.forward_with_backend(x, rows, &mut sc_dense, &mut ref_w4, VnniBackend::Scalar);
                l_w4.forward_add_residual_with_backend(
                    x,
                    rows,
                    &mut sc_dense,
                    &mut ref_w4_res,
                    VnniBackend::Scalar,
                );

                for &be in &backends {
                    // W8 NNZ direct + residual + prequant
                    let mut got_w8 = vec![0.0f32; rows * out_dim];
                    l_w8.forward_nnz_with_backend(x, rows, &mut sc_nnz, &mut got_w8, be);
                    let mut got_w8_res = res_init.clone();
                    l_w8.forward_nnz_add_residual_with_backend(
                        x,
                        rows,
                        &mut sc_nnz,
                        &mut got_w8_res,
                        be,
                    );
                    sc_nnz.quantize_w8_nnz_with_backend(x, rows, in_dim, be);
                    let mut got_w8_pq = vec![0.0f32; rows * out_dim];
                    l_w8.forward_prequant_nnz_with_backend(rows, &sc_nnz, &mut got_w8_pq, be);

                    // W4 NNZ direct + residual + prequant
                    let mut got_w4 = vec![0.0f32; rows * out_dim];
                    l_w4.forward_nnz_with_backend(x, rows, &mut sc_nnz, &mut got_w4, be);
                    let mut got_w4_res = res_init.clone();
                    l_w4.forward_nnz_add_residual_with_backend(
                        x,
                        rows,
                        &mut sc_nnz,
                        &mut got_w4_res,
                        be,
                    );
                    sc_nnz.quantize_w4_nnz_with_backend(x, rows, in_dim, be);
                    let mut got_w4_pq = vec![0.0f32; rows * out_dim];
                    l_w4.forward_prequant_nnz_with_backend(rows, &sc_nnz, &mut got_w4_pq, be);

                    for i in 0..rows * out_dim {
                        assert_eq!(
                            got_w8[i].to_bits(),
                            ref_w8[i].to_bits(),
                            "W8 NNZ 0-ULP mismatch ({rows},{in_dim},{out_dim}) bias={with_bias} {label} be={be:?} idx={i}: {} vs {}",
                            got_w8[i],
                            ref_w8[i]
                        );
                        assert_eq!(
                            got_w8_res[i].to_bits(),
                            ref_w8_res[i].to_bits(),
                            "W8 NNZ residual 0-ULP mismatch ({rows},{in_dim},{out_dim}) bias={with_bias} {label} be={be:?} idx={i}"
                        );
                        assert_eq!(got_w8_pq[i].to_bits(), ref_w8[i].to_bits());
                        assert_eq!(
                            got_w4[i].to_bits(),
                            ref_w4[i].to_bits(),
                            "W4 NNZ 0-ULP mismatch ({rows},{in_dim},{out_dim}) bias={with_bias} {label} be={be:?} idx={i}: {} vs {}",
                            got_w4[i],
                            ref_w4[i]
                        );
                        assert_eq!(
                            got_w4_res[i].to_bits(),
                            ref_w4_res[i].to_bits(),
                            "W4 NNZ residual 0-ULP mismatch ({rows},{in_dim},{out_dim}) bias={with_bias} {label} be={be:?} idx={i}"
                        );
                        assert_eq!(got_w4_pq[i].to_bits(), ref_w4[i].to_bits());
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Part B2 (CPU): SimBaV2 Parity, c_shift Magnitude Preservation, & .cbin Roundtrip
// ---------------------------------------------------------------------------

#[test]
fn wave44b_simbav2_cpu_parity_cbin_roundtrip_and_magnitude_anchor() {
    let cfgs = [
        DenseConfig {
            arch: DenseArch::SimBaV2,
            input_dim: 96,
            hidden_dim: 64,
            output_dim: 48,
            cond_dim: 16,
            blocks: 2,
            schema_hash: DenseConfig::compute_schema_hash("simbav2_cd64", 1),
        },
        DenseConfig {
            arch: DenseArch::SimBaV2,
            input_dim: 64,
            hidden_dim: 96,
            output_dim: 16,
            cond_dim: 0,
            blocks: 3,
            schema_hash: DenseConfig::compute_schema_hash("simbav2_nocond", 1),
        },
        DenseConfig {
            arch: DenseArch::SimBaV2,
            input_dim: 17,
            hidden_dim: 19,
            output_dim: 11,
            cond_dim: 5,
            blocks: 2,
            schema_hash: DenseConfig::compute_schema_hash("simbav2_odd", 1),
        },
    ];

    let tiers = supported_tiers();
    let backends = supported_backends();
    let mut rng = SplitMix64::new(44_2001);

    for (ci, cfg) in cfgs.iter().enumerate() {
        cfg.validate().expect("valid SimBaV2 config");
        for act in [DenseActivation::Gelu, DenseActivation::ReluSq] {
            let fp32 = CpuDenseNet::deterministic_init(*cfg, DenseQuantMode::Fp32, 44_210 + ci as u64)
                .expect("fp32 init")
                .with_activation(act);
            let flat = fp32.to_fp32_weights().expect("unpack fp32");
            let w8 = CpuDenseNet::from_fp32_weights(*cfg, DenseQuantMode::W8, &flat)
                .expect("w8")
                .with_activation(act);
            let w4 = CpuDenseNet::from_fp32_weights(*cfg, DenseQuantMode::W4Group32, &flat)
                .expect("w4")
                .with_activation(act);

            let rows = 5usize;
            let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.2);
            let cond_v = (cfg.cond_dim > 0).then(|| gen_vec(&mut rng, rows * cfg.cond_dim, 1.0));
            let cond = cond_v.as_deref();

            // 1. FP32 tier parity.
            let mut sc_fp = fp32.scratch(rows);
            let mut ref_fp = vec![0.0f32; rows * cfg.output_dim];
            fp32.clone()
                .with_fp32_tier(SimdTier::Scalar)
                .forward_into(&x, cond, rows, &mut sc_fp, &mut ref_fp)
                .expect("fp32 scalar");
            for &tier in &tiers {
                let mut got = vec![0.0f32; rows * cfg.output_dim];
                fp32.clone()
                    .with_fp32_tier(tier)
                    .forward_into(&x, cond, rows, &mut sc_fp, &mut got)
                    .expect("fp32 tier");
                let max_err = max_abs_diff_finite(&got, &ref_fp);
                assert!(
                    max_err < 1e-5,
                    "SimBaV2 FP32 tier drift {max_err} (cfg[{ci}] {act:?} {tier:?})"
                );
            }

            // 2. W8 & W4Group32 0-ULP cross-backend parity (exercises ReluSq NNZ automatically!).
            for (qname, qnet) in [("W8", &w8), ("W4", &w4)] {
                let mut sc = qnet.scratch(rows);
                let mut ref_q = vec![0.0f32; rows * cfg.output_dim];
                qnet.clone()
                    .with_backend(VnniBackend::Scalar)
                    .forward_into(&x, cond, rows, &mut sc, &mut ref_q)
                    .expect("quant scalar");
                for &be in &backends {
                    let mut got_q = vec![0.0f32; rows * cfg.output_dim];
                    qnet.clone()
                        .with_backend(be)
                        .forward_into(&x, cond, rows, &mut sc, &mut got_q)
                        .expect("quant backend");
                    for i in 0..got_q.len() {
                        assert_eq!(
                            got_q[i].to_bits(),
                            ref_q[i].to_bits(),
                            "SimBaV2 {qname} 0-ULP mismatch cfg[{ci}] {act:?} be={be:?} idx={i}"
                        );
                    }
                }
            }

            // 3. `.cbin` (`CDNS`) roundtrip + header flags + corruption rejection.
            for net in [&fp32, &w8, &w4] {
                let mut bytes = Vec::new();
                net.write_cbin(&mut bytes).expect("write_cbin");
                let hdr = parse_dense_cbin_header(&bytes).expect("parse header");
                assert_eq!(hdr.version, CBIN_DENSE_VERSION);
                assert_eq!(hdr.config, *cfg);
                assert_eq!(hdr.activation(), act);
                assert_eq!(hdr.flags, act.to_flag_bits());
                assert_eq!(
                    bytes.len() as u64,
                    CBIN_DENSE_HEADER_BYTES as u64 + hdr.payload_len
                );

                let reloaded =
                    CpuDenseNet::from_cbin_bytes(&bytes, Some(cfg.schema_hash)).expect("reload");
                assert_eq!(reloaded.activation(), act);
                let mut bytes2 = Vec::new();
                reloaded.write_cbin(&mut bytes2).expect("rewrite");
                assert_eq!(bytes, bytes2);

                let mut sc = net.scratch(rows);
                let mut o1 = vec![0.0f32; rows * cfg.output_dim];
                let mut o2 = vec![0.0f32; rows * cfg.output_dim];
                net.forward_into(&x, cond, rows, &mut sc, &mut o1).unwrap();
                reloaded
                    .forward_into(&x, cond, rows, &mut sc, &mut o2)
                    .unwrap();
                for (a, b) in o1.iter().zip(o2.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }

                // Unknown flags (bit 0 = 0x0001 or bit 2 = 0x0004) must still be rejected.
                for bad_flag in [0x0001u16, 0x0004u16, CBIN_DENSE_FLAG_ACT_RELU_SQ | 0x0001] {
                    let mut bad = bytes.clone();
                    bad[10..12].copy_from_slice(&bad_flag.to_le_bytes());
                    assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());
                }
            }

            // 4. `c_shift` scalar anchor preserves physical input magnitude (x vs 10*x).
            let x1 = gen_vec(&mut rng, cfg.input_dim, 0.3);
            let x10: Vec<f32> = x1.iter().map(|v| v * 10.0).collect();
            let c1 = (cfg.cond_dim > 0).then(|| gen_vec(&mut rng, cfg.cond_dim, 0.5));
            let mut o1 = vec![0.0f32; cfg.output_dim];
            let mut o10 = vec![0.0f32; cfg.output_dim];
            fp32.forward_into(&x1, c1.as_deref(), 1, &mut sc_fp, &mut o1)
                .unwrap();
            fp32.forward_into(&x10, c1.as_deref(), 1, &mut sc_fp, &mut o10)
                .unwrap();
            let max_diff = max_abs_diff_finite(&o1, &o10);
            assert!(
                max_diff > 1e-3,
                "c_shift must preserve magnitude distinction between x and 10*x (got diff={max_diff})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Part B2 (Burn): SimBaV2 Forward Parity, Finite-Diff Grads, Sphere Proj, & Convergence Smoke
// ---------------------------------------------------------------------------

#[cfg(feature = "burn-ndarray")]
mod burn_tests {
    use super::*;
    use burn_autodiff::Autodiff;
    use burn_core::module::Param;
    use burn_core::tensor::backend::AutodiffBackend;
    use burn_core::tensor::{Tensor, TensorData};
    use burn_ndarray::NdArray;
    use burn_nn::{LayerNorm, Linear};
    use cortex_nn::dense_burn::{SimBaFilmNet, SimBaV2Net};

    type TestB = Autodiff<NdArray<f32>>;

    fn sgd_param<const D: usize>(
        p: &mut Param<Tensor<TestB, D>>,
        grads: &<TestB as AutodiffBackend>::Gradients,
        lr: f32,
    ) {
        let g = p.grad(grads).expect("expected gradient");
        let next = p.val().inner() - g * lr;
        *p = Param::initialized(p.id, Tensor::<TestB, D>::from_inner(next).require_grad());
    }

    fn sgd_linear(
        lin: &mut Linear<TestB>,
        grads: &<TestB as AutodiffBackend>::Gradients,
        lr: f32,
    ) {
        sgd_param(&mut lin.weight, grads, lr);
        if let Some(b) = lin.bias.as_mut() {
            sgd_param(b, grads, lr);
        }
    }

    fn sgd_ln(
        ln: &mut LayerNorm<TestB>,
        grads: &<TestB as AutodiffBackend>::Gradients,
        lr: f32,
    ) {
        sgd_param(&mut ln.gamma, grads, lr);
        if let Some(b) = ln.beta.as_mut() {
            sgd_param(b, grads, lr);
        }
    }

    #[test]
    fn wave44b_simbav2_burn_parity_finite_diff_grads_and_sphere_proj() {
        let device = Default::default();
        let mut rng = SplitMix64::new(44_3001);

        // 1. Forward parity vs CpuDenseNet across Gelu & ReluSq, with & without FiLM.
        for (cond_dim, act) in [
            (8usize, DenseActivation::Gelu),
            (8usize, DenseActivation::ReluSq),
            (0usize, DenseActivation::ReluSq),
        ] {
            let cfg = DenseConfig {
                arch: DenseArch::SimBaV2,
                input_dim: 24,
                hidden_dim: 32,
                output_dim: 12,
                cond_dim,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("simbav2_burn", 1),
            };
            let mut model = SimBaV2Net::<TestB>::new(&cfg, &device).with_activation(act);
            let cpu_fp = model.export_cpu_dense(DenseQuantMode::Fp32).expect("fp32");
            let cpu_w8 = model.export_cpu_dense(DenseQuantMode::W8).expect("w8");

            let reloaded = SimBaV2Net::<TestB>::new(&cfg, &device)
                .load_from_cpu_dense(&cpu_fp, &device)
                .expect("reload");
            assert_eq!(model.flatten_weights(), reloaded.flatten_weights());
            assert_eq!(reloaded.activation, act);

            let rows = 6usize;
            let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.5);
            let cond_v = (cond_dim > 0).then(|| gen_vec(&mut rng, rows * cond_dim, 1.0));
            let x_t = Tensor::<TestB, 2>::from_data(
                TensorData::new(x.clone(), [rows, cfg.input_dim]),
                &device,
            );
            let c_t = cond_v.as_ref().map(|cv| {
                Tensor::<TestB, 2>::from_data(TensorData::new(cv.clone(), [rows, cond_dim]), &device)
            });

            let burn_out = model
                .forward(x_t, c_t)
                .into_data()
                .to_vec::<f32>()
                .expect("burn out");
            let mut sc = cpu_fp.scratch(rows);
            let mut cpu_out = vec![0.0f32; rows * cfg.output_dim];
            cpu_fp
                .forward_into(&x, cond_v.as_deref(), rows, &mut sc, &mut cpu_out)
                .expect("cpu fp32");
            let max_err = max_abs_diff_finite(&burn_out, &cpu_out);
            assert!(
                max_err < 1e-5,
                "SimBaV2 Burn vs CpuDenseNet(Fp32) drift {max_err} (cond={cond_dim}, {act:?})"
            );

            // Check W8 quant parity stays accurate.
            let mut sc_w8 = cpu_w8.scratch(rows);
            let mut w8_out = vec![0.0f32; rows * cfg.output_dim];
            cpu_w8
                .forward_into(&x, cond_v.as_deref(), rows, &mut sc_w8, &mut w8_out)
                .expect("cpu w8");
            let w8_err = max_abs_diff_finite(&burn_out, &w8_out);
            assert!(w8_err < 0.08, "SimBaV2 W8 drift too large: {w8_err}");

            // Verify project_weights_unit_sphere() restores exact unit column norms & preserves ParamIds.
            let id_in = model.in_proj.weight.id;
            let id_anc = model.c_anchor_proj.id;
            let id_fc1 = model.blocks[0].fc1.weight.id;
            let flat_scaled: Vec<f32> = model.flatten_weights().iter().map(|v| v * 3.7).collect();
            model = model
                .load_from_fp32_weights(&flat_scaled, &device)
                .expect("load scaled");
            model.project_weights_unit_sphere();
            assert_eq!(model.in_proj.weight.id, id_in);
            assert_eq!(model.c_anchor_proj.id, id_anc);
            assert_eq!(model.blocks[0].fc1.weight.id, id_fc1);

            let check_col_norms = |w: &[f32], extra: Option<&[f32]>, d_in: usize, d_out: usize| {
                for o in 0..d_out {
                    let mut sq = extra.map_or(0.0f32, |e| e[o] * e[o]);
                    for k in 0..d_in {
                        let v = w[k * d_out + o];
                        sq += v * v;
                    }
                    let norm = sq.sqrt();
                    assert!(
                        (norm - 1.0).abs() < 1e-4,
                        "column {o} norm {norm} != 1.0 after project_weights_unit_sphere"
                    );
                }
            };
            let w_in = model.in_proj.weight.val().into_data().to_vec::<f32>().unwrap();
            let a_in = model.c_anchor_proj.val().into_data().to_vec::<f32>().unwrap();
            check_col_norms(&w_in, Some(&a_in), cfg.input_dim, cfg.hidden_dim);
            for blk in &model.blocks {
                let w1 = blk.fc1.weight.val().into_data().to_vec::<f32>().unwrap();
                let w2 = blk.fc2.weight.val().into_data().to_vec::<f32>().unwrap();
                check_col_norms(&w1, None, cfg.hidden_dim, cfg.hidden_dim * 2);
                check_col_norms(&w2, None, cfg.hidden_dim * 2, cfg.hidden_dim);
            }
        }

        // 2. Finite-difference gradient check across EVERY SimBaV2 parameter group.
        let fd_cfg = DenseConfig {
            arch: DenseArch::SimBaV2,
            input_dim: 6,
            hidden_dim: 8,
            output_dim: 4,
            cond_dim: 4,
            blocks: 2,
            schema_hash: DenseConfig::compute_schema_hash("simbav2_fd", 1),
        };
        let model = SimBaV2Net::<TestB>::new(&fd_cfg, &device).with_activation(DenseActivation::ReluSq);
        let x_vec = gen_vec(&mut rng, 3 * fd_cfg.input_dim, 1.0);
        let c_vec = gen_vec(&mut rng, 3 * fd_cfg.cond_dim, 1.0);
        let y_vec = gen_vec(&mut rng, 3 * fd_cfg.output_dim, 1.0);

        let x_t = Tensor::<TestB, 2>::from_data(
            TensorData::new(x_vec.clone(), [3, fd_cfg.input_dim]),
            &device,
        );
        let c_t = Tensor::<TestB, 2>::from_data(
            TensorData::new(c_vec.clone(), [3, fd_cfg.cond_dim]),
            &device,
        );
        let y_t = Tensor::<TestB, 2>::from_data(
            TensorData::new(y_vec.clone(), [3, fd_cfg.output_dim]),
            &device,
        );

        let diff = model.forward(x_t.clone(), Some(c_t.clone())) - y_t.clone();
        let loss = (diff.clone() * diff).mean();
        let grads = loss.backward();

        // Collect flattened analytic gradients in exact canonical parameter order.
        let mut analytic = Vec::with_capacity(fd_cfg.param_count());
        let push_g1 = |p: &Param<Tensor<TestB, 1>>, dst: &mut Vec<f32>| {
            let g = p.grad(&grads).expect("1D grad").into_data().to_vec::<f32>().unwrap();
            dst.extend_from_slice(&g);
        };
        let push_gl = |lin: &Linear<TestB>, dst: &mut Vec<f32>| {
            let gw = lin.weight.grad(&grads).expect("w grad").into_data().to_vec::<f32>().unwrap();
            let gb = lin
                .bias
                .as_ref()
                .unwrap()
                .grad(&grads)
                .expect("b grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            dst.extend_from_slice(&gw);
            dst.extend_from_slice(&gb);
        };
        push_g1(&model.c_shift, &mut analytic);
        push_g1(&model.c_anchor_proj, &mut analytic);
        push_gl(&model.in_proj, &mut analytic);
        push_gl(model.film_linear.as_ref().unwrap(), &mut analytic);
        for blk in &model.blocks {
            push_gl(&blk.fc1, &mut analytic);
            push_gl(&blk.fc2, &mut analytic);
            push_g1(&blk.alpha_logit, &mut analytic);
        }
        push_gl(&model.head, &mut analytic);
        assert_eq!(analytic.len(), fd_cfg.param_count());
        assert!(analytic.iter().all(|g| g.is_finite()));

        // Sample indices covering every single parameter group (c_shift, c_anchor_proj, in_proj,
        // film_linear, blk0.fc1, blk0.fc2, blk0.alpha_logit, blk1.alpha_logit, head).
        let base_flat = model.flatten_weights();
        let h = fd_cfg.hidden_dim;
        let wide = h * 2;
        let off_anchor = 1;
        let off_in = off_anchor + h;
        let off_film = off_in + fd_cfg.input_dim * h + h;
        let off_b0_fc1 = off_film + fd_cfg.cond_dim * wide + wide;
        let off_b0_fc2 = off_b0_fc1 + h * wide + wide;
        let off_b0_alpha = off_b0_fc2 + wide * h + h;
        let off_b1_alpha = off_b0_alpha + 1 + h * wide + wide + wide * h + h;
        let off_head = off_b1_alpha + 1;
        let check_indices = [
            0, // c_shift
            off_anchor + 2,
            off_in + 5,
            off_film + 3,
            off_b0_fc1 + 7,
            off_b0_fc2 + 11,
            off_b0_alpha,
            off_b1_alpha,
            off_head + 3,
        ];

        let eps = 2e-3f32;
        let eval_loss = |flat: &[f32]| -> f32 {
            let cpu = CpuDenseNet::from_fp32_weights(fd_cfg, DenseQuantMode::Fp32, flat)
                .unwrap()
                .with_activation(DenseActivation::ReluSq);
            let mut sc = cpu.scratch(3);
            let mut pred = vec![0.0f32; 3 * fd_cfg.output_dim];
            cpu.forward_into(&x_vec, Some(&c_vec), 3, &mut sc, &mut pred)
                .unwrap();
            pred.iter()
                .zip(y_vec.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / pred.len() as f32
        };

        for &idx in &check_indices {
            let mut plus = base_flat.clone();
            let mut minus = base_flat.clone();
            plus[idx] += eps;
            minus[idx] -= eps;
            let fd = (eval_loss(&plus) - eval_loss(&minus)) / (2.0 * eps);
            let an = analytic[idx];
            let tol = 2e-3 + 2e-2 * an.abs().max(fd.abs());
            assert!(
                (an - fd).abs() <= tol,
                "SimBaV2 finite-diff grad mismatch at param[{idx}]: analytic={an:.6} vs fd={fd:.6} (tol={tol:.6})"
            );
        }
    }

    #[test]
    fn wave44b_simbav2_vs_simbafilm_nonstationary_smoke() {
        let device = Default::default();
        let (in_dim, hidden_dim, out_dim, cond_dim, blocks) = (16usize, 32, 4, 4, 2);
        let film_cfg = DenseConfig {
            arch: DenseArch::SimBaFilm,
            input_dim: in_dim,
            hidden_dim,
            output_dim: out_dim,
            cond_dim,
            blocks,
            schema_hash: DenseConfig::compute_schema_hash("smoke_film", 1),
        };
        let v2_cfg = DenseConfig {
            arch: DenseArch::SimBaV2,
            input_dim: in_dim,
            hidden_dim,
            output_dim: out_dim,
            cond_dim,
            blocks,
            schema_hash: DenseConfig::compute_schema_hash("smoke_v2", 1),
        };

        // Non-stationary, high-variance synthetic regression-control task:
        // Phase 1 (steps 0..40): scale 1.0 inputs -> smooth nonlinear control target.
        // Phase 2 (steps 40..80): regime shift with 8x input variance + shifted target sign/scale!
        let mut rng_data = SplitMix64::new(44_4001);
        let n_batch = 32usize;
        let gen_phase = |rng: &mut SplitMix64, x_scale: f32, sign: f32| {
            let x = gen_vec(rng, n_batch * in_dim, x_scale);
            let c = gen_vec(rng, n_batch * cond_dim, 1.0);
            let mut y = vec![0.0f32; n_batch * out_dim];
            for r in 0..n_batch {
                let xr = &x[r * in_dim..(r + 1) * in_dim];
                let cr = &c[r * cond_dim..(r + 1) * cond_dim];
                let mag = xr.iter().map(|v| v * v).sum::<f32>().sqrt();
                for o in 0..out_dim {
                    let lin = xr[o] * 0.4 - xr[o + 4] * 0.3 + cr[o % cond_dim] * 0.5;
                    y[r * out_dim + o] = sign * (lin.tanh() + 0.15 * (mag / (1.0 + mag)));
                }
            }
            (x, c, y)
        };
        let (x1, c1, y1) = gen_phase(&mut rng_data, 1.0, 1.0);
        let (x2, c2, y2) = gen_phase(&mut rng_data, 8.0, -1.5);

        let to_t2 = |v: &[f32], r: usize, c: usize| {
            Tensor::<TestB, 2>::from_data(TensorData::new(v.to_vec(), [r, c]), &device)
        };
        let (x1_t, c1_t, y1_t) = (to_t2(&x1, n_batch, in_dim), to_t2(&c1, n_batch, cond_dim), to_t2(&y1, n_batch, out_dim));
        let (x2_t, c2_t, y2_t) = (to_t2(&x2, n_batch, in_dim), to_t2(&c2, n_batch, cond_dim), to_t2(&y2, n_batch, out_dim));

        let cpu_film_init =
            CpuDenseNet::deterministic_init(film_cfg, DenseQuantMode::Fp32, 44_4002).unwrap();
        let cpu_v2_init =
            CpuDenseNet::deterministic_init(v2_cfg, DenseQuantMode::Fp32, 44_4002)
                .unwrap()
                .with_activation(DenseActivation::ReluSq);

        let mut m_film = SimBaFilmNet::<TestB>::new(&film_cfg, &device)
            .load_from_cpu_dense(&cpu_film_init, &device)
            .unwrap();
        let mut m_v2 = SimBaV2Net::<TestB>::new(&v2_cfg, &device)
            .load_from_cpu_dense(&cpu_v2_init, &device)
            .unwrap();

        let lr = 0.08f32;
        let mut film_p1_start = 0.0f32;
        let mut film_p1_end = 0.0f32;
        let mut film_p2_start = 0.0f32;
        let mut film_p2_end = 0.0f32;
        let mut v2_p1_start = 0.0f32;
        let mut v2_p1_end = 0.0f32;
        let mut v2_p2_start = 0.0f32;
        let mut v2_p2_end = 0.0f32;

        for step in 0..80usize {
            let (xt, ct, yt) = if step < 40 {
                (&x1_t, &c1_t, &y1_t)
            } else {
                (&x2_t, &c2_t, &y2_t)
            };

            // SimBaFilm step
            let pred_f = m_film.forward(xt.clone(), Some(ct.clone()));
            let df = pred_f - yt.clone();
            let lf = (df.clone() * df).mean();
            let lf_val = lf.clone().into_data().to_vec::<f32>().unwrap()[0];
            assert!(lf_val.is_finite(), "SimBaFilm NaN at step {step}");
            let gf = lf.backward();
            sgd_linear(&mut m_film.in_proj, &gf, lr);
            if let Some(fl) = m_film.film_linear.as_mut() {
                sgd_linear(fl, &gf, lr);
            }
            for blk in &mut m_film.blocks {
                sgd_ln(&mut blk.norm, &gf, lr);
                sgd_linear(&mut blk.fc1, &gf, lr);
                sgd_linear(&mut blk.fc2, &gf, lr);
            }
            sgd_ln(&mut m_film.final_norm, &gf, lr);
            sgd_linear(&mut m_film.head, &gf, lr);

            // SimBaV2 step + unit-sphere weight projection
            let pred_v = m_v2.forward(xt.clone(), Some(ct.clone()));
            let dv = pred_v - yt.clone();
            let lv = (dv.clone() * dv).mean();
            let lv_val = lv.clone().into_data().to_vec::<f32>().unwrap()[0];
            assert!(lv_val.is_finite(), "SimBaV2 NaN at step {step}");
            let gv = lv.backward();
            sgd_param(&mut m_v2.c_shift, &gv, lr * 0.25);
            sgd_param(&mut m_v2.c_anchor_proj, &gv, lr);
            sgd_linear(&mut m_v2.in_proj, &gv, lr);
            if let Some(fl) = m_v2.film_linear.as_mut() {
                sgd_linear(fl, &gv, lr);
            }
            for blk in &mut m_v2.blocks {
                sgd_linear(&mut blk.fc1, &gv, lr);
                sgd_linear(&mut blk.fc2, &gv, lr);
                sgd_param(&mut blk.alpha_logit, &gv, lr);
            }
            sgd_linear(&mut m_v2.head, &gv, lr);
            m_v2.project_weights_unit_sphere();

            match step {
                0 => {
                    film_p1_start = lf_val;
                    v2_p1_start = lv_val;
                }
                39 => {
                    film_p1_end = lf_val;
                    v2_p1_end = lv_val;
                }
                40 => {
                    film_p2_start = lf_val;
                    v2_p2_start = lv_val;
                }
                79 => {
                    film_p2_end = lf_val;
                    v2_p2_end = lv_val;
                }
                _ => {}
            }
        }

        eprintln!(
            "[Wave 44B SimBaFilm vs SimBaV2 non-stationary smoke] \
             SimBaFilm: P1 {film_p1_start:.4}->{film_p1_end:.4}, P2(8x shift) {film_p2_start:.4}->{film_p2_end:.4} | \
             SimBaV2(ReluSq): P1 {v2_p1_start:.4}->{v2_p1_end:.4}, P2(8x shift) {v2_p2_start:.4}->{v2_p2_end:.4}"
        );
        assert!(film_p1_end < film_p1_start, "SimBaFilm P1 did not converge");
        assert!(v2_p1_end < v2_p1_start, "SimBaV2 P1 did not converge");
        assert!(film_p2_end < film_p2_start, "SimBaFilm P2 did not converge");
        assert!(v2_p2_end < v2_p2_start, "SimBaV2 P2 did not converge");
    }
}

// ---------------------------------------------------------------------------
// Part B3: FactorizedModulator Exact Parity & Validation
// ---------------------------------------------------------------------------

#[test]
fn wave44b_factorized_modulator_parity_and_validation() {
    let backends = supported_backends();
    let tiers = supported_tiers();
    let mut rng = SplitMix64::new(44_5001);

    // Validation checks.
    let base_ok = QuantLinearW8::from_f32_row_major(&[0.1; 16], None, 4, 4);
    assert!(FactorizedModulator::try_from_f32(base_ok.clone(), &[], &[], 0).is_err());
    assert!(FactorizedModulator::try_from_f32(base_ok.clone(), &[0.0; 7], &[0.0; 8], 2).is_err());
    assert!(FactorizedModulator::try_from_f32(base_ok.clone(), &[f32::NAN; 8], &[0.0; 8], 2).is_err());

    for &(rows, in_dim, out_dim, rank, cond_dim) in &[
        (1usize, 17, 23, 5, 6),
        (4, 192, 512, 4, 16),
        (4, 192, 512, 8, 16),
        (1, 768, 1344, 16, 16),
    ] {
        let w = gen_vec(&mut rng, in_dim * out_dim, 0.5 / (in_dim as f32).sqrt());
        let b = gen_vec(&mut rng, out_dim, 0.15);
        let v = gen_vec(&mut rng, rank * in_dim, 0.15);
        let u = gen_vec(&mut rng, out_dim * rank, 0.15);
        let gw = gen_vec(&mut rng, cond_dim * rank, 0.3);
        let gb = gen_vec(&mut rng, rank, 0.2);
        let cond = gen_vec(&mut rng, cond_dim, 1.0);
        let x = gen_sparse_relu_sq(&mut rng, rows, in_dim, 0.80, true);

        let base = QuantLinearW8::from_f32_row_major(&w, Some(&b), in_dim, out_dim);
        let fm = FactorizedModulator::try_from_f32(base.clone(), &v, &u, rank)
            .expect("valid modulator")
            .with_context_gate(&gw, &gb, cond_dim)
            .expect("valid gate");

        let mut gate = vec![0.0f32; rank];
        fm.eval_gate_into(&cond, &mut gate).expect("eval gate");
        // Verify gate matches FP64 reference.
        for k in 0..rank {
            let mut ref_g = gb[k] as f64;
            for i in 0..cond_dim {
                ref_g += (cond[i] as f64) * (gw[i * rank + k] as f64);
            }
            assert!((gate[k] - ref_g as f32).abs() < 1e-5);
        }

        // Compute exact reference: base_w8(x) + U (diag(gate) (V x)) in FP64.
        let mut sc = QuantLinearScratch::for_dims(rows, in_dim);
        let mut base_out = vec![0.0f32; rows * out_dim];
        base.forward_with_backend(&x, rows, &mut sc, &mut base_out, VnniBackend::Scalar);
        let mut ref_out = base_out.clone();
        for r in 0..rows {
            let xr = &x[r * in_dim..(r + 1) * in_dim];
            let mut z = vec![0.0f64; rank];
            for k in 0..rank {
                let mut d = 0.0f64;
                for i in 0..in_dim {
                    d += (xr[i] as f64) * (v[k * in_dim + i] as f64);
                }
                z[k] = d * (gate[k] as f64);
            }
            for o in 0..out_dim {
                let mut acc = ref_out[r * out_dim + o] as f64;
                for k in 0..rank {
                    acc += (u[o * rank + k] as f64) * z[k];
                }
                ref_out[r * out_dim + o] = acc as f32;
            }
        }

        for &tier in &tiers {
            let fm_t = fm.clone().with_fp32_tier(tier);
            let mut dense_scalar = vec![0.0f32; rows * out_dim];
            fm_t.forward_modulated_with_backend(
                &x,
                &gate,
                rows,
                &mut sc,
                &mut dense_scalar,
                VnniBackend::Scalar,
            );
            let max_err = max_abs_diff_finite(&dense_scalar, &ref_out);
            assert!(
                max_err < 1e-4,
                "FactorizedModulator drift {max_err} (shape={rows}x{in_dim}->{out_dim} r={rank} tier={tier:?})"
            );

            // 0-ULP bit-exact parity between dense & NNZ modulated paths across all VnniBackends!
            for &be in &backends {
                let mut got_dense = vec![0.0f32; rows * out_dim];
                let mut got_nnz = vec![0.0f32; rows * out_dim];
                fm_t.forward_modulated_with_backend(&x, &gate, rows, &mut sc, &mut got_dense, be);
                fm_t.forward_modulated_nnz_with_backend(&x, &gate, rows, &mut sc, &mut got_nnz, be);
                for i in 0..got_dense.len() {
                    assert_eq!(got_dense[i].to_bits(), dense_scalar[i].to_bits());
                    assert_eq!(got_nnz[i].to_bits(), dense_scalar[i].to_bits());
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Zen-5 9800X3D 2-Run Interleaved A/B Benchmark (1T, --release -C target-cpu=native)
// ---------------------------------------------------------------------------

#[ignore]
#[test]
fn bench_wave44b_nnz_and_simbav2() {
    use std::hint::black_box;
    use std::time::Instant;

    let fp32_tier = active_tier();
    let vnni_be = active_vnni_backend();
    eprintln!(
        "\n=== Wave 44B Zen-5 2-Run Interleaved Bench (tier={fp32_tier:?}, vnni={vnni_be:?}) ==="
    );

    let mut rng = SplitMix64::new(44_9800);
    let shapes: &[(&str, usize, usize, usize, usize)] = &[
        // (label, rows, in_dim, out_dim, inner_iters)
        ("192->512", 1, 192, 512, 200),
        ("192->512", 4, 192, 512, 80),
        ("512->192", 1, 512, 192, 200),
        ("512->192", 4, 512, 192, 80),
        ("768->1344", 1, 768, 1344, 60),
        ("768->1344", 4, 768, 1344, 24),
    ];
    let sparsities = [0.0f32, 0.50, 0.75, 0.85, 0.95];

    for (mode_name, clustered) in [("ReLU2_4B_Clustered", true), ("IID_Element_Sparse", false)] {
        eprintln!("\n--- NNZ Activation-Sparse W8 & W4 ({mode_name}, 2 interleaved runs, p50 us) ---");
        for &(label, rows, in_dim, out_dim, inner) in shapes {
            let w = gen_vec(&mut rng, in_dim * out_dim, 0.5 / (in_dim as f32).sqrt());
            let b = gen_vec(&mut rng, out_dim, 0.1);
            let l_w8 = QuantLinearW8::from_f32_row_major(&w, Some(&b), in_dim, out_dim);
            let l_w4 = QuantLinearW4::from_f32_row_major(&w, Some(&b), in_dim, out_dim);
            let mut sc = QuantLinearScratch::for_dims(rows, in_dim);
            let mut out_a = vec![0.0f32; rows * out_dim];
            let mut out_b = vec![0.0f32; rows * out_dim];

            for &sp in &sparsities {
                let x = gen_sparse_relu_sq(&mut rng, rows, in_dim, sp, clustered);
                // Verify 0-ULP before timing.
                l_w8.forward(&x, rows, &mut sc, &mut out_a);
                l_w8.forward_nnz(&x, rows, &mut sc, &mut out_b);
                assert_eq!(out_a, out_b);
                let chunk_active = sc.nnz_count(0) as f64 / (in_dim.div_ceil(4) as f64) * 100.0;
                l_w4.forward(&x, rows, &mut sc, &mut out_a);
                l_w4.forward_nnz(&x, rows, &mut sc, &mut out_b);
                assert_eq!(out_a, out_b);

                let mut measure = |run_fn: &mut dyn FnMut(&mut QuantLinearScratch, &mut [f32])| -> f64 {
                    for _ in 0..8 {
                        run_fn(&mut sc, &mut out_a);
                    }
                    let mut samples = Vec::with_capacity(21);
                    for _ in 0..21 {
                        let t0 = Instant::now();
                        for _ in 0..inner {
                            run_fn(&mut sc, &mut out_a);
                        }
                        samples.push(t0.elapsed().as_secs_f64() * 1e6 / inner as f64);
                    }
                    samples.sort_by(f64::total_cmp);
                    samples[samples.len() / 2]
                };

                // 2 interleaved runs (A/B, B/A).
                let w8_d1 = measure(&mut |s, o| l_w8.forward(black_box(&x), rows, s, black_box(o)));
                let w8_n1 = measure(&mut |s, o| l_w8.forward_nnz(black_box(&x), rows, s, black_box(o)));
                let w8_n2 = measure(&mut |s, o| l_w8.forward_nnz(black_box(&x), rows, s, black_box(o)));
                let w8_d2 = measure(&mut |s, o| l_w8.forward(black_box(&x), rows, s, black_box(o)));

                let w4_d1 = measure(&mut |s, o| l_w4.forward(black_box(&x), rows, s, black_box(o)));
                let w4_n1 = measure(&mut |s, o| l_w4.forward_nnz(black_box(&x), rows, s, black_box(o)));
                let w4_n2 = measure(&mut |s, o| l_w4.forward_nnz(black_box(&x), rows, s, black_box(o)));
                let w4_d2 = measure(&mut |s, o| l_w4.forward(black_box(&x), rows, s, black_box(o)));

                let w8_d = 0.5 * (w8_d1 + w8_d2);
                let w8_n = 0.5 * (w8_n1 + w8_n2);
                let w4_d = 0.5 * (w4_d1 + w4_d2);
                let w4_n = 0.5 * (w4_n1 + w4_n2);

                eprintln!(
                    "  {label:9} B={rows} sp={:2.0}% (nnz4B={:4.1}%) | \
                     W8: {w8_d:6.2}us -> {w8_n:6.2}us ({:4.2}x) | \
                     W4: {w4_d:6.2}us -> {w4_n:6.2}us ({:4.2}x)",
                    sp * 100.0,
                    chunk_active,
                    w8_d / w8_n,
                    w4_d / w4_n,
                );
            }
        }
    }

    // FactorizedModulator overhead vs bare QuantLinearW8.
    eprintln!("\n--- FactorizedModulator Overhead vs Bare QuantLinearW8 (p50 us, 2 interleaved runs) ---");
    for &(label, rows, in_dim, out_dim, inner) in &[
        ("192->512", 1usize, 192, 512, 200),
        ("192->512", 4, 192, 512, 80),
        ("768->1344", 1, 768, 1344, 60),
        ("768->1344", 4, 768, 1344, 24),
    ] {
        let w = gen_vec(&mut rng, in_dim * out_dim, 0.5 / (in_dim as f32).sqrt());
        let b = gen_vec(&mut rng, out_dim, 0.1);
        let x = gen_vec(&mut rng, rows * in_dim, 1.0);
        let base = QuantLinearW8::from_f32_row_major(&w, Some(&b), in_dim, out_dim);
        let mut sc = QuantLinearScratch::for_dims(rows, in_dim);
        let mut out = vec![0.0f32; rows * out_dim];

        for &rank in &[4usize, 8, 16] {
            let v = gen_vec(&mut rng, rank * in_dim, 0.1);
            let u = gen_vec(&mut rng, out_dim * rank, 0.1);
            let gate = gen_vec(&mut rng, rank, 0.5);
            let fm = FactorizedModulator::from_f32(base.clone(), &v, &u, rank);

            let mut run_med = |f: &mut dyn FnMut(&mut QuantLinearScratch, &mut [f32])| -> f64 {
                for _ in 0..8 {
                    f(&mut sc, &mut out);
                }
                let mut samples = Vec::with_capacity(21);
                for _ in 0..21 {
                    let t0 = Instant::now();
                    for _ in 0..inner {
                        f(&mut sc, &mut out);
                    }
                    samples.push(t0.elapsed().as_secs_f64() * 1e6 / inner as f64);
                }
                samples.sort_by(f64::total_cmp);
                samples[samples.len() / 2]
            };

            let b1 = run_med(&mut |s, o| base.forward(black_box(&x), rows, s, black_box(o)));
            let m1 = run_med(&mut |s, o| {
                fm.forward_modulated_into(black_box(&x), black_box(&gate), rows, s, black_box(o))
            });
            let m2 = run_med(&mut |s, o| {
                fm.forward_modulated_into(black_box(&x), black_box(&gate), rows, s, black_box(o))
            });
            let b2 = run_med(&mut |s, o| base.forward(black_box(&x), rows, s, black_box(o)));
            let tb = 0.5 * (b1 + b2);
            let tm = 0.5 * (m1 + m2);
            let ovh_pct = (tm - tb) / tb * 100.0;
            eprintln!(
                "  {label:9} B={rows} r={rank:2} | base={tb:6.2}us -> mod={tm:6.2}us ({ovh_pct:+5.1}%)"
            );
        }
    }

    // SimBaV2 end-to-end throughput (Gelu vs ReluSq+NNZ) on 96->128->48 b=3.
    eprintln!("\n--- SimBaV2 CpuDenseNet End-to-End (96->128->48 c=16 b=3, W8 & W4, Gelu vs ReluSq+NNZ) ---");
    let cfg = DenseConfig {
        arch: DenseArch::SimBaV2,
        input_dim: 96,
        hidden_dim: 128,
        output_dim: 48,
        cond_dim: 16,
        blocks: 3,
        schema_hash: DenseConfig::compute_schema_hash("bench_simbav2", 1),
    };
    for &rows in &[1usize, 4] {
        let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.0);
        let c = gen_vec(&mut rng, rows * cfg.cond_dim, 1.0);
        let mut out = vec![0.0f32; rows * cfg.output_dim];
        for quant in [DenseQuantMode::Fp32, DenseQuantMode::W8, DenseQuantMode::W4Group32] {
            let n_gelu = CpuDenseNet::deterministic_init(cfg, quant, 44_9900)
                .unwrap()
                .with_activation(DenseActivation::Gelu);
            let n_rsq = CpuDenseNet::deterministic_init(cfg, quant, 44_9900)
                .unwrap()
                .with_activation(DenseActivation::ReluSq);
            let mut sc = n_gelu.scratch(rows);
            let inner = if rows == 1 { 200 } else { 80 };
            let mut run_net = |net: &CpuDenseNet| -> f64 {
                for _ in 0..10 {
                    net.forward_into(black_box(&x), Some(black_box(&c)), rows, &mut sc, black_box(&mut out))
                        .unwrap();
                }
                let mut samples = Vec::with_capacity(21);
                for _ in 0..21 {
                    let t0 = Instant::now();
                    for _ in 0..inner {
                        net.forward_into(
                            black_box(&x),
                            Some(black_box(&c)),
                            rows,
                            &mut sc,
                            black_box(&mut out),
                        )
                        .unwrap();
                    }
                    samples.push(t0.elapsed().as_secs_f64() * 1e6 / inner as f64);
                }
                samples.sort_by(f64::total_cmp);
                samples[samples.len() / 2]
            };
            let tg = run_net(&n_gelu);
            let tr = run_net(&n_rsq);
            eprintln!(
                "  SimBaV2 B={rows} {quant:9?} | Gelu={tg:6.2}us | ReluSq+NNZ={tr:6.2}us ({:.2}x)",
                tg / tr
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Wave 44F Hardening Regression Tests
// ---------------------------------------------------------------------------

#[test]
fn wave44f_w8_rejects_in_dim_above_max_safe_and_w_sum_scaled_overflow() {
    assert_eq!(MAX_SAFE_W8_IN_DIM, 133_144);

    // 1. K = 133_145 > MAX_SAFE_W8_IN_DIM must be rejected cleanly with Err (no i32 overflow/panic).
    let oversized_w = vec![1.0f32; MAX_SAFE_W8_IN_DIM + 1];
    let err = QuantLinearW8::try_from_f32_row_major(&oversized_w, None, MAX_SAFE_W8_IN_DIM + 1, 1)
        .expect_err("in_dim=133_145 must be rejected");
    assert!(
        err.contains("MAX_SAFE_W8_IN_DIM"),
        "unexpected error for oversized in_dim: {err}"
    );

    // 2. Finite weights [2e38, 2e38, 0.0, 0.0] produce infinite w_sum_scaled -> must return Err.
    let huge_w = [2e38f32, 2e38f32, 0.0, 0.0];
    let err2 = QuantLinearW8::try_from_f32_row_major(&huge_w, None, 4, 1)
        .expect_err("[2e38, 2e38, 0, 0] must be rejected due to non-finite w_sum_scaled");
    assert!(
        err2.contains("w_sum_scaled") || err2.contains("non-finite"),
        "unexpected error for w_sum_scaled overflow: {err2}"
    );
}

#[test]
fn wave44f_factorized_modulator_rejects_poisoned_cond_overflow_and_gate() {
    let base = QuantLinearW8::try_from_f32_row_major(&[0.25f32; 16], None, 4, 4).unwrap();
    let fm = FactorizedModulator::try_from_f32(base, &[0.1f32; 8], &[0.1f32; 8], 2)
        .unwrap()
        .with_context_gate(&[1e20f32, 0.5, 1e20f32, 0.5], &[0.0, 0.0], 2)
        .unwrap();

    // 1. Non-finite conditioning rejected without modifying cached gate.
    let mut gate = [0.25f32, -0.5f32];
    assert!(fm.eval_gate_into(&[f32::NAN, 1.0], &mut gate).is_err());
    assert_eq!(gate, [0.25f32, -0.5f32]);
    assert!(fm.eval_gate_into(&[f32::INFINITY, 0.0], &mut gate).is_err());
    assert_eq!(gate, [0.25f32, -0.5f32]);

    // 2. Finite conditioning + finite weights overflowing FMA -> Err, never publishing NaN/Inf!
    assert!(
        fm.eval_gate_into(&[1e20f32, 1e20f32], &mut gate).is_err(),
        "overflowing FMA in eval_gate_into must return Err"
    );
    assert!(
        gate.iter().all(|v| v.is_finite()),
        "eval_gate_into must never publish NaN/Inf on overflow: {gate:?}"
    );
    assert_eq!(gate, [0.25f32, -0.5f32]);

    // 3. Poisoned runtime cached gate rejected by forward_modulated_into & forward_modulated_nnz_into.
    for bad_gate in [[f32::NAN, 1.0f32], [0.0f32, f32::INFINITY]] {
        let mut sc = QuantLinearScratch::for_dims(2, 4);
        let mut out = [0.0f32; 4];
        let r1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            fm.forward_modulated_into(&[1.0f32; 4], &bad_gate, 1, &mut sc, &mut out);
        }));
        assert!(r1.is_err(), "poisoned gate {bad_gate:?} must be rejected");
        let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            fm.forward_modulated_nnz_into(&[1.0f32; 4], &bad_gate, 1, &mut sc, &mut out);
        }));
        assert!(r2.is_err(), "poisoned gate {bad_gate:?} must be rejected in NNZ path");
    }
}

#[test]
fn wave44f_with_fp32_tier_host_support_guard() {
    assert!(SimdTier::Scalar.is_supported_on_host());
    assert!(active_tier().is_supported_on_host());

    let cfg = DenseConfig {
        arch: DenseArch::SimBaV2,
        input_dim: 8,
        hidden_dim: 16,
        output_dim: 4,
        cond_dim: 0,
        blocks: 1,
        schema_hash: DenseConfig::compute_schema_hash("tier_guard", 1),
    };
    let net = CpuDenseNet::deterministic_init(cfg, DenseQuantMode::Fp32, 44_910).unwrap();
    let base = QuantLinearW8::try_from_f32_row_major(&[0.25f32; 16], None, 4, 4).unwrap();
    let fm = FactorizedModulator::try_from_f32(base, &[0.1f32; 8], &[0.1f32; 8], 2).unwrap();

    for tier in [SimdTier::Scalar, SimdTier::Avx2, SimdTier::Avx512] {
        let res_net = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = net.clone().with_fp32_tier(tier);
        }));
        let res_fm = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = fm.clone().with_fp32_tier(tier);
        }));
        assert_eq!(
            res_net.is_ok(),
            tier.is_supported_on_host(),
            "CpuDenseNet::with_fp32_tier({tier:?}) support mismatch"
        );
        assert_eq!(
            res_fm.is_ok(),
            tier.is_supported_on_host(),
            "FactorizedModulator::with_fp32_tier({tier:?}) support mismatch"
        );
    }
}

#[test]
fn wave44f_hyperspherical_norm_1e20_no_overflow_cpu() {
    let cfg = DenseConfig {
        arch: DenseArch::SimBaV2,
        input_dim: 16,
        hidden_dim: 32,
        output_dim: 8,
        cond_dim: 0,
        blocks: 2,
        schema_hash: DenseConfig::compute_schema_hash("norm_1e20_cpu", 1),
    };
    let net = CpuDenseNet::deterministic_init(cfg, DenseQuantMode::Fp32, 44_920)
        .unwrap()
        .with_activation(DenseActivation::ReluSq);

    // Direction vector at 1e20f32 (x^2 = 1e40 -> Inf without max-abs scaling!) vs 1e4f32.
    let mut x_huge = vec![0.0f32; 2 * cfg.input_dim];
    let mut x_ref = vec![0.0f32; 2 * cfg.input_dim];
    for i in 0..x_huge.len() {
        let dir = if i % 2 == 0 { 1.0f32 } else { -0.5f32 };
        x_huge[i] = dir * 1e20f32;
        x_ref[i] = dir * 1e4f32;
    }

    for &tier in &supported_tiers() {
        let tnet = net.clone().with_fp32_tier(tier);
        let mut sc = tnet.scratch(2);
        let mut out_huge = vec![0.0f32; 2 * cfg.output_dim];
        let mut out_ref = vec![0.0f32; 2 * cfg.output_dim];
        tnet.forward_into(&x_huge, None, 2, &mut sc, &mut out_huge)
            .unwrap();
        tnet.forward_into(&x_ref, None, 2, &mut sc, &mut out_ref)
            .unwrap();
        assert!(
            out_huge.iter().all(|v| v.is_finite()),
            "SimBaV2 CPU 1e20 input produced non-finite output on {tier:?}: {out_huge:?}"
        );
        // At 1e4 and 1e20, c_shift/||x|| ~ 0 so both normalize to the same unit direction!
        let err = max_abs_diff_finite(&out_huge, &out_ref);
        assert!(
            err < 1e-3,
            "SimBaV2 CPU 1e20 direction drifted from 1e4 reference (err={err}, tier={tier:?})"
        );
    }
}

#[cfg(feature = "burn-ndarray")]
#[test]
fn wave44f_hyperspherical_norm_1e20_no_overflow_burn() {
    use burn_core::tensor::{Tensor, TensorData};
    use burn_ndarray::NdArray;
    use cortex_nn::dense_burn::SimBaV2Net;

    type CpuB = NdArray<f32>;
    let device = Default::default();
    let cfg = DenseConfig {
        arch: DenseArch::SimBaV2,
        input_dim: 16,
        hidden_dim: 32,
        output_dim: 8,
        cond_dim: 0,
        blocks: 2,
        schema_hash: DenseConfig::compute_schema_hash("norm_1e20_burn", 1),
    };
    let mut model = SimBaV2Net::<CpuB>::new(&cfg, &device);
    let cpu = model.export_cpu_dense(DenseQuantMode::Fp32).unwrap();

    // 1. Forward on 1e20f32 inputs: must match CPU and never collapse to 0 or NaN.
    let mut x_huge = vec![0.0f32; 2 * cfg.input_dim];
    for (i, dst) in x_huge.iter_mut().enumerate() {
        *dst = if i % 3 == 0 { -1.0f32 } else { 1.0f32 } * 1e20f32;
    }
    let x_t = Tensor::<CpuB, 2>::from_data(TensorData::new(x_huge.clone(), [2, cfg.input_dim]), &device);
    let burn_out = model.forward(x_t, None).into_data().to_vec::<f32>().unwrap();
    let mut sc = cpu.scratch(2);
    let mut cpu_out = vec![0.0f32; 2 * cfg.output_dim];
    cpu.forward_into(&x_huge, None, 2, &mut sc, &mut cpu_out).unwrap();

    let diff = max_abs_diff_finite(&burn_out, &cpu_out);
    assert!(
        diff < 1e-4,
        "Burn vs CPU SimBaV2 1e20 forward drift={diff}: burn={burn_out:?}, cpu={cpu_out:?}"
    );

    // 2. project_weights_unit_sphere() on 1e20f32 weights: must restore unit column norms cleanly!
    let huge_flat: Vec<f32> = model
        .flatten_weights()
        .into_iter()
        .enumerate()
        .map(|(i, _)| if i % 2 == 0 { 1e20f32 } else { -1e20f32 })
        .collect();
    model = model.load_from_fp32_weights(&huge_flat, &device).unwrap();
    model.project_weights_unit_sphere();

    let w_fc1 = model.blocks[0]
        .fc1
        .weight
        .val()
        .into_data()
        .to_vec::<f32>()
        .unwrap();
    assert!(w_fc1.iter().all(|v| v.is_finite()), "projected 1e20 weights must be finite");
    for o in 0..cfg.hidden_dim {
        let mut sq = 0.0f32;
        for k in 0..cfg.hidden_dim {
            let v = w_fc1[k * cfg.hidden_dim + o];
            sq += v * v;
        }
        let norm = sq.sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-4,
            "projected 1e20 column {o} norm {norm} != 1.0"
        );
    }
}
