//! Wave 46C — Canonical Fixture Parity & Warmed Zero-Alloc Verification Test.
//!
//! Verifies:
//! 1. Deterministic `SplitMix64` canonical fixtures across all Wave 46 workloads
//!    (CodeDungeon `SimBaFilm` & `SimBaV2`, ItemForge Dense `768->1344->32`,
//!    NNZ Sparsity Sweep `192->512`, Spatial2d `DirectResidual` & `ConservativeFlux`,
//!    and V4 Entity Transformer `192x3`).
//! 2. Exact FP32 golden parity (`max_abs_diff_finite <= 1e-4`) across SIMD tiers and
//!    against independent raw Stock Burn 0.21 (`burn-ndarray`, never calling `dense_burn`).
//! 3. Quantized W8 / W4 / NNZ finite outputs, 0-ULP NNZ parity, and cosine/MAE envelopes.
//! 4. Warmed zero-allocation confirmation (`allocs == 0 && bytes == 0`) via counting
//!    `#[global_allocator]` + `black_box`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use cortex_env::SplitMix64;
use cortex_nn::dense_net::DenseActivation;
use cortex_nn::spatial2d::Spatial2dStepMode;
use cortex_nn::{
    CpuDenseNet, CpuSpatial2dNet, CpuV4Net, CpuV4Scratch, CpuV4VnniNet, CpuV4VnniScratch,
    CpuV4W4Net, CpuV4W4Scratch, DenseArch, DenseConfig, DenseQuantMode, PairBiasSpec,
    QuantLinearScratch, QuantLinearW4, QuantLinearW8, SimdTier, Spatial2dBoundary, Spatial2dConfig,
    Spatial2dQuantMode, V4Config,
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

fn measure_allocs(mut f: impl FnMut()) -> (usize, usize) {
    TRACK.with(|c| c.set(Some((0, 0))));
    f();
    TRACK.with(|c| c.replace(None).unwrap())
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
                        let v = 0.05 + rng.next_f32() * 2.0;
                        *slot = v * v;
                    }
                }
                k = end;
            }
        } else {
            for slot in row.iter_mut() {
                if sparsity <= 0.0 || rng.next_f32() >= sparsity {
                    let v = 0.05 + rng.next_f32() * 2.0;
                    *slot = v * v;
                }
            }
        }
    }
    x
}

fn parity_metrics(cand: &[f32], golden: &[f32]) -> (f32, f32, f32) {
    assert_eq!(cand.len(), golden.len());
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (i, (&a, &b)) in cand.iter().zip(golden.iter()).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "non-finite output at idx {i}: cand={a}, golden={b}"
        );
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d as f64;
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    let mae = (sum_abs / cand.len().max(1) as f64) as f32;
    let cosine = if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    };
    (max_abs, mae, cosine)
}

#[cfg(feature = "burn-ndarray")]
mod stock_burn_ref {
    use burn_core::module::Param;
    use burn_core::tensor::activation::{gelu, relu, sigmoid};
    use burn_core::tensor::{Int, Tensor, TensorData};
    use burn_ndarray::{NdArray, NdArrayDevice};
    use burn_nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
    use cortex_nn::config::LAYER_NORM_EPS;
    use cortex_nn::dense_net::{DenseActivation, SIMBAV2_NORM_EPS};
    use cortex_nn::math::{hl_gauss_expectation, sigmoid_f32};
    use cortex_nn::{
        DenseArch, DenseConfig, Spatial2dBurn, Spatial2dConfig, V4Config, V4Model,
    };

    type B = NdArray<f32>;

    fn load_linear(
        d_in: usize,
        d_out: usize,
        flat: &[f32],
        cursor: &mut usize,
        device: &NdArrayDevice,
    ) -> Linear<B> {
        let mut lin = LinearConfig::new(d_in, d_out).init::<B>(device);
        let w_len = d_in * d_out;
        let w_t = Tensor::<B, 2>::from_data(
            TensorData::new(flat[*cursor..*cursor + w_len].to_vec(), [d_in, d_out]),
            device,
        );
        *cursor += w_len;
        let b_t = Tensor::<B, 1>::from_data(
            TensorData::new(flat[*cursor..*cursor + d_out].to_vec(), [d_out]),
            device,
        );
        *cursor += d_out;
        lin.weight = Param::initialized(lin.weight.id, w_t);
        let b_id = lin.bias.as_ref().expect("bias").id;
        lin.bias = Some(Param::initialized(b_id, b_t));
        lin
    }

    fn load_layer_norm(
        dim: usize,
        flat: &[f32],
        cursor: &mut usize,
        device: &NdArrayDevice,
    ) -> LayerNorm<B> {
        let mut ln = LayerNormConfig::new(dim)
            .with_epsilon(LAYER_NORM_EPS as f64)
            .init::<B>(device);
        let g_t = Tensor::<B, 1>::from_data(
            TensorData::new(flat[*cursor..*cursor + dim].to_vec(), [dim]),
            device,
        );
        *cursor += dim;
        let b_t = Tensor::<B, 1>::from_data(
            TensorData::new(flat[*cursor..*cursor + dim].to_vec(), [dim]),
            device,
        );
        *cursor += dim;
        ln.gamma = Param::initialized(ln.gamma.id, g_t);
        let b_id = ln.beta.as_ref().expect("beta").id;
        ln.beta = Some(Param::initialized(b_id, b_t));
        ln
    }

    fn apply_act(act: DenseActivation, x: Tensor<B, 2>) -> Tensor<B, 2> {
        match act {
            DenseActivation::Gelu => gelu(x),
            DenseActivation::ReluSq => {
                let r = relu(x);
                r.clone() * r
            }
        }
    }

    fn l2_norm_rows(x: Tensor<B, 2>) -> Tensor<B, 2> {
        let scale = x.clone().abs().max_dim(1).clamp_min(1.0f32);
        let xs = x / scale.clone();
        let inv = scale.recip();
        let eps = inv.clone() * inv * SIMBAV2_NORM_EPS;
        let norm = ((xs.clone() * xs.clone()).sum_dim(1) + eps).sqrt();
        xs / norm
    }

    pub fn eval_dense_stock_burn(
        cfg: DenseConfig,
        act: DenseActivation,
        flat: &[f32],
        x: &[f32],
        cond: Option<&[f32]>,
        rows: usize,
    ) -> Vec<f32> {
        let device = NdArrayDevice::Cpu;
        let mut cursor = 0usize;
        let x_t = Tensor::<B, 2>::from_data(
            TensorData::new(x[..rows * cfg.input_dim].to_vec(), [rows, cfg.input_dim]),
            &device,
        );
        let cond_t = cond.map(|c| {
            Tensor::<B, 2>::from_data(
                TensorData::new(c[..rows * cfg.cond_dim].to_vec(), [rows, cfg.cond_dim]),
                &device,
            )
        });
        let h = cfg.hidden_dim;
        let wide = h * 2;
        let out_t = match cfg.arch {
            DenseArch::MlpGelu => {
                let mut cur = x_t;
                for b_idx in 0..cfg.blocks {
                    let d_in = if b_idx == 0 { cfg.input_dim } else { h };
                    let lin = load_linear(d_in, h, flat, &mut cursor, &device);
                    cur = apply_act(act, lin.forward(cur));
                }
                let head = load_linear(h, cfg.output_dim, flat, &mut cursor, &device);
                head.forward(cur)
            }
            DenseArch::SimBaFilm => {
                let in_proj = load_linear(cfg.input_dim, h, flat, &mut cursor, &device);
                let film = (cfg.cond_dim > 0)
                    .then(|| load_linear(cfg.cond_dim, wide, flat, &mut cursor, &device));
                let mut cur = in_proj.forward(x_t);
                if let (Some(fl), Some(c)) = (film, cond_t) {
                    let f = fl.forward(c);
                    let gamma = f.clone().slice([0..rows, 0..h]);
                    let beta = f.slice([0..rows, h..wide]);
                    cur = (gamma + 1.0) * cur + beta;
                }
                for _ in 0..cfg.blocks {
                    let ln = load_layer_norm(h, flat, &mut cursor, &device);
                    let fc1 = load_linear(h, wide, flat, &mut cursor, &device);
                    let fc2 = load_linear(wide, h, flat, &mut cursor, &device);
                    let n = ln.forward(cur.clone());
                    let u = apply_act(act, fc1.forward(n));
                    cur = cur + fc2.forward(u);
                }
                let final_norm = load_layer_norm(h, flat, &mut cursor, &device);
                let head = load_linear(h, cfg.output_dim, flat, &mut cursor, &device);
                head.forward(final_norm.forward(cur))
            }
            DenseArch::SimBaV2 => {
                let c_shift = Tensor::<B, 2>::from_data(
                    TensorData::new(vec![flat[cursor]], [1, 1]),
                    &device,
                );
                cursor += 1;
                let c_anchor = Tensor::<B, 2>::from_data(
                    TensorData::new(flat[cursor..cursor + h].to_vec(), [1, h]),
                    &device,
                );
                cursor += h;
                let in_proj = load_linear(cfg.input_dim, h, flat, &mut cursor, &device);
                let film = (cfg.cond_dim > 0)
                    .then(|| load_linear(cfg.cond_dim, wide, flat, &mut cursor, &device));

                let x_max = x_t.clone().abs().max_dim(1);
                let c_max = c_shift.clone().abs().expand([rows, 1]);
                let scale = Tensor::cat(vec![x_max, c_max], 1).max_dim(1).clamp_min(1.0f32);
                let xs = x_t / scale.clone();
                let cs = c_shift / scale.clone();
                let inv = scale.recip();
                let eps = inv.clone() * inv * SIMBAV2_NORM_EPS;
                let denom = ((xs.clone() * xs.clone()).sum_dim(1) + cs.clone() * cs.clone() + eps)
                    .sqrt();
                let mut cur = l2_norm_rows(in_proj.forward(xs / denom.clone()) + (cs / denom) * c_anchor);
                if let (Some(fl), Some(c)) = (film, cond_t) {
                    let f = fl.forward(c);
                    let gamma = f.clone().slice([0..rows, 0..h]);
                    let beta = f.slice([0..rows, h..wide]);
                    cur = l2_norm_rows((gamma + 1.0) * cur + beta);
                }
                for _ in 0..cfg.blocks {
                    let fc1 = load_linear(h, wide, flat, &mut cursor, &device);
                    let fc2 = load_linear(wide, h, flat, &mut cursor, &device);
                    let alpha_logit = Tensor::<B, 2>::from_data(
                        TensorData::new(vec![flat[cursor]], [1, 1]),
                        &device,
                    );
                    cursor += 1;
                    let u = apply_act(act, fc1.forward(cur.clone()));
                    let hh = l2_norm_rows(fc2.forward(u));
                    let alpha = sigmoid(alpha_logit);
                    let one_minus = alpha.clone().neg().add_scalar(1.0);
                    cur = l2_norm_rows(cur * one_minus + hh * alpha);
                }
                let head = load_linear(h, cfg.output_dim, flat, &mut cursor, &device);
                head.forward(cur)
            }
        };
        assert_eq!(cursor, flat.len());
        out_t.into_data().to_vec::<f32>().expect("f32 out")
    }

    pub fn eval_linear_stock_burn(
        w: &[f32],
        b: &[f32],
        in_dim: usize,
        out_dim: usize,
        x: &[f32],
        rows: usize,
    ) -> Vec<f32> {
        let device = NdArrayDevice::Cpu;
        let mut flat = Vec::with_capacity(w.len() + b.len());
        flat.extend_from_slice(w);
        flat.extend_from_slice(b);
        let mut cursor = 0usize;
        let lin = load_linear(in_dim, out_dim, &flat, &mut cursor, &device);
        let x_t = Tensor::<B, 2>::from_data(
            TensorData::new(x[..rows * in_dim].to_vec(), [rows, in_dim]),
            &device,
        );
        lin.forward(x_t).into_data().to_vec::<f32>().expect("f32")
    }

    pub fn eval_spatial2d_stock_burn(
        cfg: Spatial2dConfig,
        flat: &[f32],
        x: &[f32],
        cond: Option<&[f32]>,
        b: usize,
        h: usize,
        w: usize,
    ) -> Vec<f32> {
        let device = NdArrayDevice::Cpu;
        let model = Spatial2dBurn::<B>::new(cfg, &device)
            .load_from_fp32_weights(flat, &device)
            .expect("load spatial2d burn");
        let x_t = Tensor::<B, 4>::from_data(
            TensorData::new(x.to_vec(), [b, h, w, cfg.channels]),
            &device,
        );
        let cond_t = cond.map(|c| {
            Tensor::<B, 2>::from_data(TensorData::new(c.to_vec(), [b, cfg.cond_dim]), &device)
        });
        model
            .forward(x_t, cond_t)
            .into_data()
            .to_vec::<f32>()
            .expect("f32")
    }

    pub fn eval_v4_stock_burn(
        cfg: V4Config,
        flat: &[f32],
        entities: &[f32],
        mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        n_ent: usize,
    ) -> Vec<f32> {
        let device = NdArrayDevice::Cpu;
        let model = V4Model::<B>::new(cfg, &device)
            .load_weights_from_flat(flat, &device)
            .expect("load v4 burn");
        let ent_t = Tensor::<B, 3>::from_data(
            TensorData::new(entities.to_vec(), [1, n_ent, cfg.entity_dim]),
            &device,
        );
        let mask_t = Tensor::<B, 2>::from_data(TensorData::new(mask.to_vec(), [1, n_ent]), &device);
        let pc_i32: Vec<i32> = pair_codes.iter().map(|&c| c as i32).collect();
        let pc_t = Tensor::<B, 3, Int>::from_data(
            TensorData::new(pc_i32, [1, n_ent, n_ent]),
            &device,
        );
        let goal_t = Tensor::<B, 2>::from_data(
            TensorData::new(goal.to_vec(), [1, cfg.goal_dim]),
            &device,
        );
        let trunk = model.forward_trunk(ent_t, mask_t, pc_t, Some(goal_t));
        let val = model.forward_value(&trunk);
        let hl = val.hl_logits.into_data().to_vec::<f32>().expect("hl");
        let mut out = vec![hl_gauss_expectation(&hl)];
        if let Some(ap) = val.aux_prob_logits {
            for logit in ap.into_data().to_vec::<f32>().expect("aux_p") {
                out.push(sigmoid_f32(logit));
            }
        }
        if let Some(as_) = val.aux_scalars {
            out.extend(as_.into_data().to_vec::<f32>().expect("aux_s"));
        }
        out
    }
}

#[test]
fn wave46_dense_fixture_parity_and_zero_alloc() {
    let cases = [
        (
            "codedungeon_simba_film",
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 96,
                hidden_dim: 64,
                output_dim: 48,
                cond_dim: 16,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("w46_cd_film", 1),
            },
            460101u64,
            460102u64,
            &[1usize, 64][..],
            &[DenseActivation::Gelu, DenseActivation::ReluSq][..],
        ),
        (
            "codedungeon_simba_v2",
            DenseConfig {
                arch: DenseArch::SimBaV2,
                input_dim: 96,
                hidden_dim: 64,
                output_dim: 48,
                cond_dim: 16,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("w46_cd_v2", 1),
            },
            460111u64,
            460112u64,
            &[1usize, 64][..],
            &[DenseActivation::Gelu, DenseActivation::ReluSq][..],
        ),
        (
            "itemforge_dense",
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 768,
                hidden_dim: 1344,
                output_dim: 32,
                cond_dim: 0,
                blocks: 1,
                schema_hash: DenseConfig::compute_schema_hash("w46_if_dense", 1),
            },
            460201u64,
            460202u64,
            &[1usize, 16][..],
            &[DenseActivation::Gelu][..],
        ),
    ];

    for (name, cfg, w_seed, x_seed, batches, acts) in cases {
        let base = CpuDenseNet::deterministic_init(cfg, DenseQuantMode::Fp32, w_seed).expect("init");
        let flat = base.to_fp32_weights().expect("flat");
        for &act in acts {
            let fp32 = CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::Fp32, &flat)
                .expect("fp32")
                .with_activation(act);
            let fp32_scalar = fp32.clone().with_fp32_tier(SimdTier::Scalar);
            let w8 = CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::W8, &flat)
                .expect("w8")
                .with_activation(act);
            let w4 = CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::W4Group32, &flat)
                .expect("w4")
                .with_activation(act);

            let mut rng = SplitMix64::new(x_seed);
            for &rows in batches {
                let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.0);
                let cond_v = (cfg.cond_dim > 0).then(|| gen_vec(&mut rng, rows * cfg.cond_dim, 0.75));
                let cond = cond_v.as_deref();

                let mut sc_ref = fp32_scalar.scratch(rows);
                let mut golden = vec![0.0f32; rows * cfg.output_dim];
                fp32_scalar
                    .forward_into(&x, cond, rows, &mut sc_ref, &mut golden)
                    .expect("golden");

                let mut sc_fp = fp32.scratch(rows);
                let mut out_fp = vec![0.0f32; rows * cfg.output_dim];
                fp32.forward_into(&x, cond, rows, &mut sc_fp, &mut out_fp)
                    .expect("fp32");
                let (max_fp, _, _) = parity_metrics(&out_fp, &golden);
                assert!(
                    max_fp <= 1e-4,
                    "{name} {act:?} B={rows} FP32 drift {max_fp} > 1e-4"
                );

                #[cfg(feature = "burn-ndarray")]
                {
                    let burn_out =
                        stock_burn_ref::eval_dense_stock_burn(cfg, act, &flat, &x, cond, rows);
                    let (max_b, _, _) = parity_metrics(&burn_out, &golden);
                    assert!(
                        max_b <= 1e-4,
                        "{name} {act:?} B={rows} Stock Burn FP32 drift {max_b} > 1e-4"
                    );
                }

                for (qname, qnet, min_cos) in [("W8", &w8, 0.95f32), ("W4", &w4, 0.90f32)] {
                    let mut sc_q = qnet.scratch(rows);
                    let mut out_q = vec![0.0f32; rows * cfg.output_dim];
                    qnet.forward_into(&x, cond, rows, &mut sc_q, &mut out_q)
                        .expect("q forward");
                    let (_, _, cos) = parity_metrics(&out_q, &golden);
                    assert!(
                        cos >= min_cos,
                        "{name} {act:?} B={rows} {qname} cosine {cos:.4} < {min_cos}"
                    );
                    let (allocs, bytes) = measure_allocs(|| {
                        for _ in 0..4 {
                            qnet.forward_into(
                                black_box(&x),
                                cond.map(black_box),
                                rows,
                                &mut sc_q,
                                &mut out_q,
                            )
                            .expect("q zero alloc");
                            black_box(out_q[0]);
                        }
                    });
                    assert_eq!(
                        (allocs, bytes),
                        (0, 0),
                        "{name} {act:?} B={rows} {qname} allocated ({allocs}, {bytes})"
                    );
                }

                let (allocs_fp, bytes_fp) = measure_allocs(|| {
                    for _ in 0..4 {
                        fp32.forward_into(
                            black_box(&x),
                            cond.map(black_box),
                            rows,
                            &mut sc_fp,
                            &mut out_fp,
                        )
                        .expect("fp32 zero alloc");
                        black_box(out_fp[0]);
                    }
                });
                assert_eq!(
                    (allocs_fp, bytes_fp),
                    (0, 0),
                    "{name} {act:?} B={rows} FP32 allocated ({allocs_fp}, {bytes_fp})"
                );
            }
        }
    }
}

#[test]
fn wave46_nnz_sweep_parity_and_zero_alloc() {
    let (in_dim, out_dim, rows) = (192usize, 512usize, 4usize);
    let mut w_rng = SplitMix64::new(460301);
    let w = gen_vec(&mut w_rng, in_dim * out_dim, 0.5 / (in_dim as f32).sqrt());
    let b = gen_vec(&mut w_rng, out_dim, 0.05);
    let l_w8 = QuantLinearW8::from_f32_row_major(&w, Some(&b), in_dim, out_dim);
    let l_w4 = QuantLinearW4::from_f32_row_major(&w, Some(&b), in_dim, out_dim);

    let mut sc_dense = QuantLinearScratch::for_dims(rows, in_dim);
    let mut sc_nnz = QuantLinearScratch::for_dims(rows, in_dim);
    let mut x_rng = SplitMix64::new(460302);

    for &clustered in &[true, false] {
        for &sp in &[0.0f32, 0.50, 0.75, 0.90, 0.95, 1.00] {
            let x = gen_sparse_relu_sq(&mut x_rng, rows, in_dim, sp, clustered);
            let mut out_w8_d = vec![0.0f32; rows * out_dim];
            let mut out_w8_n = vec![0.0f32; rows * out_dim];
            let mut out_w4_d = vec![0.0f32; rows * out_dim];
            let mut out_w4_n = vec![0.0f32; rows * out_dim];

            l_w8.forward(&x, rows, &mut sc_dense, &mut out_w8_d);
            l_w8.forward_nnz(&x, rows, &mut sc_nnz, &mut out_w8_n);
            l_w4.forward(&x, rows, &mut sc_dense, &mut out_w4_d);
            l_w4.forward_nnz(&x, rows, &mut sc_nnz, &mut out_w4_n);

            for i in 0..rows * out_dim {
                assert_eq!(
                    out_w8_n[i].to_bits(),
                    out_w8_d[i].to_bits(),
                    "W8 NNZ 0-ULP mismatch clustered={clustered} sp={sp} idx={i}"
                );
                assert_eq!(
                    out_w4_n[i].to_bits(),
                    out_w4_d[i].to_bits(),
                    "W4 NNZ 0-ULP mismatch clustered={clustered} sp={sp} idx={i}"
                );
            }

            #[cfg(feature = "burn-ndarray")]
            {
                let burn_out = stock_burn_ref::eval_linear_stock_burn(&w, &b, in_dim, out_dim, &x, rows);
                let (_, _, cos8) = parity_metrics(&out_w8_n, &burn_out);
                let (_, _, cos4) = parity_metrics(&out_w4_n, &burn_out);
                assert!(cos8 >= 0.99, "W8 NNZ cosine {cos8} < 0.99 (sp={sp})");
                assert!(cos4 >= 0.95, "W4 NNZ cosine {cos4} < 0.95 (sp={sp})");
            }

            let (allocs, bytes) = measure_allocs(|| {
                for _ in 0..4 {
                    l_w8.forward_nnz(black_box(&x), rows, &mut sc_nnz, &mut out_w8_n);
                    l_w4.forward_nnz(black_box(&x), rows, &mut sc_nnz, &mut out_w4_n);
                    black_box(out_w8_n[0] + out_w4_n[0]);
                }
            });
            assert_eq!((allocs, bytes), (0, 0), "NNZ forward allocated ({allocs}, {bytes})");
        }
    }
}

#[test]
fn wave46_spatial2d_fixture_parity_and_zero_alloc() {
    let shapes = [(16usize, 16usize, 16usize), (64usize, 64usize, 32usize)];
    for (si, &(h, w, c)) in shapes.iter().enumerate() {
        for (mi, &step_mode) in [
            Spatial2dStepMode::DirectResidual,
            Spatial2dStepMode::ConservativeFlux,
        ]
        .iter()
        .enumerate()
        {
            let mut cfg = Spatial2dConfig {
                channels: c,
                blocks: 2,
                cond_dim: 8,
                boundary: Spatial2dBoundary::ZeroPad,
                step_mode,
                schema_hash: 0,
            };
            cfg.schema_hash = cfg.compute_schema_hash("w46_spatial");

            let base = CpuSpatial2dNet::deterministic_init(
                cfg,
                Spatial2dQuantMode::Fp32,
                460400 + (si * 10 + mi) as u64,
            )
            .expect("init spatial2d");
            let flat = base.to_fp32_weights().expect("flat");
            let fp32 = CpuSpatial2dNet::from_fp32_weights(cfg, &flat, Spatial2dQuantMode::Fp32)
                .expect("fp32");
            let fp32_scalar = fp32.clone().with_fp32_tier(SimdTier::Scalar);
            let w8 = CpuSpatial2dNet::from_fp32_weights(cfg, &flat, Spatial2dQuantMode::PointwiseW8)
                .expect("w8");
            let w4 = CpuSpatial2dNet::from_fp32_weights(cfg, &flat, Spatial2dQuantMode::PointwiseW4)
                .expect("w4");

            let mut rng = SplitMix64::new(460450 + (si * 10 + mi) as u64);
            let x = gen_vec(&mut rng, h * w * c, 1.0);
            let cond = gen_vec(&mut rng, cfg.cond_dim, 0.5);

            let mut sc_ref = fp32_scalar.scratch_for(1, h, w);
            let mut golden = vec![0.0f32; x.len()];
            fp32_scalar
                .forward_into(&x, 1, h, w, Some(&cond), &mut golden, &mut sc_ref)
                .expect("golden");

            let mut sc_fp = fp32.scratch_for(1, h, w);
            let mut out_fp = vec![0.0f32; x.len()];
            fp32.forward_into(&x, 1, h, w, Some(&cond), &mut out_fp, &mut sc_fp)
                .expect("fp32");
            let (max_fp, _, _) = parity_metrics(&out_fp, &golden);
            assert!(max_fp <= 1e-4, "Spatial2d {h}x{w}x{c} {step_mode:?} FP32 drift {max_fp}");

            if step_mode == Spatial2dStepMode::ConservativeFlux {
                for ch in 0..c {
                    let m0: f64 = (0..h * w).map(|p| x[p * c + ch] as f64).sum();
                    let m1: f64 = (0..h * w).map(|p| out_fp[p * c + ch] as f64).sum();
                    assert!(
                        (m1 - m0).abs() < 1e-3,
                        "ConservativeFlux mass drift ch={ch}: {m0} -> {m1}"
                    );
                }
            }

            #[cfg(feature = "burn-ndarray")]
            {
                let burn_out = stock_burn_ref::eval_spatial2d_stock_burn(
                    cfg,
                    &flat,
                    &x,
                    Some(&cond),
                    1,
                    h,
                    w,
                );
                let (max_b, _, _) = parity_metrics(&burn_out, &golden);
                assert!(
                    max_b <= 1e-4,
                    "Spatial2d {h}x{w}x{c} {step_mode:?} Stock Burn drift {max_b}"
                );
            }

            for (qname, qnet, min_cos) in [("W8", &w8, 0.98f32), ("W4", &w4, 0.92f32)] {
                let mut sc_q = qnet.scratch_for(1, h, w);
                let mut out_q = vec![0.0f32; x.len()];
                qnet.forward_into(&x, 1, h, w, Some(&cond), &mut out_q, &mut sc_q)
                    .expect("q");
                let (_, _, cos) = parity_metrics(&out_q, &golden);
                assert!(
                    cos >= min_cos,
                    "Spatial2d {h}x{w}x{c} {step_mode:?} {qname} cosine {cos:.4} < {min_cos}"
                );
                let (allocs, bytes) = measure_allocs(|| {
                    for _ in 0..4 {
                        qnet.forward_into(
                            black_box(&x),
                            1,
                            h,
                            w,
                            Some(black_box(&cond)),
                            &mut out_q,
                            &mut sc_q,
                        )
                        .expect("q zero alloc");
                        black_box(out_q[0]);
                    }
                });
                assert_eq!((allocs, bytes), (0, 0), "Spatial2d {qname} allocated ({allocs}, {bytes})");
            }

            let (allocs_fp, bytes_fp) = measure_allocs(|| {
                for _ in 0..4 {
                    fp32.forward_into(
                        black_box(&x),
                        1,
                        h,
                        w,
                        Some(black_box(&cond)),
                        &mut out_fp,
                        &mut sc_fp,
                    )
                    .expect("fp32 zero alloc");
                    black_box(out_fp[0]);
                }
            });
            assert_eq!((allocs_fp, bytes_fp), (0, 0), "Spatial2d FP32 allocated ({allocs_fp}, {bytes_fp})");
        }
    }
}

#[test]
fn wave46_v4_fixture_parity_and_zero_alloc() {
    let cfg = V4Config::tactical_192x3();
    let net_fp32 = CpuV4Net::deterministic_init(cfg, 460501).expect("v4 fp32");
    let net_scalar = net_fp32.clone().with_tier(SimdTier::Scalar);
    let flat = net_fp32.weights().to_vec();
    let net_w8 = CpuV4VnniNet::from_weights(cfg, &flat).expect("v4 w8");
    let net_w4 = CpuV4W4Net::from_weights(cfg, &flat).expect("v4 w4");

    let unpack_val = |v: cortex_nn::CpuV4Value| -> Vec<f32> {
        let mut out = vec![v.value_unit];
        out.extend_from_slice(&v.aux_probs[..v.aux_probs_len as usize]);
        out.extend_from_slice(&v.aux_scalars[..v.aux_scalars_len as usize]);
        out
    };

    for (ni, &n_ent) in [16usize, 64usize].iter().enumerate() {
        let mut rng = SplitMix64::new(460550 + ni as u64);
        let entities = gen_vec(&mut rng, n_ent * cfg.entity_dim, 0.8);
        let mut mask = vec![1.0f32; n_ent];
        mask[n_ent - 1] = 0.0;
        let pair_codes: Vec<u32> = (0..n_ent * n_ent)
            .map(|k| {
                PairBiasSpec::pack_pair_code(
                    (k % 16) as u8,
                    ((k / 3) % 2) as u8,
                    ((k / 5) % 2) as u8,
                    ((k / 7) % 2) as u8,
                    (k % 9) as u8,
                    if k % 17 == 0 { 1 } else { 0 },
                )
            })
            .collect();
        let goal = gen_vec(&mut rng, cfg.goal_dim, 0.6);

        let mut sc_ref = CpuV4Scratch::for_config(&cfg, n_ent, 1, 1);
        net_scalar.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_ref);
        let golden = unpack_val(net_scalar.forward_value(&mut sc_ref));

        let mut sc_fp = CpuV4Scratch::for_config(&cfg, n_ent, 1, 1);
        net_fp32.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_fp);
        let out_fp = unpack_val(net_fp32.forward_value(&mut sc_fp));
        let (max_fp, _, _) = parity_metrics(&out_fp, &golden);
        assert!(max_fp <= 1e-4, "V4 N={n_ent} FP32 drift {max_fp} > 1e-4");

        #[cfg(feature = "burn-ndarray")]
        {
            let burn_out = stock_burn_ref::eval_v4_stock_burn(
                cfg,
                &flat,
                &entities,
                &mask,
                &pair_codes,
                &goal,
                n_ent,
            );
            let (max_b, _, _) = parity_metrics(&burn_out, &golden);
            assert!(max_b <= 1e-4, "V4 N={n_ent} Stock Burn drift {max_b} > 1e-4");
        }

        let mut sc_w8 = CpuV4VnniScratch::for_config(&cfg, n_ent, 1, 1);
        net_w8.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_w8);
        let out_w8 = unpack_val(net_w8.forward_value(&mut sc_w8));
        let (_, mae8, cos8) = parity_metrics(&out_w8, &golden);
        assert!(cos8 >= 0.95 && mae8 < 0.05, "V4 N={n_ent} W8 cos={cos8} mae={mae8}");

        let mut sc_w4 = CpuV4W4Scratch::for_config(&cfg, n_ent, 1, 1);
        net_w4.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_w4);
        let out_w4 = unpack_val(net_w4.forward_value(&mut sc_w4));
        let (_, mae4, cos4) = parity_metrics(&out_w4, &golden);
        assert!(cos4 >= 0.90 && mae4 < 0.10, "V4 N={n_ent} W4 cos={cos4} mae={mae4}");

        let (a_fp, b_fp) = measure_allocs(|| {
            for _ in 0..4 {
                net_fp32.forward_trunk(
                    black_box(&entities),
                    black_box(&mask),
                    black_box(&pair_codes),
                    black_box(&goal),
                    &mut sc_fp,
                );
                black_box(net_fp32.forward_value(&mut sc_fp).value_unit);
            }
        });
        assert_eq!((a_fp, b_fp), (0, 0), "CpuV4Net allocated ({a_fp}, {b_fp})");

        let (a_w8, b_w8) = measure_allocs(|| {
            for _ in 0..4 {
                net_w8.forward_trunk(
                    black_box(&entities),
                    black_box(&mask),
                    black_box(&pair_codes),
                    black_box(&goal),
                    &mut sc_w8,
                );
                black_box(net_w8.forward_value(&mut sc_w8).value_unit);
            }
        });
        assert_eq!((a_w8, b_w8), (0, 0), "CpuV4VnniNet allocated ({a_w8}, {b_w8})");

        let (a_w4, b_w4) = measure_allocs(|| {
            for _ in 0..4 {
                net_w4.forward_trunk(
                    black_box(&entities),
                    black_box(&mask),
                    black_box(&pair_codes),
                    black_box(&goal),
                    &mut sc_w4,
                );
                black_box(net_w4.forward_value(&mut sc_w4).value_unit);
            }
        });
        assert_eq!((a_w4, b_w4), (0, 0), "CpuV4W4Net allocated ({a_w4}, {b_w4})");
    }
}

#[test]
fn wave46_itemforge_sparse_w8_dense_vs_nnz_identical_fp32_head_parity() {
    use cortex_nn::math::gelu_f32;
    let cfg = DenseConfig {
        arch: DenseArch::MlpGelu,
        input_dim: 768,
        hidden_dim: 1344,
        output_dim: 32,
        cond_dim: 0,
        blocks: 1,
        schema_hash: DenseConfig::compute_schema_hash("w46_if_dense", 1),
    };
    let base = CpuDenseNet::deterministic_init(cfg, DenseQuantMode::Fp32, 460201).expect("init");
    let flat = base.to_fp32_weights().expect("flat");
    let fc1_w_len = cfg.input_dim * cfg.hidden_dim;
    let fc1_w = &flat[0..fc1_w_len];
    let fc1_b = &flat[fc1_w_len..fc1_w_len + cfg.hidden_dim];
    let head_off = fc1_w_len + cfg.hidden_dim;
    let head_w = &flat[head_off..head_off + cfg.hidden_dim * cfg.output_dim];
    let head_b = &flat[head_off + cfg.hidden_dim * cfg.output_dim..];

    let fc1 = QuantLinearW8::from_f32_row_major(fc1_w, Some(fc1_b), cfg.input_dim, cfg.hidden_dim);
    let mut head_w_t = vec![0.0f32; cfg.output_dim * cfg.hidden_dim];
    for h in 0..cfg.hidden_dim {
        for o in 0..cfg.output_dim {
            head_w_t[o * cfg.hidden_dim + h] = head_w[h * cfg.output_dim + o];
        }
    }

    let ref_net = CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::Fp32, &flat)
        .expect("ref")
        .with_fp32_tier(SimdTier::Scalar);

    let mut rng = SplitMix64::new(460202);
    for &batch in &[1usize, 16usize] {
        let _skip_dense = gen_vec(&mut rng, batch * cfg.input_dim, 1.0);
        let mut ref_sc = ref_net.scratch(batch);
        let mut qsc = QuantLinearScratch::for_dims(batch, cfg.input_dim);
        let mut hid = vec![0.0f32; batch * cfg.hidden_dim];
        let mut out_dense = vec![0.0f32; batch * cfg.output_dim];
        let mut out_nnz = vec![0.0f32; batch * cfg.output_dim];
        let mut golden = vec![0.0f32; batch * cfg.output_dim];

        for &sp in &[0.75f32, 0.85, 0.95] {
            let x_sp = gen_sparse_relu_sq(&mut rng, batch, cfg.input_dim, sp, true);
            ref_net
                .forward_into(&x_sp, None, batch, &mut ref_sc, &mut golden)
                .expect("golden");

            let run_pipe = |use_nnz: bool, qsc: &mut QuantLinearScratch, hid: &mut [f32], out: &mut [f32]| {
                if use_nnz {
                    fc1.forward_nnz(&x_sp, batch, qsc, hid);
                } else {
                    fc1.forward(&x_sp, batch, qsc, hid);
                }
                for v in hid.iter_mut() {
                    *v = gelu_f32(*v);
                }
                for r in 0..batch {
                    let h_row = &hid[r * cfg.hidden_dim..(r + 1) * cfg.hidden_dim];
                    let o_row = &mut out[r * cfg.output_dim..(r + 1) * cfg.output_dim];
                    for o in 0..cfg.output_dim {
                        let w_row = &head_w_t[o * cfg.hidden_dim..(o + 1) * cfg.hidden_dim];
                        let mut acc = head_b[o];
                        for (&xv, &wv) in h_row.iter().zip(w_row.iter()) {
                            acc += xv * wv;
                        }
                        o_row[o] = acc;
                    }
                }
            };

            run_pipe(false, &mut qsc, &mut hid, &mut out_dense);
            run_pipe(true, &mut qsc, &mut hid, &mut out_nnz);

            // 0-ULP bit-exact identity between W8 dense and W8 NNZ with identical FP32 head + GELU!
            for i in 0..batch * cfg.output_dim {
                assert_eq!(
                    out_nnz[i].to_bits(),
                    out_dense[i].to_bits(),
                    "ItemForge sparse B={batch} sp={sp} W8-NNZ != W8-dense at {i}"
                );
            }
            let (_, _, cos) = parity_metrics(&out_nnz, &golden);
            assert!(
                cos >= 0.95,
                "ItemForge sparse B={batch} sp={sp} W8 cosine {cos:.5} < 0.95"
            );

            let (allocs, bytes) = measure_allocs(|| {
                run_pipe(true, &mut qsc, &mut hid, &mut out_nnz);
                black_box(out_nnz[0]);
            });
            assert_eq!((allocs, bytes), (0, 0), "ItemForge W8-NNZ allocated ({allocs}, {bytes})");
        }
    }
}
