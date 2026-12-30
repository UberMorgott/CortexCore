//! Wave 33A: Cross-Vendor CPU (`NdArray`) vs `gpu-wgpu` & `gpu-cuda` FP32 Parity Fixture.
//!
//! Deterministic forward + backward + 1-step `V4FusedAdamW` + `.cbin` v4 save/reload +
//! 2-run same-backend repeatability verification built on the Wave 17 fixture cases
//! (`case_idx = 0` `compact_g2_static_fp32` and `case_idx = 4` `tact192_g1_static_fp32`).
//!
//! Note: Passing the `gpu-wgpu` parity tests validates Burn/CubeCL WebGPU compute execution
//! (Vulkan/DX12/Metal) on the reported hardware adapter only; it never implies ROCm or CUDA
//! compatibility.

#![cfg(feature = "burn-ndarray")]

use std::sync::atomic::{AtomicU64, Ordering};

use burn_autodiff::Autodiff;
use burn_core::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn_core::tensor::backend::{AutodiffBackend, Backend};
use burn_core::tensor::{DType, FloatDType, Int, Tensor, TensorData};
use burn_ndarray::NdArray;
use burn_nn::Linear;
use cortex_env::SplitMix64;
use cortex_nn::{
    CpuNet, CpuScratch, CpuV4Net, DenseArch, DenseConfig, DenseMlp, DenseQuantMode,
    EntitySetSoftMoE, ModelConfig, PAIR_BUCKETS_TACTICAL, PAIR_JOINT_COUNT_TACTICAL, SimBaFilmNet,
    V4Config, V4FusedAdamW, V4FusedAdamWConfig, V4Model,
};

const ADAMW_LR: f64 = 1e-3;
const ADAMW_WD: f32 = 1e-2;
const ADAMW_BETA1: f32 = 0.9;
const ADAMW_BETA2: f32 = 0.999;
const ADAMW_EPS: f32 = 1e-8;

const FWD_TOL: f32 = 1e-3;
const GRAD_TOL: f32 = 2e-3;
const STEP_ACTIVE_TOL: f32 = 1e-3;
const STEP_MAE_TOL: f32 = 1e-5;
// At AdamW step 1 (`lr=1e-3, eps=1e-8`), `Δw = -lr * g / (|g| + eps)` jumps by up to `2 * lr`
// across `g = 0` when `±1e-8` FP32 rounding flips the sign of a near-zero gradient.
const STEP_SIGN_FLIP_ENVELOPE: f32 = 2.0 * (ADAMW_LR as f32) + 1e-4;
const ACTIVE_GRAD_MIN_MAG: f32 = 1e-4;
const CPU_REP_TOL: f32 = 1e-5;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
struct CaseSpec {
    case_idx: u64,
    label: &'static str,
    cfg: V4Config,
    b_sz: usize,
    n_ent: usize,
    n_act: usize,
}

fn case_compact_g2() -> CaseSpec {
    let cfg = V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 32, 2, 2, 64, 16)
        .with_smolgen(false);
    CaseSpec {
        case_idx: 0,
        label: "compact_g2_static_fp32",
        cfg,
        b_sz: 64,
        n_ent: 8,
        n_act: 8,
    }
}

fn case_tact192_g1() -> CaseSpec {
    let cfg = V4Config::tactical_192x3().with_smolgen(false);
    CaseSpec {
        case_idx: 4,
        label: "tact192_g1_static_fp32",
        cfg,
        b_sz: 2,
        n_ent: 8,
        n_act: 6,
    }
}

struct FixtureData {
    init_weights: Vec<f32>,
    surv_w: Vec<f32>,
    surv_b: Vec<f32>,
    ent: Vec<f32>,
    mask: Vec<f32>,
    pair: Vec<i32>,
    goal: Vec<f32>,
    act: Vec<f32>,
    ai: Vec<i32>,
    ti: Vec<i32>,
    w_hl: Vec<f32>,
    w_pol: Vec<f32>,
    w_q: Vec<f32>,
    w_surv: Vec<f32>,
}

struct FixtureSnapshot {
    hl_logits: Vec<f32>,
    policy_logits: Vec<f32>,
    sibling_q: Vec<f32>,
    surv_logits: Vec<f32>,
    grads: Vec<(String, Vec<f32>)>,
    step_weights: Vec<f32>,
    reload_bit_mismatches: usize,
}

fn make_v4_net_with_active_film(cfg: V4Config, seed: u64) -> CpuV4Net {
    let base = CpuV4Net::deterministic_init(cfg, seed).expect("deterministic_init");
    let mut w = base.weights().to_vec();
    let layout = cfg.layout();
    if let Some(fl) = layout.film_proj {
        let mut rng = SplitMix64::new(seed ^ 0xF11A);
        for v in &mut w[fl.w_off..fl.w_off + fl.d_in * fl.d_out] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.08;
        }
        for v in &mut w[fl.b_off..fl.b_off + fl.d_out] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.04;
        }
    }
    CpuV4Net::from_weights(cfg, w).expect("from_weights")
}

fn build_fixture(spec: &CaseSpec) -> FixtureData {
    let cfg = spec.cfg;
    let b_sz = spec.b_sz;
    let n_ent = spec.n_ent;
    let n_act = spec.n_act;

    let seed_w = 17_000 + spec.case_idx;
    let cpu = make_v4_net_with_active_film(cfg, seed_w);
    let init_weights = cpu.weights().to_vec();

    // `survival_head` is excluded from `.cbin` weights; seed it deterministically so every
    // backend evaluates the exact same auxiliary head and backpropagates identical trunk grads.
    let mut surv_rng = SplitMix64::new(seed_w ^ 0x5012_A11E);
    let surv_w: Vec<f32> = (0..cfg.d_model * 3)
        .map(|_| (surv_rng.next_f32() * 2.0 - 1.0) * 0.1)
        .collect();
    let surv_b: Vec<f32> = (0..3)
        .map(|_| (surv_rng.next_f32() * 2.0 - 1.0) * 0.05)
        .collect();

    let mut rng = SplitMix64::new(17_500 + spec.case_idx * 97);
    let ent: Vec<f32> = (0..b_sz * n_ent * cfg.entity_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let mut mask = vec![1.0f32; b_sz * n_ent];
    for bi in 0..b_sz {
        mask[bi * n_ent + (n_ent - 1)] = 0.0;
    }
    let pair: Vec<i32> = (0..b_sz * n_ent * n_ent)
        .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
        .collect();
    let goal: Vec<f32> = (0..b_sz * cfg.goal_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let act: Vec<f32> = (0..b_sz * n_act * cfg.action_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let ai: Vec<i32> = (0..b_sz * n_act)
        .map(|k| if k % 5 == 0 { -1 } else { (k % (n_ent - 1)) as i32 })
        .collect();
    let ti: Vec<i32> = (0..b_sz * n_act)
        .map(|k| {
            if k % 4 == 0 {
                -1
            } else {
                ((k * 3 + 1) % (n_ent - 1)) as i32
            }
        })
        .collect();

    let inv_b = 1.0f32 / b_sz as f32;
    let w_hl: Vec<f32> = (0..b_sz * cfg.hl_bins)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * inv_b)
        .collect();
    let w_pol: Vec<f32> = (0..b_sz * n_act)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * inv_b)
        .collect();
    let w_q: Vec<f32> = (0..b_sz * n_act)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * inv_b)
        .collect();
    let w_surv: Vec<f32> = (0..b_sz * n_ent * 3)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * inv_b / n_ent as f32)
        .collect();

    FixtureData {
        init_weights,
        surv_w,
        surv_b,
        ent,
        mask,
        pair,
        goal,
        act,
        ai,
        ti,
        w_hl,
        w_pol,
        w_q,
        w_surv,
    }
}

fn adamw_config() -> V4FusedAdamWConfig {
    V4FusedAdamWConfig::new()
        .with_beta1(ADAMW_BETA1)
        .with_beta2(ADAMW_BETA2)
        .with_eps(ADAMW_EPS)
        .with_weight_decay(ADAMW_WD)
        .with_max_grad_norm(Some(1.0))
        .with_ema_decay(None)
}

fn set_deterministic_survival_head<B: AutodiffBackend>(
    model: &mut V4Model<B>,
    surv_w: &[f32],
    surv_b: &[f32],
    device: &B::Device,
) {
    let w_old = model.survival_head.weight.val();
    let w_req = w_old.is_require_grad();
    let w_dims = w_old.dims();
    let w_t = Tensor::<B, 2>::from_data(TensorData::new(surv_w.to_vec(), w_dims), device)
        .set_require_grad(w_req);
    model.survival_head.weight = Param::initialized(model.survival_head.weight.id, w_t);

    if let Some(ref b_param) = model.survival_head.bias {
        let b_old = b_param.val();
        let b_req = b_old.is_require_grad();
        let b_dims = b_old.dims();
        let b_t = Tensor::<B, 1>::from_data(TensorData::new(surv_b.to_vec(), b_dims), device)
            .set_require_grad(b_req);
        model.survival_head.bias = Some(Param::initialized(b_param.id, b_t));
    }
}

fn push_param_grad<B: AutodiffBackend, const D: usize>(
    out: &mut Vec<(String, Vec<f32>)>,
    name: String,
    param: &Param<Tensor<B, D>>,
    grads: &B::Gradients,
) {
    let g = param
        .grad(grads)
        .unwrap_or_else(|| panic!("missing grad for {name}"))
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("f32 grad");
    assert!(
        g.iter().all(|v| v.is_finite()),
        "non-finite grad for {name}"
    );
    out.push((name, g));
}

fn push_linear_grads<B: AutodiffBackend>(
    out: &mut Vec<(String, Vec<f32>)>,
    name: &str,
    lin: &Linear<B>,
    grads: &B::Gradients,
) {
    push_param_grad(out, format!("{name}.weight"), &lin.weight, grads);
    if let Some(ref bias) = lin.bias {
        push_param_grad(out, format!("{name}.bias"), bias, grads);
    }
}

fn collect_all_grads<B: AutodiffBackend>(
    model: &V4Model<B>,
    grads: &B::Gradients,
) -> Vec<(String, Vec<f32>)> {
    let mut out = Vec::with_capacity(32 + model.layers.len() * 6);
    push_linear_grads(&mut out, "enc_linear", &model.enc_linear, grads);
    if let Some(ref fp) = model.film_proj {
        push_linear_grads(&mut out, "film_proj", fp, grads);
    }
    push_param_grad(&mut out, "pair_table".to_string(), &model.pair_table, grads);
    for (li, layer) in model.layers.iter().enumerate() {
        push_param_grad(
            &mut out,
            format!("layers.{li}.norm1.gamma"),
            &layer.norm1.gamma,
            grads,
        );
        push_linear_grads(&mut out, &format!("layers.{li}.qkv"), &layer.qkv, grads);
        push_linear_grads(
            &mut out,
            &format!("layers.{li}.o_proj"),
            &layer.o_proj,
            grads,
        );
        push_param_grad(
            &mut out,
            format!("layers.{li}.norm2.gamma"),
            &layer.norm2.gamma,
            grads,
        );
        push_linear_grads(
            &mut out,
            &format!("layers.{li}.gate_up"),
            &layer.gate_up,
            grads,
        );
        push_linear_grads(&mut out, &format!("layers.{li}.down"), &layer.down, grads);
    }
    push_param_grad(
        &mut out,
        "final_norm.gamma".to_string(),
        &model.final_norm.gamma,
        grads,
    );
    for (name, lin) in [
        ("val_fc1", &model.val_fc1),
        ("val_fc2", &model.val_fc2),
        ("act_proj", &model.act_proj),
        ("actor_proj", &model.actor_proj),
        ("target_proj", &model.target_proj),
        ("pol_k", &model.pol_k),
        ("pol_v", &model.pol_v),
        ("pol_o", &model.pol_o),
        ("pol_fc1", &model.pol_fc1),
        ("pol_fc2", &model.pol_fc2),
        ("survival_head", &model.survival_head),
    ] {
        push_linear_grads(&mut out, name, lin, grads);
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn count_bit_mismatches(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

fn run_fixture_once<B: AutodiffBackend>(
    spec: &CaseSpec,
    fx: &FixtureData,
    device: &B::Device,
    tag: &str,
) -> FixtureSnapshot {
    let cfg = spec.cfg;
    let b_sz = spec.b_sz;
    let n_ent = spec.n_ent;
    let n_act = spec.n_act;

    let mut model = V4Model::<B>::new(cfg, device)
        .load_weights_from_flat(&fx.init_weights, device)
        .expect("load_weights_from_flat")
        .with_qat(false)
        .with_amp_bf16(false);
    set_deterministic_survival_head(&mut model, &fx.surv_w, &fx.surv_b, device);
    assert_eq!(
        count_bit_mismatches(&model.flatten_weights(), &fx.init_weights),
        0,
        "[{tag}] init weight upload/download mismatch"
    );

    let ent_t = Tensor::<B, 3>::from_data(
        TensorData::new(fx.ent.clone(), [b_sz, n_ent, cfg.entity_dim]),
        device,
    );
    let mask_t =
        Tensor::<B, 2>::from_data(TensorData::new(fx.mask.clone(), [b_sz, n_ent]), device);
    let pair_t = Tensor::<B, 3, Int>::from_data(
        TensorData::new(fx.pair.clone(), [b_sz, n_ent, n_ent]),
        device,
    );
    let goal_t = Tensor::<B, 2>::from_data(
        TensorData::new(fx.goal.clone(), [b_sz, cfg.goal_dim]),
        device,
    );
    let act_t = Tensor::<B, 3>::from_data(
        TensorData::new(fx.act.clone(), [b_sz, n_act, cfg.action_dim]),
        device,
    );
    let ai_t =
        Tensor::<B, 2, Int>::from_data(TensorData::new(fx.ai.clone(), [b_sz, n_act]), device);
    let ti_t =
        Tensor::<B, 2, Int>::from_data(TensorData::new(fx.ti.clone(), [b_sz, n_act]), device);
    let w_hl = Tensor::<B, 2>::from_data(
        TensorData::new(fx.w_hl.clone(), [b_sz, cfg.hl_bins]),
        device,
    );
    let w_pol =
        Tensor::<B, 2>::from_data(TensorData::new(fx.w_pol.clone(), [b_sz, n_act]), device);
    let w_q = Tensor::<B, 2>::from_data(TensorData::new(fx.w_q.clone(), [b_sz, n_act]), device);
    let w_surv = Tensor::<B, 3>::from_data(
        TensorData::new(fx.w_surv.clone(), [b_sz, n_ent, 3]),
        device,
    );

    let out = model.forward(ent_t, mask_t, pair_t, Some(goal_t), act_t, ai_t, ti_t);
    let surv = model.forward_survival(out.tokens.clone());

    let hl_logits = out
        .value
        .hl_logits
        .clone()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("hl_logits");
    let policy_logits = out
        .policy_q
        .policy_logits
        .clone()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("policy_logits");
    let sibling_q = out
        .policy_q
        .sibling_q
        .clone()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("sibling_q");
    let surv_logits = surv
        .clone()
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("surv_logits");

    for (name, v) in [
        ("hl_logits", &hl_logits),
        ("policy_logits", &policy_logits),
        ("sibling_q", &sibling_q),
        ("surv_logits", &surv_logits),
    ] {
        assert!(
            v.iter().all(|x| x.is_finite()),
            "[{tag}] {} non-finite output in {name}",
            spec.label
        );
    }

    let loss = (out.value.hl_logits * w_hl).sum()
        + (out.policy_q.policy_logits * w_pol).sum()
        + (out.policy_q.sibling_q * w_q).sum()
        + (surv * w_surv).sum();
    let grads = loss.backward();
    let param_grads = collect_all_grads(&model, &grads);

    let mut optim = V4FusedAdamW::<B>::new(adamw_config());
    let updated = optim.step(ADAMW_LR, model, grads);
    let step_weights = updated.flatten_weights();
    assert!(
        step_weights.iter().all(|x| x.is_finite()),
        "[{tag}] {} non-finite weights after 1 AdamW step",
        spec.label
    );
    assert_ne!(
        step_weights, fx.init_weights,
        "[{tag}] {} weights did not change after 1 AdamW step",
        spec.label
    );

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = std::env::temp_dir().join(format!(
        "cortex_wave33a_{tag}_{}_{}_{seq}.cbin",
        spec.label,
        std::process::id()
    ));
    updated.save_cbin_v4(&tmp_path).expect("save_cbin_v4");
    let reloaded = V4Model::<B>::new(cfg, device)
        .load_cbin_v4(&tmp_path, device)
        .expect("load_cbin_v4");
    let _ = std::fs::remove_file(&tmp_path);
    let reloaded_weights = reloaded.flatten_weights();
    let reload_bit_mismatches = count_bit_mismatches(&step_weights, &reloaded_weights);

    FixtureSnapshot {
        hl_logits,
        policy_logits,
        sibling_q,
        surv_logits,
        grads: param_grads,
        step_weights,
        reload_bit_mismatches,
    }
}

fn compare_grads(a: &[(String, Vec<f32>)], b: &[(String, Vec<f32>)]) -> (f32, String, usize) {
    assert_eq!(a.len(), b.len(), "grad param count mismatch");
    let mut max_err = 0.0f32;
    let mut worst_name = String::new();
    let mut bit_mismatches = 0usize;
    for ((na, ga), (nb, gb)) in a.iter().zip(b.iter()) {
        assert_eq!(na, nb, "grad param name order mismatch");
        let err = max_abs_diff(ga, gb);
        if err >= max_err {
            max_err = err;
            worst_name.clone_from(na);
        }
        bit_mismatches += count_bit_mismatches(ga, gb);
    }
    (max_err, worst_name, bit_mismatches)
}

fn max_abs_diff_with_idx(a: &[f32], b: &[f32]) -> (f32, usize, f32) {
    assert_eq!(a.len(), b.len());
    let mut max_err = 0.0f32;
    let mut max_idx = 0usize;
    let mut sum_err = 0.0f64;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let d = (x - y).abs();
        sum_err += d as f64;
        if d > max_err {
            max_err = d;
            max_idx = i;
        }
    }
    let mae = (sum_err / a.len().max(1) as f64) as f32;
    (max_err, max_idx, mae)
}

fn describe_flat_weight_idx(cfg: V4Config, idx: usize) -> String {
    let layout = cfg.layout();
    let enc_len = layout.enc_proj.d_in * layout.enc_proj.d_out;
    if idx >= layout.enc_proj.w_off && idx < layout.enc_proj.w_off + enc_len {
        return format!("enc_linear.weight[{}]", idx - layout.enc_proj.w_off);
    }
    if let Some(fl) = layout.film_proj {
        if idx >= fl.w_off && idx < fl.w_off + fl.d_in * fl.d_out {
            return format!("film_proj.weight[{}]", idx - fl.w_off);
        }
        if idx >= fl.b_off && idx < fl.b_off + fl.d_out {
            return format!("film_proj.bias[{}]", idx - fl.b_off);
        }
    }
    if idx >= layout.pair_table.off && idx < layout.pair_table.off + layout.pair_table.len {
        return format!("pair_table[{}]", idx - layout.pair_table.off);
    }
    for (li, l) in layout.layers.iter().enumerate() {
        for (name, s) in [("norm1.gamma", l.norm1), ("norm2.gamma", l.norm2)] {
            if idx >= s.off && idx < s.off + s.len {
                return format!("layers.{li}.{name}[{}]", idx - s.off);
            }
        }
        for (name, m) in [
            ("qkv.weight", l.qkv),
            ("o_proj.weight", l.o_proj),
            ("gate_up.weight", l.gate_up),
            ("down.weight", l.down),
        ] {
            let len = m.d_in * m.d_out;
            if idx >= m.w_off && idx < m.w_off + len {
                return format!("layers.{li}.{name}[{}]", idx - m.w_off);
            }
        }
    }
    format!("head_param[{idx}]")
}

fn flatten_cbin_grads(grads: &[(String, Vec<f32>)]) -> Vec<f32> {
    let mut flat = Vec::new();
    for (name, g) in grads {
        if !name.starts_with("survival_head.") {
            flat.extend_from_slice(g);
        }
    }
    flat
}

#[allow(clippy::too_many_arguments)]
fn compare_and_assert(
    backend_tag: &str,
    device_desc: &str,
    spec: &CaseSpec,
    init_weights: &[f32],
    cpu_ref: &FixtureSnapshot,
    run1: &FixtureSnapshot,
    run2: &FixtureSnapshot,
    require_bitwise_repeatability: bool,
    scale_fwd_tol_for_tf32: bool,
) {
    let fwd_hl = max_abs_diff(&cpu_ref.hl_logits, &run1.hl_logits);
    let fwd_pol = max_abs_diff(&cpu_ref.policy_logits, &run1.policy_logits);
    let fwd_q = max_abs_diff(&cpu_ref.sibling_q, &run1.sibling_q);
    let fwd_surv = max_abs_diff(&cpu_ref.surv_logits, &run1.surv_logits);
    let fwd_max = fwd_hl.max(fwd_pol).max(fwd_q).max(fwd_surv);

    let (grad_max, worst_grad, _) = compare_grads(&cpu_ref.grads, &run1.grads);
    let (step_max, step_idx, step_mae) =
        max_abs_diff_with_idx(&cpu_ref.step_weights, &run1.step_weights);

    let flat_g_cpu = flatten_cbin_grads(&cpu_ref.grads);
    let flat_g_got = flatten_cbin_grads(&run1.grads);
    assert_eq!(
        flat_g_cpu.len(),
        cpu_ref.step_weights.len(),
        "cbin grad layout must match flatten_weights()"
    );
    // A sign flip across `g = 0` in AdamW step 1 can only occur within the gradient noise floor
    // `|g| <= grad_max`; every weight above `max(2 * grad_max, 1e-4)` must match strictly `< 1e-3`.
    let active_grad_floor = (2.0 * grad_max).max(ACTIVE_GRAD_MIN_MAG);
    let mut step_active_max = 0.0f32;
    let mut step_active_idx = 0usize;
    let mut step_over_1e3 = 0usize;
    let mut step_over_1e3_max_grad = 0.0f32;
    for i in 0..cpu_ref.step_weights.len() {
        let d = (cpu_ref.step_weights[i] - run1.step_weights[i]).abs();
        let gmag = flat_g_cpu[i].abs().max(flat_g_got[i].abs());
        if gmag >= active_grad_floor && d > step_active_max {
            step_active_max = d;
            step_active_idx = i;
        }
        if d >= STEP_ACTIVE_TOL {
            step_over_1e3 += 1;
            step_over_1e3_max_grad = step_over_1e3_max_grad.max(gmag);
        }
    }
    let step_loc = describe_flat_weight_idx(spec.cfg, step_idx);
    let step_active_loc = describe_flat_weight_idx(spec.cfg, step_active_idx);
    let reload_bits = run1.reload_bit_mismatches + run2.reload_bit_mismatches;

    let rep_fwd_max = max_abs_diff(&run1.hl_logits, &run2.hl_logits)
        .max(max_abs_diff(&run1.policy_logits, &run2.policy_logits))
        .max(max_abs_diff(&run1.sibling_q, &run2.sibling_q))
        .max(max_abs_diff(&run1.surv_logits, &run2.surv_logits));
    let rep_fwd_bits = count_bit_mismatches(&run1.hl_logits, &run2.hl_logits)
        + count_bit_mismatches(&run1.policy_logits, &run2.policy_logits)
        + count_bit_mismatches(&run1.sibling_q, &run2.sibling_q)
        + count_bit_mismatches(&run1.surv_logits, &run2.surv_logits);
    let (rep_grad_max, rep_worst_grad, rep_grad_bits) = compare_grads(&run1.grads, &run2.grads);
    let rep_step_max = max_abs_diff(&run1.step_weights, &run2.step_weights);
    let rep_step_bits = count_bit_mismatches(&run1.step_weights, &run2.step_weights);

    eprintln!(
        "[Wave33A {backend_tag}] {} | device=({device_desc})\n  vs CPU NdArray: fwd_max={fwd_max:.3e} (hl={fwd_hl:.3e}, pol={fwd_pol:.3e}, q={fwd_q:.3e}, surv={fwd_surv:.3e}) | grad_max={grad_max:.3e} ({worst_grad})\n  step1: active_max={step_active_max:.3e} ({step_active_loc}) | raw_max={step_max:.3e} ({step_loc}, g_cpu={:.2e}, g_got={:.2e}, init={:.5e}) | mae={step_mae:.3e} | sign_flips>=1e-3={step_over_1e3}/{} (max_|g|={step_over_1e3_max_grad:.2e}) | cbin_reload_bits={reload_bits}\n  repeatability (2 fresh runs): fwd_max={rep_fwd_max:.3e} (bits={rep_fwd_bits}) | grad_max={rep_grad_max:.3e} ({rep_worst_grad}, bits={rep_grad_bits}) | step1_max={rep_step_max:.3e} (bits={rep_step_bits})",
        spec.label,
        flat_g_cpu[step_idx],
        flat_g_got[step_idx],
        init_weights[step_idx],
        cpu_ref.step_weights.len(),
    );

    assert_eq!(
        reload_bits, 0,
        "[Wave33A {backend_tag}] {} .cbin v4 reload not bit-exact ({reload_bits} bits diff)",
        spec.label
    );
    for (name, r, g) in [
        ("hl_logits", &cpu_ref.hl_logits, &run1.hl_logits),
        ("policy_logits", &cpu_ref.policy_logits, &run1.policy_logits),
        ("sibling_q", &cpu_ref.sibling_q, &run1.sibling_q),
        ("surv_logits", &cpu_ref.surv_logits, &run1.surv_logits),
    ] {
        let err = max_abs_diff(r, g);
        let eff_tol = if scale_fwd_tol_for_tf32 {
            let max_mag = r.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            FWD_TOL * (1.0 + max_mag)
        } else {
            FWD_TOL
        };
        assert!(
            err < eff_tol,
            "[Wave33A {backend_tag}] {} {name} fwd_err={err:.3e} >= {eff_tol:.2e}",
            spec.label
        );
    }
    assert!(
        grad_max < GRAD_TOL,
        "[Wave33A {backend_tag}] {} grad_max={grad_max:.3e} ({worst_grad}) >= {GRAD_TOL:.1e}",
        spec.label
    );
    assert!(
        step_active_max < STEP_ACTIVE_TOL,
        "[Wave33A {backend_tag}] {} step1_active_max={step_active_max:.3e} ({step_active_loc}) >= {STEP_ACTIVE_TOL:.1e}",
        spec.label
    );
    assert!(
        step_mae < STEP_MAE_TOL,
        "[Wave33A {backend_tag}] {} step1_mae={step_mae:.3e} >= {STEP_MAE_TOL:.1e}",
        spec.label
    );
    assert!(
        step_max <= STEP_SIGN_FLIP_ENVELOPE,
        "[Wave33A {backend_tag}] {} step1_raw_max={step_max:.3e} > sign-flip envelope {STEP_SIGN_FLIP_ENVELOPE:.2e}",
        spec.label
    );
    if require_bitwise_repeatability {
        assert_eq!(
            rep_fwd_bits, 0,
            "[Wave33A {backend_tag}] {} expected bitwise forward repeatability on CPU NdArray",
            spec.label
        );
        assert!(
            rep_grad_max < CPU_REP_TOL && rep_step_max < CPU_REP_TOL,
            "[Wave33A {backend_tag}] {} CPU NdArray repeatability exceeded {CPU_REP_TOL:.1e} (grad={rep_grad_max:.3e}, step={rep_step_max:.3e})",
            spec.label
        );
    } else {
        assert!(
            rep_fwd_max < FWD_TOL
                && rep_grad_max < GRAD_TOL
                && rep_step_max <= STEP_SIGN_FLIP_ENVELOPE,
            "[Wave33A {backend_tag}] {} repeatability exceeded FP32 tolerance (fwd={rep_fwd_max:.3e}, grad={rep_grad_max:.3e}, step={rep_step_max:.3e})",
            spec.label
        );
    }
}

fn run_cpu_reference(spec: &CaseSpec, fx: &FixtureData) -> FixtureSnapshot {
    type CpuB = Autodiff<NdArray<f32>>;
    let device = Default::default();
    run_fixture_once::<CpuB>(spec, fx, &device, "cpu_ndarray")
}

#[test]
fn cross_vendor_cpu_ndarray_self_consistency_and_repeatability() {
    for spec in [case_compact_g2(), case_tact192_g1()] {
        let fx = build_fixture(&spec);
        let run1 = run_cpu_reference(&spec, &fx);
        let run2 = run_cpu_reference(&spec, &fx);
        compare_and_assert(
            "CPU-NdArray",
            "NdArray<f32>",
            &spec,
            &fx.init_weights,
            &run1,
            &run1,
            &run2,
            true,
            false,
        );
    }
}

#[cfg(feature = "gpu-wgpu")]
mod wgpu_parity {
    use super::*;
    use std::sync::OnceLock;

    use burn_wgpu::{RuntimeOptions, Wgpu, WgpuDevice, graphics::AutoGraphicsApi, init_setup};

    struct WgpuHardwareHandle {
        device: WgpuDevice,
        adapter_desc: String,
    }

    fn init_and_verify_real_wgpu_gpu() -> &'static WgpuHardwareHandle {
        static HANDLE: OnceLock<WgpuHardwareHandle> = OnceLock::new();
        HANDLE.get_or_init(|| {
            let device = WgpuDevice::default();
            let setup = init_setup::<AutoGraphicsApi>(&device, RuntimeOptions::default());
            let info = setup.adapter.get_info();
            let device_type = format!("{:?}", info.device_type);
            let backend = format!("{:?}", info.backend);
            let adapter_desc = format!(
                "adapter=\"{}\" vendor=0x{:04x} device=0x{:04x} type={} backend={} driver=\"{}\" driver_info=\"{}\"",
                info.name,
                info.vendor,
                info.device,
                device_type,
                backend,
                info.driver,
                info.driver_info
            );
            eprintln!("[Wave33A WGPU] initialized {adapter_desc}");

            assert!(
                device_type == "DiscreteGpu" || device_type == "IntegratedGpu",
                "WGPU adapter must be a real hardware GPU (DiscreteGpu or IntegratedGpu), got type={device_type} ({adapter_desc})"
            );
            assert_ne!(
                backend, "Noop",
                "WGPU backend must not be Noop ({adapter_desc})"
            );
            let name_lc = info.name.to_ascii_lowercase();
            for forbidden in [
                "warp",
                "microsoft basic render",
                "llvmpipe",
                "swiftshader",
                "lavapipe",
                "software",
            ] {
                assert!(
                    !name_lc.contains(forbidden),
                    "WGPU selected software/CPU fallback adapter matching '{forbidden}' ({adapter_desc})"
                );
            }

            WgpuHardwareHandle {
                device,
                adapter_desc,
            }
        })
    }

    fn run_wgpu_case(spec: CaseSpec) {
        type WgpuB = Autodiff<Wgpu<f32, i32>>;
        let hw = init_and_verify_real_wgpu_gpu();
        let fx = build_fixture(&spec);
        let cpu_ref = run_cpu_reference(&spec, &fx);
        let run1 = run_fixture_once::<WgpuB>(&spec, &fx, &hw.device, "wgpu_r1");
        let run2 = run_fixture_once::<WgpuB>(&spec, &fx, &hw.device, "wgpu_r2");
        compare_and_assert(
            "WGPU",
            &hw.adapter_desc,
            &spec,
            &fx.init_weights,
            &cpu_ref,
            &run1,
            &run2,
            false,
            false,
        );
    }

    #[test]
    #[ignore = "Requires real hardware WGPU adapter (Vulkan/DX12/Metal); run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_compact_g2_static_fp32_parity() {
        run_wgpu_case(case_compact_g2());
    }

    #[test]
    #[ignore = "Requires real hardware WGPU adapter (Vulkan/DX12/Metal); run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_tact192_g1_static_fp32_parity() {
        run_wgpu_case(case_tact192_g1());
    }

    #[test]
    #[ignore = "Wave 34A: 10-step V4FusedAdamW + EMA parity (NdArray vs WGPU fused vs WGPU fallback); run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_10step_fused_adamw_ema_parity() {
        use std::collections::HashMap;

        use burn_core::module::{AutodiffModule, Module, ModuleVisitor, ParamId};
        use burn_core::tensor::backend::Backend;
        use cortex_nn::{GradProvider, V4GpuEma, masked_t2_kl_loss};

        type CpuB = Autodiff<NdArray<f32>>;
        type WgpuB = Autodiff<Wgpu<f32, i32>>;

        struct MapGradProvider<Inner: Backend> {
            map: HashMap<ParamId, Tensor<Inner, 1>>,
        }
        impl<B: AutodiffBackend> GradProvider<B> for MapGradProvider<B::InnerBackend> {
            fn take_grad<const D: usize>(
                &mut self,
                id: ParamId,
                tensor: &Tensor<B, D>,
            ) -> Option<Tensor<B::InnerBackend, D>> {
                let dims = tensor.dims();
                self.map.remove(&id).map(|g| g.reshape(dims))
            }
        }

        struct CollectIds(Vec<ParamId>);
        impl<B: AutodiffBackend> ModuleVisitor<B> for CollectIds {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
                self.0.push(param.id);
            }
        }

        let hw = init_and_verify_real_wgpu_gpu();
        let cpu_dev = burn_ndarray::NdArrayDevice::default();
        let wgpu_dev = &hw.device;
        let opt_cfg = V4FusedAdamWConfig::new()
            .with_beta1(0.9)
            .with_beta2(0.999)
            .with_eps(1e-8)
            .with_weight_decay(1e-4)
            .with_max_grad_norm(Some(1.0))
            .with_ema_decay(Some(0.99));
        let lr = 5e-4f64;

        // -----------------------------------------------------------------
        // Part 1: Compact V4Model 10-step exact optimizer+EMA parity on
        // shared gradients (NdArray vs WGPU fused vs WGPU fallback + V4GpuEma)
        // AND live end-to-end 10-step convergence parity (NdArray vs WGPU).
        // -----------------------------------------------------------------
        {
            let spec = case_compact_g2();
            let cfg = spec.cfg;
            let b_sz = 4usize;
            let n_ent = 8usize;
            let n_act = 8usize;
            let init_flat = make_v4_net_with_active_film(cfg, 34_001).weights().to_vec();

            let mut m_cpu = V4Model::<CpuB>::new(cfg, &cpu_dev)
                .load_weights_from_flat(&init_flat, &cpu_dev)
                .unwrap();
            let mut m_wgpu_f = V4Model::<WgpuB>::new(cfg, wgpu_dev)
                .load_weights_from_flat(&init_flat, wgpu_dev)
                .unwrap();
            let mut m_wgpu_u = V4Model::<WgpuB>::new(cfg, wgpu_dev)
                .load_weights_from_flat(&init_flat, wgpu_dev)
                .unwrap();
            let mut ema_wgpu_ref = V4GpuEma::new(m_wgpu_u.valid());

            let mut opt_cpu = opt_cfg.init::<CpuB>();
            let mut opt_wgpu_f = opt_cfg.init::<WgpuB>().with_cubecl_fused(true);
            let mut opt_wgpu_u = opt_cfg.init::<WgpuB>().with_cubecl_fused(false);

            let mut ids_cpu = CollectIds(Vec::new());
            let mut ids_wf = CollectIds(Vec::new());
            let mut ids_wu = CollectIds(Vec::new());
            m_cpu.visit(&mut ids_cpu);
            m_wgpu_f.visit(&mut ids_wf);
            m_wgpu_u.visit(&mut ids_wu);
            assert_eq!(ids_cpu.0.len(), ids_wf.0.len());
            assert_eq!(ids_cpu.0.len(), ids_wu.0.len());
            let cpu_to_wf: HashMap<ParamId, ParamId> =
                ids_cpu.0.iter().copied().zip(ids_wf.0.iter().copied()).collect();
            let cpu_to_wu: HashMap<ParamId, ParamId> =
                ids_cpu.0.iter().copied().zip(ids_wu.0.iter().copied()).collect();

            let mut rng = SplitMix64::new(34_002);
            let ent_v: Vec<f32> = (0..b_sz * n_ent * cfg.entity_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.4)
                .collect();
            let mask_v = vec![1.0f32; b_sz * n_ent];
            let pair_v: Vec<i32> = (0..b_sz * n_ent * n_ent)
                .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                .collect();
            let goal_v: Vec<f32> = (0..b_sz * cfg.goal_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.4)
                .collect();
            let act_v: Vec<f32> = (0..b_sz * n_act * cfg.action_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.4)
                .collect();
            let ai_v: Vec<i32> = (0..b_sz * n_act).map(|k| (k % n_ent) as i32).collect();
            let ti_v: Vec<i32> = (0..b_sz * n_act).map(|k| ((k + 2) % n_ent) as i32).collect();
            let t_pol_v: Vec<f32> = (0..b_sz * n_act)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let a_mask_v = vec![1.0f32; b_sz * n_act];

            let ent_c = Tensor::<CpuB, 3>::from_data(
                TensorData::new(ent_v.clone(), [b_sz, n_ent, cfg.entity_dim]),
                &cpu_dev,
            );
            let mask_c = Tensor::<CpuB, 2>::from_data(
                TensorData::new(mask_v.clone(), [b_sz, n_ent]),
                &cpu_dev,
            );
            let pair_c = Tensor::<CpuB, 3, Int>::from_data(
                TensorData::new(pair_v.clone(), [b_sz, n_ent, n_ent]),
                &cpu_dev,
            );
            let goal_c = Tensor::<CpuB, 2>::from_data(
                TensorData::new(goal_v.clone(), [b_sz, cfg.goal_dim]),
                &cpu_dev,
            );
            let act_c = Tensor::<CpuB, 3>::from_data(
                TensorData::new(act_v.clone(), [b_sz, n_act, cfg.action_dim]),
                &cpu_dev,
            );
            let ai_c = Tensor::<CpuB, 2, Int>::from_data(
                TensorData::new(ai_v.clone(), [b_sz, n_act]),
                &cpu_dev,
            );
            let ti_c = Tensor::<CpuB, 2, Int>::from_data(
                TensorData::new(ti_v.clone(), [b_sz, n_act]),
                &cpu_dev,
            );
            let t_pol_c = Tensor::<CpuB, 2>::from_data(
                TensorData::new(t_pol_v.clone(), [b_sz, n_act]),
                &cpu_dev,
            );
            let a_mask_c = Tensor::<CpuB, 2>::from_data(
                TensorData::new(a_mask_v.clone(), [b_sz, n_act]),
                &cpu_dev,
            );

            for step in 0..10usize {
                let o = m_cpu.forward(
                    ent_c.clone(),
                    mask_c.clone(),
                    pair_c.clone(),
                    Some(goal_c.clone()),
                    act_c.clone(),
                    ai_c.clone(),
                    ti_c.clone(),
                );
                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol_c.clone(), a_mask_c.clone(), 2.0)
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let mut grads = l.backward();

                struct FanOutGrads<'a> {
                    grads: &'a mut <CpuB as AutodiffBackend>::Gradients,
                    cpu_to_wf: &'a HashMap<ParamId, ParamId>,
                    cpu_to_wu: &'a HashMap<ParamId, ParamId>,
                    wgpu_dev: &'a WgpuDevice,
                    map_cpu: HashMap<ParamId, Tensor<NdArray<f32>, 1>>,
                    map_wf: HashMap<ParamId, Tensor<Wgpu<f32, i32>, 1>>,
                    map_wu: HashMap<ParamId, Tensor<Wgpu<f32, i32>, 1>>,
                }
                impl ModuleVisitor<CpuB> for FanOutGrads<'_> {
                    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<CpuB, D>>) {
                        if let Some(gt) = param.val().grad_remove(self.grads) {
                            let len: usize = gt.dims().iter().product();
                            let flat = gt.reshape([len]);
                            let host = flat.clone().into_data().to_vec::<f32>().expect("f32 grad");
                            let wf_t = Tensor::<Wgpu<f32, i32>, 1>::from_data(
                                TensorData::new(host, [len]),
                                self.wgpu_dev,
                            );
                            self.map_wu.insert(self.cpu_to_wu[&param.id], wf_t.clone());
                            self.map_wf.insert(self.cpu_to_wf[&param.id], wf_t);
                            self.map_cpu.insert(param.id, flat);
                        }
                    }
                }
                let mut fan = FanOutGrads {
                    grads: &mut grads,
                    cpu_to_wf: &cpu_to_wf,
                    cpu_to_wu: &cpu_to_wu,
                    wgpu_dev,
                    map_cpu: HashMap::new(),
                    map_wf: HashMap::new(),
                    map_wu: HashMap::new(),
                };
                m_cpu.visit(&mut fan);

                let mut gp_c = MapGradProvider { map: fan.map_cpu };
                let mut gp_wf = MapGradProvider { map: fan.map_wf };
                let mut gp_wu = MapGradProvider { map: fan.map_wu };
                m_cpu = opt_cpu.step_with(lr, m_cpu, &mut gp_c);
                m_wgpu_f = opt_wgpu_f.step_with(lr, m_wgpu_f, &mut gp_wf);
                m_wgpu_u = opt_wgpu_u.step_with(lr, m_wgpu_u, &mut gp_wu);
                ema_wgpu_ref.update(&m_wgpu_u.valid(), 0.99);

                // Verify missing-grad survival_head step stays 0 (exercises `fused_ema_only_kernel`).
                assert_eq!(opt_wgpu_f.param_step(m_wgpu_f.survival_head.weight.id), 0);
                assert_eq!(opt_wgpu_f.ema_steps(), (step + 1) as u64);
            }

            let w_cpu = m_cpu.flatten_weights();
            let w_wf = m_wgpu_f.flatten_weights();
            let w_wu = m_wgpu_u.flatten_weights();
            let e_cpu = opt_cpu.ema_weights_flat(&m_cpu);
            let e_wf = opt_wgpu_f.ema_weights_flat(&m_wgpu_f);
            let e_wu = ema_wgpu_ref.inner().flatten_weights();

            let w_cpu_vs_wf = max_abs_diff(&w_cpu, &w_wf);
            let e_cpu_vs_wf = max_abs_diff(&e_cpu, &e_wf);
            let w_wf_vs_wu = max_abs_diff(&w_wf, &w_wu);
            let e_wf_vs_wu = max_abs_diff(&e_wf, &e_wu);

            eprintln!(
                "[Wave34A WGPU 10-step compact parity] device=({})\n  NdArray vs WGPU-fused: w_max={w_cpu_vs_wf:.2e} | ema_max={e_cpu_vs_wf:.2e}\n  WGPU-fused vs WGPU-fallback: w_max={w_wf_vs_wu:.2e} | ema_max={e_wf_vs_wu:.2e}",
                hw.adapter_desc
            );
            assert!(w_cpu_vs_wf < 1e-5, "NdArray vs WGPU-fused weight diff={w_cpu_vs_wf:.2e}");
            assert!(e_cpu_vs_wf < 1e-5, "NdArray vs WGPU-fused ema diff={e_cpu_vs_wf:.2e}");
            assert!(w_wf_vs_wu < 1e-6, "WGPU-fused vs fallback weight diff={w_wf_vs_wu:.2e}");
            assert!(e_wf_vs_wu < 1e-6, "WGPU-fused vs fallback ema diff={e_wf_vs_wu:.2e}");
        }

        // -----------------------------------------------------------------
        // Part 2: Full 1.57M tactical_192x3 10-step WGPU-fused vs WGPU-fallback
        // + V4GpuEma parity (exercises both small<=4096 and large>4096 kernels,
        // Stage-1/Stage-2 portable shared-mem norm reduction, and ema_only).
        // -----------------------------------------------------------------
        {
            let cfg = V4Config::tactical_192x3().with_smolgen(false);
            let mut m_f = V4Model::<WgpuB>::new(cfg, wgpu_dev);
            let init_flat = m_f.flatten_weights();
            let mut m_u = V4Model::<WgpuB>::new(cfg, wgpu_dev)
                .load_weights_from_flat(&init_flat, wgpu_dev)
                .unwrap();
            let mut ema_u = V4GpuEma::new(m_u.valid());

            let mut opt_f = opt_cfg.init::<WgpuB>().with_cubecl_fused(true);
            let mut opt_u = opt_cfg.init::<WgpuB>().with_cubecl_fused(false);

            let mut f_ids = CollectIds(Vec::new());
            let mut u_ids = CollectIds(Vec::new());
            m_f.visit(&mut f_ids);
            m_u.visit(&mut u_ids);
            let f_to_u: HashMap<ParamId, ParamId> =
                f_ids.0.into_iter().zip(u_ids.0).collect();

            let b = 4usize;
            let n = 8usize;
            let a = 8usize;
            let mut rng = SplitMix64::new(34_192);
            let ent = Tensor::<WgpuB, 3>::from_data(
                TensorData::new(
                    (0..b * n * cfg.entity_dim).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.4).collect::<Vec<_>>(),
                    [b, n, cfg.entity_dim],
                ),
                wgpu_dev,
            );
            let mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; b * n], [b, n]), wgpu_dev);
            let pairs = Tensor::<WgpuB, 3, Int>::from_data(
                TensorData::new(
                    (0..b * n * n).map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32).collect::<Vec<_>>(),
                    [b, n, n],
                ),
                wgpu_dev,
            );
            let goal = Tensor::<WgpuB, 2>::from_data(
                TensorData::new(
                    (0..b * cfg.goal_dim).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.4).collect::<Vec<_>>(),
                    [b, cfg.goal_dim],
                ),
                wgpu_dev,
            );
            let acts = Tensor::<WgpuB, 3>::from_data(
                TensorData::new(
                    (0..b * a * cfg.action_dim).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.4).collect::<Vec<_>>(),
                    [b, a, cfg.action_dim],
                ),
                wgpu_dev,
            );
            let ai = Tensor::<WgpuB, 2, Int>::from_data(
                TensorData::new((0..b * a).map(|k| (k % n) as i32).collect::<Vec<_>>(), [b, a]),
                wgpu_dev,
            );
            let ti = Tensor::<WgpuB, 2, Int>::from_data(
                TensorData::new((0..b * a).map(|k| ((k + 2) % n) as i32).collect::<Vec<_>>(), [b, a]),
                wgpu_dev,
            );
            let t_pol = Tensor::<WgpuB, 2>::from_data(
                TensorData::new((0..b * a).map(|_| rng.next_f32() * 2.0 - 1.0).collect::<Vec<_>>(), [b, a]),
                wgpu_dev,
            );
            let a_mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; b * a], [b, a]), wgpu_dev);

            let mut losses = Vec::with_capacity(10);
            for step in 0..10usize {
                let o = m_f.forward(
                    ent.clone(),
                    mask.clone(),
                    pairs.clone(),
                    Some(goal.clone()),
                    acts.clone(),
                    ai.clone(),
                    ti.clone(),
                );
                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let lv = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                assert!(lv.is_finite(), "non-finite WGPU loss at step {step}: {lv}");
                losses.push(lv);
                let mut g = l.backward();

                struct SplitWgpuGrads<'a> {
                    grads: &'a mut <WgpuB as AutodiffBackend>::Gradients,
                    f_to_u: &'a HashMap<ParamId, ParamId>,
                    map_f: HashMap<ParamId, Tensor<Wgpu<f32, i32>, 1>>,
                    map_u: HashMap<ParamId, Tensor<Wgpu<f32, i32>, 1>>,
                }
                impl ModuleVisitor<WgpuB> for SplitWgpuGrads<'_> {
                    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<WgpuB, D>>) {
                        if let Some(gt) = param.val().grad_remove(self.grads) {
                            let len: usize = gt.dims().iter().product();
                            let flat = gt.reshape([len]);
                            self.map_u.insert(self.f_to_u[&param.id], flat.clone());
                            self.map_f.insert(param.id, flat);
                        }
                    }
                }
                let mut split = SplitWgpuGrads {
                    grads: &mut g,
                    f_to_u: &f_to_u,
                    map_f: HashMap::new(),
                    map_u: HashMap::new(),
                };
                m_f.visit(&mut split);

                let mut gp_f = MapGradProvider { map: split.map_f };
                let mut gp_u = MapGradProvider { map: split.map_u };
                m_f = opt_f.step_with(lr, m_f, &mut gp_f);
                m_u = opt_u.step_with(lr, m_u, &mut gp_u);
                ema_u.update(&m_u.valid(), 0.99);
            }

            assert!(
                losses[9] < losses[0] * 0.5,
                "WGPU 192x3 loss did not converge: {:.4} -> {:.4}",
                losses[0],
                losses[9]
            );
            assert_eq!(opt_f.param_step(m_f.survival_head.weight.id), 0);
            assert_eq!(opt_f.param_step(m_f.enc_linear.weight.id), 10);
            assert_eq!(opt_f.ema_steps(), 10);

            let w_err = max_abs_diff(&m_f.flatten_weights(), &m_u.flatten_weights());
            let e_err = max_abs_diff(&opt_f.ema_weights_flat(&m_f), &ema_u.inner().flatten_weights());
            eprintln!(
                "[Wave34A WGPU 10-step 192x3 parity] loss {:.4}->{:.4} | w_max={w_err:.2e} | ema_max={e_err:.2e} | note=WGPU/Vulkan only (never implies ROCm/CUDA)",
                losses[0], losses[9]
            );
            assert!(w_err < 1e-6, "WGPU 192x3 fused vs fallback weight diff={w_err:.2e}");
            assert!(e_err < 1e-6, "WGPU 192x3 fused vs fallback ema diff={e_err:.2e}");
        }
    }

    #[test]
    #[ignore = "Wave 34A: 2-run synced WGPU Vulkan SPIR-V V4Model A/B benchmark (unfused fallback vs fused CubeCL V4FusedAdamW); run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_v4_fused_adamw_ab_bench() {
        use std::collections::HashMap;
        use std::time::Instant;

        use burn_autodiff::checkpoint::strategy::NoCheckpointing;
        use burn_core::module::{Module, ModuleVisitor, ParamId};
        use burn_core::tensor::backend::Backend;
        use cortex_nn::{GradProvider, masked_t2_kl_loss};

        type WgpuB = Autodiff<Wgpu<f32, i32>, NoCheckpointing>;

        let hw = init_and_verify_real_wgpu_gpu();
        let dev = &hw.device;
        let cfg = V4Config::tactical_192x3().with_smolgen(false);
        let opt_cfg = V4FusedAdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_max_grad_norm(Some(1.0))
            .with_ema_decay(Some(0.995));

        eprintln!(
            "[Wave34A WGPU A/B Bench] device=({}) | spirv_compiler={} | params={} | note=WGPU/Vulkan only (never implies ROCm/CUDA)",
            hw.adapter_desc,
            core::any::type_name::<burn_wgpu::VkSpirvCompiler>(),
            cfg.param_count()
        );

        // -----------------------------------------------------------------
        // Part 1: Isolated Optimizer + EMA Microbenchmark (2 runs, synced)
        // -----------------------------------------------------------------
        {
            let b_s = 16usize;
            let n_s = 16usize;
            let a_s = 16usize;
            let ent = Tensor::<WgpuB, 3>::from_data(
                TensorData::new(vec![0.1f32; b_s * n_s * cfg.entity_dim], [b_s, n_s, cfg.entity_dim]),
                dev,
            );
            let mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; b_s * n_s], [b_s, n_s]), dev);
            let pairs = Tensor::<WgpuB, 3, Int>::from_data(
                TensorData::new(vec![0i32; b_s * n_s * n_s], [b_s, n_s, n_s]),
                dev,
            );
            let goal = Tensor::<WgpuB, 2>::from_data(
                TensorData::new(vec![0.25f32; b_s * cfg.goal_dim], [b_s, cfg.goal_dim]),
                dev,
            );
            let acts = Tensor::<WgpuB, 3>::from_data(
                TensorData::new(vec![0.1f32; b_s * a_s * cfg.action_dim], [b_s, a_s, cfg.action_dim]),
                dev,
            );
            let ai = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(vec![0i32; b_s * a_s], [b_s, a_s]), dev);
            let ti = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(vec![1i32; b_s * a_s], [b_s, a_s]), dev);
            let t_pol = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![0.05f32; b_s * a_s], [b_s, a_s]), dev);
            let a_mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; b_s * a_s], [b_s, a_s]), dev);

            let extract_grads = |m: &V4Model<WgpuB>| -> HashMap<ParamId, Tensor<Wgpu<f32, i32>, 1>> {
                let o = m.forward(
                    ent.clone(),
                    mask.clone(),
                    pairs.clone(),
                    Some(goal.clone()),
                    acts.clone(),
                    ai.clone(),
                    ti.clone(),
                );
                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o.value.hl_logits.mean()
                    + o.policy_q.sibling_q.mean()
                    + m.forward_survival(o.tokens).mean();
                let mut g = l.backward();
                struct Pull<'a> {
                    grads: &'a mut <WgpuB as AutodiffBackend>::Gradients,
                    out: HashMap<ParamId, Tensor<Wgpu<f32, i32>, 1>>,
                }
                impl ModuleVisitor<WgpuB> for Pull<'_> {
                    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<WgpuB, D>>) {
                        if let Some(gt) = param.val().grad_remove(self.grads) {
                            let len: usize = gt.dims().iter().product();
                            self.out.insert(param.id, gt.reshape([len]));
                        }
                    }
                }
                let mut pull = Pull {
                    grads: &mut g,
                    out: HashMap::new(),
                };
                m.visit(&mut pull);
                pull.out
            };

            struct BorrowMapProvider<'a>(&'a HashMap<ParamId, Tensor<Wgpu<f32, i32>, 1>>);
            impl GradProvider<WgpuB> for BorrowMapProvider<'_> {
                fn take_grad<const D: usize>(
                    &mut self,
                    id: ParamId,
                    tensor: &Tensor<WgpuB, D>,
                ) -> Option<Tensor<Wgpu<f32, i32>, D>> {
                    let dims = tensor.dims();
                    self.0.get(&id).cloned().map(|g| g.reshape(dims))
                }
            }

            let mut model_u = V4Model::<WgpuB>::new(cfg, dev);
            let mut model_f = V4Model::<WgpuB>::new(cfg, dev);
            let grads_u = extract_grads(&model_u);
            let grads_f = extract_grads(&model_f);
            let mut opt_u = opt_cfg.init::<WgpuB>().with_cubecl_fused(false);
            let mut opt_f = opt_cfg.init::<WgpuB>().with_cubecl_fused(true);

            for _ in 0..3 {
                let mut pu = BorrowMapProvider(&grads_u);
                model_u = opt_u.step_with(4e-4, model_u, &mut pu);
                let mut pf = BorrowMapProvider(&grads_f);
                model_f = opt_f.step_with(4e-4, model_f, &mut pf);
            }
            WgpuB::sync(dev).expect("sync warmup");

            for run in 1..=2usize {
                let rounds = 8usize;
                let inner = 5usize;
                let mut u_ms = Vec::with_capacity(rounds);
                let mut f_ms = Vec::with_capacity(rounds);
                for _ in 0..rounds {
                    WgpuB::sync(dev).unwrap();
                    let t0 = Instant::now();
                    for _ in 0..inner {
                        let mut pu = BorrowMapProvider(&grads_u);
                        model_u = opt_u.step_with(4e-4, model_u, &mut pu);
                    }
                    WgpuB::sync(dev).unwrap();
                    u_ms.push(t0.elapsed().as_secs_f64() * 1e3 / inner as f64);

                    WgpuB::sync(dev).unwrap();
                    let t1 = Instant::now();
                    for _ in 0..inner {
                        let mut pf = BorrowMapProvider(&grads_f);
                        model_f = opt_f.step_with(4e-4, model_f, &mut pf);
                    }
                    WgpuB::sync(dev).unwrap();
                    f_ms.push(t1.elapsed().as_secs_f64() * 1e3 / inner as f64);
                }
                u_ms.sort_by(|a, b| a.total_cmp(b));
                f_ms.sort_by(|a, b| a.total_cmp(b));
                eprintln!(
                    "[Wave34A WGPU Isolated R{run} static_192x3 params={}] fallback(AdamW+Clip+EMA)={:.3}/{:.3}ms -> fused={:.3}/{:.3}ms (min {:.2}x, med {:.2}x, save {:.2}ms/step)",
                    grads_f.len(),
                    u_ms[0],
                    u_ms[rounds / 2],
                    f_ms[0],
                    f_ms[rounds / 2],
                    u_ms[0] / f_ms[0],
                    u_ms[rounds / 2] / f_ms[rounds / 2],
                    u_ms[rounds / 2] - f_ms[rounds / 2],
                );
            }
        }

        // -----------------------------------------------------------------
        // Part 2: Full Training Step A/B (`B=128, 512`, `N=16, 32`, `A=16`)
        // -----------------------------------------------------------------
        let ba = 16usize;
        for &bs in &[128usize, 512] {
            for &bn in &[16usize, 32] {
                let mut rng = SplitMix64::new(34_500 + (bs as u64) * 31 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pair_t = Tensor::<WgpuB, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), dev);
                let ent_t = Tensor::<WgpuB, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
                    dev,
                );
                let mask_t = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
                let goal_t = Tensor::<WgpuB, 2>::from_data(
                    TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
                    dev,
                );
                let act_t = Tensor::<WgpuB, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
                    dev,
                );
                let ai_t = Tensor::<WgpuB, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    dev,
                );
                let ti_t = Tensor::<WgpuB, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    dev,
                );
                let t_pol = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
                let a_mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

                let mut model_u = V4Model::<WgpuB>::new(cfg, dev);
                let mut opt_u = opt_cfg.init::<WgpuB>().with_cubecl_fused(false);
                let mut model_f = V4Model::<WgpuB>::new(cfg, dev);
                let mut opt_f = opt_cfg.init::<WgpuB>().with_cubecl_fused(true);

                // Warmup 2 steps each
                for _ in 0..2 {
                    let ou = model_u.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    let lu = masked_t2_kl_loss(ou.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + ou.value.hl_logits.mean()
                        + ou.policy_q.sibling_q.mean();
                    let gu = lu.backward();
                    model_u = opt_u.step(4e-4, model_u, gu);

                    let of = model_f.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    let lf = masked_t2_kl_loss(of.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + of.value.hl_logits.mean()
                        + of.policy_q.sibling_q.mean();
                    let gf = lf.backward();
                    model_f = opt_f.step(4e-4, model_f, gf);
                }
                WgpuB::sync(dev).expect("sync warmup");

                for run in 1..=2usize {
                    let rounds = 6usize;
                    let mut u_ms = Vec::with_capacity(rounds);
                    let mut f_ms = Vec::with_capacity(rounds);
                    for _ in 0..rounds {
                        WgpuB::sync(dev).unwrap();
                        let t0 = Instant::now();
                        let ou = model_u.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let lu = masked_t2_kl_loss(ou.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + ou.value.hl_logits.mean()
                            + ou.policy_q.sibling_q.mean();
                        let gu = lu.backward();
                        model_u = opt_u.step(4e-4, model_u, gu);
                        WgpuB::sync(dev).unwrap();
                        u_ms.push(t0.elapsed().as_secs_f64() * 1e3);

                        WgpuB::sync(dev).unwrap();
                        let t1 = Instant::now();
                        let of = model_f.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let lf = masked_t2_kl_loss(of.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + of.value.hl_logits.mean()
                            + of.policy_q.sibling_q.mean();
                        let gf = lf.backward();
                        model_f = opt_f.step(4e-4, model_f, gf);
                        WgpuB::sync(dev).unwrap();
                        f_ms.push(t1.elapsed().as_secs_f64() * 1e3);
                    }
                    u_ms.sort_by(|a, b| a.total_cmp(b));
                    f_ms.sort_by(|a, b| a.total_cmp(b));
                    let u_med = u_ms[rounds / 2];
                    let f_med = f_ms[rounds / 2];
                    let gain_pct = (u_med - f_med) / u_med * 100.0;
                    let sps = (bs as f64) * 1000.0 / f_med;
                    eprintln!(
                        "[Wave34A WGPU Full R{run} B={bs:3} N={bn:2} A={ba}] fallback={:.2}/{:.2}ms -> fused={:.2}/{:.2}ms (gain={gain_pct:+.1}%, {:.2}x, {sps:.0} samples/s)",
                        u_ms[0], u_med, f_ms[0], f_med, u_med / f_med
                    );
                }

                // Sanity check finite weights after timed steps.
                assert!(model_f.flatten_weights().iter().all(|x| x.is_finite()));
            }
        }
    }

    struct WgpuElemwiseGuard;
    impl Drop for WgpuElemwiseGuard {
        fn drop(&mut self) {
            cortex_nn::v4_burn::set_wgpu_elemwise_switches(true, true);
            cortex_nn::v4_burn::set_wgpu_flash_attn_switch(true);
            cortex_nn::v4_burn::set_wgpu_policy_switches(true, true, true);
        }
    }

    fn collect_all_grads_with_smolgen<B: AutodiffBackend>(
        model: &V4Model<B>,
        grads: &B::Gradients,
    ) -> Vec<(String, Vec<f32>)> {
        let mut out = collect_all_grads(model, grads);
        if let Some(ref ptd) = model.pair_table_dyn {
            push_param_grad(&mut out, "pair_table_dyn".to_string(), ptd, grads);
        }
        for (li, layer) in model.layers.iter().enumerate() {
            if let Some(ref sg) = layer.smolgen_proj {
                push_linear_grads(&mut out, &format!("layers.{li}.smolgen_proj"), sg, grads);
            }
        }
        out
    }

    #[test]
    #[ignore = "Wave 35A: Full V4Model (compact_g2 + tactical_192x3, static & smolgen) fwd+bwd+valid+10-step V4FusedAdamW parity vs NdArray and WGPU unfused fallback; run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_wave35a_v4_model_and_10step_parity() {
        use burn_core::module::AutodiffModule;
        use cortex_nn::masked_t2_kl_loss;

        type CpuB = Autodiff<NdArray<f32>>;
        type WgpuB = Autodiff<Wgpu<f32, i32>>;

        let _guard = WgpuElemwiseGuard;
        let hw = init_and_verify_real_wgpu_gpu();
        let wdev = &hw.device;
        let cdev = burn_ndarray::NdArrayDevice::default();

        let cases: &[(&str, V4Config, usize, usize, usize, u64)] = &[
            (
                "compact_g2_static",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 32, 2, 2, 64, 16)
                    .with_smolgen(false),
                16,
                8,
                8,
                35_101,
            ),
            (
                "compact_g2_smolgen",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 32, 2, 2, 64, 16)
                    .with_smolgen(true),
                16,
                8,
                8,
                35_102,
            ),
            (
                "tact192_static",
                V4Config::tactical_192x3().with_smolgen(false),
                4,
                16,
                8,
                35_103,
            ),
            (
                "tact192_smolgen",
                V4Config::tactical_192x3().with_smolgen(true),
                4,
                16,
                8,
                35_104,
            ),
        ];

        let opt_cfg = V4FusedAdamWConfig::new()
            .with_beta1(0.9)
            .with_beta2(0.999)
            .with_eps(1e-8)
            .with_weight_decay(1e-4)
            .with_max_grad_norm(Some(1.0))
            .with_ema_decay(Some(0.99));

        for &(label, cfg, b, n, a, seed) in cases {
            let init_flat = make_v4_net_with_active_film(cfg, seed).weights().to_vec();
            let mut rng = SplitMix64::new(seed ^ 0x5A5A);
            let ent_v: Vec<f32> = (0..b * n * cfg.entity_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let mut mask_v = vec![1.0f32; b * n];
            for bi in 0..b {
                mask_v[bi * n + (n - 1)] = 0.0;
            }
            let pair_v: Vec<i32> = (0..b * n * n)
                .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                .collect();
            let goal_v: Vec<f32> = (0..b * cfg.goal_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let act_v: Vec<f32> = (0..b * a * cfg.action_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let ai_v: Vec<i32> = (0..b * a).map(|k| (k % (n - 1)) as i32).collect();
            let ti_v: Vec<i32> = (0..b * a).map(|k| ((k + 2) % (n - 1)) as i32).collect();
            let t_pol_v: Vec<f32> = (0..b * a)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let a_mask_v = vec![1.0f32; b * a];
            let surv_w: Vec<f32> = (0..cfg.d_model * 3)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1)
                .collect();
            let surv_b: Vec<f32> = (0..3)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.05)
                .collect();

            #[allow(clippy::type_complexity)]
            let run_10 = |backend_fused: bool| -> (Vec<f32>, Vec<f32>, Vec<(String, Vec<f32>)>, Vec<f32>, Vec<f32>, f32) {
                cortex_nn::v4_burn::set_wgpu_elemwise_switches(backend_fused, backend_fused);
                let mut m = V4Model::<WgpuB>::new(cfg, wdev)
                    .load_weights_from_flat(&init_flat, wdev)
                    .unwrap();
                set_deterministic_survival_head(&mut m, &surv_w, &surv_b, wdev);
                let mut opt = opt_cfg.init::<WgpuB>();

                let ent = Tensor::<WgpuB, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, cfg.entity_dim]), wdev);
                let mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
                let pair = Tensor::<WgpuB, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), wdev);
                let goal = Tensor::<WgpuB, 2>::from_data(TensorData::new(goal_v.clone(), [b, cfg.goal_dim]), wdev);
                let act = Tensor::<WgpuB, 3>::from_data(TensorData::new(act_v.clone(), [b, a, cfg.action_dim]), wdev);
                let ai = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), wdev);
                let ti = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), wdev);
                let t_pol = Tensor::<WgpuB, 2>::from_data(TensorData::new(t_pol_v.clone(), [b, a]), wdev);
                let a_mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(a_mask_v.clone(), [b, a]), wdev);

                // Step 0 fwd + valid inference + grads
                let o0 = m.forward(
                    ent.clone(),
                    mask.clone(),
                    pair.clone(),
                    Some(goal.clone()),
                    act.clone(),
                    ai.clone(),
                    ti.clone(),
                );
                let fwd0 = o0.tokens.clone().inner().into_data().to_vec::<f32>().unwrap();
                let valid_out = m.valid().forward_trunk(
                    ent.clone().inner(),
                    mask.clone().inner(),
                    pair.clone().inner(),
                    Some(goal.clone().inner()),
                );
                let valid0 = valid_out.into_data().to_vec::<f32>().unwrap();
                let l0 = masked_t2_kl_loss(o0.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o0.value.hl_logits.powf_scalar(2.0).mean()
                    + o0.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + m.forward_survival(o0.tokens).powf_scalar(2.0).mean();
                let g0 = l0.backward();
                let grads0 = collect_all_grads_with_smolgen(&m, &g0);
                m = opt.step(5e-4, m, g0);

                // Steps 1..10
                let mut last_loss = 0.0f32;
                for step in 1..10 {
                    let o = m.forward(
                        ent.clone(),
                        mask.clone(),
                        pair.clone(),
                        Some(goal.clone()),
                        act.clone(),
                        ai.clone(),
                        ti.clone(),
                    );
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                        + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
                    if step == 9 {
                        last_loss = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                    }
                    let g = l.backward();
                    m = opt.step(5e-4, m, g);
                }

                (fwd0, valid0, grads0, m.flatten_weights(), opt.ema_weights_flat(&m), last_loss)
            };

            let (fwd_f, val_f, grads_f, w10_f, ema10_f, loss9_f) = run_10(true);
            let (fwd_u, val_u, grads_u, w10_u, ema10_u, loss9_u) = run_10(false);

            let fwd_fu = max_abs_diff(&fwd_f, &fwd_u);
            let val_fu = max_abs_diff(&val_f, &val_u);
            let f_vs_v = max_abs_diff(&fwd_f, &val_f);
            let mut grad_fu = 0.0f32;
            let mut worst_g = String::new();
            for ((nf, gf), (nu, gu)) in grads_f.iter().zip(grads_u.iter()) {
                assert_eq!(nf, nu);
                if nf.contains("smolgen_proj") {
                    let g_norm = gf.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    assert!(g_norm > 1e-6, "[{label}] expected non-zero Smolgen grad for {nf}, got {g_norm:.2e}");
                }
                let d = max_abs_diff(gf, gu);
                if d > grad_fu {
                    grad_fu = d;
                    worst_g = nf.clone();
                }
            }
            let mae = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
            };
            let w10_fu_max = max_abs_diff(&w10_f, &w10_u);
            let w10_fu_mae = mae(&w10_f, &w10_u);
            let ema10_fu_mae = mae(&ema10_f, &ema10_u);
            let loss9_fu = (loss9_f - loss9_u).abs();

            // Also verify vs NdArray CPU reference
            let mut mc = V4Model::<CpuB>::new(cfg, &cdev)
                .load_weights_from_flat(&init_flat, &cdev)
                .unwrap();
            set_deterministic_survival_head(&mut mc, &surv_w, &surv_b, &cdev);
            let mut opt_c = opt_cfg.init::<CpuB>();
            let ent_c = Tensor::<CpuB, 3>::from_data(TensorData::new(ent_v, [b, n, cfg.entity_dim]), &cdev);
            let mask_c = Tensor::<CpuB, 2>::from_data(TensorData::new(mask_v, [b, n]), &cdev);
            let pair_c = Tensor::<CpuB, 3, Int>::from_data(TensorData::new(pair_v, [b, n, n]), &cdev);
            let goal_c = Tensor::<CpuB, 2>::from_data(TensorData::new(goal_v, [b, cfg.goal_dim]), &cdev);
            let act_c = Tensor::<CpuB, 3>::from_data(TensorData::new(act_v, [b, a, cfg.action_dim]), &cdev);
            let ai_c = Tensor::<CpuB, 2, Int>::from_data(TensorData::new(ai_v, [b, a]), &cdev);
            let ti_c = Tensor::<CpuB, 2, Int>::from_data(TensorData::new(ti_v, [b, a]), &cdev);
            let t_pol_c = Tensor::<CpuB, 2>::from_data(TensorData::new(t_pol_v, [b, a]), &cdev);
            let a_mask_c = Tensor::<CpuB, 2>::from_data(TensorData::new(a_mask_v, [b, a]), &cdev);

            let o0c = mc.forward(
                ent_c.clone(),
                mask_c.clone(),
                pair_c.clone(),
                Some(goal_c.clone()),
                act_c.clone(),
                ai_c.clone(),
                ti_c.clone(),
            );
            let fwd0_c = o0c.tokens.clone().inner().into_data().to_vec::<f32>().unwrap();
            let l0c = masked_t2_kl_loss(o0c.policy_q.policy_logits, t_pol_c.clone(), a_mask_c.clone(), 2.0)
                + o0c.value.hl_logits.powf_scalar(2.0).mean()
                + o0c.policy_q.sibling_q.powf_scalar(2.0).mean()
                + mc.forward_survival(o0c.tokens).powf_scalar(2.0).mean();
            let g0c = l0c.backward();
            let grads0_c = collect_all_grads_with_smolgen(&mc, &g0c);
            mc = opt_c.step(5e-4, mc, g0c);
            let mut loss9_c = 0.0f32;
            for step in 1..10 {
                let o = mc.forward(
                    ent_c.clone(),
                    mask_c.clone(),
                    pair_c.clone(),
                    Some(goal_c.clone()),
                    act_c.clone(),
                    ai_c.clone(),
                    ti_c.clone(),
                );
                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol_c.clone(), a_mask_c.clone(), 2.0)
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + mc.forward_survival(o.tokens).powf_scalar(2.0).mean();
                if step == 9 {
                    loss9_c = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                }
                let g = l.backward();
                mc = opt_c.step(5e-4, mc, g);
            }
            let fwd_fc = max_abs_diff(&fwd_f, &fwd0_c);
            let grad_fc = grads_f
                .iter()
                .zip(grads0_c.iter())
                .map(|((_, gf), (_, gc))| max_abs_diff(gf, gc))
                .fold(0.0f32, f32::max);
            let w10_fc_mae = mae(&w10_f, &mc.flatten_weights());
            let ema10_fc_mae = mae(&ema10_f, &opt_c.ema_weights_flat(&mc));
            let loss9_fc = (loss9_f - loss9_c).abs();

            eprintln!(
                "[Wave35A V4Model parity {label}] WGPU-fused vs unfused: fwd={fwd_fu:.2e} valid={val_fu:.2e} f_vs_v={f_vs_v:.2e} grad={grad_fu:.2e} ({worst_g}) loss9={loss9_fu:.2e} w10_mae={w10_fu_mae:.2e} ema10_mae={ema10_fu_mae:.2e} (w10_raw_max={w10_fu_max:.2e}) | vs NdArray: fwd={fwd_fc:.2e} grad={grad_fc:.2e} loss9={loss9_fc:.2e} w10_mae={w10_fc_mae:.2e} ema10_mae={ema10_fc_mae:.2e}"
            );

            assert!(fwd_fu <= 1e-5, "[{label}] WGPU fused vs unfused fwd={fwd_fu:.2e}");
            assert!(val_fu <= 1e-5, "[{label}] WGPU fused vs unfused valid={val_fu:.2e}");
            assert!(f_vs_v <= 1e-6, "[{label}] WGPU train vs valid={f_vs_v:.2e}");
            assert!(grad_fu <= 1e-5, "[{label}] WGPU fused vs unfused grad={grad_fu:.2e} ({worst_g})");
            assert!(loss9_fu <= 1e-5, "[{label}] WGPU fused vs unfused loss9={loss9_fu:.2e}");
            assert!(w10_fu_mae <= 1e-5, "[{label}] WGPU fused vs unfused 10-step w_mae={w10_fu_mae:.2e}");
            assert!(ema10_fu_mae <= 1e-5, "[{label}] WGPU fused vs unfused 10-step ema_mae={ema10_fu_mae:.2e}");
            assert!(fwd_fc < 5e-4, "[{label}] WGPU fused vs NdArray fwd={fwd_fc:.2e}");
            assert!(grad_fc < 5e-4, "[{label}] WGPU fused vs NdArray grad={grad_fc:.2e}");
            assert!(loss9_fc < 5e-4, "[{label}] WGPU fused vs NdArray loss9={loss9_fc:.2e}");
            assert!(w10_fc_mae < 5e-5, "[{label}] WGPU fused vs NdArray 10-step w_mae={w10_fc_mae:.2e}");
            assert!(ema10_fc_mae < 5e-5, "[{label}] WGPU fused vs NdArray 10-step ema_mae={ema10_fc_mae:.2e}");
        }
    }

    #[test]
    #[ignore = "Wave 35A: Clean solo GPU 2-run synced WGPU Vulkan SPIR-V A/B bench (base=W34A vs swiglu vs norm vs both across B=128,512 x N=16,32,64, static & smolgen, train + infer); run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_wave35a_ab_bench() {
        use std::time::Instant;

        use burn_autodiff::checkpoint::strategy::NoCheckpointing;
        use burn_core::module::AutodiffModule;
        use burn_core::tensor::backend::Backend;
        use cortex_nn::masked_t2_kl_loss;

        type WgpuB = Autodiff<Wgpu<f32, i32>, NoCheckpointing>;
        type WgpuInf = Wgpu<f32, i32>;

        let _guard = WgpuElemwiseGuard;
        let hw = init_and_verify_real_wgpu_gpu();
        let dev = &hw.device;
        let opt_cfg = V4FusedAdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_max_grad_norm(Some(1.0))
            .with_ema_decay(Some(0.995));

        eprintln!(
            "[Wave35A WGPU A/B Bench] device=({}) | spirv_compiler={} | note=WGPU/Vulkan only (never implies ROCm/CUDA)",
            hw.adapter_desc,
            core::any::type_name::<burn_wgpu::VkSpirvCompiler>(),
        );

        let configs: &[(&str, V4Config)] = &[
            ("static", V4Config::tactical_192x3().with_smolgen(false)),
            ("smolgen", V4Config::tactical_192x3().with_smolgen(true)),
        ];
        let modes: &[(&str, bool, bool)] = &[
            ("base", false, false),
            ("swiglu", true, false),
            ("norm", false, true),
            ("both", true, true),
        ];

        let ba = 16usize;
        for &(mode_label, cfg) in configs {
            for &bs in &[128usize, 512] {
                for &bn in &[16usize, 32, 64] {
                    let mut rng = SplitMix64::new(35_500 + (bs as u64) * 37 + bn as u64);
                    let codes: Vec<i32> = (0..bs * bn * bn)
                        .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                        .collect();
                    let pair_t = Tensor::<WgpuB, 3, Int>::from_data(TensorData::new(codes.clone(), [bs, bn, bn]), dev);
                    let ent_t = Tensor::<WgpuB, 3>::from_data(
                        TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
                        dev,
                    );
                    let mask_t = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
                    let goal_t = Tensor::<WgpuB, 2>::from_data(
                        TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
                        dev,
                    );
                    let act_t = Tensor::<WgpuB, 3>::from_data(
                        TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
                        dev,
                    );
                    let ai_t = Tensor::<WgpuB, 2, Int>::from_data(
                        TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                        dev,
                    );
                    let ti_t = Tensor::<WgpuB, 2, Int>::from_data(
                        TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                        dev,
                    );
                    let t_pol = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
                    let a_mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

                    // --- Training step A/B (Wave 34A FusedAdamW ON for all modes) ---
                    let mut models: Vec<Option<V4Model<WgpuB>>> =
                        (0..4).map(|_| Some(V4Model::<WgpuB>::new(cfg, dev))).collect();
                    let mut opts: Vec<V4FusedAdamW<WgpuB>> = (0..4).map(|_| opt_cfg.init::<WgpuB>()).collect();

                    // Warmup 2 steps per mode
                    for (mi, &(_, sw, rm)) in modes.iter().enumerate() {
                        cortex_nn::v4_burn::set_wgpu_elemwise_switches(sw, rm);
                        for _ in 0..2 {
                            let m = models[mi].take().unwrap();
                            let o = m.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                            let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                + o.value.hl_logits.mean()
                                + o.policy_q.sibling_q.mean();
                            let g = l.backward();
                            models[mi] = Some(opts[mi].step(4e-4, m, g));
                        }
                    }
                    WgpuB::sync(dev).expect("sync train warmup");

                    for run in 1..=2usize {
                        let rounds = 5usize;
                        let mut times: [Vec<f64>; 4] = Default::default();
                        for _ in 0..rounds {
                            for (mi, &(_, sw, rm)) in modes.iter().enumerate() {
                                cortex_nn::v4_burn::set_wgpu_elemwise_switches(sw, rm);
                                WgpuB::sync(dev).unwrap();
                                let t0 = Instant::now();
                                let m = models[mi].take().unwrap();
                                let o = m.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                    + o.value.hl_logits.mean()
                                    + o.policy_q.sibling_q.mean();
                                let g = l.backward();
                                models[mi] = Some(opts[mi].step(4e-4, m, g));
                                WgpuB::sync(dev).unwrap();
                                times[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                            }
                        }
                        for v in &mut times {
                            v.sort_by(|a, b| a.total_cmp(b));
                        }
                        let med = |i: usize| times[i][rounds / 2];
                        let min = |i: usize| times[i][0];
                        let base_m = med(0);
                        eprintln!(
                            "[Wave35A Train R{run} {mode_label:7} B={bs:3} N={bn:2}] base={:.2}/{:.2}ms | swiglu={:.2}/{:.2}ms ({:.2}x) | norm={:.2}/{:.2}ms ({:.2}x) | both={:.2}/{:.2}ms ({:.2}x, {:.0} s/s)",
                            min(0), base_m,
                            min(1), med(1), base_m / med(1),
                            min(2), med(2), base_m / med(2),
                            min(3), med(3), base_m / med(3),
                            (bs as f64) * 1000.0 / med(3),
                        );
                    }

                    // --- Pure Inference A/B (plain Wgpu<f32, i32>) ---
                    let m_inf = models[3].as_ref().unwrap().valid();
                    let ent_i = ent_t.inner();
                    let mask_i = mask_t.inner();
                    let pair_i = pair_t.inner();
                    let goal_i = goal_t.inner();
                    let act_i = act_t.inner();
                    let ai_i = ai_t.inner();
                    let ti_i = ti_t.inner();

                    for &(_, sw, rm) in modes {
                        cortex_nn::v4_burn::set_wgpu_elemwise_switches(sw, rm);
                        for _ in 0..2 {
                            let _ = m_inf.forward(ent_i.clone(), mask_i.clone(), pair_i.clone(), Some(goal_i.clone()), act_i.clone(), ai_i.clone(), ti_i.clone());
                        }
                    }
                    WgpuInf::sync(dev).expect("sync infer warmup");

                    for run in 1..=2usize {
                        let rounds = 6usize;
                        let mut times: [Vec<f64>; 4] = Default::default();
                        for _ in 0..rounds {
                            for (mi, &(_, sw, rm)) in modes.iter().enumerate() {
                                cortex_nn::v4_burn::set_wgpu_elemwise_switches(sw, rm);
                                WgpuInf::sync(dev).unwrap();
                                let t0 = Instant::now();
                                let o = m_inf.forward(ent_i.clone(), mask_i.clone(), pair_i.clone(), Some(goal_i.clone()), act_i.clone(), ai_i.clone(), ti_i.clone());
                                std::hint::black_box(&o.policy_q.policy_logits);
                                WgpuInf::sync(dev).unwrap();
                                times[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                            }
                        }
                        for v in &mut times {
                            v.sort_by(|a, b| a.total_cmp(b));
                        }
                        let med = |i: usize| times[i][rounds / 2];
                        let min = |i: usize| times[i][0];
                        let base_m = med(0);
                        eprintln!(
                            "[Wave35A Infer R{run} {mode_label:7} B={bs:3} N={bn:2}] base={:.2}/{:.2}ms | swiglu={:.2}/{:.2}ms ({:.2}x) | norm={:.2}/{:.2}ms ({:.2}x) | both={:.2}/{:.2}ms ({:.2}x, {:.0} s/s)",
                            min(0), base_m,
                            min(1), med(1), base_m / med(1),
                            min(2), med(2), base_m / med(2),
                            min(3), med(3), base_m / med(3),
                            (bs as f64) * 1000.0 / med(3),
                        );
                    }
                }
            }
        }
    }
    #[test]
    #[ignore = "Wave 38A: Full V4Model (tactical 192x3 static/smolgen + generic pb=16/48, N={1,15,16,31,32,63,64}, masked & all-masked) fwd+bwd+valid+10-step AdamW parity vs NdArray & WGPU unfused fallback; run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_wave38a_v4_model_and_10step_parity() {
        use burn_core::module::AutodiffModule;
        use cortex_nn::masked_t2_kl_loss;

        type CpuB = Autodiff<NdArray<f32>>;
        type WgpuB = Autodiff<Wgpu<f32, i32>>;

        let _guard = WgpuElemwiseGuard;
        cortex_nn::v4_burn::set_wgpu_elemwise_switches(true, true);
        let hw = init_and_verify_real_wgpu_gpu();
        let wdev = &hw.device;
        let cdev = burn_ndarray::NdArrayDevice::default();

        let opt_cfg = V4FusedAdamWConfig::new()
            .with_beta1(0.9)
            .with_beta2(0.999)
            .with_eps(1e-8)
            .with_weight_decay(1e-4)
            .with_max_grad_norm(Some(1.0))
            .with_ema_decay(Some(0.99));

        // 1. N-sweep parity across {1, 15, 16, 31, 32, 63, 64} with tactical & generic PB,
        //    static & Smolgen, masked & all-masked rows (fwd + valid + all grads vs unfused WGPU & CPU).
        let sweep_cases: &[(&str, V4Config, usize, usize, bool, u64)] = &[
            (
                "dom_tact_n1_static_allmask",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                    .with_smolgen(false),
                3,
                1,
                true,
                38_101,
            ),
            (
                "dom_gen16_n15_smolgen",
                V4Config::for_domain(12, 10, 6, 16, 64, 2, 2, 128, 32).with_smolgen(true),
                3,
                15,
                false,
                38_102,
            ),
            (
                "dom_tact_n16_static",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                    .with_smolgen(false),
                3,
                16,
                false,
                38_103,
            ),
            (
                "dom_gen48_n31_smolgen_allmask",
                V4Config::for_domain(12, 10, 6, 48, 64, 2, 2, 128, 32).with_smolgen(true),
                2,
                31,
                true,
                38_104,
            ),
            (
                "dom_tact_n32_smolgen",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                    .with_smolgen(true),
                2,
                32,
                false,
                38_105,
            ),
            (
                "dom_tact_n63_static_allmask",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                    .with_smolgen(false),
                2,
                63,
                true,
                38_106,
            ),
            (
                "dom_gen48_n64_static",
                V4Config::for_domain(12, 10, 6, 48, 64, 2, 2, 128, 32).with_smolgen(false),
                2,
                64,
                false,
                38_107,
            ),
        ];

        for &(label, cfg, b, n, all_mask_b0, seed) in sweep_cases {
            let a = 6usize;
            let init_flat = make_v4_net_with_active_film(cfg, seed).weights().to_vec();
            let mut rng = SplitMix64::new(seed ^ 0xA5A5);
            let ent_v: Vec<f32> = (0..b * n * cfg.entity_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let mut mask_v = vec![1.0f32; b * n];
            for bi in 0..b {
                if all_mask_b0 && bi == 0 {
                    for j in 0..n {
                        mask_v[bi * n + j] = 0.0;
                    }
                } else if n >= 2 {
                    mask_v[bi * n + (n - 1)] = 0.0;
                }
            }
            let code_mod = if cfg.pair_buckets == PAIR_BUCKETS_TACTICAL {
                PAIR_JOINT_COUNT_TACTICAL as u64
            } else {
                cfg.pair_buckets as u64
            };
            let pair_v: Vec<i32> = (0..b * n * n)
                .map(|_| (rng.next_u64() % code_mod) as i32)
                .collect();
            let goal_v: Vec<f32> = (0..b * cfg.goal_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let act_v: Vec<f32> = (0..b * a * cfg.action_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let ai_v: Vec<i32> = (0..b * a).map(|k| (k % n) as i32).collect();
            let ti_v: Vec<i32> = (0..b * a).map(|k| ((k + 1) % n) as i32).collect();
            let surv_w: Vec<f32> = (0..cfg.d_model * 3)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1)
                .collect();
            let surv_b: Vec<f32> = (0..3)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.05)
                .collect();

            #[allow(clippy::type_complexity)]
            let run_wgpu = |flash_on: bool| -> (Vec<f32>, Vec<f32>, Vec<(String, Vec<f32>)>) {
                cortex_nn::v4_burn::set_wgpu_flash_attn_switch(flash_on);
                let mut m = V4Model::<WgpuB>::new(cfg, wdev)
                    .load_weights_from_flat(&init_flat, wdev)
                    .unwrap();
                set_deterministic_survival_head(&mut m, &surv_w, &surv_b, wdev);
                let ent = Tensor::<WgpuB, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, cfg.entity_dim]), wdev);
                let mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
                let pair = Tensor::<WgpuB, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), wdev);
                let goal = Tensor::<WgpuB, 2>::from_data(TensorData::new(goal_v.clone(), [b, cfg.goal_dim]), wdev);
                let act = Tensor::<WgpuB, 3>::from_data(TensorData::new(act_v.clone(), [b, a, cfg.action_dim]), wdev);
                let ai = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), wdev);
                let ti = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), wdev);

                let o = m.forward(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act, ai, ti);
                let fwd = o.tokens.clone().inner().into_data().to_vec::<f32>().unwrap();
                let valid = m
                    .valid()
                    .forward_trunk(ent.inner(), mask.inner(), pair.inner(), Some(goal.inner()))
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                let loss = o.policy_q.policy_logits.powf_scalar(2.0).mean()
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
                let g = loss.backward();
                let grads = collect_all_grads_with_smolgen(&m, &g);
                (fwd, valid, grads)
            };

            let (fwd_f, val_f, grads_f) = run_wgpu(true);
            let (fwd_u, val_u, grads_u) = run_wgpu(false);

            let mut mc = V4Model::<CpuB>::new(cfg, &cdev)
                .load_weights_from_flat(&init_flat, &cdev)
                .unwrap();
            set_deterministic_survival_head(&mut mc, &surv_w, &surv_b, &cdev);
            let oc = mc.forward(
                Tensor::<CpuB, 3>::from_data(TensorData::new(ent_v, [b, n, cfg.entity_dim]), &cdev),
                Tensor::<CpuB, 2>::from_data(TensorData::new(mask_v, [b, n]), &cdev),
                Tensor::<CpuB, 3, Int>::from_data(TensorData::new(pair_v, [b, n, n]), &cdev),
                Some(Tensor::<CpuB, 2>::from_data(TensorData::new(goal_v, [b, cfg.goal_dim]), &cdev)),
                Tensor::<CpuB, 3>::from_data(TensorData::new(act_v, [b, a, cfg.action_dim]), &cdev),
                Tensor::<CpuB, 2, Int>::from_data(TensorData::new(ai_v, [b, a]), &cdev),
                Tensor::<CpuB, 2, Int>::from_data(TensorData::new(ti_v, [b, a]), &cdev),
            );
            let fwd_c = oc.tokens.clone().inner().into_data().to_vec::<f32>().unwrap();
            let lc = oc.policy_q.policy_logits.powf_scalar(2.0).mean()
                + oc.value.hl_logits.powf_scalar(2.0).mean()
                + oc.policy_q.sibling_q.powf_scalar(2.0).mean()
                + mc.forward_survival(oc.tokens).powf_scalar(2.0).mean();
            let gc = lc.backward();
            let grads_c = collect_all_grads_with_smolgen(&mc, &gc);

            let fwd_fu = max_abs_diff(&fwd_f, &fwd_u);
            let val_fu = max_abs_diff(&val_f, &val_u);
            let fwd_fc = max_abs_diff(&fwd_f, &fwd_c);
            let (grad_fu, worst_fu, _) = compare_grads(&grads_f, &grads_u);
            let (grad_fc, worst_fc, _) = compare_grads(&grads_f, &grads_c);

            eprintln!(
                "[Wave38A Sweep {label:30}] vs WGPU-unfused: fwd={fwd_fu:.2e} val={val_fu:.2e} grad={grad_fu:.2e} ({worst_fu}) | vs CPU: fwd={fwd_fc:.2e} grad={grad_fc:.2e} ({worst_fc})"
            );
            assert!(fwd_fu < 2e-4, "[{label}] fwd_fu={fwd_fu:.2e}");
            assert!(val_fu < 2e-4, "[{label}] val_fu={val_fu:.2e}");
            assert!(grad_fu < 2e-4, "[{label}] grad_fu={grad_fu:.2e} ({worst_fu})");
            assert!(fwd_fc < 5e-4, "[{label}] fwd_fc={fwd_fc:.2e}");
            assert!(grad_fc < 5e-4, "[{label}] grad_fc={grad_fc:.2e} ({worst_fc})");
        }

        // 2. Full 10-step AdamW + EMA parity on tactical_192x3 (static & Smolgen, N=32 & N=64).
        let cases_10: &[(&str, V4Config, usize, usize, usize, u64)] = &[
            ("tact192_static_n32", V4Config::tactical_192x3().with_smolgen(false), 4, 32, 8, 38_201),
            ("tact192_smolgen_n32", V4Config::tactical_192x3().with_smolgen(true), 4, 32, 8, 38_202),
            ("tact192_static_n64", V4Config::tactical_192x3().with_smolgen(false), 2, 64, 8, 38_203),
            ("tact192_smolgen_n64", V4Config::tactical_192x3().with_smolgen(true), 2, 64, 8, 38_204),
        ];

        let mae = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
        };

        for &(label, cfg, b, n, a, seed) in cases_10 {
            let init_flat = make_v4_net_with_active_film(cfg, seed).weights().to_vec();
            let mut rng = SplitMix64::new(seed ^ 0x5A5A);
            let ent_v: Vec<f32> = (0..b * n * cfg.entity_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let mut mask_v = vec![1.0f32; b * n];
            for bi in 0..b {
                mask_v[bi * n + (n - 1)] = 0.0;
            }
            let pair_v: Vec<i32> = (0..b * n * n)
                .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                .collect();
            let goal_v: Vec<f32> = (0..b * cfg.goal_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let act_v: Vec<f32> = (0..b * a * cfg.action_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let ai_v: Vec<i32> = (0..b * a).map(|k| (k % (n - 1)) as i32).collect();
            let ti_v: Vec<i32> = (0..b * a).map(|k| ((k + 2) % (n - 1)) as i32).collect();
            let t_pol_v: Vec<f32> = (0..b * a)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let a_mask_v = vec![1.0f32; b * a];
            let surv_w: Vec<f32> = (0..cfg.d_model * 3)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1)
                .collect();
            let surv_b: Vec<f32> = (0..3)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.05)
                .collect();

            #[allow(clippy::type_complexity)]
            let run_10 = |flash_on: bool| -> (Vec<f32>, Vec<(String, Vec<f32>)>, Vec<f32>, Vec<f32>, f32) {
                cortex_nn::v4_burn::set_wgpu_flash_attn_switch(flash_on);
                let mut m = V4Model::<WgpuB>::new(cfg, wdev)
                    .load_weights_from_flat(&init_flat, wdev)
                    .unwrap();
                set_deterministic_survival_head(&mut m, &surv_w, &surv_b, wdev);
                let mut opt = opt_cfg.init::<WgpuB>();

                let ent = Tensor::<WgpuB, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, cfg.entity_dim]), wdev);
                let mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
                let pair = Tensor::<WgpuB, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), wdev);
                let goal = Tensor::<WgpuB, 2>::from_data(TensorData::new(goal_v.clone(), [b, cfg.goal_dim]), wdev);
                let act = Tensor::<WgpuB, 3>::from_data(TensorData::new(act_v.clone(), [b, a, cfg.action_dim]), wdev);
                let ai = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), wdev);
                let ti = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), wdev);
                let t_pol = Tensor::<WgpuB, 2>::from_data(TensorData::new(t_pol_v.clone(), [b, a]), wdev);
                let a_mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(a_mask_v.clone(), [b, a]), wdev);

                let o0 = m.forward(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                let fwd0 = o0.tokens.clone().inner().into_data().to_vec::<f32>().unwrap();
                let l0 = masked_t2_kl_loss(o0.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o0.value.hl_logits.powf_scalar(2.0).mean()
                    + o0.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + m.forward_survival(o0.tokens).powf_scalar(2.0).mean();
                let g0 = l0.backward();
                let grads0 = collect_all_grads_with_smolgen(&m, &g0);
                m = opt.step(5e-4, m, g0);

                let mut loss9 = 0.0f32;
                for step in 1..10 {
                    let o = m.forward(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                        + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
                    if step == 9 {
                        loss9 = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                    }
                    let g = l.backward();
                    m = opt.step(5e-4, m, g);
                }
                (fwd0, grads0, m.flatten_weights(), opt.ema_weights_flat(&m), loss9)
            };

            let (fwd_f, grads_f, w10_f, ema10_f, loss9_f) = run_10(true);
            let (fwd_u, grads_u, w10_u, ema10_u, loss9_u) = run_10(false);

            let mut mc = V4Model::<CpuB>::new(cfg, &cdev)
                .load_weights_from_flat(&init_flat, &cdev)
                .unwrap();
            set_deterministic_survival_head(&mut mc, &surv_w, &surv_b, &cdev);
            let mut opt_c = opt_cfg.init::<CpuB>();
            let ent_c = Tensor::<CpuB, 3>::from_data(TensorData::new(ent_v, [b, n, cfg.entity_dim]), &cdev);
            let mask_c = Tensor::<CpuB, 2>::from_data(TensorData::new(mask_v, [b, n]), &cdev);
            let pair_c = Tensor::<CpuB, 3, Int>::from_data(TensorData::new(pair_v, [b, n, n]), &cdev);
            let goal_c = Tensor::<CpuB, 2>::from_data(TensorData::new(goal_v, [b, cfg.goal_dim]), &cdev);
            let act_c = Tensor::<CpuB, 3>::from_data(TensorData::new(act_v, [b, a, cfg.action_dim]), &cdev);
            let ai_c = Tensor::<CpuB, 2, Int>::from_data(TensorData::new(ai_v, [b, a]), &cdev);
            let ti_c = Tensor::<CpuB, 2, Int>::from_data(TensorData::new(ti_v, [b, a]), &cdev);
            let t_pol_c = Tensor::<CpuB, 2>::from_data(TensorData::new(t_pol_v, [b, a]), &cdev);
            let a_mask_c = Tensor::<CpuB, 2>::from_data(TensorData::new(a_mask_v, [b, a]), &cdev);
            let o0c = mc.forward(ent_c.clone(), mask_c.clone(), pair_c.clone(), Some(goal_c.clone()), act_c.clone(), ai_c.clone(), ti_c.clone());
            let fwd_c = o0c.tokens.clone().inner().into_data().to_vec::<f32>().unwrap();
            let l0c = masked_t2_kl_loss(o0c.policy_q.policy_logits, t_pol_c.clone(), a_mask_c.clone(), 2.0)
                + o0c.value.hl_logits.powf_scalar(2.0).mean()
                + o0c.policy_q.sibling_q.powf_scalar(2.0).mean()
                + mc.forward_survival(o0c.tokens).powf_scalar(2.0).mean();
            let g0c = l0c.backward();
            let grads_c = collect_all_grads_with_smolgen(&mc, &g0c);
            mc = opt_c.step(5e-4, mc, g0c);
            let mut loss9_c = 0.0f32;
            for step in 1..10 {
                let o = mc.forward(ent_c.clone(), mask_c.clone(), pair_c.clone(), Some(goal_c.clone()), act_c.clone(), ai_c.clone(), ti_c.clone());
                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol_c.clone(), a_mask_c.clone(), 2.0)
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + mc.forward_survival(o.tokens).powf_scalar(2.0).mean();
                if step == 9 {
                    loss9_c = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                }
                let g = l.backward();
                mc = opt_c.step(5e-4, mc, g);
            }

            let fwd_fu = max_abs_diff(&fwd_f, &fwd_u);
            let (grad_fu, worst_fu, _) = compare_grads(&grads_f, &grads_u);
            let w10_fu_mae = mae(&w10_f, &w10_u);
            let ema10_fu_mae = mae(&ema10_f, &ema10_u);
            let loss9_fu = (loss9_f - loss9_u).abs();

            let fwd_fc = max_abs_diff(&fwd_f, &fwd_c);
            let (grad_fc, worst_fc, _) = compare_grads(&grads_f, &grads_c);
            let w10_fc_mae = mae(&w10_f, &mc.flatten_weights());
            let ema10_fc_mae = mae(&ema10_f, &opt_c.ema_weights_flat(&mc));
            let loss9_fc = (loss9_f - loss9_c).abs();

            eprintln!(
                "[Wave38A 10-step {label}] device=({}) | vs WGPU-unfused: fwd={fwd_fu:.2e} grad={grad_fu:.2e} ({worst_fu}) loss9={loss9_fu:.2e} w10_mae={w10_fu_mae:.2e} ema10_mae={ema10_fu_mae:.2e} | vs CPU: fwd={fwd_fc:.2e} grad={grad_fc:.2e} ({worst_fc}) loss9={loss9_fc:.2e} w10_mae={w10_fc_mae:.2e} ema10_mae={ema10_fc_mae:.2e}",
                hw.adapter_desc
            );
            assert!(fwd_fu < 2e-4, "[{label}] fwd_fu={fwd_fu:.2e}");
            assert!(grad_fu < 2e-4, "[{label}] grad_fu={grad_fu:.2e} ({worst_fu})");
            assert!(loss9_fu < 2e-4, "[{label}] loss9_fu={loss9_fu:.2e}");
            assert!(w10_fu_mae < 2e-5, "[{label}] w10_fu_mae={w10_fu_mae:.2e}");
            assert!(ema10_fu_mae < 2e-5, "[{label}] ema10_fu_mae={ema10_fu_mae:.2e}");
            assert!(fwd_fc < 5e-4, "[{label}] fwd_fc={fwd_fc:.2e}");
            assert!(grad_fc < 5e-4, "[{label}] grad_fc={grad_fc:.2e} ({worst_fc})");
            assert!(loss9_fc < 5e-4, "[{label}] loss9_fc={loss9_fc:.2e}");
            assert!(w10_fc_mae < 5e-5, "[{label}] w10_fc_mae={w10_fc_mae:.2e}");
            assert!(ema10_fc_mae < 5e-5, "[{label}] ema10_fc_mae={ema10_fc_mae:.2e}");
        }
    }

    #[test]
    #[ignore = "Wave 38A: 2-run synced interleaved WGPU Vulkan SPIR-V A/B benchmark (post-P0 WGPU baseline vs Wave 38A FlashAttention across V4Model 192x3 B=128,512 x N=16,32,64, static & smolgen, train + infer); run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_wave38a_ab_bench() {
        use std::time::Instant;

        use burn_autodiff::checkpoint::strategy::NoCheckpointing;
        use burn_core::module::AutodiffModule;
        use burn_core::tensor::backend::Backend;
        use cortex_nn::masked_t2_kl_loss;

        type WgpuB = Autodiff<Wgpu<f32, i32>, NoCheckpointing>;
        type WgpuInf = Wgpu<f32, i32>;

        let _guard = WgpuElemwiseGuard;
        cortex_nn::v4_burn::set_wgpu_elemwise_switches(true, true);
        let hw = init_and_verify_real_wgpu_gpu();
        let dev = &hw.device;
        let opt_cfg = V4FusedAdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_max_grad_norm(Some(1.0))
            .with_ema_decay(Some(0.995));

        eprintln!(
            "[Wave38A WGPU A/B Bench] device=({}) | spirv_compiler={} | note=WGPU/Vulkan adapter only (never implies ROCm/CUDA)",
            hw.adapter_desc,
            core::any::type_name::<burn_wgpu::VkSpirvCompiler>(),
        );

        let configs: &[(&str, V4Config)] = &[
            ("static", V4Config::tactical_192x3().with_smolgen(false)),
            ("smolgen", V4Config::tactical_192x3().with_smolgen(true)),
        ];
        let ba = 16usize;

        for &(mode_label, cfg) in configs {
            for &bs in &[128usize, 512] {
                for &bn in &[16usize, 32, 64] {
                    let mut rng = SplitMix64::new(38_500 + (bs as u64) * 41 + bn as u64);
                    let codes: Vec<i32> = (0..bs * bn * bn)
                        .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                        .collect();
                    let pair_t = Tensor::<WgpuB, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), dev);
                    let ent_t = Tensor::<WgpuB, 3>::from_data(
                        TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
                        dev,
                    );
                    let mask_t = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
                    let goal_t = Tensor::<WgpuB, 2>::from_data(
                        TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
                        dev,
                    );
                    let act_t = Tensor::<WgpuB, 3>::from_data(
                        TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
                        dev,
                    );
                    let ai_t = Tensor::<WgpuB, 2, Int>::from_data(
                        TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                        dev,
                    );
                    let ti_t = Tensor::<WgpuB, 2, Int>::from_data(
                        TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                        dev,
                    );
                    let t_pol = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
                    let a_mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

                    // --- Training A/B (base = post-P0 W34A+W35A unfused attn; w38a = Wave 38A FlashAttn) ---
                    let mut m_base = Some(V4Model::<WgpuB>::new(cfg, dev));
                    let mut m_w38a = Some(V4Model::<WgpuB>::new(cfg, dev));
                    let mut opt_base = opt_cfg.init::<WgpuB>();
                    let mut opt_w38a = opt_cfg.init::<WgpuB>();

                    for _ in 0..2 {
                        cortex_nn::v4_burn::set_wgpu_flash_attn_switch(false);
                        let mb = m_base.take().unwrap();
                        let ob = mb.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let lb = masked_t2_kl_loss(ob.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + ob.value.hl_logits.mean()
                            + ob.policy_q.sibling_q.mean();
                        let gb = lb.backward();
                        m_base = Some(opt_base.step(4e-4, mb, gb));

                        cortex_nn::v4_burn::set_wgpu_flash_attn_switch(true);
                        let mf = m_w38a.take().unwrap();
                        let of = mf.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let lf = masked_t2_kl_loss(of.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + of.value.hl_logits.mean()
                            + of.policy_q.sibling_q.mean();
                        let gf = lf.backward();
                        m_w38a = Some(opt_w38a.step(4e-4, mf, gf));
                    }
                    WgpuB::sync(dev).expect("sync train warmup");

                    for run in 1..=2usize {
                        let rounds = 5usize;
                        let mut b_ms = Vec::with_capacity(rounds);
                        let mut f_ms = Vec::with_capacity(rounds);
                        for r in 0..rounds {
                            let base_first = (r + run).is_multiple_of(2);
                            if base_first {
                                cortex_nn::v4_burn::set_wgpu_flash_attn_switch(false);
                                WgpuB::sync(dev).unwrap();
                                let t0 = Instant::now();
                                let mb = m_base.take().unwrap();
                                let ob = mb.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                                let lb = masked_t2_kl_loss(ob.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                    + ob.value.hl_logits.mean()
                                    + ob.policy_q.sibling_q.mean();
                                let gb = lb.backward();
                                m_base = Some(opt_base.step(4e-4, mb, gb));
                                WgpuB::sync(dev).unwrap();
                                b_ms.push(t0.elapsed().as_secs_f64() * 1e3);

                                cortex_nn::v4_burn::set_wgpu_flash_attn_switch(true);
                                WgpuB::sync(dev).unwrap();
                                let t1 = Instant::now();
                                let mf = m_w38a.take().unwrap();
                                let of = mf.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                                let lf = masked_t2_kl_loss(of.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                    + of.value.hl_logits.mean()
                                    + of.policy_q.sibling_q.mean();
                                let gf = lf.backward();
                                m_w38a = Some(opt_w38a.step(4e-4, mf, gf));
                                WgpuB::sync(dev).unwrap();
                                f_ms.push(t1.elapsed().as_secs_f64() * 1e3);
                            } else {
                                cortex_nn::v4_burn::set_wgpu_flash_attn_switch(true);
                                WgpuB::sync(dev).unwrap();
                                let t1 = Instant::now();
                                let mf = m_w38a.take().unwrap();
                                let of = mf.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                                let lf = masked_t2_kl_loss(of.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                    + of.value.hl_logits.mean()
                                    + of.policy_q.sibling_q.mean();
                                let gf = lf.backward();
                                m_w38a = Some(opt_w38a.step(4e-4, mf, gf));
                                WgpuB::sync(dev).unwrap();
                                f_ms.push(t1.elapsed().as_secs_f64() * 1e3);

                                cortex_nn::v4_burn::set_wgpu_flash_attn_switch(false);
                                WgpuB::sync(dev).unwrap();
                                let t0 = Instant::now();
                                let mb = m_base.take().unwrap();
                                let ob = mb.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                                let lb = masked_t2_kl_loss(ob.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                    + ob.value.hl_logits.mean()
                                    + ob.policy_q.sibling_q.mean();
                                let gb = lb.backward();
                                m_base = Some(opt_base.step(4e-4, mb, gb));
                                WgpuB::sync(dev).unwrap();
                                b_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                            }
                        }
                        b_ms.sort_by(|a, b| a.total_cmp(b));
                        f_ms.sort_by(|a, b| a.total_cmp(b));
                        let b_med = b_ms[rounds / 2];
                        let f_med = f_ms[rounds / 2];
                        eprintln!(
                            "[Wave38A Train R{run} {mode_label:7} B={bs:3} N={bn:2}] base={:.2}/{:.2}ms -> w38a={:.2}/{:.2}ms (min {:.2}x, med {:.2}x, {:.0} s/s)",
                            b_ms[0],
                            b_med,
                            f_ms[0],
                            f_med,
                            b_ms[0] / f_ms[0],
                            b_med / f_med,
                            (bs as f64) * 1000.0 / f_med,
                        );
                    }

                    // --- Pure Inference A/B (plain Wgpu<f32, i32>) ---
                    let m_inf = m_w38a.as_ref().unwrap().valid();
                    let ent_i = ent_t.inner();
                    let mask_i = mask_t.inner();
                    let pair_i = pair_t.inner();
                    let goal_i = goal_t.inner();
                    let act_i = act_t.inner();
                    let ai_i = ai_t.inner();
                    let ti_i = ti_t.inner();

                    for &fl in &[false, true] {
                        cortex_nn::v4_burn::set_wgpu_flash_attn_switch(fl);
                        for _ in 0..2 {
                            let o = m_inf.forward(ent_i.clone(), mask_i.clone(), pair_i.clone(), Some(goal_i.clone()), act_i.clone(), ai_i.clone(), ti_i.clone());
                            std::hint::black_box(&o.policy_q.policy_logits);
                        }
                    }
                    WgpuInf::sync(dev).expect("sync infer warmup");

                    for run in 1..=2usize {
                        let rounds = 6usize;
                        let mut b_ms = Vec::with_capacity(rounds);
                        let mut f_ms = Vec::with_capacity(rounds);
                        for r in 0..rounds {
                            let base_first = (r + run).is_multiple_of(2);
                            if base_first {
                                cortex_nn::v4_burn::set_wgpu_flash_attn_switch(false);
                                WgpuInf::sync(dev).unwrap();
                                let t0 = Instant::now();
                                let o = m_inf.forward(ent_i.clone(), mask_i.clone(), pair_i.clone(), Some(goal_i.clone()), act_i.clone(), ai_i.clone(), ti_i.clone());
                                std::hint::black_box(&o.policy_q.policy_logits);
                                WgpuInf::sync(dev).unwrap();
                                b_ms.push(t0.elapsed().as_secs_f64() * 1e3);

                                cortex_nn::v4_burn::set_wgpu_flash_attn_switch(true);
                                WgpuInf::sync(dev).unwrap();
                                let t1 = Instant::now();
                                let o = m_inf.forward(ent_i.clone(), mask_i.clone(), pair_i.clone(), Some(goal_i.clone()), act_i.clone(), ai_i.clone(), ti_i.clone());
                                std::hint::black_box(&o.policy_q.policy_logits);
                                WgpuInf::sync(dev).unwrap();
                                f_ms.push(t1.elapsed().as_secs_f64() * 1e3);
                            } else {
                                cortex_nn::v4_burn::set_wgpu_flash_attn_switch(true);
                                WgpuInf::sync(dev).unwrap();
                                let t1 = Instant::now();
                                let o = m_inf.forward(ent_i.clone(), mask_i.clone(), pair_i.clone(), Some(goal_i.clone()), act_i.clone(), ai_i.clone(), ti_i.clone());
                                std::hint::black_box(&o.policy_q.policy_logits);
                                WgpuInf::sync(dev).unwrap();
                                f_ms.push(t1.elapsed().as_secs_f64() * 1e3);

                                cortex_nn::v4_burn::set_wgpu_flash_attn_switch(false);
                                WgpuInf::sync(dev).unwrap();
                                let t0 = Instant::now();
                                let o = m_inf.forward(ent_i.clone(), mask_i.clone(), pair_i.clone(), Some(goal_i.clone()), act_i.clone(), ai_i.clone(), ti_i.clone());
                                std::hint::black_box(&o.policy_q.policy_logits);
                                WgpuInf::sync(dev).unwrap();
                                b_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                            }
                        }
                        b_ms.sort_by(|a, b| a.total_cmp(b));
                        f_ms.sort_by(|a, b| a.total_cmp(b));
                        let b_med = b_ms[rounds / 2];
                        let f_med = f_ms[rounds / 2];
                        eprintln!(
                            "[Wave38A Infer R{run} {mode_label:7} B={bs:3} N={bn:2}] base={:.2}/{:.2}ms -> w38a={:.2}/{:.2}ms (min {:.2}x, med {:.2}x, {:.0} s/s)",
                            b_ms[0],
                            b_med,
                            f_ms[0],
                            f_med,
                            b_ms[0] / f_ms[0],
                            b_med / f_med,
                            (bs as f64) * 1000.0 / f_med,
                        );
                    }
                    assert!(m_w38a.as_ref().unwrap().flatten_weights().iter().all(|x| x.is_finite()));
                }
            }
        }
    }

    #[test]
    #[ignore = "Wave 38A: Separate-process VRAM probe for B=512 N=64 V4Model 192x3 (set W38A_FLASH=0|1); run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_wave38a_vram_probe() {
        use burn_autodiff::checkpoint::strategy::NoCheckpointing;
        use burn_core::tensor::backend::Backend;
        use cortex_nn::masked_t2_kl_loss;

        type WgpuB = Autodiff<Wgpu<f32, i32>, NoCheckpointing>;

        let _guard = WgpuElemwiseGuard;
        let flash_on = std::env::var("W38A_FLASH").map(|v| v != "0").unwrap_or(true);
        let smolgen = std::env::var("W38A_SMOLGEN").map(|v| v == "1").unwrap_or(false);
        cortex_nn::v4_burn::set_wgpu_elemwise_switches(true, true);
        cortex_nn::v4_burn::set_wgpu_flash_attn_switch(flash_on);

        let hw = init_and_verify_real_wgpu_gpu();
        let dev = &hw.device;
        let cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
        let opt_cfg = V4FusedAdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_max_grad_norm(Some(1.0))
            .with_ema_decay(Some(0.995));
        let (bs, bn, ba) = (512usize, 64usize, 16usize);
        let mut rng = SplitMix64::new(38_999);
        let codes: Vec<i32> = (0..bs * bn * bn)
            .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
            .collect();
        let pair_t = Tensor::<WgpuB, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), dev);
        let ent_t = Tensor::<WgpuB, 3>::from_data(
            TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
            dev,
        );
        let mask_t = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
        let goal_t = Tensor::<WgpuB, 2>::from_data(
            TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
            dev,
        );
        let act_t = Tensor::<WgpuB, 3>::from_data(
            TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
            dev,
        );
        let ai_t = Tensor::<WgpuB, 2, Int>::from_data(
            TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
            dev,
        );
        let ti_t = Tensor::<WgpuB, 2, Int>::from_data(
            TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
            dev,
        );
        let t_pol = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
        let a_mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

        let mut model = V4Model::<WgpuB>::new(cfg, dev);
        let mut opt = opt_cfg.init::<WgpuB>();
        for _ in 0..3 {
            let o = model.forward(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                ai_t.clone(),
                ti_t.clone(),
            );
            let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                + o.value.hl_logits.mean()
                + o.policy_q.sibling_q.mean();
            let g = l.backward();
            model = opt.step(4e-4, model, g);
            WgpuB::sync(dev).unwrap();
        }
        let client = <burn_wgpu::WgpuRuntime as cubecl::prelude::Runtime>::client(dev);
        let mem = client.memory_usage().expect("wgpu memory_usage");
        let reserved_mib = mem.bytes_reserved as f64 / (1024.0 * 1024.0);
        let in_use_mib = mem.bytes_in_use as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[Wave38A VRAM Probe] flash_on={flash_on} smolgen={smolgen} B={bs} N={bn} cubecl_reserved={reserved_mib:.1} MiB cubecl_in_use={in_use_mib:.1} MiB allocs={} | finite={}",
            mem.number_allocs,
            model.flatten_weights().iter().all(|x| x.is_finite())
        );
    }

    #[test]
    #[ignore = "Wave 39A: End-to-end WGPU Vulkan SPIR-V policy head + outside-trunk V4Model parity (A/N={1,15,16,31,32,63,64,70}, dup/OOB indices, all-masked, independent switches, 10-step AdamW+EMA vs WGPU-unfused & CPU); run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_wave39a_v4_model_and_10step_parity() {
        use burn_core::module::AutodiffModule;
        use cortex_nn::masked_t2_kl_loss;

        type CpuB = Autodiff<NdArray<f32>>;
        type WgpuB = Autodiff<Wgpu<f32, i32>>;

        let _guard = WgpuElemwiseGuard;
        cortex_nn::v4_burn::set_wgpu_elemwise_switches(true, true);
        cortex_nn::v4_burn::set_wgpu_flash_attn_switch(true);
        let hw = init_and_verify_real_wgpu_gpu();
        let wdev = &hw.device;
        let cdev = burn_ndarray::NdArrayDevice::default();

        let opt_cfg = V4FusedAdamWConfig::new()
            .with_beta1(0.9)
            .with_beta2(0.999)
            .with_eps(1e-8)
            .with_weight_decay(1e-4)
            .with_max_grad_norm(Some(1.0))
            .with_ema_decay(Some(0.99));

        // 1. A/N sweep across {1, 15, 16, 31, 32, 63, 64, 70} with duplicate & negative/OOB
        //    actor/target indices, all-masked rows, static & Smolgen, verifying independent
        //    switches (gather-only, xattn-only, row0+smolgen-only, all-on vs all-off & CPU).
        let sweep_cases: &[(&str, V4Config, usize, usize, usize, bool, u64)] = &[
            (
                "an_1x1_static_allmask",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                    .with_smolgen(false),
                2,
                1,
                1,
                true,
                39_101,
            ),
            (
                "an_15x16_smolgen",
                V4Config::for_domain(12, 10, 6, 16, 64, 2, 2, 128, 32).with_smolgen(true),
                2,
                15,
                16,
                false,
                39_102,
            ),
            (
                "an_16x31_static",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                    .with_smolgen(false),
                2,
                16,
                31,
                false,
                39_103,
            ),
            (
                "an_31x32_smolgen_allmask",
                V4Config::for_domain(12, 10, 6, 48, 64, 2, 2, 128, 32).with_smolgen(true),
                2,
                31,
                32,
                true,
                39_104,
            ),
            (
                "an_32x63_smolgen",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                    .with_smolgen(true),
                2,
                32,
                63,
                false,
                39_105,
            ),
            (
                "an_63x64_static_allmask",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                    .with_smolgen(false),
                2,
                63,
                64,
                true,
                39_106,
            ),
            (
                "an_64x16_smolgen",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                    .with_smolgen(true),
                2,
                64,
                16,
                false,
                39_107,
            ),
            (
                "an_70x70_fallback_smolgen",
                V4Config::for_domain(12, 10, 6, PAIR_BUCKETS_TACTICAL, 64, 2, 2, 128, 32)
                    .with_smolgen(true),
                2,
                70,
                70,
                false,
                39_108,
            ),
        ];

        for &(label, cfg, b, n, a, all_mask_b0, seed) in sweep_cases {
            let init_flat = make_v4_net_with_active_film(cfg, seed).weights().to_vec();
            let mut rng = SplitMix64::new(seed ^ 0xA5A5);
            let ent_v: Vec<f32> = (0..b * n * cfg.entity_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let mut mask_v = vec![1.0f32; b * n];
            for bi in 0..b {
                if all_mask_b0 && bi == 0 {
                    for j in 0..n {
                        mask_v[bi * n + j] = 0.0;
                    }
                } else if n >= 2 {
                    mask_v[bi * n + (n - 1)] = 0.0;
                }
            }
            let code_mod = if cfg.pair_buckets == PAIR_BUCKETS_TACTICAL {
                PAIR_JOINT_COUNT_TACTICAL as u64
            } else {
                cfg.pair_buckets as u64
            };
            let pair_v: Vec<i32> = (0..b * n * n)
                .map(|_| (rng.next_u64() % code_mod) as i32)
                .collect();
            let goal_v: Vec<f32> = (0..b * cfg.goal_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let act_v: Vec<f32> = (0..b * a * cfg.action_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let ai_v: Vec<i32> = (0..b * a)
                .map(|k| {
                    if k % 7 == 0 {
                        -1
                    } else if k % 11 == 0 {
                        (n as i32) + 3
                    } else if k % 4 == 0 {
                        0
                    } else {
                        (k % n) as i32
                    }
                })
                .collect();
            let ti_v: Vec<i32> = (0..b * a)
                .map(|k| {
                    if k % 6 == 0 {
                        -5
                    } else if k % 13 == 0 {
                        n as i32
                    } else if k % 5 == 0 {
                        (n - 1) as i32
                    } else {
                        ((k + 1) % n) as i32
                    }
                })
                .collect();
            let surv_w: Vec<f32> = (0..cfg.d_model * 3)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1)
                .collect();
            let surv_b: Vec<f32> = (0..3)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.05)
                .collect();

            #[allow(clippy::type_complexity)]
            let run_wgpu = |g_on: bool, x_on: bool, r_on: bool| -> (Vec<f32>, Vec<f32>, Vec<(String, Vec<f32>)>) {
                cortex_nn::v4_burn::set_wgpu_policy_switches(g_on, x_on, r_on);
                let mut m = V4Model::<WgpuB>::new(cfg, wdev)
                    .load_weights_from_flat(&init_flat, wdev)
                    .unwrap();
                set_deterministic_survival_head(&mut m, &surv_w, &surv_b, wdev);
                let ent = Tensor::<WgpuB, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, cfg.entity_dim]), wdev);
                let mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
                let pair = Tensor::<WgpuB, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), wdev);
                let goal = Tensor::<WgpuB, 2>::from_data(TensorData::new(goal_v.clone(), [b, cfg.goal_dim]), wdev);
                let act = Tensor::<WgpuB, 3>::from_data(TensorData::new(act_v.clone(), [b, a, cfg.action_dim]), wdev);
                let ai = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), wdev);
                let ti = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), wdev);

                let o = m.forward(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                let mut fwd = o.policy_q.policy_logits.clone().inner().into_data().to_vec::<f32>().unwrap();
                fwd.extend(o.policy_q.sibling_q.clone().inner().into_data().to_vec::<f32>().unwrap());
                fwd.extend(o.value.hl_logits.clone().inner().into_data().to_vec::<f32>().unwrap());
                let ov = m
                    .valid()
                    .forward(ent.inner(), mask.inner(), pair.inner(), Some(goal.inner()), act.inner(), ai.inner(), ti.inner());
                let mut val = ov.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
                val.extend(ov.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap());
                val.extend(ov.value.hl_logits.into_data().to_vec::<f32>().unwrap());

                let loss = o.policy_q.policy_logits.powf_scalar(2.0).mean()
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
                let g = loss.backward();
                let grads = collect_all_grads_with_smolgen(&m, &g);
                (fwd, val, grads)
            };

            let (fwd_u, val_u, grads_u) = run_wgpu(false, false, false);
            let (fwd_f, val_f, grads_f) = run_wgpu(true, true, true);

            // Verify independent switches on representative Smolgen case (`an_64x16_smolgen`).
            if label == "an_64x16_smolgen" {
                for &(sw_name, g_on, x_on, r_on) in &[
                    ("gather-only", true, false, false),
                    ("xattn-only", false, true, false),
                    ("row0+smolgen-only", false, false, true),
                ] {
                    let (fs, vs, gs) = run_wgpu(g_on, x_on, r_on);
                    let ef = max_abs_diff(&fs, &fwd_u);
                    let ev = max_abs_diff(&vs, &val_u);
                    let (eg, wg, _) = compare_grads(&gs, &grads_u);
                    eprintln!("[Wave39A Switch {sw_name:18}] fwd={ef:.2e} val={ev:.2e} grad={eg:.2e} ({wg})");
                    assert!(ef < 2e-4 && ev < 2e-4 && eg < 2e-4);
                }
            }

            let mut mc = V4Model::<CpuB>::new(cfg, &cdev)
                .load_weights_from_flat(&init_flat, &cdev)
                .unwrap();
            set_deterministic_survival_head(&mut mc, &surv_w, &surv_b, &cdev);
            let oc = mc.forward(
                Tensor::<CpuB, 3>::from_data(TensorData::new(ent_v, [b, n, cfg.entity_dim]), &cdev),
                Tensor::<CpuB, 2>::from_data(TensorData::new(mask_v, [b, n]), &cdev),
                Tensor::<CpuB, 3, Int>::from_data(TensorData::new(pair_v, [b, n, n]), &cdev),
                Some(Tensor::<CpuB, 2>::from_data(TensorData::new(goal_v, [b, cfg.goal_dim]), &cdev)),
                Tensor::<CpuB, 3>::from_data(TensorData::new(act_v, [b, a, cfg.action_dim]), &cdev),
                Tensor::<CpuB, 2, Int>::from_data(TensorData::new(ai_v, [b, a]), &cdev),
                Tensor::<CpuB, 2, Int>::from_data(TensorData::new(ti_v, [b, a]), &cdev),
            );
            let mut fwd_c = oc.policy_q.policy_logits.clone().inner().into_data().to_vec::<f32>().unwrap();
            fwd_c.extend(oc.policy_q.sibling_q.clone().inner().into_data().to_vec::<f32>().unwrap());
            fwd_c.extend(oc.value.hl_logits.clone().inner().into_data().to_vec::<f32>().unwrap());
            let lc = oc.policy_q.policy_logits.powf_scalar(2.0).mean()
                + oc.value.hl_logits.powf_scalar(2.0).mean()
                + oc.policy_q.sibling_q.powf_scalar(2.0).mean()
                + mc.forward_survival(oc.tokens).powf_scalar(2.0).mean();
            let gc = lc.backward();
            let grads_c = collect_all_grads_with_smolgen(&mc, &gc);

            let fwd_fu = max_abs_diff(&fwd_f, &fwd_u);
            let val_fu = max_abs_diff(&val_f, &val_u);
            let fwd_fc = max_abs_diff(&fwd_f, &fwd_c);
            let (grad_fu, worst_fu, _) = compare_grads(&grads_f, &grads_u);
            let (grad_fc, worst_fc, _) = compare_grads(&grads_f, &grads_c);

            eprintln!(
                "[Wave39A Sweep {label:26}] vs WGPU-unfused: fwd={fwd_fu:.2e} val={val_fu:.2e} grad={grad_fu:.2e} ({worst_fu}) | vs CPU: fwd={fwd_fc:.2e} grad={grad_fc:.2e} ({worst_fc})"
            );
            assert!(fwd_fu < 2e-4, "[{label}] fwd_fu={fwd_fu:.2e}");
            assert!(val_fu < 2e-4, "[{label}] val_fu={val_fu:.2e}");
            assert!(grad_fu < 2e-4, "[{label}] grad_fu={grad_fu:.2e} ({worst_fu})");
            assert!(fwd_fc < 5e-4, "[{label}] fwd_fc={fwd_fc:.2e}");
            assert!(grad_fc < 5e-4, "[{label}] grad_fc={grad_fc:.2e} ({worst_fc})");
        }

        // 2. 10-step V4FusedAdamW + EMA parity on tactical_192x3 (static & Smolgen, N=32/64, A=16/32).
        let cases_10: &[(&str, V4Config, usize, usize, usize, u64)] = &[
            ("tact192_static_n32_a16", V4Config::tactical_192x3().with_smolgen(false), 4, 32, 16, 39_201),
            ("tact192_smolgen_n32_a32", V4Config::tactical_192x3().with_smolgen(true), 4, 32, 32, 39_202),
            ("tact192_static_n64_a16", V4Config::tactical_192x3().with_smolgen(false), 2, 64, 16, 39_203),
            ("tact192_smolgen_n64_a32", V4Config::tactical_192x3().with_smolgen(true), 2, 64, 32, 39_204),
        ];

        let mae = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
        };

        for &(label, cfg, b, n, a, seed) in cases_10 {
            let init_flat = make_v4_net_with_active_film(cfg, seed).weights().to_vec();
            let mut rng = SplitMix64::new(seed ^ 0x5A5A);
            let ent_v: Vec<f32> = (0..b * n * cfg.entity_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let mut mask_v = vec![1.0f32; b * n];
            for bi in 0..b {
                mask_v[bi * n + (n - 1)] = 0.0;
            }
            let pair_v: Vec<i32> = (0..b * n * n)
                .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                .collect();
            let goal_v: Vec<f32> = (0..b * cfg.goal_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let act_v: Vec<f32> = (0..b * a * cfg.action_dim)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5)
                .collect();
            let ai_v: Vec<i32> = (0..b * a)
                .map(|k| if k % 9 == 0 { -1 } else { (k % (n - 1)) as i32 })
                .collect();
            let ti_v: Vec<i32> = (0..b * a)
                .map(|k| if k % 7 == 0 { (n as i32) + 1 } else { ((k + 2) % (n - 1)) as i32 })
                .collect();
            let t_pol_v: Vec<f32> = (0..b * a).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let a_mask_v = vec![1.0f32; b * a];
            let surv_w: Vec<f32> = (0..cfg.d_model * 3)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1)
                .collect();
            let surv_b: Vec<f32> = (0..3)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.05)
                .collect();

            #[allow(clippy::type_complexity)]
            let run_10 = |fused_on: bool| -> (Vec<f32>, Vec<(String, Vec<f32>)>, Vec<f32>, Vec<f32>, f32) {
                cortex_nn::v4_burn::set_wgpu_policy_switches(fused_on, fused_on, fused_on);
                let mut m = V4Model::<WgpuB>::new(cfg, wdev)
                    .load_weights_from_flat(&init_flat, wdev)
                    .unwrap();
                set_deterministic_survival_head(&mut m, &surv_w, &surv_b, wdev);
                let mut opt = opt_cfg.init::<WgpuB>();

                let ent = Tensor::<WgpuB, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, cfg.entity_dim]), wdev);
                let mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), wdev);
                let pair = Tensor::<WgpuB, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), wdev);
                let goal = Tensor::<WgpuB, 2>::from_data(TensorData::new(goal_v.clone(), [b, cfg.goal_dim]), wdev);
                let act = Tensor::<WgpuB, 3>::from_data(TensorData::new(act_v.clone(), [b, a, cfg.action_dim]), wdev);
                let ai = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(ai_v.clone(), [b, a]), wdev);
                let ti = Tensor::<WgpuB, 2, Int>::from_data(TensorData::new(ti_v.clone(), [b, a]), wdev);
                let t_pol = Tensor::<WgpuB, 2>::from_data(TensorData::new(t_pol_v.clone(), [b, a]), wdev);
                let a_mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(a_mask_v.clone(), [b, a]), wdev);

                let o0 = m.forward(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                let fwd0 = o0.policy_q.policy_logits.clone().inner().into_data().to_vec::<f32>().unwrap();
                let l0 = masked_t2_kl_loss(o0.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o0.value.hl_logits.powf_scalar(2.0).mean()
                    + o0.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + m.forward_survival(o0.tokens).powf_scalar(2.0).mean();
                let g0 = l0.backward();
                let grads0 = collect_all_grads_with_smolgen(&m, &g0);
                m = opt.step(5e-4, m, g0);

                let mut loss9 = 0.0f32;
                for step in 1..10 {
                    let o = m.forward(ent.clone(), mask.clone(), pair.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                        + m.forward_survival(o.tokens).powf_scalar(2.0).mean();
                    if step == 9 {
                        loss9 = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                    }
                    let g = l.backward();
                    m = opt.step(5e-4, m, g);
                }
                (fwd0, grads0, m.flatten_weights(), opt.ema_weights_flat(&m), loss9)
            };

            let (fwd_f, grads_f, w10_f, ema10_f, loss9_f) = run_10(true);
            let (fwd_u, grads_u, w10_u, ema10_u, loss9_u) = run_10(false);

            let mut mc = V4Model::<CpuB>::new(cfg, &cdev)
                .load_weights_from_flat(&init_flat, &cdev)
                .unwrap();
            set_deterministic_survival_head(&mut mc, &surv_w, &surv_b, &cdev);
            let mut opt_c = opt_cfg.init::<CpuB>();
            let ent_c = Tensor::<CpuB, 3>::from_data(TensorData::new(ent_v, [b, n, cfg.entity_dim]), &cdev);
            let mask_c = Tensor::<CpuB, 2>::from_data(TensorData::new(mask_v, [b, n]), &cdev);
            let pair_c = Tensor::<CpuB, 3, Int>::from_data(TensorData::new(pair_v, [b, n, n]), &cdev);
            let goal_c = Tensor::<CpuB, 2>::from_data(TensorData::new(goal_v, [b, cfg.goal_dim]), &cdev);
            let act_c = Tensor::<CpuB, 3>::from_data(TensorData::new(act_v, [b, a, cfg.action_dim]), &cdev);
            let ai_c = Tensor::<CpuB, 2, Int>::from_data(TensorData::new(ai_v, [b, a]), &cdev);
            let ti_c = Tensor::<CpuB, 2, Int>::from_data(TensorData::new(ti_v, [b, a]), &cdev);
            let t_pol_c = Tensor::<CpuB, 2>::from_data(TensorData::new(t_pol_v, [b, a]), &cdev);
            let a_mask_c = Tensor::<CpuB, 2>::from_data(TensorData::new(a_mask_v, [b, a]), &cdev);
            let o0c = mc.forward(ent_c.clone(), mask_c.clone(), pair_c.clone(), Some(goal_c.clone()), act_c.clone(), ai_c.clone(), ti_c.clone());
            let fwd_c = o0c.policy_q.policy_logits.clone().inner().into_data().to_vec::<f32>().unwrap();
            let l0c = masked_t2_kl_loss(o0c.policy_q.policy_logits, t_pol_c.clone(), a_mask_c.clone(), 2.0)
                + o0c.value.hl_logits.powf_scalar(2.0).mean()
                + o0c.policy_q.sibling_q.powf_scalar(2.0).mean()
                + mc.forward_survival(o0c.tokens).powf_scalar(2.0).mean();
            let g0c = l0c.backward();
            let grads_c = collect_all_grads_with_smolgen(&mc, &g0c);
            mc = opt_c.step(5e-4, mc, g0c);
            let mut loss9_c = 0.0f32;
            for step in 1..10 {
                let o = mc.forward(ent_c.clone(), mask_c.clone(), pair_c.clone(), Some(goal_c.clone()), act_c.clone(), ai_c.clone(), ti_c.clone());
                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol_c.clone(), a_mask_c.clone(), 2.0)
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean()
                    + mc.forward_survival(o.tokens).powf_scalar(2.0).mean();
                if step == 9 {
                    loss9_c = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                }
                let g = l.backward();
                mc = opt_c.step(5e-4, mc, g);
            }

            let fwd_fu = max_abs_diff(&fwd_f, &fwd_u);
            let (grad_fu, worst_fu, _) = compare_grads(&grads_f, &grads_u);
            let w10_fu_mae = mae(&w10_f, &w10_u);
            let ema10_fu_mae = mae(&ema10_f, &ema10_u);
            let loss9_fu = (loss9_f - loss9_u).abs();

            let fwd_fc = max_abs_diff(&fwd_f, &fwd_c);
            let (grad_fc, worst_fc, _) = compare_grads(&grads_f, &grads_c);
            let w10_fc_mae = mae(&w10_f, &mc.flatten_weights());
            let ema10_fc_mae = mae(&ema10_f, &opt_c.ema_weights_flat(&mc));
            let loss9_fc = (loss9_f - loss9_c).abs();

            eprintln!(
                "[Wave39A 10-step {label}] device=({}) | vs WGPU-unfused: fwd={fwd_fu:.2e} grad={grad_fu:.2e} ({worst_fu}) loss9={loss9_fu:.2e} w10_mae={w10_fu_mae:.2e} ema10_mae={ema10_fu_mae:.2e} | vs CPU: fwd={fwd_fc:.2e} grad={grad_fc:.2e} ({worst_fc}) loss9={loss9_fc:.2e} w10_mae={w10_fc_mae:.2e} ema10_mae={ema10_fc_mae:.2e}",
                hw.adapter_desc
            );
            assert!(fwd_fu < 2e-4, "[{label}] fwd_fu={fwd_fu:.2e}");
            assert!(grad_fu < 2e-4, "[{label}] grad_fu={grad_fu:.2e} ({worst_fu})");
            assert!(loss9_fu < 2e-4, "[{label}] loss9_fu={loss9_fu:.2e}");
            assert!(w10_fu_mae < 2e-5, "[{label}] w10_fu_mae={w10_fu_mae:.2e}");
            assert!(ema10_fu_mae < 2e-5, "[{label}] ema10_fu_mae={ema10_fu_mae:.2e}");
            assert!(fwd_fc < 5e-4, "[{label}] fwd_fc={fwd_fc:.2e}");
            assert!(grad_fc < 5e-4, "[{label}] grad_fc={grad_fc:.2e} ({worst_fc})");
            assert!(loss9_fc < 5e-4, "[{label}] loss9_fc={loss9_fc:.2e}");
            assert!(w10_fc_mae < 5e-5, "[{label}] w10_fc_mae={w10_fc_mae:.2e}");
            assert!(ema10_fc_mae < 5e-5, "[{label}] ema10_fc_mae={ema10_fc_mae:.2e}");
        }
    }

    #[test]
    #[ignore = "Wave 39A: 2-run synced interleaved WGPU Vulkan SPIR-V A/B benchmark (W38A base vs Part A1 Policy vs Part A1+A2 row0+smolgen across V4Model 192x3 B=128,512 x N=16,32,64 x A=16,32, static & smolgen, train + infer); run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_wave39a_ab_bench() {
        use std::time::Instant;

        use burn_autodiff::checkpoint::strategy::NoCheckpointing;
        use burn_core::module::AutodiffModule;
        use burn_core::tensor::backend::Backend;
        use cortex_nn::masked_t2_kl_loss;

        type WgpuB = Autodiff<Wgpu<f32, i32>, NoCheckpointing>;
        type WgpuInf = Wgpu<f32, i32>;

        let _guard = WgpuElemwiseGuard;
        cortex_nn::v4_burn::set_wgpu_elemwise_switches(true, true);
        cortex_nn::v4_burn::set_wgpu_flash_attn_switch(true);
        let hw = init_and_verify_real_wgpu_gpu();
        let dev = &hw.device;
        let opt_cfg = V4FusedAdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_max_grad_norm(Some(1.0))
            .with_ema_decay(Some(0.995));

        eprintln!(
            "[Wave39A WGPU A/B Bench] device=({}) | spirv_compiler={} | note=NVIDIA Vulkan adapter only (never implies AMD ROCm or CUDA)",
            hw.adapter_desc,
            core::any::type_name::<burn_wgpu::VkSpirvCompiler>(),
        );

        let configs: &[(&str, V4Config)] = &[
            ("static", V4Config::tactical_192x3().with_smolgen(false)),
            ("smolgen", V4Config::tactical_192x3().with_smolgen(true)),
        ];

        for &(mode_label, cfg) in configs {
            for &bs in &[128usize, 512] {
                for &bn in &[16usize, 32, 64] {
                    for &ba in &[16usize, 32] {
                        let mut rng = SplitMix64::new(39_500 + (bs as u64) * 41 + (bn as u64) * 7 + ba as u64);
                        let codes: Vec<i32> = (0..bs * bn * bn)
                            .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                            .collect();
                        let pair_t = Tensor::<WgpuB, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), dev);
                        let ent_t = Tensor::<WgpuB, 3>::from_data(
                            TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
                            dev,
                        );
                        let mask_t = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
                        let goal_t = Tensor::<WgpuB, 2>::from_data(
                            TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
                            dev,
                        );
                        let act_t = Tensor::<WgpuB, 3>::from_data(
                            TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
                            dev,
                        );
                        let ai_t = Tensor::<WgpuB, 2, Int>::from_data(
                            TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                            dev,
                        );
                        let ti_t = Tensor::<WgpuB, 2, Int>::from_data(
                            TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                            dev,
                        );
                        let t_pol = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
                        let a_mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

                        // 3-way interleaved A/B:
                        //   0 = W38A base (gather=F, xattn=F, row0+smolgen=F)
                        //   1 = Part A1   (gather=T, xattn=T, row0+smolgen=F)
                        //   2 = Part A1+2 (gather=T, xattn=T, row0+smolgen=T)
                        let switches_3 = [(false, false, false), (true, true, false), (true, true, true)];
                        let mut models: [Option<V4Model<WgpuB>>; 3] = [
                            Some(V4Model::<WgpuB>::new(cfg, dev)),
                            Some(V4Model::<WgpuB>::new(cfg, dev)),
                            Some(V4Model::<WgpuB>::new(cfg, dev)),
                        ];
                        let mut opts = [
                            opt_cfg.init::<WgpuB>(),
                            opt_cfg.init::<WgpuB>(),
                            opt_cfg.init::<WgpuB>(),
                        ];

                        for _ in 0..2 {
                            for (mi, &(g, x, r)) in switches_3.iter().enumerate() {
                                cortex_nn::v4_burn::set_wgpu_policy_switches(g, x, r);
                                let m = models[mi].take().unwrap();
                                let o = m.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                    + o.value.hl_logits.mean()
                                    + o.policy_q.sibling_q.mean();
                                let grad = l.backward();
                                models[mi] = Some(opts[mi].step(4e-4, m, grad));
                            }
                        }
                        WgpuB::sync(dev).expect("sync train warmup");

                        for run in 1..=2usize {
                            let rounds = 5usize;
                            let mut ms: [Vec<f64>; 3] = [
                                Vec::with_capacity(rounds),
                                Vec::with_capacity(rounds),
                                Vec::with_capacity(rounds),
                            ];
                            for r in 0..rounds {
                                for step_i in 0..3usize {
                                    let mi = (r + run + step_i) % 3;
                                    let (g, x, rs) = switches_3[mi];
                                    cortex_nn::v4_burn::set_wgpu_policy_switches(g, x, rs);
                                    WgpuB::sync(dev).unwrap();
                                    let t0 = Instant::now();
                                    let m = models[mi].take().unwrap();
                                    let o = m.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                        + o.value.hl_logits.mean()
                                        + o.policy_q.sibling_q.mean();
                                    let grad = l.backward();
                                    models[mi] = Some(opts[mi].step(4e-4, m, grad));
                                    WgpuB::sync(dev).unwrap();
                                    ms[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                                }
                            }
                            for v in &mut ms {
                                v.sort_by(|a, b| a.total_cmp(b));
                            }
                            let med0 = ms[0][rounds / 2];
                            let med1 = ms[1][rounds / 2];
                            let med2 = ms[2][rounds / 2];
                            eprintln!(
                                "[Wave39A Train R{run} {mode_label:7} B={bs:3} N={bn:2} A={ba:2}] base={:.2}/{:.2}ms | A1={:.2}/{:.2}ms ({:.2}x) | A1+A2={:.2}/{:.2}ms ({:.2}x, A2/A1={:.3}x, {:.0} s/s)",
                                ms[0][0], med0,
                                ms[1][0], med1, med0 / med1,
                                ms[2][0], med2, med0 / med2, med1 / med2,
                                (bs as f64) * 1000.0 / med2,
                            );
                        }

                        // Pure Inference A/B (plain Wgpu<f32, i32>)
                        let m_inf = models[2].as_ref().unwrap().valid();
                        let ent_i = ent_t.inner();
                        let mask_i = mask_t.inner();
                        let pair_i = pair_t.inner();
                        let goal_i = goal_t.inner();
                        let act_i = act_t.inner();
                        let ai_i = ai_t.inner();
                        let ti_i = ti_t.inner();

                        for &(g, x, r) in &switches_3 {
                            cortex_nn::v4_burn::set_wgpu_policy_switches(g, x, r);
                            for _ in 0..2 {
                                let o = m_inf.forward(ent_i.clone(), mask_i.clone(), pair_i.clone(), Some(goal_i.clone()), act_i.clone(), ai_i.clone(), ti_i.clone());
                                std::hint::black_box(&o.policy_q.policy_logits);
                            }
                        }
                        WgpuInf::sync(dev).expect("sync infer warmup");

                        for run in 1..=2usize {
                            let rounds = 6usize;
                            let mut ms: [Vec<f64>; 3] = [
                                Vec::with_capacity(rounds),
                                Vec::with_capacity(rounds),
                                Vec::with_capacity(rounds),
                            ];
                            for r in 0..rounds {
                                for step_i in 0..3usize {
                                    let mi = (r + run + step_i) % 3;
                                    let (g, x, rs) = switches_3[mi];
                                    cortex_nn::v4_burn::set_wgpu_policy_switches(g, x, rs);
                                    WgpuInf::sync(dev).unwrap();
                                    let t0 = Instant::now();
                                    let o = m_inf.forward(ent_i.clone(), mask_i.clone(), pair_i.clone(), Some(goal_i.clone()), act_i.clone(), ai_i.clone(), ti_i.clone());
                                    std::hint::black_box(&o.policy_q.policy_logits);
                                    WgpuInf::sync(dev).unwrap();
                                    ms[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                                }
                            }
                            for v in &mut ms {
                                v.sort_by(|a, b| a.total_cmp(b));
                            }
                            let med0 = ms[0][rounds / 2];
                            let med1 = ms[1][rounds / 2];
                            let med2 = ms[2][rounds / 2];
                            eprintln!(
                                "[Wave39A Infer R{run} {mode_label:7} B={bs:3} N={bn:2} A={ba:2}] base={:.2}/{:.2}ms | A1={:.2}/{:.2}ms ({:.2}x) | A1+A2={:.2}/{:.2}ms ({:.2}x, A2/A1={:.3}x, {:.0} s/s)",
                                ms[0][0], med0,
                                ms[1][0], med1, med0 / med1,
                                ms[2][0], med2, med0 / med2, med1 / med2,
                                (bs as f64) * 1000.0 / med2,
                            );
                        }
                        assert!(models[2].as_ref().unwrap().flatten_weights().iter().all(|x| x.is_finite()));
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "Wave 39A: Separate-process VRAM probe for B=512 N=64 A=16 V4Model 192x3 (set W39A_POLICY=0|1 W39A_ROW0=0|1 W39A_SMOLGEN=0|1); run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_wave39a_vram_probe() {
        use burn_autodiff::checkpoint::strategy::NoCheckpointing;
        use burn_core::tensor::backend::Backend;
        use cortex_nn::masked_t2_kl_loss;

        type WgpuB = Autodiff<Wgpu<f32, i32>, NoCheckpointing>;

        let _guard = WgpuElemwiseGuard;
        let policy_on = std::env::var("W39A_POLICY").map(|v| v != "0").unwrap_or(true);
        let row0_on = std::env::var("W39A_ROW0").map(|v| v != "0").unwrap_or(true);
        let smolgen = std::env::var("W39A_SMOLGEN").map(|v| v == "1").unwrap_or(false);
        cortex_nn::v4_burn::set_wgpu_elemwise_switches(true, true);
        cortex_nn::v4_burn::set_wgpu_flash_attn_switch(true);
        cortex_nn::v4_burn::set_wgpu_policy_switches(policy_on, policy_on, row0_on);

        let hw = init_and_verify_real_wgpu_gpu();
        let dev = &hw.device;
        let cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
        let opt_cfg = V4FusedAdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_max_grad_norm(Some(1.0))
            .with_ema_decay(Some(0.995));
        let (bs, bn, ba) = (512usize, 64usize, 16usize);
        let mut rng = SplitMix64::new(39_999);
        let codes: Vec<i32> = (0..bs * bn * bn)
            .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
            .collect();
        let pair_t = Tensor::<WgpuB, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), dev);
        let ent_t = Tensor::<WgpuB, 3>::from_data(
            TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
            dev,
        );
        let mask_t = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), dev);
        let goal_t = Tensor::<WgpuB, 2>::from_data(
            TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
            dev,
        );
        let act_t = Tensor::<WgpuB, 3>::from_data(
            TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
            dev,
        );
        let ai_t = Tensor::<WgpuB, 2, Int>::from_data(
            TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
            dev,
        );
        let ti_t = Tensor::<WgpuB, 2, Int>::from_data(
            TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
            dev,
        );
        let t_pol = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), dev);
        let a_mask = Tensor::<WgpuB, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), dev);

        let mut model = V4Model::<WgpuB>::new(cfg, dev);
        let mut opt = opt_cfg.init::<WgpuB>();
        for _ in 0..3 {
            let o = model.forward(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                ai_t.clone(),
                ti_t.clone(),
            );
            let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                + o.value.hl_logits.mean()
                + o.policy_q.sibling_q.mean();
            let g = l.backward();
            model = opt.step(4e-4, model, g);
            WgpuB::sync(dev).unwrap();
        }
        let client = <burn_wgpu::WgpuRuntime as cubecl::prelude::Runtime>::client(dev);
        let mem = client.memory_usage().expect("wgpu memory_usage");
        let reserved_mib = mem.bytes_reserved as f64 / (1024.0 * 1024.0);
        let in_use_mib = mem.bytes_in_use as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[Wave39A VRAM Probe] policy_on={policy_on} row0_on={row0_on} smolgen={smolgen} B={bs} N={bn} A={ba} cubecl_reserved={reserved_mib:.1} MiB cubecl_in_use={in_use_mib:.1} MiB allocs={} | finite={}",
            mem.number_allocs,
            model.flatten_weights().iter().all(|x| x.is_finite())
        );
    }

    #[test]
    #[ignore = "Wave 37A: WGPU/Vulkan F32 DenseMlp (768->1344->32), SimBaFilmNet (96->64->48), & EntitySetSoftMoE parity across hazardous B={1,48,64,96,512,544} with poisoned VRAM; run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_wgpu_dense_factory_parity() {
        type WgpuB = Autodiff<Wgpu<f32, i32>>;

        let hw = init_and_verify_real_wgpu_gpu();
        let dev = &hw.device;
        let poison = || dense_factory_parity::poison_backend_vram::<WgpuB>(dev);

        dense_factory_parity::verify_f32_backend_vs_cpu::<WgpuB>(
            "WGPU",
            &hw.adapter_desc,
            dev,
            false,
            &poison,
        );
    }
}

#[cfg(feature = "gpu-cuda")]
mod cuda_parity {
    use super::*;

    use burn_cuda::{Cuda, CudaDevice};

    fn run_cuda_case(spec: CaseSpec) {
        type CudaB = Autodiff<Cuda<f32, i32>>;
        let device = CudaDevice::default();
        let fx = build_fixture(&spec);
        let cpu_ref = run_cpu_reference(&spec, &fx);
        let run1 = run_fixture_once::<CudaB>(&spec, &fx, &device, "cuda_r1");
        let run2 = run_fixture_once::<CudaB>(&spec, &fx, &device, "cuda_r2");
        compare_and_assert(
            "CUDA",
            "CudaDevice(0)",
            &spec,
            &fx.init_weights,
            &cpu_ref,
            &run1,
            &run2,
            false,
            true,
        );
    }

    #[test]
    #[ignore = "Requires NVIDIA CUDA GPU; run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_cuda_compact_g2_static_fp32_parity() {
        run_cuda_case(case_compact_g2());
    }

    #[test]
    #[ignore = "Requires NVIDIA CUDA GPU; run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_cuda_tact192_g1_static_fp32_parity() {
        run_cuda_case(case_tact192_g1());
    }

    #[test]
    #[ignore = "Wave 37A: CUDA F32 + BF16-cast DenseMlp (768->1344->32), SimBaFilmNet (96->64->48), & EntitySetSoftMoE P0 safety & parity across hazardous B={1,48,64,96,512,544} with NaN-poisoned VRAM; run with --ignored --nocapture --test-threads=1"]
    fn cross_vendor_cuda_dense_factory_and_legacy_p0_parity() {
        type CudaB = Autodiff<Cuda<f32, i32>>;

        let dev = CudaDevice::default();
        let poison = || dense_factory_parity::poison_backend_vram::<CudaB>(&dev);

        // 1. Full F32 parity (fwd, input/cond grads, every param grad, 3x V4FusedAdamW) with poisoned VRAM.
        dense_factory_parity::verify_f32_backend_vs_cpu::<CudaB>(
            "CUDA-F32",
            "CudaDevice(0)",
            &dev,
            true,
            &poison,
        );

        // 2. Full BF16-cast inputs & weights parity (fwd, input/cond grads, every param grad, 3x SGD) with poisoned VRAM.
        dense_factory_parity::verify_bf16_cuda_vs_cpu::<CudaB>(
            "CUDA-BF16",
            "CudaDevice(0)",
            &dev,
            &poison,
        );
    }
}

// ===========================================================================
// Wave 37A: Universal Factory (DenseMlp, SimBaFilmNet) & Legacy (EntitySetSoftMoE)
// cubek-matmul 0.2.0 GPU Safety & Cross-Vendor Runtime Parity
// ===========================================================================
mod dense_factory_parity {
    use super::*;

    pub(super) const HAZARDOUS_BATCHES: &[usize] = &[1, 48, 64, 96, 512, 544];
    const CPU_DEBUG_BATCHES: &[usize] = &[1, 48, 64];
    const MOE_N_ENT: usize = 8;
    const MOE_N_ACT: usize = 8;
    const BF16_SGD_LR: f32 = 1e-2;
    const FACTORY_OPT_STEPS: usize = 3;

    pub(super) fn itemforge_mlp_cfg() -> DenseConfig {
        DenseConfig {
            arch: DenseArch::MlpGelu,
            input_dim: 768,
            hidden_dim: 1344,
            output_dim: 32,
            cond_dim: 0,
            blocks: 1,
            schema_hash: DenseConfig::compute_schema_hash("wave37a_itemforge_mlp", 1),
        }
    }

    pub(super) fn codedungeon_simba_cfg() -> DenseConfig {
        DenseConfig {
            arch: DenseArch::SimBaFilm,
            input_dim: 96,
            hidden_dim: 64,
            output_dim: 48,
            cond_dim: 16,
            blocks: 2,
            schema_hash: DenseConfig::compute_schema_hash("wave37a_codedungeon_simba", 1),
        }
    }

    pub(super) fn legacy_moe_cfg() -> ModelConfig {
        ModelConfig {
            entity_dim: 48,
            action_dim: 32,
            goal_dim: 16,
            d_model: 48,
            num_heads: 3,
            num_experts: 2,
            value_bins: 16,
            num_aux_heads: 4,
            schema_hash: DenseConfig::compute_schema_hash("wave37a_legacy_moe", 1),
        }
    }

    fn gen_uniform(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
            .collect()
    }

    fn push_det_linear(rng: &mut SplitMix64, d_in: usize, d_out: usize, out: &mut Vec<f32>) {
        let scale = (1.0 / (d_in as f32)).sqrt().min(0.15);
        out.extend(gen_uniform(rng, d_in * d_out, scale));
        out.extend(gen_uniform(rng, d_out, 0.02));
    }

    fn push_det_ln(d: usize, out: &mut Vec<f32>) {
        out.extend(std::iter::repeat_n(1.0f32, d));
        out.extend(std::iter::repeat_n(0.0f32, d));
    }

    pub(super) fn gen_dense_mlp_weights(cfg: &DenseConfig, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        let mut w = Vec::with_capacity(cfg.param_count());
        for b_idx in 0..cfg.blocks {
            let d_in = if b_idx == 0 {
                cfg.input_dim
            } else {
                cfg.hidden_dim
            };
            push_det_linear(&mut rng, d_in, cfg.hidden_dim, &mut w);
        }
        push_det_linear(&mut rng, cfg.hidden_dim, cfg.output_dim, &mut w);
        assert_eq!(w.len(), cfg.param_count());
        w
    }

    pub(super) fn gen_simba_film_weights(cfg: &DenseConfig, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        let h = cfg.hidden_dim;
        let wide = 2 * h;
        let mut w = Vec::with_capacity(cfg.param_count());
        push_det_linear(&mut rng, cfg.input_dim, h, &mut w);
        if cfg.cond_dim > 0 {
            push_det_linear(&mut rng, cfg.cond_dim, wide, &mut w);
        }
        for _ in 0..cfg.blocks {
            push_det_ln(h, &mut w);
            push_det_linear(&mut rng, h, wide, &mut w);
            push_det_linear(&mut rng, wide, h, &mut w);
        }
        push_det_ln(h, &mut w);
        push_det_linear(&mut rng, h, cfg.output_dim, &mut w);
        assert_eq!(w.len(), cfg.param_count());
        w
    }

    pub(super) fn gen_legacy_moe_weights(cfg: ModelConfig, seed: u64) -> Vec<f32> {
        CpuNet::deterministic_init(cfg, seed)
            .expect("CpuNet::deterministic_init")
            .weights()
            .to_vec()
    }

    /// Contaminates a CubeCL GPU backend's VRAM allocator pool with NaN & huge floats so any
    /// unguarded `cubek-matmul` ghost K-stage OOB read immediately surfaces as NaN/Inf.
    #[allow(dead_code)]
    pub(super) fn poison_backend_vram<B: AutodiffBackend>(device: &B::Device) {
        let mut bufs = Vec::new();
        for &elems in &[65_536usize, 262_144, 1_048_576, 4_194_304] {
            let nan_t =
                Tensor::<B, 1>::from_data(TensorData::new(vec![f32::NAN; elems], [elems]), device);
            let big_t = Tensor::<B, 1>::from_data(
                TensorData::new(vec![1e30f32; elems], [elems]),
                device,
            );
            bufs.push(nan_t);
            bufs.push(big_t);
        }
        B::sync(device).expect("sync poison alloc");
        drop(bufs);
        B::sync(device).expect("sync poison free");
    }

    fn assert_all_finite(vals: &[f32], label: &str) {
        let non_finite = vals.iter().filter(|v| !v.is_finite()).count();
        if non_finite > 0 {
            let (idx, v) = vals
                .iter()
                .enumerate()
                .find(|(_, v)| !v.is_finite())
                .unwrap();
            panic!(
                "{label}: {non_finite}/{} non-finite values (first={v} at idx {idx})",
                vals.len()
            );
        }
    }

    fn max_abs_diff_finite(a: &[f32], b: &[f32], label: &str) -> (f32, f32) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        assert_all_finite(a, &format!("{label} (ref)"));
        assert_all_finite(b, &format!("{label} (got)"));
        let max_mag = a.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let err = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        (err, max_mag)
    }

    fn mae_finite(a: &[f32], b: &[f32], label: &str) -> f32 {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        assert_all_finite(a, &format!("{label} (ref)"));
        assert_all_finite(b, &format!("{label} (got)"));
        let sum: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs() as f64)
            .sum();
        (sum / a.len().max(1) as f64) as f32
    }

    fn tensor_to_f32_finite<B: Backend, const D: usize>(t: Tensor<B, D>, label: &str) -> Vec<f32> {
        let v = t
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32 tensor");
        assert_all_finite(&v, label);
        v
    }

    struct CollectAllParamGrads<'a, B: AutodiffBackend> {
        grads: &'a B::Gradients,
        tag: &'a str,
        out: Vec<Vec<f32>>,
    }

    impl<B: AutodiffBackend> ModuleVisitor<B> for CollectAllParamGrads<'_, B> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let idx = self.out.len();
            let g = param
                .grad(self.grads)
                .unwrap_or_else(|| panic!("[{}] missing grad for param #{idx} ({:?})", self.tag, param.id));
            let v = tensor_to_f32_finite(g, &format!("{} param_grad[{idx}]", self.tag));
            self.out.push(v);
        }
    }

    fn collect_module_grads<B: AutodiffBackend, M: Module<B>>(
        model: &M,
        grads: &B::Gradients,
        expected_params: usize,
        tag: &str,
    ) -> Vec<Vec<f32>> {
        let mut vis = CollectAllParamGrads {
            grads,
            tag,
            out: Vec::with_capacity(expected_params),
        };
        model.visit(&mut vis);
        assert_eq!(
            vis.out.len(),
            expected_params,
            "[{tag}] unexpected parameter count visited"
        );
        vis.out
    }

    #[allow(dead_code)]
    struct CastModuleBf16;

    impl<B: AutodiffBackend> ModuleMapper<B> for CastModuleBf16 {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
            let inner = param.val().inner().cast(FloatDType::BF16);
            assert_eq!(inner.dtype(), DType::BF16, "expected BF16 cast on param");
            Param::initialized(param.id, Tensor::<B, D>::from_inner(inner).require_grad())
        }
    }

    #[allow(dead_code)]
    struct SgdStepMapper<'a, B: AutodiffBackend> {
        grads: &'a B::Gradients,
        lr: f32,
        cast_bf16: bool,
    }

    impl<B: AutodiffBackend> ModuleMapper<B> for SgdStepMapper<'_, B> {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
            let g = param
                .grad(self.grads)
                .unwrap_or_else(|| panic!("missing grad for SGD param {:?}", param.id));
            let next = if self.cast_bf16 {
                let p32 = param.val().inner().cast(FloatDType::F32);
                let g32 = g.cast(FloatDType::F32);
                let updated = (p32 - g32 * self.lr).cast(FloatDType::BF16);
                assert_eq!(updated.dtype(), DType::BF16, "expected BF16 post-SGD param");
                updated
            } else {
                param.val().inner() - g * self.lr
            };
            Param::initialized(param.id, Tensor::<B, D>::from_inner(next).require_grad())
        }
    }

    #[derive(Clone, Copy)]
    enum UpdateMode {
        AdamW,
        SgdF32,
        #[allow(dead_code)]
        SgdBf16,
    }

    struct FactorySnapshot {
        outputs: Vec<Vec<f32>>,
        input_grads: Vec<Vec<f32>>,
        param_grads: Vec<Vec<f32>>,
        weights_after_steps: Vec<f32>,
        losses: [f32; FACTORY_OPT_STEPS],
    }

    fn run_dense_mlp<B: AutodiffBackend>(
        cfg: &DenseConfig,
        init_w: &[f32],
        b_sz: usize,
        device: &B::Device,
        mode: UpdateMode,
        tag: &str,
    ) -> FactorySnapshot {
        let mut rng = SplitMix64::new(37_100 + b_sz as u64);
        let x_vec = gen_uniform(&mut rng, b_sz * cfg.input_dim, 0.8);
        let w_out_vec = gen_uniform(&mut rng, b_sz * cfg.output_dim, 1.0 / (b_sz as f32).sqrt());

        let mut model = DenseMlp::<B>::new(cfg, device)
            .load_from_fp32_weights(init_w, device)
            .expect("load DenseMlp weights");
        let use_bf16 = matches!(mode, UpdateMode::SgdBf16);
        if use_bf16 {
            model = model.map(&mut CastModuleBf16);
        }
        let mut optim = V4FusedAdamW::<B>::new(adamw_config());
        let expected_params = 2 * (cfg.blocks + 1);

        let mut outputs = Vec::new();
        let mut input_grads = Vec::new();
        let mut param_grads = Vec::new();
        let mut losses = [0.0f32; FACTORY_OPT_STEPS];

        for (step, loss_slot) in losses.iter_mut().enumerate() {
            let mut x_t = Tensor::<B, 2>::from_data(
                TensorData::new(x_vec.clone(), [b_sz, cfg.input_dim]),
                device,
            );
            let mut w_t = Tensor::<B, 2>::from_data(
                TensorData::new(w_out_vec.clone(), [b_sz, cfg.output_dim]),
                device,
            );
            if use_bf16 {
                x_t = x_t.cast(FloatDType::BF16);
                w_t = w_t.cast(FloatDType::BF16);
                assert_eq!(x_t.dtype(), DType::BF16);
            }
            if step == 0 {
                x_t = x_t.require_grad();
            }

            let out = model.forward(x_t.clone());
            if use_bf16 {
                assert_eq!(out.dtype(), DType::BF16);
            }
            let loss = (out.clone() * w_t).mean();
            let lv = tensor_to_f32_finite(loss.clone(), &format!("{tag} loss[{step}]"))[0];
            *loss_slot = lv;

            let grads = loss.backward();
            if step == 0 {
                outputs.push(tensor_to_f32_finite(out, &format!("{tag} fwd")));
                let dx = x_t
                    .grad(&grads)
                    .unwrap_or_else(|| panic!("[{tag}] missing dx"));
                input_grads.push(tensor_to_f32_finite(dx, &format!("{tag} dx")));
                param_grads = collect_module_grads(&model, &grads, expected_params, tag);
            }

            model = match mode {
                UpdateMode::AdamW => optim.step(ADAMW_LR, model, grads),
                UpdateMode::SgdF32 => model.map(&mut SgdStepMapper {
                    grads: &grads,
                    lr: BF16_SGD_LR,
                    cast_bf16: false,
                }),
                UpdateMode::SgdBf16 => model.map(&mut SgdStepMapper {
                    grads: &grads,
                    lr: BF16_SGD_LR,
                    cast_bf16: true,
                }),
            };
        }

        let weights_after_steps = model.flatten_weights();
        assert_all_finite(&weights_after_steps, &format!("{tag} weights_after_3steps"));
        assert_ne!(
            weights_after_steps, init_w,
            "[{tag}] DenseMlp weights unchanged after {FACTORY_OPT_STEPS} steps"
        );

        FactorySnapshot {
            outputs,
            input_grads,
            param_grads,
            weights_after_steps,
            losses,
        }
    }

    fn run_simba_film<B: AutodiffBackend>(
        cfg: &DenseConfig,
        init_w: &[f32],
        b_sz: usize,
        device: &B::Device,
        mode: UpdateMode,
        tag: &str,
    ) -> FactorySnapshot {
        let mut rng = SplitMix64::new(37_200 + b_sz as u64);
        let x_vec = gen_uniform(&mut rng, b_sz * cfg.input_dim, 0.8);
        let c_vec = gen_uniform(&mut rng, b_sz * cfg.cond_dim, 0.8);
        let w_out_vec = gen_uniform(&mut rng, b_sz * cfg.output_dim, 1.0 / (b_sz as f32).sqrt());

        let mut model = SimBaFilmNet::<B>::new(cfg, device)
            .load_from_fp32_weights(init_w, device)
            .expect("load SimBaFilmNet weights");
        let use_bf16 = matches!(mode, UpdateMode::SgdBf16);
        if use_bf16 {
            model = model.map(&mut CastModuleBf16);
        }
        let mut optim = V4FusedAdamW::<B>::new(adamw_config());
        let expected_params = 2 + if cfg.cond_dim > 0 { 2 } else { 0 } + 6 * cfg.blocks + 2 + 2;

        let mut outputs = Vec::new();
        let mut input_grads = Vec::new();
        let mut param_grads = Vec::new();
        let mut losses = [0.0f32; FACTORY_OPT_STEPS];

        for (step, loss_slot) in losses.iter_mut().enumerate() {
            let mut x_t = Tensor::<B, 2>::from_data(
                TensorData::new(x_vec.clone(), [b_sz, cfg.input_dim]),
                device,
            );
            let mut c_t = Tensor::<B, 2>::from_data(
                TensorData::new(c_vec.clone(), [b_sz, cfg.cond_dim]),
                device,
            );
            let mut w_t = Tensor::<B, 2>::from_data(
                TensorData::new(w_out_vec.clone(), [b_sz, cfg.output_dim]),
                device,
            );
            if use_bf16 {
                x_t = x_t.cast(FloatDType::BF16);
                c_t = c_t.cast(FloatDType::BF16);
                w_t = w_t.cast(FloatDType::BF16);
                assert_eq!(x_t.dtype(), DType::BF16);
                assert_eq!(c_t.dtype(), DType::BF16);
            }
            if step == 0 {
                x_t = x_t.require_grad();
                c_t = c_t.require_grad();
            }

            let out = model.forward(x_t.clone(), Some(c_t.clone()));
            if use_bf16 {
                assert_eq!(out.dtype(), DType::BF16);
            }
            let loss = (out.clone() * w_t).mean();
            let lv = tensor_to_f32_finite(loss.clone(), &format!("{tag} loss[{step}]"))[0];
            *loss_slot = lv;

            let grads = loss.backward();
            if step == 0 {
                outputs.push(tensor_to_f32_finite(out, &format!("{tag} fwd")));
                let dx = x_t
                    .grad(&grads)
                    .unwrap_or_else(|| panic!("[{tag}] missing dx"));
                let dc = c_t
                    .grad(&grads)
                    .unwrap_or_else(|| panic!("[{tag}] missing dcond"));
                input_grads.push(tensor_to_f32_finite(dx, &format!("{tag} dx")));
                input_grads.push(tensor_to_f32_finite(dc, &format!("{tag} dcond")));
                param_grads = collect_module_grads(&model, &grads, expected_params, tag);
            }

            model = match mode {
                UpdateMode::AdamW => optim.step(ADAMW_LR, model, grads),
                UpdateMode::SgdF32 => model.map(&mut SgdStepMapper {
                    grads: &grads,
                    lr: BF16_SGD_LR,
                    cast_bf16: false,
                }),
                UpdateMode::SgdBf16 => model.map(&mut SgdStepMapper {
                    grads: &grads,
                    lr: BF16_SGD_LR,
                    cast_bf16: true,
                }),
            };
        }

        let weights_after_steps = model.flatten_weights();
        assert_all_finite(&weights_after_steps, &format!("{tag} weights_after_3steps"));
        assert_ne!(
            weights_after_steps, init_w,
            "[{tag}] SimBaFilmNet weights unchanged after {FACTORY_OPT_STEPS} steps"
        );

        FactorySnapshot {
            outputs,
            input_grads,
            param_grads,
            weights_after_steps,
            losses,
        }
    }

    fn run_legacy_moe<B: AutodiffBackend>(
        cfg: ModelConfig,
        init_w: &[f32],
        b_sz: usize,
        device: &B::Device,
        mode: UpdateMode,
        tag: &str,
    ) -> FactorySnapshot {
        let n = MOE_N_ENT;
        let a = MOE_N_ACT;
        let mut rng = SplitMix64::new(37_300 + b_sz as u64);
        let ent_vec = gen_uniform(&mut rng, b_sz * n * cfg.entity_dim, 0.7);
        let mut mask_vec = vec![1.0f32; b_sz * n];
        for bi in 0..b_sz {
            mask_vec[bi * n + (n - 1)] = 0.0;
        }
        let goal_vec = gen_uniform(&mut rng, b_sz * cfg.goal_dim, 0.7);
        let act_vec = gen_uniform(&mut rng, b_sz * a * cfg.action_dim, 0.7);
        let scale = 1.0 / (b_sz as f32).sqrt();
        let w_val_vec = gen_uniform(&mut rng, b_sz * cfg.value_bins, scale);
        let w_aux_vec = gen_uniform(&mut rng, b_sz * cfg.num_aux_heads, scale);
        let w_pri_vec = gen_uniform(&mut rng, b_sz * a, scale);

        let mut model = EntitySetSoftMoE::<B>::new(cfg, device)
            .load_weights_from_flat(init_w, device)
            .expect("load EntitySetSoftMoE weights");
        let use_bf16 = matches!(mode, UpdateMode::SgdBf16);
        if use_bf16 {
            model = model.map(&mut CastModuleBf16);
        }
        let mut optim = V4FusedAdamW::<B>::new(adamw_config());
        // 10 trunk linear/LN pairs (enc_lin, enc_norm, k, v, q1, o1, attn1_norm, q2, o2, attn2_norm)
        // + film_linear(2) + router(2) + experts(6*E) + final_norm(2) + val_fc1/2(4) + prior_fc1/2(4)
        let expected_params =
            20 + if cfg.goal_dim > 0 { 2 } else { 0 } + 2 + 6 * cfg.num_experts + 2 + 4 + 4;

        let mut outputs = Vec::new();
        let mut input_grads = Vec::new();
        let mut param_grads = Vec::new();
        let mut losses = [0.0f32; FACTORY_OPT_STEPS];

        for (step, loss_slot) in losses.iter_mut().enumerate() {
            let mut ent_t = Tensor::<B, 3>::from_data(
                TensorData::new(ent_vec.clone(), [b_sz, n, cfg.entity_dim]),
                device,
            );
            let mut mask_t =
                Tensor::<B, 2>::from_data(TensorData::new(mask_vec.clone(), [b_sz, n]), device);
            let mut goal_t = Tensor::<B, 2>::from_data(
                TensorData::new(goal_vec.clone(), [b_sz, cfg.goal_dim]),
                device,
            );
            let mut act_t = Tensor::<B, 3>::from_data(
                TensorData::new(act_vec.clone(), [b_sz, a, cfg.action_dim]),
                device,
            );
            let mut w_val = Tensor::<B, 2>::from_data(
                TensorData::new(w_val_vec.clone(), [b_sz, cfg.value_bins]),
                device,
            );
            let mut w_aux = Tensor::<B, 2>::from_data(
                TensorData::new(w_aux_vec.clone(), [b_sz, cfg.num_aux_heads]),
                device,
            );
            let mut w_pri =
                Tensor::<B, 2>::from_data(TensorData::new(w_pri_vec.clone(), [b_sz, a]), device);
            if use_bf16 {
                ent_t = ent_t.cast(FloatDType::BF16);
                mask_t = mask_t.cast(FloatDType::BF16);
                goal_t = goal_t.cast(FloatDType::BF16);
                act_t = act_t.cast(FloatDType::BF16);
                w_val = w_val.cast(FloatDType::BF16);
                w_aux = w_aux.cast(FloatDType::BF16);
                w_pri = w_pri.cast(FloatDType::BF16);
                assert_eq!(ent_t.dtype(), DType::BF16);
            }
            if step == 0 {
                ent_t = ent_t.require_grad();
                goal_t = goal_t.require_grad();
                act_t = act_t.require_grad();
            }

            let out = model.forward(
                ent_t.clone(),
                mask_t,
                Some(goal_t.clone()),
                act_t.clone(),
            );
            let aux = out.value.aux_logits.clone().expect("aux_logits");
            let loss = (out.value.value_logits.clone() * w_val).mean()
                + (aux.clone() * w_aux).mean()
                + (out.prior_logits.clone() * w_pri).mean();
            let lv = tensor_to_f32_finite(loss.clone(), &format!("{tag} loss[{step}]"))[0];
            *loss_slot = lv;

            let grads = loss.backward();
            if step == 0 {
                outputs.push(tensor_to_f32_finite(
                    out.state_embed,
                    &format!("{tag} state_embed"),
                ));
                outputs.push(tensor_to_f32_finite(
                    out.router_gates,
                    &format!("{tag} router_gates"),
                ));
                outputs.push(tensor_to_f32_finite(
                    out.value.value_logits,
                    &format!("{tag} value_logits"),
                ));
                outputs.push(tensor_to_f32_finite(aux, &format!("{tag} aux_logits")));
                outputs.push(tensor_to_f32_finite(
                    out.prior_logits,
                    &format!("{tag} prior_logits"),
                ));

                let de = ent_t
                    .grad(&grads)
                    .unwrap_or_else(|| panic!("[{tag}] missing dent"));
                let dg = goal_t
                    .grad(&grads)
                    .unwrap_or_else(|| panic!("[{tag}] missing dgoal"));
                let da = act_t
                    .grad(&grads)
                    .unwrap_or_else(|| panic!("[{tag}] missing dact"));
                input_grads.push(tensor_to_f32_finite(de, &format!("{tag} dent")));
                input_grads.push(tensor_to_f32_finite(dg, &format!("{tag} dgoal")));
                input_grads.push(tensor_to_f32_finite(da, &format!("{tag} dact")));
                param_grads = collect_module_grads(&model, &grads, expected_params, tag);
            }

            model = match mode {
                UpdateMode::AdamW => optim.step(ADAMW_LR, model, grads),
                UpdateMode::SgdF32 => model.map(&mut SgdStepMapper {
                    grads: &grads,
                    lr: BF16_SGD_LR,
                    cast_bf16: false,
                }),
                UpdateMode::SgdBf16 => model.map(&mut SgdStepMapper {
                    grads: &grads,
                    lr: BF16_SGD_LR,
                    cast_bf16: true,
                }),
            };
        }

        let weights_after_steps = model.flatten_weights();
        assert_all_finite(&weights_after_steps, &format!("{tag} weights_after_3steps"));
        assert_ne!(
            weights_after_steps, init_w,
            "[{tag}] EntitySetSoftMoE weights unchanged after {FACTORY_OPT_STEPS} steps"
        );

        FactorySnapshot {
            outputs,
            input_grads,
            param_grads,
            weights_after_steps,
            losses,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compare_snapshots(
        backend_tag: &str,
        model_label: &str,
        b_sz: usize,
        cpu: &FactorySnapshot,
        got: &FactorySnapshot,
        fwd_tol: f32,
        grad_tol: f32,
        w_mae_tol: f32,
        w_max_tol: f32,
    ) {
        let mut fwd_max = 0.0f32;
        for (i, (r, g)) in cpu.outputs.iter().zip(got.outputs.iter()).enumerate() {
            let (err, mag) = max_abs_diff_finite(
                r,
                g,
                &format!("[{backend_tag} {model_label} B={b_sz}] out[{i}]"),
            );
            let eff = fwd_tol * (1.0 + mag);
            assert!(
                err < eff,
                "[{backend_tag} {model_label} B={b_sz}] out[{i}] err={err:.3e} >= {eff:.2e} (mag={mag:.3e})"
            );
            fwd_max = fwd_max.max(err);
        }

        let mut in_grad_max = 0.0f32;
        for (i, (r, g)) in cpu
            .input_grads
            .iter()
            .zip(got.input_grads.iter())
            .enumerate()
        {
            let (err, mag) = max_abs_diff_finite(
                r,
                g,
                &format!("[{backend_tag} {model_label} B={b_sz}] in_grad[{i}]"),
            );
            let eff = grad_tol * (1.0 + mag);
            assert!(
                err < eff,
                "[{backend_tag} {model_label} B={b_sz}] in_grad[{i}] err={err:.3e} >= {eff:.2e} (mag={mag:.3e})"
            );
            in_grad_max = in_grad_max.max(err);
        }

        assert_eq!(cpu.param_grads.len(), got.param_grads.len());
        let mut p_grad_max = 0.0f32;
        for (i, (r, g)) in cpu
            .param_grads
            .iter()
            .zip(got.param_grads.iter())
            .enumerate()
        {
            let (err, mag) = max_abs_diff_finite(
                r,
                g,
                &format!("[{backend_tag} {model_label} B={b_sz}] param_grad[{i}]"),
            );
            let eff = grad_tol * (1.0 + mag);
            assert!(
                err < eff,
                "[{backend_tag} {model_label} B={b_sz}] param_grad[{i}] err={err:.3e} >= {eff:.2e} (mag={mag:.3e})"
            );
            p_grad_max = p_grad_max.max(err);
        }

        let (w_max, _) = max_abs_diff_finite(
            &cpu.weights_after_steps,
            &got.weights_after_steps,
            &format!("[{backend_tag} {model_label} B={b_sz}] w3"),
        );
        let w_mae = mae_finite(
            &cpu.weights_after_steps,
            &got.weights_after_steps,
            &format!("[{backend_tag} {model_label} B={b_sz}] w3_mae"),
        );
        assert!(
            w_mae < w_mae_tol,
            "[{backend_tag} {model_label} B={b_sz}] 3-step w_mae={w_mae:.3e} >= {w_mae_tol:.2e}"
        );
        assert!(
            w_max <= w_max_tol,
            "[{backend_tag} {model_label} B={b_sz}] 3-step w_max={w_max:.3e} > {w_max_tol:.2e}"
        );

        eprintln!(
            "[Wave37A {backend_tag}] {model_label:24} B={b_sz:3} | non_finite=0 | fwd={fwd_max:.2e} | in_g={in_grad_max:.2e} | p_g={p_grad_max:.2e} | w3_mae={w_mae:.2e} | w3_max={w_max:.2e} | loss0={:.4}->{:.4}",
            got.losses[0],
            got.losses[FACTORY_OPT_STEPS - 1]
        );
    }

    #[allow(dead_code)]
    pub(super) fn verify_f32_backend_vs_cpu<B: AutodiffBackend>(
        backend_tag: &str,
        device_desc: &str,
        device: &B::Device,
        tf32_tol: bool,
        poison_vram: &dyn Fn(),
    ) {
        type CpuB = Autodiff<NdArray<f32>>;
        let cpu_dev = burn_ndarray::NdArrayDevice::default();

        let mlp_cfg = itemforge_mlp_cfg();
        let mlp_w = gen_dense_mlp_weights(&mlp_cfg, 37_001);
        let simba_cfg = codedungeon_simba_cfg();
        let simba_w = gen_simba_film_weights(&simba_cfg, 37_002);
        let moe_cfg = legacy_moe_cfg();
        let moe_w = gen_legacy_moe_weights(moe_cfg, 37_003);

        let (fwd_tol, grad_tol, w_mae_tol, w_max_tol) = if tf32_tol {
            (5e-3f32, 5e-3f32, 5e-4f32, 6.5e-3f32)
        } else {
            (2e-3f32, 5e-3f32, 1e-4f32, 6.5e-3f32)
        };

        eprintln!(
            "[Wave37A {backend_tag}] start device=({device_desc}) batches={HAZARDOUS_BATCHES:?}"
        );
        for &b_sz in HAZARDOUS_BATCHES {
            poison_vram();
            let c_mlp = run_dense_mlp::<CpuB>(
                &mlp_cfg,
                &mlp_w,
                b_sz,
                &cpu_dev,
                UpdateMode::AdamW,
                "cpu_mlp",
            );
            let g_mlp = run_dense_mlp::<B>(
                &mlp_cfg,
                &mlp_w,
                b_sz,
                device,
                UpdateMode::AdamW,
                backend_tag,
            );
            compare_snapshots(
                backend_tag,
                "DenseMlp 768->1344->32",
                b_sz,
                &c_mlp,
                &g_mlp,
                fwd_tol,
                grad_tol,
                w_mae_tol,
                w_max_tol,
            );

            poison_vram();
            let c_simba = run_simba_film::<CpuB>(
                &simba_cfg,
                &simba_w,
                b_sz,
                &cpu_dev,
                UpdateMode::AdamW,
                "cpu_simba",
            );
            let g_simba = run_simba_film::<B>(
                &simba_cfg,
                &simba_w,
                b_sz,
                device,
                UpdateMode::AdamW,
                backend_tag,
            );
            compare_snapshots(
                backend_tag,
                "SimBaFilm 96->64->48",
                b_sz,
                &c_simba,
                &g_simba,
                fwd_tol,
                grad_tol,
                w_mae_tol,
                w_max_tol,
            );

            poison_vram();
            let c_moe = run_legacy_moe::<CpuB>(
                moe_cfg,
                &moe_w,
                b_sz,
                &cpu_dev,
                UpdateMode::AdamW,
                "cpu_moe",
            );
            let g_moe = run_legacy_moe::<B>(
                moe_cfg,
                &moe_w,
                b_sz,
                device,
                UpdateMode::AdamW,
                backend_tag,
            );
            compare_snapshots(
                backend_tag,
                "EntitySetSoftMoE d=48",
                b_sz,
                &c_moe,
                &g_moe,
                fwd_tol,
                grad_tol,
                w_mae_tol,
                w_max_tol,
            );
        }
    }

    #[allow(dead_code)]
    pub(super) fn verify_bf16_cuda_vs_cpu<B: AutodiffBackend>(
        backend_tag: &str,
        device_desc: &str,
        device: &B::Device,
        poison_vram: &dyn Fn(),
    ) {
        type CpuB = Autodiff<NdArray<f32>>;
        let cpu_dev = burn_ndarray::NdArrayDevice::default();

        let mlp_cfg = itemforge_mlp_cfg();
        let mlp_w = gen_dense_mlp_weights(&mlp_cfg, 37_001);
        let simba_cfg = codedungeon_simba_cfg();
        let simba_w = gen_simba_film_weights(&simba_cfg, 37_002);
        let moe_cfg = legacy_moe_cfg();
        let moe_w = gen_legacy_moe_weights(moe_cfg, 37_003);

        // BF16 has 7-bit mantissa (~8e-3 relative precision per GEMM).
        let fwd_tol = 6e-2f32;
        let grad_tol = 6e-2f32;
        let w_mae_tol = 2e-2f32;
        let w_max_tol = 8e-2f32;

        eprintln!(
            "[Wave37A {backend_tag}] start device=({device_desc}) batches={HAZARDOUS_BATCHES:?}"
        );
        for &b_sz in HAZARDOUS_BATCHES {
            poison_vram();
            let c_mlp = run_dense_mlp::<CpuB>(
                &mlp_cfg,
                &mlp_w,
                b_sz,
                &cpu_dev,
                UpdateMode::SgdF32,
                "cpu_mlp_sgd",
            );
            let g_mlp = run_dense_mlp::<B>(
                &mlp_cfg,
                &mlp_w,
                b_sz,
                device,
                UpdateMode::SgdBf16,
                backend_tag,
            );
            compare_snapshots(
                backend_tag,
                "DenseMlp 768->1344->32",
                b_sz,
                &c_mlp,
                &g_mlp,
                fwd_tol,
                grad_tol,
                w_mae_tol,
                w_max_tol,
            );

            poison_vram();
            let c_simba = run_simba_film::<CpuB>(
                &simba_cfg,
                &simba_w,
                b_sz,
                &cpu_dev,
                UpdateMode::SgdF32,
                "cpu_simba_sgd",
            );
            let g_simba = run_simba_film::<B>(
                &simba_cfg,
                &simba_w,
                b_sz,
                device,
                UpdateMode::SgdBf16,
                backend_tag,
            );
            compare_snapshots(
                backend_tag,
                "SimBaFilm 96->64->48",
                b_sz,
                &c_simba,
                &g_simba,
                fwd_tol,
                grad_tol,
                w_mae_tol,
                w_max_tol,
            );

            poison_vram();
            let c_moe = run_legacy_moe::<CpuB>(
                moe_cfg,
                &moe_w,
                b_sz,
                &cpu_dev,
                UpdateMode::SgdF32,
                "cpu_moe_sgd",
            );
            let g_moe = run_legacy_moe::<B>(
                moe_cfg,
                &moe_w,
                b_sz,
                device,
                UpdateMode::SgdBf16,
                backend_tag,
            );
            compare_snapshots(
                backend_tag,
                "EntitySetSoftMoE d=48",
                b_sz,
                &c_moe,
                &g_moe,
                fwd_tol,
                grad_tol,
                w_mae_tol,
                w_max_tol,
            );
        }
    }

    #[test]
    fn cross_vendor_dense_factory_cpu_parity() {
        type CpuB = Autodiff<NdArray<f32>>;
        let dev = burn_ndarray::NdArrayDevice::default();

        let mlp_cfg = itemforge_mlp_cfg();
        let mlp_w = gen_dense_mlp_weights(&mlp_cfg, 37_001);
        let simba_cfg = codedungeon_simba_cfg();
        let simba_w = gen_simba_film_weights(&simba_cfg, 37_002);
        let moe_cfg = legacy_moe_cfg();
        let moe_w = gen_legacy_moe_weights(moe_cfg, 37_003);

        // 1. Repeatability + CpuDenseNet/CpuNet forward parity + input/cond/param grads + 3 AdamW steps.
        for &b_sz in CPU_DEBUG_BATCHES {
            let r1 = run_dense_mlp::<CpuB>(&mlp_cfg, &mlp_w, b_sz, &dev, UpdateMode::AdamW, "cpu_mlp_r1");
            let r2 = run_dense_mlp::<CpuB>(&mlp_cfg, &mlp_w, b_sz, &dev, UpdateMode::AdamW, "cpu_mlp_r2");
            compare_snapshots("CPU-NdArray", "DenseMlp 768->1344->32", b_sz, &r1, &r2, 1e-5, 1e-5, 1e-5, 1e-5);

            let s1 = run_simba_film::<CpuB>(&simba_cfg, &simba_w, b_sz, &dev, UpdateMode::AdamW, "cpu_simba_r1");
            let s2 = run_simba_film::<CpuB>(&simba_cfg, &simba_w, b_sz, &dev, UpdateMode::AdamW, "cpu_simba_r2");
            compare_snapshots("CPU-NdArray", "SimBaFilm 96->64->48", b_sz, &s1, &s2, 1e-5, 1e-5, 1e-5, 1e-5);

            let m1 = run_legacy_moe::<CpuB>(moe_cfg, &moe_w, b_sz, &dev, UpdateMode::AdamW, "cpu_moe_r1");
            let m2 = run_legacy_moe::<CpuB>(moe_cfg, &moe_w, b_sz, &dev, UpdateMode::AdamW, "cpu_moe_r2");
            compare_snapshots("CPU-NdArray", "EntitySetSoftMoE d=48", b_sz, &m1, &m2, 1e-5, 1e-5, 1e-5, 1e-5);
        }

        // Verify CpuDenseNet(Fp32) and CpuNet forward parity after Wave 37A guarded matmul routing.
        {
            let simba = SimBaFilmNet::<CpuB>::new(&simba_cfg, &dev)
                .load_from_fp32_weights(&simba_w, &dev)
                .unwrap();
            let cpu_dense = simba.export_cpu_dense(DenseQuantMode::Fp32).unwrap();
            let mut sc = cpu_dense.scratch(48);
            let mut rng = SplitMix64::new(37_777);
            let x = gen_uniform(&mut rng, 48 * simba_cfg.input_dim, 0.8);
            let c = gen_uniform(&mut rng, 48 * simba_cfg.cond_dim, 0.8);
            let burn_out = tensor_to_f32_finite(
                simba.forward(
                    Tensor::from_data(TensorData::new(x.clone(), [48, simba_cfg.input_dim]), &dev),
                    Some(Tensor::from_data(TensorData::new(c.clone(), [48, simba_cfg.cond_dim]), &dev)),
                ),
                "simba_vs_cpudense",
            );
            let mut cpu_out = vec![0.0f32; 48 * simba_cfg.output_dim];
            cpu_dense
                .forward_into(&x, Some(&c), 48, &mut sc, &mut cpu_out)
                .unwrap();
            let (err, _) = max_abs_diff_finite(&cpu_out, &burn_out, "SimBaFilm Burn vs CpuDenseNet");
            assert!(err < 1e-5, "SimBaFilm Burn vs CpuDenseNet drift {err:.3e}");

            let moe = EntitySetSoftMoE::<CpuB>::new(moe_cfg, &dev)
                .load_weights_from_flat(&moe_w, &dev)
                .unwrap();
            let cpu_moe = moe.to_cpu_net();
            let mut msc = CpuScratch::for_config(&moe_cfg, MOE_N_ENT);
            let ent = gen_uniform(&mut rng, MOE_N_ENT * moe_cfg.entity_dim, 0.7);
            let mask = vec![1.0f32; MOE_N_ENT];
            let goal = gen_uniform(&mut rng, moe_cfg.goal_dim, 0.7);
            let act = gen_uniform(&mut rng, MOE_N_ACT * moe_cfg.action_dim, 0.7);
            let _ = cpu_moe.eval_state_raw(&ent, &mask, &goal, &mut msc);
            let mut cpu_pri = Vec::new();
            cpu_moe.forward_priors_scratch(MOE_N_ACT, &act, &goal, &mut msc, &mut cpu_pri);
            let moe_out = moe.forward(
                Tensor::from_data(TensorData::new(ent, [1, MOE_N_ENT, moe_cfg.entity_dim]), &dev),
                Tensor::from_data(TensorData::new(mask, [1, MOE_N_ENT]), &dev),
                Some(Tensor::from_data(TensorData::new(goal, [1, moe_cfg.goal_dim]), &dev)),
                Tensor::from_data(TensorData::new(act, [1, MOE_N_ACT, moe_cfg.action_dim]), &dev),
            );
            let burn_pri = tensor_to_f32_finite(moe_out.prior_logits, "moe_burn_pri");
            let (perr, _) = max_abs_diff_finite(&cpu_pri, &burn_pri, "EntitySetSoftMoE Burn vs CpuNet");
            assert!(perr < 1e-4, "EntitySetSoftMoE Burn vs CpuNet prior drift {perr:.3e}");
        }

        // 2. SimBaFilmNet & EntitySetSoftMoE cond/goal shape mismatch panic tests (never silent slice!).
        let simba = SimBaFilmNet::<CpuB>::new(&simba_cfg, &dev)
            .load_from_fp32_weights(&simba_w, &dev)
            .unwrap();
        // Excess cond rows: x=[4, 96], cond=[6, 16] must panic before FiLM projection.
        let excess_rows = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let x = Tensor::<CpuB, 2>::zeros([4, simba_cfg.input_dim], &dev);
            let c = Tensor::<CpuB, 2>::zeros([6, simba_cfg.cond_dim], &dev);
            let _ = simba.forward(x, Some(c));
        }));
        assert!(
            excess_rows.is_err(),
            "SimBaFilmNet::forward must panic on excess cond rows (6 != 4)"
        );

        // Fewer cond rows: x=[4, 96], cond=[2, 16] must panic.
        let fewer_rows = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let x = Tensor::<CpuB, 2>::zeros([4, simba_cfg.input_dim], &dev);
            let c = Tensor::<CpuB, 2>::zeros([2, simba_cfg.cond_dim], &dev);
            let _ = simba.forward(x, Some(c));
        }));
        assert!(
            fewer_rows.is_err(),
            "SimBaFilmNet::forward must panic on fewer cond rows (2 != 4)"
        );

        // Wrong cond_dim: x=[4, 96], cond=[4, 8] must panic.
        let wrong_dim = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let x = Tensor::<CpuB, 2>::zeros([4, simba_cfg.input_dim], &dev);
            let c = Tensor::<CpuB, 2>::zeros([4, 8], &dev);
            let _ = simba.forward(x, Some(c));
        }));
        assert!(
            wrong_dim.is_err(),
            "SimBaFilmNet::forward must panic on wrong cond_dim (8 != 16)"
        );

        // Missing cond when cond_dim > 0 must panic.
        let missing_cond = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let x = Tensor::<CpuB, 2>::zeros([4, simba_cfg.input_dim], &dev);
            let _ = simba.forward(x, None);
        }));
        assert!(
            missing_cond.is_err(),
            "SimBaFilmNet::forward must panic when cond is None for cond_dim > 0"
        );

        // Unexpected cond when cond_dim == 0 must panic.
        let mut nocond_cfg = simba_cfg;
        nocond_cfg.cond_dim = 0;
        let simba_nocond = SimBaFilmNet::<CpuB>::new(&nocond_cfg, &dev);
        let unexpected_cond = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let x = Tensor::<CpuB, 2>::zeros([4, nocond_cfg.input_dim], &dev);
            let c = Tensor::<CpuB, 2>::zeros([4, 16], &dev);
            let _ = simba_nocond.forward(x, Some(c));
        }));
        assert!(
            unexpected_cond.is_err(),
            "SimBaFilmNet::forward must panic when cond is Some for cond_dim == 0"
        );

        // EntitySetSoftMoE excess goal rows must also panic before FiLM projection.
        let moe = EntitySetSoftMoE::<CpuB>::new(moe_cfg, &dev)
            .load_weights_from_flat(&moe_w, &dev)
            .unwrap();
        let moe_excess_goal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let ent = Tensor::<CpuB, 3>::zeros([4, MOE_N_ENT, moe_cfg.entity_dim], &dev);
            let mask = Tensor::<CpuB, 2>::ones([4, MOE_N_ENT], &dev);
            let goal = Tensor::<CpuB, 2>::zeros([6, moe_cfg.goal_dim], &dev);
            let _ = moe.forward_trunk(ent, mask, Some(goal));
        }));
        assert!(
            moe_excess_goal.is_err(),
            "EntitySetSoftMoE::forward_trunk must panic on excess goal rows (6 != 4)"
        );
    }
}
