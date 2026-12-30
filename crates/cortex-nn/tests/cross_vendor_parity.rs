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
use burn_core::module::Param;
use burn_core::tensor::backend::AutodiffBackend;
use burn_core::tensor::{Int, Tensor, TensorData};
use burn_ndarray::NdArray;
use burn_nn::Linear;
use cortex_env::SplitMix64;
use cortex_nn::{
    CpuV4Net, PAIR_BUCKETS_TACTICAL, PAIR_JOINT_COUNT_TACTICAL, V4Config, V4FusedAdamW,
    V4FusedAdamWConfig, V4Model,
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
}
