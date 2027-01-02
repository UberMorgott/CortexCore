//! Wave 44E Burn recursive refinement tests (gated on `burn-ndarray`):
//! 1. Fixed `K=1, 2, 3, 4` `V4Model<NdArray>` vs `CpuV4Net` exact per-pass parity (static &
//!    Smolgen, `N=16/32`, `A=8/16`, masked entities) + `recursive_deep_supervision_weights`.
//! 2. Shared-weight central finite-difference gradient parity for `K=2` & `K=3` (both
//!    `detach_between_passes=false` full BPTT AND `detach_between_passes=true`), verifying finite
//!    non-zero grads and exact detached vs full-BPTT differentiation.
//! 3. Astra's Adversarial Gate: 1-layer V4 model trained with `K=3` deep supervision on a
//!    permutation-equivariant 3-hop directed pointer-chasing task, measuring held-out `K=3` vs
//!    its OWN `K=1` accuracy & policy cross-entropy loss.

#![cfg(feature = "burn-ndarray")]

use burn_autodiff::Autodiff;
use burn_core::module::AutodiffModule;
use burn_core::tensor::activation::log_softmax;
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Int, Tensor, TensorData};
use burn_ndarray::{NdArray, NdArrayDevice};
use cortex_env::SplitMix64;
use cortex_nn::v4_burn::{V4Model, recursive_deep_supervision_weights};
use cortex_nn::v4_cpu::V4Refinement;
use cortex_nn::{
    CpuV4Net, CpuV4Scratch, PairBiasSpec, V4Config, V4FusedAdamWConfig, V4StateRef,
};

type CpuBackend = NdArray<f32>;
type AdCpu = Autodiff<NdArray<f32>>;

fn parity_cfg(has_smolgen: bool) -> V4Config {
    V4Config {
        entity_dim: 20,
        action_dim: 12,
        goal_dim: 8,
        d_model: 32,
        n_heads: 2,
        n_layers: 2,
        d_ff: 64,
        d_pol: 32,
        n_pol_heads: 2,
        pair_buckets: 32,
        hl_bins: 11,
        aux_probs: 3,
        aux_scalars: 2,
        schema_hash: 0x44E0_B001,
        has_smolgen,
    }
}

fn init_cpu_net_full(cfg: V4Config, seed: u64) -> CpuV4Net {
    let base = CpuV4Net::deterministic_init(cfg, seed).expect("init v4");
    let mut w = base.weights().to_vec();
    let layout = cfg.layout();
    let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A);
    if let Some(fp) = layout.film_proj {
        for v in &mut w[fp.w_off..fp.w_off + fp.d_in * fp.d_out] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.2;
        }
        for v in &mut w[fp.b_off..fp.b_off + fp.d_out] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.05;
        }
    }
    if let Some(ptd) = layout.pair_table_dyn {
        for v in &mut w[ptd.off..ptd.off + ptd.len] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.25;
        }
    }
    for sg in &layout.smolgen_projs {
        for v in &mut w[sg.w_off..sg.w_off + sg.d_in * sg.d_out] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.2;
        }
        for v in &mut w[sg.b_off..sg.b_off + sg.d_out] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.1;
        }
    }
    CpuV4Net::from_weights(cfg, w).expect("from_weights")
}

fn tensor_to_f32_vec<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .as_slice::<f32>()
        .expect("f32")
        .to_vec()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut best = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "max_abs_diff: non-finite element at index {i}: a={x}, b={y}"
        );
        let d = (x - y).abs();
        if d > best {
            best = d;
        }
    }
    best
}

#[test]
fn deep_supervision_weights_exact() {
    assert!(recursive_deep_supervision_weights(0).is_empty());
    assert_eq!(recursive_deep_supervision_weights(1), vec![1.0]);
    for k in 1usize..=4 {
        let w = recursive_deep_supervision_weights(k);
        assert_eq!(w.len(), k);
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "k={k} sum={sum}");
        for t in 1..=k {
            let exp = (2 * t) as f32 / (k * (k + 1)) as f32;
            assert!((w[t - 1] - exp).abs() < 1e-6);
        }
    }
}

#[test]
fn burn_vs_cpu_per_pass_parity_k1_to_k4_static_and_smolgen() {
    let device = NdArrayDevice::Cpu;
    let mut worst_all = 0.0f32;

    for &has_smolgen in &[false, true] {
        let cfg = parity_cfg(has_smolgen);
        let cpu = init_cpu_net_full(cfg, 4400 + has_smolgen as u64);
        let model = V4Model::<CpuBackend>::new(cfg, &device)
            .load_weights_from_flat(cpu.weights(), &device)
            .expect("load burn weights");

        for &(n, a) in &[(16usize, 8usize), (32usize, 16usize)] {
            let mut rng = SplitMix64::new(((n as u64) << 8) ^ (a as u64) ^ (has_smolgen as u64 * 77));
            let entities: Vec<f32> = (0..n * cfg.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mut mask = vec![1.0f32; n];
            mask[n - 1] = 0.0;
            mask[n - 2] = 0.0;
            mask[n - 3] = 0.0;
            let pair_codes: Vec<u32> = (0..n * n)
                .map(|k| {
                    PairBiasSpec::pack_pair_code(
                        (k % 16) as u8,
                        ((k / 3) % 2) as u8,
                        ((k / 5) % 2) as u8,
                        ((k / 7) % 2) as u8,
                        (k % 9) as u8,
                        if k % 11 == 0 { 1 } else { 0 },
                    )
                })
                .collect();
            let goal: Vec<f32> = (0..cfg.goal_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let actions: Vec<f32> = (0..a * cfg.action_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let actors: Vec<i16> = (0..a)
                .map(|i| if i % 5 == 0 { -1 } else { (i % (n - 3)) as i16 })
                .collect();
            let targets: Vec<i16> = (0..a)
                .map(|i| if i % 4 == 0 { -1 } else { ((i * 3 + 1) % (n - 3)) as i16 })
                .collect();

            let t_ent = Tensor::<CpuBackend, 3>::from_data(
                TensorData::new(entities.clone(), [1, n, cfg.entity_dim]),
                &device,
            );
            let t_mask = Tensor::<CpuBackend, 2>::from_data(
                TensorData::new(mask.clone(), [1, n]),
                &device,
            );
            let t_pc = Tensor::<CpuBackend, 3, Int>::from_data(
                TensorData::new(pair_codes.iter().map(|&c| c as i64).collect::<Vec<_>>(), [1, n, n]),
                &device,
            );
            let t_goal = Some(Tensor::<CpuBackend, 2>::from_data(
                TensorData::new(goal.clone(), [1, cfg.goal_dim]),
                &device,
            ));
            let t_act = Tensor::<CpuBackend, 3>::from_data(
                TensorData::new(actions.clone(), [1, a, cfg.action_dim]),
                &device,
            );
            let t_ai = Tensor::<CpuBackend, 2, Int>::from_data(
                TensorData::new(actors.iter().map(|&v| v as i64).collect::<Vec<_>>(), [1, a]),
                &device,
            );
            let t_ti = Tensor::<CpuBackend, 2, Int>::from_data(
                TensorData::new(targets.iter().map(|&v| v as i64).collect::<Vec<_>>(), [1, a]),
                &device,
            );

            // Check passes == 1 fast path matches model.forward() identically
            let fwd1 = model.forward(
                t_ent.clone(),
                t_mask.clone(),
                t_pc.clone(),
                t_goal.clone(),
                t_act.clone(),
                t_ai.clone(),
                t_ti.clone(),
            );
            let rec1 = model.forward_recursive_passes(
                t_ent.clone(),
                t_mask.clone(),
                t_pc.clone(),
                t_goal.clone(),
                t_act.clone(),
                t_ai.clone(),
                t_ti.clone(),
                1,
                false,
            );
            assert_eq!(rec1.len(), 1);
            assert!(
                max_abs_diff(
                    &tensor_to_f32_vec(fwd1.value.hl_logits),
                    &tensor_to_f32_vec(rec1[0].0.hl_logits.clone())
                ) < 1e-5
            );
            assert!(
                max_abs_diff(
                    &tensor_to_f32_vec(fwd1.policy_q.policy_logits),
                    &tensor_to_f32_vec(rec1[0].1.policy_logits.clone())
                ) < 1e-5
            );

            // Compare all 4 passes from forward_recursive_passes(..., 4, false) against CpuV4Net fixed(1..=4)
            let rec4 = model.forward_recursive_passes(
                t_ent, t_mask, t_pc, t_goal, t_act, t_ai, t_ti, 4, false,
            );
            assert_eq!(rec4.len(), 4);

            let mut sc = CpuV4Scratch::for_config(&cfg, n, a, 2);
            let mut z = vec![0.0f32; n * cfg.d_model];
            let mut cpu_pol = vec![0.0f32; a];
            let mut cpu_q = vec![0.0f32; a];
            let state = V4StateRef {
                entities_flat: &entities,
                entity_mask: &mask,
                pair_codes: &pair_codes,
                goal: &goal,
            };

            for pass in 1u8..=4 {
                let out = cpu.forward_adaptive_into(
                    state,
                    &actions,
                    &actors,
                    &targets,
                    V4Refinement::fixed(pass).unwrap(),
                    &mut sc,
                    &mut z,
                    &mut cpu_pol,
                    &mut cpu_q,
                );
                assert_eq!(out.passes, pass);
                let (bv, bpq) = &rec4[(pass - 1) as usize];
                let d_hl = max_abs_diff(sc.hl_logits(), &tensor_to_f32_vec(bv.hl_logits.clone()));
                let d_ap = max_abs_diff(
                    sc.aux_prob_logits(),
                    &tensor_to_f32_vec(bv.aux_prob_logits.clone().unwrap()),
                );
                let d_as = max_abs_diff(
                    sc.aux_scalar_outputs(),
                    &tensor_to_f32_vec(bv.aux_scalars.clone().unwrap()),
                );
                let d_pol = max_abs_diff(&cpu_pol, &tensor_to_f32_vec(bpq.policy_logits.clone()));
                let d_q = max_abs_diff(&cpu_q, &tensor_to_f32_vec(bpq.sibling_q.clone()));
                let worst = d_hl.max(d_ap).max(d_as).max(d_pol).max(d_q);
                worst_all = worst_all.max(worst);
                assert!(
                    worst < 1e-4,
                    "smolgen={has_smolgen} N={n} A={a} pass={pass}: hl={d_hl:.3e} ap={d_ap:.3e} as={d_as:.3e} pol={d_pol:.3e} q={d_q:.3e}"
                );
            }
        }
    }
    eprintln!("[W44E Burn vs CPU] max_abs_diff across K=1..=4 (static & Smolgen, N=16/32): {worst_all:.3e}");
}

#[test]
fn shared_weight_finite_difference_gradient_parity_k2_k3() {
    let device = NdArrayDevice::Cpu;
    let cfg = V4Config {
        entity_dim: 12,
        action_dim: 8,
        goal_dim: 4,
        d_model: 16,
        n_heads: 2,
        n_layers: 2,
        d_ff: 32,
        d_pol: 16,
        n_pol_heads: 2,
        pair_buckets: 8,
        hl_bins: 5,
        aux_probs: 1,
        aux_scalars: 1,
        schema_hash: 0x44E0_FD01,
        has_smolgen: true,
    };
    let cpu = init_cpu_net_full(cfg, 4444);
    let base_w = cpu.weights().to_vec();
    let layout = cfg.layout();

    let n = 6usize;
    let a = 4usize;
    let mut rng = SplitMix64::new(5555);
    let entities: Vec<f32> = (0..n * cfg.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    let mut mask = vec![1.0f32; n];
    mask[n - 1] = 0.0;
    let pair_codes: Vec<i64> = (0..n * n).map(|k| (k % cfg.pair_buckets) as i64).collect();
    let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
    let actions: Vec<f32> = (0..a * cfg.action_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    let actors: Vec<i64> = vec![0, 1, 2, -1];
    let targets: Vec<i64> = vec![1, 2, 3, 4];

    let eval_loss_ad = |weights: &[f32], k: u8, detach: bool, last_only: bool| -> (V4Model<AdCpu>, Tensor<AdCpu, 1>) {
        let model = V4Model::<AdCpu>::new(cfg, &device)
            .load_weights_from_flat(weights, &device)
            .expect("load ad");
        let t_ent = Tensor::<AdCpu, 3>::from_data(TensorData::new(entities.clone(), [1, n, cfg.entity_dim]), &device);
        let t_mask = Tensor::<AdCpu, 2>::from_data(TensorData::new(mask.clone(), [1, n]), &device);
        let t_pc = Tensor::<AdCpu, 3, Int>::from_data(TensorData::new(pair_codes.clone(), [1, n, n]), &device);
        let t_goal = Some(Tensor::<AdCpu, 2>::from_data(TensorData::new(goal.clone(), [1, cfg.goal_dim]), &device));
        let t_act = Tensor::<AdCpu, 3>::from_data(TensorData::new(actions.clone(), [1, a, cfg.action_dim]), &device);
        let t_ai = Tensor::<AdCpu, 2, Int>::from_data(TensorData::new(actors.clone(), [1, a]), &device);
        let t_ti = Tensor::<AdCpu, 2, Int>::from_data(TensorData::new(targets.clone(), [1, a]), &device);

        let outs = model.forward_recursive_passes(t_ent, t_mask, t_pc, t_goal, t_act, t_ai, t_ti, k, detach);
        let ds_w = recursive_deep_supervision_weights(k as usize);
        let mut total = Tensor::<AdCpu, 1>::zeros([1], &device);
        for (idx, (v, pq)) in outs.into_iter().enumerate() {
            if last_only && idx + 1 != k as usize {
                continue;
            }
            let w_t = if last_only { 1.0 } else { ds_w[idx] };
            let l_hl = (v.hl_logits.clone() * v.hl_logits).mean();
            let l_pol = (pq.policy_logits.clone() * pq.policy_logits).mean();
            let l_q = (pq.sibling_q.clone() * pq.sibling_q).mean();
            total = total + (l_hl + l_pol + l_q) * w_t;
        }
        (model, total)
    };

    let eval_scalar_f32 = |weights: &[f32], k: u8, last_only: bool| -> f32 {
        let model = V4Model::<CpuBackend>::new(cfg, &device)
            .load_weights_from_flat(weights, &device)
            .expect("load f32");
        let t_ent = Tensor::<CpuBackend, 3>::from_data(TensorData::new(entities.clone(), [1, n, cfg.entity_dim]), &device);
        let t_mask = Tensor::<CpuBackend, 2>::from_data(TensorData::new(mask.clone(), [1, n]), &device);
        let t_pc = Tensor::<CpuBackend, 3, Int>::from_data(TensorData::new(pair_codes.clone(), [1, n, n]), &device);
        let t_goal = Some(Tensor::<CpuBackend, 2>::from_data(TensorData::new(goal.clone(), [1, cfg.goal_dim]), &device));
        let t_act = Tensor::<CpuBackend, 3>::from_data(TensorData::new(actions.clone(), [1, a, cfg.action_dim]), &device);
        let t_ai = Tensor::<CpuBackend, 2, Int>::from_data(TensorData::new(actors.clone(), [1, a]), &device);
        let t_ti = Tensor::<CpuBackend, 2, Int>::from_data(TensorData::new(targets.clone(), [1, a]), &device);

        let outs = model.forward_recursive_passes(t_ent, t_mask, t_pc, t_goal, t_act, t_ai, t_ti, k, false);
        let ds_w = recursive_deep_supervision_weights(k as usize);
        let mut total = 0.0f32;
        for (idx, (v, pq)) in outs.into_iter().enumerate() {
            if last_only && idx + 1 != k as usize {
                continue;
            }
            let w_t = if last_only { 1.0 } else { ds_w[idx] };
            let hl = tensor_to_f32_vec(v.hl_logits);
            let pol = tensor_to_f32_vec(pq.policy_logits);
            let q = tensor_to_f32_vec(pq.sibling_q);
            let mean_sq = |xs: &[f32]| xs.iter().map(|x| x * x).sum::<f32>() / xs.len() as f32;
            total += (mean_sq(&hl) + mean_sq(&pol) + mean_sq(&q)) * w_t;
        }
        total
    };

    let eps = 1e-3f32;
    let mut worst_abs_err = 0.0f32;
    let mut worst_rel_err = 0.0f32;

    for &k in &[2u8, 3u8] {
        // 1) Full BPTT (`detach_between_passes = false`): exact central FD parity on shared weights.
        let (model, loss) = eval_loss_ad(&base_w, k, false, false);
        let grads = loss.backward();

        let g_enc = tensor_to_f32_vec(model.enc_linear.weight.grad(&grads).expect("enc grad"));
        let g_pt = tensor_to_f32_vec(model.pair_table.grad(&grads).expect("pt grad"));
        let g_ptd = tensor_to_f32_vec(
            model.pair_table_dyn.as_ref().unwrap().grad(&grads).expect("ptd grad"),
        );
        let g_qkv0 = tensor_to_f32_vec(model.layers[0].qkv.weight.grad(&grads).expect("qkv0 grad"));
        let g_sg0 = tensor_to_f32_vec(
            model.layers[0].smolgen_proj.as_ref().unwrap().weight.grad(&grads).expect("sg0 grad"),
        );
        let g_fn = tensor_to_f32_vec(model.final_norm.gamma.grad(&grads).expect("fn grad"));

        let probes: [(&str, usize, f32); 6] = [
            ("enc_linear[7]", layout.enc_proj.w_off + 7, g_enc[7]),
            ("pair_table[3]", layout.pair_table.off + 3, g_pt[3]),
            ("pair_table_dyn[3]", layout.pair_table_dyn.unwrap().off + 3, g_ptd[3]),
            ("layer0.qkv[19]", layout.layers[0].qkv.w_off + 19, g_qkv0[19]),
            ("layer0.smolgen[5]", layout.smolgen_projs[0].w_off + 5, g_sg0[5]),
            ("final_norm[4]", layout.final_norm.off + 4, g_fn[4]),
        ];

        for (name, flat_idx, analytic) in probes {
            assert!(analytic.is_finite(), "K={k} {name} analytic grad non-finite");
            let mut w_plus = base_w.clone();
            let mut w_minus = base_w.clone();
            w_plus[flat_idx] += eps;
            w_minus[flat_idx] -= eps;
            let fd = (eval_scalar_f32(&w_plus, k, false) - eval_scalar_f32(&w_minus, k, false))
                / (2.0 * eps);
            let err = (analytic - fd).abs();
            let denom = analytic.abs().max(fd.abs()).max(1e-4);
            let rel = err / denom;
            worst_abs_err = worst_abs_err.max(err);
            worst_rel_err = worst_rel_err.max(rel);
            assert!(
                err < 2e-3 || rel < 2e-2,
                "K={k} full-BPTT FD mismatch on {name}: analytic={analytic:.6e}, fd={fd:.6e}, err={err:.3e}, rel={rel:.3e}"
            );
        }

        // Verify full-BPTT grads are strictly non-zero
        let l2 = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(l2(&g_enc) > 1e-5 && l2(&g_qkv0) > 1e-5 && l2(&g_sg0) > 1e-5 && l2(&g_fn) > 1e-5);

        // 2) Detached mode (`detach_between_passes = true`) on last-pass-only loss:
        //    - `enc_linear` MUST STILL have finite non-zero gradient (`z` stays differentiable!)
        //    - Shared trunk `layer0.qkv` MUST have finite non-zero gradient AND differ from
        //      full-BPTT last-pass-only gradient (proving `.detach()` cut inter-pass backprop!).
        let (m_det, loss_det) = eval_loss_ad(&base_w, k, true, true);
        let grads_det = loss_det.backward();
        let g_enc_det = tensor_to_f32_vec(m_det.enc_linear.weight.grad(&grads_det).expect("enc det grad"));
        let g_qkv_det = tensor_to_f32_vec(m_det.layers[0].qkv.weight.grad(&grads_det).expect("qkv det grad"));
        let g_sg_det = tensor_to_f32_vec(
            m_det.layers[0].smolgen_proj.as_ref().unwrap().weight.grad(&grads_det).expect("sg det grad"),
        );

        let (m_bptt, loss_bptt) = eval_loss_ad(&base_w, k, false, true);
        let grads_bptt = loss_bptt.backward();
        let g_enc_bptt = tensor_to_f32_vec(m_bptt.enc_linear.weight.grad(&grads_bptt).expect("enc bptt grad"));
        let g_qkv_bptt = tensor_to_f32_vec(m_bptt.layers[0].qkv.weight.grad(&grads_bptt).expect("qkv bptt grad"));

        assert!(g_enc_det.iter().all(|v| v.is_finite()) && l2(&g_enc_det) > 1e-5, "detached enc_linear grad must stay non-zero (z differentiable)");
        assert!(g_qkv_det.iter().all(|v| v.is_finite()) && l2(&g_qkv_det) > 1e-5);
        assert!(g_sg_det.iter().all(|v| v.is_finite()) && l2(&g_sg_det) > 1e-6);
        assert!(
            max_abs_diff(&g_qkv_det, &g_qkv_bptt) > 1e-4,
            "K={k}: detached vs full-BPTT qkv grad must differ (proving detach works)"
        );
        assert!(
            max_abs_diff(&g_enc_det, &g_enc_bptt) > 1e-4,
            "K={k}: detached vs full-BPTT enc grad must differ (no indirect path through h_{{t-1}})"
        );
    }

    eprintln!(
        "[W44E FD grads] K=2,3 full-BPTT worst_abs_err={worst_abs_err:.4e}, worst_rel_err={worst_rel_err:.4e} + detached z-grad & cut verified"
    );
}

struct ChainBatch {
    entities: Vec<f32>,
    mask: Vec<f32>,
    pair_codes: Vec<i64>,
    actions: Vec<f32>,
    actors: Vec<i64>,
    targets: Vec<i64>,
    labels: Vec<usize>,
}

/// Builds a disjoint batch of 3-hop directed pointer-chasing graphs on 8 nodes (`1..=8`) plus
/// GlobalSummary token `0` (`N = 9`, `A = 8`), sampled **without replacement** from `perms`.
///
/// Each graph has TWO structurally identical disjoint directed 4-node chains (no reverse edges):
/// - Start chain: `perm[0] -> perm[1] -> perm[2] -> perm[3]` (only `perm[0]` marked as start)
/// - Distractor chain: `perm[4] -> perm[5] -> perm[6] -> perm[7]` (same degree profile, unmarked)
///
/// Because both `perm[3]` and `perm[7]` are degree-(in=1, out=0) sinks with no edge to nodes at
/// distance <= 1 from `perm[0]`, neither 1-hop nor 2-hop exclusion can distinguish `perm[3]` from
/// `perm[7]` — only 3 recursive attention hops (`K = 3`) propagate the start marker to `perm[3]`.
fn build_3hop_chain_batch_from_perms(
    perms: &[[usize; 8]],
    entity_dim: usize,
    action_dim: usize,
) -> ChainBatch {
    let b = perms.len();
    let n = 9usize; // token 0 = GlobalSummary, tokens 1..=8 = 8 graph nodes
    let a = 8usize;
    let mut entities = vec![0.0f32; b * n * entity_dim];
    let mask = vec![1.0f32; b * n];
    let mut pair_codes = vec![0i64; b * n * n];
    let actions = vec![0.0f32; b * a * action_dim];
    let mut actors = vec![0i64; b * a];
    let mut targets = vec![0i64; b * a];
    let mut labels = Vec::with_capacity(b);

    for (bi, perm) in perms.iter().enumerate() {
        // GlobalSummary token 0
        entities[(bi * n) * entity_dim] = 1.0;
        // Start node perm[0]
        entities[(bi * n + perm[0]) * entity_dim + 1] = 1.0;

        let pc_base = bi * n * n;
        for i in 0..n {
            pair_codes[pc_base + i * n + i] = 3; // self
        }
        // Directed incoming edge code 1 (v <- u) and outgoing edge code 2 (u -> v) on TWO
        // disjoint 4-node directed paths (NO cycle!). By exact 2-hop neighborhood isomorphism,
        // h^(t)[perm[3]] == h^(t)[perm[7]] for t in {1, 2} for ANY 1-layer Transformer weights
        // (capping K=1 and K=2 at <=50% acc and CE >= ln(2)), while K=3 breaks symmetry!
        for &(u, v) in &[
            (perm[0], perm[1]),
            (perm[1], perm[2]),
            (perm[2], perm[3]),
            (perm[4], perm[5]),
            (perm[5], perm[6]),
            (perm[6], perm[7]),
        ] {
            pair_codes[pc_base + v * n + u] = 1;
            pair_codes[pc_base + u * n + v] = 2;
        }

        for ai in 0..a {
            actors[bi * a + ai] = 0;
            targets[bi * a + ai] = (ai + 1) as i64;
        }
        labels.push(perm[3] - 1);
    }

    ChainBatch {
        entities,
        mask,
        pair_codes,
        actions,
        actors,
        targets,
        labels,
    }
}

fn sample_unique_perms_without_replacement(count: usize, seed: u64) -> Vec<[usize; 8]> {
    let mut rng = SplitMix64::new(seed);
    let mut seen = std::collections::HashSet::with_capacity(count);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let mut perm = [1usize, 2, 3, 4, 5, 6, 7, 8];
        for i in (1..8).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }
        if seen.insert(perm) {
            out.push(perm);
        }
    }
    out
}

fn eval_policy_ce_and_acc(logits: &[f32], labels: &[usize], a: usize) -> (f32, f32) {
    let b = labels.len();
    let mut total_ce = 0.0f32;
    let mut correct = 0usize;
    for (bi, &lbl) in labels.iter().enumerate() {
        let row = &logits[bi * a..(bi + 1) * a];
        for (ai, &v) in row.iter().enumerate() {
            assert!(
                v.is_finite(),
                "non-finite policy logit at sample {bi} action {ai}: {v}"
            );
        }
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = row.iter().map(|&v| (v - mx).exp()).sum();
        total_ce += -(row[lbl] - mx - z.ln());
        let pred = row
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        if pred == lbl {
            correct += 1;
        }
    }
    (total_ce / b as f32, correct as f32 / b as f32)
}

#[test]
fn astra_adversarial_gate_3hop_chain_k3_vs_k1() {
    let device = NdArrayDevice::Cpu;
    let cfg = V4Config {
        entity_dim: 4,
        action_dim: 4,
        goal_dim: 0,
        d_model: 32,
        n_heads: 2,
        n_layers: 1, // Single layer: 1 pass = 1 attention hop, 3 passes = 3 hops!
        d_ff: 64,
        d_pol: 32,
        n_pol_heads: 2,
        pair_buckets: 4,
        hl_bins: 5,
        aux_probs: 0,
        aux_scalars: 0,
        schema_hash: 0x44E0_AD01,
        has_smolgen: false,
    };

    let b_train = 64usize;
    let b_eval = 64usize;
    let n = 9usize;
    let a = 8usize;

    // Sample train & held-out eval permutations WITHOUT replacement (strict 0 overlap!).
    let all_perms = sample_unique_perms_without_replacement(b_train + b_eval, 0x44F0_3B09);
    let (train_perms, eval_perms) = all_perms.split_at(b_train);
    let train_set: std::collections::HashSet<[usize; 8]> = train_perms.iter().copied().collect();
    let eval_set: std::collections::HashSet<[usize; 8]> = eval_perms.iter().copied().collect();
    assert_eq!(train_set.len(), b_train, "train permutations must be unique");
    assert_eq!(eval_set.len(), b_eval, "eval permutations must be unique");
    assert_eq!(
        train_set.intersection(&eval_set).count(),
        0,
        "held-out eval set must have zero overlap with train set"
    );

    let train = build_3hop_chain_batch_from_perms(train_perms, cfg.entity_dim, cfg.action_dim);
    let eval = build_3hop_chain_batch_from_perms(eval_perms, cfg.entity_dim, cfg.action_dim);

    let cpu_init = CpuV4Net::deterministic_init(cfg, 44_001).expect("init 1-layer");
    let mut model = V4Model::<AdCpu>::new(cfg, &device)
        .load_weights_from_flat(cpu_init.weights(), &device)
        .expect("load ad");
    let mut optim = V4FusedAdamWConfig::new()
        .with_weight_decay(0.0)
        .with_max_grad_norm(Some(1.0))
        .init::<AdCpu>();

    let t_ent = Tensor::<AdCpu, 3>::from_data(TensorData::new(train.entities, [b_train, n, cfg.entity_dim]), &device);
    let t_mask = Tensor::<AdCpu, 2>::from_data(TensorData::new(train.mask, [b_train, n]), &device);
    let t_pc = Tensor::<AdCpu, 3, Int>::from_data(TensorData::new(train.pair_codes, [b_train, n, n]), &device);
    let t_act = Tensor::<AdCpu, 3>::from_data(TensorData::new(train.actions, [b_train, a, cfg.action_dim]), &device);
    let t_ai = Tensor::<AdCpu, 2, Int>::from_data(TensorData::new(train.actors, [b_train, a]), &device);
    let t_ti = Tensor::<AdCpu, 2, Int>::from_data(TensorData::new(train.targets, [b_train, a]), &device);

    let mut one_hot = vec![0.0f32; b_train * a];
    for (bi, &lbl) in train.labels.iter().enumerate() {
        one_hot[bi * a + lbl] = 1.0;
    }
    let t_oh = Tensor::<AdCpu, 2>::from_data(TensorData::new(one_hot, [b_train, a]), &device);

    let ds_w = recursive_deep_supervision_weights(3);
    for step in 0..120 {
        let outs = model.forward_recursive_passes(
            t_ent.clone(),
            t_mask.clone(),
            t_pc.clone(),
            None,
            t_act.clone(),
            t_ai.clone(),
            t_ti.clone(),
            3,
            false,
        );
        let mut loss = Tensor::<AdCpu, 1>::zeros([1], &device);
        for (idx, (_, pq)) in outs.into_iter().enumerate() {
            let log_p = log_softmax(pq.policy_logits, 1);
            let ce = (log_p * t_oh.clone()).sum_dim(1).neg().mean();
            loss = loss + ce * ds_w[idx];
        }
        let grads = loss.backward();
        // Decaying LR + grad clip settles cleanly past the `ln(2)` two-sink saddle across CPUs.
        let lr = 1.2e-2 * (1.0 - 0.8 * (step as f64 / 120.0));
        model = optim.step(lr, model, grads);
    }

    // Evaluate strictly disjoint held-out batch on the SAME trained model: K=1 vs K=2 vs K=3!
    let eval_model = model.valid();
    let e_ent = Tensor::<CpuBackend, 3>::from_data(TensorData::new(eval.entities, [b_eval, n, cfg.entity_dim]), &device);
    let e_mask = Tensor::<CpuBackend, 2>::from_data(TensorData::new(eval.mask, [b_eval, n]), &device);
    let e_pc = Tensor::<CpuBackend, 3, Int>::from_data(TensorData::new(eval.pair_codes, [b_eval, n, n]), &device);
    let e_act = Tensor::<CpuBackend, 3>::from_data(TensorData::new(eval.actions, [b_eval, a, cfg.action_dim]), &device);
    let e_ai = Tensor::<CpuBackend, 2, Int>::from_data(TensorData::new(eval.actors, [b_eval, a]), &device);
    let e_ti = Tensor::<CpuBackend, 2, Int>::from_data(TensorData::new(eval.targets, [b_eval, a]), &device);

    let eval_outs = eval_model.forward_recursive_passes(e_ent, e_mask, e_pc, None, e_act, e_ai, e_ti, 3, false);
    let (ce1, acc1) = eval_policy_ce_and_acc(&tensor_to_f32_vec(eval_outs[0].1.policy_logits.clone()), &eval.labels, a);
    let (ce2, acc2) = eval_policy_ce_and_acc(&tensor_to_f32_vec(eval_outs[1].1.policy_logits.clone()), &eval.labels, a);
    let (ce3, acc3) = eval_policy_ce_and_acc(&tensor_to_f32_vec(eval_outs[2].1.policy_logits.clone()), &eval.labels, a);

    eprintln!(
        "[W44E/44F Astra Adversarial Gate (3-hop disjoint directed chains, 0 overlap, held-out B={b_eval})] K=1: CE={ce1:.4}, acc={:.1}% | K=2: CE={ce2:.4}, acc={:.1}% | K=3: CE={ce3:.4}, acc={:.1}%",
        acc1 * 100.0,
        acc2 * 100.0,
        acc3 * 100.0,
    );

    assert!(
        ce3 < ce1 && ce3 < ce2 && acc3 > acc1 && acc3 > acc2,
        "expected recursive K=3 (CE={ce3:.4}, acc={acc3:.3}) to strictly beat both K=1 (CE={ce1:.4}, acc={acc1:.3}) and K=2 (CE={ce2:.4}, acc={acc2:.3}) on 3-hop directed chains"
    );
}
