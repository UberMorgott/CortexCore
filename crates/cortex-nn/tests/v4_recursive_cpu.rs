//! Wave 44E CPU recursive refinement tests:
//! 1. `K == 1` 100% `to_bits()` bit-exact parity across `CpuV4Net`, `CpuV4VnniNet`, `CpuV4W4Net`
//!    (static & Smolgen, `N in {1, 16, 63, 64}`, `A in {0, 1, 8, 16}`, masks & ties, empty `z_init`).
//! 2. Cache contamination guard (`forward_adaptive_into(K=3)` never corrupts keyed trunk cache
//!    slots and never leaves `kv_valid == true`, nor reuses stale policy K/V across passes).
//! 3. Early-exit trigger unit tests (validation, margin-only, entropy-only, short-circuit, `A < 2`,
//!    ties, non-finite logits, `fixed(3)` always runs 3, `K=1` empty `z_init`, short `z_init` panic).
//! 4. Counting `#[global_allocator]` + `black_box` zero-allocation proof (`allocs == 0 && bytes == 0`)
//!    for warmed `K=1`, `K=3` fixed, and `K=1..4` adaptive across FP32, W8, W4.
//! 5. Per-pass (`K=1, 2, 3`) W8 & W4 vs FP32 parity and `VnniBackend::Scalar` bit-exactness.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use cortex_env::SplitMix64;
use cortex_nn::v4_cpu::{
    V4Refinement, hl_normalized_entropy, policy_top2_margin,
};
use cortex_nn::{
    CpuV4Net, CpuV4Scratch, CpuV4Value, CpuV4VnniNet, CpuV4VnniScratch, CpuV4W4Net, CpuV4W4Scratch,
    PairBiasSpec, V4Config, V4StateRef, VnniBackend,
};

struct CountingAlloc;

thread_local! {
    static ALLOC_STATS: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

fn record_alloc(bytes: usize) {
    let _ = ALLOC_STATS.try_with(|stats| {
        if let Some((count, total_bytes)) = stats.get() {
            stats.set(Some((count + 1, total_bytes + bytes)));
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

fn small_v4_cfg(has_smolgen: bool) -> V4Config {
    V4Config {
        entity_dim: 24,
        action_dim: 16,
        goal_dim: 8,
        d_model: 64,
        n_heads: 4,
        n_layers: 2,
        d_ff: 128,
        d_pol: 32,
        n_pol_heads: 2,
        pair_buckets: 32,
        hl_bins: 21,
        aux_probs: 4,
        aux_scalars: 2,
        schema_hash: 0x44E0_0001,
        has_smolgen,
    }
}

fn init_cpu_net_with_smolgen_weights(cfg: V4Config, seed: u64) -> CpuV4Net {
    let base = CpuV4Net::deterministic_init(cfg, seed).expect("init v4");
    let mut w = base.weights().to_vec();
    let layout = cfg.layout();
    let mut rng = SplitMix64::new(seed ^ 0x5EED_CAFE);
    // Give FiLM and Smolgen non-zero weights so every branch is exercised.
    if let Some(fp) = layout.film_proj {
        for v in &mut w[fp.w_off..fp.w_off + fp.d_in * fp.d_out] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.15;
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

struct SampleInput {
    entities: Vec<f32>,
    mask: Vec<f32>,
    pair_codes: Vec<u32>,
    goal: Vec<f32>,
    actions: Vec<f32>,
    actors: Vec<i16>,
    targets: Vec<i16>,
}

impl SampleInput {
    fn generate(cfg: &V4Config, n: usize, a: usize, seed: u64, force_tie: bool) -> Self {
        let mut rng = SplitMix64::new(seed);
        let entities: Vec<f32> = (0..n * cfg.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut mask = vec![1.0f32; n];
        if n >= 4 {
            mask[n - 1] = 0.0;
            mask[n - 2] = 0.0;
        }
        let pair_codes: Vec<u32> = (0..n * n)
            .map(|k| {
                PairBiasSpec::pack_pair_code(
                    (k % 16) as u8,
                    ((k / 3) % 2) as u8,
                    ((k / 5) % 2) as u8,
                    ((k / 7) % 2) as u8,
                    (k % 9) as u8,
                    if k % 13 == 0 { 1 } else { 0 },
                )
            })
            .collect();
        let goal: Vec<f32> = (0..cfg.goal_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut actions: Vec<f32> = (0..a * cfg.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let valid_n = if n >= 4 { n - 2 } else { n };
        let mut actors: Vec<i16> = (0..a)
            .map(|i| if i % 5 == 0 { -1 } else { (i % valid_n) as i16 })
            .collect();
        let mut targets: Vec<i16> = (0..a)
            .map(|i| if i % 4 == 0 { -1 } else { ((i * 3 + 1) % valid_n) as i16 })
            .collect();
        if force_tie && a >= 2 {
            let ad = cfg.action_dim;
            let first: Vec<f32> = actions[..ad].to_vec();
            actions[ad..2 * ad].copy_from_slice(&first);
            actors[1] = actors[0];
            targets[1] = targets[0];
        }
        Self {
            entities,
            mask,
            pair_codes,
            goal,
            actions,
            actors,
            targets,
        }
    }

    fn state(&self) -> V4StateRef<'_> {
        V4StateRef {
            entities_flat: &self.entities,
            entity_mask: &self.mask,
            pair_codes: &self.pair_codes,
            goal: &self.goal,
        }
    }
}

fn assert_value_bit_exact(label: &str, a: &CpuV4Value, b: &CpuV4Value) {
    assert_eq!(
        a.value_unit.to_bits(),
        b.value_unit.to_bits(),
        "{label}: value_unit bits mismatch ({} vs {})",
        a.value_unit,
        b.value_unit
    );
    assert_eq!(a.aux_probs_len, b.aux_probs_len, "{label}: aux_probs_len");
    for i in 0..a.aux_probs_len as usize {
        assert_eq!(
            a.aux_probs[i].to_bits(),
            b.aux_probs[i].to_bits(),
            "{label}: aux_probs[{i}] bits mismatch"
        );
    }
    assert_eq!(
        a.aux_scalars_len, b.aux_scalars_len,
        "{label}: aux_scalars_len"
    );
    for i in 0..a.aux_scalars_len as usize {
        assert_eq!(
            a.aux_scalars[i].to_bits(),
            b.aux_scalars[i].to_bits(),
            "{label}: aux_scalars[{i}] bits mismatch"
        );
    }
}

fn assert_slice_bit_exact(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{label}: len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}[{i}] bits mismatch ({x} vs {y})"
        );
    }
}

#[test]
fn k1_bit_exact_parity_fp32_w8_w4_static_and_smolgen() {
    for &has_smolgen in &[false, true] {
        let cfg = small_v4_cfg(has_smolgen);
        let fp32 = init_cpu_net_with_smolgen_weights(cfg, 1001 + has_smolgen as u64);
        let w8 = CpuV4VnniNet::from_cpu_v4(fp32.clone());
        let w4 = CpuV4W4Net::from_v4_net(&fp32);

        let mut sc_fp32_ref = CpuV4Scratch::for_config(&cfg, 64, 16, 4);
        let mut sc_fp32_ad = CpuV4Scratch::for_config(&cfg, 64, 16, 4);
        let mut sc_w8_ref = CpuV4VnniScratch::for_config(&cfg, 64, 16, 4);
        let mut sc_w8_ad = CpuV4VnniScratch::for_config(&cfg, 64, 16, 4);
        let mut sc_w4_ref = CpuV4W4Scratch::for_config(&cfg, 64, 16, 4);
        let mut sc_w4_ad = CpuV4W4Scratch::for_config(&cfg, 64, 16, 4);

        let k1_fixed = V4Refinement::fixed(1).expect("fixed(1)");
        let k1_new = V4Refinement::new(1, 0.5, 0.5).expect("new(1)");

        for &n in &[1usize, 16, 63, 64] {
            for &a in &[0usize, 1, 8, 16] {
                let sample = SampleInput::generate(
                    &cfg,
                    n,
                    a,
                    ((n as u64) << 16) ^ (a as u64) ^ (has_smolgen as u64 * 999),
                    a >= 8,
                );
                let mut ref_pol = vec![0.0f32; a];
                let mut ref_q = vec![0.0f32; a];
                let mut ad_pol = vec![0.0f32; a];
                let mut ad_q = vec![0.0f32; a];

                // FP32
                fp32.forward_trunk(
                    &sample.entities,
                    &sample.mask,
                    &sample.pair_codes,
                    &sample.goal,
                    &mut sc_fp32_ref,
                );
                let v_ref = fp32.forward_value(&mut sc_fp32_ref);
                fp32.forward_policy_q_into(
                    &sample.actions,
                    &sample.actors,
                    &sample.targets,
                    &mut sc_fp32_ref,
                    &mut ref_pol,
                    &mut ref_q,
                );
                for &rcfg in &[k1_fixed, k1_new] {
                    let out = fp32.forward_adaptive_into(
                        sample.state(),
                        &sample.actions,
                        &sample.actors,
                        &sample.targets,
                        rcfg,
                        &mut sc_fp32_ad,
                        &mut [], // empty z_init must be accepted for K=1
                        &mut ad_pol,
                        &mut ad_q,
                    );
                    assert_eq!(out.passes, 1);
                    assert_value_bit_exact("fp32", &v_ref, &out.value);
                    assert_slice_bit_exact("fp32 hl", sc_fp32_ref.hl_logits(), sc_fp32_ad.hl_logits());
                    assert_slice_bit_exact(
                        "fp32 aux_p",
                        sc_fp32_ref.aux_prob_logits(),
                        sc_fp32_ad.aux_prob_logits(),
                    );
                    assert_slice_bit_exact(
                        "fp32 aux_s",
                        sc_fp32_ref.aux_scalar_outputs(),
                        sc_fp32_ad.aux_scalar_outputs(),
                    );
                    assert_slice_bit_exact("fp32 pol", &ref_pol, &ad_pol);
                    assert_slice_bit_exact("fp32 q", &ref_q, &ad_q);
                }

                // W8 VNNI
                w8.forward_trunk(
                    &sample.entities,
                    &sample.mask,
                    &sample.pair_codes,
                    &sample.goal,
                    &mut sc_w8_ref,
                );
                let v_ref = w8.forward_value(&mut sc_w8_ref);
                w8.forward_policy_q_into(
                    &sample.actions,
                    &sample.actors,
                    &sample.targets,
                    &mut sc_w8_ref,
                    &mut ref_pol,
                    &mut ref_q,
                );
                let out = w8.forward_adaptive_into(
                    sample.state(),
                    &sample.actions,
                    &sample.actors,
                    &sample.targets,
                    k1_fixed,
                    &mut sc_w8_ad,
                    &mut [],
                    &mut ad_pol,
                    &mut ad_q,
                );
                assert_eq!(out.passes, 1);
                assert_value_bit_exact("w8", &v_ref, &out.value);
                assert_slice_bit_exact("w8 hl", sc_w8_ref.hl_logits(), sc_w8_ad.hl_logits());
                assert_slice_bit_exact("w8 pol", &ref_pol, &ad_pol);
                assert_slice_bit_exact("w8 q", &ref_q, &ad_q);

                // W4 Group32 VNNI
                w4.forward_trunk(
                    &sample.entities,
                    &sample.mask,
                    &sample.pair_codes,
                    &sample.goal,
                    &mut sc_w4_ref,
                );
                let v_ref = w4.forward_value(&mut sc_w4_ref);
                w4.forward_policy_q_into(
                    &sample.actions,
                    &sample.actors,
                    &sample.targets,
                    &mut sc_w4_ref,
                    &mut ref_pol,
                    &mut ref_q,
                );
                let out = w4.forward_adaptive_into(
                    sample.state(),
                    &sample.actions,
                    &sample.actors,
                    &sample.targets,
                    k1_fixed,
                    &mut sc_w4_ad,
                    &mut [],
                    &mut ad_pol,
                    &mut ad_q,
                );
                assert_eq!(out.passes, 1);
                assert_value_bit_exact("w4", &v_ref, &out.value);
                assert_slice_bit_exact("w4 hl", sc_w4_ref.hl_logits(), sc_w4_ad.hl_logits());
                assert_slice_bit_exact("w4 pol", &ref_pol, &ad_pol);
                assert_slice_bit_exact("w4 q", &ref_q, &ad_q);
            }
        }
    }
}

#[test]
fn cache_contamination_and_kv_invalidation_fp32_w8_w4() {
    let cfg = small_v4_cfg(true);
    let fp32 = init_cpu_net_with_smolgen_weights(cfg, 2026);
    let w8 = CpuV4VnniNet::from_cpu_v4(fp32.clone());
    let w4 = CpuV4W4Net::from_v4_net(&fp32);

    let n = 16;
    let a = 8;
    let s_a = SampleInput::generate(&cfg, n, a, 111, false);
    let s_b = SampleInput::generate(&cfg, n, a, 222, false);
    let k3 = V4Refinement::fixed(3).expect("fixed(3)");
    let mut z_init = vec![0.0f32; n * cfg.d_model];

    // --- FP32 ---
    {
        let mut sc = CpuV4Scratch::for_config(&cfg, n, a, 4);
        assert!(!fp32.forward_trunk_cached(
            10, 1, &s_a.entities, &s_a.mask, &s_a.pair_codes, &s_a.goal, &mut sc
        ));
        let va_ref = fp32.forward_value(&mut sc);
        let (mut pa_ref, mut qa_ref) = (vec![0.0; a], vec![0.0; a]);
        fp32.forward_policy_q_into(&s_a.actions, &s_a.actors, &s_a.targets, &mut sc, &mut pa_ref, &mut qa_ref);

        assert!(!fp32.forward_trunk_cached(
            20, 2, &s_b.entities, &s_b.mask, &s_b.pair_codes, &s_b.goal, &mut sc
        ));
        let vb_ref = fp32.forward_value(&mut sc);
        let (mut pb_ref, mut qb_ref) = (vec![0.0; a], vec![0.0; a]);
        fp32.forward_policy_q_into(&s_b.actions, &s_b.actors, &s_b.targets, &mut sc, &mut pb_ref, &mut qb_ref);

        let (mut p_ad, mut q_ad) = (vec![0.0; a], vec![0.0; a]);
        let out = fp32.forward_adaptive_into(
            s_a.state(), &s_a.actions, &s_a.actors, &s_a.targets, k3, &mut sc, &mut z_init, &mut p_ad, &mut q_ad
        );
        assert_eq!(out.passes, 3);
        assert!(!sc.active_kv_cached(), "FP32 forward_adaptive_into must not leave kv_valid=true");

        // Slot 1 (hash 20) must remain an intact cache HIT with exact K=1 outputs.
        assert!(fp32.forward_trunk_cached(
            20, 2, &s_b.entities, &s_b.mask, &s_b.pair_codes, &s_b.goal, &mut sc
        ));
        let vb_after = fp32.forward_value(&mut sc);
        let (mut pb_after, mut qb_after) = (vec![0.0; a], vec![0.0; a]);
        fp32.forward_policy_q_into(&s_b.actions, &s_b.actors, &s_b.targets, &mut sc, &mut pb_after, &mut qb_after);
        assert_value_bit_exact("fp32 slot1 intact", &vb_ref, &vb_after);
        assert_slice_bit_exact("fp32 slot1 pol", &pb_ref, &pb_after);
        assert_slice_bit_exact("fp32 slot1 q", &qb_ref, &qb_after);

        // Slot 0 (hash 10) was overwritten as unkeyed -> MUST miss and recompute exact K=1, NOT K=3!
        assert!(!fp32.forward_trunk_cached(
            10, 1, &s_a.entities, &s_a.mask, &s_a.pair_codes, &s_a.goal, &mut sc
        ));
        let va_after = fp32.forward_value(&mut sc);
        let (mut pa_after, mut qa_after) = (vec![0.0; a], vec![0.0; a]);
        fp32.forward_policy_q_into(&s_a.actions, &s_a.actors, &s_a.targets, &mut sc, &mut pa_after, &mut qa_after);
        assert_value_bit_exact("fp32 slot0 uncontaminated", &va_ref, &va_after);
        assert_slice_bit_exact("fp32 slot0 pol", &pa_ref, &pa_after);
        assert_slice_bit_exact("fp32 slot0 q", &qa_ref, &qa_after);
        // Confirm K=3 actually changed policy logits vs K=1 (not stale pass-1 KV).
        let diff_k3_k1 = max_abs_diff_finite(&p_ad, &pa_ref);
        assert!(diff_k3_k1 > 1e-4, "expected K=3 policy logits to differ from K=1, got {diff_k3_k1}");
    }

    // --- W8 ---
    {
        let mut sc = CpuV4VnniScratch::for_config(&cfg, n, a, 4);
        assert!(!w8.forward_trunk_cached(
            10, 1, &s_a.entities, &s_a.mask, &s_a.pair_codes, &s_a.goal, &mut sc
        ));
        let va_ref = w8.forward_value(&mut sc);
        assert!(!w8.forward_trunk_cached(
            20, 2, &s_b.entities, &s_b.mask, &s_b.pair_codes, &s_b.goal, &mut sc
        ));
        let vb_ref = w8.forward_value(&mut sc);

        let (mut p_ad, mut q_ad) = (vec![0.0; a], vec![0.0; a]);
        let out = w8.forward_adaptive_into(
            s_a.state(), &s_a.actions, &s_a.actors, &s_a.targets, k3, &mut sc, &mut z_init, &mut p_ad, &mut q_ad
        );
        assert_eq!(out.passes, 3);
        assert!(!sc.active_kv_cached(), "W8 forward_adaptive_into must not leave kv_valid=true");
        assert!(w8.forward_trunk_cached(
            20, 2, &s_b.entities, &s_b.mask, &s_b.pair_codes, &s_b.goal, &mut sc
        ));
        assert_value_bit_exact("w8 slot1 intact", &vb_ref, &w8.forward_value(&mut sc));
        assert!(!w8.forward_trunk_cached(
            10, 1, &s_a.entities, &s_a.mask, &s_a.pair_codes, &s_a.goal, &mut sc
        ));
        assert_value_bit_exact("w8 slot0 uncontaminated", &va_ref, &w8.forward_value(&mut sc));
    }

    // --- W4 ---
    {
        let mut sc = CpuV4W4Scratch::for_config(&cfg, n, a, 4);
        assert!(!w4.forward_trunk_cached(
            10, 1, &s_a.entities, &s_a.mask, &s_a.pair_codes, &s_a.goal, &mut sc
        ));
        let va_ref = w4.forward_value(&mut sc);
        assert!(!w4.forward_trunk_cached(
            20, 2, &s_b.entities, &s_b.mask, &s_b.pair_codes, &s_b.goal, &mut sc
        ));
        let vb_ref = w4.forward_value(&mut sc);

        let (mut p_ad, mut q_ad) = (vec![0.0; a], vec![0.0; a]);
        let out = w4.forward_adaptive_into(
            s_a.state(), &s_a.actions, &s_a.actors, &s_a.targets, k3, &mut sc, &mut z_init, &mut p_ad, &mut q_ad
        );
        assert_eq!(out.passes, 3);
        assert!(!sc.active_kv_cached(), "W4 forward_adaptive_into must not leave kv_valid=true");
        assert!(w4.forward_trunk_cached(
            20, 2, &s_b.entities, &s_b.mask, &s_b.pair_codes, &s_b.goal, &mut sc
        ));
        assert_value_bit_exact("w4 slot1 intact", &vb_ref, &w4.forward_value(&mut sc));
        assert!(!w4.forward_trunk_cached(
            10, 1, &s_a.entities, &s_a.mask, &s_a.pair_codes, &s_a.goal, &mut sc
        ));
        assert_value_bit_exact("w4 slot0 uncontaminated", &va_ref, &w4.forward_value(&mut sc));
    }
}

#[test]
fn refinement_config_and_early_exit_trigger_rules() {
    // Validation
    assert!(V4Refinement::new(0, 0.5, 0.5).is_err());
    assert!(V4Refinement::new(5, 0.5, 0.5).is_err());
    assert!(V4Refinement::new(2, -0.01, 0.5).is_err());
    assert!(V4Refinement::new(2, f32::NAN, 0.5).is_err());
    assert!(V4Refinement::new(2, f32::INFINITY, 0.5).is_err());
    assert!(V4Refinement::new(2, 0.5, -0.01).is_err());
    assert!(V4Refinement::new(2, 0.5, 1.01).is_err());
    assert!(V4Refinement::new(2, 0.5, f32::NAN).is_err());
    assert!(V4Refinement::fixed(0).is_err());
    assert!(V4Refinement::fixed(5).is_err());
    assert!(V4Refinement::adaptive(-1.0, 0.5).is_err());

    let peaked_hl = [20.0f32, -20.0, -20.0, -20.0];
    let uniform_hl = [0.0f32; 8];
    assert!(hl_normalized_entropy(&peaked_hl).unwrap() < 1e-6);
    assert!((hl_normalized_entropy(&uniform_hl).unwrap() - 1.0).abs() < 1e-6);
    assert_eq!(hl_normalized_entropy(&[1.0]), Some(0.0));
    assert_eq!(hl_normalized_entropy(&[]), Some(0.0));
    assert_eq!(hl_normalized_entropy(&[0.0, f32::NAN]), None);

    // Top-2 margin
    assert_eq!(policy_top2_margin(&[3.0, 1.0, 2.5]), Some(0.5));
    assert_eq!(policy_top2_margin(&[2.0, 2.0, 1.0]), Some(0.0)); // tie -> 0.0
    assert_eq!(policy_top2_margin(&[5.0]), Some(f32::INFINITY)); // A < 2 disabled
    assert_eq!(policy_top2_margin(&[]), Some(f32::INFINITY));
    assert_eq!(policy_top2_margin(&[1.0, f32::INFINITY]), None);
    assert_eq!(policy_top2_margin(&[f32::NAN]), None);

    // Margin-only (tau_entropy == 1.0 disables entropy even on uniform HL)
    let margin_only = V4Refinement::new(4, 0.5, 1.0).unwrap();
    assert!(margin_only.should_continue(1, &[2.0, 1.6], &peaked_hl)); // 0.4 < 0.5
    assert!(!margin_only.should_continue(1, &[2.0, 1.5], &uniform_hl)); // strict <: 0.5 !< 0.5
    assert!(margin_only.should_continue(1, &[2.0, 2.0], &peaked_hl)); // tie: 0.0 < 0.5
    assert!(!margin_only.should_continue(1, &[2.0], &uniform_hl)); // A < 2 disables margin
    assert!(!margin_only.should_continue(1, &[], &uniform_hl)); // A == 0 disables margin
    assert!(!margin_only.should_continue(4, &[2.0, 2.0], &uniform_hl)); // cap at max_passes

    // Entropy-only (tau_margin == 0.0 disables margin even on ties)
    let entropy_only = V4Refinement::new(4, 0.0, 0.5).unwrap();
    assert!(!entropy_only.should_continue(1, &[1.0, 1.0], &peaked_hl)); // ties ignored, H ~ 0 <= 0.5
    assert!(entropy_only.should_continue(1, &[10.0, 0.0], &uniform_hl)); // H == 1.0 > 0.5
    assert!(!entropy_only.should_continue(1, &[10.0, 0.0], &[0.0])); // bins <= 1 -> H == 0.0

    // Short-circuit: margin triggers -> returns true even with peaked HL
    let both = V4Refinement::adaptive(0.5, 0.9).unwrap();
    assert_eq!(both.max_passes(), 4);
    assert!(both.should_continue(1, &[1.0, 0.9], &peaked_hl));
    assert!(!both.should_continue(1, &[2.0, 0.0], &peaked_hl));
    assert!(both.should_continue(1, &[2.0, 0.0], &uniform_hl));

    // Non-finite logits NEVER silently claim confidence
    let both_disabled = V4Refinement::new(3, 0.0, 1.0).unwrap();
    assert!(!both_disabled.should_continue(1, &[1.0, 1.0], &uniform_hl));
    assert!(both_disabled.should_continue(1, &[f32::NAN, 1.0], &peaked_hl));
    assert!(both_disabled.should_continue(1, &[1.0], &[0.0, f32::INFINITY]));
    assert!(both_disabled.should_continue(1, &[f32::NEG_INFINITY], &peaked_hl));
    assert!(!both_disabled.should_continue(3, &[f32::NAN], &[f32::NAN])); // still respects max_passes

    // Fixed mode always runs exact passes
    let fixed3 = V4Refinement::fixed(3).unwrap();
    assert!(fixed3.is_fixed());
    assert!(fixed3.should_continue(1, &[100.0, 0.0], &peaked_hl));
    assert!(fixed3.should_continue(2, &[], &peaked_hl));
    assert!(!fixed3.should_continue(3, &[0.0, 0.0], &uniform_hl));

    // End-to-end adaptive pass count on CpuV4Net
    let cfg = small_v4_cfg(true);
    let net = init_cpu_net_with_smolgen_weights(cfg, 3030);
    let sample = SampleInput::generate(&cfg, 16, 8, 4040, false);
    let mut sc = CpuV4Scratch::for_config(&cfg, 16, 8, 2);
    let mut z = vec![0.0f32; 16 * cfg.d_model];
    let mut pol = vec![0.0f32; 8];
    let mut q = vec![0.0f32; 8];

    // Both triggers disabled -> early exit after pass 1
    let out1 = net.forward_adaptive_into(
        sample.state(), &sample.actions, &sample.actors, &sample.targets,
        V4Refinement::new(4, 0.0, 1.0).unwrap(), &mut sc, &mut z, &mut pol, &mut q
    );
    assert_eq!(out1.passes, 1);

    // Impossible margin threshold -> runs all 4 passes
    let out4 = net.forward_adaptive_into(
        sample.state(), &sample.actions, &sample.actors, &sample.targets,
        V4Refinement::adaptive(1e6, 1.0).unwrap(), &mut sc, &mut z, &mut pol, &mut q
    );
    assert_eq!(out4.passes, 4);

    // Fixed(3) with A == 0 -> still runs 3 passes
    let out3 = net.forward_adaptive_into(
        sample.state(), &[], &[], &[], fixed3, &mut sc, &mut z, &mut [], &mut []
    );
    assert_eq!(out3.passes, 3);
}

#[test]
#[should_panic(expected = "z_init len")]
fn k_gt_1_panics_on_short_z_init() {
    let cfg = small_v4_cfg(false);
    let net = init_cpu_net_with_smolgen_weights(cfg, 5050);
    let sample = SampleInput::generate(&cfg, 8, 4, 6060, false);
    let mut sc = CpuV4Scratch::for_config(&cfg, 8, 4, 2);
    let mut pol = vec![0.0f32; 4];
    let mut q = vec![0.0f32; 4];
    let _ = net.forward_adaptive_into(
        sample.state(),
        &sample.actions,
        &sample.actors,
        &sample.targets,
        V4Refinement::fixed(2).unwrap(),
        &mut sc,
        &mut [],
        &mut pol,
        &mut q,
    );
}

#[test]
fn zero_alloc_proof_fp32_w8_w4_k1_fixed3_adaptive4() {
    for &has_smolgen in &[false, true] {
        let cfg = small_v4_cfg(has_smolgen);
        let fp32 = init_cpu_net_with_smolgen_weights(cfg, 7070 + has_smolgen as u64);
        let w8 = CpuV4VnniNet::from_cpu_v4(fp32.clone());
        let w4 = CpuV4W4Net::from_v4_net(&fp32);

        let n = 32;
        let a = 16;
        let sample = SampleInput::generate(&cfg, n, a, 8080, false);
        let mut sc_fp32 = CpuV4Scratch::for_config(&cfg, n, a, 4);
        let mut sc_w8 = CpuV4VnniScratch::for_config(&cfg, n, a, 4);
        let mut sc_w4 = CpuV4W4Scratch::for_config(&cfg, n, a, 4);
        let mut z = vec![0.0f32; n * cfg.d_model];
        let mut pol = vec![0.0f32; a];
        let mut q = vec![0.0f32; a];

        let cfgs = [
            V4Refinement::fixed(1).unwrap(),
            V4Refinement::fixed(3).unwrap(),
            V4Refinement::adaptive(0.5, 0.5).unwrap(),
            V4Refinement::adaptive(1e6, 0.0).unwrap(),
        ];

        // Warm up all three precision engines
        for &rcfg in &cfgs {
            let _ = fp32.forward_adaptive_into(
                sample.state(), &sample.actions, &sample.actors, &sample.targets, rcfg, &mut sc_fp32, &mut z, &mut pol, &mut q
            );
            let _ = w8.forward_adaptive_into(
                sample.state(), &sample.actions, &sample.actors, &sample.targets, rcfg, &mut sc_w8, &mut z, &mut pol, &mut q
            );
            let _ = w4.forward_adaptive_into(
                sample.state(), &sample.actions, &sample.actors, &sample.targets, rcfg, &mut sc_w4, &mut z, &mut pol, &mut q
            );
        }

        // Measure heap allocations & bytes with black_box
        ALLOC_STATS.with(|s| s.set(Some((0, 0))));
        let mut sink = 0.0f32;
        for _ in 0..4 {
            for &rcfg in &cfgs {
                let o1 = fp32.forward_adaptive_into(
                    black_box(sample.state()),
                    black_box(&sample.actions),
                    black_box(&sample.actors),
                    black_box(&sample.targets),
                    black_box(rcfg),
                    &mut sc_fp32,
                    &mut z,
                    &mut pol,
                    &mut q,
                );
                sink += o1.value.value_unit + pol[0] + q[0] + o1.passes as f32;

                let o2 = w8.forward_adaptive_into(
                    black_box(sample.state()),
                    black_box(&sample.actions),
                    black_box(&sample.actors),
                    black_box(&sample.targets),
                    black_box(rcfg),
                    &mut sc_w8,
                    &mut z,
                    &mut pol,
                    &mut q,
                );
                sink += o2.value.value_unit + pol[0] + q[0] + o2.passes as f32;

                let o3 = w4.forward_adaptive_into(
                    black_box(sample.state()),
                    black_box(&sample.actions),
                    black_box(&sample.actors),
                    black_box(&sample.targets),
                    black_box(rcfg),
                    &mut sc_w4,
                    &mut z,
                    &mut pol,
                    &mut q,
                );
                sink += o3.value.value_unit + pol[0] + q[0] + o3.passes as f32;
            }
        }
        let (allocs, bytes) = ALLOC_STATS.with(|s| s.replace(None).unwrap());
        assert!(black_box(sink).is_finite());
        assert_eq!(
            (allocs, bytes),
            (0, 0),
            "expected 0 heap allocs and 0 bytes (smolgen={has_smolgen}), got allocs={allocs}, bytes={bytes}"
        );
    }
}

#[test]
fn w8_w4_vs_fp32_per_pass_parity_and_vnni_scalar_bit_exact() {
    for &has_smolgen in &[false, true] {
        let cfg = small_v4_cfg(has_smolgen);
        let fp32 = init_cpu_net_with_smolgen_weights(cfg, 9090 + has_smolgen as u64);
        let w8 = CpuV4VnniNet::from_cpu_v4(fp32.clone());
        let w8_scalar = w8.clone().with_backend(VnniBackend::Scalar);
        let w4 = CpuV4W4Net::from_v4_net(&fp32);
        let w4_scalar = w4.clone().with_backend(VnniBackend::Scalar);

        let n = 24;
        let a = 12;
        let sample = SampleInput::generate(&cfg, n, a, 9191, false);
        let mut sc_fp32 = CpuV4Scratch::for_config(&cfg, n, a, 2);
        let mut sc_w8 = CpuV4VnniScratch::for_config(&cfg, n, a, 2);
        let mut sc_w8s = CpuV4VnniScratch::for_config(&cfg, n, a, 2);
        let mut sc_w4 = CpuV4W4Scratch::for_config(&cfg, n, a, 2);
        let mut sc_w4s = CpuV4W4Scratch::for_config(&cfg, n, a, 2);
        let mut z = vec![0.0f32; n * cfg.d_model];

        for k in 1u8..=3 {
            let rcfg = V4Refinement::fixed(k).unwrap();
            let (mut p_f, mut q_f) = (vec![0.0; a], vec![0.0; a]);
            let (mut p_w8, mut q_w8) = (vec![0.0; a], vec![0.0; a]);
            let (mut p_w8s, mut q_w8s) = (vec![0.0; a], vec![0.0; a]);
            let (mut p_w4, mut q_w4) = (vec![0.0; a], vec![0.0; a]);
            let (mut p_w4s, mut q_w4s) = (vec![0.0; a], vec![0.0; a]);

            let of = fp32.forward_adaptive_into(
                sample.state(), &sample.actions, &sample.actors, &sample.targets, rcfg, &mut sc_fp32, &mut z, &mut p_f, &mut q_f
            );
            let o8 = w8.forward_adaptive_into(
                sample.state(), &sample.actions, &sample.actors, &sample.targets, rcfg, &mut sc_w8, &mut z, &mut p_w8, &mut q_w8
            );
            let o8s = w8_scalar.forward_adaptive_into(
                sample.state(), &sample.actions, &sample.actors, &sample.targets, rcfg, &mut sc_w8s, &mut z, &mut p_w8s, &mut q_w8s
            );
            let o4 = w4.forward_adaptive_into(
                sample.state(), &sample.actions, &sample.actors, &sample.targets, rcfg, &mut sc_w4, &mut z, &mut p_w4, &mut q_w4
            );
            let o4s = w4_scalar.forward_adaptive_into(
                sample.state(), &sample.actions, &sample.actors, &sample.targets, rcfg, &mut sc_w4s, &mut z, &mut p_w4s, &mut q_w4s
            );

            assert!(of.all_finite && o8.all_finite && o8s.all_finite && o4.all_finite && o4s.all_finite);
            // VNNI SIMD vs Scalar must be 100% bit-exact for both W8 and W4 at every pass.
            assert_value_bit_exact("w8 simd vs scalar", &o8.value, &o8s.value);
            assert_slice_bit_exact("w8 pol simd vs scalar", &p_w8, &p_w8s);
            assert_slice_bit_exact("w8 q simd vs scalar", &q_w8, &q_w8s);
            assert_value_bit_exact("w4 simd vs scalar", &o4.value, &o4s.value);
            assert_slice_bit_exact("w4 pol simd vs scalar", &p_w4, &p_w4s);
            assert_slice_bit_exact("w4 q simd vs scalar", &q_w4, &q_w4s);

            let argmax = |xs: &[f32]| -> usize {
                xs.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0
            };

            assert!(
                of.value.value_unit.is_finite()
                    && o8.value.value_unit.is_finite()
                    && o4.value.value_unit.is_finite()
            );
            let w8_v_err = (of.value.value_unit - o8.value.value_unit).abs();
            let w8_p_err = max_abs_diff_finite(&p_f, &p_w8);
            let w8_q_err = max_abs_diff_finite(&q_f, &q_w8);
            let w4_v_err = (of.value.value_unit - o4.value.value_unit).abs();
            let w4_p_err = max_abs_diff_finite(&p_f, &p_w4);
            let w4_q_err = max_abs_diff_finite(&q_f, &q_w4);

            eprintln!(
                "[W44E parity] smolgen={has_smolgen} K={k} | W8(val={w8_v_err:.4e}, pol={w8_p_err:.4e}, q={w8_q_err:.4e}, top1={}) | W4(val={w4_v_err:.4e}, pol={w4_p_err:.4e}, q={w4_q_err:.4e}, top1={})",
                argmax(&p_f) == argmax(&p_w8),
                argmax(&p_f) == argmax(&p_w4),
            );
            assert!(w8_v_err < 0.05 && w8_p_err < 0.15 && w8_q_err < 0.15);
            assert!(w4_v_err < 0.15 && w4_p_err < 0.45 && w4_q_err < 0.45);
        }
    }
}

fn max_abs_diff_finite(xs: &[f32], ys: &[f32]) -> f32 {
    assert_eq!(xs.len(), ys.len());
    let mut best = 0.0f32;
    for (i, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value at index {i}: x={x}, y={y}"
        );
        let d = (x - y).abs();
        if d > best {
            best = d;
        }
    }
    best
}

#[test]
fn wave44f_adaptive_all_finite_detects_non_finite_policy_q_hl_and_aux() {
    let cfg = small_v4_cfg(false);
    let base_net = init_cpu_net_with_smolgen_weights(cfg, 44_901);
    let layout = cfg.layout();
    let n = 8usize;
    let a = 6usize;
    let sample = SampleInput::generate(&cfg, n, a, 44_902, false);
    let k1 = V4Refinement::fixed(1).unwrap();
    let k3 = V4Refinement::fixed(3).unwrap();

    // 1. Healthy run reports all_finite == true.
    {
        let mut sc = CpuV4Scratch::for_config(&cfg, n, a, 2);
        let mut z = vec![0.0f32; n * cfg.d_model];
        let (mut pol, mut q) = (vec![0.0f32; a], vec![0.0f32; a]);
        let out = base_net.forward_adaptive_into(
            sample.state(),
            &sample.actions,
            &sample.actors,
            &sample.targets,
            k3,
            &mut sc,
            &mut z,
            &mut pol,
            &mut q,
        );
        assert!(out.all_finite, "healthy FP32 run must report all_finite=true");
        assert_eq!(out.passes, 3);
    }

    // 2. Isolated policy-only overflow (pol_fc2 col 0) -> all_finite == false (exits cleanly at pass 1!).
    {
        let mut w = base_net.weights().to_vec();
        let pf2 = layout.pol_fc2;
        w[pf2.b_off] = 3e38f32;
        for k in 0..pf2.d_in {
            w[pf2.w_off + k * pf2.d_out] = 3e38f32;
        }
        let net = CpuV4Net::from_weights(cfg, w).expect("finite weights");
        let mut sc = CpuV4Scratch::for_config(&cfg, n, a, 2);
        let mut z = vec![0.0f32; n * cfg.d_model];
        let (mut pol, mut q) = (vec![0.0f32; a], vec![0.0f32; a]);
        let out = net.forward_adaptive_into(
            sample.state(),
            &sample.actions,
            &sample.actors,
            &sample.targets,
            k3,
            &mut sc,
            &mut z,
            &mut pol,
            &mut q,
        );
        assert!(
            pol.iter().any(|v| !v.is_finite()),
            "expected non-finite policy logit, got {pol:?}"
        );
        assert!(q.iter().all(|v| v.is_finite()), "Q should stay finite");
        assert!(
            sc.hl_logits().iter().all(|v| v.is_finite()),
            "HL logits should stay finite"
        );
        assert!(!out.all_finite, "non-finite policy must set all_finite=false");
        assert_eq!(out.passes, 1, "non-finite pass 1 must return cleanly on pass 1");
    }

    // 3. Isolated sibling-Q-only overflow (pol_fc2 col 1) -> all_finite == false.
    {
        let mut w = base_net.weights().to_vec();
        let pf2 = layout.pol_fc2;
        w[pf2.b_off + 1] = 3e38f32;
        for k in 0..pf2.d_in {
            w[pf2.w_off + k * pf2.d_out + 1] = 3e38f32;
        }
        let net = CpuV4Net::from_weights(cfg, w).expect("finite weights");
        let mut sc = CpuV4Scratch::for_config(&cfg, n, a, 2);
        let mut z = vec![0.0f32; n * cfg.d_model];
        let (mut pol, mut q) = (vec![0.0f32; a], vec![0.0f32; a]);
        let out = net.forward_adaptive_into(
            sample.state(),
            &sample.actions,
            &sample.actors,
            &sample.targets,
            k3,
            &mut sc,
            &mut z,
            &mut pol,
            &mut q,
        );
        assert!(
            q.iter().any(|v| !v.is_finite()),
            "expected non-finite sibling-Q, got {q:?}"
        );
        assert!(pol.iter().all(|v| v.is_finite()), "policy should stay finite");
        assert!(
            sc.hl_logits().iter().all(|v| v.is_finite()),
            "HL logits should stay finite"
        );
        assert!(!out.all_finite, "non-finite sibling-Q must set all_finite=false");
        assert_eq!(out.passes, 1);
    }

    // 4. Isolated HL-logits-only overflow (val_fc2 col 0) -> all_finite == false.
    {
        let mut w = base_net.weights().to_vec();
        let vf2 = layout.val_fc2;
        w[vf2.b_off] = 3e38f32;
        for k in 0..vf2.d_in {
            w[vf2.w_off + k * vf2.d_out] = 3e38f32;
        }
        let net = CpuV4Net::from_weights(cfg, w).expect("finite weights");
        let mut sc = CpuV4Scratch::for_config(&cfg, n, a, 2);
        let mut z = vec![0.0f32; n * cfg.d_model];
        let (mut pol, mut q) = (vec![0.0f32; a], vec![0.0f32; a]);
        let out = net.forward_adaptive_into(
            sample.state(),
            &sample.actions,
            &sample.actors,
            &sample.targets,
            k3,
            &mut sc,
            &mut z,
            &mut pol,
            &mut q,
        );
        assert!(
            sc.hl_logits().iter().any(|v| !v.is_finite()),
            "expected non-finite HL logits, got {:?}",
            sc.hl_logits()
        );
        assert!(!out.all_finite, "non-finite HL logits must set all_finite=false");
        assert_eq!(out.passes, 1);
    }

    // 5. Isolated aux_scalars overflow (val_fc2 last col) -> all_finite == false even when policy/Q/HL are finite.
    {
        let mut w = base_net.weights().to_vec();
        let vf2 = layout.val_fc2;
        let aux_col = cfg.hl_bins + cfg.aux_probs;
        w[vf2.b_off + aux_col] = 3e38f32;
        for k in 0..vf2.d_in {
            w[vf2.w_off + k * vf2.d_out + aux_col] = 3e38f32;
        }
        let net = CpuV4Net::from_weights(cfg, w).expect("finite weights");
        let mut sc = CpuV4Scratch::for_config(&cfg, n, a, 2);
        let mut z = vec![0.0f32; n * cfg.d_model];
        let (mut pol, mut q) = (vec![0.0f32; a], vec![0.0f32; a]);
        let out = net.forward_adaptive_into(
            sample.state(),
            &sample.actions,
            &sample.actors,
            &sample.targets,
            k3,
            &mut sc,
            &mut z,
            &mut pol,
            &mut q,
        );
        assert!(pol.iter().all(|v| v.is_finite()) && q.iter().all(|v| v.is_finite()));
        assert!(sc.hl_logits().iter().all(|v| v.is_finite()));
        assert!(!out.value.aux_scalars[0].is_finite());
        assert!(!out.all_finite, "non-finite aux_scalar must set all_finite=false");
        assert_eq!(out.passes, 1);
    }

    // 6. Verify all_finite == false across ALL THREE engines (FP32, W8, W4) for both K=1 and K=3
    //    when policy logits or HL logits overflow to non-finite.
    {
        let mut w_pol = base_net.weights().to_vec();
        let pf2 = layout.pol_fc2;
        w_pol[pf2.b_off] = 3e38f32;
        for k in 0..pf2.d_in {
            w_pol[pf2.w_off + k * pf2.d_out] = 3e38f32;
        }
        let fp_pol = CpuV4Net::from_weights(cfg, w_pol).expect("fp pol");
        let w8_pol = CpuV4VnniNet::from_cpu_v4(fp_pol.clone());
        let w4_pol = CpuV4W4Net::from_v4_net(&fp_pol);

        let mut w_hl = base_net.weights().to_vec();
        let vf2 = layout.val_fc2;
        w_hl[vf2.b_off] = 3e38f32;
        for k in 0..vf2.d_in {
            w_hl[vf2.w_off + k * vf2.d_out] = 3e38f32;
        }
        let fp_hl = CpuV4Net::from_weights(cfg, w_hl).expect("fp hl");
        let w8_hl = CpuV4VnniNet::from_cpu_v4(fp_hl.clone());
        let w4_hl = CpuV4W4Net::from_v4_net(&fp_hl);

        let mut z = vec![0.0f32; n * cfg.d_model];
        let (mut pol, mut q) = (vec![0.0f32; a], vec![0.0f32; a]);

        for (label, fp_n, w8_n, w4_n) in [
            ("policy overflow", &fp_pol, &w8_pol, &w4_pol),
            ("HL overflow", &fp_hl, &w8_hl, &w4_hl),
        ] {
            for rcfg in [k1, k3] {
                let mut sc_f = CpuV4Scratch::for_config(&cfg, n, a, 2);
                let of = fp_n.forward_adaptive_into(
                    sample.state(),
                    &sample.actions,
                    &sample.actors,
                    &sample.targets,
                    rcfg,
                    &mut sc_f,
                    &mut z,
                    &mut pol,
                    &mut q,
                );
                assert!(!of.all_finite, "FP32 {label} must set all_finite=false");
                assert_eq!(of.passes, 1);

                let mut sc_8 = CpuV4VnniScratch::for_config(&cfg, n, a, 2);
                let o8 = w8_n.forward_adaptive_into(
                    sample.state(),
                    &sample.actions,
                    &sample.actors,
                    &sample.targets,
                    rcfg,
                    &mut sc_8,
                    &mut z,
                    &mut pol,
                    &mut q,
                );
                assert!(!o8.all_finite, "W8 {label} must set all_finite=false");
                assert_eq!(o8.passes, 1);

                let mut sc_4 = CpuV4W4Scratch::for_config(&cfg, n, a, 2);
                let o4 = w4_n.forward_adaptive_into(
                    sample.state(),
                    &sample.actions,
                    &sample.actors,
                    &sample.targets,
                    rcfg,
                    &mut sc_4,
                    &mut z,
                    &mut pol,
                    &mut q,
                );
                assert!(!o4.all_finite, "W4 {label} must set all_finite=false");
                assert_eq!(o4.passes, 1);
            }
        }
    }
}
