//! Dedicated integration test with a counting `GlobalAlloc` proving **0 heap allocations**
//! on repeated `CpuV4Net` trunk + value + policy/Q evaluations with reused `CpuV4Scratch`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cortex_env::SplitMix64;
use cortex_nn::{
    CbinFormat, CpuDenseNet, CpuV4BatchScratch, CpuV4MoeFfn, CpuV4MoeNet,
    CpuV4MoeNetBatchScratch, CpuV4MoeNetScratch, CpuV4MoeScratch, CpuV4Net, CpuV4Scratch,
    CpuV4Value, CpuV4VnniBatchScratch, CpuV4VnniMoeNetBatchScratch, CpuV4VnniMoeNetScratch,
    CpuV4VnniNet, CpuV4VnniScratch, CpuV4W4BatchScratch, CpuV4W4MoeNetBatchScratch,
    CpuV4W4MoeNetScratch, CpuV4W4MoeScratch, CpuV4W4Scratch, DenseArch, DenseConfig,
    DenseQuantMode, Layer0DeltaCache, MAX_V4_AUX_PROBS, MAX_V4_AUX_SCALARS, PairBiasSpec,
    QuantLinearScratch, QuantLinearW4, QuantLinearW8, V4Config, V4StateRef, load_cbin_v5_vnni,
    load_cbin_v5_w4_native,
};

struct CountingAlloc;

// These hot paths are synchronous. Exclude allocations on the unrelated
// libtest harness and other concurrent test threads.
thread_local! {
    static ALLOC_COUNT: Cell<Option<usize>> = const { Cell::new(None) };
}

fn record_alloc() {
    let _ = ALLOC_COUNT.try_with(|count| {
        if let Some(n) = count.get() {
            count.set(Some(n + 1));
        }
    });
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[test]
fn cpu_v4_zero_heap_allocations_on_repeated_forward() {
    let cfg = V4Config::tactical_192x3();
    let net = CpuV4Net::deterministic_init(cfg, 4242).expect("init v4");

    let n = 32usize;
    let a = 16usize;
    let mut rng = SplitMix64::new(9001);
    let entities: Vec<f32> = (0..n * cfg.entity_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let mut mask = vec![1.0f32; n];
    mask[n - 1] = 0.0;
    mask[n - 2] = 0.0;
    let pair_codes: Vec<u32> = (0..n * n)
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
    let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
    let actions: Vec<f32> = (0..a * cfg.action_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let actor_idx: Vec<i16> = (0..a)
        .map(|i| if i % 5 == 0 { -1 } else { (i % (n - 2)) as i16 })
        .collect();
    let target_idx: Vec<i16> = (0..a)
        .map(|i| if i % 4 == 0 { -1 } else { ((i * 3 + 1) % (n - 2)) as i16 })
        .collect();

    let mut scratch = CpuV4Scratch::for_config(&cfg, n, a, 8);
    let mut out_pol = vec![0.0f32; a];
    let mut out_q = vec![0.0f32; a];

    // Warm up once before enabling allocation tracking.
    net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut scratch);
    let _ = net.forward_value(&mut scratch);
    net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut scratch, &mut out_pol, &mut out_q);
    let _ = net.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut scratch);

    // Track allocations across repeated uncached + cached trunk, value, and policy/Q passes.
    ALLOC_COUNT.with(|count| count.set(Some(0)));

    let mut sink = 0.0f32;
    for iter in 0..8u64 {
        let v_only = net.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut scratch);
        sink += v_only.value_unit;
        net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut scratch);
        let v = net.forward_value(&mut scratch);
        let (pol, q) = net.forward_policy_q(&actions, &actor_idx, &target_idx, &mut scratch);
        sink += v.value_unit + pol[0] + q[0];

        // Cached beam-style hit/miss path.
        let _hit = net.forward_trunk_cached(
            iter % 4,
            1234,
            &entities,
            &mask,
            &pair_codes,
            &goal,
            &mut scratch,
        );
        let v2 = net.forward_value(&mut scratch);
        net.forward_policy_q_into(
            &actions,
            &actor_idx,
            &target_idx,
            &mut scratch,
            &mut out_pol,
            &mut out_q,
        );
        sink += v2.value_unit + out_pol[a - 1] + out_q[a - 1];
    }

    let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());

    assert!(sink.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in CpuV4Net hot path, observed {allocs}"
    );
}

#[test]
fn cpu_v4_vnni_zero_heap_allocations_on_repeated_forward() {
    let cfg = V4Config::tactical_192x3();
    let base = CpuV4Net::deterministic_init(cfg, 4242).expect("init v4");
    let net = CpuV4VnniNet::from_cpu_v4(base);

    let n = 32usize;
    let a = 16usize;
    let mut rng = SplitMix64::new(9002);
    let entities: Vec<f32> = (0..n * cfg.entity_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let mut mask = vec![1.0f32; n];
    mask[n - 1] = 0.0;
    mask[n - 2] = 0.0;
    let pair_codes: Vec<u32> = (0..n * n)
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
    let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
    let actions: Vec<f32> = (0..a * cfg.action_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let actor_idx: Vec<i16> = (0..a)
        .map(|i| if i % 5 == 0 { -1 } else { (i % (n - 2)) as i16 })
        .collect();
    let target_idx: Vec<i16> = (0..a)
        .map(|i| if i % 4 == 0 { -1 } else { ((i * 3 + 1) % (n - 2)) as i16 })
        .collect();

    let mut scratch = CpuV4VnniScratch::for_config(&cfg, n, a, 8);
    let mut out_pol = vec![0.0f32; a];
    let mut out_q = vec![0.0f32; a];

    // Warm up once before enabling allocation tracking.
    net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut scratch);
    let _ = net.forward_value(&mut scratch);
    net.forward_policy_q_into(
        &actions,
        &actor_idx,
        &target_idx,
        &mut scratch,
        &mut out_pol,
        &mut out_q,
    );
    let _ = net.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut scratch);

    ALLOC_COUNT.with(|count| count.set(Some(0)));

    let mut sink = 0.0f32;
    for iter in 0..8u64 {
        let v_only = net.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut scratch);
        sink += v_only.value_unit;
        net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut scratch);
        let v = net.forward_value(&mut scratch);
        let (pol, q) = net.forward_policy_q(&actions, &actor_idx, &target_idx, &mut scratch);
        sink += v.value_unit + pol[0] + q[0];

        let _hit = net.forward_trunk_cached(
            iter % 4,
            1234,
            &entities,
            &mask,
            &pair_codes,
            &goal,
            &mut scratch,
        );
        let v2 = net.forward_value(&mut scratch);
        net.forward_policy_q_into(
            &actions,
            &actor_idx,
            &target_idx,
            &mut scratch,
            &mut out_pol,
            &mut out_q,
        );
        sink += v2.value_unit + out_pol[a - 1] + out_q[a - 1];
    }

    let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());

    assert!(sink.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in CpuV4VnniNet hot path, observed {allocs}"
    );
}

#[test]
fn cpu_v4_and_vnni_smolgen_zero_heap_allocations_on_repeated_forward() {
    let cfg = V4Config::tactical_192x3().with_smolgen(true);
    let base = CpuV4Net::deterministic_init(cfg, 4243).expect("init v4 smolgen");
    let mut w = base.weights().to_vec();
    let layout = cfg.layout();
    let mut rng_w = SplitMix64::new(77777);
    if let Some(ptd) = layout.pair_table_dyn {
        for v in &mut w[ptd.off..ptd.off + ptd.len] {
            *v = (rng_w.next_f32() * 2.0 - 1.0) * 0.2;
        }
    }
    for sl in &layout.smolgen_projs {
        for v in &mut w[sl.w_off..sl.w_off + sl.d_in * sl.d_out] {
            *v = (rng_w.next_f32() * 2.0 - 1.0) * 0.05;
        }
        for v in &mut w[sl.b_off..sl.b_off + sl.d_out] {
            *v = (rng_w.next_f32() * 2.0 - 1.0) * 0.1;
        }
    }
    let net_fp32 = CpuV4Net::from_weights(cfg, w).expect("from_weights smolgen");
    let net_vnni = CpuV4VnniNet::from_cpu_v4(net_fp32.clone());

    let n = 32usize;
    let a = 16usize;
    let mut rng = SplitMix64::new(9003);
    let entities: Vec<f32> = (0..n * cfg.entity_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let mut mask = vec![1.0f32; n];
    mask[n - 1] = 0.0;
    mask[n - 2] = 0.0;
    let pair_codes: Vec<u32> = (0..n * n)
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
    let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
    let actions: Vec<f32> = (0..a * cfg.action_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let actor_idx: Vec<i16> = (0..a)
        .map(|i| if i % 5 == 0 { -1 } else { (i % (n - 2)) as i16 })
        .collect();
    let target_idx: Vec<i16> = (0..a)
        .map(|i| if i % 4 == 0 { -1 } else { ((i * 3 + 1) % (n - 2)) as i16 })
        .collect();

    let mut sc_fp = CpuV4Scratch::for_config(&cfg, n, a, 8);
    let mut sc_vn = CpuV4VnniScratch::for_config(&cfg, n, a, 8);
    let mut out_pol = vec![0.0f32; a];
    let mut out_q = vec![0.0f32; a];

    // Warmup both
    net_fp32.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_fp);
    let _ = net_fp32.forward_value(&mut sc_fp);
    net_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);

    net_vnni.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_vn);
    let _ = net_vnni.forward_value(&mut sc_vn);
    net_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);

    ALLOC_COUNT.with(|count| count.set(Some(0)));

    let mut sink = 0.0f32;
    for iter in 0..8u64 {
        net_fp32.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_fp);
        let v1 = net_fp32.forward_value(&mut sc_fp);
        let (p1, q1) = net_fp32.forward_policy_q(&actions, &actor_idx, &target_idx, &mut sc_fp);
        sink += v1.value_unit + p1[0] + q1[0];

        let _ = net_fp32.forward_trunk_cached(iter % 4, 42, &entities, &mask, &pair_codes, &goal, &mut sc_fp);
        let v2 = net_fp32.forward_value(&mut sc_fp);
        net_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);
        sink += v2.value_unit + out_pol[0] + out_q[0];

        net_vnni.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_vn);
        let v3 = net_vnni.forward_value(&mut sc_vn);
        let (p3, q3) = net_vnni.forward_policy_q(&actions, &actor_idx, &target_idx, &mut sc_vn);
        sink += v3.value_unit + p3[0] + q3[0];

        let _ = net_vnni.forward_trunk_cached(iter % 4, 42, &entities, &mask, &pair_codes, &goal, &mut sc_vn);
        let v4 = net_vnni.forward_value(&mut sc_vn);
        net_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
        sink += v4.value_unit + out_pol[a - 1] + out_q[a - 1];
    }

    let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());

    assert!(sink.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in Smolgen CpuV4Net + CpuV4VnniNet hot path, observed {allocs}"
    );
}

#[test]
fn cpu_v4_vnni_loaded_from_w4g32_zero_heap_allocations() {
    let cfg = V4Config::tactical_192x3().with_smolgen(true);
    let fp32 = CpuV4Net::deterministic_init(cfg, 4244).expect("init v4 smolgen");
    let path = std::env::temp_dir().join("cortex_zero_alloc_w4g32.cbin");
    fp32.save_cbin_v5_compressed(&path, CbinFormat::W4Group32)
        .expect("save w4g32");
    let net = load_cbin_v5_vnni(&path, Some(cfg.schema_hash)).expect("load w4g32");
    let _ = std::fs::remove_file(&path);

    let n = 32usize;
    let a = 16usize;
    let mut rng = SplitMix64::new(9004);
    let entities: Vec<f32> = (0..n * cfg.entity_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let mask = vec![1.0f32; n];
    let pair_codes: Vec<u32> = (0..n * n).map(|k| (k % 2304) as u32).collect();
    let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
    let actions: Vec<f32> = (0..a * cfg.action_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let actor_idx: Vec<i16> = (0..a).map(|i| (i % n) as i16).collect();
    let target_idx: Vec<i16> = (0..a).map(|i| ((i + 1) % n) as i16).collect();

    let mut scratch = CpuV4VnniScratch::for_config(&cfg, n, a, 8);
    let mut out_pol = vec![0.0f32; a];
    let mut out_q = vec![0.0f32; a];

    net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut scratch);
    let _ = net.forward_value(&mut scratch);
    net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut scratch, &mut out_pol, &mut out_q);

    ALLOC_COUNT.with(|count| count.set(Some(0)));

    let mut sink = 0.0f32;
    for iter in 0..8u64 {
        net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut scratch);
        let v = net.forward_value(&mut scratch);
        let (p, q) = net.forward_policy_q(&actions, &actor_idx, &target_idx, &mut scratch);
        sink += v.value_unit + p[0] + q[0];

        let _ = net.forward_trunk_cached(iter % 4, 99, &entities, &mask, &pair_codes, &goal, &mut scratch);
        let v2 = net.forward_value(&mut scratch);
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut scratch, &mut out_pol, &mut out_q);
        sink += v2.value_unit + out_pol[a - 1] + out_q[a - 1];
    }

    let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());

    assert!(sink.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in W4Group32-loaded CpuV4VnniNet hot path, observed {allocs}"
    );
}

#[test]
fn cpu_v4_students_zero_heap_allocations() {
    let presets = [
        ("160x2", V4Config::student_160x2()),
        ("128x2", V4Config::student_128x2()),
        ("96x2", V4Config::student_96x2()),
    ];

    let n = 32usize;
    let a = 16usize;

    for (idx, (name, cfg)) in presets.iter().enumerate() {
        let cfg = cfg.with_smolgen(idx % 2 == 1);
        let fp32 = CpuV4Net::deterministic_init(cfg, 10_400 + idx as u64).expect("init student");
        let path = std::env::temp_dir().join(format!("cortex_zero_alloc_student_{name}.cbin"));
        fp32.save_cbin_v5_compressed(&path, CbinFormat::W4Group32)
            .expect("save student w4g32");
        let vnni = load_cbin_v5_vnni(&path, Some(cfg.schema_hash)).expect("load student w4g32");
        let _ = std::fs::remove_file(&path);

        let mut rng = SplitMix64::new(10_500 + idx as u64);
        let entities: Vec<f32> = (0..n * cfg.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mask = vec![1.0f32; n];
        let pair_codes: Vec<u32> = (0..n * n).map(|k| (k % 2304) as u32).collect();
        let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
        let actions: Vec<f32> = (0..a * cfg.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actor_idx: Vec<i16> = (0..a).map(|i| (i % n) as i16).collect();
        let target_idx: Vec<i16> = (0..a).map(|i| ((i + 1) % n) as i16).collect();

        let mut sc_fp = CpuV4Scratch::for_config(&cfg, n, a, 4);
        let mut sc_vn = CpuV4VnniScratch::for_config(&cfg, n, a, 4);
        let mut out_pol = vec![0.0f32; a];
        let mut out_q = vec![0.0f32; a];

        fp32.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_fp);
        let _ = fp32.forward_value(&mut sc_fp);
        fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);

        vnni.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_vn);
        let _ = vnni.forward_value(&mut sc_vn);
        vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);

        ALLOC_COUNT.with(|count| count.set(Some(0)));

        let mut sink = 0.0f32;
        for iter in 0..4u64 {
            let _ = fp32.forward_trunk_cached(iter % 2, 7, &entities, &mask, &pair_codes, &goal, &mut sc_fp);
            let v1 = fp32.forward_value(&mut sc_fp);
            let (p1, q1) = fp32.forward_policy_q(&actions, &actor_idx, &target_idx, &mut sc_fp);
            sink += v1.value_unit + p1[0] + q1[0];

            let _ = vnni.forward_trunk_cached(iter % 2, 7, &entities, &mask, &pair_codes, &goal, &mut sc_vn);
            let v2 = vnni.forward_value(&mut sc_vn);
            vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
            sink += v2.value_unit + out_pol[a - 1] + out_q[a - 1];
        }

        let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());

        assert!(sink.is_finite());
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations for student {name}, observed {allocs}"
        );
    }
}

#[test]
fn cpu_v4_and_vnni_batch_eval_zero_heap_allocations() {
    for &has_smolgen in &[false, true] {
        let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
        let net_fp32 = CpuV4Net::deterministic_init(cfg, 15_000 + has_smolgen as u64)
            .expect("init v4 batch");
        let net_vnni = CpuV4VnniNet::from_cpu_v4(net_fp32.clone());

        // Mixed N_i including > max_batch=4 states (10 states) to prove internal chunking also does 0 allocs!
        let ns = [12usize, 16, 24, 32, 16, 20, 32, 12, 28, 16];
        let mut rng = SplitMix64::new(15_999 + has_smolgen as u64);
        type OwnedV4State = (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>);
        let owned: Vec<OwnedV4State> = ns
            .iter()
            .map(|&n| {
                let ent = (0..n * cfg.entity_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let mut mask = vec![1.0f32; n];
                mask[n - 1] = 0.0;
                let pairs = (0..n * n)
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
                let goal = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
                (ent, mask, pairs, goal)
            })
            .collect();
        let refs: Vec<V4StateRef<'_>> = owned
            .iter()
            .map(|(ent, mask, pairs, goal)| V4StateRef {
                entities_flat: ent,
                entity_mask: mask,
                pair_codes: pairs,
                goal,
            })
            .collect();

        // Size scratch for max_batch=4, max_entities=32 -> eval_batch on 10 states chunks with 0 allocs;
        // forward_trunk_batch on 4 states (<= max_batch) also does 0 allocs!
        let mut sc_fp = CpuV4BatchScratch::for_net(&net_fp32, 4, 32);
        let mut sc_vn = CpuV4VnniBatchScratch::for_net(&net_vnni, 4, 32);
        let mut out = vec![
            CpuV4Value {
                value_unit: 0.0,
                aux_probs: [0.0; MAX_V4_AUX_PROBS],
                aux_probs_len: 0,
                aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
                aux_scalars_len: 0,
            };
            refs.len()
        ];

        // Warmup once
        net_fp32.eval_batch(&refs, &mut sc_fp, &mut out);
        net_fp32.forward_trunk_batch(&refs[..4], &mut sc_fp);
        net_vnni.eval_batch(&refs, &mut sc_vn, &mut out);
        net_vnni.forward_trunk_batch(&refs[..4], &mut sc_vn);

        ALLOC_COUNT.with(|count| count.set(Some(0)));

        let mut sink = 0.0f32;
        for _ in 0..4 {
            net_fp32.eval_batch(&refs, &mut sc_fp, &mut out);
            sink += out[0].value_unit + out[refs.len() - 1].value_unit;
            net_fp32.forward_trunk_batch(&refs[..4], &mut sc_fp);
            sink += sc_fp.state_tokens(3)[0];

            net_vnni.eval_batch(&refs, &mut sc_vn, &mut out);
            sink += out[0].value_unit + out[refs.len() - 1].value_unit;
            net_vnni.forward_trunk_batch(&refs[..4], &mut sc_vn);
            sink += sc_vn.state_tokens(3)[0];
        }

        let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
        assert!(sink.is_finite());
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations in batched CpuV4Net + CpuV4VnniNet (smolgen={has_smolgen}), observed {allocs}"
        );
    }
}

#[test]
fn cpu_v4_and_vnni_seed_keyed_trunk_slot_zero_heap_allocations() {
    let cfg = V4Config::tactical_192x3();
    let net_fp32 = CpuV4Net::deterministic_init(cfg, 19_001).expect("init v4");
    let net_vnni = CpuV4VnniNet::from_cpu_v4(net_fp32.clone());

    let ns = [16usize, 24, 32, 20];
    let a = 16usize;
    let mut rng = SplitMix64::new(19_002);
    type OwnedV4State = (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>);
    let owned: Vec<OwnedV4State> = ns
        .iter()
        .map(|&n| {
            let ent = (0..n * cfg.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mut mask = vec![1.0f32; n];
            mask[n - 1] = 0.0;
            let pairs = (0..n * n).map(|k| (k % 2304) as u32).collect();
            let goal = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
            (ent, mask, pairs, goal)
        })
        .collect();
    let refs: Vec<V4StateRef<'_>> = owned
        .iter()
        .map(|(ent, mask, pairs, goal)| V4StateRef {
            entities_flat: ent,
            entity_mask: mask,
            pair_codes: pairs,
            goal,
        })
        .collect();
    let actions: Vec<f32> = (0..a * cfg.action_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let actor_idx: Vec<i16> = (0..a).map(|i| (i % 15) as i16).collect();
    let target_idx: Vec<i16> = (0..a).map(|i| ((i + 3) % 15) as i16).collect();

    let mut batch_fp = CpuV4BatchScratch::for_net(&net_fp32, refs.len(), 32);
    let mut batch_vn = CpuV4VnniBatchScratch::for_net(&net_vnni, refs.len(), 32);
    let mut sc_fp = CpuV4Scratch::for_config(&cfg, 32, a, 8);
    let mut sc_vn = CpuV4VnniScratch::for_config(&cfg, 32, a, 8);
    let mut out_pol = vec![0.0f32; a];
    let mut out_q = vec![0.0f32; a];

    // Warmup
    net_fp32.forward_trunk_batch(&refs, &mut batch_fp);
    net_vnni.forward_trunk_batch(&refs, &mut batch_vn);
    for (i, (_, mask, _, _)) in owned.iter().enumerate() {
        net_fp32.seed_keyed_trunk_slot(&mut sc_fp, i as u64, 7, mask.len(), batch_fp.state_tokens(i), mask);
        let _ = net_fp32.forward_value(&mut sc_fp);
        net_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);

        net_vnni.seed_keyed_trunk_slot(&mut sc_vn, i as u64, 7, mask.len(), batch_vn.state_tokens(i), mask);
        let _ = net_vnni.forward_value(&mut sc_vn);
        net_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
    }

    ALLOC_COUNT.with(|count| count.set(Some(0)));

    let mut sink = 0.0f32;
    for iter in 0..4u64 {
        net_fp32.forward_trunk_batch(&refs, &mut batch_fp);
        net_vnni.forward_trunk_batch(&refs, &mut batch_vn);
        for (i, (ent, mask, pairs, goal)) in owned.iter().enumerate() {
            let sh = iter * 16 + i as u64;
            net_fp32.seed_keyed_trunk_slot(&mut sc_fp, sh, 7, mask.len(), batch_fp.state_tokens(i), mask);
            let v1 = net_fp32.forward_value(&mut sc_fp);
            // Cold + warm repeated policy calls on prepacked K_t/V_h
            net_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);
            let hit1 = net_fp32.forward_trunk_cached(sh, 7, ent, mask, pairs, goal, &mut sc_fp);
            assert!(hit1);
            net_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);
            sink += v1.value_unit + out_pol[0] + out_q[0];

            net_vnni.seed_keyed_trunk_slot(&mut sc_vn, sh, 7, mask.len(), batch_vn.state_tokens(i), mask);
            let v2 = net_vnni.forward_value(&mut sc_vn);
            net_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
            let hit2 = net_vnni.forward_trunk_cached(sh, 7, ent, mask, pairs, goal, &mut sc_vn);
            assert!(hit2);
            net_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
            sink += v2.value_unit + out_pol[a - 1] + out_q[a - 1];
        }
    }

    let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
    assert!(sink.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in seed_keyed_trunk_slot + prepacked policy hot path, observed {allocs}"
    );
}

#[test]
fn cortex_nn_eval_tensors_zero_heap_allocations() {
    use cortex_env::FeatureSchema;
    use cortex_nn::{
        CORTEX_NN_OK, CortexNnHandle, CpuNet, ModelConfig, cortex_nn_eval_tensors, cortex_nn_free,
        cortex_nn_init,
    };
    use std::ffi::CString;

    let cfg = ModelConfig::from_schema(FeatureSchema::new("ffi_zero_alloc", 16, 12, 4), 2);
    let net = CpuNet::deterministic_init(cfg, 202622).expect("init CpuNet");
    let path = std::env::temp_dir().join("cortex_wave21_ffi_zero_alloc.cbin");
    net.save_cbin(&path).expect("save cbin");

    let c_path = CString::new(path.to_str().unwrap()).expect("cstr");
    let mut handle: *mut CortexNnHandle = core::ptr::null_mut();
    let rc = unsafe { cortex_nn_init(c_path.as_ptr(), cfg.schema_hash, 1, &mut handle) };
    assert_eq!(rc, CORTEX_NN_OK);

    let mut rng = SplitMix64::new(4221);
    let n_ent = 16usize;
    let n_act = 12usize;
    let entities: Vec<f32> = (0..n_ent * cfg.entity_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
    let actions: Vec<f32> = (0..n_act * cfg.action_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let mut out_val = 0.0f32;
    let mut out_aux = [0.0f32; 2];
    let mut out_pri = vec![0.0f32; n_act];

    // Warm up once (null mask + actions).
    let rc = unsafe {
        cortex_nn_eval_tensors(
            handle,
            entities.as_ptr(),
            core::ptr::null(),
            n_ent,
            goal.as_ptr(),
            goal.len(),
            actions.as_ptr(),
            n_act,
            &mut out_val,
            out_aux.as_mut_ptr(),
            out_aux.len(),
            out_pri.as_mut_ptr(),
        )
    };
    assert_eq!(rc, CORTEX_NN_OK);

    ALLOC_COUNT.with(|count| count.set(Some(0)));
    let mut sink = 0.0f32;
    for _ in 0..32 {
        let rc = unsafe {
            cortex_nn_eval_tensors(
                handle,
                entities.as_ptr(),
                core::ptr::null(),
                n_ent,
                goal.as_ptr(),
                goal.len(),
                actions.as_ptr(),
                n_act,
                &mut out_val,
                out_aux.as_mut_ptr(),
                out_aux.len(),
                out_pri.as_mut_ptr(),
            )
        };
        assert_eq!(rc, CORTEX_NN_OK);
        sink += out_val + out_pri[0];
    }
    let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());

    unsafe { cortex_nn_free(handle) };
    let _ = std::fs::remove_file(&path);
    assert!(sink.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in cortex_nn_eval_tensors hot path, observed {allocs}"
    );
}

#[test]
fn cpu_v4_and_vnni_l0_delta_incremental_zero_heap_allocations() {
    for &(cfg_name, cfg) in &[
        ("192x3_static", V4Config::tactical_192x3()),
        ("192x3_smolgen", V4Config::tactical_192x3().with_smolgen(true)),
        ("96x2_smolgen", V4Config::student_96x2().with_smolgen(true)),
    ] {
        let net_fp32 = CpuV4Net::deterministic_init(cfg, 25_001).expect("init v4");
        let net_vnni = CpuV4VnniNet::from_cpu_v4(net_fp32.clone());

        let n = 32usize;
        let a = 16usize;
        let mut rng = SplitMix64::new(25_002);
        let mut entities: Vec<f32> = (0..n * cfg.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut mask = vec![1.0f32; n];
        mask[n - 1] = 0.0;
        let pair_codes: Vec<u32> = (0..n * n).map(|k| (k % 2304) as u32).collect();
        let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
        let actions: Vec<f32> = (0..a * cfg.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actor_idx: Vec<i16> = (0..a).map(|i| (i % (n - 1)) as i16).collect();
        let target_idx: Vec<i16> = (0..a).map(|i| ((i + 3) % (n - 1)) as i16).collect();
        let mut sigs: Vec<u64> = (0..n as u64).collect();

        let mut sc_fp = CpuV4Scratch::for_config(&cfg, n, a, 4);
        let mut sc_vn = CpuV4VnniScratch::for_config(&cfg, n, a, 4);
        let mut delta_fp: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n);
        let mut delta_vn: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n);
        let mut out_pol = vec![0.0f32; a];
        let mut out_q = vec![0.0f32; a];

        // Warmup once
        net_fp32.forward_trunk_incremental(
            &entities,
            &mask,
            &pair_codes,
            &goal,
            1,
            &sigs,
            &mut delta_fp,
            &mut sc_fp,
        );
        let _ = net_fp32.forward_value(&mut sc_fp);
        net_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);
        let _ = net_fp32.eval_value_incremental(
            &entities,
            &mask,
            &pair_codes,
            &goal,
            1,
            &sigs,
            &mut delta_fp,
            &mut sc_fp,
        );

        net_vnni.forward_trunk_incremental(
            &entities,
            &mask,
            &pair_codes,
            &goal,
            1,
            &sigs,
            &mut delta_vn,
            &mut sc_vn,
        );
        let _ = net_vnni.forward_value(&mut sc_vn);
        net_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
        let _ = net_vnni.eval_value_incremental(
            &entities,
            &mask,
            &pair_codes,
            &goal,
            1,
            &sigs,
            &mut delta_vn,
            &mut sc_vn,
        );

        ALLOC_COUNT.with(|count| count.set(Some(0)));

        let mut sink = 0.0f32;
        for iter in 0..8u64 {
            // Exercise 0-dirty, 1-dirty, 2-dirty, token-0-dirty, goal-change, and full-dirty.
            let goal_hash = if iter == 4 { 2 } else { 1 };
            match iter % 4 {
                0 => {}
                1 => {
                    sigs[3] = sigs[3].wrapping_add(1);
                    entities[3 * cfg.entity_dim] += 0.01;
                }
                2 => {
                    sigs[0] = sigs[0].wrapping_add(1);
                    sigs[7] = sigs[7].wrapping_add(1);
                    entities[0] -= 0.01;
                    entities[7 * cfg.entity_dim] += 0.01;
                }
                _ => {
                    for s in &mut sigs {
                        *s = s.wrapping_add(10);
                    }
                }
            }

            net_fp32.forward_trunk_incremental(
                &entities,
                &mask,
                &pair_codes,
                &goal,
                goal_hash,
                &sigs,
                &mut delta_fp,
                &mut sc_fp,
            );
            let vf = net_fp32.forward_value(&mut sc_fp);
            net_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);
            let vfo = net_fp32.eval_value_incremental(
                &entities,
                &mask,
                &pair_codes,
                &goal,
                goal_hash,
                &sigs,
                &mut delta_fp,
                &mut sc_fp,
            );
            sink += vf.value_unit + vfo.value_unit + out_pol[0] + out_q[0];

            net_vnni.forward_trunk_incremental(
                &entities,
                &mask,
                &pair_codes,
                &goal,
                goal_hash,
                &sigs,
                &mut delta_vn,
                &mut sc_vn,
            );
            let vv = net_vnni.forward_value(&mut sc_vn);
            net_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
            let vvo = net_vnni.eval_value_incremental(
                &entities,
                &mask,
                &pair_codes,
                &goal,
                goal_hash,
                &sigs,
                &mut delta_vn,
                &mut sc_vn,
            );
            sink += vv.value_unit + vvo.value_unit + out_pol[a - 1] + out_q[a - 1];
        }

        let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
        assert!(sink.is_finite());
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations in Layer0DeltaCache incremental hot path ({cfg_name}), observed {allocs}"
        );
    }
}

#[test]
fn cpu_v4_moe_fp32_and_vnni_zero_heap_allocations_on_repeated_forward() {
    let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
    let fp32 = CpuV4MoeFfn::deterministic_init(&cfg, 2525).expect("init moe");
    let vnni = fp32.to_vnni();

    let max_t = 128usize;
    let d = cfg.base.d_model;
    let mut rng = SplitMix64::new(92525);
    let x: Vec<f32> = (0..max_t * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    let mut mask = vec![1.0f32; max_t];
    mask[max_t - 1] = 0.0;
    mask[max_t - 2] = 0.0;
    mask[7] = 0.0;

    let mut sc = CpuV4MoeScratch::for_config(&cfg, max_t);
    let mut out = vec![0.0f32; max_t * d];
    let mut counts = vec![0u64; cfg.num_routed_experts];

    // Warm up once across full capacity before tracking allocations.
    fp32.forward(&x, Some(&mask), &mut out, Some(&mut counts), &mut sc);
    vnni.forward(&x, Some(&mask), &mut out, Some(&mut counts), &mut sc);

    ALLOC_COUNT.with(|count| count.set(Some(0)));

    let mut sink = 0.0f32;
    for &t in &[16usize, 32, 64, 128] {
        let xt = &x[..t * d];
        let mt = &mask[..t];
        let ot = &mut out[..t * d];

        fp32.forward(xt, Some(mt), ot, Some(&mut counts), &mut sc);
        sink += ot[0] + ot[t * d - 1] + counts[0] as f32;
        fp32.forward(xt, None, ot, None, &mut sc);
        sink += ot[1];

        vnni.forward(xt, Some(mt), ot, Some(&mut counts), &mut sc);
        sink += ot[0] + ot[t * d - 1] + counts[1] as f32;
        vnni.forward(xt, None, ot, None, &mut sc);
        sink += ot[2];
    }

    let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
    assert!(sink.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in CpuV4MoeFfn / CpuV4VnniMoeFfn hot path, observed {allocs}"
    );
}

#[test]
fn cpu_v4_w4_native_zero_heap_allocations() {
    for &(cfg_name, cfg) in &[
        ("192x3_static", V4Config::tactical_192x3()),
        ("192x3_smolgen", V4Config::tactical_192x3().with_smolgen(true)),
        ("96x2_smolgen", V4Config::student_96x2().with_smolgen(true)),
    ] {
        let fp32 = CpuV4Net::deterministic_init(cfg, 26_001).expect("init v4");
        let path = std::env::temp_dir().join(format!("cortex_zero_alloc_w4native_{cfg_name}.cbin"));
        fp32.save_cbin_v5_compressed(&path, CbinFormat::W4Group32)
            .expect("save w4g32");
        let net = load_cbin_v5_w4_native(&path, Some(cfg.schema_hash)).expect("load w4 native");
        let _ = std::fs::remove_file(&path);

        let n = 32usize;
        let a = 16usize;
        let mut rng = SplitMix64::new(26_002);
        let entities: Vec<f32> = (0..n * cfg.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut mask = vec![1.0f32; n];
        mask[n - 1] = 0.0;
        let pair_codes: Vec<u32> = (0..n * n).map(|k| (k % 2304) as u32).collect();
        let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
        let actions: Vec<f32> = (0..a * cfg.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actor_idx: Vec<i16> = (0..a).map(|i| (i % (n - 1)) as i16).collect();
        let target_idx: Vec<i16> = (0..a).map(|i| ((i + 3) % (n - 1)) as i16).collect();

        let refs = [
            V4StateRef {
                entities_flat: &entities,
                entity_mask: &mask,
                pair_codes: &pair_codes,
                goal: &goal,
            },
            V4StateRef {
                entities_flat: &entities,
                entity_mask: &mask,
                pair_codes: &pair_codes,
                goal: &goal,
            },
            V4StateRef {
                entities_flat: &entities,
                entity_mask: &mask,
                pair_codes: &pair_codes,
                goal: &goal,
            },
            V4StateRef {
                entities_flat: &entities,
                entity_mask: &mask,
                pair_codes: &pair_codes,
                goal: &goal,
            },
        ];

        let mut scratch = CpuV4W4Scratch::for_config(&cfg, n, a, 8);
        let mut bscratch = CpuV4W4BatchScratch::for_net(&net, 4, n);
        let mut out_pol = vec![0.0f32; a];
        let mut out_q = vec![0.0f32; a];
        let dummy = CpuV4Value {
            value_unit: 0.0,
            aux_probs: [0.0; MAX_V4_AUX_PROBS],
            aux_probs_len: 0,
            aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
            aux_scalars_len: 0,
        };
        let mut bout = vec![dummy; refs.len()];

        // Warmup all paths once before enabling allocation tracking.
        net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut scratch);
        let _ = net.forward_value(&mut scratch);
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut scratch, &mut out_pol, &mut out_q);
        let _ = net.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut scratch);
        net.eval_batch(&refs, &mut bscratch, &mut bout);
        net.forward_trunk_batch(&refs, &mut bscratch);

        ALLOC_COUNT.with(|count| count.set(Some(0)));

        let mut sink = 0.0f32;
        for iter in 0..8u64 {
            let vo = net.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut scratch);
            net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut scratch);
            let v = net.forward_value(&mut scratch);
            let (p, q) = net.forward_policy_q(&actions, &actor_idx, &target_idx, &mut scratch);
            sink += p[0] + q[0];
            let _ = net.forward_trunk_cached(
                iter % 4,
                77,
                &entities,
                &mask,
                &pair_codes,
                &goal,
                &mut scratch,
            );
            let v2 = net.forward_value(&mut scratch);
            net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut scratch, &mut out_pol, &mut out_q);
            net.eval_batch(&refs, &mut bscratch, &mut bout);
            net.forward_trunk_batch(&refs, &mut bscratch);
            net.seed_keyed_trunk_slot(
                &mut scratch,
                100 + iter,
                77,
                n,
                bscratch.state_tokens(0),
                &mask,
            );
            let v3 = net.forward_value(&mut scratch);
            sink += vo.value_unit
                + v.value_unit
                + v2.value_unit
                + v3.value_unit
                + out_pol[a - 1]
                + out_q[a - 1]
                + bout[0].value_unit;
        }

        let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
        assert!(sink.is_finite());
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations in CpuV4W4Net hot path ({cfg_name}), observed {allocs}"
        );
    }
}

#[test]
fn cpu_v4_w4_l0_delta_incremental_zero_heap_allocations() {
    for &(cfg_name, cfg) in &[
        ("192x3_static", V4Config::tactical_192x3()),
        ("192x3_smolgen", V4Config::tactical_192x3().with_smolgen(true)),
        ("96x2_smolgen", V4Config::student_96x2().with_smolgen(true)),
    ] {
        let fp32 = CpuV4Net::deterministic_init(cfg, 29_001).expect("init v4");
        let net = cortex_nn::CpuV4W4Net::from_v4_net(&fp32);

        let n = 32usize;
        let a = 16usize;
        let mut rng = SplitMix64::new(29_002);
        let mut entities: Vec<f32> = (0..n * cfg.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut mask = vec![1.0f32; n];
        mask[n - 1] = 0.0;
        let pair_codes: Vec<u32> = (0..n * n).map(|k| (k % 2304) as u32).collect();
        let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
        let actions: Vec<f32> = (0..a * cfg.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actor_idx: Vec<i16> = (0..a).map(|i| (i % (n - 1)) as i16).collect();
        let target_idx: Vec<i16> = (0..a).map(|i| ((i + 3) % (n - 1)) as i16).collect();
        let mut sigs: Vec<u64> = (0..n as u64).collect();

        let mut scratch = CpuV4W4Scratch::for_config(&cfg, n, a, 4);
        let mut delta: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n);
        let mut out_pol = vec![0.0f32; a];
        let mut out_q = vec![0.0f32; a];

        // Warmup once
        net.forward_trunk_incremental(
            &entities,
            &mask,
            &pair_codes,
            &goal,
            1,
            &sigs,
            &mut delta,
            &mut scratch,
        );
        let _ = net.forward_value(&mut scratch);
        net.forward_policy_q_into(
            &actions,
            &actor_idx,
            &target_idx,
            &mut scratch,
            &mut out_pol,
            &mut out_q,
        );
        let _ = net.eval_value_incremental(
            &entities,
            &mask,
            &pair_codes,
            &goal,
            1,
            &sigs,
            &mut delta,
            &mut scratch,
        );

        ALLOC_COUNT.with(|count| count.set(Some(0)));

        let mut sink = 0.0f32;
        for iter in 0..8u64 {
            let goal_hash = if iter == 4 { 2 } else { 1 };
            match iter % 4 {
                0 => {}
                1 => {
                    sigs[3] = sigs[3].wrapping_add(1);
                    entities[3 * cfg.entity_dim] += 0.01;
                }
                2 => {
                    sigs[0] = sigs[0].wrapping_add(1);
                    sigs[7] = sigs[7].wrapping_add(1);
                    entities[0] -= 0.01;
                    entities[7 * cfg.entity_dim] += 0.01;
                }
                _ => {
                    for s in &mut sigs {
                        *s = s.wrapping_add(10);
                    }
                }
            }

            net.forward_trunk_incremental(
                &entities,
                &mask,
                &pair_codes,
                &goal,
                goal_hash,
                &sigs,
                &mut delta,
                &mut scratch,
            );
            let vw = net.forward_value(&mut scratch);
            net.forward_policy_q_into(
                &actions,
                &actor_idx,
                &target_idx,
                &mut scratch,
                &mut out_pol,
                &mut out_q,
            );
            let vwo = net.eval_value_incremental(
                &entities,
                &mask,
                &pair_codes,
                &goal,
                goal_hash,
                &sigs,
                &mut delta,
                &mut scratch,
            );
            sink += vw.value_unit + vwo.value_unit + out_pol[a - 1] + out_q[a - 1];
        }

        let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
        assert!(sink.is_finite());
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations in CpuV4W4Net Layer0DeltaCache incremental hot path ({cfg_name}), observed {allocs}"
        );
    }
}

#[test]
fn cpu_v4_moe_net_and_vnni_zero_heap_allocations() {
    for &(cfg_name, smolgen) in &[("192x3_moe_static", false), ("192x3_moe_smolgen", true)] {
        let base = V4Config::tactical_192x3().with_smolgen(smolgen);
        let cfg = base.with_moe(8, 2, 128, 128);
        let net_fp32 = CpuV4MoeNet::deterministic_init(cfg, 30_404).expect("init moe net");
        let net_vnni = net_fp32.to_vnni();

        let n = 32usize;
        let a = 16usize;
        let mut rng = SplitMix64::new(30_405);
        let entities: Vec<f32> = (0..n * base.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut mask = vec![1.0f32; n];
        mask[n - 1] = 0.0;
        mask[n - 2] = 0.0;
        let pair_codes: Vec<u32> = (0..n * n).map(|k| (k % 2304) as u32).collect();
        let goal: Vec<f32> = (0..base.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
        let actions: Vec<f32> = (0..a * base.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actor_idx: Vec<i16> = (0..a)
            .map(|i| if i % 5 == 0 { -1 } else { (i % (n - 2)) as i16 })
            .collect();
        let target_idx: Vec<i16> = (0..a)
            .map(|i| if i % 4 == 0 { -1 } else { ((i * 3 + 1) % (n - 2)) as i16 })
            .collect();

        let mut sc_fp = CpuV4MoeNetScratch::for_config(&cfg, n, a, 8);
        let mut sc_vn = CpuV4VnniMoeNetScratch::for_config(&cfg, n, a, 8);
        let mut out_pol = vec![0.0f32; a];
        let mut out_q = vec![0.0f32; a];

        // Warmup all paths once before enabling allocation tracking.
        net_fp32.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_fp);
        let _ = net_fp32.forward_value(&mut sc_fp);
        net_fp32.forward_policy_q_into(
            &actions,
            &actor_idx,
            &target_idx,
            &mut sc_fp,
            &mut out_pol,
            &mut out_q,
        );
        let _ = net_fp32.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut sc_fp);

        net_vnni.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_vn);
        let _ = net_vnni.forward_value(&mut sc_vn);
        net_vnni.forward_policy_q_into(
            &actions,
            &actor_idx,
            &target_idx,
            &mut sc_vn,
            &mut out_pol,
            &mut out_q,
        );
        let _ = net_vnni.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut sc_vn);

        ALLOC_COUNT.with(|count| count.set(Some(0)));

        let mut sink = 0.0f32;
        for iter in 0..8u64 {
            let vo_fp = net_fp32.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut sc_fp);
            net_fp32.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_fp);
            let v_fp = net_fp32.forward_value(&mut sc_fp);
            net_fp32.forward_policy_q_into(
                &actions,
                &actor_idx,
                &target_idx,
                &mut sc_fp,
                &mut out_pol,
                &mut out_q,
            );
            let _ = net_fp32.forward_trunk_cached(
                iter % 4,
                30,
                &entities,
                &mask,
                &pair_codes,
                &goal,
                &mut sc_fp,
            );
            let v_fp2 = net_fp32.forward_value(&mut sc_fp);
            sink += vo_fp.value_unit + v_fp.value_unit + v_fp2.value_unit + out_pol[0] + out_q[0];

            let vo_vn = net_vnni.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut sc_vn);
            net_vnni.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_vn);
            let v_vn = net_vnni.forward_value(&mut sc_vn);
            net_vnni.forward_policy_q_into(
                &actions,
                &actor_idx,
                &target_idx,
                &mut sc_vn,
                &mut out_pol,
                &mut out_q,
            );
            let _ = net_vnni.forward_trunk_cached(
                iter % 4,
                30,
                &entities,
                &mask,
                &pair_codes,
                &goal,
                &mut sc_vn,
            );
            let v_vn2 = net_vnni.forward_value(&mut sc_vn);
            sink += vo_vn.value_unit + v_vn.value_unit + v_vn2.value_unit + out_pol[a - 1] + out_q[a - 1];
        }

        let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
        assert!(sink.is_finite());
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations in CpuV4MoeNet/CpuV4VnniMoeNet hot path ({cfg_name}), observed {allocs}"
        );
    }
}

#[test]
fn cpu_v4_moe_net_and_vnni_batch_eval_zero_heap_allocations() {
    for &has_smolgen in &[false, true] {
        let base = V4Config::tactical_192x3().with_smolgen(has_smolgen);
        let cfg = base.with_moe(8, 2, 128, 128);
        let net_fp32 = CpuV4MoeNet::deterministic_init(cfg, 30_950 + has_smolgen as u64)
            .expect("init moe batch");
        let net_vnni = net_fp32.to_vnni();

        // Mixed N_i with 10 states > max_batch=4 to prove multi-chunk rollover performs 0 allocs!
        let ns = [12usize, 16, 24, 32, 16, 20, 32, 12, 28, 16];
        let a = 16usize;
        let mut rng = SplitMix64::new(30_999 + has_smolgen as u64);
        type OwnedV4State = (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>);
        let owned: Vec<OwnedV4State> = ns
            .iter()
            .map(|&n| {
                let ent = (0..n * base.entity_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let mut mask = vec![1.0f32; n];
                mask[n - 1] = 0.0;
                let pairs = (0..n * n)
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
                let goal = (0..base.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
                (ent, mask, pairs, goal)
            })
            .collect();
        let refs: Vec<V4StateRef<'_>> = owned
            .iter()
            .map(|(ent, mask, pairs, goal)| V4StateRef {
                entities_flat: ent,
                entity_mask: mask,
                pair_codes: pairs,
                goal,
            })
            .collect();
        let actions: Vec<f32> = (0..a * base.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actor_idx: Vec<i16> = (0..a).map(|i| (i % 11) as i16).collect();
        let target_idx: Vec<i16> = (0..a).map(|i| ((i + 3) % 11) as i16).collect();

        let mut bsc_fp = CpuV4MoeNetBatchScratch::for_net(&net_fp32, 4, 32);
        let mut bsc_vn = CpuV4VnniMoeNetBatchScratch::for_net(&net_vnni, 4, 32);
        let mut sc_fp = CpuV4MoeNetScratch::for_config(&cfg, 32, a, 8);
        let mut sc_vn = CpuV4VnniMoeNetScratch::for_config(&cfg, 32, a, 8);
        let mut out_pol = vec![0.0f32; a];
        let mut out_q = vec![0.0f32; a];
        let mut out = vec![
            CpuV4Value {
                value_unit: 0.0,
                aux_probs: [0.0; MAX_V4_AUX_PROBS],
                aux_probs_len: 0,
                aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
                aux_scalars_len: 0,
            };
            refs.len()
        ];

        // Warmup all paths once before enabling allocation tracking.
        net_fp32.eval_batch(&refs, &mut bsc_fp, &mut out);
        net_fp32.forward_trunk_batch(&refs[..4], &mut bsc_fp);
        net_fp32.seed_keyed_trunk_slot(
            &mut sc_fp,
            1,
            7,
            refs[0].entity_mask.len(),
            bsc_fp.state_tokens(0),
            refs[0].entity_mask,
        );
        net_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);

        net_vnni.eval_batch(&refs, &mut bsc_vn, &mut out);
        net_vnni.forward_trunk_batch(&refs[..4], &mut bsc_vn);
        net_vnni.seed_keyed_trunk_slot(
            &mut sc_vn,
            1,
            7,
            refs[0].entity_mask.len(),
            bsc_vn.state_tokens(0),
            refs[0].entity_mask,
        );
        net_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);

        ALLOC_COUNT.with(|count| count.set(Some(0)));

        let mut sink = 0.0f32;
        for iter in 0..4u64 {
            // Multi-chunk rollover (10 states > max_batch=4)
            net_fp32.eval_batch(&refs, &mut bsc_fp, &mut out);
            sink += out[0].value_unit + out[refs.len() - 1].value_unit;
            net_fp32.forward_trunk_batch(&refs[..4], &mut bsc_fp);
            net_fp32.seed_keyed_trunk_slot(
                &mut sc_fp,
                100 + iter,
                7,
                refs[3].entity_mask.len(),
                bsc_fp.state_tokens(3),
                refs[3].entity_mask,
            );
            net_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);
            sink += bsc_fp.state_tokens(3)[0] + out_pol[0] + out_q[0];

            net_vnni.eval_batch(&refs, &mut bsc_vn, &mut out);
            sink += out[0].value_unit + out[refs.len() - 1].value_unit;
            net_vnni.forward_trunk_batch(&refs[..4], &mut bsc_vn);
            net_vnni.seed_keyed_trunk_slot(
                &mut sc_vn,
                100 + iter,
                7,
                refs[3].entity_mask.len(),
                bsc_vn.state_tokens(3),
                refs[3].entity_mask,
            );
            net_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
            sink += bsc_vn.state_tokens(3)[0] + out_pol[a - 1] + out_q[a - 1];
        }

        let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
        assert!(sink.is_finite());
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations in batched CpuV4MoeNet/CpuV4VnniMoeNet (smolgen={has_smolgen}), observed {allocs}"
        );
    }
}

#[test]
fn cpu_v4_w4_moe_ffn_and_net_zero_heap_allocations() {
    for &has_smolgen in &[false, true] {
        let base = V4Config::tactical_192x3().with_smolgen(has_smolgen);
        let cfg = base.with_moe(8, 2, 128, 128);
        let fp32 = CpuV4MoeNet::deterministic_init(cfg, 32_001 + has_smolgen as u64)
            .expect("init moe w4");
        let net_w4 = fp32.to_w4();
        let ffn_w4 = fp32.layer_ffn(0).to_w4();

        // Mixed N_i with 10 states > max_batch=4 to prove multi-chunk rollover performs 0 allocs!
        let ns = [12usize, 16, 24, 32, 16, 20, 32, 12, 28, 16];
        let a = 16usize;
        let mut rng = SplitMix64::new(32_010 + has_smolgen as u64);
        type OwnedV4State = (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>);
        let owned: Vec<OwnedV4State> = ns
            .iter()
            .map(|&n| {
                let ent = (0..n * base.entity_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let mut mask = vec![1.0f32; n];
                mask[n - 1] = 0.0;
                let pairs = (0..n * n).map(|k| (k % 2304) as u32).collect();
                let goal = (0..base.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
                (ent, mask, pairs, goal)
            })
            .collect();
        let refs: Vec<V4StateRef<'_>> = owned
            .iter()
            .map(|(ent, mask, pairs, goal)| V4StateRef {
                entities_flat: ent,
                entity_mask: mask,
                pair_codes: pairs,
                goal,
            })
            .collect();
        let actions: Vec<f32> = (0..a * base.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actor_idx: Vec<i16> = (0..a).map(|i| (i % 11) as i16).collect();
        let target_idx: Vec<i16> = (0..a).map(|i| ((i + 3) % 11) as i16).collect();

        let ffn_x: Vec<f32> = (0..64 * base.d_model)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let ffn_mask = vec![1.0f32; 64];
        let mut ffn_out = vec![0.0f32; 64 * base.d_model];
        let mut ffn_cnt = vec![0u64; cfg.num_routed_experts];
        let mut ffn_sc = CpuV4W4MoeScratch::for_config(&cfg, 64);

        let mut sc = CpuV4W4MoeNetScratch::for_config(&cfg, 32, a, 8);
        let mut bsc = CpuV4W4MoeNetBatchScratch::for_net(&net_w4, 4, 32);
        let mut out_pol = vec![0.0f32; a];
        let mut out_q = vec![0.0f32; a];
        let mut out = vec![
            CpuV4Value {
                value_unit: 0.0,
                aux_probs: [0.0; MAX_V4_AUX_PROBS],
                aux_probs_len: 0,
                aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
                aux_scalars_len: 0,
            };
            refs.len()
        ];

        // Warmup all paths once before enabling allocation tracking.
        ffn_w4.forward(&ffn_x, Some(&ffn_mask), &mut ffn_out, Some(&mut ffn_cnt), &mut ffn_sc);
        net_w4.forward_trunk(
            refs[3].entities_flat,
            refs[3].entity_mask,
            refs[3].pair_codes,
            refs[3].goal,
            &mut sc,
        );
        let _ = net_w4.forward_value(&mut sc);
        net_w4.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut out_pol, &mut out_q);
        let _ = net_w4.eval_value_only(
            refs[3].entities_flat,
            refs[3].entity_mask,
            refs[3].pair_codes,
            refs[3].goal,
            &mut sc,
        );
        net_w4.eval_batch(&refs, &mut bsc, &mut out);
        net_w4.forward_trunk_batch(&refs[..4], &mut bsc);

        ALLOC_COUNT.with(|count| count.set(Some(0)));

        let mut sink = 0.0f32;
        for iter in 0..4u64 {
            ffn_w4.forward(&ffn_x, Some(&ffn_mask), &mut ffn_out, Some(&mut ffn_cnt), &mut ffn_sc);
            let vo = net_w4.eval_value_only(
                refs[3].entities_flat,
                refs[3].entity_mask,
                refs[3].pair_codes,
                refs[3].goal,
                &mut sc,
            );
            net_w4.forward_trunk(
                refs[3].entities_flat,
                refs[3].entity_mask,
                refs[3].pair_codes,
                refs[3].goal,
                &mut sc,
            );
            let v1 = net_w4.forward_value(&mut sc);
            let (p1, q1) = net_w4.forward_policy_q(&actions, &actor_idx, &target_idx, &mut sc);
            sink += p1[0] + q1[0];
            let _ = net_w4.forward_trunk_cached(
                iter % 4,
                32,
                refs[3].entities_flat,
                refs[3].entity_mask,
                refs[3].pair_codes,
                refs[3].goal,
                &mut sc,
            );
            net_w4.eval_batch(&refs, &mut bsc, &mut out);
            net_w4.forward_trunk_batch(&refs[..4], &mut bsc);
            net_w4.seed_keyed_trunk_slot(
                &mut sc,
                100 + iter,
                32,
                refs[3].entity_mask.len(),
                bsc.state_tokens(3),
                refs[3].entity_mask,
            );
            let v2 = net_w4.forward_value(&mut sc);
            net_w4.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut out_pol, &mut out_q);
            sink += ffn_out[0] + vo.value_unit + v1.value_unit + v2.value_unit + out[0].value_unit + out_pol[a - 1] + out_q[a - 1];
        }

        let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
        assert!(sink.is_finite());
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations in CpuV4W4MoeFfn/CpuV4W4MoeNet (smolgen={has_smolgen}), observed {allocs}"
        );
    }
}

#[test]
fn cpu_v4_moe_all_three_l0_delta_incremental_zero_heap_allocations() {
    for &has_smolgen in &[false, true] {
        let base = V4Config::tactical_192x3().with_smolgen(has_smolgen);
        let cfg = base.with_moe(8, 2, 128, 128);
        let net_fp32 = CpuV4MoeNet::deterministic_init(cfg, 32_100 + has_smolgen as u64)
            .expect("init moe delta");
        let net_vnni = net_fp32.to_vnni();
        let net_w4 = net_fp32.to_w4();

        let n = 32usize;
        let a = 16usize;
        let mut rng = SplitMix64::new(32_110 + has_smolgen as u64);
        let mut entities: Vec<f32> = (0..n * base.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut mask = vec![1.0f32; n];
        mask[n - 1] = 0.0;
        let pair_codes: Vec<u32> = (0..n * n).map(|k| (k % 2304) as u32).collect();
        let goal: Vec<f32> = (0..base.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
        let actions: Vec<f32> = (0..a * base.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actor_idx: Vec<i16> = (0..a).map(|i| (i % (n - 1)) as i16).collect();
        let target_idx: Vec<i16> = (0..a).map(|i| ((i + 3) % (n - 1)) as i16).collect();
        let mut sigs: Vec<u64> = (0..n as u64).collect();

        let mut sc_fp = CpuV4MoeNetScratch::for_config(&cfg, n, a, 4);
        let mut sc_vn = CpuV4VnniMoeNetScratch::for_config(&cfg, n, a, 4);
        let mut sc_w4 = CpuV4W4MoeNetScratch::for_config(&cfg, n, a, 4);
        let mut df: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&base, n);
        let mut dv: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&base, n);
        let mut dw: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&base, n);
        let mut out_pol = vec![0.0f32; a];
        let mut out_q = vec![0.0f32; a];

        // Warmup all 3 MoE nets
        net_fp32.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 1, &sigs, &mut df, &mut sc_fp);
        let _ = net_fp32.forward_value(&mut sc_fp);
        net_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);
        let _ = net_fp32.eval_value_incremental(&entities, &mask, &pair_codes, &goal, 1, &sigs, &mut df, &mut sc_fp);

        net_vnni.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 1, &sigs, &mut dv, &mut sc_vn);
        let _ = net_vnni.forward_value(&mut sc_vn);
        net_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
        let _ = net_vnni.eval_value_incremental(&entities, &mask, &pair_codes, &goal, 1, &sigs, &mut dv, &mut sc_vn);

        net_w4.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 1, &sigs, &mut dw, &mut sc_w4);
        let _ = net_w4.forward_value(&mut sc_w4);
        net_w4.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_w4, &mut out_pol, &mut out_q);
        let _ = net_w4.eval_value_incremental(&entities, &mask, &pair_codes, &goal, 1, &sigs, &mut dw, &mut sc_w4);

        ALLOC_COUNT.with(|count| count.set(Some(0)));

        let mut sink = 0.0f32;
        for iter in 0..8u64 {
            let goal_hash = if iter == 4 { 2 } else { 1 };
            match iter % 4 {
                0 => {}
                1 => {
                    sigs[3] = sigs[3].wrapping_add(1);
                    entities[3 * base.entity_dim] += 0.01;
                }
                2 => {
                    sigs[0] = sigs[0].wrapping_add(1);
                    sigs[7] = sigs[7].wrapping_add(1);
                    entities[0] -= 0.01;
                    entities[7 * base.entity_dim] += 0.01;
                }
                _ => {
                    for s in &mut sigs {
                        *s = s.wrapping_add(10);
                    }
                }
            }

            net_fp32.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, goal_hash, &sigs, &mut df, &mut sc_fp);
            let vf = net_fp32.forward_value(&mut sc_fp);
            net_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);
            let vfo = net_fp32.eval_value_incremental(&entities, &mask, &pair_codes, &goal, goal_hash, &sigs, &mut df, &mut sc_fp);

            net_vnni.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, goal_hash, &sigs, &mut dv, &mut sc_vn);
            let vv = net_vnni.forward_value(&mut sc_vn);
            net_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
            let vvo = net_vnni.eval_value_incremental(&entities, &mask, &pair_codes, &goal, goal_hash, &sigs, &mut dv, &mut sc_vn);

            net_w4.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, goal_hash, &sigs, &mut dw, &mut sc_w4);
            let vw = net_w4.forward_value(&mut sc_w4);
            net_w4.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_w4, &mut out_pol, &mut out_q);
            let vwo = net_w4.eval_value_incremental(&entities, &mask, &pair_codes, &goal, goal_hash, &sigs, &mut dw, &mut sc_w4);

            sink += vf.value_unit + vfo.value_unit + vv.value_unit + vvo.value_unit + vw.value_unit + vwo.value_unit + out_pol[0] + out_q[a - 1];
        }

        let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
        assert!(sink.is_finite());
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations in Layer0DeltaCache incremental hot path on all 3 MoE nets (smolgen={has_smolgen}), observed {allocs}"
        );
    }
}

#[test]
fn quant_linear_w8_and_w4_zero_heap_allocations() {
    use std::hint::black_box;

    let shapes: &[(&str, usize, usize, usize)] = &[
        ("ItemForge_768x1344_b1", 1, 768, 1344),
        ("CodeDungeon_96x128_b64", 64, 96, 128),
    ];

    let mut rng = SplitMix64::new(33_099);
    for &(name, rows, in_dim, out_dim) in shapes {
        let w_f32: Vec<f32> = (0..in_dim * out_dim)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.05)
            .collect();
        let b_f32: Vec<f32> = (0..out_dim)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1)
            .collect();
        let x_f32: Vec<f32> = (0..rows * in_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();

        let l_w8 = QuantLinearW8::from_f32_row_major(&w_f32, Some(&b_f32), in_dim, out_dim);
        let l_w4 = QuantLinearW4::from_f32_row_major(&w_f32, Some(&b_f32), in_dim, out_dim);
        let mut scratch = QuantLinearScratch::for_dims(rows, in_dim);
        let mut out_w8 = vec![0.0f32; rows * out_dim];
        let mut out_w4 = vec![0.0f32; rows * out_dim];

        // Warmup once before enabling allocation tracking.
        l_w8.forward(&x_f32, rows, &mut scratch, &mut out_w8);
        l_w8.forward_add_residual(&x_f32, rows, &mut scratch, &mut out_w8);
        scratch.quantize_w8(&x_f32, rows, in_dim);
        l_w8.forward_prequant(rows, &scratch, &mut out_w8);
        l_w8.forward_prequant_add_residual(rows, &scratch, &mut out_w8);

        l_w4.forward(&x_f32, rows, &mut scratch, &mut out_w4);
        l_w4.forward_add_residual(&x_f32, rows, &mut scratch, &mut out_w4);
        scratch.quantize_w4(&x_f32, rows, in_dim);
        l_w4.forward_prequant(rows, &scratch, &mut out_w4);
        l_w4.forward_prequant_add_residual(rows, &scratch, &mut out_w4);

        ALLOC_COUNT.with(|count| count.set(Some(0)));

        let mut sink = 0.0f32;
        for _ in 0..16 {
            l_w8.forward(black_box(&x_f32), rows, &mut scratch, black_box(&mut out_w8));
            l_w8.forward_add_residual(
                black_box(&x_f32),
                rows,
                &mut scratch,
                black_box(&mut out_w8),
            );
            scratch.quantize_w8(black_box(&x_f32), rows, in_dim);
            l_w8.forward_prequant(rows, &scratch, black_box(&mut out_w8));
            l_w8.forward_prequant_add_residual(rows, &scratch, black_box(&mut out_w8));

            l_w4.forward(black_box(&x_f32), rows, &mut scratch, black_box(&mut out_w4));
            l_w4.forward_add_residual(
                black_box(&x_f32),
                rows,
                &mut scratch,
                black_box(&mut out_w4),
            );
            scratch.quantize_w4(black_box(&x_f32), rows, in_dim);
            l_w4.forward_prequant(rows, &scratch, black_box(&mut out_w4));
            l_w4.forward_prequant_add_residual(rows, &scratch, black_box(&mut out_w4));

            sink += black_box(out_w8[0]) + black_box(out_w4[out_dim - 1]);
        }

        let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
        assert!(sink.is_finite());
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations in QuantLinearW8/W4 hot path ({name}), observed {allocs}"
        );
    }
}

#[test]
fn cpu_dense_net_mlp_and_simba_film_zero_heap_allocations() {
    use std::hint::black_box;

    let cases: &[(&str, DenseConfig)] = &[
        (
            "ItemForge_MlpGelu_768x1344x32",
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 768,
                hidden_dim: 1344,
                output_dim: 32,
                cond_dim: 0,
                blocks: 1,
                schema_hash: DenseConfig::compute_schema_hash("itemforge_zero_alloc", 1),
            },
        ),
        (
            "Deep_MlpGelu_96x128x48_b3",
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 96,
                hidden_dim: 128,
                output_dim: 48,
                cond_dim: 0,
                blocks: 3,
                schema_hash: DenseConfig::compute_schema_hash("deep_mlp_zero_alloc", 1),
            },
        ),
        (
            "CodeDungeon_SimBaFilm_96x128x48_c16_b3",
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 96,
                hidden_dim: 128,
                output_dim: 48,
                cond_dim: 16,
                blocks: 3,
                schema_hash: DenseConfig::compute_schema_hash("codedungeon_zero_alloc", 1),
            },
        ),
    ];

    let mut rng = SplitMix64::new(36_099);
    for &(name, cfg) in cases {
        let x64: Vec<f32> = (0..64 * cfg.input_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let c64: Option<Vec<f32>> = if cfg.cond_dim > 0 {
            Some(
                (0..64 * cfg.cond_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect(),
            )
        } else {
            None
        };
        let mut out64 = vec![0.0f32; 64 * cfg.output_dim];

        for quant in [
            DenseQuantMode::Fp32,
            DenseQuantMode::W8,
            DenseQuantMode::W4Group32,
        ] {
            let net = CpuDenseNet::deterministic_init(cfg, quant, 36_111).expect("init dense");
            let mut scratch = net.scratch(64);

            // Warm up rows=1 and rows=64 before enabling allocation tracking.
            net.forward_into(&x64, c64.as_deref(), 1, &mut scratch, &mut out64)
                .expect("warmup b1");
            net.forward_into(&x64, c64.as_deref(), 64, &mut scratch, &mut out64)
                .expect("warmup b64");

            ALLOC_COUNT.with(|count| count.set(Some(0)));

            let mut sink = 0.0f32;
            for _ in 0..8 {
                net.forward_into(
                    black_box(&x64),
                    c64.as_deref().map(black_box),
                    1,
                    &mut scratch,
                    black_box(&mut out64),
                )
                .expect("b1");
                sink += black_box(out64[0]);

                net.forward_into(
                    black_box(&x64),
                    c64.as_deref().map(black_box),
                    64,
                    &mut scratch,
                    black_box(&mut out64),
                )
                .expect("b64");
                sink += black_box(out64[64 * cfg.output_dim - 1]);
            }

            let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
            assert!(sink.is_finite());
            assert_eq!(
                allocs, 0,
                "expected 0 heap allocations in CpuDenseNet ({name}, {quant:?}), observed {allocs}"
            );
        }
    }
}

#[test]
fn wave40a_warmed_weight_refresh_and_inference_zero_heap_allocations() {
    use std::hint::black_box;

    let cfg = V4Config::student_96x2().with_smolgen(true);
    let mut fp_net = CpuV4Net::deterministic_init(cfg, 40_901).expect("init fp");
    let fp_alt = CpuV4Net::deterministic_init(cfg, 40_902).expect("init fp alt");
    let w_a = fp_net.weights().to_vec();
    let w_b = fp_alt.weights().to_vec();
    let mut vn_net = CpuV4VnniNet::from_cpu_v4(fp_net.clone());

    let n = 16usize;
    let a = 8usize;
    let mut rng = SplitMix64::new(40_903);
    let entities: Vec<f32> = (0..n * cfg.entity_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let mut mask = vec![1.0f32; n];
    mask[n - 1] = 0.0;
    let pair_codes: Vec<u32> = (0..n * n)
        .map(|k| (k % cfg.pair_lut_entries()) as u32)
        .collect();
    let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
    let actions: Vec<f32> = (0..a * cfg.action_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let actor_idx: Vec<i16> = (0..a).map(|i| (i % (n - 1)) as i16).collect();
    let target_idx: Vec<i16> = (0..a).map(|i| ((i + 2) % (n - 1)) as i16).collect();
    let sigs: Vec<u64> = (0..n as u64).collect();

    let mut sc_fp = CpuV4Scratch::for_config(&cfg, n, a, 4);
    let mut sc_vn = CpuV4VnniScratch::for_config(&cfg, n, a, 4);
    let mut delta_fp: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n);
    let mut delta_vn: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n);
    let mut out_pol = vec![0.0f32; a];
    let mut out_q = vec![0.0f32; a];

    // Warm up refresh + cached/incremental trunk + value + policy/Q.
    fp_net.update_weights_inplace(&w_b).expect("warmup fp refresh");
    fp_net.forward_trunk_cached(1, 2, &entities, &mask, &pair_codes, &goal, &mut sc_fp);
    let _ = fp_net.forward_value(&mut sc_fp);
    fp_net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);
    fp_net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 2, &sigs, &mut delta_fp, &mut sc_fp);
    let _ = fp_net.eval_value_incremental(&entities, &mask, &pair_codes, &goal, 2, &sigs, &mut delta_fp, &mut sc_fp);

    vn_net.update_weights_inplace(&w_b).expect("warmup vnni refresh");
    vn_net.forward_trunk_cached(1, 2, &entities, &mask, &pair_codes, &goal, &mut sc_vn);
    let _ = vn_net.forward_value(&mut sc_vn);
    vn_net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
    vn_net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 2, &sigs, &mut delta_vn, &mut sc_vn);
    let _ = vn_net.eval_value_incremental(&entities, &mask, &pair_codes, &goal, 2, &sigs, &mut delta_vn, &mut sc_vn);

    ALLOC_COUNT.with(|count| count.set(Some(0)));

    let mut sink = 0.0f32;
    for iter in 0..4usize {
        let w_src = if iter.is_multiple_of(2) { &w_a } else { &w_b };

        fp_net.update_weights_inplace(black_box(w_src)).expect("fp refresh");
        let hit_fp0 = fp_net.forward_trunk_cached(1, 2, &entities, &mask, &pair_codes, &goal, &mut sc_fp);
        assert!(!hit_fp0);
        let hit_fp1 = fp_net.forward_trunk_cached(1, 2, &entities, &mask, &pair_codes, &goal, &mut sc_fp);
        assert!(hit_fp1);
        let v_fp = fp_net.forward_value(&mut sc_fp);
        fp_net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);
        fp_net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_fp, &mut out_pol, &mut out_q);
        fp_net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 2, &sigs, &mut delta_fp, &mut sc_fp);
        let vi_fp = fp_net.eval_value_incremental(&entities, &mask, &pair_codes, &goal, 2, &sigs, &mut delta_fp, &mut sc_fp);
        sink += black_box(v_fp.value_unit + vi_fp.value_unit + out_pol[0] + out_q[0]);

        vn_net.update_weights_inplace(black_box(w_src)).expect("vnni refresh");
        let hit_vn0 = vn_net.forward_trunk_cached(1, 2, &entities, &mask, &pair_codes, &goal, &mut sc_vn);
        assert!(!hit_vn0);
        let hit_vn1 = vn_net.forward_trunk_cached(1, 2, &entities, &mask, &pair_codes, &goal, &mut sc_vn);
        assert!(hit_vn1);
        let v_vn = vn_net.forward_value(&mut sc_vn);
        vn_net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
        vn_net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_vn, &mut out_pol, &mut out_q);
        vn_net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 2, &sigs, &mut delta_vn, &mut sc_vn);
        let vi_vn = vn_net.eval_value_incremental(&entities, &mask, &pair_codes, &goal, 2, &sigs, &mut delta_vn, &mut sc_vn);
        sink += black_box(v_vn.value_unit + vi_vn.value_unit + out_pol[a - 1] + out_q[a - 1]);
    }

    let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
    assert!(sink.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in warmed refresh + inference hot path, observed {allocs}"
    );
}

#[test]
fn wave44b_nnz_simbav2_modulator_zero_alloc() {
    use cortex_nn::dense_net::DenseActivation;
    use cortex_nn::dense_quant::FactorizedModulator;
    use std::hint::black_box;

    let mut rng = SplitMix64::new(44_8001);

    // 1. QuantLinearW8 & QuantLinearW4 NNZ sparse hot paths (B=1 & B=4, 192->512 & 768->1344).
    for &(rows, in_dim, out_dim) in &[(1usize, 192, 512), (4, 512, 192), (1, 768, 1344)] {
        let w: Vec<f32> = (0..in_dim * out_dim)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.05)
            .collect();
        let b: Vec<f32> = (0..out_dim)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1)
            .collect();
        let x: Vec<f32> = (0..rows * in_dim)
            .map(|_| {
                let v = rng.next_f32();
                if v > 0.85 { (v - 0.85) * 4.0 } else { 0.0 }
            })
            .collect();

        let l_w8 = QuantLinearW8::from_f32_row_major(&w, Some(&b), in_dim, out_dim);
        let l_w4 = QuantLinearW4::from_f32_row_major(&w, Some(&b), in_dim, out_dim);
        let mut sc = QuantLinearScratch::for_dims(rows, in_dim);
        let mut out_w8 = vec![0.0f32; rows * out_dim];
        let mut out_w4 = vec![0.0f32; rows * out_dim];

        // Warmup
        l_w8.forward_nnz(&x, rows, &mut sc, &mut out_w8);
        l_w8.forward_nnz_add_residual(&x, rows, &mut sc, &mut out_w8);
        sc.quantize_w8_nnz(&x, rows, in_dim);
        l_w8.forward_prequant_nnz(rows, &sc, &mut out_w8);
        l_w8.forward_prequant_nnz_add_residual(rows, &sc, &mut out_w8);
        l_w4.forward_nnz(&x, rows, &mut sc, &mut out_w4);
        l_w4.forward_nnz_add_residual(&x, rows, &mut sc, &mut out_w4);
        sc.quantize_w4_nnz(&x, rows, in_dim);
        l_w4.forward_prequant_nnz(rows, &sc, &mut out_w4);
        l_w4.forward_prequant_nnz_add_residual(rows, &sc, &mut out_w4);

        ALLOC_COUNT.with(|count| count.set(Some(0)));
        let mut sink = 0.0f32;
        for _ in 0..8 {
            l_w8.forward_nnz(black_box(&x), rows, &mut sc, black_box(&mut out_w8));
            l_w8.forward_nnz_add_residual(black_box(&x), rows, &mut sc, black_box(&mut out_w8));
            sc.quantize_w8_nnz(black_box(&x), rows, in_dim);
            l_w8.forward_prequant_nnz(rows, &sc, black_box(&mut out_w8));
            l_w8.forward_prequant_nnz_add_residual(rows, &sc, black_box(&mut out_w8));
            l_w4.forward_nnz(black_box(&x), rows, &mut sc, black_box(&mut out_w4));
            l_w4.forward_nnz_add_residual(black_box(&x), rows, &mut sc, black_box(&mut out_w4));
            sc.quantize_w4_nnz(black_box(&x), rows, in_dim);
            l_w4.forward_prequant_nnz(rows, &sc, black_box(&mut out_w4));
            l_w4.forward_prequant_nnz_add_residual(rows, &sc, black_box(&mut out_w4));
            sink += black_box(out_w8[0]) + black_box(out_w4[out_dim - 1]);
        }
        let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
        assert!(sink.is_finite());
        assert_eq!(
            allocs, 0,
            "expected 0 heap allocations in NNZ W8/W4 ({rows}x{in_dim}->{out_dim}), got {allocs}"
        );
    }

    // 2. SimBaV2 CpuDenseNet (Fp32, W8, W4Group32) × (Gelu, ReluSq) zero-alloc.
    let sv2_cfg = DenseConfig {
        arch: DenseArch::SimBaV2,
        input_dim: 96,
        hidden_dim: 128,
        output_dim: 48,
        cond_dim: 16,
        blocks: 3,
        schema_hash: DenseConfig::compute_schema_hash("wave44b_simbav2_zero_alloc", 1),
    };
    let x16: Vec<f32> = (0..16 * sv2_cfg.input_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let c16: Vec<f32> = (0..16 * sv2_cfg.cond_dim)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let mut out16 = vec![0.0f32; 16 * sv2_cfg.output_dim];
    for quant in [
        DenseQuantMode::Fp32,
        DenseQuantMode::W8,
        DenseQuantMode::W4Group32,
    ] {
        for act in [DenseActivation::Gelu, DenseActivation::ReluSq] {
            let net = CpuDenseNet::deterministic_init(sv2_cfg, quant, 44_8002)
                .expect("init simbav2")
                .with_activation(act);
            let mut sc = net.scratch(16);
            net.forward_into(&x16, Some(&c16), 1, &mut sc, &mut out16)
                .expect("warmup b1");
            net.forward_into(&x16, Some(&c16), 16, &mut sc, &mut out16)
                .expect("warmup b16");

            ALLOC_COUNT.with(|count| count.set(Some(0)));
            let mut sink = 0.0f32;
            for _ in 0..8 {
                net.forward_into(
                    black_box(&x16),
                    Some(black_box(&c16)),
                    1,
                    &mut sc,
                    black_box(&mut out16),
                )
                .expect("b1");
                sink += black_box(out16[0]);
                net.forward_into(
                    black_box(&x16),
                    Some(black_box(&c16)),
                    16,
                    &mut sc,
                    black_box(&mut out16),
                )
                .expect("b16");
                sink += black_box(out16[16 * sv2_cfg.output_dim - 1]);
            }
            let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
            assert!(sink.is_finite());
            assert_eq!(
                allocs, 0,
                "expected 0 heap allocations in SimBaV2 ({quant:?}, {act:?}), got {allocs}"
            );
        }
    }

    // 3. FactorizedModulator zero-alloc (eval_gate_into + dense & NNZ modulated forward).
    let (in_dim, out_dim, rank, cond_dim, rows) = (192usize, 512, 8, 16, 4);
    let w: Vec<f32> = (0..in_dim * out_dim)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.05)
        .collect();
    let b: Vec<f32> = (0..out_dim)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1)
        .collect();
    let v: Vec<f32> = (0..rank * in_dim)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.08)
        .collect();
    let u: Vec<f32> = (0..out_dim * rank)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.08)
        .collect();
    let gw: Vec<f32> = (0..cond_dim * rank)
        .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.2)
        .collect();
    let gb: Vec<f32> = (0..rank).map(|_| rng.next_f32() - 0.5).collect();
    let base = QuantLinearW8::from_f32_row_major(&w, Some(&b), in_dim, out_dim);
    let fm = FactorizedModulator::from_f32(base, &v, &u, rank)
        .with_context_gate(&gw, &gb, cond_dim)
        .expect("context gate");
    let x_mod: Vec<f32> = (0..rows * in_dim)
        .map(|_| {
            let r = rng.next_f32();
            if r > 0.85 { r } else { 0.0 }
        })
        .collect();
    let cond_v: Vec<f32> = (0..cond_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    let mut gate_buf = vec![0.0f32; rank];
    let mut sc = QuantLinearScratch::for_dims(rows, in_dim);
    let mut out_mod = vec![0.0f32; rows * out_dim];

    fm.eval_gate_into(&cond_v, &mut gate_buf).expect("gate");
    fm.forward_modulated_into(&x_mod, &gate_buf, rows, &mut sc, &mut out_mod);
    fm.forward_modulated_nnz_into(&x_mod, &gate_buf, rows, &mut sc, &mut out_mod);

    ALLOC_COUNT.with(|count| count.set(Some(0)));
    let mut sink = 0.0f32;
    for _ in 0..16 {
        fm.eval_gate_into(black_box(&cond_v), black_box(&mut gate_buf))
            .expect("gate");
        fm.forward_modulated_into(
            black_box(&x_mod),
            black_box(&gate_buf),
            rows,
            &mut sc,
            black_box(&mut out_mod),
        );
        sink += black_box(out_mod[0]);
        fm.forward_modulated_nnz_into(
            black_box(&x_mod),
            black_box(&gate_buf),
            rows,
            &mut sc,
            black_box(&mut out_mod),
        );
        sink += black_box(out_mod[out_dim - 1]);
    }
    let allocs = ALLOC_COUNT.with(|count| count.replace(None).unwrap());
    assert!(sink.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in FactorizedModulator hot path, observed {allocs}"
    );
}
