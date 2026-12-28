//! Dedicated integration test with a counting `GlobalAlloc` proving **0 heap allocations**
//! on repeated `CpuV4Net` trunk + value + policy/Q evaluations with reused `CpuV4Scratch`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cortex_env::SplitMix64;
use cortex_nn::{
    CpuV4Net, CpuV4Scratch, CpuV4VnniNet, CpuV4VnniScratch, PairBiasSpec, V4Config,
};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: Mutex<()> = Mutex::new(());

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[test]
fn cpu_v4_zero_heap_allocations_on_repeated_forward() {
    let _guard = TEST_LOCK.lock().unwrap();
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

    // Track allocations across repeated uncached + cached trunk, value, and policy/Q passes.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    let mut sink = 0.0f32;
    for iter in 0..8u64 {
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

    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    assert!(sink.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in CpuV4Net hot path, observed {allocs}"
    );
}

#[test]
fn cpu_v4_vnni_zero_heap_allocations_on_repeated_forward() {
    let _guard = TEST_LOCK.lock().unwrap();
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

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    let mut sink = 0.0f32;
    for iter in 0..8u64 {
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

    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    assert!(sink.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in CpuV4VnniNet hot path, observed {allocs}"
    );
}
