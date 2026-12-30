//! Counting `GlobalAlloc` integration test proving **0 steady-state heap allocations**
//! across 100 consecutive warmed calls to `ReplayRing::sample_batch_with_min_n_into`,
//! `ReplayRing::sample_batch_monotonic_window_into`, and `SiblingPairReplay::sample_batch_with_min_n_into`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cortex_env::SplitMix64;
use cortex_train::{
    BatchedInferServer, InferServerConfig, OpKind, ReplayBatch, ReplayRing, ReplayScratch,
    SiblingPair, SiblingPairBatch, SiblingPairReplay, StartupWarmup, Transition,
};

struct CountingAlloc;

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
fn replay_sample_into_zero_heap_allocations() {
    let mut ring = ReplayRing::new(4, 128, 16, 8, 4, 21, 2, 16);
    let mut pairs = SiblingPairReplay::new(128, 16, 4, 0.1, 0.1);

    for i in 0..128 {
        let n_ent = 6 + (i % 18); // max 23 -> bucket 32
        let has_prior = i % 2 == 0;
        ring.push(Transition::new(
            i % 4,
            i % 9 == 0,
            vec![0.25; n_ent * 16],
            n_ent,
            vec![0.5; 4],
            if has_prior { vec![0.1; 8 * 8] } else { Vec::new() },
            if has_prior { 8 } else { 0 },
            if has_prior { vec![0.125; 8] } else { Vec::new() },
            if has_prior { 1.0 } else { 0.0 },
            false,
            0.2,
            21,
            vec![0.8, 0.2],
            vec![1.0, 1.0],
        ));
        pairs.push(SiblingPair {
            good_entities: vec![0.3; n_ent * 16],
            good_num_entities: n_ent,
            bad_entities: vec![-0.1; 6 * 16],
            bad_num_entities: 6,
            goal: vec![0.5; 4],
            delta_value: 1.5,
            delta_priority: 0.8,
        });
    }

    let mut rng = SplitMix64::new(0xC0DE_1414);
    let mut batch = ReplayBatch::default();
    let mut pbatch = SiblingPairBatch::default();
    let mut scratch = ReplayScratch::new();

    // Warm up all 10 ReplayBatch buffers, 6 SiblingPairBatch buffers, and ReplayScratch at max_n=32.
    ring.sample_batch_with_min_n_into(64, 32, &mut rng, &mut batch, &mut scratch);
    ring.sample_batch_monotonic_window_into(64, &mut rng, &mut batch, &mut scratch);
    pairs.sample_batch_with_min_n_into(32, 32, &mut rng, &mut pbatch, &mut scratch);

    ALLOC_COUNT.with(|c| c.set(Some(0)));
    let mut acc = 0.0f64;
    for _ in 0..100 {
        ring.sample_batch_with_min_n_into(64, 32, &mut rng, &mut batch, &mut scratch);
        acc += batch.active_counts[0] as f64;
        ring.sample_batch_monotonic_window_into(64, &mut rng, &mut batch, &mut scratch);
        acc += batch.entities[0] as f64;
        pairs.sample_batch_with_min_n_into(32, 32, &mut rng, &mut pbatch, &mut scratch);
        acc += pbatch.delta_value[0] as f64;
    }
    let allocs = ALLOC_COUNT.with(|c| c.replace(None).unwrap());
    assert!(acc.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations across 300 warmed replay *_into calls, got {allocs}"
    );
}

#[test]
fn infer_server_warmed_client_zero_heap_allocations() {
    let cfg = InferServerConfig {
        fixed_batch: 1,
        buckets: vec![32],
        queue_capacity: 64,
        max_wait_us: 100,
        run_warmup: false,
        op_kind: OpKind::EvalValue,
    };
    let server = BatchedInferServer::start(
        cfg,
        StartupWarmup::new(|_| 0u64),
        |_bn, batch_in: &[u64], batch_out: &mut Vec<u64>| {
            for &x in batch_in {
                batch_out.push(x.wrapping_mul(7).wrapping_add(3));
            }
        },
        |_sn, x| x.wrapping_mul(7).wrapping_add(3),
    );
    let client = server.client();

    // Warm up per-thread reusable reply channel in TLS.
    for i in 0..8u64 {
        assert_eq!(client.infer(16, i), i * 7 + 3);
    }

    ALLOC_COUNT.with(|c| c.set(Some(0)));
    let mut acc = 0u64;
    for i in 0..100u64 {
        acc = acc.wrapping_add(client.infer(16, i));
    }
    let allocs = ALLOC_COUNT.with(|c| c.replace(None).unwrap());

    let stats = server.shutdown();
    assert_eq!(stats.total_items, 108);
    assert_eq!(stats.overflow_cpu_count, 0);
    assert!(acc > 0);
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations across 100 warmed InferClient::infer calls, got {allocs}"
    );
}

#[test]
fn distill_scratch_warmed_zero_heap_allocations() {
    use std::hint::black_box;

    use cortex_train::distill::{
        DistillScratch, compute_calibration_metrics_with_scratch, distill_value_kl_f32_with_scratch,
        masked_softmax_temp_into, masked_t2_kl_loss_f32_with_scratch,
    };

    let n_states = 32usize;
    let sizes = [4usize, 16, 64];
    let mut ref_vals = Vec::with_capacity(n_states);
    let mut cand_vals = Vec::with_capacity(n_states);
    let mut ref_pols = Vec::with_capacity(n_states);
    let mut cand_pols = Vec::with_capacity(n_states);
    let mut ref_qs = Vec::with_capacity(n_states);
    let mut cand_qs = Vec::with_capacity(n_states);
    let mut masks = Vec::with_capacity(n_states);

    let mut rng = SplitMix64::new(0x40C0_2E20);
    for i in 0..n_states {
        let a = sizes[i % sizes.len()];
        ref_vals.push((rng.next_f32() - 0.5) * 2.0);
        cand_vals.push((rng.next_f32() - 0.5) * 2.0);
        ref_pols.push((0..a).map(|_| (rng.next_f32() - 0.5) * 4.0).collect::<Vec<_>>());
        cand_pols.push((0..a).map(|_| (rng.next_f32() - 0.5) * 4.0).collect::<Vec<_>>());
        ref_qs.push(
            (0..a)
                .map(|k| if k % 5 == 0 { 0.25 } else { rng.next_f32() - 0.5 })
                .collect::<Vec<_>>(),
        );
        cand_qs.push(
            (0..a)
                .map(|k| if k % 7 == 0 { -0.0 } else { rng.next_f32() - 0.5 })
                .collect::<Vec<_>>(),
        );
        masks.push((0..a).map(|k| if k % 9 == 8 { 0.0 } else { 1.0 }).collect::<Vec<_>>());
    }
    let val_logits = vec![0.1f32; 64];
    let val_probs = vec![1.0f32 / 64.0; 64];

    let mut scratch = DistillScratch::new();
    let mut probs_out = Vec::new();

    // Warm up scratch and output buffers up to max A=64.
    masked_softmax_temp_into(&ref_pols[2], &masks[2], 2.0, &mut probs_out).unwrap();
    let _ = masked_t2_kl_loss_f32_with_scratch(&cand_pols[2], &ref_pols[2], &masks[2], 2.0, &mut scratch)
        .unwrap();
    let _ = distill_value_kl_f32_with_scratch(&val_logits, &val_probs, &mut scratch).unwrap();
    let _ = compute_calibration_metrics_with_scratch(
        &ref_vals,
        &cand_vals,
        &ref_pols,
        &cand_pols,
        &ref_qs,
        &cand_qs,
        &mut scratch,
    )
    .unwrap();

    ALLOC_COUNT.with(|c| c.set(Some(0)));
    let mut acc = 0.0f64;
    for r in 0..100 {
        let idx = r % n_states;
        masked_softmax_temp_into(
            black_box(&ref_pols[idx]),
            black_box(&masks[idx]),
            2.0,
            &mut probs_out,
        )
        .unwrap();
        acc += black_box(probs_out[0]) as f64;
        let kl = masked_t2_kl_loss_f32_with_scratch(
            black_box(&cand_pols[idx]),
            black_box(&ref_pols[idx]),
            black_box(&masks[idx]),
            2.0,
            &mut scratch,
        )
        .unwrap();
        acc += black_box(kl) as f64;
        let vkl = distill_value_kl_f32_with_scratch(
            black_box(&val_logits),
            black_box(&val_probs),
            &mut scratch,
        )
        .unwrap();
        acc += black_box(vkl) as f64;
        let cal = compute_calibration_metrics_with_scratch(
            black_box(&ref_vals),
            black_box(&cand_vals),
            black_box(&ref_pols),
            black_box(&cand_pols),
            black_box(&ref_qs),
            black_box(&cand_qs),
            &mut scratch,
        )
        .unwrap();
        acc += black_box(cal.q_spearman) as f64;
    }
    let allocs = ALLOC_COUNT.with(|c| c.replace(None).unwrap());
    assert!(acc.is_finite());
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations across 100 warmed DistillScratch calls, got {allocs}"
    );
}
