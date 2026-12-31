//! Dedicated integration test with a counting `GlobalAlloc` proving **0 heap allocations
//! and 0 allocated bytes** in `--release` for warmed `CpuSpatial2dNet::forward_into`
//! (`DirectResidual` & `ConservativeFlux`, `FP32` / `PointwiseW8` / `PointwiseW4`,
//! `cond=None` & `cond=Some`, interior & boundary shapes).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use cortex_env::SplitMix64;
use cortex_nn::spatial2d::Spatial2dStepMode;
use cortex_nn::{CpuSpatial2dNet, Spatial2dBoundary, Spatial2dConfig, Spatial2dQuantMode};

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

fn run_zero_alloc_case(
    c: usize,
    cond_dim: usize,
    boundary: Spatial2dBoundary,
    step_mode: Spatial2dStepMode,
    quant: Spatial2dQuantMode,
    h: usize,
    w: usize,
) {
    let mut cfg = Spatial2dConfig {
        channels: c,
        blocks: 2,
        cond_dim,
        boundary,
        step_mode,
        schema_hash: 0,
    };
    cfg.schema_hash = cfg.compute_schema_hash("zero_alloc");

    let net = CpuSpatial2dNet::deterministic_init(cfg, quant, 43_700 + c as u64).expect("init");
    let mut rng = SplitMix64::new(43_777);
    let b = 2usize;
    let x: Vec<f32> = (0..b * h * w * c)
        .map(|_| rng.next_f32() * 2.0 - 1.0)
        .collect();
    let cond: Option<Vec<f32>> = (cond_dim > 0)
        .then(|| (0..b * cond_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect());
    let mut out = vec![0.0f32; x.len()];

    // Warm up lazy scratch() once before enabling allocation tracking.
    let mut scratch = net.scratch();
    net.forward_into(&x, b, h, w, cond.as_deref(), &mut out, &mut scratch)
        .expect("warmup");

    TRACK.with(|cell| cell.set(Some((0, 0))));
    let mut sink = 0.0f32;
    for _ in 0..8 {
        net.forward_into(
            black_box(&x),
            b,
            h,
            w,
            cond.as_deref().map(black_box),
            &mut out,
            &mut scratch,
        )
        .expect("forward_into");
        sink += black_box(out[0]) + black_box(out[out.len() - 1]);
    }
    let (allocs, bytes) = TRACK.with(|cell| cell.replace(None).unwrap());
    assert!(sink.is_finite());
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "expected (0 allocs, 0 bytes) for c={c} cond={cond_dim} {boundary:?} {step_mode:?} {quant:?} {h}x{w}, got ({allocs}, {bytes})"
    );
}

#[test]
fn spatial2d_zero_alloc_all_modes_and_shapes() {
    for &step_mode in &[
        Spatial2dStepMode::DirectResidual,
        Spatial2dStepMode::ConservativeFlux,
    ] {
        for &quant in &[
            Spatial2dQuantMode::Fp32,
            Spatial2dQuantMode::PointwiseW8,
            Spatial2dQuantMode::PointwiseW4,
        ] {
            for &cond_dim in &[0usize, 8] {
                for &boundary in &[Spatial2dBoundary::ZeroPad, Spatial2dBoundary::ClampEdge] {
                    // Interior + boundary with C % 16 == 0 (fast C16 interior path)
                    run_zero_alloc_case(32, cond_dim, boundary, step_mode, quant, 16, 16);
                    // Odd C tail + tiny boundary-only shape
                    run_zero_alloc_case(3, cond_dim, boundary, step_mode, quant, 1, 1);
                    // Odd C tail + interior + border
                    run_zero_alloc_case(7, cond_dim, boundary, step_mode, quant, 5, 5);
                }
            }
        }
    }
}
