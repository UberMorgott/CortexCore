//! Wave 46D — Clean-Room Multiresolution `HashGrid` + Tiny MLP vs Equal-Byte Fourier MLP A/B.
//!
//! Run full Burn NdArray (CPU) training + held-out quality + CPU throughput + zero-alloc proof:
//!   RUSTFLAGS="-C target-cpu=native" cargo run --release -p cortex-nn --features burn-ndarray --example wave46_hashgrid
//!
//! Scope note: Burn training in this example is scoped to `burn-ndarray` (CPU). On GPU
//! `burn-cubecl`, `select_assign` backward currently scales serially per feature on large batches.
//! Without `--features burn-ndarray`, runs the CPU-only throughput & zero-alloc verification.

#[allow(dead_code)]
#[path = "wave46_hashgrid/grid.rs"]
mod grid;

#[cfg(feature = "burn-backend")]
#[allow(dead_code)]
#[path = "wave46_hashgrid/burn_grid.rs"]
mod burn_grid;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cortex_env::SplitMix64;
use cortex_nn::{CpuDenseNet, DenseArch, DenseConfig, DenseQuantMode};

use grid::{CpuHashGrid, HashGridConfig, encode_fourier_into};

// ---------------------------------------------------------------------------
// Counting allocator for warmed zero-alloc proof (disabled during setup/training)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Task 1: 2D Procedural Surface / Material Field ([0, 1]^2 -> [height, albedo, roughness])
// ---------------------------------------------------------------------------

#[inline]
fn eval_material_2d(x: f32, y: f32) -> [f32; 3] {
    use core::f32::consts::TAU;

    // Sharp beveled stone/metal tile grid (6x6 tiles) + localized circular rivet bosses.
    let gx = (x * 6.0).fract();
    let gy = (y * 6.0).fract();
    let seam_d = gx.min(1.0 - gx).min(gy.min(1.0 - gy));
    let tile_bevel = ((seam_d - 0.04) * 14.0).clamp(0.0, 1.0);

    let r_tile = ((gx - 0.5) * (gx - 0.5) + (gy - 0.5) * (gy - 0.5)).sqrt();
    let rivet = if r_tile < 0.14 { 0.35 } else { 0.0 };

    // Domain-warped high-frequency surface micro-detail + diagonal emblem stripe.
    let wx = x + 0.03 * (y * 5.0 * TAU).sin();
    let wy = y + 0.03 * (x * 5.0 * TAU).cos();
    let micro = 0.12 * (wx * 19.0 * TAU).sin() * (wy * 17.0 * TAU).cos();
    let height = (0.75 * tile_bevel + rivet + micro - 0.45).clamp(-1.0, 1.0);

    // Albedo: staggered brick parity + radial metallic ring + sharp cutout window.
    let row_i = (y * 6.0).floor() as i32;
    let col_i = ((x * 6.0 + if row_i & 1 != 0 { 0.5 } else { 0.0 }).floor()) as i32;
    let checker = if ((row_i ^ col_i) & 1) == 0 { 0.35 } else { -0.30 };
    let r_center = ((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5)).sqrt();
    let ring = if (r_center - 0.30).abs() < 0.045 { 0.55 } else { 0.0 };
    let stripes = 0.15 * ((wx * 11.0 + wy * 7.0) * TAU).sin();
    let albedo = (checker + ring + stripes).clamp(-1.0, 1.0);

    // Roughness / AO: dark crevice AO near seams + smooth worn center + localized scratches.
    let scratch = (((x * 13.0 - y * 9.0).fract() - 0.5).abs() < 0.035) as i32 as f32 * 0.45;
    let ao = 0.6 * tile_bevel - 0.4 * (1.0 - r_center).clamp(0.0, 1.0) + scratch;
    let roughness = ao.clamp(-1.0, 1.0);

    [height, albedo, roughness]
}

// ---------------------------------------------------------------------------
// Task 2: Analytic 3D CSG/SDF Shape (rounded box U sphere \ torus \ bore hole)
// ---------------------------------------------------------------------------

#[inline]
fn sd_sphere(px: f32, py: f32, pz: f32, r: f32) -> f32 {
    (px * px + py * py + pz * pz).sqrt() - r
}

#[inline]
fn sd_round_box(px: f32, py: f32, pz: f32, bx: f32, by: f32, bz: f32, r: f32) -> f32 {
    let qx = px.abs() - bx;
    let qy = py.abs() - by;
    let qz = pz.abs() - bz;
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    let oz = qz.max(0.0);
    let outside = (ox * ox + oy * oy + oz * oz).sqrt();
    let inside = qx.max(qy.max(qz)).min(0.0);
    outside + inside - r
}

#[inline]
fn sd_torus(px: f32, py: f32, pz: f32, major_r: f32, minor_r: f32) -> f32 {
    let qx = (px * px + pz * pz).sqrt() - major_r;
    (qx * qx + py * py).sqrt() - minor_r
}

/// Exact analytic 3D CSG SDF on normalized `[0, 1]^3` (mapped to `[-1, 1]^3`).
#[inline]
fn eval_sdf_3d(x: f32, y: f32, z: f32) -> f32 {
    let px = x * 2.0 - 1.0;
    let py = y * 2.0 - 1.0;
    let pz = z * 2.0 - 1.0;

    // Union: rounded box + upper dome sphere.
    let d_box = sd_round_box(px, py + 0.08, pz, 0.44, 0.36, 0.44, 0.06);
    let d_sphere = sd_sphere(px, py - 0.28, pz, 0.34);
    let d_union = d_box.min(d_sphere);

    // CSG subtraction: horizontal torus groove around the waist + diagonal bore hole.
    let d_torus = sd_torus(px, py + 0.04, pz, 0.42, 0.14);
    let d_hole = sd_sphere(px - 0.20, py - 0.14, pz - 0.20, 0.18);
    d_union.max(-d_torus).max(-d_hole)
}

// ---------------------------------------------------------------------------
// CPU throughput & zero-alloc benchmarking helpers
// ---------------------------------------------------------------------------

struct BenchRow {
    batch: usize,
    us: f64,
    mpts_per_s: f64,
}

fn bench_hashgrid_encoder_only_cpu(grid: &CpuHashGrid, batches: &[usize]) -> Vec<BenchRow> {
    let dims = grid.config().dims;
    let enc_dim = grid.output_dim();
    let max_b = batches.iter().copied().max().unwrap_or(1);

    let mut rng = SplitMix64::new(0x46D0_BEEF);
    let coords: Vec<f32> = (0..max_b * dims).map(|_| rng.next_f32()).collect();
    let mut enc_buf = vec![0.0f32; max_b * enc_dim];

    let mut rows = Vec::with_capacity(batches.len());
    for &b in batches {
        let c_sl = &coords[..b * dims];
        let e_sl = &mut enc_buf[..b * enc_dim];

        let warmup_iters: usize = match b {
            1 => 20_000,
            64 => 1_000,
            _ => 10,
        };
        for _ in 0..warmup_iters {
            grid.encode_into(c_sl, b, e_sl).expect("encode");
        }

        let iters: usize = match b {
            1 => 200_000,
            64 => 20_000,
            4096 => 400,
            16384 => 120,
            _ => 40,
        };
        let t0 = Instant::now();
        let mut sink = 0.0f32;
        for _ in 0..iters {
            grid.encode_into(black_box(c_sl), b, e_sl).expect("encode");
            sink += black_box(e_sl[0]);
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        assert!(sink.is_finite());
        let us = (elapsed_s * 1e6) / iters as f64;
        let mpts_per_s = (b as f64 * iters as f64) / (elapsed_s * 1e6);
        rows.push(BenchRow {
            batch: b,
            us,
            mpts_per_s,
        });
    }
    rows
}

fn bench_fourier_encoder_only_cpu(
    dims: usize,
    num_freqs: usize,
    batches: &[usize],
) -> Vec<BenchRow> {
    let enc_dim = dims * num_freqs * 2;
    let max_b = batches.iter().copied().max().unwrap_or(1);

    let mut rng = SplitMix64::new(0x46D0_BEEF);
    let coords: Vec<f32> = (0..max_b * dims).map(|_| rng.next_f32()).collect();
    let mut enc_buf = vec![0.0f32; max_b * enc_dim];

    let mut rows = Vec::with_capacity(batches.len());
    for &b in batches {
        let c_sl = &coords[..b * dims];
        let e_sl = &mut enc_buf[..b * enc_dim];

        let warmup_iters: usize = match b {
            1 => 10_000,
            64 => 500,
            _ => 8,
        };
        for _ in 0..warmup_iters {
            encode_fourier_into(c_sl, b, dims, num_freqs, e_sl).expect("fourier");
        }

        let iters: usize = match b {
            1 => 100_000,
            64 => 8_000,
            4096 => 160,
            16384 => 40,
            _ => 15,
        };
        let t0 = Instant::now();
        let mut sink = 0.0f32;
        for _ in 0..iters {
            encode_fourier_into(black_box(c_sl), b, dims, num_freqs, e_sl).expect("fourier");
            sink += black_box(e_sl[0]);
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        assert!(sink.is_finite());
        let us = (elapsed_s * 1e6) / iters as f64;
        let mpts_per_s = (b as f64 * iters as f64) / (elapsed_s * 1e6);
        rows.push(BenchRow {
            batch: b,
            us,
            mpts_per_s,
        });
    }
    rows
}

fn bench_hashgrid_mlp_cpu(
    grid: &CpuHashGrid,
    mlp: &CpuDenseNet,
    batches: &[usize],
) -> Vec<BenchRow> {
    let dims = grid.config().dims;
    let enc_dim = grid.output_dim();
    let out_dim = mlp.config().output_dim;
    let max_b = batches.iter().copied().max().unwrap_or(1);

    let mut rng = SplitMix64::new(0x46D0_BEEF);
    let coords: Vec<f32> = (0..max_b * dims).map(|_| rng.next_f32()).collect();
    let mut enc_buf = vec![0.0f32; max_b * enc_dim];
    let mut out_buf = vec![0.0f32; max_b * out_dim];
    let mut mlp_sc = mlp.scratch(max_b);

    let mut rows = Vec::with_capacity(batches.len());
    for &b in batches {
        let c_sl = &coords[..b * dims];
        let e_sl = &mut enc_buf[..b * enc_dim];
        let o_sl = &mut out_buf[..b * out_dim];

        // Warmup (longer for small batches so CPU boost clocks stabilize).
        let warmup_iters: usize = match b {
            1 => 20_000,
            64 => 1_000,
            _ => 10,
        };
        for _ in 0..warmup_iters {
            grid.encode_into(c_sl, b, e_sl).expect("encode");
            mlp.forward_into(e_sl, None, b, &mut mlp_sc, o_sl)
                .expect("mlp");
        }

        let iters: usize = match b {
            1 => 200_000,
            64 => 20_000,
            4096 => 400,
            16384 => 120,
            _ => 40,
        };
        let t0 = Instant::now();
        let mut sink = 0.0f32;
        for _ in 0..iters {
            grid.encode_into(black_box(c_sl), b, e_sl).expect("encode");
            mlp.forward_into(black_box(e_sl), None, b, &mut mlp_sc, o_sl)
                .expect("mlp");
            sink += black_box(o_sl[0]);
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        assert!(sink.is_finite());
        let us = (elapsed_s * 1e6) / iters as f64;
        let mpts_per_s = (b as f64 * iters as f64) / (elapsed_s * 1e6);
        rows.push(BenchRow {
            batch: b,
            us,
            mpts_per_s,
        });
    }
    rows
}

fn bench_fourier_mlp_cpu(
    dims: usize,
    num_freqs: usize,
    mlp: &CpuDenseNet,
    batches: &[usize],
) -> Vec<BenchRow> {
    let enc_dim = dims * num_freqs * 2;
    let out_dim = mlp.config().output_dim;
    let max_b = batches.iter().copied().max().unwrap_or(1);

    let mut rng = SplitMix64::new(0x46D0_BEEF);
    let coords: Vec<f32> = (0..max_b * dims).map(|_| rng.next_f32()).collect();
    let mut enc_buf = vec![0.0f32; max_b * enc_dim];
    let mut out_buf = vec![0.0f32; max_b * out_dim];
    let mut mlp_sc = mlp.scratch(max_b);

    let mut rows = Vec::with_capacity(batches.len());
    for &b in batches {
        let c_sl = &coords[..b * dims];
        let e_sl = &mut enc_buf[..b * enc_dim];
        let o_sl = &mut out_buf[..b * out_dim];

        let warmup_iters: usize = match b {
            1 => 10_000,
            64 => 500,
            _ => 8,
        };
        for _ in 0..warmup_iters {
            encode_fourier_into(c_sl, b, dims, num_freqs, e_sl).expect("fourier");
            mlp.forward_into(e_sl, None, b, &mut mlp_sc, o_sl)
                .expect("mlp");
        }

        let iters: usize = match b {
            1 => 100_000,
            64 => 8_000,
            4096 => 160,
            16384 => 40,
            _ => 15,
        };
        let t0 = Instant::now();
        let mut sink = 0.0f32;
        for _ in 0..iters {
            encode_fourier_into(black_box(c_sl), b, dims, num_freqs, e_sl).expect("fourier");
            mlp.forward_into(black_box(e_sl), None, b, &mut mlp_sc, o_sl)
                .expect("mlp");
            sink += black_box(o_sl[0]);
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        assert!(sink.is_finite());
        let us = (elapsed_s * 1e6) / iters as f64;
        let mpts_per_s = (b as f64 * iters as f64) / (elapsed_s * 1e6);
        rows.push(BenchRow {
            batch: b,
            us,
            mpts_per_s,
        });
    }
    rows
}

fn verify_zero_alloc_cpu(grid: &CpuHashGrid, mlp: &CpuDenseNet, b: usize) -> (usize, usize) {
    let dims = grid.config().dims;
    let enc_dim = grid.output_dim();
    let out_dim = mlp.config().output_dim;
    let mut rng = SplitMix64::new(46_001);
    let coords: Vec<f32> = (0..b * dims).map(|_| rng.next_f32()).collect();
    let mut enc_buf = vec![0.0f32; b * enc_dim];
    let mut out_buf = vec![0.0f32; b * out_dim];
    let mut mlp_sc = mlp.scratch(b);

    // Warmup once.
    grid.encode_into(&coords, b, &mut enc_buf).expect("warmup");
    mlp.forward_into(&enc_buf, None, b, &mut mlp_sc, &mut out_buf)
        .expect("warmup");

    TRACK.with(|c| c.set(Some((0, 0))));
    let mut sink = 0.0f32;
    for _ in 0..16 {
        grid.encode_into(black_box(&coords), b, &mut enc_buf)
            .expect("encode");
        mlp.forward_into(black_box(&enc_buf), None, b, &mut mlp_sc, &mut out_buf)
            .expect("mlp");
        sink += black_box(out_buf[0]) + black_box(out_buf[out_buf.len() - 1]);
    }
    let res = TRACK.with(|c| c.replace(None).unwrap());
    assert!(sink.is_finite());
    res
}

fn print_throughput_table(
    title: &str,
    hg_enc: &[BenchRow],
    hg: &[BenchRow],
    f_enc: &[BenchRow],
    f64_m: &[BenchRow],
    f128_m: &[BenchRow],
) {
    println!("\n=== {title} (CPU Throughput, FP32, single-thread: End-to-End & Encoder-Only) ===");
    println!(
        "{:<8} | {:>10} {:>12} {:>9} | {:>10} {:>11} {:>9} | {:>11} {:>9} | {:>8} {:>8}",
        "Batch",
        "HG-Enc us",
        "HG+MLP32 us",
        "Mpts/s",
        "F-Enc us",
        "F-MLP64 us",
        "Mpts/s",
        "F-MLP128 us",
        "Mpts/s",
        "vs F64",
        "vs F128"
    );
    for ((((he, a), fe), b), c) in hg_enc
        .iter()
        .zip(hg.iter())
        .zip(f_enc.iter())
        .zip(f64_m.iter())
        .zip(f128_m.iter())
    {
        println!(
            "{:<8} | {:>10.2} {:>12.2} {:>9.2} | {:>10.2} {:>11.2} {:>9.2} | {:>11.2} {:>9.2} | {:>7.2}x {:>7.2}x",
            a.batch,
            he.us,
            a.us,
            a.mpts_per_s,
            fe.us,
            b.us,
            b.mpts_per_s,
            c.us,
            c.mpts_per_s,
            b.us / a.us,
            c.us / a.us,
        );
    }
}

// ---------------------------------------------------------------------------
// Burn NdArray Training & Held-Out A/B Evaluation
// ---------------------------------------------------------------------------

#[cfg(feature = "burn-ndarray")]
mod burn_ab {
    use super::*;
    use burn_autodiff::Autodiff;
    use burn_core::tensor::{Tensor, TensorData};
    use burn_ndarray::{NdArray, NdArrayDevice};
    use cortex_nn::{DenseMlp, V4FusedAdamWConfig};

    use crate::burn_grid::{HashGridBurn, HashGridMlpBurn, encode_fourier_burn};

    type B = Autodiff<NdArray<f32>>;

    struct Dataset {
        train_x: Vec<f32>,
        train_y: Vec<f32>,
        test_x: Vec<f32>,
        test_y: Vec<f32>,
        dims: usize,
        out_dim: usize,
    }

    fn make_task1_dataset(n_train: usize, n_test: usize) -> Dataset {
        let mut rng = SplitMix64::new(46_101);
        let mut train_x = Vec::with_capacity(n_train * 2);
        let mut train_y = Vec::with_capacity(n_train * 3);
        for _ in 0..n_train {
            let x = rng.next_f32();
            let y = rng.next_f32();
            train_x.push(x);
            train_x.push(y);
            train_y.extend_from_slice(&eval_material_2d(x, y));
        }
        let mut rng_t = SplitMix64::new(46_102);
        let mut test_x = Vec::with_capacity(n_test * 2);
        let mut test_y = Vec::with_capacity(n_test * 3);
        for _ in 0..n_test {
            let x = rng_t.next_f32();
            let y = rng_t.next_f32();
            test_x.push(x);
            test_x.push(y);
            test_y.extend_from_slice(&eval_material_2d(x, y));
        }
        Dataset {
            train_x,
            train_y,
            test_x,
            test_y,
            dims: 2,
            out_dim: 3,
        }
    }

    fn make_task2_dataset(n_train: usize, n_test: usize) -> Dataset {
        let mut rng = SplitMix64::new(46_201);
        let mut train_x = Vec::with_capacity(n_train * 3);
        let mut train_y = Vec::with_capacity(n_train);
        // 50% uniform + 50% near-surface stratified samples for sharp SDF supervision.
        let half = n_train / 2;
        for _ in 0..half {
            let (x, y, z) = (rng.next_f32(), rng.next_f32(), rng.next_f32());
            train_x.extend_from_slice(&[x, y, z]);
            train_y.push(eval_sdf_3d(x, y, z));
        }
        let mut collected = 0usize;
        while collected < (n_train - half) {
            let (x, y, z) = (rng.next_f32(), rng.next_f32(), rng.next_f32());
            let d = eval_sdf_3d(x, y, z);
            if d.abs() < 0.14 {
                train_x.extend_from_slice(&[x, y, z]);
                train_y.push(d);
                collected += 1;
            }
        }
        // Pure uniform held-out test set (independent seed).
        let mut rng_t = SplitMix64::new(46_202);
        let mut test_x = Vec::with_capacity(n_test * 3);
        let mut test_y = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let (x, y, z) = (rng_t.next_f32(), rng_t.next_f32(), rng_t.next_f32());
            test_x.extend_from_slice(&[x, y, z]);
            test_y.push(eval_sdf_3d(x, y, z));
        }
        Dataset {
            train_x,
            train_y,
            test_x,
            test_y,
            dims: 3,
            out_dim: 1,
        }
    }

    fn sample_batch(
        ds: &Dataset,
        step: usize,
        batch_size: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>) {
        let n_train = ds.train_y.len() / ds.out_dim;
        let mut rng = SplitMix64::new(seed ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut bx = Vec::with_capacity(batch_size * ds.dims);
        let mut by = Vec::with_capacity(batch_size * ds.out_dim);
        for _ in 0..batch_size {
            let idx = (rng.next_u64() as usize) % n_train;
            bx.extend_from_slice(&ds.train_x[idx * ds.dims..(idx + 1) * ds.dims]);
            by.extend_from_slice(&ds.train_y[idx * ds.out_dim..(idx + 1) * ds.out_dim]);
        }
        (bx, by)
    }

    fn cosine_lr(step: usize, total_steps: usize, lr_max: f64, lr_min: f64) -> f64 {
        let t = (step as f64) / (total_steps.max(1) as f64);
        lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (core::f64::consts::PI * t).cos())
    }

    fn make_dense_mlp_seeded(cfg: &DenseConfig, seed: u64, device: &NdArrayDevice) -> DenseMlp<B> {
        let cpu = CpuDenseNet::deterministic_init(*cfg, DenseQuantMode::Fp32, seed)
            .expect("init CpuDenseNet");
        let m = DenseMlp::<B>::new(cfg, device);
        m.load_from_cpu_dense(&cpu, device).expect("load seeded")
    }

    struct EvalMetrics {
        l1: f64,
        rmse: f64,
        near_l1: f64,
        iou: f64,
        sign_acc: f64,
    }

    impl EvalMetrics {
        fn is_valid(&self, is_sdf: bool) -> bool {
            let base_ok = self.l1.is_finite()
                && self.l1 >= 0.0
                && self.rmse.is_finite()
                && self.rmse >= 0.0;
            if !is_sdf {
                base_ok
            } else {
                base_ok
                    && self.near_l1.is_finite()
                    && self.near_l1 >= 0.0
                    && self.iou.is_finite()
                    && (0.0..=1.0).contains(&self.iou)
                    && self.sign_acc.is_finite()
                    && (0.0..=1.0).contains(&self.sign_acc)
            }
        }
    }

    fn compute_metrics(
        preds: &[f32],
        targets: &[f32],
        is_sdf: bool,
    ) -> Result<EvalMetrics, String> {
        if preds.len() != targets.len() {
            return Err(format!(
                "prediction/target length mismatch: {} vs {}",
                preds.len(),
                targets.len()
            ));
        }
        if preds.is_empty() {
            return Err("cannot compute metrics on empty predictions".into());
        }
        let n = preds.len() as f64;
        let mut abs_sum = 0.0f64;
        let mut sq_sum = 0.0f64;
        let mut near_sum = 0.0f64;
        let mut near_cnt = 0usize;
        let mut inter = 0usize;
        let mut union = 0usize;
        let mut sign_ok = 0usize;

        for (idx, (&p, &t)) in preds.iter().zip(targets.iter()).enumerate() {
            if !p.is_finite() || !t.is_finite() {
                return Err(format!(
                    "non-finite prediction/target at index {idx}: pred={p}, target={t}"
                ));
            }
            let err = (p - t) as f64;
            abs_sum += err.abs();
            sq_sum += err * err;
            if is_sdf {
                if t.abs() < 0.05 {
                    near_sum += err.abs();
                    near_cnt += 1;
                }
                let p_in = p < 0.0;
                let t_in = t < 0.0;
                if p_in && t_in {
                    inter += 1;
                }
                if p_in || t_in {
                    union += 1;
                }
                if p_in == t_in {
                    sign_ok += 1;
                }
            }
        }
        let m = EvalMetrics {
            l1: abs_sum / n,
            rmse: (sq_sum / n).sqrt(),
            near_l1: if near_cnt > 0 {
                near_sum / near_cnt as f64
            } else {
                0.0
            },
            iou: if union > 0 {
                inter as f64 / union as f64
            } else {
                0.0
            },
            sign_acc: if is_sdf { sign_ok as f64 / n } else { 0.0 },
        };
        if !m.is_valid(is_sdf) {
            return Err("computed metrics are non-finite or out of range".into());
        }
        Ok(m)
    }

    struct GoVerdict {
        speedup: f64,
        l1_red_pct: f64,
        rmse_red_pct: f64,
        passed_throughput: bool,
        passed_quality: bool,
    }

    /// Validates all GO preconditions before accepting either throughput or quality branch:
    /// finite metrics & timings, matched/smaller logical + resident byte budgets, and explicit
    /// quality/latency regression bounds so NaN quality or broken models can never pass via
    /// the throughput branch.
    #[allow(clippy::too_many_arguments)]
    fn evaluate_go_verdict(
        label: &str,
        is_sdf: bool,
        hg_m: &EvalMetrics,
        base_m: &EvalMetrics,
        hg_us: f64,
        base_us: f64,
        hg_logical_bytes: usize,
        base_logical_bytes: usize,
        hg_resident_bytes: usize,
        base_resident_bytes: usize,
    ) -> Result<GoVerdict, String> {
        if !hg_m.is_valid(is_sdf) || !base_m.is_valid(is_sdf) {
            return Err(format!("{label}: non-finite or invalid metrics"));
        }
        if base_m.l1 <= 0.0 || base_m.rmse <= 0.0 {
            return Err(format!(
                "{label}: baseline errors must be > 0 (l1={}, rmse={})",
                base_m.l1, base_m.rmse
            ));
        }
        if !hg_us.is_finite() || !base_us.is_finite() || hg_us <= 0.0 || base_us <= 0.0 {
            return Err(format!(
                "{label}: non-finite or non-positive timings (hg={hg_us}, base={base_us})"
            ));
        }
        if hg_logical_bytes > base_logical_bytes {
            return Err(format!(
                "{label}: logical FP32 byte budget exceeded ({hg_logical_bytes} > {base_logical_bytes})"
            ));
        }
        if hg_resident_bytes > base_resident_bytes {
            return Err(format!(
                "{label}: resident packed byte budget exceeded ({hg_resident_bytes} > {base_resident_bytes})"
            ));
        }

        let speedup = base_us / hg_us;
        let l1_red_pct = (1.0 - hg_m.l1 / base_m.l1) * 100.0;
        let rmse_red_pct = (1.0 - hg_m.rmse / base_m.rmse) * 100.0;
        if !speedup.is_finite() || !l1_red_pct.is_finite() || !rmse_red_pct.is_finite() {
            return Err(format!("{label}: non-finite speedup/reduction ratio"));
        }

        // Throughput branch still requires bounded quality (no >5% L1/RMSE regression; no >2pp IoU drop).
        let quality_non_regressing = hg_m.l1 <= base_m.l1 * 1.05
            && hg_m.rmse <= base_m.rmse * 1.05
            && (!is_sdf || hg_m.iou >= base_m.iou - 0.02);
        let passed_throughput = speedup >= 1.5 && quality_non_regressing;
        // Quality branch still requires non-regressing RMSE and non-catastrophic latency (>=0.5x).
        let passed_quality = l1_red_pct >= 25.0 && hg_m.rmse <= base_m.rmse && speedup >= 0.5;

        if !(passed_throughput || passed_quality) {
            return Err(format!(
                "{label}: NO-GO (speedup={speedup:.2}x, L1_red={l1_red_pct:+.1}%, RMSE_red={rmse_red_pct:+.1}%, quality_non_regressing={quality_non_regressing})"
            ));
        }
        Ok(GoVerdict {
            speedup,
            l1_red_pct,
            rmse_red_pct,
            passed_throughput,
            passed_quality,
        })
    }

    fn train_hashgrid_mlp(
        ds: &Dataset,
        grid_cfg: HashGridConfig,
        mlp_width: usize,
        mlp_blocks: usize,
        steps: usize,
        batch_size: usize,
        seed: u64,
    ) -> (CpuHashGrid, CpuDenseNet, f64) {
        let device = NdArrayDevice::Cpu;
        let grid = HashGridBurn::<B>::new_seeded(grid_cfg, seed, 1e-3, &device).expect("grid init");
        let mlp_cfg = DenseConfig {
            arch: DenseArch::MlpGelu,
            input_dim: grid_cfg.output_dim(),
            hidden_dim: mlp_width,
            output_dim: ds.out_dim,
            cond_dim: 0,
            blocks: mlp_blocks,
            schema_hash: DenseConfig::compute_schema_hash("wave46d_hg_mlp", 1),
        };
        let mlp = make_dense_mlp_seeded(&mlp_cfg, seed ^ 0x55AA, &device);
        let mut model = HashGridMlpBurn { grid, mlp };

        let mut opt = V4FusedAdamWConfig::new()
            .with_weight_decay(1e-5)
            .with_max_grad_norm(Some(1.0))
            .init::<B>();

        let t0 = Instant::now();
        for step in 0..steps {
            let (bx, by) = sample_batch(ds, step, batch_size, seed ^ 0xBADC_0FFE);
            let x_t =
                Tensor::<B, 2>::from_data(TensorData::new(bx, [batch_size, ds.dims]), &device);
            let y_t =
                Tensor::<B, 2>::from_data(TensorData::new(by, [batch_size, ds.out_dim]), &device);
            let pred = model.forward(x_t);
            let diff = pred - y_t;
            // Smooth L1 / Huber-like + L2 blend for fast stable convergence on both sharp & smooth targets.
            let loss = (diff.clone() * diff).mean();
            let grads = loss.backward();
            let lr = cosine_lr(step, steps, 6e-3, 4e-4);
            model = opt.step(lr, model, grads);
        }
        let train_s = t0.elapsed().as_secs_f64();
        let cpu_grid = model.grid.to_cpu().expect("to_cpu");
        let cpu_mlp = model
            .mlp
            .export_cpu_dense(DenseQuantMode::Fp32)
            .expect("export_cpu_dense");
        (cpu_grid, cpu_mlp, train_s)
    }

    fn train_fourier_mlp(
        ds: &Dataset,
        num_freqs: usize,
        mlp_width: usize,
        mlp_blocks: usize,
        steps: usize,
        batch_size: usize,
        seed: u64,
    ) -> (CpuDenseNet, f64) {
        let device = NdArrayDevice::Cpu;
        let mlp_cfg = DenseConfig {
            arch: DenseArch::MlpGelu,
            input_dim: ds.dims * num_freqs * 2,
            hidden_dim: mlp_width,
            output_dim: ds.out_dim,
            cond_dim: 0,
            blocks: mlp_blocks,
            schema_hash: DenseConfig::compute_schema_hash("wave46d_fourier_mlp", 1),
        };
        let mut model = make_dense_mlp_seeded(&mlp_cfg, seed ^ 0x55AA, &device);
        let mut opt = V4FusedAdamWConfig::new()
            .with_weight_decay(1e-5)
            .with_max_grad_norm(Some(1.0))
            .init::<B>();

        let t0 = Instant::now();
        for step in 0..steps {
            let (bx, by) = sample_batch(ds, step, batch_size, seed ^ 0xBADC_0FFE);
            let x_t =
                Tensor::<B, 2>::from_data(TensorData::new(bx, [batch_size, ds.dims]), &device);
            let y_t =
                Tensor::<B, 2>::from_data(TensorData::new(by, [batch_size, ds.out_dim]), &device);
            let enc = encode_fourier_burn(x_t, num_freqs);
            let pred = model.forward(enc);
            let diff = pred - y_t;
            let loss = (diff.clone() * diff).mean();
            let grads = loss.backward();
            let lr = cosine_lr(step, steps, 6e-3, 4e-4);
            model = opt.step(lr, model, grads);
        }
        let train_s = t0.elapsed().as_secs_f64();
        let cpu_mlp = model
            .export_cpu_dense(DenseQuantMode::Fp32)
            .expect("export_cpu_dense");
        (cpu_mlp, train_s)
    }

    fn eval_hashgrid_cpu(
        ds: &Dataset,
        grid: &CpuHashGrid,
        mlp: &CpuDenseNet,
        is_sdf: bool,
    ) -> Result<EvalMetrics, String> {
        let n_test = ds.test_y.len() / ds.out_dim;
        let mut enc = vec![0.0f32; n_test * grid.output_dim()];
        let mut out = vec![0.0f32; n_test * ds.out_dim];
        let mut sc = mlp.scratch(n_test);
        grid.encode_into(&ds.test_x, n_test, &mut enc)?;
        mlp.forward_into(&enc, None, n_test, &mut sc, &mut out)?;
        compute_metrics(&out, &ds.test_y, is_sdf)
    }

    fn eval_fourier_cpu(
        ds: &Dataset,
        num_freqs: usize,
        mlp: &CpuDenseNet,
        is_sdf: bool,
    ) -> Result<EvalMetrics, String> {
        let n_test = ds.test_y.len() / ds.out_dim;
        let mut enc = vec![0.0f32; n_test * ds.dims * num_freqs * 2];
        let mut out = vec![0.0f32; n_test * ds.out_dim];
        let mut sc = mlp.scratch(n_test);
        encode_fourier_into(&ds.test_x, n_test, ds.dims, num_freqs, &mut enc)?;
        mlp.forward_into(&enc, None, n_test, &mut sc, &mut out)?;
        compute_metrics(&out, &ds.test_y, is_sdf)
    }

    pub fn run_full_ab() -> Result<(), String> {
        let batches = [1usize, 64, 4096, 16384, 65536];
        let num_freqs = 8usize;
        let steps = 600usize;
        let batch_size = 512usize;

        println!("=== Wave 46D: Clean-Room HashGrid + Tiny MLP vs Equal-Byte Fourier MLP ===");
        println!(
            "Training backend: burn-ndarray (CPU) | Optimizer: V4FusedAdamW (wd=1e-5, clip=1.0), steps={steps}, batch={batch_size}"
        );
        println!(
            "Note: GPU burn-cubecl select_assign backward currently scales serially per feature on large batches."
        );

        // -------------------------------------------------------------------
        // Task 1: 2D Procedural Surface / Material Field
        // -------------------------------------------------------------------
        let ds1 = make_task1_dataset(32_768, 8_192);
        let grid1_cfg = HashGridConfig {
            dims: 2,
            levels: 8,
            features: 2,
            base_resolution: 6,
            growth: 1.55,      // R_0=6 .. R_7=128 matched to 32K training Nyquist scale
            log2_capacity: 12, // T=4096 -> 105.9 KiB table + 6.8 KiB logical MLP = 112.7 KiB (< F128 150.5 KiB)
            smoothstep: false,
        };
        let (hg1_grid, hg1_mlp, hg1_t) =
            train_hashgrid_mlp(&ds1, grid1_cfg, 32, 2, steps, batch_size, 46_010);
        let (f64_1_mlp, f64_1_t) =
            train_fourier_mlp(&ds1, num_freqs, 64, 3, steps, batch_size, 46_010);
        let (f128_1_mlp, f128_1_t) =
            train_fourier_mlp(&ds1, num_freqs, 128, 3, steps, batch_size, 46_010);

        let m_hg1 = eval_hashgrid_cpu(&ds1, &hg1_grid, &hg1_mlp, false)?;
        let m_f64_1 = eval_fourier_cpu(&ds1, num_freqs, &f64_1_mlp, false)?;
        let m_f128_1 = eval_fourier_cpu(&ds1, num_freqs, &f128_1_mlp, false)?;

        let hg1_logical = hg1_grid.table_bytes() + hg1_mlp.config().param_count() * 4;
        let hg1_resident = hg1_grid.table_bytes() + hg1_mlp.ram_bytes();
        let f64_1_logical = f64_1_mlp.config().param_count() * 4;
        let f64_1_resident = f64_1_mlp.ram_bytes();
        let f128_1_logical = f128_1_mlp.config().param_count() * 4;
        let f128_1_resident = f128_1_mlp.ram_bytes();

        println!("\n--- Task 1: 2D Procedural Material Field (3 channels, 8192 held-out) ---");
        println!(
            "{:<22} | {:>10} | {:>10} | {:>8} | {:>8} | {:>8}",
            "Model", "Logical B", "Resident B", "L1", "RMSE", "Train(s)"
        );
        println!(
            "{:<22} | {:>10} | {:>10} | {:>8.5} | {:>8.5} | {:>8.2}",
            "HashGrid(T=4K)+MLP32", hg1_logical, hg1_resident, m_hg1.l1, m_hg1.rmse, hg1_t
        );
        println!(
            "{:<22} | {:>10} | {:>10} | {:>8.5} | {:>8.5} | {:>8.2}",
            "Fourier(8f)+MLP64x3", f64_1_logical, f64_1_resident, m_f64_1.l1, m_f64_1.rmse, f64_1_t
        );
        println!(
            "{:<22} | {:>10} | {:>10} | {:>8.5} | {:>8.5} | {:>8.2}",
            "Fourier(8f)+MLP128x3",
            f128_1_logical,
            f128_1_resident,
            m_f128_1.l1,
            m_f128_1.rmse,
            f128_1_t
        );
        let l1_red_1 = (1.0 - m_hg1.l1 / m_f128_1.l1) * 100.0;
        let rmse_red_1 = (1.0 - m_hg1.rmse / m_f128_1.rmse) * 100.0;
        println!(
            "Task 1 vs Equal/Larger-Byte Fourier-128: L1 reduction = {l1_red_1:+.1}%, RMSE reduction = {rmse_red_1:+.1}%"
        );

        let b1_hg_enc = bench_hashgrid_encoder_only_cpu(&hg1_grid, &batches);
        let b1_hg = bench_hashgrid_mlp_cpu(&hg1_grid, &hg1_mlp, &batches);
        let b1_f_enc = bench_fourier_encoder_only_cpu(2, num_freqs, &batches);
        let b1_f64 = bench_fourier_mlp_cpu(2, num_freqs, &f64_1_mlp, &batches);
        let b1_f128 = bench_fourier_mlp_cpu(2, num_freqs, &f128_1_mlp, &batches);
        print_throughput_table(
            "Task 1 (2D Material)",
            &b1_hg_enc,
            &b1_hg,
            &b1_f_enc,
            &b1_f64,
            &b1_f128,
        );

        // -------------------------------------------------------------------
        // Task 2: Analytic 3D CSG/SDF Shape (box U sphere \ torus \ hole)
        // -------------------------------------------------------------------
        let ds2 = make_task2_dataset(32_768, 8_192);
        let grid2_cfg = HashGridConfig {
            dims: 3,
            levels: 8,
            features: 2,
            base_resolution: 4,
            growth: 1.5,       // R_0=4 .. R_7=68 matched to 32K 3D SDF Nyquist scale
            log2_capacity: 11, // T=2048 -> 93.7 KiB table + 6.5 KiB logical MLP = 100.2 KiB (< 128 KiB & < F128 157.7 KiB)
            smoothstep: true,  // C^1 smoothstep for smooth SDF gradients/normals
        };
        let (hg2_grid, hg2_mlp, hg2_t) =
            train_hashgrid_mlp(&ds2, grid2_cfg, 32, 2, steps, batch_size, 46_020);
        let (f64_2_mlp, f64_2_t) =
            train_fourier_mlp(&ds2, num_freqs, 64, 3, steps, batch_size, 46_020);
        let (f128_2_mlp, f128_2_t) =
            train_fourier_mlp(&ds2, num_freqs, 128, 3, steps, batch_size, 46_020);

        let m_hg2 = eval_hashgrid_cpu(&ds2, &hg2_grid, &hg2_mlp, true)?;
        let m_f64_2 = eval_fourier_cpu(&ds2, num_freqs, &f64_2_mlp, true)?;
        let m_f128_2 = eval_fourier_cpu(&ds2, num_freqs, &f128_2_mlp, true)?;

        let hg2_logical = hg2_grid.table_bytes() + hg2_mlp.config().param_count() * 4;
        let hg2_resident = hg2_grid.table_bytes() + hg2_mlp.ram_bytes();
        let f64_2_logical = f64_2_mlp.config().param_count() * 4;
        let f64_2_resident = f64_2_mlp.ram_bytes();
        let f128_2_logical = f128_2_mlp.config().param_count() * 4;
        let f128_2_resident = f128_2_mlp.ram_bytes();

        println!("\n--- Task 2: 3D CSG/SDF Shape (box U sphere \\ torus \\ hole, 8192 held-out) ---");
        println!(
            "{:<22} | {:>10} | {:>10} | {:>8} | {:>8} | {:>8} | {:>7} | {:>7} | {:>8}",
            "Model", "Logical B", "Resident B", "L1", "RMSE", "NearL1", "IoU", "SignAcc", "Train(s)"
        );
        println!(
            "{:<22} | {:>10} | {:>10} | {:>8.5} | {:>8.5} | {:>8.5} | {:>6.2}% | {:>6.2}% | {:>8.2}",
            "HashGrid(T=2K)+MLP32",
            hg2_logical,
            hg2_resident,
            m_hg2.l1,
            m_hg2.rmse,
            m_hg2.near_l1,
            m_hg2.iou * 100.0,
            m_hg2.sign_acc * 100.0,
            hg2_t
        );
        println!(
            "{:<22} | {:>10} | {:>10} | {:>8.5} | {:>8.5} | {:>8.5} | {:>6.2}% | {:>6.2}% | {:>8.2}",
            "Fourier(8f)+MLP64x3",
            f64_2_logical,
            f64_2_resident,
            m_f64_2.l1,
            m_f64_2.rmse,
            m_f64_2.near_l1,
            m_f64_2.iou * 100.0,
            m_f64_2.sign_acc * 100.0,
            f64_2_t
        );
        println!(
            "{:<22} | {:>10} | {:>10} | {:>8.5} | {:>8.5} | {:>8.5} | {:>6.2}% | {:>6.2}% | {:>8.2}",
            "Fourier(8f)+MLP128x3",
            f128_2_logical,
            f128_2_resident,
            m_f128_2.l1,
            m_f128_2.rmse,
            m_f128_2.near_l1,
            m_f128_2.iou * 100.0,
            m_f128_2.sign_acc * 100.0,
            f128_2_t
        );
        let l1_red_2 = (1.0 - m_hg2.l1 / m_f128_2.l1) * 100.0;
        let rmse_red_2 = (1.0 - m_hg2.rmse / m_f128_2.rmse) * 100.0;
        println!(
            "Task 2 vs Equal/Larger-Byte Fourier-128: L1 reduction = {l1_red_2:+.1}%, RMSE reduction = {rmse_red_2:+.1}%"
        );

        let b2_hg_enc = bench_hashgrid_encoder_only_cpu(&hg2_grid, &batches);
        let b2_hg = bench_hashgrid_mlp_cpu(&hg2_grid, &hg2_mlp, &batches);
        let b2_f_enc = bench_fourier_encoder_only_cpu(3, num_freqs, &batches);
        let b2_f64 = bench_fourier_mlp_cpu(3, num_freqs, &f64_2_mlp, &batches);
        let b2_f128 = bench_fourier_mlp_cpu(3, num_freqs, &f128_2_mlp, &batches);
        print_throughput_table(
            "Task 2 (3D CSG/SDF)",
            &b2_hg_enc,
            &b2_hg,
            &b2_f_enc,
            &b2_f64,
            &b2_f128,
        );

        // Zero-alloc proof on warmed CPU pipelines.
        let z1 = verify_zero_alloc_cpu(&hg1_grid, &hg1_mlp, 64);
        let z2 = verify_zero_alloc_cpu(&hg2_grid, &hg2_mlp, 4096);
        println!(
            "\nZero-Alloc Proof (warmed CPU encode_into + CpuDenseNet): 2D B=64 -> {:?}, 3D B=4096 -> {:?}",
            z1, z2
        );
        assert_eq!(z1, (0, 0), "2D HashGrid+MLP must be zero-alloc");
        assert_eq!(z2, (0, 0), "3D HashGrid+MLP must be zero-alloc");

        // Default log2_cap=14 table footprint check.
        let def_bytes = HashGridConfig::default().table_bytes().expect("default");
        println!(
            "Default 3D HashGrid (L=8, F=2, R0=8, g=2, log2_cap=14): table = {} B ({:.3} MiB <= 1.0 MiB)",
            def_bytes,
            def_bytes as f64 / (1024.0 * 1024.0)
        );

        // Astra GO bar evaluation (strictly validated; non-zero exit if violated).
        println!(
            "\nAstra GO Bar (>=1.5x throughput w/ bounded quality OR >=25% lower L1 at matched/smaller logical+resident bytes):"
        );
        let v1 = evaluate_go_verdict(
            "Task 1 (2D)",
            false,
            &m_hg1,
            &m_f128_1,
            b1_hg[2].us,
            b1_f128[2].us,
            hg1_logical,
            f128_1_logical,
            hg1_resident,
            f128_1_resident,
        )?;
        println!(
            "  Task 1 (2D): speedup@B4096={:.2}x (pass={}), L1_red={:+.1}%, RMSE_red={:+.1}% (pass={}) -> GO",
            v1.speedup, v1.passed_throughput, v1.l1_red_pct, v1.rmse_red_pct, v1.passed_quality
        );
        let v2 = evaluate_go_verdict(
            "Task 2 (3D)",
            true,
            &m_hg2,
            &m_f128_2,
            b2_hg[2].us,
            b2_f128[2].us,
            hg2_logical,
            f128_2_logical,
            hg2_resident,
            f128_2_resident,
        )?;
        println!(
            "  Task 2 (3D): speedup@B4096={:.2}x (pass={}), L1_red={:+.1}%, RMSE_red={:+.1}% (pass={}) -> GO",
            v2.speedup, v2.passed_throughput, v2.l1_red_pct, v2.rmse_red_pct, v2.passed_quality
        );
        Ok(())
    }
}

fn main() -> Result<(), String> {
    #[cfg(feature = "burn-ndarray")]
    {
        burn_ab::run_full_ab()
    }

    #[cfg(not(feature = "burn-ndarray"))]
    {
        let batches = [1usize, 64, 4096, 16384, 65536];
        let grid_cfg = HashGridConfig {
            dims: 3,
            levels: 8,
            features: 2,
            base_resolution: 8,
            growth: 2.0,
            log2_capacity: 11,
            smoothstep: true,
        };
        let grid = CpuHashGrid::deterministic_init(grid_cfg, 46, 1e-3)?;
        let mlp_cfg = DenseConfig {
            arch: DenseArch::MlpGelu,
            input_dim: grid_cfg.output_dim(),
            hidden_dim: 32,
            output_dim: 1,
            cond_dim: 0,
            blocks: 2,
            schema_hash: DenseConfig::compute_schema_hash("wave46d_cpu_only", 1),
        };
        let mlp = CpuDenseNet::deterministic_init(mlp_cfg, DenseQuantMode::Fp32, 47)?;
        let f64_cfg = DenseConfig {
            input_dim: 48,
            hidden_dim: 64,
            blocks: 3,
            ..mlp_cfg
        };
        let f128_cfg = DenseConfig {
            input_dim: 48,
            hidden_dim: 128,
            blocks: 3,
            ..mlp_cfg
        };
        let f64_mlp = CpuDenseNet::deterministic_init(f64_cfg, DenseQuantMode::Fp32, 48)?;
        let f128_mlp = CpuDenseNet::deterministic_init(f128_cfg, DenseQuantMode::Fp32, 49)?;
        println!(
            "3D Footprints (logical FP32 / resident packed): HG+MLP32={}/{} B, F-MLP64={}/{} B, F-MLP128={}/{} B",
            grid.table_bytes() + mlp.config().param_count() * 4,
            grid.table_bytes() + mlp.ram_bytes(),
            f64_mlp.config().param_count() * 4,
            f64_mlp.ram_bytes(),
            f128_mlp.config().param_count() * 4,
            f128_mlp.ram_bytes(),
        );
        let b_hg_enc = bench_hashgrid_encoder_only_cpu(&grid, &batches);
        let b_hg = bench_hashgrid_mlp_cpu(&grid, &mlp, &batches);
        let b_f_enc = bench_fourier_encoder_only_cpu(3, 8, &batches);
        let b_f64 = bench_fourier_mlp_cpu(3, 8, &f64_mlp, &batches);
        let b_f128 = bench_fourier_mlp_cpu(3, 8, &f128_mlp, &batches);
        print_throughput_table(
            "3D CPU-only (pass --features burn-ndarray for full NdArray training A/B)",
            &b_hg_enc,
            &b_hg,
            &b_f_enc,
            &b_f64,
            &b_f128,
        );
        let z = verify_zero_alloc_cpu(&grid, &mlp, 64);
        assert_eq!(z, (0, 0));
        println!("Zero-alloc check (3D B=64): {:?}", z);
        // Reference analytic fields so default build exercises them cleanly.
        let _ = black_box(eval_material_2d(0.25, 0.75));
        let _ = black_box(eval_sdf_3d(0.5, 0.5, 0.5));
        Ok(())
    }
}
