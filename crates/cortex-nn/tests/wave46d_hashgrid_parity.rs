//! Wave 46D parity, edge-case, zero-alloc, and finite-difference gradient tests for
//! clean-room `HashGrid` (`CpuHashGrid` + `HashGridBurn<B>`).

#[allow(dead_code)]
#[path = "../examples/wave46_hashgrid/grid.rs"]
mod grid;

#[cfg(feature = "burn-backend")]
#[allow(dead_code)]
#[path = "../examples/wave46_hashgrid/burn_grid.rs"]
mod burn_grid;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

use cortex_env::SplitMix64;
use cortex_nn::{CpuDenseNet, DenseArch, DenseConfig, DenseQuantMode};

use grid::{CpuHashGrid, HashGridConfig, encode_fourier_into, validate_fourier_shape};

/// NaN-safe, length-checked maximum absolute difference for `f32` slices.
#[cfg(feature = "burn-ndarray")]
fn max_abs_diff_finite(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "max_abs_diff_finite length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    let mut max_diff = 0.0f32;
    for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value at index {idx}: lhs={x}, rhs={y}"
        );
        let d = (x - y).abs();
        assert!(d.is_finite(), "non-finite diff at index {idx}: {x} vs {y}");
        if d > max_diff {
            max_diff = d;
        }
    }
    max_diff
}

/// NaN-safe, length-checked maximum absolute difference for `f64` slices.
#[cfg(feature = "burn-ndarray")]
fn max_abs_diff_finite_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(
        a.len(),
        b.len(),
        "max_abs_diff_finite_f64 length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    let mut max_diff = 0.0f64;
    for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value at index {idx}: lhs={x}, rhs={y}"
        );
        let d = (x - y).abs();
        assert!(d.is_finite(), "non-finite diff at index {idx}: {x} vs {y}");
        if d > max_diff {
            max_diff = d;
        }
    }
    max_diff
}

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

#[test]
fn hashgrid_config_validation_and_memory_budgets() {
    let def = HashGridConfig::default();
    let def_bytes = def.table_bytes().expect("default valid");
    assert!(
        def_bytes <= 1024 * 1024,
        "default 3D HashGrid FP32 table must be <= 1 MiB, got {def_bytes} B"
    );

    let tiny = HashGridConfig {
        log2_capacity: 11,
        ..def
    };
    let tiny_bytes = tiny.table_bytes().expect("tiny valid");
    assert!(
        tiny_bytes < 128 * 1024,
        "tiny 3D HashGrid (log2_cap=11) FP32 table must be < 128 KiB, got {tiny_bytes} B"
    );

    // Invalid configs must fail cleanly.
    for bad in [
        HashGridConfig { dims: 1, ..def },
        HashGridConfig { dims: 4, ..def },
        HashGridConfig { levels: 0, ..def },
        HashGridConfig { features: 0, ..def },
        HashGridConfig {
            base_resolution: 0,
            ..def
        },
        HashGridConfig {
            growth: 0.5,
            ..def
        },
        HashGridConfig {
            growth: f32::NAN,
            ..def
        },
        HashGridConfig {
            log2_capacity: 0,
            ..def
        },
        HashGridConfig {
            log2_capacity: 25,
            ..def
        },
        HashGridConfig {
            base_resolution: 1024,
            levels: 10,
            growth: 2.0,
            ..def
        },
    ] {
        assert!(bad.build_layout().is_err(), "expected invalid: {bad:?}");
    }
}

#[test]
fn hashgrid_cpu_endpoints_validation_tiling_and_generic_parity() {
    for &dims in &[2usize, 3] {
        for &smoothstep in &[false, true] {
            let cfg_f2 = HashGridConfig {
                dims,
                levels: 4,
                features: 2,
                base_resolution: 4,
                growth: 2.0,
                log2_capacity: 7, // T=128: level 0 dense (5^2=25, 5^3=125 <= 128), fine levels hashed
                smoothstep,
            };
            let grid_f2 = CpuHashGrid::deterministic_init(cfg_f2, 46_300, 1.0).expect("init");

            // Exact endpoints x=0.0, x=1.0, x=1.0-eps must never OOB and match exact vertex entries.
            let mut pts = Vec::new();
            let corners = 1usize << dims;
            for mask in 0..corners {
                for d in 0..dims {
                    pts.push(if (mask >> d) & 1 != 0 { 1.0f32 } else { 0.0f32 });
                }
            }
            // Add near-1.0 rounding edge case + interior points.
            for _ in 0..dims {
                pts.push(1.0f32 - f32::EPSILON);
            }
            let mut rng = SplitMix64::new(46_301);
            let total_rows = 517usize; // spans >2 ENCODE_ROW_TILE blocks + odd tail
            while pts.len() < total_rows * dims {
                pts.push(rng.next_f32());
            }

            let out_dim = grid_f2.output_dim();
            let mut out_batch = vec![0.0f32; total_rows * out_dim];
            grid_f2
                .encode_into(&pts, total_rows, &mut out_batch)
                .expect("batch encode");
            assert!(out_batch.iter().all(|v| v.is_finite()));

            // Verify tiled batch matches row-by-row B=1 bit-for-bit.
            let mut out_one = vec![0.0f32; out_dim];
            for r in 0..total_rows {
                grid_f2
                    .encode_into(&pts[r * dims..(r + 1) * dims], 1, &mut out_one)
                    .expect("single encode");
                assert_eq!(
                    &out_batch[r * out_dim..(r + 1) * out_dim],
                    &out_one[..],
                    "tiled vs B=1 mismatch at row {r}"
                );
            }

            // Verify dense level 0 exact corner values at all {0.0, 1.0}^D endpoints.
            let lv0 = grid_f2.levels()[0];
            assert!(!lv0.is_hashed, "level 0 should be dense");
            for mask in 0..corners {
                let mut vertex_idx = 0usize;
                for d in 0..dims {
                    let c = if (mask >> d) & 1 != 0 {
                        lv0.resolution
                    } else {
                        0
                    };
                    vertex_idx = vertex_idx * (lv0.stride as usize) + c;
                }
                let expected = &grid_f2.table()[vertex_idx * 2..(vertex_idx + 1) * 2];
                let got = &out_batch[mask * out_dim..mask * out_dim + 2];
                assert_eq!(got, expected, "exact endpoint mismatch at corner mask={mask}");
            }

            // Reject NaN, Inf, and out-of-range coordinates.
            for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e-6, 1.0001] {
                let mut bad = vec![0.5f32; dims];
                bad[dims - 1] = bad_val;
                assert!(grid_f2.encode_into(&bad, 1, &mut out_one).is_err());
            }
        }
    }

    // Verify F=1, F=3, F=4 generic paths run cleanly and stay finite on exact endpoints.
    for &dims in &[2usize, 3] {
        for &features in &[1usize, 3, 4] {
            let cfg = HashGridConfig {
                dims,
                levels: 4,
                features,
                base_resolution: 4,
                growth: 2.0,
                log2_capacity: 5,
                smoothstep: true,
            };
            let g = CpuHashGrid::deterministic_init(cfg, 46_309 + features as u64, 0.5).unwrap();
            let coords = vec![1.0f32; dims];
            let mut out = vec![0.0f32; cfg.output_dim()];
            g.encode_into(&coords, 1, &mut out).expect("generic encode");
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn hashgrid_cpu_warmed_zero_alloc_proof() {
    for &dims in &[2usize, 3] {
        for &smoothstep in &[false, true] {
            for &features in &[2usize, 4] {
                let grid_cfg = HashGridConfig {
                    dims,
                    levels: 8,
                    features,
                    base_resolution: 8,
                    growth: 2.0,
                    log2_capacity: 11,
                    smoothstep,
                };
                let grid = CpuHashGrid::deterministic_init(grid_cfg, 46_400, 1e-2).unwrap();
                let mlp_cfg = DenseConfig {
                    arch: DenseArch::MlpGelu,
                    input_dim: grid_cfg.output_dim(),
                    hidden_dim: 32,
                    output_dim: 3,
                    cond_dim: 0,
                    blocks: 2,
                    schema_hash: DenseConfig::compute_schema_hash("wave46d_za", 1),
                };
                let mlp = CpuDenseNet::deterministic_init(mlp_cfg, DenseQuantMode::Fp32, 46_401)
                    .unwrap();

                let mut rng = SplitMix64::new(46_402);
                for &b in &[1usize, 64, 513] {
                    let coords: Vec<f32> = (0..b * dims).map(|_| rng.next_f32()).collect();
                    let mut enc = vec![0.0f32; b * grid.output_dim()];
                    let mut out = vec![0.0f32; b * mlp_cfg.output_dim];
                    let mut sc = mlp.scratch(b);

                    // Warmup once.
                    grid.encode_into(&coords, b, &mut enc).unwrap();
                    mlp.forward_into(&enc, None, b, &mut sc, &mut out).unwrap();

                    TRACK.with(|c| c.set(Some((0, 0))));
                    let mut sink = 0.0f32;
                    for _ in 0..8 {
                        grid.encode_into(black_box(&coords), b, &mut enc).unwrap();
                        mlp.forward_into(black_box(&enc), None, b, &mut sc, &mut out)
                            .unwrap();
                        sink += black_box(out[0]) + black_box(out[out.len() - 1]);
                    }
                    let (allocs, bytes) = TRACK.with(|c| c.replace(None).unwrap());
                    assert!(sink.is_finite());
                    assert_eq!(
                        (allocs, bytes),
                        (0, 0),
                        "expected (0, 0) allocs for dims={dims} smooth={smoothstep} F={features} B={b}"
                    );
                }
            }
        }
    }

    // Also prove Fourier baseline encoder is zero-alloc and shares shape validation.
    assert!(validate_fourier_shape(1, 0, 8).is_err());
    assert!(validate_fourier_shape(1, 3, 0).is_err());
    assert!(validate_fourier_shape(1, 3, 17).is_err());
    assert!(validate_fourier_shape(usize::MAX, 3, 8).is_err());
    assert!(encode_fourier_into(&[], 0, 3, 8, &mut []).is_ok());

    let mut rng = SplitMix64::new(46_403);
    let coords: Vec<f32> = (0..64 * 3).map(|_| rng.next_f32()).collect();
    let mut enc = vec![0.0f32; 64 * 48];
    encode_fourier_into(&coords, 64, 3, 8, &mut enc).unwrap();
    TRACK.with(|c| c.set(Some((0, 0))));
    encode_fourier_into(black_box(&coords), 64, 3, 8, &mut enc).unwrap();
    let (allocs, bytes) = TRACK.with(|c| c.replace(None).unwrap());
    assert_eq!((allocs, bytes), (0, 0));
}

#[cfg(feature = "burn-ndarray")]
mod burn_parity {
    use super::*;
    use burn_autodiff::Autodiff;
    use burn_core::tensor::{Tensor, TensorData};
    use burn_ndarray::{NdArray, NdArrayDevice};
    use cortex_nn::{DenseMlp, V4FusedAdamWConfig};

    use crate::burn_grid::{
        HashGridBurn, HashGridMlpBurn, encode_fourier_burn, try_encode_fourier_burn,
    };

    type B = Autodiff<NdArray<f32>>;

    #[test]
    fn cpu_equals_burn_forward_2d_3d_endpoints_and_mlp() {
        let device = NdArrayDevice::Cpu;
        for &dims in &[2usize, 3] {
            for &smoothstep in &[false, true] {
                for &(features, log2_capacity) in &[(2usize, 4u32), (2, 11), (1, 5), (4, 6)] {
                    let cfg = HashGridConfig {
                        dims,
                        levels: 6,
                        features,
                        base_resolution: 4,
                        growth: 2.0,
                        log2_capacity,
                        smoothstep,
                    };
                    let cpu_grid =
                        CpuHashGrid::deterministic_init(cfg, 46_500 + features as u64, 0.5)
                            .unwrap();
                    let burn_grid = HashGridBurn::<B>::from_cpu(&cpu_grid, &device);

                    // Mix exact 0.0, exact 1.0, near-1.0, and random interior points.
                    let mut rng = SplitMix64::new(46_501);
                    let mut coords = Vec::new();
                    for mask in 0..(1usize << dims) {
                        for d in 0..dims {
                            coords.push(if (mask >> d) & 1 != 0 { 1.0 } else { 0.0 });
                        }
                    }
                    for _ in 0..dims {
                        coords.push(1.0 - f32::EPSILON);
                    }
                    let n_rows = 32usize;
                    while coords.len() < n_rows * dims {
                        coords.push(rng.next_f32());
                    }

                    let mut cpu_out = vec![0.0f32; n_rows * cfg.output_dim()];
                    cpu_grid
                        .encode_into(&coords, n_rows, &mut cpu_out)
                        .expect("cpu encode");

                    let x_t = Tensor::<B, 2>::from_data(
                        TensorData::new(coords.clone(), [n_rows, dims]),
                        &device,
                    );
                    let burn_out = burn_grid
                        .forward(x_t.clone())
                        .into_data()
                        .to_vec::<f32>()
                        .unwrap();

                    let max_diff = max_abs_diff_finite(&cpu_out, &burn_out);
                    assert!(
                        max_diff < 1e-5,
                        "CPU vs Burn HashGrid mismatch (dims={dims} smooth={smoothstep} F={features} log2={log2_capacity}): max_diff={max_diff}"
                    );
                    eprintln!(
                        "[parity] dims={dims} smooth={smoothstep} F={features} log2={log2_capacity}: cpu_vs_burn_max_diff={max_diff:.3e}"
                    );

                    // Also verify end-to-end HashGrid + DenseMlp parity when F=2, log2=11.
                    if features == 2 && log2_capacity == 11 {
                        let mlp_cfg = DenseConfig {
                            arch: DenseArch::MlpGelu,
                            input_dim: cfg.output_dim(),
                            hidden_dim: 32,
                            output_dim: 3,
                            cond_dim: 0,
                            blocks: 2,
                            schema_hash: DenseConfig::compute_schema_hash("wave46d_e2e", 1),
                        };
                        let cpu_mlp =
                            CpuDenseNet::deterministic_init(mlp_cfg, DenseQuantMode::Fp32, 46_502)
                                .unwrap();
                        let burn_mlp = DenseMlp::<B>::new(&mlp_cfg, &device)
                            .load_from_cpu_dense(&cpu_mlp, &device)
                            .unwrap();
                        let model = HashGridMlpBurn {
                            grid: burn_grid,
                            mlp: burn_mlp,
                        };

                        let mut sc = cpu_mlp.scratch(n_rows);
                        let mut cpu_y = vec![0.0f32; n_rows * 3];
                        cpu_mlp
                            .forward_into(&cpu_out, None, n_rows, &mut sc, &mut cpu_y)
                            .unwrap();
                        let burn_y = model.forward(x_t).into_data().to_vec::<f32>().unwrap();
                        let e2e_diff = max_abs_diff_finite(&cpu_y, &burn_y);
                        assert!(e2e_diff < 1e-4, "E2E HashGrid+MLP diff={e2e_diff}");
                    }
                }
            }
        }

        // Verify Fourier encoder CPU == Burn parity.
        let mut rng = SplitMix64::new(46_555);
        let coords: Vec<f32> = (0..16 * 3).map(|_| rng.next_f32()).collect();
        let mut cpu_f = vec![0.0f32; 16 * 48];
        encode_fourier_into(&coords, 16, 3, 8, &mut cpu_f).unwrap();
        let burn_f = encode_fourier_burn(
            Tensor::<B, 2>::from_data(TensorData::new(coords, [16, 3]), &device),
            8,
        )
        .into_data()
        .to_vec::<f32>()
        .unwrap();
        let f_diff = max_abs_diff_finite(&cpu_f, &burn_f);
        assert!(f_diff < 1e-5, "Fourier CPU vs Burn diff={f_diff}");
    }

    #[test]
    fn cpu_and_burn_domain_contract_empty_batch_and_fourier_validation() {
        let device = NdArrayDevice::Cpu;
        for &dims in &[2usize, 3] {
            let cfg = HashGridConfig {
                dims,
                levels: 4,
                features: 2,
                base_resolution: 4,
                growth: 2.0,
                log2_capacity: 6,
                smoothstep: false,
            };
            let cpu_grid = CpuHashGrid::deterministic_init(cfg, 46_580 + dims as u64, 0.5).unwrap();
            let burn_grid = HashGridBurn::<B>::from_cpu(&cpu_grid, &device);

            // Empty batch (n == 0) must succeed cleanly on both CPU and Burn without select/div0.
            let mut empty_out = Vec::<f32>::new();
            cpu_grid.encode_into(&[], 0, &mut empty_out).expect("cpu empty");
            let empty_t = Tensor::<B, 2>::zeros([0, dims], &device);
            let burn_empty = burn_grid.try_forward(empty_t.clone()).expect("burn empty");
            assert_eq!(burn_empty.dims(), [0, cfg.output_dim()]);
            let f_empty = try_encode_fourier_burn(empty_t, 8).expect("burn fourier empty");
            assert_eq!(f_empty.dims(), [0, dims * 16]);

            // Identical rejection of NaN, ±Inf, and out-of-domain (<0, >1) on BOTH CPU and Burn.
            let mut out_one = vec![0.0f32; cfg.output_dim()];
            for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e-6, 1.0001] {
                let mut bad = vec![0.5f32; dims];
                bad[dims - 1] = bad_val;
                assert!(
                    cpu_grid.encode_into(&bad, 1, &mut out_one).is_err(),
                    "CPU must reject bad coord {bad_val}"
                );
                let bad_t = Tensor::<B, 2>::from_data(TensorData::new(bad, [1, dims]), &device);
                assert!(
                    burn_grid.try_forward(bad_t).is_err(),
                    "Burn must reject bad coord {bad_val}"
                );
            }

            // Shared Fourier validation (1..=16) on Burn matches CPU.
            let ok_t = Tensor::<B, 2>::from_data(TensorData::new(vec![0.25f32; dims], [1, dims]), &device);
            assert!(try_encode_fourier_burn(ok_t.clone(), 0).is_err());
            assert!(try_encode_fourier_burn(ok_t.clone(), 17).is_err());
            assert!(try_encode_fourier_burn(ok_t, 16).is_ok());
        }

        // High-resolution dense index safety (resolution=257 -> max_idx=256, beyond BF16 integer precision).
        let hi_cfg = HashGridConfig {
            dims: 2,
            levels: 1,
            features: 2,
            base_resolution: 257,
            growth: 1.0,
            log2_capacity: 17, // 258^2 = 66,564 <= 131,072 -> dense!
            smoothstep: false,
        };
        let hi_cpu = CpuHashGrid::deterministic_init(hi_cfg, 46_590, 0.5).unwrap();
        let hi_burn = HashGridBurn::<B>::from_cpu(&hi_cpu, &device);
        let hi_coords = vec![0.0f32, 0.0, 1.0, 1.0, 1.0 - f32::EPSILON, 1.0];
        let mut hi_cpu_out = vec![0.0f32; 3 * 2];
        hi_cpu.encode_into(&hi_coords, 3, &mut hi_cpu_out).unwrap();
        let hi_burn_out = hi_burn
            .try_forward(Tensor::<B, 2>::from_data(
                TensorData::new(hi_coords, [3, 2]),
                &device,
            ))
            .unwrap()
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert!(max_abs_diff_finite(&hi_cpu_out, &hi_burn_out) < 1e-5);
    }

    /// Central finite-difference verification of BOTH table-entry gradients (including heavy
    /// hash collisions on a tiny `log2_cap = 4` table and exact `x = 1.0` endpoints!) AND input
    /// coordinate gradients (away from cell boundaries).
    #[test]
    fn burn_finite_difference_gradients_table_collisions_and_coords() {
        let device = NdArrayDevice::Cpu;

        for &dims in &[2usize, 3] {
            for &smoothstep in &[false, true] {
                // Collision-heavy tiny table: T = 16 (log2_cap = 4) with 3 levels (R = 2, 4, 8)
                // -> level 0 dense (or hashed in 3D: 3^3=27 > 16!), levels 1 & 2 heavily colliding!
                let cfg = HashGridConfig {
                    dims,
                    levels: 3,
                    features: 2,
                    base_resolution: 2,
                    growth: 2.0,
                    log2_capacity: 4, // T = 16 -> extreme hash collisions!
                    smoothstep,
                };
                let cpu_grid = CpuHashGrid::deterministic_init(cfg, 46_600 + dims as u64, 0.5)
                    .expect("init");
                let total_entries = cpu_grid.total_entries();
                let out_dim = cfg.output_dim();

                // Batch includes exact x=0.0, exact x=1.0, and interior points (inducing heavy
                // vertex collisions across corners and rows).
                let coords: Vec<f32> = if dims == 2 {
                    vec![
                        0.0, 0.0, // exact 0.0 endpoint
                        1.0, 1.0, // exact 1.0 endpoint
                        1.0, 0.37, // mixed exact 1.0 endpoint
                        0.17, 0.63, // interior
                        0.41, 0.89, // interior
                        0.73, 0.29, // interior
                        0.93, 0.91, // near-1.0 interior cell
                        0.58, 0.14, // interior
                    ]
                } else {
                    vec![
                        0.0, 0.0, 0.0, // exact 0.0 endpoint
                        1.0, 1.0, 1.0, // exact 1.0 endpoint
                        1.0, 0.43, 0.0, // mixed exact 0.0/1.0 endpoint
                        0.17, 0.63, 0.31, // interior
                        0.41, 0.89, 0.57, // interior
                        0.73, 0.29, 0.83, // interior
                        0.93, 0.91, 0.94, // near-1.0 interior cell
                        0.58, 0.14, 0.68, // interior
                    ]
                };
                let n_rows = coords.len() / dims;

                // Deterministic linear loss weights L = sum(enc * w_loss).
                let mut rng = SplitMix64::new(46_610);
                let w_loss: Vec<f32> = (0..n_rows * out_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();

                // 1. Analytical table gradients via Burn backward.
                let burn_grid = HashGridBurn::<B>::from_cpu(&cpu_grid, &device);
                let x_t = Tensor::<B, 2>::from_data(
                    TensorData::new(coords.clone(), [n_rows, dims]),
                    &device,
                );
                let w_t = Tensor::<B, 2>::from_data(
                    TensorData::new(w_loss.clone(), [n_rows, out_dim]),
                    &device,
                );
                let loss = (burn_grid.forward(x_t) * w_t).sum();
                let grads = loss.backward();
                let table_grad = burn_grid
                    .table
                    .grad(&grads)
                    .expect("table grad must exist")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();

                // Central FD on EVERY table entry via exact CPU forward (also double-checks CPU==Burn).
                let eval_loss_cpu = |tbl: &[f32], c: &[f32]| -> f64 {
                    let g = CpuHashGrid::from_table(cfg, tbl).unwrap();
                    let mut out = vec![0.0f32; n_rows * out_dim];
                    g.encode_into(c, n_rows, &mut out).unwrap();
                    out.iter()
                        .zip(w_loss.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum()
                };

                let eps_t = 1e-3f32;
                let mut tbl_pert = cpu_grid.table().to_vec();
                let n_tbl = total_entries * cfg.features;
                let mut ana_tbl = Vec::with_capacity(n_tbl);
                let mut fd_tbl = Vec::with_capacity(n_tbl);
                let mut nonzero_grads = 0usize;
                for idx in 0..n_tbl {
                    let orig = tbl_pert[idx];
                    tbl_pert[idx] = orig + eps_t;
                    let lp = eval_loss_cpu(&tbl_pert, &coords);
                    tbl_pert[idx] = orig - eps_t;
                    let lm = eval_loss_cpu(&tbl_pert, &coords);
                    tbl_pert[idx] = orig;

                    let fd = (lp - lm) / (2.0 * eps_t as f64);
                    let ana = table_grad[idx] as f64;
                    if ana.abs() > 1e-4 {
                        nonzero_grads += 1;
                    }
                    ana_tbl.push(ana);
                    fd_tbl.push(fd);
                }
                assert_eq!(table_grad.len(), n_tbl);
                let max_tbl_err = max_abs_diff_finite_f64(&ana_tbl, &fd_tbl);
                assert!(
                    nonzero_grads > 10,
                    "expected active table gradients, got {nonzero_grads}"
                );
                assert!(
                    max_tbl_err < 5e-4,
                    "table FD grad mismatch (dims={dims} smooth={smoothstep}): max_err={max_tbl_err:.6}"
                );
                eprintln!(
                    "[fd-table] dims={dims} smooth={smoothstep} log2=4 (collisions): nonzero={nonzero_grads}/{n_tbl}, max_err={max_tbl_err:.3e}"
                );

                // 2. Analytical input coordinate gradients (interior points away from k/R_l boundaries).
                // For R in {2, 4, 8}, cell boundaries are multiples of 0.125; pick points >= 0.02 away.
                let interior_coords: Vec<f32> = if dims == 2 {
                    vec![
                        0.06, 0.19, // cell 0..1
                        0.31, 0.69, // mid cells
                        0.93, 0.94, // last cell [0.875, 1.0)
                    ]
                } else {
                    vec![
                        0.06, 0.19, 0.44, //
                        0.31, 0.69, 0.56, //
                        0.93, 0.94, 0.91, // last cell [0.875, 1.0)^3
                    ]
                };
                let n_int = interior_coords.len() / dims;
                let w_int: Vec<f32> = (0..n_int * out_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();

                let burn_grid_c = HashGridBurn::<B>::from_cpu(&cpu_grid, &device);
                let x_req = Tensor::<B, 2>::from_data(
                    TensorData::new(interior_coords.clone(), [n_int, dims]),
                    &device,
                )
                .require_grad();
                let w_int_t = Tensor::<B, 2>::from_data(
                    TensorData::new(w_int.clone(), [n_int, out_dim]),
                    &device,
                );
                let loss_c = (burn_grid_c.forward(x_req.clone()) * w_int_t).sum();
                let grads_c = loss_c.backward();
                let coord_grad = x_req
                    .grad(&grads_c)
                    .expect("coord grad must exist")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();

                let eps_c = 1e-4f32;
                let mut c_pert = interior_coords.clone();
                let mut ana_coords = Vec::with_capacity(interior_coords.len());
                let mut fd_coords = Vec::with_capacity(interior_coords.len());
                for i in 0..interior_coords.len() {
                    let orig = c_pert[i];
                    c_pert[i] = orig + eps_c;
                    let mut out_p = vec![0.0f32; n_int * out_dim];
                    cpu_grid.encode_into(&c_pert, n_int, &mut out_p).unwrap();
                    let lp: f64 = out_p
                        .iter()
                        .zip(w_int.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum();

                    c_pert[i] = orig - eps_c;
                    let mut out_m = vec![0.0f32; n_int * out_dim];
                    cpu_grid.encode_into(&c_pert, n_int, &mut out_m).unwrap();
                    let lm: f64 = out_m
                        .iter()
                        .zip(w_int.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum();
                    c_pert[i] = orig;

                    let fd = (lp - lm) / (2.0 * eps_c as f64);
                    ana_coords.push(coord_grad[i] as f64);
                    fd_coords.push(fd);
                }
                let max_coord_err = max_abs_diff_finite_f64(&ana_coords, &fd_coords);
                assert!(
                    max_coord_err < 2e-2,
                    "coord FD grad mismatch (dims={dims} smooth={smoothstep}): max_err={max_coord_err:.6}"
                );
                eprintln!(
                    "[fd-coord] dims={dims} smooth={smoothstep}: max_err={max_coord_err:.3e}"
                );

                // 3. One-sided endpoint coordinate FD checks at exact 0.0 (right FD) and 1.0 (left FD):
                //    smoothstep=false -> exact non-zero linear slope; smoothstep=true -> zero derivative.
                let endpoint_coords: Vec<f32> = if dims == 2 {
                    vec![
                        0.0, 0.0, // exact 0.0 corner
                        1.0, 1.0, // exact 1.0 corner
                        0.0, 0.37, // x=0.0 edge
                        1.0, 0.63, // x=1.0 edge
                    ]
                } else {
                    vec![
                        0.0, 0.0, 0.0, // exact 0.0 corner
                        1.0, 1.0, 1.0, // exact 1.0 corner
                        0.0, 0.37, 0.63, // x=0.0 face
                        1.0, 0.63, 0.37, // x=1.0 face
                    ]
                };
                let n_ep = endpoint_coords.len() / dims;
                let w_ep: Vec<f32> = (0..n_ep * out_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();

                let burn_grid_ep = HashGridBurn::<B>::from_cpu(&cpu_grid, &device);
                let x_ep_req = Tensor::<B, 2>::from_data(
                    TensorData::new(endpoint_coords.clone(), [n_ep, dims]),
                    &device,
                )
                .require_grad();
                let w_ep_t = Tensor::<B, 2>::from_data(
                    TensorData::new(w_ep.clone(), [n_ep, out_dim]),
                    &device,
                );
                let loss_ep = (burn_grid_ep.forward(x_ep_req.clone()) * w_ep_t).sum();
                let grads_ep = loss_ep.backward();
                let ep_grad = x_ep_req
                    .grad(&grads_ep)
                    .expect("endpoint coord grad must exist")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();

                let eval_ep_cpu = |c: &[f32]| -> f64 {
                    let mut out = vec![0.0f32; n_ep * out_dim];
                    cpu_grid.encode_into(c, n_ep, &mut out).unwrap();
                    out.iter()
                        .zip(w_ep.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum()
                };
                let l0_ep = eval_ep_cpu(&endpoint_coords);
                let mut ep_pert = endpoint_coords.clone();
                let mut ana_ep = Vec::new();
                let mut fd_ep = Vec::new();
                let mut nonzero_linear_ep = 0usize;
                for i in 0..endpoint_coords.len() {
                    let v = endpoint_coords[i];
                    if v != 0.0 && v != 1.0 {
                        continue;
                    }
                    let fd = if v == 0.0 {
                        ep_pert[i] = eps_c;
                        let lp = eval_ep_cpu(&ep_pert);
                        ep_pert[i] = v;
                        (lp - l0_ep) / (eps_c as f64)
                    } else {
                        ep_pert[i] = 1.0 - eps_c;
                        let lm = eval_ep_cpu(&ep_pert);
                        ep_pert[i] = v;
                        (l0_ep - lm) / (eps_c as f64)
                    };
                    let ana = ep_grad[i] as f64;
                    if smoothstep {
                        assert!(
                            ana.abs() < 1e-6,
                            "smoothstep endpoint grad must be 0 at idx={i} (v={v}), got {ana}"
                        );
                    } else if ana.abs() > 1e-3 {
                        nonzero_linear_ep += 1;
                    }
                    ana_ep.push(ana);
                    fd_ep.push(fd);
                }
                let max_ep_err = max_abs_diff_finite_f64(&ana_ep, &fd_ep);
                if !smoothstep {
                    assert!(
                        nonzero_linear_ep > 0,
                        "expected non-zero linear endpoint derivatives for smoothstep=false"
                    );
                }
                assert!(
                    max_ep_err < 2e-2,
                    "endpoint one-sided FD mismatch (dims={dims} smooth={smoothstep}): max_err={max_ep_err:.6}"
                );
                eprintln!(
                    "[fd-endpoint] dims={dims} smooth={smoothstep}: max_err={max_ep_err:.3e} nonzero_linear={nonzero_linear_ep}"
                );
            }
        }
    }

    #[test]
    fn burn_joint_hashgrid_mlp_adamw_training_converges_and_exports() {
        let device = NdArrayDevice::Cpu;
        let grid_cfg = HashGridConfig {
            dims: 2,
            levels: 4,
            features: 2,
            base_resolution: 4,
            growth: 2.0,
            log2_capacity: 6,
            smoothstep: false,
        };
        let grid = HashGridBurn::<B>::new_seeded(grid_cfg, 46_700, 1e-2, &device).unwrap();
        let mlp_cfg = DenseConfig {
            arch: DenseArch::MlpGelu,
            input_dim: grid_cfg.output_dim(),
            hidden_dim: 16,
            output_dim: 1,
            cond_dim: 0,
            blocks: 2,
            schema_hash: DenseConfig::compute_schema_hash("wave46d_train_smoke", 1),
        };
        let mlp = DenseMlp::<B>::new(&mlp_cfg, &device);
        let mut model = HashGridMlpBurn { grid, mlp };
        let mut opt = V4FusedAdamWConfig::new().init::<B>();

        let mut rng = SplitMix64::new(46_701);
        let n = 64usize;
        let mut xs = Vec::with_capacity(n * 2);
        let mut ys = Vec::with_capacity(n);
        for _ in 0..n {
            let x = rng.next_f32();
            let y = rng.next_f32();
            xs.push(x);
            xs.push(y);
            ys.push((x * 6.0).sin() * (y * 6.0).cos());
        }
        let x_t = Tensor::<B, 2>::from_data(TensorData::new(xs.clone(), [n, 2]), &device);
        let y_t = Tensor::<B, 2>::from_data(TensorData::new(ys, [n, 1]), &device);

        let mut first_loss = 0.0f32;
        let mut last_loss = 0.0f32;
        for step in 0..40 {
            let pred = model.forward(x_t.clone());
            let d = pred - y_t.clone();
            let loss = (d.clone() * d).mean();
            let v = loss.clone().into_data().to_vec::<f32>().unwrap()[0];
            assert!(v.is_finite(), "non-finite training loss at step {step}: {v}");
            if step == 0 {
                first_loss = v;
            }
            last_loss = v;
            let grads = loss.backward();
            model = opt.step(1e-2, model, grads);
        }
        assert!(
            last_loss < first_loss * 0.25,
            "expected >=4x loss drop, got first={first_loss:.5} last={last_loss:.5}"
        );

        // Exported CPU model must match Burn forward.
        let cpu_grid = model.grid.to_cpu().unwrap();
        let cpu_mlp = model.mlp.export_cpu_dense(DenseQuantMode::Fp32).unwrap();
        let mut enc = vec![0.0f32; n * grid_cfg.output_dim()];
        let mut cpu_out = vec![0.0f32; n];
        let mut sc = cpu_mlp.scratch(n);
        cpu_grid.encode_into(&xs, n, &mut enc).unwrap();
        cpu_mlp
            .forward_into(&enc, None, n, &mut sc, &mut cpu_out)
            .unwrap();
        let burn_out = model.forward(x_t).into_data().to_vec::<f32>().unwrap();
        let diff = max_abs_diff_finite(&cpu_out, &burn_out);
        assert!(diff < 1e-4, "exported CPU vs Burn mismatch: {diff}");
    }
}
