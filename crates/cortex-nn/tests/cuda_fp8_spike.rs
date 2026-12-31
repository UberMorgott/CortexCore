//! Wave 43B: Isolated Blackwell `sm_120a` Native FP8 (`e4m3`) & MXFP8 Block-Scaled
//! Tensor Core MMA Spike (`gpu-cuda`, CubeCL 0.10.0).
//!
//! Hardware-only capability, numerical parity, and conversion-inclusive GEMM vs Burn/cubek
//! `BF16` benchmark on representative CortexCore linear shapes.

#![cfg(feature = "gpu-cuda")]

use std::time::Instant;

use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Tensor, TensorData, bf16};
use burn_cuda::{Cuda, CudaDevice};
use cortex_env::SplitMix64;
use cubecl::cuda::CudaRuntime;
use cubecl::features::{MmaConfig, ScaledMmaConfig};
use cubecl::frontend::cmma::{self, MatrixIdent};
use cubecl::prelude::*;
use cubecl::{e4m3, ue8m0};

type CudaBf16 = Cuda<bf16, i32>;

// ---------------------------------------------------------------------------
// Deterministic RNG & exact CPU FP8 / MXFP8 helpers
// ---------------------------------------------------------------------------

/// Box-Muller N(0, 1) with occasional mild 3-4 sigma LayerNorm-style tails.
fn sample_normal_f32(rng: &mut SplitMix64, len: usize, std: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = rng.next_f32().clamp(1e-7, 1.0 - 1e-7);
        let u2 = rng.next_f32();
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = core::f32::consts::TAU * u2;
        out.push(r * theta.cos() * std);
        if out.len() < len {
            out.push(r * theta.sin() * std);
        }
    }
    out
}

#[inline]
fn ue8m0_to_f32(s: ue8m0) -> f32 {
    let bits = s.to_bits();
    if bits == 255 {
        f32::NAN
    } else if bits == 0 {
        // 2^-127 is an exact subnormal in IEEE-754 binary32.
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((bits as u32) << 23)
    }
}

#[inline]
fn f32_to_ue8m0_ceil(scale: f32) -> ue8m0 {
    let clamped = scale.max(1e-12_f32);
    let u = clamped.to_bits();
    let exp = ((u >> 23) & 0xff) as i32;
    let mant = u & 0x007f_ffff;
    let ceil_exp = if mant != 0 { exp + 1 } else { exp };
    ue8m0::from_bits(ceil_exp.clamp(1, 254) as u8)
}

fn quantize_e4m3_rowwise_cpu(data: &[f32], rows: usize, k: usize) -> (Vec<e4m3>, Vec<f32>) {
    let mut q = Vec::with_capacity(rows * k);
    let mut scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &data[r * k..(r + 1) * k];
        let mut amax = 0.0_f32;
        for &v in row {
            amax = amax.max(v.abs());
        }
        let scale = (amax / 448.0_f32).max(1e-12_f32);
        let inv = 1.0_f32 / scale;
        scales.push(scale);
        for &v in row {
            q.push(e4m3::from_f32((v * inv).clamp(-448.0, 448.0)));
        }
    }
    (q, scales)
}

fn quantize_mxfp8_block32_cpu(data: &[f32], rows: usize, k: usize) -> (Vec<e4m3>, Vec<ue8m0>) {
    assert_eq!(k % 32, 0);
    let k_blocks = k / 32;
    let mut q = Vec::with_capacity(rows * k);
    let mut scales = Vec::with_capacity(rows * k_blocks);
    for r in 0..rows {
        for kb in 0..k_blocks {
            let blk = &data[r * k + kb * 32..r * k + (kb + 1) * 32];
            let mut amax = 0.0_f32;
            for &v in blk {
                amax = amax.max(v.abs());
            }
            let s = f32_to_ue8m0_ceil(amax / 448.0_f32);
            let inv = 1.0_f32 / ue8m0_to_f32(s);
            scales.push(s);
            for &v in blk {
                q.push(e4m3::from_f32((v * inv).clamp(-448.0, 448.0)));
            }
        }
    }
    (q, scales)
}

/// Exact CPU FP32 reference for unscaled `A[m, k] @ B_t[n, k]^T` with `e4m3` inputs.
fn cpu_ref_fp8_unscaled(
    a: &[e4m3],
    b_t: &[e4m3],
    scales_a: Option<&[f32]>,
    scales_b: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for i in 0..m {
        let sa = scales_a.map_or(1.0_f32, |s| s[i]);
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let sb = scales_b.map_or(1.0_f32, |s| s[j]);
            let b_row = &b_t[j * k..(j + 1) * k];
            let mut acc = 0.0_f32;
            for l in 0..k {
                acc += a_row[l].to_f32() * b_row[l].to_f32();
            }
            out[i * n + j] = acc * sa * sb;
        }
    }
    out
}

/// Exact CPU FP32 reference for block-32 MXFP8 `A[m, k] @ B_t[n, k]^T`.
fn cpu_ref_mxfp8(
    a: &[e4m3],
    scales_a: &[ue8m0],
    b_t: &[e4m3],
    scales_b: &[ue8m0],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    assert_eq!(k % 32, 0);
    let k_blocks = k / 32;
    let mut out = vec![0.0_f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut total = 0.0_f32;
            for kb in 0..k_blocks {
                let sa = ue8m0_to_f32(scales_a[i * k_blocks + kb]);
                let sb = ue8m0_to_f32(scales_b[j * k_blocks + kb]);
                let a_blk = &a[i * k + kb * 32..i * k + (kb + 1) * 32];
                let b_blk = &b_t[j * k + kb * 32..j * k + (kb + 1) * 32];
                let mut dot = 0.0_f32;
                for l in 0..32 {
                    dot += a_blk[l].to_f32() * b_blk[l].to_f32();
                }
                total += dot * sa * sb;
            }
            out[i * n + j] = total;
        }
    }
    out
}

fn cpu_ref_f32(a: &[f32], b_t: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let b_row = &b_t[j * k..(j + 1) * k];
            let mut acc = 0.0_f64;
            for l in 0..k {
                acc += f64::from(a_row[l]) * f64::from(b_row[l]);
            }
            out[i * n + j] = acc as f32;
        }
    }
    out
}

struct AccuracyMetrics {
    max_abs: f32,
    mae: f32,
    cosine: f64,
}

fn compare_accuracy(reference: &[f32], actual: &[f32]) -> AccuracyMetrics {
    assert_eq!(reference.len(), actual.len());
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_r = 0.0_f64;
    let mut norm_a = 0.0_f64;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        assert!(a.is_finite(), "non-finite output value {a} (ref={r})");
        let diff = (r - a).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        sum_abs += f64::from(diff);
        let rf = f64::from(r);
        let af = f64::from(a);
        dot += rf * af;
        norm_r += rf * rf;
        norm_a += af * af;
    }
    let cosine = if norm_r > 0.0 && norm_a > 0.0 {
        dot / (norm_r.sqrt() * norm_a.sqrt())
    } else {
        1.0
    };
    AccuracyMetrics {
        max_abs,
        mae: (sum_abs / reference.len() as f64) as f32,
        cosine,
    }
}

fn median_us(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) {
        0.5 * (samples[mid - 1] + samples[mid])
    } else {
        samples[mid]
    }
}

// ---------------------------------------------------------------------------
// CubeCL Kernels: 1-Tile Parity (16x8x32)
// ---------------------------------------------------------------------------

#[cube(launch_unchecked)]
fn fp8_1tile_unscaled_kernel(
    a: &Array<Vector<e4m3, Const<4>>>,
    b_t: &Array<Vector<e4m3, Const<4>>>,
    out: &mut Array<Vector<f32, Const<2>>>,
) {
    let def = cmma::MmaDefinition::<e4m3, e4m3, f32>::new(16usize, 8usize, 32usize);
    let lane_id = UNIT_POS_PLANE;

    let mut reg_a = Array::<Vector<e4m3, Const<4>>>::new(4usize);
    let mut reg_b = Array::<Vector<e4m3, Const<4>>>::new(2usize);
    let mut reg_c = Array::<Vector<f32, Const<2>>>::new(2usize);

    #[unroll]
    for i in 0..4usize {
        let (row, col) = def.position_of_nth(lane_id, (i * 4) as u32, MatrixIdent::A);
        let idx = (row as usize * 32usize + col as usize) / 4usize;
        reg_a[i] = a[idx];
    }

    #[unroll]
    for i in 0..2usize {
        let (row, col) = def.position_of_nth(lane_id, (i * 4) as u32, MatrixIdent::B);
        let idx = (col as usize * 32usize + row as usize) / 4usize;
        reg_b[i] = b_t[idx];
    }

    let z = Vector::<f32, Const<2>>::new(0.0_f32);
    reg_c[0] = z;
    reg_c[1] = z;

    let reg_d = def.execute(&reg_a, &reg_b, &reg_c);

    #[unroll]
    for i in 0..2usize {
        let (row, col) = def.position_of_nth(lane_id, (i * 2) as u32, MatrixIdent::Accumulator);
        let idx = (row as usize * 8usize + col as usize) / 2usize;
        out[idx] = reg_d[i];
    }
}

#[cube(launch_unchecked)]
fn fp8_1tile_scaled_kernel(
    a: &Array<Vector<e4m3, Const<4>>>,
    b_t: &Array<Vector<e4m3, Const<4>>>,
    scales_a: &Array<ue8m0>,
    scales_b: &Array<ue8m0>,
    out: &mut Array<Vector<f32, Const<2>>>,
) {
    let def = cmma::MmaDefinition::<e4m3, e4m3, f32>::new_scaled::<ue8m0>(
        16usize, 8usize, 32usize, 1usize,
    );
    let lane_id = UNIT_POS_PLANE;

    let mut reg_a = Array::<Vector<e4m3, Const<4>>>::new(4usize);
    let mut reg_b = Array::<Vector<e4m3, Const<4>>>::new(2usize);
    let mut reg_c = Array::<Vector<f32, Const<2>>>::new(2usize);

    #[unroll]
    for i in 0..4usize {
        let (row, col) = def.position_of_nth(lane_id, (i * 4) as u32, MatrixIdent::A);
        let idx = (row as usize * 32usize + col as usize) / 4usize;
        reg_a[i] = a[idx];
    }

    #[unroll]
    for i in 0..2usize {
        let (row, col) = def.position_of_nth(lane_id, (i * 4) as u32, MatrixIdent::B);
        let idx = (col as usize * 32usize + row as usize) / 4usize;
        reg_b[i] = b_t[idx];
    }

    let z = Vector::<f32, Const<2>>::new(0.0_f32);
    reg_c[0] = z;
    reg_c[1] = z;

    let mut sa_reg = Vector::<ue8m0, Const<4>>::empty();
    let mut sb_reg = Vector::<ue8m0, Const<4>>::empty();
    let sa_idx = def.scales_index(lane_id, MatrixIdent::A) as usize;
    let sb_idx = def.scales_index(lane_id, MatrixIdent::B) as usize;
    sa_reg[0] = scales_a[sa_idx];
    sb_reg[0] = scales_b[sb_idx];

    let reg_d = def.execute_scaled(&reg_a, &reg_b, &reg_c, sa_reg, sb_reg);

    #[unroll]
    for i in 0..2usize {
        let (row, col) = def.position_of_nth(lane_id, (i * 2) as u32, MatrixIdent::Accumulator);
        let idx = (row as usize * 8usize + col as usize) / 2usize;
        out[idx] = reg_d[i];
    }
}

// ---------------------------------------------------------------------------
// CubeCL Kernels: High-Performance Tiled Blackwell FP8 & MXFP8 GEMM
//
// Geometry:
//   - 4 warps/CTA (`CubeDim::new_2d(32, 4)` = 128 threads), 2x2 warp grid.
//   - `BN = 64` (2 warps x 4 N-tiles x 8), `BK = 64` (2 K-substeps of 32).
//   - `BM = 2 * wm_tiles * 16` (`64` when `wm_tiles = 2`, `128` when `wm_tiles = 4`).
//   - Zero-bank-conflict XOR swizzle in SMEM: `col_swiz = col_v4 ^ (((row >> 1) & 3) << 2)`.
//   - 2-stage ping-pong SMEM double-buffering (1 barrier per BK=64 tile, 24 KB total).
// ---------------------------------------------------------------------------

#[cube]
fn smem_swizzle_v4(row: usize, col_v4: usize) -> usize {
    row * 16usize + (col_v4 ^ (((row >> 1usize) & 3usize) << 2usize))
}

#[cube]
fn mma_e4m3_acc_inplace(
    def: &cmma::MmaDefinition<e4m3, e4m3, f32>,
    a: &Array<Vector<e4m3, Const<4>>>,
    b: &Array<Vector<e4m3, Const<4>>>,
    acc: &mut Array<Vector<f32, Const<2>>>,
) {
    let out = def.execute(a, b, acc);
    acc[0] = out[0];
    acc[1] = out[1];
}

#[cube]
fn mma_e4m3_scaled_acc_inplace(
    def: &cmma::MmaDefinition<e4m3, e4m3, f32>,
    a: &Array<Vector<e4m3, Const<4>>>,
    b: &Array<Vector<e4m3, Const<4>>>,
    acc: &mut Array<Vector<f32, Const<2>>>,
    sa: Vector<ue8m0, Const<4>>,
    sb: Vector<ue8m0, Const<4>>,
) {
    let out = def.execute_scaled(a, b, acc, sa, sb);
    acc[0] = out[0];
    acc[1] = out[1];
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fp8_tiled_gemm_kernel<O: Float>(
    a: &Array<Vector<e4m3, Const<4>>>,
    b_t: &Array<Vector<e4m3, Const<4>>>,
    scales_a: &Array<f32>,
    scales_b: &Array<f32>,
    out: &mut Array<Vector<O, Const<2>>>,
    #[comptime] n_dim: usize,
    #[comptime] k_dim: usize,
    #[comptime] wm_tiles: usize,
    #[comptime] apply_epilogue_scales: bool,
) {
    let bm = comptime!(wm_tiles * 32usize);
    let wm = comptime!(wm_tiles * 16usize);
    let k_v4 = comptime!(k_dim / 4usize);
    let k_tiles = comptime!(k_dim / 64usize);
    let n_v2 = comptime!(n_dim / 2usize);
    let a_load_steps = comptime!(bm / 8usize);
    let a_stage_elems = comptime!(bm * 16usize);
    let b_stage_elems = comptime!(64usize * 16usize);

    let def = cmma::MmaDefinition::<e4m3, e4m3, f32>::new(16usize, 8usize, 32usize);

    let lane_id = UNIT_POS_X as usize;
    let warp_id = UNIT_POS_Y as usize;
    let tid_cta = warp_id * 32usize + lane_id;

    let block_m = CUBE_POS_Y as usize * bm;
    let block_n = CUBE_POS_X as usize * 64usize;

    let warp_m = warp_id / 2usize;
    let warp_n = warp_id % 2usize;
    let warp_m_off = warp_m * wm;
    let warp_n_off = warp_n * 32usize;

    let group = lane_id / 4usize;
    let tid = lane_id % 4usize;

    let load_row_off = tid_cta / 16usize;
    let load_col_v4 = tid_cta % 16usize;

    // 2-stage ping-pong shared memory for A and B (24 KB at BM=128).
    let mut smem_a = SharedMemory::<Vector<e4m3, Const<4>>>::new(comptime!(a_stage_elems * 2usize));
    let mut smem_b = SharedMemory::<Vector<e4m3, Const<4>>>::new(comptime!(b_stage_elems * 2usize));

    // Zero-initialized FP32 register accumulators (`wm_tiles * 4` tiles per warp).
    let mut accs = Sequence::<Array<Vector<f32, Const<2>>>>::new();
    let z = Vector::<f32, Const<2>>::new(0.0_f32);
    #[unroll]
    for _ in 0..comptime!(wm_tiles * 4usize) {
        let mut t = Array::<Vector<f32, Const<2>>>::new(2usize);
        t[0] = z;
        t[1] = z;
        accs.push(t);
    }

    // Prologue: load K-tile 0 into stage 0.
    #[unroll]
    for r_step in 0..a_load_steps {
        let row = r_step * 8usize + load_row_off;
        let g_idx = (block_m + row) * k_v4 + load_col_v4;
        smem_a[smem_swizzle_v4(row, load_col_v4)] = a[g_idx];
    }
    #[unroll]
    for r_step in 0..8usize {
        let row = r_step * 8usize + load_row_off;
        let g_idx = (block_n + row) * k_v4 + load_col_v4;
        smem_b[smem_swizzle_v4(row, load_col_v4)] = b_t[g_idx];
    }
    sync_cube();

    for k_tile in 0..k_tiles {
        let cur_stage = k_tile & 1usize;
        let next_stage = cur_stage ^ 1usize;
        let cur_a_off = cur_stage * a_stage_elems;
        let cur_b_off = cur_stage * b_stage_elems;

        // Prefetch next K-tile from GMEM into next SMEM stage while current stage is active.
        if k_tile + 1usize < k_tiles {
            let next_k_v4 = (k_tile + 1usize) * 16usize;
            let next_a_off = next_stage * a_stage_elems;
            let next_b_off = next_stage * b_stage_elems;
            #[unroll]
            for r_step in 0..a_load_steps {
                let row = r_step * 8usize + load_row_off;
                let g_idx = (block_m + row) * k_v4 + next_k_v4 + load_col_v4;
                smem_a[next_a_off + smem_swizzle_v4(row, load_col_v4)] = a[g_idx];
            }
            #[unroll]
            for r_step in 0..8usize {
                let row = r_step * 8usize + load_row_off;
                let g_idx = (block_n + row) * k_v4 + next_k_v4 + load_col_v4;
                smem_b[next_b_off + smem_swizzle_v4(row, load_col_v4)] = b_t[g_idx];
            }
        }

        // Compute two K=32 MMA sub-steps from cur_stage.
        #[unroll]
        for ks in 0..2usize {
            let c0 = ks * 8usize + tid;
            let c1 = c0 + 4usize;

            let mut b_frags = Sequence::<Array<Vector<e4m3, Const<4>>>>::new();
            #[unroll]
            for ni in 0..4usize {
                let bn = warp_n_off + ni * 8usize + group;
                let mut fb = Array::<Vector<e4m3, Const<4>>>::new(2usize);
                fb[0] = smem_b[cur_b_off + smem_swizzle_v4(bn, c0)];
                fb[1] = smem_b[cur_b_off + smem_swizzle_v4(bn, c1)];
                b_frags.push(fb);
            }

            #[unroll]
            for mi in 0..wm_tiles {
                let r0 = warp_m_off + mi * 16usize + group;
                let r1 = r0 + 8usize;
                let mut fa = Array::<Vector<e4m3, Const<4>>>::new(4usize);
                fa[0] = smem_a[cur_a_off + smem_swizzle_v4(r0, c0)];
                fa[1] = smem_a[cur_a_off + smem_swizzle_v4(r1, c0)];
                fa[2] = smem_a[cur_a_off + smem_swizzle_v4(r0, c1)];
                fa[3] = smem_a[cur_a_off + smem_swizzle_v4(r1, c1)];

                #[unroll]
                for ni in 0..4usize {
                    mma_e4m3_acc_inplace(
                        &def,
                        &fa,
                        b_frags.index(ni),
                        accs.index_mut(mi * 4usize + ni),
                    );
                }
            }
        }

        sync_cube();
    }

    // Epilogue: optional row/col scale multiplication + coalesced Vector<O, 2> store.
    #[unroll]
    for mi in 0..wm_tiles {
        let r0 = block_m + warp_m_off + mi * 16usize + group;
        let r1 = r0 + 8usize;

        #[unroll]
        for ni in 0..4usize {
            let col0 = block_n + warp_n_off + ni * 8usize + tid * 2usize;
            let c_v2 = col0 / 2usize;
            let acc = accs.index(mi * 4usize + ni);
            let a0 = acc[0];
            let a1 = acc[1];

            let mut out0 = Vector::<O, Const<2>>::empty();
            let mut out1 = Vector::<O, Const<2>>::empty();
            if apply_epilogue_scales {
                let sa0 = scales_a[r0];
                let sa1 = scales_a[r1];
                let sb0 = scales_b[col0];
                let sb1 = scales_b[col0 + 1usize];
                out0[0] = O::cast_from(a0[0] * sa0 * sb0);
                out0[1] = O::cast_from(a0[1] * sa0 * sb1);
                out1[0] = O::cast_from(a1[0] * sa1 * sb0);
                out1[1] = O::cast_from(a1[1] * sa1 * sb1);
            } else {
                out0[0] = O::cast_from(a0[0]);
                out0[1] = O::cast_from(a0[1]);
                out1[0] = O::cast_from(a1[0]);
                out1[1] = O::cast_from(a1[1]);
            }
            out[r0 * n_v2 + c_v2] = out0;
            out[r1 * n_v2 + c_v2] = out1;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn mxfp8_tiled_gemm_kernel<O: Float>(
    a: &Array<Vector<e4m3, Const<4>>>,
    b_t: &Array<Vector<e4m3, Const<4>>>,
    scales_a: &Array<ue8m0>,
    scales_b: &Array<ue8m0>,
    out: &mut Array<Vector<O, Const<2>>>,
    #[comptime] n_dim: usize,
    #[comptime] k_dim: usize,
    #[comptime] wm_tiles: usize,
) {
    let bm = comptime!(wm_tiles * 32usize);
    let wm = comptime!(wm_tiles * 16usize);
    let k_v4 = comptime!(k_dim / 4usize);
    let k_tiles = comptime!(k_dim / 64usize);
    let k_blocks = comptime!(k_dim / 32usize);
    let n_v2 = comptime!(n_dim / 2usize);
    let a_load_steps = comptime!(bm / 8usize);
    let a_stage_elems = comptime!(bm * 16usize);
    let b_stage_elems = comptime!(64usize * 16usize);
    let sa_stage_elems = comptime!(bm * 2usize);
    let sb_stage_elems = comptime!(64usize * 2usize);

    let def = cmma::MmaDefinition::<e4m3, e4m3, f32>::new_scaled::<ue8m0>(
        16usize, 8usize, 32usize, 1usize,
    );

    let lane_id = UNIT_POS_X as usize;
    let warp_id = UNIT_POS_Y as usize;
    let tid_cta = warp_id * 32usize + lane_id;

    let block_m = CUBE_POS_Y as usize * bm;
    let block_n = CUBE_POS_X as usize * 64usize;

    let warp_m = warp_id / 2usize;
    let warp_n = warp_id % 2usize;
    let warp_m_off = warp_m * wm;
    let warp_n_off = warp_n * 32usize;

    let group = lane_id / 4usize;
    let tid = lane_id % 4usize;
    let sa_lane_off = group + (tid & 1usize) * 8usize;

    let load_row_off = tid_cta / 16usize;
    let load_col_v4 = tid_cta % 16usize;

    let mut smem_a = SharedMemory::<Vector<e4m3, Const<4>>>::new(comptime!(a_stage_elems * 2usize));
    let mut smem_b = SharedMemory::<Vector<e4m3, Const<4>>>::new(comptime!(b_stage_elems * 2usize));
    let mut smem_sa = SharedMemory::<ue8m0>::new(comptime!(sa_stage_elems * 2usize));
    let mut smem_sb = SharedMemory::<ue8m0>::new(comptime!(sb_stage_elems * 2usize));

    let mut accs = Sequence::<Array<Vector<f32, Const<2>>>>::new();
    let z = Vector::<f32, Const<2>>::new(0.0_f32);
    #[unroll]
    for _ in 0..comptime!(wm_tiles * 4usize) {
        let mut t = Array::<Vector<f32, Const<2>>>::new(2usize);
        t[0] = z;
        t[1] = z;
        accs.push(t);
    }

    // Prologue: stage K-tile 0.
    #[unroll]
    for r_step in 0..a_load_steps {
        let row = r_step * 8usize + load_row_off;
        let g_idx = (block_m + row) * k_v4 + load_col_v4;
        smem_a[smem_swizzle_v4(row, load_col_v4)] = a[g_idx];
    }
    #[unroll]
    for r_step in 0..8usize {
        let row = r_step * 8usize + load_row_off;
        let g_idx = (block_n + row) * k_v4 + load_col_v4;
        smem_b[smem_swizzle_v4(row, load_col_v4)] = b_t[g_idx];
    }
    if tid_cta < bm {
        smem_sa[tid_cta * 2usize] = scales_a[(block_m + tid_cta) * k_blocks];
        smem_sa[tid_cta * 2usize + 1usize] = scales_a[(block_m + tid_cta) * k_blocks + 1usize];
    }
    if tid_cta < 64usize {
        smem_sb[tid_cta * 2usize] = scales_b[(block_n + tid_cta) * k_blocks];
        smem_sb[tid_cta * 2usize + 1usize] = scales_b[(block_n + tid_cta) * k_blocks + 1usize];
    }
    sync_cube();

    let mut sa_reg = Vector::<ue8m0, Const<4>>::empty();
    let mut sb_reg = Vector::<ue8m0, Const<4>>::empty();

    for k_tile in 0..k_tiles {
        let cur_stage = k_tile & 1usize;
        let next_stage = cur_stage ^ 1usize;
        let cur_a_off = cur_stage * a_stage_elems;
        let cur_b_off = cur_stage * b_stage_elems;
        let cur_sa_off = cur_stage * sa_stage_elems;
        let cur_sb_off = cur_stage * sb_stage_elems;

        if k_tile + 1usize < k_tiles {
            let next_k_v4 = (k_tile + 1usize) * 16usize;
            let next_kb = (k_tile + 1usize) * 2usize;
            let next_a_off = next_stage * a_stage_elems;
            let next_b_off = next_stage * b_stage_elems;
            let next_sa_off = next_stage * sa_stage_elems;
            let next_sb_off = next_stage * sb_stage_elems;

            #[unroll]
            for r_step in 0..a_load_steps {
                let row = r_step * 8usize + load_row_off;
                let g_idx = (block_m + row) * k_v4 + next_k_v4 + load_col_v4;
                smem_a[next_a_off + smem_swizzle_v4(row, load_col_v4)] = a[g_idx];
            }
            #[unroll]
            for r_step in 0..8usize {
                let row = r_step * 8usize + load_row_off;
                let g_idx = (block_n + row) * k_v4 + next_k_v4 + load_col_v4;
                smem_b[next_b_off + smem_swizzle_v4(row, load_col_v4)] = b_t[g_idx];
            }
            if tid_cta < bm {
                smem_sa[next_sa_off + tid_cta * 2usize] =
                    scales_a[(block_m + tid_cta) * k_blocks + next_kb];
                smem_sa[next_sa_off + tid_cta * 2usize + 1usize] =
                    scales_a[(block_m + tid_cta) * k_blocks + next_kb + 1usize];
            }
            if tid_cta < 64usize {
                smem_sb[next_sb_off + tid_cta * 2usize] =
                    scales_b[(block_n + tid_cta) * k_blocks + next_kb];
                smem_sb[next_sb_off + tid_cta * 2usize + 1usize] =
                    scales_b[(block_n + tid_cta) * k_blocks + next_kb + 1usize];
            }
        }

        #[unroll]
        for ks in 0..2usize {
            let c0 = ks * 8usize + tid;
            let c1 = c0 + 4usize;

            let mut b_frags = Sequence::<Array<Vector<e4m3, Const<4>>>>::new();
            let mut sb_vals = Array::<ue8m0>::new(4usize);
            #[unroll]
            for ni in 0..4usize {
                let bn = warp_n_off + ni * 8usize + group;
                let mut fb = Array::<Vector<e4m3, Const<4>>>::new(2usize);
                fb[0] = smem_b[cur_b_off + smem_swizzle_v4(bn, c0)];
                fb[1] = smem_b[cur_b_off + smem_swizzle_v4(bn, c1)];
                b_frags.push(fb);
                sb_vals[ni] = smem_sb[cur_sb_off + bn * 2usize + ks];
            }

            #[unroll]
            for mi in 0..wm_tiles {
                let r0 = warp_m_off + mi * 16usize + group;
                let r1 = r0 + 8usize;
                let mut fa = Array::<Vector<e4m3, Const<4>>>::new(4usize);
                fa[0] = smem_a[cur_a_off + smem_swizzle_v4(r0, c0)];
                fa[1] = smem_a[cur_a_off + smem_swizzle_v4(r1, c0)];
                fa[2] = smem_a[cur_a_off + smem_swizzle_v4(r0, c1)];
                fa[3] = smem_a[cur_a_off + smem_swizzle_v4(r1, c1)];

                let sa_row = warp_m_off + mi * 16usize + sa_lane_off;
                sa_reg[0] = smem_sa[cur_sa_off + sa_row * 2usize + ks];

                #[unroll]
                for ni in 0..4usize {
                    sb_reg[0] = sb_vals[ni];
                    mma_e4m3_scaled_acc_inplace(
                        &def,
                        &fa,
                        b_frags.index(ni),
                        accs.index_mut(mi * 4usize + ni),
                        sa_reg,
                        sb_reg,
                    );
                }
            }
        }

        sync_cube();
    }

    // Epilogue: coalesced Vector<O, 2> store.
    #[unroll]
    for mi in 0..wm_tiles {
        let r0 = block_m + warp_m_off + mi * 16usize + group;
        let r1 = r0 + 8usize;

        #[unroll]
        for ni in 0..4usize {
            let col0 = block_n + warp_n_off + ni * 8usize + tid * 2usize;
            let c_v2 = col0 / 2usize;
            let acc = accs.index(mi * 4usize + ni);
            let a0 = acc[0];
            let a1 = acc[1];

            let mut out0 = Vector::<O, Const<2>>::empty();
            let mut out1 = Vector::<O, Const<2>>::empty();
            out0[0] = O::cast_from(a0[0]);
            out0[1] = O::cast_from(a0[1]);
            out1[0] = O::cast_from(a1[0]);
            out1[1] = O::cast_from(a1[1]);
            out[r0 * n_v2 + c_v2] = out0;
            out[r1 * n_v2 + c_v2] = out1;
        }
    }
}

// ---------------------------------------------------------------------------
// CubeCL Kernels: Single-Pass Dynamic BF16 -> FP8 / MXFP8 Quantization
// ---------------------------------------------------------------------------

#[cube]
fn f32_max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Single-pass row-wise dynamic quantization: `BF16[rows, K] -> (e4m3[rows, K], f32[rows])`.
/// 1 warp (32 lanes) per row, 4 warps per CTA. Values stay in registers between absmax and cast.
#[cube(launch_unchecked)]
fn quant_bf16_to_fp8_rowwise_kernel(
    src: &Array<Vector<bf16, Const<4>>>,
    dst: &mut Array<Vector<e4m3, Const<4>>>,
    scales: &mut Array<f32>,
    rows: usize,
    #[comptime] k_v4: usize,
) {
    let row = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
    if row < rows {
        let lane = UNIT_POS_X as usize;
        let iters = comptime!(k_v4.div_ceil(32usize));
        let mut vals = Array::<Vector<f32, Const<4>>>::new(iters);
        let mut local_max = 0.0_f32;
        let row_base = row * k_v4;

        #[unroll]
        for it in 0..iters {
            let col_v4 = it * 32usize + lane;
            if col_v4 < k_v4 {
                let raw = src[row_base + col_v4];
                let v0 = f32::cast_from(raw[0]);
                let v1 = f32::cast_from(raw[1]);
                let v2 = f32::cast_from(raw[2]);
                let v3 = f32::cast_from(raw[3]);
                let mut vf = Vector::<f32, Const<4>>::empty();
                vf[0] = v0;
                vf[1] = v1;
                vf[2] = v2;
                vf[3] = v3;
                vals[it] = vf;
                let m01 = f32_max(v0.abs(), v1.abs());
                let m23 = f32_max(v2.abs(), v3.abs());
                local_max = f32_max(local_max, f32_max(m01, m23));
            }
        }

        let row_max = plane_max(local_max);
        let scale = f32_max(row_max * (1.0_f32 / 448.0_f32), 1e-12_f32);
        let inv_scale = 1.0_f32 / scale;
        if lane == 0usize {
            scales[row] = scale;
        }

        #[unroll]
        for it in 0..iters {
            let col_v4 = it * 32usize + lane;
            if col_v4 < k_v4 {
                let vf = vals[it];
                let mut qv = Vector::<e4m3, Const<4>>::empty();
                qv[0] = e4m3::cast_from(clamp(vf[0] * inv_scale, -448.0_f32, 448.0_f32));
                qv[1] = e4m3::cast_from(clamp(vf[1] * inv_scale, -448.0_f32, 448.0_f32));
                qv[2] = e4m3::cast_from(clamp(vf[2] * inv_scale, -448.0_f32, 448.0_f32));
                qv[3] = e4m3::cast_from(clamp(vf[3] * inv_scale, -448.0_f32, 448.0_f32));
                dst[row_base + col_v4] = qv;
            }
        }
    }
}

/// Single-pass block-32 MXFP8 dynamic quantization:
/// `BF16[num_blocks * 32] -> (e4m3[num_blocks * 32], ue8m0[num_blocks])`.
/// 1 warp (32 lanes) = 1 MXFP8 block of 32 elements, 4 warps per CTA.
#[cube(launch_unchecked)]
fn quant_bf16_to_mxfp8_block32_kernel(
    src: &Array<bf16>,
    dst: &mut Array<e4m3>,
    scales: &mut Array<ue8m0>,
    num_blocks: usize,
) {
    let blk = (CUBE_POS_X as usize) * 4usize + (UNIT_POS_Y as usize);
    if blk < num_blocks {
        let lane = UNIT_POS_X as usize;
        let idx = blk * 32usize + lane;
        let v = f32::cast_from(src[idx]);
        let blk_max = plane_max(v.abs());
        let scale_in = f32_max(blk_max * (1.0_f32 / 448.0_f32), 1e-12_f32);
        let s_ue8m0 = ue8m0::cast_from(scale_in);
        let inv_scale = 1.0_f32 / f32::cast_from(s_ue8m0);
        dst[idx] = e4m3::cast_from(clamp(v * inv_scale, -448.0_f32, 448.0_f32));
        if lane == 0usize {
            scales[blk] = s_ue8m0;
        }
    }
}

// ---------------------------------------------------------------------------
// Launch helpers
// ---------------------------------------------------------------------------

fn sync_client(client: &ComputeClient<CudaRuntime>) {
    cubecl::future::block_on(client.sync()).expect("CUDA client sync");
}

#[allow(clippy::too_many_arguments)]
fn launch_fp8_tiled_gemm<O: Float + CubeElement>(
    client: &ComputeClient<CudaRuntime>,
    a: cubecl::server::Handle,
    b_t: cubecl::server::Handle,
    scales_a: cubecl::server::Handle,
    scales_b: cubecl::server::Handle,
    out: cubecl::server::Handle,
    m: usize,
    n: usize,
    k: usize,
    wm_tiles: usize,
    apply_epilogue_scales: bool,
) {
    let bm = wm_tiles * 32;
    assert_eq!(m % bm, 0);
    assert_eq!(n % 64, 0);
    assert_eq!(k % 64, 0);
    let cube_count = CubeCount::Static((n / 64) as u32, (m / bm) as u32, 1);
    let cube_dim = CubeDim::new_2d(32, 4);
    unsafe {
        fp8_tiled_gemm_kernel::launch_unchecked::<O, CudaRuntime>(
            client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts(a, m * k),
            ArrayArg::from_raw_parts(b_t, n * k),
            ArrayArg::from_raw_parts(scales_a, m),
            ArrayArg::from_raw_parts(scales_b, n),
            ArrayArg::from_raw_parts(out, m * n),
            n,
            k,
            wm_tiles,
            apply_epilogue_scales,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_mxfp8_tiled_gemm<O: Float + CubeElement>(
    client: &ComputeClient<CudaRuntime>,
    a: cubecl::server::Handle,
    b_t: cubecl::server::Handle,
    scales_a: cubecl::server::Handle,
    scales_b: cubecl::server::Handle,
    out: cubecl::server::Handle,
    m: usize,
    n: usize,
    k: usize,
    wm_tiles: usize,
) {
    let bm = wm_tiles * 32;
    assert_eq!(m % bm, 0);
    assert_eq!(n % 64, 0);
    assert_eq!(k % 64, 0);
    let cube_count = CubeCount::Static((n / 64) as u32, (m / bm) as u32, 1);
    let cube_dim = CubeDim::new_2d(32, 4);
    unsafe {
        mxfp8_tiled_gemm_kernel::launch_unchecked::<O, CudaRuntime>(
            client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts(a, m * k),
            ArrayArg::from_raw_parts(b_t, n * k),
            ArrayArg::from_raw_parts(scales_a, m * (k / 32)),
            ArrayArg::from_raw_parts(scales_b, n * (k / 32)),
            ArrayArg::from_raw_parts(out, m * n),
            n,
            k,
            wm_tiles,
        );
    }
}

fn launch_quant_rowwise(
    client: &ComputeClient<CudaRuntime>,
    src_bf16: cubecl::server::Handle,
    dst_fp8: cubecl::server::Handle,
    scales: cubecl::server::Handle,
    rows: usize,
    k: usize,
) {
    assert_eq!(k % 4, 0);
    let cube_count = CubeCount::Static(rows.div_ceil(4) as u32, 1, 1);
    let cube_dim = CubeDim::new_2d(32, 4);
    unsafe {
        quant_bf16_to_fp8_rowwise_kernel::launch_unchecked::<CudaRuntime>(
            client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts(src_bf16, rows * k),
            ArrayArg::from_raw_parts(dst_fp8, rows * k),
            ArrayArg::from_raw_parts(scales, rows),
            rows,
            k / 4,
        );
    }
}

fn launch_quant_mxfp8(
    client: &ComputeClient<CudaRuntime>,
    src_bf16: cubecl::server::Handle,
    dst_fp8: cubecl::server::Handle,
    scales: cubecl::server::Handle,
    rows: usize,
    k: usize,
) {
    assert_eq!(k % 32, 0);
    let num_blocks = rows * (k / 32);
    let cube_count = CubeCount::Static(num_blocks.div_ceil(4) as u32, 1, 1);
    let cube_dim = CubeDim::new_2d(32, 4);
    unsafe {
        quant_bf16_to_mxfp8_block32_kernel::launch_unchecked::<CudaRuntime>(
            client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts(src_bf16, rows * k),
            ArrayArg::from_raw_parts(dst_fp8, rows * k),
            ArrayArg::from_raw_parts(scales, num_blocks),
            num_blocks,
        );
    }
}

// ---------------------------------------------------------------------------
// Test 1: sm_120a Feature Discovery + 1-Tile (16x8x32) & Multi-Tile (64x64x64) Parity
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn cuda_fp8_spike_feature_and_tile_parity() {
    let device = CudaDevice::default();
    let client = CudaRuntime::client(&device);
    let props = client.properties();
    let features = client.features();

    println!("=== Wave 43B CUDA Runtime & Feature Discovery ===");
    println!(
        "Hardware: SMs={:?}, tensor_cores/SM={:?}, plane_max={}, max_smem={}B, max_threads={}",
        props.hardware.num_streaming_multiprocessors,
        props.hardware.num_tensor_cores,
        props.hardware.plane_size_max,
        props.hardware.max_shared_memory_size,
        props.hardware.max_units_per_cube,
    );

    let unscaled_e4m3_cfg = MmaConfig {
        a_type: e4m3::cube_type(),
        b_type: e4m3::cube_type(),
        cd_type: f32::cube_type(),
        m: 16,
        n: 8,
        k: 32,
    };
    let scaled_mxfp8_cfg = ScaledMmaConfig {
        a_type: e4m3::cube_type(),
        b_type: e4m3::cube_type(),
        cd_type: f32::cube_type(),
        scales_type: ue8m0::cube_type(),
        m: 16,
        n: 8,
        k: 32,
        scales_factor: 1,
    };
    let has_unscaled_e4m3 = features.matmul.mma.contains(&unscaled_e4m3_cfg);
    let has_scaled_mxfp8 = features.matmul.scaled_mma.contains(&scaled_mxfp8_cfg);
    let has_ldmatrix_e4m3 = features.matmul.ldmatrix.contains(&e4m3::cube_type());

    println!("  mma(e4m3 x e4m3 -> f32, 16x8x32)               : {has_unscaled_e4m3}");
    println!("  scaled_mma(e4m3 x e4m3 + ue8m0 -> f32, 16x8x32): {has_scaled_mxfp8}");
    println!("  ldmatrix(e4m3)                                  : {has_ldmatrix_e4m3}");
    println!(
        "  total mma configs={}, scaled_mma configs={}",
        features.matmul.mma.len(),
        features.matmul.scaled_mma.len()
    );

    assert!(
        has_unscaled_e4m3,
        "Expected unscaled e4m3 16x8x32 MMA support on sm_120a"
    );
    assert!(
        has_scaled_mxfp8,
        "Expected Blackwell sm_120a MXFP8 scaled_mma (e4m3 + ue8m0, 16x8x32, 1X) support"
    );

    let mut rng = SplitMix64::new(0x43B0_1608_3201);

    // --- 1A. 1-Tile (16x8x32) Unscaled e4m3 parity ---
    {
        let (m, n, k) = (16usize, 8usize, 32usize);
        let a_f32 = sample_normal_f32(&mut rng, m * k, 1.0);
        let b_f32 = sample_normal_f32(&mut rng, n * k, 1.0);
        let a_q: Vec<e4m3> = a_f32.iter().map(|&v| e4m3::from_f32(v)).collect();
        let b_q: Vec<e4m3> = b_f32.iter().map(|&v| e4m3::from_f32(v)).collect();

        let a_h = client.create_from_slice(e4m3::as_bytes(&a_q));
        let b_h = client.create_from_slice(e4m3::as_bytes(&b_q));
        let out_h = client.empty(m * n * core::mem::size_of::<f32>());

        unsafe {
            fp8_1tile_unscaled_kernel::launch_unchecked::<CudaRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                ArrayArg::from_raw_parts(a_h, m * k),
                ArrayArg::from_raw_parts(b_h, n * k),
                ArrayArg::from_raw_parts(out_h.clone(), m * n),
            );
        }
        sync_client(&client);
        let bytes = client.read_one_unchecked(out_h);
        let actual = f32::from_bytes(&bytes);
        let expected = cpu_ref_fp8_unscaled(&a_q, &b_q, None, None, m, n, k);
        let metrics = compare_accuracy(&expected, actual);
        println!(
            "  1-tile (16x8x32) unscaled e4m3: max_abs={:.3e}, mae={:.3e}, cos={:.9}",
            metrics.max_abs, metrics.mae, metrics.cosine
        );
        assert!(
            metrics.max_abs <= 1e-5,
            "1-tile unscaled e4m3 parity failed: max_abs={}",
            metrics.max_abs
        );
    }

    // --- 1B. 1-Tile (16x8x32) Scaled MXFP8 (e4m3 + ue8m0) parity ---
    {
        let (m, n, k) = (16usize, 8usize, 32usize);
        let a_f32 = sample_normal_f32(&mut rng, m * k, 1.0);
        let b_f32 = sample_normal_f32(&mut rng, n * k, 1.0);
        let a_q: Vec<e4m3> = a_f32.iter().map(|&v| e4m3::from_f32(v)).collect();
        let b_q: Vec<e4m3> = b_f32.iter().map(|&v| e4m3::from_f32(v)).collect();
        // Distinct UE8M0 power-of-two exponents across rows & cols (0.125 .. 4.0).
        let sa: Vec<ue8m0> = (0..m).map(|i| ue8m0::from_bits(124 + (i % 6) as u8)).collect();
        let sb: Vec<ue8m0> = (0..n).map(|j| ue8m0::from_bits(125 + (j % 5) as u8)).collect();

        let a_h = client.create_from_slice(e4m3::as_bytes(&a_q));
        let b_h = client.create_from_slice(e4m3::as_bytes(&b_q));
        let sa_h = client.create_from_slice(ue8m0::as_bytes(&sa));
        let sb_h = client.create_from_slice(ue8m0::as_bytes(&sb));
        let out_h = client.empty(m * n * core::mem::size_of::<f32>());

        unsafe {
            fp8_1tile_scaled_kernel::launch_unchecked::<CudaRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                ArrayArg::from_raw_parts(a_h, m * k),
                ArrayArg::from_raw_parts(b_h, n * k),
                ArrayArg::from_raw_parts(sa_h, m),
                ArrayArg::from_raw_parts(sb_h, n),
                ArrayArg::from_raw_parts(out_h.clone(), m * n),
            );
        }
        sync_client(&client);
        let bytes = client.read_one_unchecked(out_h);
        let actual = f32::from_bytes(&bytes);
        let expected = cpu_ref_mxfp8(&a_q, &sa, &b_q, &sb, m, n, k);
        let metrics = compare_accuracy(&expected, actual);
        println!(
            "  1-tile (16x8x32) scaled MXFP8 : max_abs={:.3e}, mae={:.3e}, cos={:.9}",
            metrics.max_abs, metrics.mae, metrics.cosine
        );
        assert!(
            metrics.max_abs <= 1e-5,
            "1-tile scaled MXFP8 parity failed: max_abs={}",
            metrics.max_abs
        );
    }

    // --- 1C. Multi-Tile (64x64x64 & 128x192x192) Tiled GEMM Parity ---
    for &(m, n, k, wm_tiles) in &[(64usize, 64usize, 64usize, 2usize), (128, 192, 192, 4)] {
        let a_f32 = sample_normal_f32(&mut rng, m * k, 0.5);
        let b_f32 = sample_normal_f32(&mut rng, n * k, 0.5);

        // Unscaled row-wise FP8
        {
            let (a_q, sa) = quantize_e4m3_rowwise_cpu(&a_f32, m, k);
            let (b_q, sb) = quantize_e4m3_rowwise_cpu(&b_f32, n, k);

            let a_h = client.create_from_slice(e4m3::as_bytes(&a_q));
            let b_h = client.create_from_slice(e4m3::as_bytes(&b_q));
            let sa_h = client.create_from_slice(f32::as_bytes(&sa));
            let sb_h = client.create_from_slice(f32::as_bytes(&sb));
            let out_h = client.empty(m * n * core::mem::size_of::<f32>());

            launch_fp8_tiled_gemm::<f32>(
                &client,
                a_h,
                b_h,
                sa_h,
                sb_h,
                out_h.clone(),
                m,
                n,
                k,
                wm_tiles,
                true,
            );
            sync_client(&client);
            let bytes = client.read_one_unchecked(out_h);
            let actual = f32::from_bytes(&bytes);
            let expected = cpu_ref_fp8_unscaled(&a_q, &b_q, Some(&sa), Some(&sb), m, n, k);
            let metrics = compare_accuracy(&expected, actual);
            println!(
                "  multi-tile ({m}x{n}x{k}, wm={wm_tiles}) unscaled FP8: max_abs={:.3e}, mae={:.3e}, cos={:.9}",
                metrics.max_abs, metrics.mae, metrics.cosine
            );
            assert!(
                metrics.max_abs <= 1e-5,
                "multi-tile ({m}x{n}x{k}) unscaled FP8 parity failed: max_abs={}",
                metrics.max_abs
            );
        }

        // Scaled MXFP8 (e4m3 + ue8m0, block-32)
        {
            let (a_q, sa) = quantize_mxfp8_block32_cpu(&a_f32, m, k);
            let (b_q, sb) = quantize_mxfp8_block32_cpu(&b_f32, n, k);

            let a_h = client.create_from_slice(e4m3::as_bytes(&a_q));
            let b_h = client.create_from_slice(e4m3::as_bytes(&b_q));
            let sa_h = client.create_from_slice(ue8m0::as_bytes(&sa));
            let sb_h = client.create_from_slice(ue8m0::as_bytes(&sb));
            let out_h = client.empty(m * n * core::mem::size_of::<f32>());

            launch_mxfp8_tiled_gemm::<f32>(
                &client,
                a_h,
                b_h,
                sa_h,
                sb_h,
                out_h.clone(),
                m,
                n,
                k,
                wm_tiles,
            );
            sync_client(&client);
            let bytes = client.read_one_unchecked(out_h);
            let actual = f32::from_bytes(&bytes);
            let expected = cpu_ref_mxfp8(&a_q, &sa, &b_q, &sb, m, n, k);
            let metrics = compare_accuracy(&expected, actual);
            println!(
                "  multi-tile ({m}x{n}x{k}, wm={wm_tiles}) scaled MXFP8: max_abs={:.3e}, mae={:.3e}, cos={:.9}",
                metrics.max_abs, metrics.mae, metrics.cosine
            );
            assert!(
                metrics.max_abs <= 1e-5,
                "multi-tile ({m}x{n}x{k}) scaled MXFP8 parity failed: max_abs={}",
                metrics.max_abs
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: Conversion-Inclusive GEMM vs Burn/cubek BF16 Benchmark + Accuracy
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn cuda_fp8_spike_gemm_vs_bf16_bench() {
    let device = CudaDevice::default();
    let client = CudaRuntime::client(&device);
    let mut rng = SplitMix64::new(0x43B0_BEEF_2026);

    // --- Part A: Accuracy against FP32 reference on realistic LayerNorm activations & Xavier weights ---
    {
        let (m, k, n) = (512usize, 192usize, 576usize);
        let a_f32 = sample_normal_f32(&mut rng, m * k, 1.0);
        let w_std = (1.0_f32 / k as f32).sqrt();
        let b_t_f32 = sample_normal_f32(&mut rng, n * k, w_std);
        let mut b_kn_f32 = vec![0.0_f32; k * n];
        for ni in 0..n {
            for ki in 0..k {
                b_kn_f32[ki * n + ni] = b_t_f32[ni * k + ki];
            }
        }
        let ref_f32 = cpu_ref_f32(&a_f32, &b_t_f32, m, n, k);

        // Burn BF16 matmul
        let a_bf16_host: Vec<bf16> = a_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let b_t_bf16_host: Vec<bf16> = b_t_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let b_kn_bf16_host: Vec<bf16> = b_kn_f32.iter().map(|&v| bf16::from_f32(v)).collect();

        let a_burn = Tensor::<CudaBf16, 2>::from_data(
            TensorData::new(a_bf16_host.clone(), [m, k]),
            &device,
        );
        let b_burn = Tensor::<CudaBf16, 2>::from_data(
            TensorData::new(b_kn_bf16_host, [k, n]),
            &device,
        );
        let c_burn = a_burn.matmul(b_burn);
        <CudaBf16 as Backend>::sync(&device).expect("Burn BF16 sync");
        let c_burn_f32: Vec<f32> = c_burn
            .into_data()
            .to_vec::<bf16>()
            .expect("read bf16")
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let acc_bf16 = compare_accuracy(&ref_f32, &c_burn_f32);

        // Dynamic GPU row-wise FP8 (BF16 -> FP8 quant on GPU + FP8 GEMM -> BF16)
        let a_bf16_h = client.create_from_slice(bf16::as_bytes(&a_bf16_host));
        let b_t_bf16_h = client.create_from_slice(bf16::as_bytes(&b_t_bf16_host));
        let a_fp8_h = client.empty(m * k);
        let b_fp8_h = client.empty(n * k);
        let sa_h = client.empty(m * core::mem::size_of::<f32>());
        let sb_h = client.empty(n * core::mem::size_of::<f32>());
        let out_fp8_h = client.empty(m * n * core::mem::size_of::<bf16>());

        launch_quant_rowwise(&client, a_bf16_h.clone(), a_fp8_h.clone(), sa_h.clone(), m, k);
        launch_quant_rowwise(&client, b_t_bf16_h.clone(), b_fp8_h.clone(), sb_h.clone(), n, k);
        launch_fp8_tiled_gemm::<bf16>(
            &client,
            a_fp8_h,
            b_fp8_h,
            sa_h,
            sb_h,
            out_fp8_h.clone(),
            m,
            n,
            k,
            4,
            true,
        );
        sync_client(&client);
        let fp8_bytes = client.read_one_unchecked(out_fp8_h);
        let fp8_f32: Vec<f32> = bf16::from_bytes(&fp8_bytes)
            .iter()
            .map(|&v| v.to_f32())
            .collect();
        let acc_fp8 = compare_accuracy(&ref_f32, &fp8_f32);

        // Dynamic GPU MXFP8 (BF16 -> MXFP8 block-32 quant on GPU + MXFP8 GEMM -> BF16)
        let a_mx_h = client.empty(m * k);
        let b_mx_h = client.empty(n * k);
        let sa_mx_h = client.empty(m * (k / 32));
        let sb_mx_h = client.empty(n * (k / 32));
        let out_mx_h = client.empty(m * n * core::mem::size_of::<bf16>());

        launch_quant_mxfp8(&client, a_bf16_h, a_mx_h.clone(), sa_mx_h.clone(), m, k);
        launch_quant_mxfp8(&client, b_t_bf16_h, b_mx_h.clone(), sb_mx_h.clone(), n, k);
        launch_mxfp8_tiled_gemm::<bf16>(
            &client,
            a_mx_h,
            b_mx_h,
            sa_mx_h,
            sb_mx_h,
            out_mx_h.clone(),
            m,
            n,
            k,
            4,
        );
        sync_client(&client);
        let mx_bytes = client.read_one_unchecked(out_mx_h);
        let mx_f32: Vec<f32> = bf16::from_bytes(&mx_bytes)
            .iter()
            .map(|&v| v.to_f32())
            .collect();
        let acc_mx = compare_accuracy(&ref_f32, &mx_f32);

        println!("=== Accuracy vs Exact FP32 (M={m}, K={k}, N={n}, N(0,1) acts x Xavier weights) ===");
        println!(
            "  BF16 (Burn/cubek)   : max_abs={:.4e}, mae={:.4e}, cos={:.6}",
            acc_bf16.max_abs, acc_bf16.mae, acc_bf16.cosine
        );
        println!(
            "  FP8  (dyn row-wise) : max_abs={:.4e}, mae={:.4e}, cos={:.6}",
            acc_fp8.max_abs, acc_fp8.mae, acc_fp8.cosine
        );
        println!(
            "  MXFP8 (dyn block-32): max_abs={:.4e}, mae={:.4e}, cos={:.6}",
            acc_mx.max_abs, acc_mx.mae, acc_mx.cosine
        );
        assert!(acc_fp8.cosine > 0.995, "FP8 accuracy degraded: cos={}", acc_fp8.cosine);
        assert!(acc_mx.cosine > 0.995, "MXFP8 accuracy degraded: cos={}", acc_mx.cosine);
    }

    // --- Part B: Synced 2-Run Interleaved Medians across Representative CortexCore Shapes ---
    let shapes: &[(usize, usize, usize)] = &[
        (8192, 192, 576),
        (32768, 192, 576),
        (32768, 192, 192),
        (32768, 256, 1024),
        (16384, 512, 512),
    ];
    let warmup_iters = 8usize;
    let bench_iters = 17usize;

    println!();
    println!("=== Wave 43B GEMM vs Burn/cubek BF16 Benchmark (2-run interleaved medians, us) ===");
    println!(
        "{:<18} | {:>9} | {:>14} | {:>14} | {:>14} | {:>14} | {:>14}",
        "Shape (M,K,N)",
        "BF16 (us)",
        "FP8-Pre (x)",
        "FP8-ActQ (x)",
        "FP8-DynTr (x)",
        "MX-Pre (x)",
        "MX-DynTr (x)"
    );
    println!("{}", "-".repeat(115));

    for &(m, k, n) in shapes {
        // Build deterministic host buffers (reused across runs).
        let a_bf16_host: Vec<bf16> = (0..m * k)
            .map(|i| bf16::from_f32(((i % 251) as f32 - 125.0) * 0.01))
            .collect();
        let b_kn_bf16_host: Vec<bf16> = (0..k * n)
            .map(|i| bf16::from_f32(((i % 239) as f32 - 119.0) * 0.005))
            .collect();
        let b_t_bf16_host: Vec<bf16> = (0..n * k)
            .map(|i| bf16::from_f32(((i % 239) as f32 - 119.0) * 0.005))
            .collect();

        // Burn BF16 tensors
        let a_burn = Tensor::<CudaBf16, 2>::from_data(
            TensorData::new(a_bf16_host.clone(), [m, k]),
            &device,
        );
        let b_burn = Tensor::<CudaBf16, 2>::from_data(
            TensorData::new(b_kn_bf16_host, [k, n]),
            &device,
        );

        // CubeCL handles for FP8 & MXFP8 arms
        let a_bf16_h = client.create_from_slice(bf16::as_bytes(&a_bf16_host));
        let b_t_bf16_h = client.create_from_slice(bf16::as_bytes(&b_t_bf16_host));

        let a_fp8_pre = client.empty(m * k);
        let b_fp8_pre = client.empty(n * k);
        let sa_fp8_pre = client.empty(m * core::mem::size_of::<f32>());
        let sb_fp8_pre = client.empty(n * core::mem::size_of::<f32>());

        let a_fp8_dyn = client.empty(m * k);
        let b_fp8_dyn = client.empty(n * k);
        let sa_fp8_dyn = client.empty(m * core::mem::size_of::<f32>());
        let sb_fp8_dyn = client.empty(n * core::mem::size_of::<f32>());

        let a_mx_pre = client.empty(m * k);
        let b_mx_pre = client.empty(n * k);
        let sa_mx_pre = client.empty(m * (k / 32));
        let sb_mx_pre = client.empty(n * (k / 32));

        let a_mx_dyn = client.empty(m * k);
        let b_mx_dyn = client.empty(n * k);
        let sa_mx_dyn = client.empty(m * (k / 32));
        let sb_mx_dyn = client.empty(n * (k / 32));

        let out_bf16_h = client.empty(m * n * core::mem::size_of::<bf16>());

        // Populate prepacked FP8 & MXFP8 buffers once.
        launch_quant_rowwise(&client, a_bf16_h.clone(), a_fp8_pre.clone(), sa_fp8_pre.clone(), m, k);
        launch_quant_rowwise(&client, b_t_bf16_h.clone(), b_fp8_pre.clone(), sb_fp8_pre.clone(), n, k);
        launch_quant_mxfp8(&client, a_bf16_h.clone(), a_mx_pre.clone(), sa_mx_pre.clone(), m, k);
        launch_quant_mxfp8(&client, b_t_bf16_h.clone(), b_mx_pre.clone(), sb_mx_pre.clone(), n, k);
        sync_client(&client);

        // Warmup all 6 arms (also completes Burn/cubek autotune).
        for _ in 0..warmup_iters {
            let _ = a_burn.clone().matmul(b_burn.clone());
            <CudaBf16 as Backend>::sync(&device).expect("sync");

            launch_fp8_tiled_gemm::<bf16>(
                &client,
                a_fp8_pre.clone(),
                b_fp8_pre.clone(),
                sa_fp8_pre.clone(),
                sb_fp8_pre.clone(),
                out_bf16_h.clone(),
                m,
                n,
                k,
                4,
                false,
            );
            launch_quant_rowwise(&client, a_bf16_h.clone(), a_fp8_dyn.clone(), sa_fp8_dyn.clone(), m, k);
            launch_fp8_tiled_gemm::<bf16>(
                &client,
                a_fp8_dyn.clone(),
                b_fp8_pre.clone(),
                sa_fp8_dyn.clone(),
                sb_fp8_pre.clone(),
                out_bf16_h.clone(),
                m,
                n,
                k,
                4,
                true,
            );
            launch_quant_rowwise(&client, b_t_bf16_h.clone(), b_fp8_dyn.clone(), sb_fp8_dyn.clone(), n, k);
            launch_mxfp8_tiled_gemm::<bf16>(
                &client,
                a_mx_pre.clone(),
                b_mx_pre.clone(),
                sa_mx_pre.clone(),
                sb_mx_pre.clone(),
                out_bf16_h.clone(),
                m,
                n,
                k,
                4,
            );
            launch_quant_mxfp8(&client, a_bf16_h.clone(), a_mx_dyn.clone(), sa_mx_dyn.clone(), m, k);
            launch_quant_mxfp8(&client, b_t_bf16_h.clone(), b_mx_dyn.clone(), sb_mx_dyn.clone(), n, k);
            sync_client(&client);
        }

        // 2 interleaved runs, each collecting `bench_iters` synced timings per arm.
        let mut run_meds = [[0.0_f64; 6]; 2];
        for run_med in &mut run_meds {
            let mut s_bf16 = Vec::with_capacity(bench_iters);
            let mut s_fp8_pre = Vec::with_capacity(bench_iters);
            let mut s_fp8_actq = Vec::with_capacity(bench_iters);
            let mut s_fp8_dyntr = Vec::with_capacity(bench_iters);
            let mut s_mx_pre = Vec::with_capacity(bench_iters);
            let mut s_mx_dyntr = Vec::with_capacity(bench_iters);

            for _ in 0..bench_iters {
                // 0: Burn/cubek BF16 matmul
                <CudaBf16 as Backend>::sync(&device).expect("sync");
                let t0 = Instant::now();
                let c = a_burn.clone().matmul(b_burn.clone());
                <CudaBf16 as Backend>::sync(&device).expect("sync");
                s_bf16.push(t0.elapsed().as_secs_f64() * 1e6);
                drop(c);

                // 1: Arm A1 — Prepacked FP8 GEMM (cached FP8 A + cached FP8 W -> BF16)
                sync_client(&client);
                let t1 = Instant::now();
                launch_fp8_tiled_gemm::<bf16>(
                    &client,
                    a_fp8_pre.clone(),
                    b_fp8_pre.clone(),
                    sa_fp8_pre.clone(),
                    sb_fp8_pre.clone(),
                    out_bf16_h.clone(),
                    m,
                    n,
                    k,
                    4,
                    false,
                );
                sync_client(&client);
                s_fp8_pre.push(t1.elapsed().as_secs_f64() * 1e6);

                // 2: Arm A2 — Inference / cached FP8 W (BF16->FP8 act quant + FP8 GEMM -> BF16)
                sync_client(&client);
                let t2 = Instant::now();
                launch_quant_rowwise(
                    &client,
                    a_bf16_h.clone(),
                    a_fp8_dyn.clone(),
                    sa_fp8_dyn.clone(),
                    m,
                    k,
                );
                launch_fp8_tiled_gemm::<bf16>(
                    &client,
                    a_fp8_dyn.clone(),
                    b_fp8_pre.clone(),
                    sa_fp8_dyn.clone(),
                    sb_fp8_pre.clone(),
                    out_bf16_h.clone(),
                    m,
                    n,
                    k,
                    4,
                    true,
                );
                sync_client(&client);
                s_fp8_actq.push(t2.elapsed().as_secs_f64() * 1e6);

                // 3: Arm B — Dynamic training FP8 (BF16->FP8 act + weight quant + FP8 GEMM -> BF16)
                sync_client(&client);
                let t3 = Instant::now();
                launch_quant_rowwise(
                    &client,
                    a_bf16_h.clone(),
                    a_fp8_dyn.clone(),
                    sa_fp8_dyn.clone(),
                    m,
                    k,
                );
                launch_quant_rowwise(
                    &client,
                    b_t_bf16_h.clone(),
                    b_fp8_dyn.clone(),
                    sb_fp8_dyn.clone(),
                    n,
                    k,
                );
                launch_fp8_tiled_gemm::<bf16>(
                    &client,
                    a_fp8_dyn.clone(),
                    b_fp8_dyn.clone(),
                    sa_fp8_dyn.clone(),
                    sb_fp8_dyn.clone(),
                    out_bf16_h.clone(),
                    m,
                    n,
                    k,
                    4,
                    true,
                );
                sync_client(&client);
                s_fp8_dyntr.push(t3.elapsed().as_secs_f64() * 1e6);

                // 4: Arm C1 — Prepacked MXFP8 (e4m3 + ue8m0 -> BF16)
                sync_client(&client);
                let t4 = Instant::now();
                launch_mxfp8_tiled_gemm::<bf16>(
                    &client,
                    a_mx_pre.clone(),
                    b_mx_pre.clone(),
                    sa_mx_pre.clone(),
                    sb_mx_pre.clone(),
                    out_bf16_h.clone(),
                    m,
                    n,
                    k,
                    4,
                );
                sync_client(&client);
                s_mx_pre.push(t4.elapsed().as_secs_f64() * 1e6);

                // 5: Arm C2 — Dynamic training MXFP8 (BF16->MXFP8 act+weight quant + MXFP8 GEMM -> BF16)
                sync_client(&client);
                let t5 = Instant::now();
                launch_quant_mxfp8(
                    &client,
                    a_bf16_h.clone(),
                    a_mx_dyn.clone(),
                    sa_mx_dyn.clone(),
                    m,
                    k,
                );
                launch_quant_mxfp8(
                    &client,
                    b_t_bf16_h.clone(),
                    b_mx_dyn.clone(),
                    sb_mx_dyn.clone(),
                    n,
                    k,
                );
                launch_mxfp8_tiled_gemm::<bf16>(
                    &client,
                    a_mx_dyn.clone(),
                    b_mx_dyn.clone(),
                    sa_mx_dyn.clone(),
                    sb_mx_dyn.clone(),
                    out_bf16_h.clone(),
                    m,
                    n,
                    k,
                    4,
                );
                sync_client(&client);
                s_mx_dyntr.push(t5.elapsed().as_secs_f64() * 1e6);
            }

            *run_med = [
                median_us(&mut s_bf16),
                median_us(&mut s_fp8_pre),
                median_us(&mut s_fp8_actq),
                median_us(&mut s_fp8_dyntr),
                median_us(&mut s_mx_pre),
                median_us(&mut s_mx_dyntr),
            ];
        }

        let avg = [
            0.5 * (run_meds[0][0] + run_meds[1][0]),
            0.5 * (run_meds[0][1] + run_meds[1][1]),
            0.5 * (run_meds[0][2] + run_meds[1][2]),
            0.5 * (run_meds[0][3] + run_meds[1][3]),
            0.5 * (run_meds[0][4] + run_meds[1][4]),
            0.5 * (run_meds[0][5] + run_meds[1][5]),
        ];
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let bf16_tflops = flops / (avg[0] * 1e6);
        let fp8_pre_tflops = flops / (avg[1] * 1e6);

        println!(
            "{:<18} | {:>9.1} | {:>6.1} ({:>4.2}x) | {:>6.1} ({:>4.2}x) | {:>6.1} ({:>4.2}x) | {:>6.1} ({:>4.2}x) | {:>6.1} ({:>4.2}x)",
            format!("({m},{k},{n})"),
            avg[0],
            avg[1],
            avg[0] / avg[1],
            avg[2],
            avg[0] / avg[2],
            avg[3],
            avg[0] / avg[3],
            avg[4],
            avg[0] / avg[4],
            avg[5],
            avg[0] / avg[5],
        );
        println!(
            "  run1/run2 us: BF16={:.1}/{:.1} ({:.1} TF/s), FP8-Pre={:.1}/{:.1} ({:.1} TF/s), ActQ={:.1}/{:.1}, DynTr={:.1}/{:.1}, MX-Pre={:.1}/{:.1}, MX-Dyn={:.1}/{:.1}",
            run_meds[0][0],
            run_meds[1][0],
            bf16_tflops,
            run_meds[0][1],
            run_meds[1][1],
            fp8_pre_tflops,
            run_meds[0][2],
            run_meds[1][2],
            run_meds[0][3],
            run_meds[1][3],
            run_meds[0][4],
            run_meds[1][4],
            run_meds[0][5],
            run_meds[1][5],
        );
    }
}
