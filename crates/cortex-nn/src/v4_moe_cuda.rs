//! Wave 34B: Fused CubeCL `#[cube]` CUDA kernels for `V4MoeFfn` / `V4MoeModel`:
//!
//! 1. **Fused Sparse MoE Top-K Routing (`try_fused_moe_routing`)**:
//!    Replaces ~17 Burn ops + `[T, K, K]` 3D pairwise tie-break materialization per layer with
//!    fused FP32 `sigmoid + routing_bias + exact lowest-index tie-breaking Top-K + unbiased
//!    score normalization + exact device-resident `counts_dev: [K]` (F32)` forward and 1-launch
//!    analytic backward (`d_weights -> d_logits`, exact `denom <= 1e-20` clamp derivative).
//!    Supports `1 <= K <= 32, 1 <= top_k <= 8`, optional `routing_bias: [K]` (F32), and
//!    optional `mask: [T]` (`F32` or `BF16`), across `Autodiff<Cuda>`, `Cuda`, and `Cuda<bf16>`.
//!
//! 2. **Fused Interleaved `gate_up` MoE Weighted-SwiGLU (`try_fused_moe_weighted_swiglu_interleaved`)**:
//!    Consumes a single concatenated `gate_up: [T, E, 2*e_ff]` GEMM output (`[gate | up]` per
//!    expert row), eliminating `2*(K+1)` weight slices, 1 `Tensor::cat`, 1 BF16 weight cast,
//!    and merging the separate `gate` and `up` GEMMs into 1 GEMM (both fwd and bwd).

use core::any::{Any, TypeId};
#[cfg(test)]
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use burn_autodiff::Autodiff;
use burn_autodiff::checkpoint::base::Checkpointer;
use burn_autodiff::checkpoint::strategy::NoCheckpointing;
use burn_autodiff::grads::Gradients;
use burn_autodiff::ops::{Backward, Ops, OpsKind};
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Tensor, TensorPrimitive, bf16};
use burn_cubecl::CubeBackend;
use burn_cubecl::fusion::FusionCubeRuntime;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
use burn_cubecl::tensor::CubeTensor;
use burn_cuda::{Cuda, CudaDevice};
use burn_fusion::FusionTensor;
use burn_fusion::stream::{Operation, OperationStreams};
use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};
use burn_tensor::{DType, Shape};
use cubecl::cuda::CudaRuntime;
use cubecl::prelude::*;

type InnerCuda = CubeBackend<CudaRuntime, f32, i32, u8>;
type CudaRt = FusionCubeRuntime<CudaRuntime>;
type AdCuda = Autodiff<Cuda, NoCheckpointing>;
type CudaBf16 = Cuda<bf16, i32>;

const ROUTING_BLOCK_SIZE: usize = 128;
const ROUTING_NUM_WARPS: usize = ROUTING_BLOCK_SIZE / 32;
const ROUTING_MAX_BLOCKS: usize = 64;
const ROUTING_MIN_DENOM: f32 = 1e-20_f32;
const ROUTING_INV_MIN_DENOM: f32 = 1.0e20_f32;

#[cfg(test)]
static ENABLE_FUSED_MOE_ROUTING: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_FUSED_MOE_INTERLEAVED_GU: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_W35D_SKIP_ZERO_BWD: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_W35D_SPLIT_K_MOE: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_W35D_SPARSE_GROUPED_BF16: AtomicBool = AtomicBool::new(true);
/// Bitmask for Wave 36A A/B toggles (active_bits dropped after RTX 5070 Ti A/B showed 0.92x-1.01x):
/// - bit 0 (1): Packed QKV in `V4MoeTransformerBlock`
/// - bit 1 (2): Fused expert weight pack+cast (`try_fused_pack_routed_weights_bf16`)
pub(crate) const W36A_DEFAULT_MODE: u8 = 3;
#[cfg(test)]
static WAVE36A_MODE: AtomicU8 = AtomicU8::new(W36A_DEFAULT_MODE);

/// Bitmask for Wave 38B A/B toggles in `V4MoeModel` (Wave 35C outside-trunk & policy-head parity):
/// - bit 0 (1): `try_fused_extract_row0` (value head & Smolgen `h0`)
/// - bit 1 (2): `try_fused_smolgen_blend` (AMP-BF16 & pure-BF16)
/// - bit 2 (4): `try_fused_gather_pair_add` (policy head dual-gather+add)
/// - bit 3 (8): `try_fused_policy_cross_attn` (policy head rectangular cross-attn)
pub(crate) const W38B_ROW0_BIT: u8 = 1;
pub(crate) const W38B_SMOLGEN_BIT: u8 = 2;
pub(crate) const W38B_GATHER_BIT: u8 = 4;
pub(crate) const W38B_XATTN_BIT: u8 = 8;
pub(crate) const W38B_ROW0_SMOLGEN_MASK: u8 = W38B_ROW0_BIT | W38B_SMOLGEN_BIT;
pub(crate) const W38B_POLICY_MASK: u8 = W38B_GATHER_BIT | W38B_XATTN_BIT;
pub(crate) const W38B_DEFAULT_MASK: u8 = W38B_ROW0_SMOLGEN_MASK | W38B_POLICY_MASK;
#[cfg(test)]
static WAVE38B_MASK: AtomicU8 = AtomicU8::new(W38B_DEFAULT_MASK);
#[cfg(test)]
static ENABLE_W39D_UNPERM_VEC: AtomicBool = AtomicBool::new(true);

#[cfg(test)]
pub(crate) fn set_wave39d_unperm_vec(enabled: bool) {
    ENABLE_W39D_UNPERM_VEC.store(enabled, Ordering::Relaxed);
}

#[cfg(test)]
#[inline]
fn w39d_unperm_vec_enabled() -> bool {
    ENABLE_W39D_UNPERM_VEC.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn set_wave36a_mode(mode: u8) {
    WAVE36A_MODE.store(mode & 3, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn set_wave38b_mask(mask: u8) {
    WAVE38B_MASK.store(mask & 0xF, Ordering::Relaxed);
}

#[inline]
pub(crate) fn w38b_row0_enabled() -> bool {
    #[cfg(test)]
    {
        (WAVE38B_MASK.load(Ordering::Relaxed) & W38B_ROW0_BIT) != 0
    }
    #[cfg(not(test))]
    {
        (W38B_DEFAULT_MASK & W38B_ROW0_BIT) != 0
    }
}

#[inline]
pub(crate) fn w38b_smolgen_blend_enabled() -> bool {
    #[cfg(test)]
    {
        (WAVE38B_MASK.load(Ordering::Relaxed) & W38B_SMOLGEN_BIT) != 0
    }
    #[cfg(not(test))]
    {
        (W38B_DEFAULT_MASK & W38B_SMOLGEN_BIT) != 0
    }
}

#[inline]
pub(crate) fn w38b_gather_enabled() -> bool {
    #[cfg(test)]
    {
        (WAVE38B_MASK.load(Ordering::Relaxed) & W38B_GATHER_BIT) != 0
    }
    #[cfg(not(test))]
    {
        (W38B_DEFAULT_MASK & W38B_GATHER_BIT) != 0
    }
}

#[inline]
pub(crate) fn w38b_xattn_enabled() -> bool {
    #[cfg(test)]
    {
        (WAVE38B_MASK.load(Ordering::Relaxed) & W38B_XATTN_BIT) != 0
    }
    #[cfg(not(test))]
    {
        (W38B_DEFAULT_MASK & W38B_XATTN_BIT) != 0
    }
}

#[inline]
pub(crate) fn w36a_packed_qkv_enabled() -> bool {
    #[cfg(test)]
    {
        (WAVE36A_MODE.load(Ordering::Relaxed) & 1) != 0
    }
    #[cfg(not(test))]
    {
        (W36A_DEFAULT_MODE & 1) != 0
    }
}

#[inline]
pub(crate) fn w36a_pack_weights_enabled() -> bool {
    #[cfg(test)]
    {
        (WAVE36A_MODE.load(Ordering::Relaxed) & 2) != 0
    }
    #[cfg(not(test))]
    {
        (W36A_DEFAULT_MODE & 2) != 0
    }
}

#[cfg(test)]
pub(crate) fn set_wave34b_switches(fused_routing: bool, interleaved_gu: bool) {
    ENABLE_FUSED_MOE_ROUTING.store(fused_routing, Ordering::Relaxed);
    ENABLE_FUSED_MOE_INTERLEAVED_GU.store(interleaved_gu, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn set_wave35d_switches(
    skip_zero_bwd: bool,
    split_k_moe: bool,
    sparse_grouped_bf16: bool,
) {
    ENABLE_W35D_SKIP_ZERO_BWD.store(skip_zero_bwd, Ordering::Relaxed);
    ENABLE_W35D_SPLIT_K_MOE.store(split_k_moe, Ordering::Relaxed);
    ENABLE_W35D_SPARSE_GROUPED_BF16.store(sparse_grouped_bf16, Ordering::Relaxed);
}

#[inline]
fn skip_zero_bwd_enabled() -> bool {
    #[cfg(test)]
    {
        ENABLE_W35D_SKIP_ZERO_BWD.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
pub(crate) fn split_k_moe_enabled() -> bool {
    #[cfg(test)]
    {
        ENABLE_W35D_SPLIT_K_MOE.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
pub(crate) fn sparse_grouped_bf16_enabled() -> bool {
    #[cfg(test)]
    {
        ENABLE_W35D_SPARSE_GROUPED_BF16.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn fused_routing_enabled() -> bool {
    #[cfg(test)]
    {
        ENABLE_FUSED_MOE_ROUTING.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
pub(crate) fn fused_interleaved_gu_enabled() -> bool {
    #[cfg(test)]
    {
        ENABLE_FUSED_MOE_INTERLEAVED_GU.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn try_cast<Src: 'static, Dst: 'static>(v: Src) -> Result<Dst, Src> {
    let mut slot = Some(v);
    if let Some(dst) = (&mut slot as &mut dyn Any).downcast_mut::<Option<Dst>>() {
        Ok(dst.take().unwrap())
    } else {
        Err(slot.unwrap())
    }
}

#[inline]
fn pick_row_vec_size(row_len: usize, dt: DType) -> usize {
    let max_vs = match dt {
        DType::BF16 | DType::F16 => 8,
        _ => 4,
    };
    if row_len.is_multiple_of(max_vs) {
        max_vs
    } else if row_len.is_multiple_of(4) {
        4
    } else if row_len.is_multiple_of(2) {
        2
    } else {
        1
    }
}

#[inline]
fn routing_sel_mode(k: usize, top_k: usize) -> u32 {
    if top_k >= k {
        0
    } else if top_k == 1 {
        1
    } else if top_k == 2 {
        2
    } else {
        3
    }
}

// ============================================================================
// Kernel #1: Fused Sparse MoE Top-K Routing Forward + Counts Reduction + Bwd
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if, clippy::manual_div_ceil)]
fn moe_routing_fwd_w36a_v2_kernel<M: Float>(
    logits: &Array<f32>,
    routing_bias: &Array<f32>,
    mask: &Array<M>,
    weights: &mut Array<f32>,
    counts_out: &mut Array<f32>,
    sel_bits_out: &mut Array<u32>,
    t_len: usize,
    k: usize,
    top_k: usize,
    #[comptime] has_bias: bool,
    #[comptime] has_mask: bool,
    #[comptime] save_sel: bool,
    #[comptime] sel_mode: u32,
    #[define(M)] _mask_dt: StorageType,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let block_id = CUBE_POS_X as usize;
    let grid_blocks = CUBE_COUNT_X as usize;
    let block_size = CUBE_DIM_X as usize;
    let stride = grid_blocks * block_size;
    let total_iters = (t_len + stride - 1usize) / stride;

    let mut s_bias = SharedMemory::<f32>::new(comptime!(if has_bias { 32usize } else { 1usize }));
    if comptime!(has_bias) {
        if tid < k {
            s_bias[tid] = routing_bias[tid];
        }
        sync_cube();
    }

    // Score scratch only materialized for general `top_k >= 3` or `top_k >= k` modes.
    let mut s_scores = SharedMemory::<f32>::new(comptime!(if sel_mode == 0 || sel_mode == 3 {
        ROUTING_BLOCK_SIZE * 32usize
    } else {
        1usize
    }));
    let mut s_warp_counts = SharedMemory::<u32>::new(comptime!(ROUTING_NUM_WARPS * 32usize));

    // Lane `ek` (for ek < k) owns this warp's running integer count for expert `ek`.
    let mut my_k_count = 0u32;

    let mut iter = 0usize;
    while iter < total_iters {
        let t_idx = iter * stride + block_id * block_size + tid;
        let mut sel_bits = 0u32;

        if t_idx < t_len {
            let row_base = t_idx * k;
            let mut valid = true;
            if comptime!(has_mask) {
                valid = f32::cast_from(mask[t_idx]) > 0.0f32;
            }

            if !valid {
                let mut j = 0usize;
                while j < k {
                    weights[row_base + j] = 0.0f32;
                    j += 1usize;
                }
            } else if comptime!(sel_mode == 2) {
                // Primary fast path: exact Top-2 with lowest-index tie-breaking in registers.
                let mut best0 = f32::new(0.0_f32);
                let mut best1 = f32::new(0.0_f32);
                let mut idx0 = k;
                let mut idx1 = k;
                let mut s0 = f32::new(0.0_f32);
                let mut s1 = f32::new(0.0_f32);

                let mut j = 0usize;
                while j < k {
                    let z = logits[row_base + j];
                    let s = 1.0f32 / (1.0f32 + (0.0f32 - z).exp());
                    let b = if comptime!(has_bias) { s + s_bias[j] } else { s };
                    if idx0 == k || b > best0 {
                        best1 = best0;
                        idx1 = idx0;
                        s1 = s0;
                        best0 = b;
                        idx0 = j;
                        s0 = s;
                    } else if idx1 == k || b > best1 {
                        best1 = b;
                        idx1 = j;
                        s1 = s;
                    }
                    j += 1usize;
                }

                sel_bits = (1u32 << (idx0 as u32)) | (1u32 << (idx1 as u32));
                let denom = (s0 + s1).max(ROUTING_MIN_DENOM);
                let inv_d = 1.0f32 / denom;
                let w0 = s0 * inv_d;
                let w1 = s1 * inv_d;

                let mut j2 = 0usize;
                while j2 < k {
                    let mut w = f32::new(0.0_f32);
                    if j2 == idx0 {
                        w = w0;
                    } else if j2 == idx1 {
                        w = w1;
                    }
                    weights[row_base + j2] = w;
                    j2 += 1usize;
                }
            } else if comptime!(sel_mode == 1) {
                // Exact Top-1 with lowest-index tie-breaking in registers.
                let mut best0 = f32::new(0.0_f32);
                let mut idx0 = k;
                let mut s0 = f32::new(0.0_f32);

                let mut j = 0usize;
                while j < k {
                    let z = logits[row_base + j];
                    let s = 1.0f32 / (1.0f32 + (0.0f32 - z).exp());
                    let b = if comptime!(has_bias) { s + s_bias[j] } else { s };
                    if idx0 == k || b > best0 {
                        best0 = b;
                        idx0 = j;
                        s0 = s;
                    }
                    j += 1usize;
                }

                sel_bits = 1u32 << (idx0 as u32);
                let w0 = s0 / s0.max(ROUTING_MIN_DENOM);
                let mut j2 = 0usize;
                while j2 < k {
                    let mut w = f32::new(0.0_f32);
                    if j2 == idx0 {
                        w = w0;
                    }
                    weights[row_base + j2] = w;
                    j2 += 1usize;
                }
            } else if comptime!(sel_mode == 0) {
                // `top_k >= k`: all `k` experts selected.
                let sm_base = tid * 32usize;
                let mut denom = f32::new(0.0_f32);
                let mut j = 0usize;
                while j < k {
                    let z = logits[row_base + j];
                    let s = 1.0f32 / (1.0f32 + (0.0f32 - z).exp());
                    s_scores[sm_base + j] = s;
                    denom += s;
                    sel_bits |= 1u32 << (j as u32);
                    j += 1usize;
                }
                let inv_d = 1.0f32 / denom.max(ROUTING_MIN_DENOM);
                let mut j2 = 0usize;
                while j2 < k {
                    weights[row_base + j2] = s_scores[sm_base + j2] * inv_d;
                    j2 += 1usize;
                }
            } else {
                // General `3 <= top_k < k` (`k <= 32, top_k <= 8`), 1 sigmoid pass + exact Top-K.
                // Wave 36A: sum `denom` in ascending expert-index order after selection (matching
                // `moe_routing_bwd_kernel`) so the `1e-20` clamp boundary never flips fwd vs bwd.
                let sm_base = tid * 32usize;
                let mut j = 0usize;
                while j < k {
                    let z = logits[row_base + j];
                    s_scores[sm_base + j] = 1.0f32 / (1.0f32 + (0.0f32 - z).exp());
                    j += 1usize;
                }

                let mut step = 0usize;
                while step < top_k {
                    let mut best_val = f32::new(0.0_f32);
                    let mut best_idx = k;
                    let mut c = 0usize;
                    while c < k {
                        if (sel_bits & (1u32 << (c as u32))) == 0u32 {
                            let s = s_scores[sm_base + c];
                            let b = if comptime!(has_bias) { s + s_bias[c] } else { s };
                            if best_idx == k || b > best_val {
                                best_val = b;
                                best_idx = c;
                            }
                        }
                        c += 1usize;
                    }
                    sel_bits |= 1u32 << (best_idx as u32);
                    step += 1usize;
                }

                let mut denom = f32::new(0.0_f32);
                let mut j_sum = 0usize;
                while j_sum < k {
                    if (sel_bits & (1u32 << (j_sum as u32))) != 0u32 {
                        denom += s_scores[sm_base + j_sum];
                    }
                    j_sum += 1usize;
                }

                let inv_d = 1.0f32 / denom.max(ROUTING_MIN_DENOM);
                let mut j2 = 0usize;
                while j2 < k {
                    let mut w = f32::new(0.0_f32);
                    if (sel_bits & (1u32 << (j2 as u32))) != 0u32 {
                        w = s_scores[sm_base + j2] * inv_d;
                    }
                    weights[row_base + j2] = w;
                    j2 += 1usize;
                }
            }

            if comptime!(save_sel) {
                sel_bits_out[t_idx] = sel_bits;
            }
        }

        // Warp-uniform count reduction across all 32 lanes (0 atomics, exact integers).
        let mut ek = 0u32;
        while (ek as usize) < k {
            let bit = (sel_bits >> ek) & 1u32;
            let w_cnt = plane_sum(bit);
            if lane == (ek as usize) {
                my_k_count += w_cnt;
            }
            ek += 1u32;
        }

        iter += 1usize;
    }

    if lane < k {
        s_warp_counts[warp * 32usize + lane] = my_k_count;
    }
    sync_cube();

    if warp == 0usize && lane < k {
        let mut block_sum = 0u32;
        let mut w = 0usize;
        while w < ROUTING_NUM_WARPS {
            block_sum += s_warp_counts[w * 32usize + lane];
            w += 1usize;
        }
        counts_out[block_id * k + lane] = f32::cast_from(block_sum);
    }
}

#[cube(launch_unchecked)]
fn moe_routing_counts_stage2_kernel(
    partials: &Array<f32>,
    counts_dev: &mut Array<f32>,
    num_blocks: usize,
    k: usize,
) {
    let col = UNIT_POS_X as usize;
    if col >= k {
        terminate!();
    }
    let mut acc = f32::new(0.0_f32);
    let mut b = 0usize;
    while b < num_blocks {
        acc += partials[b * k + col];
        b += 1usize;
    }
    counts_dev[col] = acc;
}

#[cube(launch_unchecked)]
#[allow(clippy::collapsible_if)]
fn moe_routing_bwd_kernel(
    logits: &Array<f32>,
    sel_bits_in: &Array<u32>,
    d_weights: &Array<f32>,
    d_logits: &mut Array<f32>,
    t_len: usize,
    k: usize,
    #[comptime] is_top2: bool,
) {
    let t_idx = ABSOLUTE_POS;
    if t_idx >= t_len {
        terminate!();
    }
    let row_base = t_idx * k;
    let bits = sel_bits_in[t_idx];
    if bits == 0u32 {
        let mut j = 0usize;
        while j < k {
            d_logits[row_base + j] = 0.0f32;
            j += 1usize;
        }
        terminate!();
    }

    if comptime!(is_top2) {
        // Register-only fast path for exact Top-2: zero SMEM, single write per output element.
        let mut idx0 = k;
        let mut idx1 = k;
        let mut j = 0usize;
        while j < k {
            if (bits & (1u32 << (j as u32))) != 0u32 {
                if idx0 == k {
                    idx0 = j;
                } else {
                    idx1 = j;
                }
            } else {
                d_logits[row_base + j] = 0.0f32;
            }
            j += 1usize;
        }
        let z0 = logits[row_base + idx0];
        let z1 = logits[row_base + idx1];
        let s0 = 1.0f32 / (1.0f32 + (0.0f32 - z0).exp());
        let s1 = 1.0f32 / (1.0f32 + (0.0f32 - z1).exp());
        let dw0 = d_weights[row_base + idx0];
        let dw1 = d_weights[row_base + idx1];
        let denom = s0 + s1;
        if denom > ROUTING_MIN_DENOM {
            let inv_d = 1.0f32 / denom;
            let w0 = s0 * inv_d;
            let w1 = s1 * inv_d;
            let dot_w = dw0 * w0 + dw1 * w1;
            d_logits[row_base + idx0] = (dw0 - dot_w) * w0 * (1.0f32 - s0);
            d_logits[row_base + idx1] = (dw1 - dot_w) * w1 * (1.0f32 - s1);
        } else {
            d_logits[row_base + idx0] = dw0 * (s0 * ROUTING_INV_MIN_DENOM) * (1.0f32 - s0);
            d_logits[row_base + idx1] = dw1 * (s1 * ROUTING_INV_MIN_DENOM) * (1.0f32 - s1);
        }
    } else {
        // General path (`top_k == 1`, `3..=8`, or `top_k >= k`): stash `s_j` in `d_logits` on pass 1.
        let mut denom = f32::new(0.0_f32);
        let mut j = 0usize;
        while j < k {
            if (bits & (1u32 << (j as u32))) != 0u32 {
                let z = logits[row_base + j];
                let s = 1.0f32 / (1.0f32 + (0.0f32 - z).exp());
                denom += s;
                d_logits[row_base + j] = s;
            } else {
                d_logits[row_base + j] = 0.0f32;
            }
            j += 1usize;
        }
        if denom > ROUTING_MIN_DENOM {
            let inv_d = 1.0f32 / denom;
            let mut dot_w = f32::new(0.0_f32);
            let mut j1 = 0usize;
            while j1 < k {
                if (bits & (1u32 << (j1 as u32))) != 0u32 {
                    let s = d_logits[row_base + j1];
                    dot_w += d_weights[row_base + j1] * (s * inv_d);
                }
                j1 += 1usize;
            }
            let mut j2 = 0usize;
            while j2 < k {
                if (bits & (1u32 << (j2 as u32))) != 0u32 {
                    let s = d_logits[row_base + j2];
                    let dw = d_weights[row_base + j2];
                    d_logits[row_base + j2] = (dw - dot_w) * (s * inv_d) * (1.0f32 - s);
                }
                j2 += 1usize;
            }
        } else {
            let mut j2 = 0usize;
            while j2 < k {
                if (bits & (1u32 << (j2 as u32))) != 0u32 {
                    let s = d_logits[row_base + j2];
                    let dw = d_weights[row_base + j2];
                    d_logits[row_base + j2] = dw * (s * ROUTING_INV_MIN_DENOM) * (1.0f32 - s);
                }
                j2 += 1usize;
            }
        }
    }
}

#[derive(Debug)]
struct MoeRoutingFwdOp {
    logits: TensorIr,
    routing_bias: Option<TensorIr>,
    mask: Option<TensorIr>,
    weights: TensorIr,
    counts: TensorIr,
    sel_bits: Option<TensorIr>,
    top_k: usize,
}

impl Operation<CudaRt> for MoeRoutingFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let logits = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.logits));
        let bias = self
            .routing_bias
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCuda>(ir)));
        let mask = self
            .mask
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCuda>(ir)));

        let t_len = self.logits.shape[0];
        let k = self.logits.shape[1];
        let client = logits.client.clone();
        let device = logits.device.clone();

        let weights = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            self.weights.shape.clone(),
            DType::F32,
        );
        let counts = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            self.counts.shape.clone(),
            DType::F32,
        );
        let sel_bits = self.sel_bits.as_ref().map(|ir| {
            empty_device_contiguous_dtype(client.clone(), device.clone(), ir.shape.clone(), DType::U32)
        });

        if t_len > 0 && k > 0 {
            let num_blocks = t_len.div_ceil(512).clamp(1, ROUTING_MAX_BLOCKS);
            let sel_mode = routing_sel_mode(k, self.top_k);
            let mask_dt = mask.as_ref().map(|m| m.dtype).unwrap_or(DType::F32);

            let dummy_f32 = || {
                empty_device_contiguous_dtype(
                    client.clone(),
                    device.clone(),
                    Shape::from([1]),
                    DType::F32,
                )
            };
            let dummy_u32 = || {
                empty_device_contiguous_dtype(
                    client.clone(),
                    device.clone(),
                    Shape::from([1]),
                    DType::U32,
                )
            };

            let bias_t = bias.unwrap_or_else(dummy_f32);
            let mask_t = mask.unwrap_or_else(dummy_f32);
            let sel_arg = sel_bits
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy_u32().into_array_arg());

            let cube_dim = CubeDim::new_1d(ROUTING_BLOCK_SIZE as u32);
            let cube_count = CubeCount::Static(num_blocks as u32, 1, 1);

            if num_blocks == 1 {
                unsafe {
                    moe_routing_fwd_w36a_v2_kernel::launch_unchecked(
                        &client,
                        cube_count,
                        cube_dim,
                        logits.into_array_arg(),
                        bias_t.into_array_arg(),
                        mask_t.into_array_arg(),
                        weights.clone().into_array_arg(),
                        counts.clone().into_array_arg(),
                        sel_arg,
                        t_len,
                        k,
                        self.top_k,
                        self.routing_bias.is_some(),
                        self.mask.is_some(),
                        sel_bits.is_some(),
                        sel_mode,
                        mask_dt.into(),
                    );
                }
            } else {
                let partials: CubeTensor<CudaRuntime> = empty_device_contiguous_dtype(
                    client.clone(),
                    device.clone(),
                    Shape::from([num_blocks, k]),
                    DType::F32,
                );
                unsafe {
                    moe_routing_fwd_w36a_v2_kernel::launch_unchecked(
                        &client,
                        cube_count,
                        cube_dim,
                        logits.into_array_arg(),
                        bias_t.into_array_arg(),
                        mask_t.into_array_arg(),
                        weights.clone().into_array_arg(),
                        partials.clone().into_array_arg(),
                        sel_arg,
                        t_len,
                        k,
                        self.top_k,
                        self.routing_bias.is_some(),
                        self.mask.is_some(),
                        sel_bits.is_some(),
                        sel_mode,
                        mask_dt.into(),
                    );
                    moe_routing_counts_stage2_kernel::launch_unchecked(
                        &client,
                        CubeCount::Static(1, 1, 1),
                        CubeDim::new_1d(32),
                        partials.into_array_arg(),
                        counts.clone().into_array_arg(),
                        num_blocks,
                        k,
                    );
                }
            }
        }

        handles.register_float_tensor::<InnerCuda>(&self.weights.id, weights);
        handles.register_float_tensor::<InnerCuda>(&self.counts.id, counts);
        if let (Some(ir), Some(t)) = (&self.sel_bits, sel_bits) {
            handles.register_int_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

#[derive(Debug)]
struct MoeRoutingBwdOp {
    logits: TensorIr,
    sel_bits: TensorIr,
    d_weights: TensorIr,
    d_logits: TensorIr,
    top_k: usize,
}

impl Operation<CudaRt> for MoeRoutingBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let logits = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.logits));
        let sel_bits = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.sel_bits));
        let d_weights = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.d_weights));

        let t_len = self.logits.shape[0];
        let k = self.logits.shape[1];
        let d_logits = empty_device_contiguous_dtype(
            logits.client.clone(),
            logits.device.clone(),
            self.d_logits.shape.clone(),
            DType::F32,
        );

        if t_len > 0 && k > 0 {
            let is_top2 = self.top_k == 2 && k > 2;
            let cube_dim = CubeDim::new_1d(128);
            let cube_count = CubeCount::Static(t_len.div_ceil(128) as u32, 1, 1);
            unsafe {
                moe_routing_bwd_kernel::launch_unchecked(
                    &d_logits.client,
                    cube_count,
                    cube_dim,
                    logits.into_array_arg(),
                    sel_bits.into_array_arg(),
                    d_weights.into_array_arg(),
                    d_logits.clone().into_array_arg(),
                    t_len,
                    k,
                    is_top2,
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.d_logits.id, d_logits);
    }
}

fn cuda_moe_routing_fwd(
    logits: FusionTensor<CudaRt>,
    routing_bias: Option<FusionTensor<CudaRt>>,
    mask: Option<FusionTensor<CudaRt>>,
    top_k: usize,
    save_sel: bool,
) -> (
    FusionTensor<CudaRt>,
    FusionTensor<CudaRt>,
    Option<FusionTensor<CudaRt>>,
) {
    let client = logits.client.clone();
    let shape = logits.shape.clone();
    let t_len = shape[0];
    let k = shape[1];

    let mut streams = OperationStreams::default();
    streams.tensor(&logits);
    if let Some(ref b) = routing_bias {
        streams.tensor(b);
    }
    if let Some(ref m) = mask {
        streams.tensor(m);
    }

    let l_ir = logits.into_ir();
    let b_ir = routing_bias.map(|b| b.into_ir());
    let m_ir = mask.map(|m| m.into_ir());

    let w_ir = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
    let c_ir = TensorIr::uninit(client.create_empty_handle(), Shape::from([k]), DType::F32);
    let sel_ir = save_sel
        .then(|| TensorIr::uninit(client.create_empty_handle(), Shape::from([t_len]), DType::U32));

    let mut inputs = Vec::with_capacity(3);
    inputs.push(l_ir.clone());
    if let Some(ref b) = b_ir {
        inputs.push(b.clone());
    }
    if let Some(ref m) = m_ir {
        inputs.push(m.clone());
    }

    let mut outputs = Vec::with_capacity(3);
    outputs.push(w_ir.clone());
    outputs.push(c_ir.clone());
    if let Some(ref s) = sel_ir {
        outputs.push(s.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new("v4_moe_routing_fwd", &inputs, &outputs));
    let op = MoeRoutingFwdOp {
        logits: l_ir,
        routing_bias: b_ir,
        mask: m_ir,
        weights: w_ir,
        counts: c_ir,
        sel_bits: sel_ir,
        top_k,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let weights = outs.next().unwrap();
    let counts = outs.next().unwrap();
    let sel = if save_sel { outs.next() } else { None };
    (weights, counts, sel)
}

fn cuda_moe_routing_bwd(
    logits: FusionTensor<CudaRt>,
    sel_bits: FusionTensor<CudaRt>,
    d_weights: FusionTensor<CudaRt>,
    top_k: usize,
) -> FusionTensor<CudaRt> {
    let client = logits.client.clone();
    let shape = logits.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&logits);
    streams.tensor(&sel_bits);
    streams.tensor(&d_weights);

    let l_ir = logits.into_ir();
    let s_ir = sel_bits.into_ir();
    let dw_ir = d_weights.into_ir();
    let dl_ir = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_moe_routing_bwd",
        &[l_ir.clone(), s_ir.clone(), dw_ir.clone()],
        core::slice::from_ref(&dl_ir),
    ));
    let op = MoeRoutingBwdOp {
        logits: l_ir,
        sel_bits: s_ir,
        d_weights: dw_ir,
        d_logits: dl_ir,
        top_k,
    };
    client.register(streams, ir, op).pop().unwrap()
}

#[derive(Debug)]
struct FusedMoeRoutingBwd;

impl Backward<Cuda, 1> for FusedMoeRoutingBwd {
    type State = (FusionTensor<CudaRt>, FusionTensor<CudaRt>, usize);

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (logits, sel_bits, top_k) = ops.state;
        let d_weights = grads.consume::<Cuda>(&ops.node);
        let [parent_logits] = ops.parents;
        if let Some(node) = parent_logits {
            let d_logits = cuda_moe_routing_bwd(logits, sel_bits, d_weights, top_k);
            grads.register::<Cuda>(node.id, d_logits);
        }
    }
}

/// Attempts Wave 34B+36A fused MoE Top-K Routing on `AdCuda`, `Cuda`, or `Cuda<bf16, i32>`.
///
/// - `logits: [T, K]` (`F32`, differentiable)
/// - `routing_bias: Option<[K]>` (`F32`, non-differentiable; `None` = all zeros)
/// - `mask: Option<[T]>` (`F32` or `BF16`, non-differentiable; `> 0.0` valid, `<= 0.0` masked)
/// - Returns `Ok((weights: [T, K] F32, counts_dev: [K] F32 untracked))` or `Err(logits)`.
#[inline]
pub(crate) fn try_fused_moe_routing<B: Backend>(
    logits: Tensor<B, 2>,
    routing_bias: Option<Tensor<B, 1>>,
    mask: Option<Tensor<B, 1>>,
    top_k: usize,
) -> Result<(Tensor<B, 2>, Tensor<B, 1>), Tensor<B, 2>> {
    if !fused_routing_enabled() {
        return Err(logits);
    }
    let [t, k] = logits.dims();
    let bias_ok = routing_bias
        .as_ref()
        .is_none_or(|b| b.dims() == [k] && b.dtype() == DType::F32);
    let mask_ok = mask
        .as_ref()
        .is_none_or(|m| m.dims() == [t] && matches!(m.dtype(), DType::F32 | DType::BF16));
    let valid = logits.dtype() == DType::F32
        && t > 0
        && t.div_ceil(128) <= 65_535
        && (1..=32).contains(&k)
        && (1..=8).contains(&top_k)
        && bias_ok
        && mask_ok;
    if !valid {
        return Err(logits);
    }

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let l_c: Tensor<AdCuda, 2> = try_cast(logits).ok().unwrap();
        let b_c: Option<Tensor<AdCuda, 1>> = routing_bias.map(|b| try_cast(b).ok().unwrap());
        let m_c: Option<Tensor<AdCuda, 1>> = mask.map(|m| try_cast(m).ok().unwrap());
        let l_ad = l_c.into_primitive().tensor();
        let b_prim = b_c.map(|b| b.into_primitive().tensor().primitive);
        let m_prim = m_c.map(|m| m.into_primitive().tensor().primitive);

        let (weights_ad, counts_prim) = match FusedMoeRoutingBwd
            .prepare::<NoCheckpointing>([l_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let l_p = l_ad.primitive;
                let (w_p, c_p, sel_opt) =
                    cuda_moe_routing_fwd(l_p.clone(), b_prim, m_prim, top_k, true);
                let w_ad = prep.finish((l_p, sel_opt.unwrap(), top_k), w_p);
                (w_ad, c_p)
            }
            OpsKind::UnTracked(prep) => {
                let (w_p, c_p, _) =
                    cuda_moe_routing_fwd(l_ad.primitive, b_prim, m_prim, top_k, false);
                (prep.finish(w_p), c_p)
            }
        };

        let weights_t = Tensor::<AdCuda, 2>::from_primitive(TensorPrimitive::Float(weights_ad));
        let counts_t = Tensor::<AdCuda, 1>::from_inner(Tensor::<Cuda, 1>::from_primitive(
            TensorPrimitive::Float(counts_prim),
        ));
        Ok((
            try_cast(weights_t).ok().unwrap(),
            try_cast(counts_t).ok().unwrap(),
        ))
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let l_c: Tensor<Cuda, 2> = try_cast(logits).ok().unwrap();
        let b_c: Option<Tensor<Cuda, 1>> = routing_bias.map(|b| try_cast(b).ok().unwrap());
        let m_c: Option<Tensor<Cuda, 1>> = mask.map(|m| try_cast(m).ok().unwrap());
        let (w_p, c_p, _) = cuda_moe_routing_fwd(
            l_c.into_primitive().tensor(),
            b_c.map(|b| b.into_primitive().tensor()),
            m_c.map(|m| m.into_primitive().tensor()),
            top_k,
            false,
        );
        let weights_t = Tensor::<Cuda, 2>::from_primitive(TensorPrimitive::Float(w_p));
        let counts_t = Tensor::<Cuda, 1>::from_primitive(TensorPrimitive::Float(c_p));
        Ok((
            try_cast(weights_t).ok().unwrap(),
            try_cast(counts_t).ok().unwrap(),
        ))
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let l_c: Tensor<CudaBf16, 2> = try_cast(logits).ok().unwrap();
        let b_c: Option<Tensor<CudaBf16, 1>> = routing_bias.map(|b| try_cast(b).ok().unwrap());
        let m_c: Option<Tensor<CudaBf16, 1>> = mask.map(|m| try_cast(m).ok().unwrap());
        let (w_p, c_p, _) = cuda_moe_routing_fwd(
            l_c.into_primitive().tensor(),
            b_c.map(|b| b.into_primitive().tensor()),
            m_c.map(|m| m.into_primitive().tensor()),
            top_k,
            false,
        );
        let weights_t = Tensor::<CudaBf16, 2>::from_primitive(TensorPrimitive::Float(w_p));
        let counts_t = Tensor::<CudaBf16, 1>::from_primitive(TensorPrimitive::Float(c_p));
        Ok((
            try_cast(weights_t).ok().unwrap(),
            try_cast(counts_t).ok().unwrap(),
        ))
    } else {
        Err(logits)
    }
}

// ============================================================================
// Kernel #2: Fused Interleaved `gate_up` MoE Weighted-SwiGLU
//   Consumes contiguous `gate_up: [T, E, 2*e_ff]` (`[gate | up]` per expert row)
//   so `V4MoeFfn::eval_experts_fused` replaces 18 weight slices + 2 cats + 2 GEMMs
//   with 1 `Tensor::cat(w_gus, 1)` + 1 GEMM!
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_weighted_swiglu_interleaved_fwd_kernel<F: Float, N: Size>(
    gate_up: &Array<Vector<F, N>>,
    weights: &Array<f32>,
    out: &mut Array<Vector<F, N>>,
    t_len: usize,
    e_count: usize,
    k_routed: usize,
    e_ff_vec: usize,
    #[comptime] prepend_one: bool,
    #[define(F)] _dt: StorageType,
) {
    let lane = UNIT_POS_X as usize;
    let t_idx = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    let e_idx = CUBE_POS_Y as usize;
    if t_idx >= t_len {
        terminate!();
    }
    let is_shared = comptime!(prepend_one) && e_idx == 0usize;
    let mut w = f32::new(1.0_f32);
    if !is_shared {
        let w_col = if comptime!(prepend_one) {
            e_idx - 1usize
        } else {
            e_idx
        };
        w = weights[t_idx * k_routed + w_col];
    }
    let row_id = t_idx * e_count + e_idx;
    let out_base = row_id * e_ff_vec;
    if w == 0.0f32 {
        let zero_v = Vector::<F, N>::new(F::cast_from(0.0f32));
        let mut c = lane;
        while c < e_ff_vec {
            out[out_base + c] = zero_v;
            c += 32usize;
        }
        terminate!();
    }
    let gate_base = row_id * (2usize * e_ff_vec);
    let up_base = gate_base + e_ff_vec;
    let mut c = lane;
    while c < e_ff_vec {
        let gv = gate_up[gate_base + c];
        let uv = gate_up[up_base + c];
        let vs = comptime!(gv.size());
        let mut ov = gv;
        #[unroll]
        for j in 0..vs {
            let g = f32::cast_from(gv[j]);
            let u = f32::cast_from(uv[j]);
            let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
            ov[j] = F::cast_from(g * s * u * w);
        }
        out[out_base + c] = ov;
        c += 32usize;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn moe_weighted_swiglu_interleaved_bwd_kernel<F: Float, N: Size>(
    gate_up: &Array<Vector<F, N>>,
    weights: &Array<f32>,
    dy: &Array<Vector<F, N>>,
    d_gate_up: &mut Array<Vector<F, N>>,
    d_w: &mut Array<f32>,
    t_len: usize,
    e_count: usize,
    k_routed: usize,
    e_ff_vec: usize,
    #[comptime] prepend_one: bool,
    #[comptime] need_dgu: bool,
    #[comptime] need_dw: bool,
    #[comptime] skip_zero_w_bwd: bool,
    #[define(F)] _dt: StorageType,
) {
    let lane = UNIT_POS_X as usize;
    let t_idx = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    let e_idx = CUBE_POS_Y as usize;
    if t_idx >= t_len {
        terminate!();
    }
    let is_shared = comptime!(prepend_one) && e_idx == 0usize;
    let mut w = f32::new(1.0_f32);
    let mut w_idx = 0usize;
    if !is_shared {
        let w_col = if comptime!(prepend_one) {
            e_idx - 1usize
        } else {
            e_idx
        };
        w_idx = t_idx * k_routed + w_col;
        w = weights[w_idx];
    }
    let write_dw_row = comptime!(need_dw) && !is_shared;
    let row_id = t_idx * e_count + e_idx;
    let out_base = row_id * e_ff_vec;
    let gate_base = row_id * (2usize * e_ff_vec);
    let up_base = gate_base + e_ff_vec;

    if w == 0.0f32 && (!write_dw_row || comptime!(skip_zero_w_bwd)) {
        if comptime!(need_dgu) {
            let zero_v = Vector::<F, N>::new(F::cast_from(0.0f32));
            let mut c = lane;
            while c < e_ff_vec {
                d_gate_up[gate_base + c] = zero_v;
                d_gate_up[up_base + c] = zero_v;
                c += 32usize;
            }
        }
        if write_dw_row && lane == 0usize {
            d_w[w_idx] = 0.0f32;
        }
        terminate!();
    }

    let mut dw_acc = f32::new(0.0_f32);
    let mut c = lane;
    while c < e_ff_vec {
        let gv = gate_up[gate_base + c];
        let uv = gate_up[up_base + c];
        let dv = dy[out_base + c];
        let vs = comptime!(gv.size());
        let mut dgv = gv;
        let mut duv = uv;
        #[unroll]
        for j in 0..vs {
            let g = f32::cast_from(gv[j]);
            let u = f32::cast_from(uv[j]);
            let d = f32::cast_from(dv[j]);
            let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
            let gs = g * s;
            if write_dw_row {
                dw_acc += d * gs * u;
            }
            if comptime!(need_dgu) {
                dgv[j] = F::cast_from(d * w * u * s * (1.0f32 + g * (1.0f32 - s)));
                duv[j] = F::cast_from(d * w * gs);
            }
        }
        if comptime!(need_dgu) {
            d_gate_up[gate_base + c] = dgv;
            d_gate_up[up_base + c] = duv;
        }
        c += 32usize;
    }

    if write_dw_row {
        let total = plane_sum(dw_acc);
        if lane == 0usize {
            d_w[w_idx] = total;
        }
    }
}

#[derive(Debug)]
struct MoeWeightedSwiGluInterleavedFwdOp {
    gate_up: TensorIr,
    weights: TensorIr,
    out: TensorIr,
    prepend_one: bool,
}

impl Operation<CudaRt> for MoeWeightedSwiGluInterleavedFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let gate_up = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gate_up));
        let weights = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.weights));
        let dt = gate_up.dtype;
        debug_assert_eq!(weights.dtype, DType::F32);

        let shape = self.out.shape.clone();
        let t_len = shape[0];
        let e_count = shape[1];
        let e_ff = shape[2];
        let k_routed = self.weights.shape[1];
        let out = empty_device_contiguous_dtype(gate_up.client.clone(), gate_up.device.clone(), shape, dt);
        if t_len > 0 && e_count > 0 && e_ff > 0 {
            let vec_size = pick_row_vec_size(e_ff, dt);
            let e_ff_vec = e_ff / vec_size;
            let cube_dim = CubeDim::new_2d(32, 4);
            let cube_count = CubeCount::Static(t_len.div_ceil(4) as u32, e_count as u32, 1);
            unsafe {
                moe_weighted_swiglu_interleaved_fwd_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    gate_up.into_array_arg(),
                    weights.into_array_arg(),
                    out.clone().into_array_arg(),
                    t_len,
                    e_count,
                    k_routed,
                    e_ff_vec,
                    self.prepend_one,
                    dt.into(),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct MoeWeightedSwiGluInterleavedBwdOp {
    gate_up: TensorIr,
    weights: TensorIr,
    dy: TensorIr,
    d_gate_up: Option<TensorIr>,
    d_w: Option<TensorIr>,
    prepend_one: bool,
    skip_zero_w_bwd: bool,
}

impl Operation<CudaRt> for MoeWeightedSwiGluInterleavedBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let gate_up = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gate_up));
        let weights = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.weights));
        let dy = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dy));
        let dt = gate_up.dtype;
        debug_assert_eq!(dy.dtype, dt);
        debug_assert_eq!(weights.dtype, DType::F32);

        let t_len = self.dy.shape[0];
        let e_count = self.dy.shape[1];
        let e_ff = self.dy.shape[2];
        let k_routed = self.weights.shape[1];

        let dgu_t = self.d_gate_up.as_ref().map(|ir| {
            empty_device_contiguous_dtype(gate_up.client.clone(), gate_up.device.clone(), ir.shape.clone(), dt)
        });
        let dw_t = self.d_w.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                gate_up.client.clone(),
                gate_up.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });

        let dummy_f = |d_type: DType, elems: usize| {
            empty_device_contiguous_dtype(
                gate_up.client.clone(),
                gate_up.device.clone(),
                Shape::from([elems]),
                d_type,
            )
        };

        if t_len > 0 && e_count > 0 && e_ff > 0 {
            let vec_size = pick_row_vec_size(e_ff, dt);
            let e_ff_vec = e_ff / vec_size;
            let cube_dim = CubeDim::new_2d(32, 4);
            let cube_count = CubeCount::Static(t_len.div_ceil(4) as u32, e_count as u32, 1);
            let dgu_arg = dgu_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy_f(dt, vec_size).into_array_arg());
            let dw_arg = dw_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy_f(DType::F32, 1).into_array_arg());
            unsafe {
                moe_weighted_swiglu_interleaved_bwd_kernel::launch_unchecked(
                    &gate_up.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    gate_up.clone().into_array_arg(),
                    weights.into_array_arg(),
                    dy.into_array_arg(),
                    dgu_arg,
                    dw_arg,
                    t_len,
                    e_count,
                    k_routed,
                    e_ff_vec,
                    self.prepend_one,
                    dgu_t.is_some(),
                    dw_t.is_some(),
                    self.skip_zero_w_bwd,
                    dt.into(),
                );
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_gate_up, dgu_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_w, dw_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

fn cuda_moe_weighted_swiglu_interleaved_fwd(
    gate_up: FusionTensor<CudaRt>,
    weights: FusionTensor<CudaRt>,
    prepend_one: bool,
) -> FusionTensor<CudaRt> {
    let client = gate_up.client.clone();
    let t_len = gate_up.shape[0];
    let e_count = gate_up.shape[1];
    let e_ff = gate_up.shape[2] / 2;
    let dt = gate_up.dtype;

    let mut streams = OperationStreams::default();
    streams.tensor(&gate_up);
    streams.tensor(&weights);
    let gu_ir = gate_up.into_ir();
    let w_ir = weights.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::from([t_len, e_count, e_ff]), dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_moe_weighted_swiglu_interleaved_fwd",
        &[gu_ir.clone(), w_ir.clone()],
        core::slice::from_ref(&out_ir),
    ));
    let op = MoeWeightedSwiGluInterleavedFwdOp {
        gate_up: gu_ir,
        weights: w_ir,
        out: out_ir,
        prepend_one,
    };
    client.register(streams, ir, op).pop().unwrap()
}

fn cuda_moe_weighted_swiglu_interleaved_bwd(
    gate_up: FusionTensor<CudaRt>,
    weights: FusionTensor<CudaRt>,
    dy: FusionTensor<CudaRt>,
    prepend_one: bool,
    need_dgu: bool,
    need_dw: bool,
    skip_zero_w_bwd: bool,
) -> (Option<FusionTensor<CudaRt>>, Option<FusionTensor<CudaRt>>) {
    let client = gate_up.client.clone();
    let gu_shape = gate_up.shape.clone();
    let w_shape = weights.shape.clone();
    let dt = gate_up.dtype;

    let mut streams = OperationStreams::default();
    streams.tensor(&gate_up);
    streams.tensor(&weights);
    streams.tensor(&dy);
    let gu_ir = gate_up.into_ir();
    let w_ir = weights.into_ir();
    let dy_ir = dy.into_ir();

    let dgu_ir = need_dgu.then(|| TensorIr::uninit(client.create_empty_handle(), gu_shape, dt));
    let dw_ir = need_dw.then(|| TensorIr::uninit(client.create_empty_handle(), w_shape, DType::F32));

    let mut out_irs = Vec::with_capacity(2);
    if let Some(ref d) = dgu_ir {
        out_irs.push(d.clone());
    }
    if let Some(ref d) = dw_ir {
        out_irs.push(d.clone());
    }
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_moe_weighted_swiglu_interleaved_bwd",
        &[gu_ir.clone(), w_ir.clone(), dy_ir.clone()],
        &out_irs,
    ));
    let op = MoeWeightedSwiGluInterleavedBwdOp {
        gate_up: gu_ir,
        weights: w_ir,
        dy: dy_ir,
        d_gate_up: dgu_ir,
        d_w: dw_ir,
        prepend_one,
        skip_zero_w_bwd,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dgu = if need_dgu { outs.next() } else { None };
    let dw = if need_dw { outs.next() } else { None };
    (dgu, dw)
}

#[derive(Debug)]
struct FusedMoeWeightedSwiGluInterleavedBwd;

impl Backward<Cuda, 2> for FusedMoeWeightedSwiGluInterleavedBwd {
    type State = (FusionTensor<CudaRt>, FusionTensor<CudaRt>, bool, bool);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (gate_up, weights, prepend_one, skip_zero_w_bwd) = ops.state;
        let dy = grads.consume::<Cuda>(&ops.node);
        let [parent_gu, parent_w] = ops.parents;
        let need_dgu = parent_gu.is_some();
        let need_dw = parent_w.is_some();
        if !need_dgu && !need_dw {
            return;
        }
        let (dgu, dw) = cuda_moe_weighted_swiglu_interleaved_bwd(
            gate_up,
            weights,
            dy,
            prepend_one,
            need_dgu,
            need_dw,
            skip_zero_w_bwd,
        );
        if let (Some(n), Some(g)) = (parent_gu, dgu) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_w, dw) {
            grads.register::<Cuda>(n.id, g);
        }
    }
}

/// Returns `true` when interleaved `gate_up: [T, E, 2*e_ff]` fused Weighted-SwiGLU can run on `B`.
#[inline]
pub(crate) fn can_fused_moe_weighted_swiglu_interleaved<B: Backend>(
    t: usize,
    e_count: usize,
    e_ff: usize,
    k: usize,
    prepend_one: bool,
    dt: DType,
) -> bool {
    if !fused_interleaved_gu_enabled() {
        return false;
    }
    let is_cuda = TypeId::of::<B>() == TypeId::of::<AdCuda>()
        || TypeId::of::<B>() == TypeId::of::<Cuda>()
        || TypeId::of::<B>() == TypeId::of::<CudaBf16>();
    let expected_e = if prepend_one { k + 1 } else { k };
    is_cuda
        && matches!(dt, DType::F32 | DType::BF16)
        && t > 0
        && k > 0
        && e_count == expected_e
        && e_ff > 0
        && t.div_ceil(4) <= 65_535
        && e_count <= 65_535
}

/// Attempts Wave 34B fused interleaved `gate_up: [T, E, 2*e_ff]` MoE Weighted-SwiGLU.
#[inline]
#[allow(dead_code)]
pub(crate) fn try_fused_moe_weighted_swiglu_interleaved<B: Backend>(
    gate_up: Tensor<B, 3>,
    weights: Tensor<B, 2>,
    prepend_one: bool,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 2>)> {
    try_fused_moe_weighted_swiglu_interleaved_impl(gate_up, weights, prepend_one, false)
}

/// Routed-weight variant (Wave 35D): skips `w == 0.0` rows in backward because `weights` comes
/// from Top-K routing where unselected / zero-score slots have strictly dead `d_w`.
#[inline]
pub(crate) fn try_fused_moe_weighted_swiglu_interleaved_routed<B: Backend>(
    gate_up: Tensor<B, 3>,
    weights: Tensor<B, 2>,
    prepend_one: bool,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 2>)> {
    try_fused_moe_weighted_swiglu_interleaved_impl(
        gate_up,
        weights,
        prepend_one,
        skip_zero_bwd_enabled(),
    )
}

#[inline]
fn try_fused_moe_weighted_swiglu_interleaved_impl<B: Backend>(
    gate_up: Tensor<B, 3>,
    weights: Tensor<B, 2>,
    prepend_one: bool,
    skip_zero_w_bwd: bool,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 2>)> {
    let [t, e_count, two_e_ff] = gate_up.dims();
    let [tw, k] = weights.dims();
    let dt = gate_up.dtype();
    if two_e_ff % 2 != 0
        || tw != t
        || weights.dtype() != DType::F32
        || !can_fused_moe_weighted_swiglu_interleaved::<B>(
            t,
            e_count,
            two_e_ff / 2,
            k,
            prepend_one,
            dt,
        )
    {
        return Err((gate_up, weights));
    }

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let gu_c: Tensor<AdCuda, 3> = try_cast(gate_up).ok().unwrap();
        let w_c: Tensor<AdCuda, 2> = try_cast(weights).ok().unwrap();
        let gu_ad = gu_c.into_primitive().tensor();
        let w_ad = w_c.into_primitive().tensor();

        let out_ad = match FusedMoeWeightedSwiGluInterleavedBwd
            .prepare::<NoCheckpointing>([gu_ad.node.clone(), w_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let gu_p = gu_ad.primitive;
                let w_p = w_ad.primitive;
                let out = cuda_moe_weighted_swiglu_interleaved_fwd(
                    gu_p.clone(),
                    w_p.clone(),
                    prepend_one,
                );
                prep.finish((gu_p, w_p, prepend_one, skip_zero_w_bwd), out)
            }
            OpsKind::UnTracked(prep) => {
                let out = cuda_moe_weighted_swiglu_interleaved_fwd(
                    gu_ad.primitive,
                    w_ad.primitive,
                    prepend_one,
                );
                prep.finish(out)
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let gu_c: Tensor<Cuda, 3> = try_cast(gate_up).ok().unwrap();
        let w_c: Tensor<Cuda, 2> = try_cast(weights).ok().unwrap();
        let out = cuda_moe_weighted_swiglu_interleaved_fwd(
            gu_c.into_primitive().tensor(),
            w_c.into_primitive().tensor(),
            prepend_one,
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let gu_c: Tensor<CudaBf16, 3> = try_cast(gate_up).ok().unwrap();
        let w_c: Tensor<CudaBf16, 2> = try_cast(weights).ok().unwrap();
        let out = cuda_moe_weighted_swiglu_interleaved_fwd(
            gu_c.into_primitive().tensor(),
            w_c.into_primitive().tensor(),
            prepend_one,
        );
        let out_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err((gate_up, weights))
    }
}

// ============================================================================
// Kernel #3 (Wave 35D): Unweighted Interleaved `gate_up: [T, 2*s_ff]` SwiGLU
//   Used by the separate shared expert (Split-K `gate_up` -> SwiGLU -> Split-K `down`).
// ============================================================================

#[cube(launch_unchecked)]
fn swiglu_interleaved_fwd_kernel<F: Float, N: Size>(
    gate_up: &Array<Vector<F, N>>,
    out: &mut Array<Vector<F, N>>,
    t_len: usize,
    ff_vec: usize,
    #[define(F)] _dt: StorageType,
) {
    let lane = UNIT_POS_X as usize;
    let t_idx = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if t_idx >= t_len {
        terminate!();
    }
    let out_base = t_idx * ff_vec;
    let gate_base = t_idx * (2usize * ff_vec);
    let up_base = gate_base + ff_vec;
    let mut c = lane;
    while c < ff_vec {
        let gv = gate_up[gate_base + c];
        let uv = gate_up[up_base + c];
        let vs = comptime!(gv.size());
        let mut ov = gv;
        #[unroll]
        for j in 0..vs {
            let g = f32::cast_from(gv[j]);
            let u = f32::cast_from(uv[j]);
            let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
            ov[j] = F::cast_from(g * s * u);
        }
        out[out_base + c] = ov;
        c += 32usize;
    }
}

#[cube(launch_unchecked)]
fn swiglu_interleaved_bwd_kernel<F: Float, N: Size>(
    gate_up: &Array<Vector<F, N>>,
    dy: &Array<Vector<F, N>>,
    d_gate_up: &mut Array<Vector<F, N>>,
    t_len: usize,
    ff_vec: usize,
    #[define(F)] _dt: StorageType,
) {
    let lane = UNIT_POS_X as usize;
    let t_idx = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if t_idx >= t_len {
        terminate!();
    }
    let out_base = t_idx * ff_vec;
    let gate_base = t_idx * (2usize * ff_vec);
    let up_base = gate_base + ff_vec;
    let mut c = lane;
    while c < ff_vec {
        let gv = gate_up[gate_base + c];
        let uv = gate_up[up_base + c];
        let dv = dy[out_base + c];
        let vs = comptime!(gv.size());
        let mut dgv = gv;
        let mut duv = uv;
        #[unroll]
        for j in 0..vs {
            let g = f32::cast_from(gv[j]);
            let u = f32::cast_from(uv[j]);
            let d = f32::cast_from(dv[j]);
            let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
            let gs = g * s;
            dgv[j] = F::cast_from(d * u * s * (1.0f32 + g * (1.0f32 - s)));
            duv[j] = F::cast_from(d * gs);
        }
        d_gate_up[gate_base + c] = dgv;
        d_gate_up[up_base + c] = duv;
        c += 32usize;
    }
}

#[derive(Debug)]
struct SwiGluInterleavedFwdOp {
    gate_up: TensorIr,
    out: TensorIr,
}

impl Operation<CudaRt> for SwiGluInterleavedFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let gate_up = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gate_up));
        let dt = gate_up.dtype;
        let t_len = self.out.shape[0];
        let ff = self.out.shape[1];
        let out = empty_device_contiguous_dtype(
            gate_up.client.clone(),
            gate_up.device.clone(),
            self.out.shape.clone(),
            dt,
        );
        if t_len > 0 && ff > 0 {
            let vec_size = pick_row_vec_size(ff, dt);
            let ff_vec = ff / vec_size;
            let cube_dim = CubeDim::new_2d(32, 4);
            let cube_count = CubeCount::Static(t_len.div_ceil(4) as u32, 1, 1);
            unsafe {
                swiglu_interleaved_fwd_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    gate_up.into_array_arg(),
                    out.clone().into_array_arg(),
                    t_len,
                    ff_vec,
                    dt.into(),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct SwiGluInterleavedBwdOp {
    gate_up: TensorIr,
    dy: TensorIr,
    d_gate_up: TensorIr,
}

impl Operation<CudaRt> for SwiGluInterleavedBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let gate_up = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gate_up));
        let dy = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dy));
        let dt = gate_up.dtype;
        let t_len = self.dy.shape[0];
        let ff = self.dy.shape[1];
        let d_gate_up = empty_device_contiguous_dtype(
            gate_up.client.clone(),
            gate_up.device.clone(),
            self.d_gate_up.shape.clone(),
            dt,
        );
        if t_len > 0 && ff > 0 {
            let vec_size = pick_row_vec_size(ff, dt);
            let ff_vec = ff / vec_size;
            let cube_dim = CubeDim::new_2d(32, 4);
            let cube_count = CubeCount::Static(t_len.div_ceil(4) as u32, 1, 1);
            unsafe {
                swiglu_interleaved_bwd_kernel::launch_unchecked(
                    &d_gate_up.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    gate_up.into_array_arg(),
                    dy.into_array_arg(),
                    d_gate_up.clone().into_array_arg(),
                    t_len,
                    ff_vec,
                    dt.into(),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.d_gate_up.id, d_gate_up);
    }
}

fn cuda_swiglu_interleaved_fwd(gate_up: FusionTensor<CudaRt>) -> FusionTensor<CudaRt> {
    let client = gate_up.client.clone();
    let t_len = gate_up.shape[0];
    let ff = gate_up.shape[1] / 2;
    let dt = gate_up.dtype;
    let mut streams = OperationStreams::default();
    streams.tensor(&gate_up);
    let gu_ir = gate_up.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::from([t_len, ff]), dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_swiglu_interleaved_fwd",
        core::slice::from_ref(&gu_ir),
        core::slice::from_ref(&out_ir),
    ));
    client
        .register(
            streams,
            ir,
            SwiGluInterleavedFwdOp {
                gate_up: gu_ir,
                out: out_ir,
            },
        )
        .pop()
        .unwrap()
}

fn cuda_swiglu_interleaved_bwd(
    gate_up: FusionTensor<CudaRt>,
    dy: FusionTensor<CudaRt>,
) -> FusionTensor<CudaRt> {
    let client = gate_up.client.clone();
    let gu_shape = gate_up.shape.clone();
    let dt = gate_up.dtype;
    let mut streams = OperationStreams::default();
    streams.tensor(&gate_up);
    streams.tensor(&dy);
    let gu_ir = gate_up.into_ir();
    let dy_ir = dy.into_ir();
    let dgu_ir = TensorIr::uninit(client.create_empty_handle(), gu_shape, dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_swiglu_interleaved_bwd",
        &[gu_ir.clone(), dy_ir.clone()],
        core::slice::from_ref(&dgu_ir),
    ));
    client
        .register(
            streams,
            ir,
            SwiGluInterleavedBwdOp {
                gate_up: gu_ir,
                dy: dy_ir,
                d_gate_up: dgu_ir,
            },
        )
        .pop()
        .unwrap()
}

#[derive(Debug)]
struct FusedSwiGluInterleavedBwd;

impl Backward<Cuda, 1> for FusedSwiGluInterleavedBwd {
    type State = FusionTensor<CudaRt>;

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let gate_up = ops.state;
        let dy = grads.consume::<Cuda>(&ops.node);
        let [parent_gu] = ops.parents;
        if let Some(node) = parent_gu {
            let dgu = cuda_swiglu_interleaved_bwd(gate_up, dy);
            grads.register::<Cuda>(node.id, dgu);
        }
    }
}

/// Fused unweighted interleaved SwiGLU (`[T, 2*ff] -> [T, ff]`) on `AdCuda`/`Cuda`/`CudaBf16`.
#[inline]
pub(crate) fn try_fused_swiglu_interleaved<B: Backend>(
    gate_up: Tensor<B, 2>,
) -> Result<Tensor<B, 2>, Tensor<B, 2>> {
    let [t, two_ff] = gate_up.dims();
    let dt = gate_up.dtype();
    if t == 0 || two_ff == 0 || two_ff % 2 != 0 || t.div_ceil(4) > 65_535 || !matches!(dt, DType::F32 | DType::BF16) {
        return Err(gate_up);
    }
    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let gu_c: Tensor<AdCuda, 2> = try_cast(gate_up).ok().unwrap();
        let gu_ad = gu_c.into_primitive().tensor();
        let out_ad = match FusedSwiGluInterleavedBwd
            .prepare::<NoCheckpointing>([gu_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let gu_p = gu_ad.primitive;
                let out = cuda_swiglu_interleaved_fwd(gu_p.clone());
                prep.finish(gu_p, out)
            }
            OpsKind::UnTracked(prep) => prep.finish(cuda_swiglu_interleaved_fwd(gu_ad.primitive)),
        };
        let out_t = Tensor::<AdCuda, 2>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let gu_c: Tensor<Cuda, 2> = try_cast(gate_up).ok().unwrap();
        let out = cuda_swiglu_interleaved_fwd(gu_c.into_primitive().tensor());
        Ok(try_cast(Tensor::<Cuda, 2>::from_primitive(TensorPrimitive::Float(out))).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let gu_c: Tensor<CudaBf16, 2> = try_cast(gate_up).ok().unwrap();
        let out = cuda_swiglu_interleaved_fwd(gu_c.into_primitive().tensor());
        Ok(try_cast(Tensor::<CudaBf16, 2>::from_primitive(TensorPrimitive::Float(out))).ok().unwrap())
    } else {
        Err(gate_up)
    }
}

// ============================================================================
// Kernel #4 (Wave 35D): Zero-Sync GPU Sparse Top-K Grouped BF16 Tensor-Core MoE
//   - Zero host syncs: device-only atomic-free radix count + prefix sum + scatter
//     builds `expert_offsets[K+1]`, `tile_offsets[K+1]`, `perm_tok[M_cap]`,
//     `perm_w[M_cap]`, `tok_pos[T*top_k]`, `tok_k[T*top_k]`.
//   - Custom CubeCL `mma.sync.aligned.m16n8k16` (BF16->F32) + `ldmatrix.x4`
//     grouped GEMMs (`BM=64, BN=64, BK=32`, 4 warps/CTA, padded bank-conflict-free
//     SMEM strides `40`/`72`, 128-bit vectorized global loads):
//     * `grouped_gemm_mn_kernel`: fwd `gate_up` (direct token gather), fwd `down`,
//       bwd `d_h` (direct `d_y` gather), bwd `d_x` — 4x fewer routed FLOPs at K=8, top_k=2!
//     * `grouped_gemm_dw_kernel` + Split-K reduction: bwd `dW_gu` & `dW_dn` saturating
//       Blackwell SMs even on imbalanced / empty experts!
//   - Sparse Weighted-SwiGLU & Zero-Atomic Unpermute+SharedAdd (fused BF16/F32 out).
// ============================================================================

const SPARSE_SCAN_THREADS: usize = 128;
const SPARSE_SCAN_WARPS: usize = SPARSE_SCAN_THREADS / 32;
const SPARSE_SCAN_ITERS: usize = 4;
const SPARSE_SCAN_CHUNK: usize = SPARSE_SCAN_THREADS * SPARSE_SCAN_ITERS; // 512 tokens/block
const SPARSE_GEMM_BM: usize = 64;
const SPARSE_GEMM_BN: usize = 64;
const SPARSE_GEMM_BK: usize = 32;

#[inline]
fn client_supports_bf16_mma(client: &ComputeClient<CudaRuntime>) -> bool {
    let bf16_ty: StorageType = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::BF16).into();
    let f32_ty: StorageType = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32).into();
    let matmul = &client.properties().features.matmul;
    matmul.ldmatrix.contains(&bf16_ty)
        && matmul.mma.contains(&cubecl::features::MmaConfig {
            a_type: bf16_ty,
            b_type: bf16_ty,
            cd_type: f32_ty,
            m: 16,
            n: 8,
            k: 16,
        })
}

#[inline]
fn choose_dw_split_k(m_cap: usize, num_experts: usize, mn_tiles: usize) -> usize {
    let total_tiles = (num_experts * mn_tiles).max(1);
    let avg_rows = m_cap / num_experts.max(1);
    let max_by_rows = (avg_rows / 256).max(1);
    let needed = 480usize.div_ceil(total_tiles);
    needed.clamp(1, 8).min(max_by_rows)
}

#[cube]
fn mma_acc_inplace(
    def: &cmma::MmaDefinition<bf16, bf16, f32>,
    a: &Array<Vector<bf16, Const<2>>>,
    b: &Array<Vector<bf16, Const<2>>>,
    acc: &mut Array<Vector<f32, Const<2>>>,
) {
    let out = def.execute(a, b, acc);
    acc[0] = out[0];
    acc[1] = out[1];
}

#[cube(launch_unchecked)]
#[allow(clippy::collapsible_if)]
fn moe_sparse_count_blocks_kernel(
    weights: &Array<f32>,
    block_counts: &mut Array<u32>,
    t_len: usize,
    k: usize,
    top_k: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let block_id = CUBE_POS_X as usize;

    let mut s_warp_counts = SharedMemory::<u32>::new(comptime!(SPARSE_SCAN_WARPS * 32usize));
    let mut my_k_count = 0u32;

    let mut iter = 0usize;
    while iter < SPARSE_SCAN_ITERS {
        let t_idx = block_id * SPARSE_SCAN_CHUNK + iter * SPARSE_SCAN_THREADS + tid;
        let mut sel_bits = 0u32;
        if t_idx < t_len {
            let row_base = t_idx * k;
            let mut found = 0usize;
            let mut j = 0usize;
            while j < k {
                if found < top_k && weights[row_base + j] > 0.0f32 {
                    sel_bits |= 1u32 << (j as u32);
                    found += 1usize;
                }
                j += 1usize;
            }
        }
        let mut ek = 0u32;
        while (ek as usize) < k {
            let bit = (sel_bits >> ek) & 1u32;
            let w_cnt = plane_sum(bit);
            if lane == (ek as usize) {
                my_k_count += w_cnt;
            }
            ek += 1u32;
        }
        iter += 1usize;
    }

    if lane < k {
        s_warp_counts[warp * 32usize + lane] = my_k_count;
    }
    sync_cube();

    if warp == 0usize && lane < k {
        let mut sum = 0u32;
        let mut w = 0usize;
        while w < SPARSE_SCAN_WARPS {
            sum += s_warp_counts[w * 32usize + lane];
            w += 1usize;
        }
        block_counts[block_id * k + lane] = sum;
    }
}

#[cube(launch_unchecked)]
fn moe_sparse_prefix_sum_w36a_kernel(
    block_counts: &Array<u32>,
    block_offsets: &mut Array<u32>,
    expert_offsets: &mut Array<u32>,
    tile_offsets: &mut Array<u32>,
    num_blocks: usize,
    k: usize,
) {
    let lane = UNIT_POS_X as usize;
    let mut s_off = SharedMemory::<u32>::new(33usize);
    let mut s_toff = SharedMemory::<u32>::new(33usize);

    if lane < k {
        let mut running = 0u32;
        let mut b = 0usize;
        while b < num_blocks {
            let idx = b * k + lane;
            let c = block_counts[idx];
            block_offsets[idx] = running;
            running += c;
            b += 1usize;
        }
        s_off[lane] = running;
        s_toff[lane] = (running + 63u32) >> 6u32;
    }
    sync_cube();

    if lane == 0usize {
        let mut acc_e = 0u32;
        let mut acc_t = 0u32;
        let mut j = 0usize;
        while j < k {
            let ce = s_off[j];
            let ct = s_toff[j];
            s_off[j] = acc_e;
            s_toff[j] = acc_t;
            acc_e += ce;
            acc_t += ct;
            j += 1usize;
        }
        // Write final sentinel `k` from lane 0 so `k == 32` is never missed by 32-lane CTA!
        expert_offsets[k] = acc_e;
        tile_offsets[k] = acc_t;
    }
    sync_cube();

    if lane < k {
        let base = s_off[lane];
        expert_offsets[lane] = base;
        tile_offsets[lane] = s_toff[lane];
        let mut b = 0usize;
        while b < num_blocks {
            let idx = b * k + lane;
            block_offsets[idx] += base;
            b += 1usize;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn moe_sparse_scatter_index_kernel(
    weights: &Array<f32>,
    block_offsets: &Array<u32>,
    perm_tok: &mut Array<u32>,
    perm_w: &mut Array<f32>,
    tok_pos: &mut Array<u32>,
    tok_k: &mut Array<u32>,
    t_len: usize,
    k: usize,
    top_k: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lane = tid & 31usize;
    let warp = tid >> 5usize;
    let block_id = CUBE_POS_X as usize;

    let mut s_base = SharedMemory::<u32>::new(32usize);
    let mut s_warp_cnt = SharedMemory::<u32>::new(comptime!(SPARSE_SCAN_WARPS * 32usize));
    let mut s_warp_off = SharedMemory::<u32>::new(comptime!(SPARSE_SCAN_WARPS * 32usize));

    if warp == 0usize && lane < k {
        s_base[lane] = block_offsets[block_id * k + lane];
    }
    sync_cube();

    let mut iter = 0usize;
    while iter < SPARSE_SCAN_ITERS {
        let t_idx = block_id * SPARSE_SCAN_CHUNK + iter * SPARSE_SCAN_THREADS + tid;
        let mut sel_bits = 0u32;
        if t_idx < t_len {
            let row_base = t_idx * k;
            let mut found = 0usize;
            let mut j = 0usize;
            while j < k {
                if found < top_k && weights[row_base + j] > 0.0f32 {
                    sel_bits |= 1u32 << (j as u32);
                    found += 1usize;
                }
                j += 1usize;
            }
        }

        let mut ek = 0u32;
        while (ek as usize) < k {
            let bit = (sel_bits >> ek) & 1u32;
            let w_cnt = plane_sum(bit);
            if lane == (ek as usize) {
                s_warp_cnt[warp * 32usize + lane] = w_cnt;
            }
            ek += 1u32;
        }
        sync_cube();

        if warp == 0usize && lane < k {
            let mut cur = s_base[lane];
            let mut w = 0usize;
            while w < SPARSE_SCAN_WARPS {
                let c = s_warp_cnt[w * 32usize + lane];
                s_warp_off[w * 32usize + lane] = cur;
                cur += c;
                w += 1usize;
            }
            s_base[lane] = cur;
        }
        sync_cube();

        let mut slot = 0usize;
        let mut ek2 = 0u32;
        while (ek2 as usize) < k {
            let bit = (sel_bits >> ek2) & 1u32;
            let lane_off = plane_exclusive_sum(bit);
            if bit != 0u32 {
                let pos = s_warp_off[warp * 32usize + (ek2 as usize)] + lane_off;
                perm_tok[pos as usize] = t_idx as u32;
                perm_w[pos as usize] = weights[t_idx * k + (ek2 as usize)];
                tok_pos[t_idx * top_k + slot] = pos;
                tok_k[t_idx * top_k + slot] = ek2;
                slot += 1usize;
            }
            ek2 += 1u32;
        }
        if t_idx < t_len {
            while slot < top_k {
                tok_pos[t_idx * top_k + slot] = 0xFFFF_FFFFu32;
                tok_k[t_idx * top_k + slot] = 0u32;
                slot += 1usize;
            }
        }
        sync_cube();
        iter += 1usize;
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_mma_row_bf16(
    c: &mut Array<bf16>,
    row: usize,
    row_end: usize,
    n_base: usize,
    c_local: usize,
    n_dim: usize,
    reg_idx: usize,
    t0: &Array<Vector<f32, Const<2>>>,
    t1: &Array<Vector<f32, Const<2>>>,
    t2: &Array<Vector<f32, Const<2>>>,
    t3: &Array<Vector<f32, Const<2>>>,
) {
    if row < row_end {
        let base = row * n_dim + n_base + c_local;
        let col0 = n_base + c_local;
        if col0 + 1usize < n_dim {
            let v0 = t0[reg_idx];
            c[base] = bf16::cast_from(v0[0]);
            c[base + 1usize] = bf16::cast_from(v0[1]);
        }
        if col0 + 9usize < n_dim {
            let v1 = t1[reg_idx];
            c[base + 8usize] = bf16::cast_from(v1[0]);
            c[base + 9usize] = bf16::cast_from(v1[1]);
        }
        if col0 + 17usize < n_dim {
            let v2 = t2[reg_idx];
            c[base + 16usize] = bf16::cast_from(v2[0]);
            c[base + 17usize] = bf16::cast_from(v2[1]);
        }
        if col0 + 25usize < n_dim {
            let v3 = t3[reg_idx];
            c[base + 24usize] = bf16::cast_from(v3[0]);
            c[base + 25usize] = bf16::cast_from(v3[1]);
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_mma_row_f32(
    c: &mut Array<f32>,
    out_offset: usize,
    row: usize,
    row_end: usize,
    n_base: usize,
    c_local: usize,
    n_dim: usize,
    reg_idx: usize,
    t0: &Array<Vector<f32, Const<2>>>,
    t1: &Array<Vector<f32, Const<2>>>,
    t2: &Array<Vector<f32, Const<2>>>,
    t3: &Array<Vector<f32, Const<2>>>,
) {
    if row < row_end {
        let base = out_offset + row * n_dim + n_base + c_local;
        let col0 = n_base + c_local;
        if col0 + 1usize < n_dim {
            let v0 = t0[reg_idx];
            c[base] = v0[0];
            c[base + 1usize] = v0[1];
        }
        if col0 + 9usize < n_dim {
            let v1 = t1[reg_idx];
            c[base + 8usize] = v1[0];
            c[base + 9usize] = v1[1];
        }
        if col0 + 17usize < n_dim {
            let v2 = t2[reg_idx];
            c[base + 16usize] = v2[0];
            c[base + 17usize] = v2[1];
        }
        if col0 + 25usize < n_dim {
            let v3 = t3[reg_idx];
            c[base + 24usize] = v3[0];
            c[base + 25usize] = v3[1];
        }
    }
}

/// Grouped BF16->F32 Tensor-Core GEMM (`BM=64, BN=64, BK=32`, 4 warps = 2x2 x 32x32):
/// Computes `C_k[M_k, N] = A_eff[M_k, K] @ B_eff[k, K, N]` (or `@ B_eff[k, N, K]^T` when `b_trans`),
/// with optional direct token row gather `A_eff[p] = A[perm_tok[p]]` (`gather_a`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn grouped_gemm_mn_kernel<V: Size>(
    a: &Array<Vector<bf16, V>>,
    b: &Array<Vector<bf16, V>>,
    c: &mut Array<bf16>,
    expert_offsets: &Array<u32>,
    tile_offsets: &Array<u32>,
    perm_tok: &Array<u32>,
    num_experts: usize,
    k_dim: usize,
    n_dim: usize,
    #[comptime] gather_a: bool,
    #[comptime] b_trans: bool,
) {
    let m_tile_id = CUBE_POS_X;
    let n_tile_id = CUBE_POS_Y as usize;
    let total_tiles = tile_offsets[num_experts];
    if m_tile_id >= total_tiles {
        terminate!();
    }

    let mut exp_k = 0usize;
    while exp_k + 1usize < num_experts && m_tile_id >= tile_offsets[exp_k + 1usize] {
        exp_k += 1usize;
    }
    let exp_start = expert_offsets[exp_k] as usize;
    let exp_end = expert_offsets[exp_k + 1usize] as usize;
    let m_base = exp_start + ((m_tile_id - tile_offsets[exp_k]) as usize) * SPARSE_GEMM_BM;
    let n_base = n_tile_id * SPARSE_GEMM_BN;

    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let tid = (warp_id * 32u32 + lane) as usize;

    let mut s_a = SharedMemory::<bf16>::new_aligned(comptime!(SPARSE_GEMM_BM * 40usize), 16usize);
    let mut s_b = SharedMemory::<bf16>::new_aligned(
        comptime!(if b_trans {
            SPARSE_GEMM_BN * 40usize
        } else {
            SPARSE_GEMM_BK * 72usize
        }),
        16usize,
    );
    let mut s_row = SharedMemory::<u32>::new(comptime!(if gather_a { 64usize } else { 1usize }));

    if comptime!(gather_a) {
        if tid < SPARSE_GEMM_BM {
            let p = m_base + tid;
            let mut r = 0u32;
            if p < exp_end {
                r = perm_tok[p];
            }
            s_row[tid] = r;
        }
        sync_cube();
    }

    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let zero_bf16 = bf16::cast_from(f32::new(0.0_f32));
    let zf2 = Vector::<f32, Const<2>>::new(f32::new(0.0_f32));

    let mut c00 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c01 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c02 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c03 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c10 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c11 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c12 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c13 = Array::<Vector<f32, Const<2>>>::new(2usize);
    c00[0] = zf2;
    c00[1] = zf2;
    c01[0] = zf2;
    c01[1] = zf2;
    c02[0] = zf2;
    c02[1] = zf2;
    c03[0] = zf2;
    c03[1] = zf2;
    c10[0] = zf2;
    c10[1] = zf2;
    c11[0] = zf2;
    c11[1] = zf2;
    c12[0] = zf2;
    c12[1] = zf2;
    c13[0] = zf2;
    c13[1] = zf2;

    let mut b_lo = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut b_hi = Array::<Vector<bf16, Const<2>>>::new(2usize);

    let warp_m = (warp_id >> 1u32) * 32u32;
    let warp_n = (warp_id & 1u32) * 32u32;
    let sub_lane = lane & 7u32;
    let nth = lane >> 3u32;
    let ld_t_r = (nth & 1u32) * 8u32 + sub_lane;
    let ld_t_c = (nth >> 1u32) * 8u32;
    let ld_n_r = (nth >> 1u32) * 8u32 + sub_lane;
    let ld_n_c = (nth & 1u32) * 8u32;

    let k_vec = k_dim >> 3usize;
    let n_vec = n_dim >> 3usize;
    let n_base_vec = n_base >> 3usize;

    let mut k_off = 0usize;
    while k_off < k_dim {
        let k_off_vec = k_off >> 3usize;

        // Cooperative load of s_a [64, 32] (2 chunks of 8 bf16 per thread).
        #[unroll]
        for ci in 0usize..2usize {
            let chunk = tid + ci * 128usize;
            let r = chunk >> 2usize;
            let c_v = chunk & 3usize;
            let sm_off = r * 40usize + (c_v << 3usize);
            let kv = k_off_vec + c_v;
            if m_base + r < exp_end && kv < k_vec {
                let src_row = if comptime!(gather_a) {
                    s_row[r] as usize
                } else {
                    m_base + r
                };
                let v = a[src_row * k_vec + kv];
                let vs = comptime!(v.size());
                #[unroll]
                for j in 0..vs {
                    s_a[sm_off + j] = v[j];
                }
            } else {
                #[unroll]
                for j in 0usize..8usize {
                    s_a[sm_off + j] = zero_bf16;
                }
            }
        }

        // Cooperative load of s_b ([32, 64] stride 72 if !b_trans, [64, 32] stride 40 if b_trans).
        if comptime!(b_trans) {
            #[unroll]
            for ci in 0usize..2usize {
                let chunk = tid + ci * 128usize;
                let nr = chunk >> 2usize;
                let kc_v = chunk & 3usize;
                let sm_off = nr * 40usize + (kc_v << 3usize);
                let n_idx = n_base + nr;
                let kv = k_off_vec + kc_v;
                if n_idx < n_dim && kv < k_vec {
                    let v = b[(exp_k * n_dim + n_idx) * k_vec + kv];
                    let vs = comptime!(v.size());
                    #[unroll]
                    for j in 0..vs {
                        s_b[sm_off + j] = v[j];
                    }
                } else {
                    #[unroll]
                    for j in 0usize..8usize {
                        s_b[sm_off + j] = zero_bf16;
                    }
                }
            }
        } else {
            #[unroll]
            for ci in 0usize..2usize {
                let chunk = tid + ci * 128usize;
                let kr = chunk >> 3usize;
                let nc_v = chunk & 7usize;
                let sm_off = kr * 72usize + (nc_v << 3usize);
                let k_idx = k_off + kr;
                let nv = n_base_vec + nc_v;
                if k_idx < k_dim && nv < n_vec {
                    let v = b[(exp_k * k_dim + k_idx) * n_vec + nv];
                    let vs = comptime!(v.size());
                    #[unroll]
                    for j in 0..vs {
                        s_b[sm_off + j] = v[j];
                    }
                } else {
                    #[unroll]
                    for j in 0usize..8usize {
                        s_b[sm_off + j] = zero_bf16;
                    }
                }
            }
        }

        sync_cube();

        #[unroll]
        for ks in 0u32..2u32 {
            let k_sub = ks * 16u32;
            let off_a0 = ((warp_m + ld_t_r) * 40u32 + k_sub + ld_t_c) as usize;
            let off_a1 = ((warp_m + 16u32 + ld_t_r) * 40u32 + k_sub + ld_t_c) as usize;
            let a0 = def.load_matrix::<bf16, Const<2>>(
                &s_a.slice(off_a0, off_a0 + 8usize),
                cmma::MatrixIdent::A,
                4usize,
                false,
            );
            let a1 = def.load_matrix::<bf16, Const<2>>(
                &s_a.slice(off_a1, off_a1 + 8usize),
                cmma::MatrixIdent::A,
                4usize,
                false,
            );

            let (b01, b23) = if comptime!(b_trans) {
                let off_b0 = ((warp_n + ld_n_r) * 40u32 + k_sub + ld_n_c) as usize;
                let off_b1 = ((warp_n + 16u32 + ld_n_r) * 40u32 + k_sub + ld_n_c) as usize;
                (
                    def.load_matrix::<bf16, Const<2>>(
                        &s_b.slice(off_b0, off_b0 + 8usize),
                        cmma::MatrixIdent::B,
                        4usize,
                        false,
                    ),
                    def.load_matrix::<bf16, Const<2>>(
                        &s_b.slice(off_b1, off_b1 + 8usize),
                        cmma::MatrixIdent::B,
                        4usize,
                        false,
                    ),
                )
            } else {
                let off_b0 = ((k_sub + ld_t_r) * 72u32 + warp_n + ld_t_c) as usize;
                let off_b1 = off_b0 + 16usize;
                (
                    def.load_matrix::<bf16, Const<2>>(
                        &s_b.slice(off_b0, off_b0 + 8usize),
                        cmma::MatrixIdent::B,
                        4usize,
                        true,
                    ),
                    def.load_matrix::<bf16, Const<2>>(
                        &s_b.slice(off_b1, off_b1 + 8usize),
                        cmma::MatrixIdent::B,
                        4usize,
                        true,
                    ),
                )
            };

            b_lo[0] = b01[0];
            b_lo[1] = b01[1];
            b_hi[0] = b01[2];
            b_hi[1] = b01[3];
            mma_acc_inplace(&def, &a0, &b_lo, &mut c00);
            mma_acc_inplace(&def, &a1, &b_lo, &mut c10);
            mma_acc_inplace(&def, &a0, &b_hi, &mut c01);
            mma_acc_inplace(&def, &a1, &b_hi, &mut c11);

            b_lo[0] = b23[0];
            b_lo[1] = b23[1];
            b_hi[0] = b23[2];
            b_hi[1] = b23[3];
            mma_acc_inplace(&def, &a0, &b_lo, &mut c02);
            mma_acc_inplace(&def, &a1, &b_lo, &mut c12);
            mma_acc_inplace(&def, &a0, &b_hi, &mut c03);
            mma_acc_inplace(&def, &a1, &b_hi, &mut c13);
        }

        sync_cube();
        k_off += SPARSE_GEMM_BK;
    }

    let g = lane >> 2u32;
    let t = lane & 3u32;
    let c_local = (warp_n + t * 2u32) as usize;
    let row0 = m_base + (warp_m + g) as usize;
    let row1 = row0 + 8usize;
    let row2 = m_base + (warp_m + 16u32 + g) as usize;
    let row3 = row2 + 8usize;
    store_mma_row_bf16(c, row0, exp_end, n_base, c_local, n_dim, 0usize, &c00, &c01, &c02, &c03);
    store_mma_row_bf16(c, row1, exp_end, n_base, c_local, n_dim, 1usize, &c00, &c01, &c02, &c03);
    store_mma_row_bf16(c, row2, exp_end, n_base, c_local, n_dim, 0usize, &c10, &c11, &c12, &c13);
    store_mma_row_bf16(c, row3, exp_end, n_base, c_local, n_dim, 1usize, &c10, &c11, &c12, &c13);
}

/// Grouped BF16->F32 Tensor-Core weight-gradient GEMM with Split-K (`BM=64, BN=64, BK=32`):
/// Computes `dW[s, k, M_out, N_out] = sum_{p in split_s(k)} A_eff[p, M_out]^T @ B_eff[p, N_out]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if, clippy::manual_div_ceil)]
fn grouped_gemm_dw_kernel<V: Size>(
    a: &Array<Vector<bf16, V>>,
    b: &Array<Vector<bf16, V>>,
    out_bf16: &mut Array<bf16>,
    out_f32: &mut Array<f32>,
    expert_offsets: &Array<u32>,
    perm_tok: &Array<u32>,
    num_experts: usize,
    m_dim: usize,
    n_dim: usize,
    n_tiles: usize,
    split_k: usize,
    #[comptime] gather_a: bool,
    #[comptime] gather_b: bool,
    #[comptime] write_f32: bool,
) {
    let mn = CUBE_POS_X as usize;
    let m_tile = mn / n_tiles;
    let n_tile = mn % n_tiles;
    let exp_k = CUBE_POS_Y as usize;
    let split_idx = CUBE_POS_Z as usize;

    let exp_start = expert_offsets[exp_k] as usize;
    let exp_end = expert_offsets[exp_k + 1usize] as usize;
    let exp_len = exp_end - exp_start;
    let chunk = (exp_len + split_k - 1usize) / split_k;
    let my_start = exp_start + split_idx * chunk;
    let my_end = if my_start + chunk < exp_end {
        my_start + chunk
    } else {
        exp_end
    };

    let m_base = m_tile * SPARSE_GEMM_BM;
    let n_base = n_tile * SPARSE_GEMM_BN;

    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let tid = (warp_id * 32u32 + lane) as usize;

    let mut s_a = SharedMemory::<bf16>::new_aligned(comptime!(SPARSE_GEMM_BK * 72usize), 16usize);
    let mut s_b = SharedMemory::<bf16>::new_aligned(comptime!(SPARSE_GEMM_BK * 72usize), 16usize);

    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let zero_bf16 = bf16::cast_from(f32::new(0.0_f32));
    let zf2 = Vector::<f32, Const<2>>::new(f32::new(0.0_f32));

    let mut c00 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c01 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c02 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c03 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c10 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c11 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c12 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut c13 = Array::<Vector<f32, Const<2>>>::new(2usize);
    c00[0] = zf2;
    c00[1] = zf2;
    c01[0] = zf2;
    c01[1] = zf2;
    c02[0] = zf2;
    c02[1] = zf2;
    c03[0] = zf2;
    c03[1] = zf2;
    c10[0] = zf2;
    c10[1] = zf2;
    c11[0] = zf2;
    c11[1] = zf2;
    c12[0] = zf2;
    c12[1] = zf2;
    c13[0] = zf2;
    c13[1] = zf2;

    let mut b_lo = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut b_hi = Array::<Vector<bf16, Const<2>>>::new(2usize);

    let warp_m = (warp_id >> 1u32) * 32u32;
    let warp_n = (warp_id & 1u32) * 32u32;
    let sub_lane = lane & 7u32;
    let nth = lane >> 3u32;
    let ld_at_r = (nth >> 1u32) * 8u32 + sub_lane;
    let ld_at_c = (nth & 1u32) * 8u32;
    let ld_bt_r = (nth & 1u32) * 8u32 + sub_lane;
    let ld_bt_c = (nth >> 1u32) * 8u32;

    let m_vec = m_dim >> 3usize;
    let n_vec = n_dim >> 3usize;
    let m_base_vec = m_base >> 3usize;
    let n_base_vec = n_base >> 3usize;

    let mut p_off = my_start;
    while p_off < my_end {
        #[unroll]
        for ci in 0usize..2usize {
            let chunk_i = tid + ci * 128usize;
            let kr = chunk_i >> 3usize;
            let col_v = chunk_i & 7usize;
            let sm_off = kr * 72usize + (col_v << 3usize);
            let p = p_off + kr;

            let mv = m_base_vec + col_v;
            if p < my_end && mv < m_vec {
                let src_p = if comptime!(gather_a) {
                    perm_tok[p] as usize
                } else {
                    p
                };
                let v = a[src_p * m_vec + mv];
                let vs = comptime!(v.size());
                #[unroll]
                for j in 0..vs {
                    s_a[sm_off + j] = v[j];
                }
            } else {
                #[unroll]
                for j in 0usize..8usize {
                    s_a[sm_off + j] = zero_bf16;
                }
            }

            let nv = n_base_vec + col_v;
            if p < my_end && nv < n_vec {
                let src_p = if comptime!(gather_b) {
                    perm_tok[p] as usize
                } else {
                    p
                };
                let v = b[src_p * n_vec + nv];
                let vs = comptime!(v.size());
                #[unroll]
                for j in 0..vs {
                    s_b[sm_off + j] = v[j];
                }
            } else {
                #[unroll]
                for j in 0usize..8usize {
                    s_b[sm_off + j] = zero_bf16;
                }
            }
        }

        sync_cube();

        #[unroll]
        for ks in 0u32..2u32 {
            let k_sub = ks * 16u32;
            let off_a0 = ((k_sub + ld_at_r) * 72u32 + warp_m + ld_at_c) as usize;
            let off_a1 = off_a0 + 16usize;
            let a0 = def.load_matrix::<bf16, Const<2>>(
                &s_a.slice(off_a0, off_a0 + 8usize),
                cmma::MatrixIdent::A,
                4usize,
                true,
            );
            let a1 = def.load_matrix::<bf16, Const<2>>(
                &s_a.slice(off_a1, off_a1 + 8usize),
                cmma::MatrixIdent::A,
                4usize,
                true,
            );

            let off_b0 = ((k_sub + ld_bt_r) * 72u32 + warp_n + ld_bt_c) as usize;
            let off_b1 = off_b0 + 16usize;
            let b01 = def.load_matrix::<bf16, Const<2>>(
                &s_b.slice(off_b0, off_b0 + 8usize),
                cmma::MatrixIdent::B,
                4usize,
                true,
            );
            let b23 = def.load_matrix::<bf16, Const<2>>(
                &s_b.slice(off_b1, off_b1 + 8usize),
                cmma::MatrixIdent::B,
                4usize,
                true,
            );

            b_lo[0] = b01[0];
            b_lo[1] = b01[1];
            b_hi[0] = b01[2];
            b_hi[1] = b01[3];
            mma_acc_inplace(&def, &a0, &b_lo, &mut c00);
            mma_acc_inplace(&def, &a1, &b_lo, &mut c10);
            mma_acc_inplace(&def, &a0, &b_hi, &mut c01);
            mma_acc_inplace(&def, &a1, &b_hi, &mut c11);

            b_lo[0] = b23[0];
            b_lo[1] = b23[1];
            b_hi[0] = b23[2];
            b_hi[1] = b23[3];
            mma_acc_inplace(&def, &a0, &b_lo, &mut c02);
            mma_acc_inplace(&def, &a1, &b_lo, &mut c12);
            mma_acc_inplace(&def, &a0, &b_hi, &mut c03);
            mma_acc_inplace(&def, &a1, &b_hi, &mut c13);
        }

        sync_cube();
        p_off += SPARSE_GEMM_BK;
    }

    let g = lane >> 2u32;
    let t = lane & 3u32;
    let c_local = (warp_n + t * 2u32) as usize;
    let row0 = m_base + (warp_m + g) as usize;
    let row1 = row0 + 8usize;
    let row2 = m_base + (warp_m + 16u32 + g) as usize;
    let row3 = row2 + 8usize;

    if comptime!(write_f32) {
        let out_off = (split_idx * num_experts + exp_k) * m_dim * n_dim;
        store_mma_row_f32(out_f32, out_off, row0, m_dim, n_base, c_local, n_dim, 0usize, &c00, &c01, &c02, &c03);
        store_mma_row_f32(out_f32, out_off, row1, m_dim, n_base, c_local, n_dim, 1usize, &c00, &c01, &c02, &c03);
        store_mma_row_f32(out_f32, out_off, row2, m_dim, n_base, c_local, n_dim, 0usize, &c10, &c11, &c12, &c13);
        store_mma_row_f32(out_f32, out_off, row3, m_dim, n_base, c_local, n_dim, 1usize, &c10, &c11, &c12, &c13);
    } else {
        let exp_row_off = exp_k * m_dim;
        let exp_end_row = exp_row_off + m_dim;
        store_mma_row_bf16(out_bf16, exp_row_off + row0, exp_end_row, n_base, c_local, n_dim, 0usize, &c00, &c01, &c02, &c03);
        store_mma_row_bf16(out_bf16, exp_row_off + row1, exp_end_row, n_base, c_local, n_dim, 1usize, &c00, &c01, &c02, &c03);
        store_mma_row_bf16(out_bf16, exp_row_off + row2, exp_end_row, n_base, c_local, n_dim, 0usize, &c10, &c11, &c12, &c13);
        store_mma_row_bf16(out_bf16, exp_row_off + row3, exp_end_row, n_base, c_local, n_dim, 1usize, &c10, &c11, &c12, &c13);
    }
}

#[cube(launch_unchecked)]
fn moe_splitk_reduce_bf16_kernel(
    partials: &Array<f32>,
    out: &mut Array<bf16>,
    total_elems: usize,
    split_k: usize,
) {
    let idx = ABSOLUTE_POS;
    if idx >= total_elems {
        terminate!();
    }
    let mut acc = f32::new(0.0_f32);
    let mut s = 0usize;
    while s < split_k {
        acc += partials[s * total_elems + idx];
        s += 1usize;
    }
    out[idx] = bf16::cast_from(acc);
}

#[cube(launch_unchecked)]
fn moe_sparse_weighted_swiglu_fwd_kernel<V: Size>(
    gu_perm: &Array<Vector<bf16, V>>,
    perm_w: &Array<f32>,
    expert_offsets: &Array<u32>,
    h_perm: &mut Array<Vector<bf16, V>>,
    num_experts: usize,
    e_ff_vec: usize,
) {
    let lane = UNIT_POS_X as usize;
    let p_idx = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    let active_tot = expert_offsets[num_experts] as usize;
    if p_idx >= active_tot {
        terminate!();
    }
    let w = perm_w[p_idx];
    let out_base = p_idx * e_ff_vec;
    let gate_base = p_idx * (2usize * e_ff_vec);
    let up_base = gate_base + e_ff_vec;
    let mut c = lane;
    while c < e_ff_vec {
        let gv = gu_perm[gate_base + c];
        let uv = gu_perm[up_base + c];
        let vs = comptime!(gv.size());
        let mut ov = gv;
        #[unroll]
        for j in 0..vs {
            let g = f32::cast_from(gv[j]);
            let u = f32::cast_from(uv[j]);
            let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
            ov[j] = bf16::cast_from(g * s * u * w);
        }
        h_perm[out_base + c] = ov;
        c += 32usize;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn moe_sparse_weighted_swiglu_bwd_kernel<V: Size>(
    gu_perm: &Array<Vector<bf16, V>>,
    perm_w: &Array<f32>,
    dh_perm: &Array<Vector<bf16, V>>,
    expert_offsets: &Array<u32>,
    dgu_perm: &mut Array<Vector<bf16, V>>,
    d_perm_w: &mut Array<f32>,
    num_experts: usize,
    e_ff_vec: usize,
    #[comptime] need_dgu: bool,
    #[comptime] need_dw: bool,
) {
    let lane = UNIT_POS_X as usize;
    let p_idx = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    let active_tot = expert_offsets[num_experts] as usize;
    if p_idx >= active_tot {
        terminate!();
    }
    let w = perm_w[p_idx];
    let out_base = p_idx * e_ff_vec;
    let gate_base = p_idx * (2usize * e_ff_vec);
    let up_base = gate_base + e_ff_vec;
    let mut dw_acc = f32::new(0.0_f32);
    let mut c = lane;
    while c < e_ff_vec {
        let gv = gu_perm[gate_base + c];
        let uv = gu_perm[up_base + c];
        let dv = dh_perm[out_base + c];
        let vs = comptime!(gv.size());
        let mut dgv = gv;
        let mut duv = uv;
        #[unroll]
        for j in 0..vs {
            let g = f32::cast_from(gv[j]);
            let u = f32::cast_from(uv[j]);
            let d = f32::cast_from(dv[j]);
            let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
            let gs = g * s;
            if comptime!(need_dw) {
                dw_acc += d * gs * u;
            }
            if comptime!(need_dgu) {
                dgv[j] = bf16::cast_from(d * w * u * s * (1.0f32 + g * (1.0f32 - s)));
                duv[j] = bf16::cast_from(d * w * gs);
            }
        }
        if comptime!(need_dgu) {
            dgu_perm[gate_base + c] = dgv;
            dgu_perm[up_base + c] = duv;
        }
        c += 32usize;
    }
    if comptime!(need_dw) {
        let total = plane_sum(dw_acc);
        if lane == 0usize {
            d_perm_w[p_idx] = total;
        }
    }
}

#[cube(launch_unchecked)]
fn moe_sparse_scatter_dw_kernel(
    tok_pos: &Array<u32>,
    tok_k: &Array<u32>,
    d_perm_w: &Array<f32>,
    d_weights: &mut Array<f32>,
    t_len: usize,
    k: usize,
    top_k: usize,
) {
    let t_idx = ABSOLUTE_POS;
    if t_idx >= t_len {
        terminate!();
    }
    let row_base = t_idx * k;
    let mut j = 0usize;
    while j < k {
        d_weights[row_base + j] = 0.0f32;
        j += 1usize;
    }
    let slot_base = t_idx * top_k;
    let mut s = 0usize;
    while s < top_k {
        let p = tok_pos[slot_base + s];
        if p != 0xFFFF_FFFFu32 {
            let ek = tok_k[slot_base + s] as usize;
            d_weights[row_base + ek] = d_perm_w[p as usize];
        }
        s += 1usize;
    }
}

#[cfg(test)]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_sparse_unpermute_add_kernel<O: Float, V: Size>(
    y_perm: &Array<Vector<bf16, V>>,
    y_shared: &Array<Vector<bf16, V>>,
    tok_pos: &Array<u32>,
    out: &mut Array<O>,
    t_len: usize,
    d_vec: usize,
    top_k: usize,
    #[comptime] add_shared: bool,
    #[define(O)] _out_dt: StorageType,
) {
    let lane = UNIT_POS_X as usize;
    let t_idx = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if t_idx >= t_len {
        terminate!();
    }
    let slot_base = t_idx * top_k;
    let mut c = lane;
    while c < d_vec {
        let mut acc = Array::<f32>::new(8usize);
        if comptime!(add_shared) {
            let sv = y_shared[t_idx * d_vec + c];
            let vs = comptime!(sv.size());
            #[unroll]
            for j in 0..vs {
                acc[j] = f32::cast_from(sv[j]);
            }
        } else {
            #[unroll]
            for j in 0usize..8usize {
                acc[j] = f32::new(0.0_f32);
            }
        }
        let mut s = 0usize;
        while s < top_k {
            let pos = tok_pos[slot_base + s];
            if pos != 0xFFFF_FFFFu32 {
                let pv = y_perm[(pos as usize) * d_vec + c];
                let vs = comptime!(pv.size());
                #[unroll]
                for j in 0..vs {
                    acc[j] += f32::cast_from(pv[j]);
                }
            }
            s += 1usize;
        }
        let out_base = (t_idx * d_vec + c) << 3usize;
        #[unroll]
        for j in 0usize..8usize {
            out[out_base + j] = O::cast_from(acc[j]);
        }
        c += 32usize;
    }
}

/// Wave 39D: Vectorized BF16 (`Vector<bf16, Const<8>>`, 128-bit coalesced store) MoE unpermute+add.
/// Preserves exact FP32 accumulation, ascending slot order `0..top_k`, missing-slot sentinel
/// (`0xFFFF_FFFF`), and final BF16 cast.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_sparse_unpermute_add_bf16_w39d_kernel(
    y_perm: &Array<Vector<bf16, Const<8>>>,
    y_shared: &Array<Vector<bf16, Const<8>>>,
    tok_pos: &Array<u32>,
    out: &mut Array<Vector<bf16, Const<8>>>,
    t_len: usize,
    d_vec: usize,
    top_k: usize,
    #[comptime] add_shared: bool,
) {
    let lane = UNIT_POS_X as usize;
    let t_idx = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if t_idx >= t_len {
        terminate!();
    }
    let slot_base = t_idx * top_k;
    let zero_v4 = Vector::<f32, Const<4>>::new(f32::new(0.0_f32));
    let mut c = lane;
    while c < d_vec {
        let mut acc0 = zero_v4;
        let mut acc1 = zero_v4;
        if comptime!(add_shared) {
            let sv = y_shared[t_idx * d_vec + c];
            #[unroll]
            for j in 0usize..4usize {
                acc0[j] = f32::cast_from(sv[j]);
                acc1[j] = f32::cast_from(sv[j + 4usize]);
            }
        }
        let mut s = 0usize;
        while s < top_k {
            let pos = tok_pos[slot_base + s];
            if pos != 0xFFFF_FFFFu32 {
                let pv = y_perm[(pos as usize) * d_vec + c];
                #[unroll]
                for j in 0usize..4usize {
                    acc0[j] += f32::cast_from(pv[j]);
                    acc1[j] += f32::cast_from(pv[j + 4usize]);
                }
            }
            s += 1usize;
        }
        let mut ov = Vector::<bf16, Const<8>>::empty();
        #[unroll]
        for j in 0usize..4usize {
            ov[j] = bf16::cast_from(acc0[j]);
            ov[j + 4usize] = bf16::cast_from(acc1[j]);
        }
        out[t_idx * d_vec + c] = ov;
        c += 32usize;
    }
}

/// Wave 39D: Vectorized F32 (`2 x Vector<f32, Const<4>>`, 128-bit stores) MoE unpermute+add.
/// Preserves exact FP32 accumulation, ascending slot order `0..top_k`, and missing-slot sentinel.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_sparse_unpermute_add_f32_w39d_kernel(
    y_perm: &Array<Vector<bf16, Const<8>>>,
    y_shared: &Array<Vector<bf16, Const<8>>>,
    tok_pos: &Array<u32>,
    out: &mut Array<Vector<f32, Const<4>>>,
    t_len: usize,
    d_vec: usize,
    top_k: usize,
    #[comptime] add_shared: bool,
) {
    let lane = UNIT_POS_X as usize;
    let t_idx = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if t_idx >= t_len {
        terminate!();
    }
    let slot_base = t_idx * top_k;
    let zero_v4 = Vector::<f32, Const<4>>::new(f32::new(0.0_f32));
    let mut c = lane;
    while c < d_vec {
        let mut acc0 = zero_v4;
        let mut acc1 = zero_v4;
        if comptime!(add_shared) {
            let sv = y_shared[t_idx * d_vec + c];
            #[unroll]
            for j in 0usize..4usize {
                acc0[j] = f32::cast_from(sv[j]);
                acc1[j] = f32::cast_from(sv[j + 4usize]);
            }
        }
        let mut s = 0usize;
        while s < top_k {
            let pos = tok_pos[slot_base + s];
            if pos != 0xFFFF_FFFFu32 {
                let pv = y_perm[(pos as usize) * d_vec + c];
                #[unroll]
                for j in 0usize..4usize {
                    acc0[j] += f32::cast_from(pv[j]);
                    acc1[j] += f32::cast_from(pv[j + 4usize]);
                }
            }
            s += 1usize;
        }
        let out_v4 = (t_idx * d_vec + c) << 1usize;
        out[out_v4] = acc0;
        out[out_v4 + 1usize] = acc1;
        c += 32usize;
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn launch_moe_sparse_unpermute_add(
    client: &ComputeClient<CudaRuntime>,
    y_perm: CubeTensor<CudaRuntime>,
    y_shared: CubeTensor<CudaRuntime>,
    tok_pos: CubeTensor<CudaRuntime>,
    out: CubeTensor<CudaRuntime>,
    t_len: usize,
    d_model: usize,
    top_k: usize,
    add_shared: bool,
    out_bf16: bool,
) {
    let cube_count = CubeCount::Static(t_len.div_ceil(4) as u32, 1, 1);
    let cube_dim = CubeDim::new_2d(32, 4);
    let d_vec = d_model / 8;
    #[cfg(test)]
    if !w39d_unperm_vec_enabled() {
        let out_dt = if out_bf16 { DType::BF16 } else { DType::F32 };
        unsafe {
            moe_sparse_unpermute_add_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                8usize,
                y_perm.into_array_arg(),
                y_shared.into_array_arg(),
                tok_pos.into_array_arg(),
                out.into_array_arg(),
                t_len,
                d_vec,
                top_k,
                add_shared,
                out_dt.into(),
            );
        }
        return;
    }
    if out_bf16 {
        unsafe {
            moe_sparse_unpermute_add_bf16_w39d_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                y_perm.into_array_arg(),
                y_shared.into_array_arg(),
                tok_pos.into_array_arg(),
                out.into_array_arg(),
                t_len,
                d_vec,
                top_k,
                add_shared,
            );
        }
    } else {
        unsafe {
            moe_sparse_unpermute_add_f32_w39d_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                y_perm.into_array_arg(),
                y_shared.into_array_arg(),
                tok_pos.into_array_arg(),
                out.into_array_arg(),
                t_len,
                d_vec,
                top_k,
                add_shared,
            );
        }
    }
}

#[cube(launch_unchecked)]
fn moe_cast_f32_to_bf16_kernel(src: &Array<f32>, dst: &mut Array<bf16>, len: usize) {
    let idx = ABSOLUTE_POS;
    if idx >= len {
        terminate!();
    }
    dst[idx] = bf16::cast_from(src[idx]);
}

#[derive(Debug)]
struct MoeSparseRoutedFwdOp {
    x: TensorIr,
    weights: TensorIr,
    w_gu: TensorIr,
    w_dn: TensorIr,
    y_shared: TensorIr,
    out: TensorIr,
    // Optional saved backward state (None when untracked / inference):
    expert_offsets: Option<TensorIr>,
    tile_offsets: Option<TensorIr>,
    perm_tok: Option<TensorIr>,
    perm_w: Option<TensorIr>,
    tok_pos: Option<TensorIr>,
    tok_k: Option<TensorIr>,
    gu_perm: Option<TensorIr>,
    h_perm: Option<TensorIr>,
    top_k: usize,
    out_bf16: bool,
}

impl Operation<CudaRt> for MoeSparseRoutedFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.x));
        let weights = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.weights));
        let w_gu = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w_gu));
        let w_dn = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w_dn));
        let y_shared = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.y_shared));

        let t_len = self.x.shape[0];
        let d_model = self.x.shape[1];
        let num_experts = self.weights.shape[1];
        let e_ff = self.w_dn.shape[1];
        let m_cap = t_len * self.top_k;

        let client = x.client.clone();
        let device = x.device.clone();
        let out_dt = if self.out_bf16 { DType::BF16 } else { DType::F32 };

        let out = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            self.out.shape.clone(),
            out_dt,
        );
        let expert_offsets = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([num_experts + 1]),
            DType::U32,
        );
        let tile_offsets = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([num_experts + 1]),
            DType::U32,
        );
        let perm_tok = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([m_cap.max(1)]),
            DType::U32,
        );
        let perm_w = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([m_cap.max(1)]),
            DType::F32,
        );
        let tok_pos = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([m_cap.max(1)]),
            DType::U32,
        );
        let tok_k = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([m_cap.max(1)]),
            DType::U32,
        );
        let gu_perm = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([m_cap.max(1), 2 * e_ff]),
            DType::BF16,
        );
        let h_perm = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([m_cap.max(1), e_ff]),
            DType::BF16,
        );

        if t_len > 0 && num_experts > 0 && e_ff > 0 && d_model > 0 {
            let num_scan_blocks = t_len.div_ceil(SPARSE_SCAN_CHUNK);
            let block_counts = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([num_scan_blocks, num_experts]),
                DType::U32,
            );
            let block_offsets = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([num_scan_blocks, num_experts]),
                DType::U32,
            );
            let y_perm = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([m_cap.max(1), d_model]),
                DType::BF16,
            );

            let max_m_tiles = ((m_cap + num_experts * (SPARSE_GEMM_BM - 1)) / SPARSE_GEMM_BM)
                .max(1) as u32;
            let gu_n_tiles = (2 * e_ff).div_ceil(SPARSE_GEMM_BN) as u32;
            let dn_n_tiles = d_model.div_ceil(SPARSE_GEMM_BN) as u32;

            unsafe {
                // S1: per-block counts
                moe_sparse_count_blocks_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(num_scan_blocks as u32, 1, 1),
                    CubeDim::new_1d(SPARSE_SCAN_THREADS as u32),
                    weights.clone().into_array_arg(),
                    block_counts.clone().into_array_arg(),
                    t_len,
                    num_experts,
                    self.top_k,
                );
                // S2: prefix sum -> expert_offsets, tile_offsets, global block_offsets
                moe_sparse_prefix_sum_w36a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(32),
                    block_counts.into_array_arg(),
                    block_offsets.clone().into_array_arg(),
                    expert_offsets.clone().into_array_arg(),
                    tile_offsets.clone().into_array_arg(),
                    num_scan_blocks,
                    num_experts,
                );
                // S3: deterministic scatter of active token indices & routing weights
                moe_sparse_scatter_index_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(num_scan_blocks as u32, 1, 1),
                    CubeDim::new_1d(SPARSE_SCAN_THREADS as u32),
                    weights.into_array_arg(),
                    block_offsets.into_array_arg(),
                    perm_tok.clone().into_array_arg(),
                    perm_w.clone().into_array_arg(),
                    tok_pos.clone().into_array_arg(),
                    tok_k.clone().into_array_arg(),
                    t_len,
                    num_experts,
                    self.top_k,
                );
                // G1a: grouped gate_up GEMM with direct x[perm_tok[p]] gather
                grouped_gemm_mn_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(max_m_tiles, gu_n_tiles, 1),
                    CubeDim::new_2d(32, 4),
                    8usize,
                    x.into_array_arg(),
                    w_gu.into_array_arg(),
                    gu_perm.clone().into_array_arg(),
                    expert_offsets.clone().into_array_arg(),
                    tile_offsets.clone().into_array_arg(),
                    perm_tok.clone().into_array_arg(),
                    num_experts,
                    d_model,
                    2 * e_ff,
                    true,
                    false,
                );
                // Sparse Weighted-SwiGLU over active pairs [0..active_tot)
                moe_sparse_weighted_swiglu_fwd_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(m_cap.div_ceil(8) as u32, 1, 1),
                    CubeDim::new_2d(32, 8),
                    8usize,
                    gu_perm.clone().into_array_arg(),
                    perm_w.clone().into_array_arg(),
                    expert_offsets.clone().into_array_arg(),
                    h_perm.clone().into_array_arg(),
                    num_experts,
                    e_ff / 8,
                );
                // G1b: grouped down GEMM
                grouped_gemm_mn_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(max_m_tiles, dn_n_tiles, 1),
                    CubeDim::new_2d(32, 4),
                    8usize,
                    h_perm.clone().into_array_arg(),
                    w_dn.into_array_arg(),
                    y_perm.clone().into_array_arg(),
                    expert_offsets.clone().into_array_arg(),
                    tile_offsets.clone().into_array_arg(),
                    perm_tok.clone().into_array_arg(),
                    num_experts,
                    e_ff,
                    d_model,
                    false,
                    false,
                );
                // Unpermute + add shared expert (fused vectorized BF16 or F32 output)
                launch_moe_sparse_unpermute_add(
                    &client,
                    y_perm,
                    y_shared,
                    tok_pos.clone(),
                    out.clone(),
                    t_len,
                    d_model,
                    self.top_k,
                    true,
                    self.out_bf16,
                );
            }
        }

        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
        if let Some(ir) = &self.expert_offsets {
            handles.register_int_tensor::<InnerCuda>(&ir.id, expert_offsets);
        }
        if let Some(ir) = &self.tile_offsets {
            handles.register_int_tensor::<InnerCuda>(&ir.id, tile_offsets);
        }
        if let Some(ir) = &self.perm_tok {
            handles.register_int_tensor::<InnerCuda>(&ir.id, perm_tok);
        }
        if let Some(ir) = &self.perm_w {
            handles.register_float_tensor::<InnerCuda>(&ir.id, perm_w);
        }
        if let Some(ir) = &self.tok_pos {
            handles.register_int_tensor::<InnerCuda>(&ir.id, tok_pos);
        }
        if let Some(ir) = &self.tok_k {
            handles.register_int_tensor::<InnerCuda>(&ir.id, tok_k);
        }
        if let Some(ir) = &self.gu_perm {
            handles.register_float_tensor::<InnerCuda>(&ir.id, gu_perm);
        }
        if let Some(ir) = &self.h_perm {
            handles.register_float_tensor::<InnerCuda>(&ir.id, h_perm);
        }
    }
}

#[derive(Debug)]
struct MoeSparseRoutedBwdOp {
    x: TensorIr,
    w_gu: TensorIr,
    w_dn: TensorIr,
    expert_offsets: TensorIr,
    tile_offsets: TensorIr,
    perm_tok: TensorIr,
    perm_w: TensorIr,
    tok_pos: TensorIr,
    tok_k: TensorIr,
    gu_perm: TensorIr,
    h_perm: TensorIr,
    dy: TensorIr,
    d_x: Option<TensorIr>,
    d_weights: Option<TensorIr>,
    d_w_gu: Option<TensorIr>,
    d_w_dn: Option<TensorIr>,
    d_y_shared: Option<TensorIr>,
    top_k: usize,
}

impl Operation<CudaRt> for MoeSparseRoutedBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.x));
        let w_gu = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w_gu));
        let w_dn = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w_dn));
        let expert_offsets =
            into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.expert_offsets));
        let tile_offsets = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.tile_offsets));
        let perm_tok = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.perm_tok));
        let perm_w = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.perm_w));
        let tok_pos = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.tok_pos));
        let tok_k = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.tok_k));
        let gu_perm = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gu_perm));
        let h_perm = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.h_perm));
        let dy_raw = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dy));

        let t_len = self.x.shape[0];
        let d_model = self.x.shape[1];
        let num_experts = self.w_gu.shape[0];
        let e_ff = self.w_dn.shape[1];
        let m_cap = t_len * self.top_k;
        let client = x.client.clone();
        let device = x.device.clone();

        let dy_bf16 = if dy_raw.dtype == DType::BF16 {
            dy_raw
        } else {
            let len = t_len * d_model;
            let dst = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([t_len, d_model]),
                DType::BF16,
            );
            if len > 0 {
                unsafe {
                    moe_cast_f32_to_bf16_kernel::launch_unchecked(
                        &client,
                        CubeCount::Static(len.div_ceil(256) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        dy_raw.into_array_arg(),
                        dst.clone().into_array_arg(),
                        len,
                    );
                }
            }
            dst
        };

        let d_x = self.d_x.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                ir.shape.clone(),
                DType::BF16,
            )
        });
        let d_weights = self.d_weights.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });
        let d_w_gu = self.d_w_gu.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                ir.shape.clone(),
                DType::BF16,
            )
        });
        let d_w_dn = self.d_w_dn.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                ir.shape.clone(),
                DType::BF16,
            )
        });

        let need_dgu = d_x.is_some() || d_w_gu.is_some();
        let need_dw = d_weights.is_some();
        let need_dh = need_dgu || need_dw;

        if t_len > 0 && num_experts > 0 && e_ff > 0 && d_model > 0 {
            let max_m_tiles = ((m_cap + num_experts * (SPARSE_GEMM_BM - 1)) / SPARSE_GEMM_BM)
                .max(1) as u32;

            // 1. dW_dn = h_perm^T @ d_y[perm_tok] (with Split-K)
            if let Some(ref dw_dn_t) = d_w_dn {
                let m_tiles = e_ff.div_ceil(SPARSE_GEMM_BM);
                let n_tiles = d_model.div_ceil(SPARSE_GEMM_BN);
                let split_k = choose_dw_split_k(m_cap, num_experts, m_tiles * n_tiles);
                if split_k == 1 {
                    let dummy_f32 = empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([1]),
                        DType::F32,
                    );
                    unsafe {
                        grouped_gemm_dw_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static((m_tiles * n_tiles) as u32, num_experts as u32, 1),
                            CubeDim::new_2d(32, 4),
                            8usize,
                            h_perm.into_array_arg(),
                            dy_bf16.clone().into_array_arg(),
                            dw_dn_t.clone().into_array_arg(),
                            dummy_f32.into_array_arg(),
                            expert_offsets.clone().into_array_arg(),
                            perm_tok.clone().into_array_arg(),
                            num_experts,
                            e_ff,
                            d_model,
                            n_tiles,
                            1usize,
                            false,
                            true,
                            false,
                        );
                    }
                } else {
                    let total_elems = num_experts * e_ff * d_model;
                    let partials = empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([split_k, num_experts, e_ff, d_model]),
                        DType::F32,
                    );
                    let dummy_bf16 = empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([1]),
                        DType::BF16,
                    );
                    unsafe {
                        grouped_gemm_dw_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static(
                                (m_tiles * n_tiles) as u32,
                                num_experts as u32,
                                split_k as u32,
                            ),
                            CubeDim::new_2d(32, 4),
                            8usize,
                            h_perm.into_array_arg(),
                            dy_bf16.clone().into_array_arg(),
                            dummy_bf16.into_array_arg(),
                            partials.clone().into_array_arg(),
                            expert_offsets.clone().into_array_arg(),
                            perm_tok.clone().into_array_arg(),
                            num_experts,
                            e_ff,
                            d_model,
                            n_tiles,
                            split_k,
                            false,
                            true,
                            true,
                        );
                        moe_splitk_reduce_bf16_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static(total_elems.div_ceil(256) as u32, 1, 1),
                            CubeDim::new_1d(256),
                            partials.into_array_arg(),
                            dw_dn_t.clone().into_array_arg(),
                            total_elems,
                            split_k,
                        );
                    }
                }
            }

            if need_dh {
                // 2. d_h_perm = d_y[perm_tok] @ W_dn^T
                let dh_perm = empty_device_contiguous_dtype(
                    client.clone(),
                    device.clone(),
                    Shape::from([m_cap.max(1), e_ff]),
                    DType::BF16,
                );
                let dh_n_tiles = e_ff.div_ceil(SPARSE_GEMM_BN) as u32;
                unsafe {
                    grouped_gemm_mn_kernel::launch_unchecked(
                        &client,
                        CubeCount::Static(max_m_tiles, dh_n_tiles, 1),
                        CubeDim::new_2d(32, 4),
                        8usize,
                        dy_bf16.clone().into_array_arg(),
                        w_dn.into_array_arg(),
                        dh_perm.clone().into_array_arg(),
                        expert_offsets.clone().into_array_arg(),
                        tile_offsets.clone().into_array_arg(),
                        perm_tok.clone().into_array_arg(),
                        num_experts,
                        d_model,
                        e_ff,
                        true,
                        true,
                    );
                }

                // 3. Sparse Weighted-SwiGLU backward -> d_gu_perm + d_perm_w
                let dgu_perm = if need_dgu {
                    empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([m_cap.max(1), 2 * e_ff]),
                        DType::BF16,
                    )
                } else {
                    empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([8]),
                        DType::BF16,
                    )
                };
                let d_perm_w = if need_dw {
                    empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([m_cap.max(1)]),
                        DType::F32,
                    )
                } else {
                    empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([1]),
                        DType::F32,
                    )
                };
                unsafe {
                    moe_sparse_weighted_swiglu_bwd_kernel::launch_unchecked(
                        &client,
                        CubeCount::Static(m_cap.div_ceil(8) as u32, 1, 1),
                        CubeDim::new_2d(32, 8),
                        8usize,
                        gu_perm.into_array_arg(),
                        perm_w.into_array_arg(),
                        dh_perm.into_array_arg(),
                        expert_offsets.clone().into_array_arg(),
                        dgu_perm.clone().into_array_arg(),
                        d_perm_w.clone().into_array_arg(),
                        num_experts,
                        e_ff / 8,
                        need_dgu,
                        need_dw,
                    );
                }

                if let Some(ref dw_t) = d_weights {
                    unsafe {
                        moe_sparse_scatter_dw_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static(t_len.div_ceil(128) as u32, 1, 1),
                            CubeDim::new_1d(128),
                            tok_pos.clone().into_array_arg(),
                            tok_k.into_array_arg(),
                            d_perm_w.into_array_arg(),
                            dw_t.clone().into_array_arg(),
                            t_len,
                            num_experts,
                            self.top_k,
                        );
                    }
                }

                // 4. dW_gu = x[perm_tok]^T @ d_gu_perm (with Split-K)
                if let Some(ref dw_gu_t) = d_w_gu {
                    let m_tiles = d_model.div_ceil(SPARSE_GEMM_BM);
                    let n_tiles = (2 * e_ff).div_ceil(SPARSE_GEMM_BN);
                    let split_k = choose_dw_split_k(m_cap, num_experts, m_tiles * n_tiles);
                    if split_k == 1 {
                        let dummy_f32 = empty_device_contiguous_dtype(
                            client.clone(),
                            device.clone(),
                            Shape::from([1]),
                            DType::F32,
                        );
                        unsafe {
                            grouped_gemm_dw_kernel::launch_unchecked(
                                &client,
                                CubeCount::Static((m_tiles * n_tiles) as u32, num_experts as u32, 1),
                                CubeDim::new_2d(32, 4),
                                8usize,
                                x.into_array_arg(),
                                dgu_perm.clone().into_array_arg(),
                                dw_gu_t.clone().into_array_arg(),
                                dummy_f32.into_array_arg(),
                                expert_offsets.clone().into_array_arg(),
                                perm_tok.clone().into_array_arg(),
                                num_experts,
                                d_model,
                                2 * e_ff,
                                n_tiles,
                                1usize,
                                true,
                                false,
                                false,
                            );
                        }
                    } else {
                        let total_elems = num_experts * d_model * (2 * e_ff);
                        let partials = empty_device_contiguous_dtype(
                            client.clone(),
                            device.clone(),
                            Shape::from([split_k, num_experts, d_model, 2 * e_ff]),
                            DType::F32,
                        );
                        let dummy_bf16 = empty_device_contiguous_dtype(
                            client.clone(),
                            device.clone(),
                            Shape::from([1]),
                            DType::BF16,
                        );
                        unsafe {
                            grouped_gemm_dw_kernel::launch_unchecked(
                                &client,
                                CubeCount::Static(
                                    (m_tiles * n_tiles) as u32,
                                    num_experts as u32,
                                    split_k as u32,
                                ),
                                CubeDim::new_2d(32, 4),
                                8usize,
                                x.into_array_arg(),
                                dgu_perm.clone().into_array_arg(),
                                dummy_bf16.into_array_arg(),
                                partials.clone().into_array_arg(),
                                expert_offsets.clone().into_array_arg(),
                                perm_tok.clone().into_array_arg(),
                                num_experts,
                                d_model,
                                2 * e_ff,
                                n_tiles,
                                split_k,
                                true,
                                false,
                                true,
                            );
                            moe_splitk_reduce_bf16_kernel::launch_unchecked(
                                &client,
                                CubeCount::Static(total_elems.div_ceil(256) as u32, 1, 1),
                                CubeDim::new_1d(256),
                                partials.into_array_arg(),
                                dw_gu_t.clone().into_array_arg(),
                                total_elems,
                                split_k,
                            );
                        }
                    }
                }

                // 5. d_x_perm = d_gu_perm @ W_gu^T -> unpermute-sum into d_x
                if let Some(ref dx_t) = d_x {
                    let dx_perm = empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([m_cap.max(1), d_model]),
                        DType::BF16,
                    );
                    let dx_n_tiles = d_model.div_ceil(SPARSE_GEMM_BN) as u32;
                    let dummy_shared = empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([8]),
                        DType::BF16,
                    );
                    unsafe {
                        grouped_gemm_mn_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static(max_m_tiles, dx_n_tiles, 1),
                            CubeDim::new_2d(32, 4),
                            8usize,
                            dgu_perm.into_array_arg(),
                            w_gu.into_array_arg(),
                            dx_perm.clone().into_array_arg(),
                            expert_offsets.into_array_arg(),
                            tile_offsets.into_array_arg(),
                            perm_tok.into_array_arg(),
                            num_experts,
                            2 * e_ff,
                            d_model,
                            false,
                            true,
                        );
                        launch_moe_sparse_unpermute_add(
                            &client,
                            dx_perm,
                            dummy_shared,
                            tok_pos,
                            dx_t.clone(),
                            t_len,
                            d_model,
                            self.top_k,
                            false,
                            true,
                        );
                    }
                }
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_x, d_x) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_weights, d_weights) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_w_gu, d_w_gu) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_w_dn, d_w_dn) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let Some(ir) = &self.d_y_shared {
            handles.register_float_tensor::<InnerCuda>(&ir.id, dy_bf16);
        }
    }
}

#[derive(Clone, Debug)]
struct SparseRoutedSavedState {
    x: FusionTensor<CudaRt>,
    w_gu: FusionTensor<CudaRt>,
    w_dn: FusionTensor<CudaRt>,
    expert_offsets: FusionTensor<CudaRt>,
    tile_offsets: FusionTensor<CudaRt>,
    perm_tok: FusionTensor<CudaRt>,
    perm_w: FusionTensor<CudaRt>,
    tok_pos: FusionTensor<CudaRt>,
    tok_k: FusionTensor<CudaRt>,
    gu_perm: FusionTensor<CudaRt>,
    h_perm: FusionTensor<CudaRt>,
    top_k: usize,
}

#[allow(clippy::too_many_arguments)]
fn cuda_moe_sparse_routed_fwd(
    x: FusionTensor<CudaRt>,
    weights: FusionTensor<CudaRt>,
    w_gu: FusionTensor<CudaRt>,
    w_dn: FusionTensor<CudaRt>,
    y_shared: FusionTensor<CudaRt>,
    top_k: usize,
    out_bf16: bool,
    save_for_bwd: bool,
) -> (FusionTensor<CudaRt>, Option<SparseRoutedSavedState>) {
    let client = x.client.clone();
    let t_len = x.shape[0];
    let d_model = x.shape[1];
    let num_experts = weights.shape[1];
    let e_ff = w_dn.shape[1];
    let m_cap = (t_len * top_k).max(1);
    let out_dt = if out_bf16 { DType::BF16 } else { DType::F32 };

    let x_save = save_for_bwd.then(|| x.clone());
    let w_gu_save = save_for_bwd.then(|| w_gu.clone());
    let w_dn_save = save_for_bwd.then(|| w_dn.clone());

    let mut streams = OperationStreams::default();
    streams.tensor(&x);
    streams.tensor(&weights);
    streams.tensor(&w_gu);
    streams.tensor(&w_dn);
    streams.tensor(&y_shared);

    let x_ir = x.into_ir();
    let w_ir = weights.into_ir();
    let w_gu_ir = w_gu.into_ir();
    let w_dn_ir = w_dn.into_ir();
    let ys_ir = y_shared.into_ir();

    let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::from([t_len, d_model]), out_dt);
    let eo_ir = save_for_bwd.then(|| {
        TensorIr::uninit(client.create_empty_handle(), Shape::from([num_experts + 1]), DType::U32)
    });
    let to_ir = save_for_bwd.then(|| {
        TensorIr::uninit(client.create_empty_handle(), Shape::from([num_experts + 1]), DType::U32)
    });
    let pt_ir = save_for_bwd
        .then(|| TensorIr::uninit(client.create_empty_handle(), Shape::from([m_cap]), DType::U32));
    let pw_ir = save_for_bwd
        .then(|| TensorIr::uninit(client.create_empty_handle(), Shape::from([m_cap]), DType::F32));
    let tp_ir = save_for_bwd
        .then(|| TensorIr::uninit(client.create_empty_handle(), Shape::from([m_cap]), DType::U32));
    let tk_ir = save_for_bwd
        .then(|| TensorIr::uninit(client.create_empty_handle(), Shape::from([m_cap]), DType::U32));
    let gu_ir = save_for_bwd.then(|| {
        TensorIr::uninit(client.create_empty_handle(), Shape::from([m_cap, 2 * e_ff]), DType::BF16)
    });
    let hp_ir = save_for_bwd.then(|| {
        TensorIr::uninit(client.create_empty_handle(), Shape::from([m_cap, e_ff]), DType::BF16)
    });

    let inputs = [x_ir.clone(), w_ir.clone(), w_gu_ir.clone(), w_dn_ir.clone(), ys_ir.clone()];
    let mut outputs = Vec::with_capacity(9);
    outputs.push(out_ir.clone());
    if save_for_bwd {
        outputs.push(eo_ir.clone().unwrap());
        outputs.push(to_ir.clone().unwrap());
        outputs.push(pt_ir.clone().unwrap());
        outputs.push(pw_ir.clone().unwrap());
        outputs.push(tp_ir.clone().unwrap());
        outputs.push(tk_ir.clone().unwrap());
        outputs.push(gu_ir.clone().unwrap());
        outputs.push(hp_ir.clone().unwrap());
    }

    let ir = OperationIr::Custom(CustomOpIr::new("v4_moe_sparse_routed_fwd", &inputs, &outputs));
    let op = MoeSparseRoutedFwdOp {
        x: x_ir,
        weights: w_ir,
        w_gu: w_gu_ir,
        w_dn: w_dn_ir,
        y_shared: ys_ir,
        out: out_ir,
        expert_offsets: eo_ir,
        tile_offsets: to_ir,
        perm_tok: pt_ir,
        perm_w: pw_ir,
        tok_pos: tp_ir,
        tok_k: tk_ir,
        gu_perm: gu_ir,
        h_perm: hp_ir,
        top_k,
        out_bf16,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let out = outs.next().unwrap();
    let state = if save_for_bwd {
        Some(SparseRoutedSavedState {
            x: x_save.unwrap(),
            w_gu: w_gu_save.unwrap(),
            w_dn: w_dn_save.unwrap(),
            expert_offsets: outs.next().unwrap(),
            tile_offsets: outs.next().unwrap(),
            perm_tok: outs.next().unwrap(),
            perm_w: outs.next().unwrap(),
            tok_pos: outs.next().unwrap(),
            tok_k: outs.next().unwrap(),
            gu_perm: outs.next().unwrap(),
            h_perm: outs.next().unwrap(),
            top_k,
        })
    } else {
        None
    };
    (out, state)
}

#[allow(clippy::type_complexity)]
fn cuda_moe_sparse_routed_bwd(
    st: SparseRoutedSavedState,
    dy: FusionTensor<CudaRt>,
    need_dx: bool,
    need_dw: bool,
    need_dwgu: bool,
    need_dwdn: bool,
    need_dys: bool,
) -> (
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
) {
    let client = st.x.client.clone();
    let x_shape = st.x.shape.clone();
    let t_len = x_shape[0];
    let num_experts = st.w_gu.shape[0];
    let w_gu_shape = st.w_gu.shape.clone();
    let w_dn_shape = st.w_dn.shape.clone();

    let mut streams = OperationStreams::default();
    streams.tensor(&st.x);
    streams.tensor(&st.w_gu);
    streams.tensor(&st.w_dn);
    streams.tensor(&st.expert_offsets);
    streams.tensor(&st.tile_offsets);
    streams.tensor(&st.perm_tok);
    streams.tensor(&st.perm_w);
    streams.tensor(&st.tok_pos);
    streams.tensor(&st.tok_k);
    streams.tensor(&st.gu_perm);
    streams.tensor(&st.h_perm);
    streams.tensor(&dy);

    let x_ir = st.x.into_ir();
    let w_gu_ir = st.w_gu.into_ir();
    let w_dn_ir = st.w_dn.into_ir();
    let eo_ir = st.expert_offsets.into_ir();
    let to_ir = st.tile_offsets.into_ir();
    let pt_ir = st.perm_tok.into_ir();
    let pw_ir = st.perm_w.into_ir();
    let tp_ir = st.tok_pos.into_ir();
    let tk_ir = st.tok_k.into_ir();
    let gu_ir = st.gu_perm.into_ir();
    let hp_ir = st.h_perm.into_ir();
    let dy_ir = dy.into_ir();

    let dx_ir = need_dx.then(|| TensorIr::uninit(client.create_empty_handle(), x_shape.clone(), DType::BF16));
    let dw_ir = need_dw.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([t_len, num_experts]),
            DType::F32,
        )
    });
    let dwgu_ir =
        need_dwgu.then(|| TensorIr::uninit(client.create_empty_handle(), w_gu_shape, DType::BF16));
    let dwdn_ir =
        need_dwdn.then(|| TensorIr::uninit(client.create_empty_handle(), w_dn_shape, DType::BF16));
    let dys_ir =
        need_dys.then(|| TensorIr::uninit(client.create_empty_handle(), x_shape, DType::BF16));

    let inputs = [
        x_ir.clone(),
        w_gu_ir.clone(),
        w_dn_ir.clone(),
        eo_ir.clone(),
        to_ir.clone(),
        pt_ir.clone(),
        pw_ir.clone(),
        tp_ir.clone(),
        tk_ir.clone(),
        gu_ir.clone(),
        hp_ir.clone(),
        dy_ir.clone(),
    ];
    let mut outputs = Vec::with_capacity(5);
    if let Some(ref d) = dx_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dw_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dwgu_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dwdn_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dys_ir {
        outputs.push(d.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new("v4_moe_sparse_routed_bwd", &inputs, &outputs));
    let op = MoeSparseRoutedBwdOp {
        x: x_ir,
        w_gu: w_gu_ir,
        w_dn: w_dn_ir,
        expert_offsets: eo_ir,
        tile_offsets: to_ir,
        perm_tok: pt_ir,
        perm_w: pw_ir,
        tok_pos: tp_ir,
        tok_k: tk_ir,
        gu_perm: gu_ir,
        h_perm: hp_ir,
        dy: dy_ir,
        d_x: dx_ir,
        d_weights: dw_ir,
        d_w_gu: dwgu_ir,
        d_w_dn: dwdn_ir,
        d_y_shared: dys_ir,
        top_k: st.top_k,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dx = if need_dx { outs.next() } else { None };
    let dw = if need_dw { outs.next() } else { None };
    let dwgu = if need_dwgu { outs.next() } else { None };
    let dwdn = if need_dwdn { outs.next() } else { None };
    let dys = if need_dys { outs.next() } else { None };
    (dx, dw, dwgu, dwdn, dys)
}

#[derive(Debug)]
struct FusedMoeSparseRoutedBwd;

impl Backward<Cuda, 5> for FusedMoeSparseRoutedBwd {
    type State = SparseRoutedSavedState;

    fn backward(
        self,
        ops: Ops<Self::State, 5>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let dy = grads.consume::<Cuda>(&ops.node);
        let [p_x, p_w, p_wgu, p_wdn, p_ys] = ops.parents;
        let need_dx = p_x.is_some();
        let need_dw = p_w.is_some();
        let need_dwgu = p_wgu.is_some();
        let need_dwdn = p_wdn.is_some();
        let need_dys = p_ys.is_some();
        if !need_dx && !need_dw && !need_dwgu && !need_dwdn && !need_dys {
            return;
        }
        let (dx, dw, dwgu, dwdn, dys) = cuda_moe_sparse_routed_bwd(
            ops.state,
            dy,
            need_dx,
            need_dw,
            need_dwgu,
            need_dwdn,
            need_dys,
        );
        if let (Some(n), Some(g)) = (p_x, dx) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_w, dw) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_wgu, dwgu) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_wdn, dwdn) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_ys, dys) {
            grads.register::<Cuda>(n.id, g);
        }
    }
}

/// Returns `true` when Wave 35D Zero-Sync Sparse Top-K Grouped BF16 Tensor-Core MoE can run.
#[inline]
pub(crate) fn can_fused_moe_sparse_routed_bf16<B: Backend>(
    device: &B::Device,
    t: usize,
    d_model: usize,
    k: usize,
    top_k: usize,
    e_ff: usize,
    dt: DType,
) -> bool {
    if !fused_interleaved_gu_enabled() || !sparse_grouped_bf16_enabled() || dt != DType::BF16 {
        return false;
    }
    let is_cuda = TypeId::of::<B>() == TypeId::of::<AdCuda>()
        || TypeId::of::<B>() == TypeId::of::<Cuda>()
        || TypeId::of::<B>() == TypeId::of::<CudaBf16>();
    if !is_cuda {
        return false;
    }
    let Some(cuda_dev) = (device as &dyn Any).downcast_ref::<CudaDevice>() else {
        return false;
    };
    let client = CudaRuntime::client(cuda_dev);
    if !client_supports_bf16_mma(&client) {
        return false;
    }
    let m_cap = t.saturating_mul(top_k);
    let max_m_tiles = (m_cap + k * (SPARSE_GEMM_BM - 1)) / SPARSE_GEMM_BM;
    t > 0
        && (2..=32).contains(&k)
        && (1..=8).contains(&top_k)
        && top_k < k
        && d_model >= 16
        && d_model.is_multiple_of(16)
        && e_ff >= 16
        && e_ff.is_multiple_of(16)
        && t.div_ceil(SPARSE_SCAN_CHUNK) <= 65_535
        && t.div_ceil(4) <= 65_535
        && m_cap.div_ceil(8) <= 65_535
        && max_m_tiles <= 65_535
}

/// Wave 35D Zero-Sync Sparse Top-K Grouped BF16 Tensor-Core Routed Experts + Shared Add.
///
/// - `x: [T, D]` (`BF16`)
/// - `weights: [T, K]` (`F32`, at most `top_k` positive entries per row)
/// - `w_gu: [K, D, 2*e_ff]` (`BF16`), `w_dn: [K, e_ff, D]` (`BF16`)
/// - `y_shared: [T, D]` (`BF16`)
/// - Returns `[T, D]` (`BF16` if `out_bf16` else `F32`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fused_moe_sparse_routed_bf16<B: Backend>(
    x: Tensor<B, 2>,
    weights: Tensor<B, 2>,
    w_gu: Tensor<B, 3>,
    w_dn: Tensor<B, 3>,
    y_shared: Tensor<B, 2>,
    top_k: usize,
    out_bf16: bool,
) -> Result<Tensor<B, 2>, String> {
    let [t, d] = x.dims();
    let [tw, k] = weights.dims();
    let [k1, d1, two_eff] = w_gu.dims();
    let [k2, eff, d2] = w_dn.dims();
    let [ts, ds] = y_shared.dims();
    if tw != t
        || ts != t
        || ds != d
        || k1 != k
        || k2 != k
        || d1 != d
        || d2 != d
        || two_eff != 2 * eff
        || weights.dtype() != DType::F32
        || w_gu.dtype() != DType::BF16
        || w_dn.dtype() != DType::BF16
        || y_shared.dtype() != DType::BF16
        || !can_fused_moe_sparse_routed_bf16::<B>(&x.device(), t, d, k, top_k, eff, x.dtype())
    {
        return Err("sparse routed bf16 preconditions not met".to_string());
    }

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let x_c: Tensor<AdCuda, 2> = try_cast(x).ok().unwrap();
        let w_c: Tensor<AdCuda, 2> = try_cast(weights).ok().unwrap();
        let wgu_c: Tensor<AdCuda, 3> = try_cast(w_gu).ok().unwrap();
        let wdn_c: Tensor<AdCuda, 3> = try_cast(w_dn).ok().unwrap();
        let ys_c: Tensor<AdCuda, 2> = try_cast(y_shared).ok().unwrap();

        let x_ad = x_c.into_primitive().tensor();
        let w_ad = w_c.into_primitive().tensor();
        let wgu_ad = wgu_c.into_primitive().tensor();
        let wdn_ad = wdn_c.into_primitive().tensor();
        let ys_ad = ys_c.into_primitive().tensor();

        let out_ad = match FusedMoeSparseRoutedBwd
            .prepare::<NoCheckpointing>([
                x_ad.node.clone(),
                w_ad.node.clone(),
                wgu_ad.node.clone(),
                wdn_ad.node.clone(),
                ys_ad.node.clone(),
            ])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let (out, st) = cuda_moe_sparse_routed_fwd(
                    x_ad.primitive,
                    w_ad.primitive,
                    wgu_ad.primitive,
                    wdn_ad.primitive,
                    ys_ad.primitive,
                    top_k,
                    out_bf16,
                    true,
                );
                prep.finish(st.unwrap(), out)
            }
            OpsKind::UnTracked(prep) => {
                let (out, _) = cuda_moe_sparse_routed_fwd(
                    x_ad.primitive,
                    w_ad.primitive,
                    wgu_ad.primitive,
                    wdn_ad.primitive,
                    ys_ad.primitive,
                    top_k,
                    out_bf16,
                    false,
                );
                prep.finish(out)
            }
        };
        let out_t = Tensor::<AdCuda, 2>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let x_c: Tensor<Cuda, 2> = try_cast(x).ok().unwrap();
        let w_c: Tensor<Cuda, 2> = try_cast(weights).ok().unwrap();
        let wgu_c: Tensor<Cuda, 3> = try_cast(w_gu).ok().unwrap();
        let wdn_c: Tensor<Cuda, 3> = try_cast(w_dn).ok().unwrap();
        let ys_c: Tensor<Cuda, 2> = try_cast(y_shared).ok().unwrap();
        let (out, _) = cuda_moe_sparse_routed_fwd(
            x_c.into_primitive().tensor(),
            w_c.into_primitive().tensor(),
            wgu_c.into_primitive().tensor(),
            wdn_c.into_primitive().tensor(),
            ys_c.into_primitive().tensor(),
            top_k,
            out_bf16,
            false,
        );
        let out_t = Tensor::<Cuda, 2>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let x_c: Tensor<CudaBf16, 2> = try_cast(x).ok().unwrap();
        let w_c: Tensor<CudaBf16, 2> = try_cast(weights).ok().unwrap();
        let wgu_c: Tensor<CudaBf16, 3> = try_cast(w_gu).ok().unwrap();
        let wdn_c: Tensor<CudaBf16, 3> = try_cast(w_dn).ok().unwrap();
        let ys_c: Tensor<CudaBf16, 2> = try_cast(y_shared).ok().unwrap();
        let (out, _) = cuda_moe_sparse_routed_fwd(
            x_c.into_primitive().tensor(),
            w_c.into_primitive().tensor(),
            wgu_c.into_primitive().tensor(),
            wdn_c.into_primitive().tensor(),
            ys_c.into_primitive().tensor(),
            top_k,
            out_bf16,
            false,
        );
        let out_t = Tensor::<CudaBf16, 2>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err("unsupported backend".to_string())
    }
}

// ============================================================================
// Kernel #5 (Wave 36A): Fused Expert Weight Pack + Cast to Contiguous BF16
//   Replaces `K` unsqueezes + `Tensor::cat` + `.cast(BF16)` (and backward
//   cast + `K` slices) with 1 coalesced CubeCL launch per <=8 experts!
//   Preserves canonical `routed: Vec<V4MoeExpertBurn<B>>` ParamIds & Records.
// ============================================================================

const PACK_WEIGHTS_MAX_CHUNK: usize = 8;

#[cube(launch_unchecked)]
fn moe_pack_weights_bf16_w36a_kernel<F: Float, N: Size>(
    inputs: &Sequence<Array<Vector<F, N>>>,
    output: &mut Array<Vector<bf16, N>>,
    elems_vec: usize,
    dst_k_offset: usize,
    #[define(F)] _src_dt: StorageType,
) {
    let idx = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize) + (UNIT_POS_X as usize);
    if idx >= elems_vec {
        terminate!();
    }
    let k_local = CUBE_POS_Y as usize;
    let out_idx = (dst_k_offset + k_local) * elems_vec + idx;
    let count = comptime![inputs.len()];
    #[unroll]
    for ki in 0..count {
        if k_local == ki {
            let src = inputs.index(ki);
            let v = src[idx];
            let vs = comptime!(v.size());
            let mut ov = Vector::<bf16, N>::new(bf16::cast_from(f32::new(0.0_f32)));
            #[unroll]
            for j in 0..vs {
                ov[j] = bf16::cast_from(v[j]);
            }
            output[out_idx] = ov;
        }
    }
}

#[cube(launch_unchecked)]
fn moe_unpack_weights_bwd_w36a_kernel<I: Float, O: Float, N: Size>(
    d_packed: &Array<Vector<I, N>>,
    outputs: &mut Sequence<Array<Vector<O, N>>>,
    elems_vec: usize,
    packed_ks_lo: u32,
    packed_ks_hi: u32,
    #[define(I)] _in_dt: StorageType,
    #[define(O)] _out_dt: StorageType,
) {
    let idx = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize) + (UNIT_POS_X as usize);
    if idx >= elems_vec {
        terminate!();
    }
    let out_local = CUBE_POS_Y as usize;
    let count = comptime![outputs.len()];
    #[unroll]
    for oi in 0..count {
        if out_local == oi {
            let src_k = if comptime!(oi < 4) {
                ((packed_ks_lo >> comptime!((oi * 8) as u32)) & 0xFFu32) as usize
            } else {
                ((packed_ks_hi >> comptime!(((oi - 4) * 8) as u32)) & 0xFFu32) as usize
            };
            let v = d_packed[src_k * elems_vec + idx];
            let vs = comptime!(v.size());
            let mut ov = Vector::<O, N>::new(O::cast_from(f32::new(0.0_f32)));
            #[unroll]
            for j in 0..vs {
                ov[j] = O::cast_from(v[j]);
            }
            let dst = outputs.index_mut(oi);
            dst[idx] = ov;
        }
    }
}

#[derive(Debug)]
struct MoePackWeightsFwdOp {
    inputs: Vec<TensorIr>,
    output: TensorIr,
}

impl Operation<CudaRt> for MoePackWeightsFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let srcs: Vec<CubeTensor<CudaRuntime>> = self
            .inputs
            .iter()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCuda>(ir)))
            .collect();
        let src_dt = srcs[0].dtype;
        let client = srcs[0].client.clone();
        let device = srcs[0].device.clone();
        let r = self.output.shape[1];
        let c = self.output.shape[2];
        let elems = r * c;

        let output = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            self.output.shape.clone(),
            DType::BF16,
        );

        if elems > 0 && !srcs.is_empty() {
            let vec_size = pick_row_vec_size(elems, src_dt);
            let elems_vec = elems / vec_size;
            let x_blocks = elems_vec.div_ceil(128) as u32;
            let cube_dim = CubeDim::new_1d(128);

            let mut k_off = 0usize;
            for chunk in srcs.chunks(PACK_WEIGHTS_MAX_CHUNK) {
                let mut seq_in = SequenceArg::new();
                for t in chunk {
                    seq_in.push(t.clone().into_array_arg());
                }
                unsafe {
                    moe_pack_weights_bf16_w36a_kernel::launch_unchecked(
                        &client,
                        CubeCount::Static(x_blocks, chunk.len() as u32, 1),
                        cube_dim,
                        vec_size,
                        seq_in,
                        output.clone().into_array_arg(),
                        elems_vec,
                        k_off,
                        src_dt.into(),
                    );
                }
                k_off += chunk.len();
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.output.id, output);
    }
}

#[derive(Debug)]
struct MoeUnpackWeightsBwdOp {
    d_packed: TensorIr,
    outputs: Vec<TensorIr>,
    tracked_ks: Vec<usize>,
    out_dt: DType,
}

impl Operation<CudaRt> for MoeUnpackWeightsBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let d_packed = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.d_packed));
        let in_dt = d_packed.dtype;
        let client = d_packed.client.clone();
        let device = d_packed.device.clone();
        let r = self.d_packed.shape[1];
        let c = self.d_packed.shape[2];
        let elems = r * c;

        let dsts: Vec<CubeTensor<CudaRuntime>> = self
            .outputs
            .iter()
            .map(|ir| {
                empty_device_contiguous_dtype(
                    client.clone(),
                    device.clone(),
                    ir.shape.clone(),
                    self.out_dt,
                )
            })
            .collect();

        if elems > 0 && !dsts.is_empty() {
            let vec_size = pick_row_vec_size(elems, in_dt).min(pick_row_vec_size(elems, self.out_dt));
            let elems_vec = elems / vec_size;
            let x_blocks = elems_vec.div_ceil(128) as u32;
            let cube_dim = CubeDim::new_1d(128);

            for (chunk_dst, chunk_ks) in dsts
                .chunks(PACK_WEIGHTS_MAX_CHUNK)
                .zip(self.tracked_ks.chunks(PACK_WEIGHTS_MAX_CHUNK))
            {
                let mut seq_out = SequenceArg::new();
                let mut packed_lo = 0u32;
                let mut packed_hi = 0u32;
                for (oi, (t, &src_k)) in chunk_dst.iter().zip(chunk_ks.iter()).enumerate() {
                    seq_out.push(t.clone().into_array_arg());
                    if oi < 4 {
                        packed_lo |= (src_k as u32) << ((oi * 8) as u32);
                    } else {
                        packed_hi |= (src_k as u32) << (((oi - 4) * 8) as u32);
                    }
                }
                unsafe {
                    moe_unpack_weights_bwd_w36a_kernel::launch_unchecked(
                        &client,
                        CubeCount::Static(x_blocks, chunk_dst.len() as u32, 1),
                        cube_dim,
                        vec_size,
                        d_packed.clone().into_array_arg(),
                        seq_out,
                        elems_vec,
                        packed_lo,
                        packed_hi,
                        in_dt.into(),
                        self.out_dt.into(),
                    );
                }
            }
        }

        for (ir, t) in self.outputs.iter().zip(dsts) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

fn cuda_pack_routed_weights_bf16_fwd(inputs: Vec<FusionTensor<CudaRt>>) -> FusionTensor<CudaRt> {
    let client = inputs[0].client.clone();
    let k = inputs.len();
    let r = inputs[0].shape[0];
    let c = inputs[0].shape[1];

    let mut streams = OperationStreams::default();
    for t in &inputs {
        streams.tensor(t);
    }
    let in_irs: Vec<TensorIr> = inputs.into_iter().map(|t| t.into_ir()).collect();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::from([k, r, c]), DType::BF16);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_moe_pack_weights_bf16_fwd",
        &in_irs,
        core::slice::from_ref(&out_ir),
    ));
    client
        .register(
            streams,
            ir,
            MoePackWeightsFwdOp {
                inputs: in_irs,
                output: out_ir,
            },
        )
        .pop()
        .unwrap()
}

fn cuda_unpack_routed_weights_bwd(
    d_packed: FusionTensor<CudaRt>,
    tracked_ks: &[usize],
    out_dt: DType,
) -> Vec<FusionTensor<CudaRt>> {
    let client = d_packed.client.clone();
    let r = d_packed.shape[1];
    let c = d_packed.shape[2];

    let mut streams = OperationStreams::default();
    streams.tensor(&d_packed);
    let dp_ir = d_packed.into_ir();
    let out_irs: Vec<TensorIr> = tracked_ks
        .iter()
        .map(|_| TensorIr::uninit(client.create_empty_handle(), Shape::from([r, c]), out_dt))
        .collect();
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_moe_unpack_weights_bwd",
        core::slice::from_ref(&dp_ir),
        &out_irs,
    ));
    client.register(
        streams,
        ir,
        MoeUnpackWeightsBwdOp {
            d_packed: dp_ir,
            outputs: out_irs,
            tracked_ks: tracked_ks.to_vec(),
            out_dt,
        },
    )
}

#[derive(Debug)]
struct FusedPackWeightsBwd<const K: usize>;

impl<const K: usize> Backward<Cuda, K> for FusedPackWeightsBwd<K> {
    type State = DType;

    fn backward(
        self,
        ops: Ops<Self::State, K>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let out_dt = ops.state;
        let d_packed = grads.consume::<Cuda>(&ops.node);
        let mut tracked_ks = Vec::with_capacity(K);
        let mut tracked_ids = Vec::with_capacity(K);
        for (ki, parent_opt) in ops.parents.into_iter().enumerate() {
            if let Some(node) = parent_opt {
                tracked_ks.push(ki);
                tracked_ids.push(node.id);
            }
        }
        if tracked_ks.is_empty() {
            return;
        }
        let d_slices = cuda_unpack_routed_weights_bwd(d_packed, &tracked_ks, out_dt);
        for (node_id, g) in tracked_ids.into_iter().zip(d_slices) {
            grads.register::<Cuda>(node_id, g);
        }
    }
}

macro_rules! dispatch_pack_ad {
    ($weights_ad:expr, $in_dt:expr, [$($k:literal),*]) => {
        match $weights_ad.len() {
            $(
                $k => {
                    let arr: [_; $k] = $weights_ad.try_into().ok().unwrap();
                    let nodes = core::array::from_fn(|i| arr[i].node.clone());
                    let prims: Vec<FusionTensor<CudaRt>> =
                        arr.into_iter().map(|t| t.primitive).collect();
                    match FusedPackWeightsBwd::<$k>
                        .prepare::<NoCheckpointing>(nodes)
                        .compute_bound()
                        .stateful()
                    {
                        OpsKind::Tracked(prep) => {
                            let packed = cuda_pack_routed_weights_bf16_fwd(prims);
                            prep.finish($in_dt, packed)
                        }
                        OpsKind::UnTracked(prep) => {
                            let packed = cuda_pack_routed_weights_bf16_fwd(prims);
                            prep.finish(packed)
                        }
                    }
                }
            )*
            _ => unreachable!("validated 1 <= k <= 32"),
        }
    };
}

/// Wave 36A fused expert weight pack + cast to contiguous BF16 `[K, R, C]` on
/// `Autodiff<Cuda>`, `Cuda`, or `Cuda<bf16, i32>` (`1 <= K <= 32`).
#[inline]
pub(crate) fn try_fused_pack_routed_weights_bf16<B: Backend>(
    weights: Vec<Tensor<B, 2>>,
) -> Result<Tensor<B, 3>, Vec<Tensor<B, 2>>> {
    if !w36a_pack_weights_enabled() {
        return Err(weights);
    }
    let k = weights.len();
    if !(1..=32).contains(&k) {
        return Err(weights);
    }
    let shape0 = weights[0].dims();
    let in_dt = weights[0].dtype();
    let [r, c] = shape0;
    let elems = r.saturating_mul(c);
    let vec_size = pick_row_vec_size(elems, in_dt);
    let valid = r > 0
        && c > 0
        && matches!(in_dt, DType::F32 | DType::BF16)
        && (elems / vec_size).div_ceil(128) <= 65_535
        && weights.iter().all(|w| w.dims() == shape0 && w.dtype() == in_dt);
    if !valid {
        return Err(weights);
    }

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let ws_c: Vec<Tensor<AdCuda, 2>> = try_cast(weights).ok().unwrap();
        let ws_ad: Vec<_> = ws_c
            .into_iter()
            .map(|w| w.into_primitive().tensor())
            .collect();
        let out_ad = dispatch_pack_ad!(
            ws_ad,
            in_dt,
            [
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                24, 25, 26, 27, 28, 29, 30, 31, 32
            ]
        );
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let ws_c: Vec<Tensor<Cuda, 2>> = try_cast(weights).ok().unwrap();
        let prims: Vec<FusionTensor<CudaRt>> = ws_c
            .into_iter()
            .map(|w| w.into_primitive().tensor())
            .collect();
        let out = cuda_pack_routed_weights_bf16_fwd(prims);
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let ws_c: Vec<Tensor<CudaBf16, 2>> = try_cast(weights).ok().unwrap();
        let prims: Vec<FusionTensor<CudaRt>> = ws_c
            .into_iter()
            .map(|w| w.into_primitive().tensor())
            .collect();
        let out = cuda_pack_routed_weights_bf16_fwd(prims);
        let out_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err(weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_core::tensor::TensorData;
    use burn_cuda::CudaDevice;
    use cortex_env::SplitMix64;

    struct Wave34bResetGuard;
    impl Drop for Wave34bResetGuard {
        fn drop(&mut self) {
            set_wave34b_switches(true, true);
            set_wave35d_switches(true, true, true);
            set_wave36a_mode(W36A_DEFAULT_MODE);
            set_wave39d_unperm_vec(true);
        }
    }

    fn ref_routing_fp64(
        logits: &[f32],
        bias: Option<&[f32]>,
        mask: Option<&[f32]>,
        t: usize,
        k: usize,
        top_k: usize,
        d_weights: &[f32],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut weights = vec![0.0f64; t * k];
        let mut counts = vec![0.0f64; k];
        let mut d_logits = vec![0.0f64; t * k];

        for row in 0..t {
            let valid = mask.is_none_or(|m| m[row] > 0.0);
            if !valid {
                continue;
            }
            let base = row * k;
            // Match exact F32 score + bias tie-breaking so selection agrees on exact F32 ties.
            let mut scores_f32 = vec![0.0f32; k];
            let mut biased_f32 = vec![0.0f32; k];
            for j in 0..k {
                let s = 1.0f32 / (1.0f32 + (-logits[base + j]).exp());
                scores_f32[j] = s;
                biased_f32[j] = s + bias.map_or(0.0, |b| b[j]);
            }

            let mut selected = vec![false; k];
            if top_k >= k {
                selected.fill(true);
            } else {
                for j in 0..k {
                    let mut rank = 0usize;
                    for other in 0..k {
                        if biased_f32[other] > biased_f32[j]
                            || (biased_f32[other] == biased_f32[j] && other < j)
                        {
                            rank += 1;
                        }
                    }
                    if rank < top_k {
                        selected[j] = true;
                    }
                }
            }

            let mut scores_f64 = vec![0.0f64; k];
            let mut denom = 0.0f64;
            for j in 0..k {
                let s64 = 1.0f64 / (1.0f64 + (-(logits[base + j] as f64)).exp());
                scores_f64[j] = s64;
                if selected[j] {
                    counts[j] += 1.0;
                    denom += s64;
                }
            }
            let denom_safe = denom.max(1e-20_f64);
            let mut dot_w = 0.0f64;
            for j in 0..k {
                if selected[j] {
                    let w = scores_f64[j] / denom_safe;
                    weights[base + j] = w;
                    dot_w += (d_weights[base + j] as f64) * w;
                }
            }
            for j in 0..k {
                if selected[j] {
                    let s = scores_f64[j];
                    let dw = d_weights[base + j] as f64;
                    let d_s = if denom > 1e-20_f64 {
                        (dw - dot_w) / denom
                    } else {
                        dw / 1e-20_f64
                    };
                    d_logits[base + j] = d_s * s * (1.0 - s);
                }
            }
        }
        (weights, counts, d_logits)
    }

    #[test]
    fn wave34b_isolated_routing_fp64_and_fd_parity() {
        let _guard = Wave34bResetGuard;
        set_wave34b_switches(true, true);
        let device = CudaDevice::default();
        let mut rng = SplitMix64::new(34_001);

        // 1. General FP64 + central FD parity across K={4,8,16,32} x top_k={1,2,4} (incl. top_k==K)
        //    plus multi-CTA counts reduction (T=4097) and odd counts > 256 (T=615).
        let cases: &[(usize, usize, usize, bool, bool)] = &[
            (17, 4, 1, false, false),
            (19, 4, 2, true, true),
            (13, 4, 4, true, true),
            (37, 8, 1, true, false),
            (65, 8, 2, true, true),
            (41, 8, 4, true, true),
            (53, 16, 2, true, true),
            (29, 16, 4, false, true),
            (47, 32, 1, true, true),
            (73, 32, 2, true, true),
            (35, 32, 4, true, true),
            (615, 8, 2, true, true),  // odd counts > 256, 2 blocks
            (4097, 8, 2, true, true), // multi-CTA stage-2 counts reduction
        ];

        let mut worst_w = 0.0f64;
        let mut worst_dl = 0.0f64;
        let mut worst_fd = 0.0f64;

        for &(t, k, top_k, use_bias, use_mask) in cases {
            let logits_v: Vec<f32> = (0..t * k)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 3.0)
                .collect();
            let bias_v: Vec<f32> = (0..k).map(|_| (rng.next_f32() - 0.5) * 0.4).collect();
            let mask_v: Vec<f32> = (0..t)
                .map(|i| if i % 7 == 3 { 0.0f32 } else { 1.0f32 })
                .collect();
            let dw_v: Vec<f32> = (0..t * k)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 1.5)
                .collect();

            let (ref_w, ref_c, ref_dl) = ref_routing_fp64(
                &logits_v,
                use_bias.then_some(bias_v.as_slice()),
                use_mask.then_some(mask_v.as_slice()),
                t,
                k,
                top_k,
                &dw_v,
            );

            let l_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(logits_v.clone(), [t, k]), &device)
                .require_grad();
            let b_t = use_bias.then(|| {
                Tensor::<AdCuda, 1>::from_data(TensorData::new(bias_v.clone(), [k]), &device)
            });
            let m_t = use_mask.then(|| {
                Tensor::<AdCuda, 1>::from_data(TensorData::new(mask_v.clone(), [t]), &device)
            });
            let dw_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(dw_v.clone(), [t, k]), &device);

            let (w_t, c_t) = try_fused_moe_routing(l_t.clone(), b_t.clone(), m_t.clone(), top_k)
                .expect("fused routing AdCuda");
            assert_eq!(w_t.dtype(), DType::F32);
            assert_eq!(c_t.dtype(), DType::F32);
            assert!(!c_t.is_require_grad(), "counts_dev must be untracked");

            let loss = (w_t.clone() * dw_t).sum();
            let grads = loss.backward();
            let dl_got = l_t.grad(&grads).expect("d_logits").into_data().to_vec::<f32>().unwrap();
            let w_got = w_t.into_data().to_vec::<f32>().unwrap();
            let c_got = c_t.into_data().to_vec::<f32>().unwrap();

            for (g, r) in w_got.iter().zip(ref_w.iter()) {
                assert!(g.is_finite());
                worst_w = worst_w.max((*g as f64 - *r).abs());
            }
            for (g, r) in dl_got.iter().zip(ref_dl.iter()) {
                assert!(g.is_finite());
                worst_dl = worst_dl.max((*g as f64 - *r).abs());
            }
            for j in 0..k {
                assert_eq!(
                    c_got[j] as f64, ref_c[j],
                    "exact count mismatch T={t} K={k} top_k={top_k} expert={j}: got {} ref {}",
                    c_got[j], ref_c[j]
                );
            }

            // Pure `Cuda<bf16, i32>` forward parity (including BF16 mask and odd counts > 256!)
            if t == 615 || (t <= 73 && use_mask) {
                let l_bf = Tensor::<CudaBf16, 2>::from_data(
                    TensorData::new(logits_v.clone(), [t, k]),
                    (&device, DType::F32),
                );
                let b_bf = use_bias.then(|| {
                    Tensor::<CudaBf16, 1>::from_data(
                        TensorData::new(bias_v.clone(), [k]),
                        (&device, DType::F32),
                    )
                });
                let m_bf = use_mask.then(|| {
                    Tensor::<CudaBf16, 1>::from_data(
                        TensorData::new(mask_v.clone(), [t]),
                        (&device, DType::BF16),
                    )
                });
                let (w_bf, c_bf) = try_fused_moe_routing(l_bf, b_bf, m_bf, top_k)
                    .expect("fused routing CudaBf16");
                assert_eq!(w_bf.dtype(), DType::F32);
                assert_eq!(c_bf.dtype(), DType::F32);
                assert_eq!(w_bf.into_data().to_vec::<f32>().unwrap(), w_got);
                assert_eq!(c_bf.into_data().to_vec::<f32>().unwrap(), c_got);
            }

            // Central finite-difference check on small non-tie shapes.
            if t <= 37 && k <= 16 {
                let eps = 2e-3_f32;
                for idx in (0..t * k).step_by((t * k / 12).max(1)) {
                    let mut lp = logits_v.clone();
                    let mut lm = logits_v.clone();
                    lp[idx] += eps;
                    lm[idx] -= eps;
                    let eval_scalar = |lv: Vec<f32>| -> f64 {
                        let lt = Tensor::<Cuda, 2>::from_data(TensorData::new(lv, [t, k]), &device);
                        let bt = use_bias.then(|| {
                            Tensor::<Cuda, 1>::from_data(TensorData::new(bias_v.clone(), [k]), &device)
                        });
                        let mt = use_mask.then(|| {
                            Tensor::<Cuda, 1>::from_data(TensorData::new(mask_v.clone(), [t]), &device)
                        });
                        let (wt, _) = try_fused_moe_routing(lt, bt, mt, top_k).unwrap();
                        wt.into_data()
                            .to_vec::<f32>()
                            .unwrap()
                            .iter()
                            .zip(dw_v.iter())
                            .map(|(&w, &d)| (w as f64) * (d as f64))
                            .sum()
                    };
                    // Skip FD point if perturbation flipped a near-tie discrete Top-K boundary.
                    let row = idx / k;
                    let (wp, _, _) = ref_routing_fp64(
                        &lp,
                        use_bias.then_some(bias_v.as_slice()),
                        use_mask.then_some(mask_v.as_slice()),
                        t,
                        k,
                        top_k,
                        &dw_v,
                    );
                    let (wm, _, _) = ref_routing_fp64(
                        &lm,
                        use_bias.then_some(bias_v.as_slice()),
                        use_mask.then_some(mask_v.as_slice()),
                        t,
                        k,
                        top_k,
                        &dw_v,
                    );
                    let same_support = (0..k).all(|j| (wp[row * k + j] > 0.0) == (wm[row * k + j] > 0.0));
                    if same_support {
                        let fd = (eval_scalar(lp) - eval_scalar(lm)) / (2.0 * eps as f64);
                        worst_fd = worst_fd.max((dl_got[idx] as f64 - fd).abs());
                    }
                }
            }
        }
        assert!(worst_w < 1e-6, "routing fwd max err {worst_w:.2e}");
        assert!(worst_dl < 1e-6, "routing bwd max err {worst_dl:.2e}");
        assert!(worst_fd < 2e-4, "routing central FD max err {worst_fd:.2e}");

        // 2. Edge cases: exact ties (lowest index wins), zero-mask rows, denom < 1e-20 clamp deriv,
        //    denom == 0 (-100), saturated +100, and exact odd count > 256 (307 out of 307 valid).
        let edge_logits = vec![
            // Row 0: all equal -> must pick lowest indices {0, 1} (or {0,1,2,3} for top_k=4)
            0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            // Row 1: partial ties at high value -> must pick {1, 2} (not 4 or 6)
            -1.0, 2.0, 2.0, 0.5, 2.0, -0.5, 2.0, 1.5,
            // Row 2: masked out -> weights == 0, d_logits == 0, excluded from counts
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
            // Row 3: denom < 1e-20 (`sigmoid(-50) ~ 1.93e-22`), exact clamp deriv `dw / 1e-20 * s * (1 - s)`
            -50.0, -50.0, -52.0, -53.0, -54.0, -55.0, -56.0, -57.0,
            // Row 4: underflow denom == 0 (`sigmoid(-100) == 0`), finite zero grads
            -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0,
            // Row 5: saturated positive (`sigmoid(+100) == 1`), finite zero grads
            100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0,
        ];
        let edge_mask = vec![1.0f32, 1.0, 0.0, 1.0, 1.0, 1.0];
        let edge_dw: Vec<f32> = (0..6 * 8).map(|i| ((i % 5) as f32) - 1.7).collect();
        for &tk in &[1usize, 2, 4] {
            let (ref_w, ref_c, ref_dl) = ref_routing_fp64(
                &edge_logits,
                None,
                Some(&edge_mask),
                6,
                8,
                tk,
                &edge_dw,
            );
            let lt = Tensor::<AdCuda, 2>::from_data(TensorData::new(edge_logits.clone(), [6, 8]), &device)
                .require_grad();
            let mt = Tensor::<AdCuda, 1>::from_data(TensorData::new(edge_mask.clone(), [6]), &device);
            let dwt = Tensor::<AdCuda, 2>::from_data(TensorData::new(edge_dw.clone(), [6, 8]), &device);
            let (wt, ct) = try_fused_moe_routing(lt.clone(), None, Some(mt), tk).unwrap();
            let grads = (wt.clone() * dwt).sum().backward();
            let w_got = wt.into_data().to_vec::<f32>().unwrap();
            let c_got = ct.into_data().to_vec::<f32>().unwrap();
            let dl_got = lt.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();
            assert_eq!(c_got.iter().map(|&v| v as f64).collect::<Vec<_>>(), ref_c);
            for i in 0..6 * 8 {
                assert!(w_got[i].is_finite() && dl_got[i].is_finite());
                assert!(
                    (w_got[i] as f64 - ref_w[i]).abs() < 1e-6,
                    "edge w mismatch tk={tk} i={i}: got {} ref {}",
                    w_got[i],
                    ref_w[i]
                );
                assert!(
                    (dl_got[i] as f64 - ref_dl[i]).abs() < 1e-6,
                    "edge dl mismatch tk={tk} i={i}: got {} ref {}",
                    dl_got[i],
                    ref_dl[i]
                );
            }
            // Verify Row 3 (`denom < 1e-20`) actually has non-zero exact clamp derivative!
            assert!(
                dl_got[3 * 8].abs() > 1e-3,
                "Row 3 denom<1e-20 clamp deriv must be non-zero, got {}",
                dl_got[3 * 8]
            );
        }

        // Exact odd count = 307 (> 256 where BF16 would round to 308!)
        let odd_t = 307usize;
        let mut odd_logits = vec![-2.0f32; odd_t * 8];
        for r in 0..odd_t {
            odd_logits[r * 8 + 3] = 2.0;
            odd_logits[r * 8 + 5] = 1.5;
        }
        let (_, c_odd) = try_fused_moe_routing(
            Tensor::<CudaBf16, 2>::from_data(TensorData::new(odd_logits, [odd_t, 8]), (&device, DType::F32)),
            None,
            None,
            2,
        )
        .unwrap();
        assert_eq!(
            c_odd.into_data().to_vec::<f32>().unwrap(),
            vec![0.0, 0.0, 0.0, 307.0, 0.0, 307.0, 0.0, 0.0]
        );

        // 3. Interleaved `gate_up` Weighted-SwiGLU parity vs FP64 (F32 & BF16, prepend_one=true/false)
        let mut worst_igu_f = 0.0f64;
        let mut worst_igu_g = 0.0f64;
        for &prepend_one in &[true, false] {
            let t = 19usize;
            let k = 8usize;
            let e = if prepend_one { k + 1 } else { k };
            let e_ff = 128usize;
            let gu_v: Vec<f32> = (0..t * e * 2 * e_ff)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 1.5)
                .collect();
            let mut w_v = vec![0.0f32; t * k];
            for r in 0..t {
                w_v[r * k + (r % k)] = 0.6;
                w_v[r * k + ((r + 3) % k)] = 0.4;
            }
            let dy_v: Vec<f32> = (0..t * e * e_ff).map(|_| rng.next_f32() - 0.5).collect();

            let gu_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(gu_v.clone(), [t, e, 2 * e_ff]), &device)
                .require_grad();
            let w_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(w_v.clone(), [t, k]), &device)
                .require_grad();
            let dy_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_v.clone(), [t, e, e_ff]), &device);

            let out_t = try_fused_moe_weighted_swiglu_interleaved(gu_t.clone(), w_t.clone(), prepend_one)
                .expect("interleaved swiglu");
            let grads = (out_t.clone() * dy_t).sum().backward();
            let out_got = out_t.into_data().to_vec::<f32>().unwrap();
            let dgu_got = gu_t.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();
            let dw_got = w_t.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();

            for r in 0..t {
                for ei in 0..e {
                    let w = if prepend_one && ei == 0 {
                        1.0f64
                    } else {
                        w_v[r * k + if prepend_one { ei - 1 } else { ei }] as f64
                    };
                    let mut dw_ref = 0.0f64;
                    for c in 0..e_ff {
                        let g_idx = (r * e + ei) * 2 * e_ff + c;
                        let u_idx = g_idx + e_ff;
                        let o_idx = (r * e + ei) * e_ff + c;
                        let g = gu_v[g_idx] as f64;
                        let u = gu_v[u_idx] as f64;
                        let dy = dy_v[o_idx] as f64;
                        let s = 1.0 / (1.0 + (-g).exp());
                        let gs = g * s;
                        let y_ref = gs * u * w;
                        let dg_ref = dy * w * u * s * (1.0 + g * (1.0 - s));
                        let du_ref = dy * w * gs;
                        dw_ref += dy * gs * u;
                        worst_igu_f = worst_igu_f.max((out_got[o_idx] as f64 - y_ref).abs());
                        worst_igu_g = worst_igu_g.max((dgu_got[g_idx] as f64 - dg_ref).abs());
                        worst_igu_g = worst_igu_g.max((dgu_got[u_idx] as f64 - du_ref).abs());
                    }
                    if !(prepend_one && ei == 0) {
                        let w_idx = r * k + if prepend_one { ei - 1 } else { ei };
                        worst_igu_g = worst_igu_g.max((dw_got[w_idx] as f64 - dw_ref).abs());
                    }
                }
            }
        }
        assert!(worst_igu_f < 1e-5, "interleaved swiglu fwd err {worst_igu_f:.2e}");
        assert!(worst_igu_g < 1e-4, "interleaved swiglu bwd err {worst_igu_g:.2e}");

        eprintln!(
            "[Wave34B isolated parity] PASS: routing w={worst_w:.2e} dl={worst_dl:.2e} fd={worst_fd:.2e} | interleaved_gu fwd={worst_igu_f:.2e} bwd={worst_igu_g:.2e}"
        );
    }

    #[test]
    fn wave35d_isolated_sparse_moe_parity() {
        let _guard = Wave34bResetGuard;
        set_wave34b_switches(true, true);
        set_wave35d_switches(true, true, true);
        let device = CudaDevice::default();
        let mut rng = SplitMix64::new(35_001);

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| {
                    assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                    (x - y).abs()
                })
                .fold(0.0f32, f32::max)
        };

        // 1. Verify skip_zero_w_bwd composed with try_fused_moe_routing matches exact unskipped
        //    backward including denom < 1e-20 (logits = -50) and score == 0.0 (logits = -100)!
        {
            let t = 24usize;
            let k = 8usize;
            let e_ff = 64usize;
            let mut logits_v: Vec<f32> = (0..t * k)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 2.5)
                .collect();
            for j in 0..k {
                logits_v[2 * k + j] = -50.0 - j as f32; // denom < 1e-20
                logits_v[3 * k + j] = -100.0; // score == 0.0
            }
            let mask_v: Vec<f32> = (0..t).map(|i| if i == 4 { 0.0 } else { 1.0 }).collect();
            let gu_v: Vec<f32> = (0..t * (k + 1) * 2 * e_ff)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 1.2)
                .collect();
            let dy_v: Vec<f32> = (0..t * (k + 1) * e_ff)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.8)
                .collect();

            let run_case = |skip_zero: bool| {
                set_wave35d_switches(skip_zero, true, true);
                let l_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(logits_v.clone(), [t, k]), &device)
                    .require_grad();
                let m_t = Tensor::<AdCuda, 1>::from_data(TensorData::new(mask_v.clone(), [t]), &device);
                let gu_t = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(gu_v.clone(), [t, k + 1, 2 * e_ff]),
                    &device,
                )
                .require_grad();
                let dy_t = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(dy_v.clone(), [t, k + 1, e_ff]),
                    &device,
                );
                let (w_t, _) = try_fused_moe_routing(l_t.clone(), None, Some(m_t), 2).unwrap();
                let out = try_fused_moe_weighted_swiglu_interleaved_routed(gu_t.clone(), w_t, true)
                    .unwrap();
                let g = (out * dy_t).sum().backward();
                (
                    l_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap(),
                    gu_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap(),
                )
            };
            let (dl_ref, dgu_ref) = run_case(false);
            let (dl_sk, dgu_sk) = run_case(true);
            assert_eq!(dl_ref, dl_sk, "skip_zero_w_bwd must be bit-exact on d_logits");
            assert_eq!(dgu_ref, dgu_sk, "skip_zero_w_bwd must be bit-exact on d_gate_up");
            assert!(dl_sk[2 * k].abs() > 0.0, "denom<1e-20 row must keep exact non-zero grad");
            set_wave35d_switches(true, true, true);
        }

        // 2. Verify try_fused_swiglu_interleaved (F32 & BF16) vs FP64.
        {
            let t = 37usize;
            let ff = 128usize;
            let gu_v: Vec<f32> = (0..t * 2 * ff)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 1.5)
                .collect();
            let dy_v: Vec<f32> = (0..t * ff).map(|_| rng.next_f32() - 0.5).collect();
            let gu_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(gu_v.clone(), [t, 2 * ff]), &device)
                .require_grad();
            let dy_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(dy_v.clone(), [t, ff]), &device);
            let out_t = try_fused_swiglu_interleaved(gu_t.clone()).unwrap();
            let grads = (out_t.clone() * dy_t).sum().backward();
            let out_got = out_t.into_data().to_vec::<f32>().unwrap();
            let dgu_got = gu_t.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();
            let mut wf = 0.0f64;
            let mut wg = 0.0f64;
            for r in 0..t {
                for c in 0..ff {
                    let g = gu_v[r * 2 * ff + c] as f64;
                    let u = gu_v[r * 2 * ff + ff + c] as f64;
                    let d = dy_v[r * ff + c] as f64;
                    let s = 1.0 / (1.0 + (-g).exp());
                    let gs = g * s;
                    wf = wf.max((out_got[r * ff + c] as f64 - gs * u).abs());
                    wg = wg.max((dgu_got[r * 2 * ff + c] as f64 - d * u * s * (1.0 + g * (1.0 - s))).abs());
                    wg = wg.max((dgu_got[r * 2 * ff + ff + c] as f64 - d * gs).abs());
                }
            }
            assert!(wf < 1e-5 && wg < 1e-4, "swiglu_interleaved err fwd={wf:.2e} bwd={wg:.2e}");
        }

        // 3. Isolated try_fused_moe_sparse_routed_bf16 parity vs dense Burn BF16 reference:
        //    Covers model dims (192/128), non-multiple-of-64 dims (48/32, 80/48),
        //    empty experts (first/middle/last), masked rows, all-masked rows,
        //    split_k == 1 (T=17) and split_k > 1 (T=2048), out_bf16={true,false}, and CudaBf16!
        let cases: &[(usize, usize, usize, usize, usize, bool, u8)] = &[
            (1, 192, 8, 2, 128, true, 0),     // single token, 6 empty experts!
            (17, 48, 4, 1, 32, false, 0),     // non-mult-64 K/N, top_k=1, out F32
            (65, 80, 6, 2, 48, true, 1),      // non-mult-64 K/N, masked rows + empty expert 0 & last
            (19, 192, 8, 2, 128, true, 2),    // ALL rows masked (active_tot == 0)!
            (307, 192, 8, 2, 128, false, 1),  // odd > 256 tokens, empty middle expert, out F32
            (2048, 192, 8, 2, 128, true, 1),  // Split-K > 1 in dW_gu & dW_dn!
        ];

        let mut worst_y = 0.0f32;
        let mut worst_dx = 0.0f32;
        let mut worst_dw = 0.0f32;
        let mut worst_dwgu = 0.0f32;
        let mut worst_dwdn = 0.0f32;
        let mut worst_dys = 0.0f32;

        for &(t, d, k, top_k, e_ff, out_bf16, mode) in cases {
            let x_v: Vec<f32> = (0..t * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.6).collect();
            let ys_v: Vec<f32> = (0..t * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.4).collect();
            let wgu_v: Vec<f32> = (0..k * d * 2 * e_ff)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.15)
                .collect();
            let wdn_v: Vec<f32> = (0..k * e_ff * d)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.15)
                .collect();
            let dy_v: Vec<f32> = (0..t * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5).collect();

            let mut w_v = vec![0.0f32; t * k];
            if mode != 2 {
                for r in 0..t {
                    if mode == 1 && r % 7 == 3 {
                        continue; // masked token
                    }
                    // Pick top_k distinct experts; in mode==1 leave expert 0, k/2, and k-1 empty!
                    let mut chosen = 0usize;
                    let mut cand = r % k;
                    while chosen < top_k {
                        let skip = mode == 1 && (cand == 0 || cand == k / 2 || cand == k - 1);
                        if !skip && w_v[r * k + cand] == 0.0 {
                            w_v[r * k + cand] = if chosen == 0 { 0.65 } else { 0.35 / (top_k - 1).max(1) as f32 };
                            chosen += 1;
                        }
                        cand = (cand + 1) % k;
                    }
                }
            }

            // Dense reference on AdCuda (exact same BF16 inputs -> isolates grouped GEMM + sparse routing math)
            let x_ref = Tensor::<AdCuda, 2>::from_data(TensorData::new(x_v.clone(), [t, d]), (&device, DType::BF16))
                .require_grad();
            let w_ref = Tensor::<AdCuda, 2>::from_data(TensorData::new(w_v.clone(), [t, k]), (&device, DType::F32))
                .require_grad();
            let wgu_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(wgu_v.clone(), [k, d, 2 * e_ff]), (&device, DType::BF16))
                .require_grad();
            let wdn_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(wdn_v.clone(), [k, e_ff, d]), (&device, DType::BF16))
                .require_grad();
            let ys_ref = Tensor::<AdCuda, 2>::from_data(TensorData::new(ys_v.clone(), [t, d]), (&device, DType::BF16))
                .require_grad();

            let wgu_cat = wgu_ref
                .clone()
                .swap_dims(0, 1)
                .reshape([d, k * 2 * e_ff]);
            let wdn_cat = wdn_ref.clone().reshape([k * e_ff, d]);
            let gu_ref = x_ref.clone().matmul(wgu_cat).reshape([t, k, 2 * e_ff]);
            let h_ref = try_fused_moe_weighted_swiglu_interleaved_impl(gu_ref, w_ref.clone(), false, true)
                .unwrap();
            let yr_ref = h_ref.reshape([t, k * e_ff]).matmul(wdn_cat);
            let y_ref = if out_bf16 {
                ys_ref.clone() + yr_ref
            } else {
                (ys_ref.clone() + yr_ref).cast(burn_core::tensor::FloatDType::F32)
            };
            let dy_ref = Tensor::<AdCuda, 2>::from_data(
                TensorData::new(dy_v.clone(), [t, d]),
                (&device, if out_bf16 { DType::BF16 } else { DType::F32 }),
            );
            let g_ref = (y_ref.clone() * dy_ref).sum().backward();

            // Sparse Grouped BF16 Tensor-Core under test
            let x_sp = Tensor::<AdCuda, 2>::from_data(TensorData::new(x_v.clone(), [t, d]), (&device, DType::BF16))
                .require_grad();
            let w_sp = Tensor::<AdCuda, 2>::from_data(TensorData::new(w_v.clone(), [t, k]), (&device, DType::F32))
                .require_grad();
            let wgu_sp = Tensor::<AdCuda, 3>::from_data(TensorData::new(wgu_v.clone(), [k, d, 2 * e_ff]), (&device, DType::BF16))
                .require_grad();
            let wdn_sp = Tensor::<AdCuda, 3>::from_data(TensorData::new(wdn_v.clone(), [k, e_ff, d]), (&device, DType::BF16))
                .require_grad();
            let ys_sp = Tensor::<AdCuda, 2>::from_data(TensorData::new(ys_v.clone(), [t, d]), (&device, DType::BF16))
                .require_grad();

            let y_sp = try_fused_moe_sparse_routed_bf16(
                x_sp.clone(),
                w_sp.clone(),
                wgu_sp.clone(),
                wdn_sp.clone(),
                ys_sp.clone(),
                top_k,
                out_bf16,
            )
            .expect("sparse routed bf16");
            assert_eq!(y_sp.dtype(), if out_bf16 { DType::BF16 } else { DType::F32 });

            let dy_sp = Tensor::<AdCuda, 2>::from_data(
                TensorData::new(dy_v.clone(), [t, d]),
                (&device, if out_bf16 { DType::BF16 } else { DType::F32 }),
            );
            let g_sp = (y_sp.clone() * dy_sp).sum().backward();

            let to_f32 = |t2: Tensor<Cuda, 2>| t2.into_data().convert::<f32>().to_vec::<f32>().unwrap();
            let to_f32_3 = |t3: Tensor<Cuda, 3>| t3.into_data().convert::<f32>().to_vec::<f32>().unwrap();

            let ey = max_diff(
                &y_ref.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                &y_sp.clone().into_data().convert::<f32>().to_vec::<f32>().unwrap(),
            );
            let edx = max_diff(&to_f32(x_ref.grad(&g_ref).unwrap()), &to_f32(x_sp.grad(&g_sp).unwrap()));
            let edw = max_diff(&to_f32(w_ref.grad(&g_ref).unwrap()), &to_f32(w_sp.grad(&g_sp).unwrap()));
            let edwgu = max_diff(
                &to_f32_3(wgu_ref.grad(&g_ref).unwrap()),
                &to_f32_3(wgu_sp.grad(&g_sp).unwrap()),
            );
            let edwdn = max_diff(
                &to_f32_3(wdn_ref.grad(&g_ref).unwrap()),
                &to_f32_3(wdn_sp.grad(&g_sp).unwrap()),
            );
            let edys = max_diff(
                &to_f32(ys_ref.grad(&g_ref).unwrap()),
                &to_f32(ys_sp.grad(&g_sp).unwrap()),
            );

            worst_y = worst_y.max(ey);
            worst_dx = worst_dx.max(edx);
            worst_dw = worst_dw.max(edw);
            worst_dwgu = worst_dwgu.max(edwgu);
            worst_dwdn = worst_dwdn.max(edwdn);
            worst_dys = worst_dys.max(edys);

            // Tolerance scales mildly with sqrt(T) for BF16 weight-grad accumulation over T=2048.
            let dw_tol = if t >= 1024 { 2.5e-1 } else { 4e-2 };
            assert!(
                ey < 2e-2 && edx < 2e-2 && edw < 4e-2 && edwgu < dw_tol && edwdn < dw_tol && edys < 1e-2,
                "W35D sparse case T={t} D={d} K={k} tk={top_k} F={e_ff} bf={out_bf16} mode={mode}: y={ey:.2e} dx={edx:.2e} dw={edw:.2e} dwgu={edwgu:.2e} dwdn={edwdn:.2e} dys={edys:.2e}"
            );

            // Verify empty experts have EXACT 0.0 weight gradients!
            if mode == 1 {
                let dwgu_v = to_f32_3(wgu_sp.grad(&g_sp).unwrap());
                let dwdn_v = to_f32_3(wdn_sp.grad(&g_sp).unwrap());
                for &ek in &[0usize, k / 2, k - 1] {
                    let gu_sl = &dwgu_v[ek * d * 2 * e_ff..(ek + 1) * d * 2 * e_ff];
                    let dn_sl = &dwdn_v[ek * e_ff * d..(ek + 1) * e_ff * d];
                    assert!(gu_sl.iter().all(|&v| v == 0.0), "empty expert {ek} dW_gu non-zero");
                    assert!(dn_sl.iter().all(|&v| v == 0.0), "empty expert {ek} dW_dn non-zero");
                }
            }

            // Pure Cuda<bf16, i32> forward parity!
            if out_bf16 && t <= 307 {
                let y_pb = try_fused_moe_sparse_routed_bf16(
                    Tensor::<CudaBf16, 2>::from_data(TensorData::new(x_v, [t, d]), (&device, DType::BF16)),
                    Tensor::<CudaBf16, 2>::from_data(TensorData::new(w_v, [t, k]), (&device, DType::F32)),
                    Tensor::<CudaBf16, 3>::from_data(TensorData::new(wgu_v, [k, d, 2 * e_ff]), (&device, DType::BF16)),
                    Tensor::<CudaBf16, 3>::from_data(TensorData::new(wdn_v, [k, e_ff, d]), (&device, DType::BF16)),
                    Tensor::<CudaBf16, 2>::from_data(TensorData::new(ys_v, [t, d]), (&device, DType::BF16)),
                    top_k,
                    true,
                )
                .unwrap();
                assert_eq!(y_pb.dtype(), DType::BF16);
                let epb = max_diff(
                    &y_sp.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                    &y_pb.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                );
                assert!(epb < 1e-4, "W35D pure CudaBf16 mismatch T={t}: {epb:.2e}");
            }
        }

        eprintln!(
            "[Wave35D isolated sparse MoE parity] ALL PASS: y={worst_y:.2e} dx={worst_dx:.2e} dw={worst_dw:.2e} dwgu={worst_dwgu:.2e} dwdn={worst_dwdn:.2e} dys={worst_dys:.2e}"
        );
    }

    #[test]
    fn wave36a_isolated_pack_routing_sum_order_parity() {
        let _guard = Wave34bResetGuard;
        set_wave34b_switches(true, true);
        set_wave35d_switches(true, true, true);
        set_wave36a_mode(W36A_DEFAULT_MODE);
        let device = CudaDevice::default();
        let mut rng = SplitMix64::new(36_001);

        // 1. Fused expert weight pack + cast (`try_fused_pack_routed_weights_bf16`):
        //    K in {1, 2, 4, 8, 12, 16, 32}, aligned & unaligned shapes, F32->BF16 & BF16->BF16,
        //    all-tracked, partially-frozen, and untracked, plus Cuda & CudaBf16!
        let pack_cases: &[(usize, usize, usize, u8)] = &[
            (1, 192, 256, 0),
            (2, 17, 19, 0),    // unaligned scalar vec_size=1
            (4, 34, 15, 1),    // vec_size=2, partially frozen
            (8, 192, 256, 0),  // canonical W_gu (1 launch!)
            (8, 128, 192, 1),  // canonical W_dn, partially frozen
            (12, 64, 128, 2),  // chunked (8 + 4), only ends tracked
            (16, 32, 64, 0),   // chunked (8 + 8)
            (32, 16, 32, 1),   // max K=32 (4 chunks of 8), odd tracked
        ];
        for &(k, r, c, track_mode) in pack_cases {
            let mut raw_ws: Vec<Vec<f32>> = Vec::with_capacity(k);
            for _ in 0..k {
                raw_ws.push(
                    (0..r * c)
                        .map(|_| (rng.next_f32() * 2.0 - 1.0) * 1.25)
                        .collect(),
                );
            }
            let dy_v: Vec<f32> = (0..k * r * c)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.75)
                .collect();

            let is_tracked = |i: usize| match track_mode {
                0 => true,
                1 => i % 2 == 1,
                _ => i == 0 || i + 1 == k,
            };

            // A) AMP F32 -> BF16 on AdCuda
            let mut ws_ref = Vec::with_capacity(k);
            let mut ws_fused = Vec::with_capacity(k);
            for (i, v) in raw_ws.iter().enumerate() {
                let mut tr =
                    Tensor::<AdCuda, 2>::from_data(TensorData::new(v.clone(), [r, c]), &device);
                let mut tf =
                    Tensor::<AdCuda, 2>::from_data(TensorData::new(v.clone(), [r, c]), &device);
                if is_tracked(i) {
                    tr = tr.require_grad();
                    tf = tf.require_grad();
                }
                ws_ref.push(tr);
                ws_fused.push(tf);
            }
            let packed_ref = Tensor::stack::<3>(ws_ref.clone(), 0)
                .cast(burn_core::tensor::FloatDType::BF16);
            let packed_fused = try_fused_pack_routed_weights_bf16(ws_fused.clone())
                .expect("fused pack AdCuda F32->BF16");
            assert_eq!(packed_fused.dtype(), DType::BF16);
            assert_eq!(packed_fused.dims(), [k, r, c]);

            let ref_f = packed_ref
                .clone()
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap();
            let fus_f = packed_fused
                .clone()
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(ref_f, fus_f, "W36A pack fwd bit mismatch K={k} [{r},{c}]");

            let dy_bf = Tensor::<AdCuda, 3>::from_data(
                TensorData::new(dy_v.clone(), [k, r, c]),
                (&device, DType::BF16),
            );
            let g_ref = (packed_ref * dy_bf.clone()).sum().backward();
            let g_fus = (packed_fused * dy_bf).sum().backward();
            for i in 0..k {
                if is_tracked(i) {
                    let gr = ws_ref[i]
                        .grad(&g_ref)
                        .expect("ref grad")
                        .into_data()
                        .to_vec::<f32>()
                        .unwrap();
                    let gf = ws_fused[i]
                        .grad(&g_fus)
                        .expect("fused grad")
                        .into_data()
                        .to_vec::<f32>()
                        .unwrap();
                    assert_eq!(
                        gr, gf,
                        "W36A pack bwd bit mismatch K={k} [{r},{c}] exp={i} mode={track_mode}"
                    );
                } else {
                    assert!(
                        ws_fused[i].grad(&g_fus).is_none(),
                        "frozen expert {i} must not receive grad"
                    );
                }
            }

            // B) Pure Cuda<bf16, i32> BF16 -> BF16
            let ws_bf: Vec<Tensor<CudaBf16, 2>> = raw_ws
                .iter()
                .map(|v| {
                    Tensor::<CudaBf16, 2>::from_data(
                        TensorData::new(v.clone(), [r, c]),
                        (&device, DType::BF16),
                    )
                })
                .collect();
            let pb_ref = Tensor::stack::<3>(ws_bf.clone(), 0)
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap();
            let pb_fus = try_fused_pack_routed_weights_bf16(ws_bf)
                .expect("fused pack CudaBf16")
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(pb_ref, pb_fus, "W36A pack CudaBf16 bit mismatch K={k} [{r},{c}]");
        }

        // 2. General Top-K sum order (top_k=3, 8; K=32 bit 31; exact ties; biased negative logits;
        //    clamp +-1 ULP near 1e-20; sigmoid underflow; all-masked & empty experts)
        for &(k, top_k) in &[(8usize, 3usize), (16, 3), (32, 3), (32, 8)] {
            let t = 20usize;
            let mut logits_v: Vec<f32> = (0..t * k)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 2.5)
                .collect();
            let mut bias_v: Vec<f32> = (0..k).map(|_| (rng.next_f32() - 0.5) * 0.6).collect();
            logits_v[k - 1] = 4.0;
            bias_v[k - 1] = 0.5;
            for j in 0..k {
                logits_v[k + j] = 0.25; // exact ties -> 0..top_k
                logits_v[3 * k + j] = -100.0; // sigmoid underflow -> weights==0, counted
                logits_v[4 * k + j] = -52.0 - (j % 4) as f32 * 0.1; // denom < 1e-20, w > 0
            }
            let target_s = (1e-20_f64 / top_k as f64) as f32;
            let base_z = -((1.0f64 / target_s as f64 - 1.0).ln()) as f32;
            for j in 0..k {
                logits_v[5 * k + j] = base_z - 0.5;
                logits_v[6 * k + j] = base_z - 0.5;
            }
            for s_i in 0..top_k {
                let ej = k - 1 - s_i * 2 % k;
                logits_v[5 * k + ej] = base_z + (s_i as f32) * 1e-5;
                logits_v[6 * k + ej] = base_z - 2e-4 - (s_i as f32) * 1e-5;
            }

            let mut mask_v = vec![1.0f32; t];
            mask_v[2] = 0.0;
            let dw_v: Vec<f32> = (0..t * k)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 1.2)
                .collect();

            let lt = Tensor::<AdCuda, 2>::from_data(TensorData::new(logits_v.clone(), [t, k]), &device)
                .require_grad();
            let bt = Tensor::<AdCuda, 1>::from_data(TensorData::new(bias_v.clone(), [k]), &device);
            let mt = Tensor::<AdCuda, 1>::from_data(TensorData::new(mask_v.clone(), [t]), &device);
            let dwt = Tensor::<AdCuda, 2>::from_data(TensorData::new(dw_v.clone(), [t, k]), &device);
            let (wt, ct) = try_fused_moe_routing(lt.clone(), Some(bt), Some(mt), top_k)
                .expect("routing general top_k");
            let grads = (wt.clone() * dwt).sum().backward();
            let w_got = wt.into_data().to_vec::<f32>().unwrap();
            let c_got = ct.into_data().to_vec::<f32>().unwrap();
            let dl_got = lt.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();

            assert!(w_got.iter().all(|v| v.is_finite()) && dl_got.iter().all(|v| v.is_finite()));
            assert!(w_got[k - 1] > 0.0, "bit k-1 must be selected on row 0");
            assert_eq!(c_got.iter().sum::<f32>(), ((t - 1) * top_k) as f32);
            assert!(w_got[3 * k..4 * k].iter().all(|&v| v == 0.0), "underflow row weights must be 0");
            assert!(
                (0..k).map(|j| dl_got[4 * k + j].abs()).fold(0.0f32, f32::max) > 1e-4,
                "row 4 clamp grad must be non-zero"
            );

            for &row in &[5usize, 6usize] {
                let mut scores = vec![0.0f32; k];
                let mut biased = vec![0.0f32; k];
                for j in 0..k {
                    scores[j] = 1.0f32 / (1.0f32 + (-logits_v[row * k + j]).exp());
                    biased[j] = scores[j] + bias_v[j];
                }
                let mut sel = vec![false; k];
                for j in 0..k {
                    let rank = (0..k)
                        .filter(|&o| biased[o] > biased[j] || (biased[o] == biased[j] && o < j))
                        .count();
                    if rank < top_k {
                        sel[j] = true;
                    }
                }
                let mut denom_f32 = 0.0f32;
                for j in 0..k {
                    if sel[j] {
                        denom_f32 += scores[j];
                    }
                }
                let inv_d = 1.0f32 / denom_f32.max(ROUTING_MIN_DENOM);
                let mut dot_w = 0.0f32;
                for j in 0..k {
                    if sel[j] {
                        let w_ref = scores[j] * inv_d;
                        assert!(
                            (w_got[row * k + j] - w_ref).abs() <= 1e-5,
                            "clamp boundary fwd mismatch K={k} tk={top_k} row={row} j={j}"
                        );
                        dot_w += dw_v[row * k + j] * w_ref;
                    }
                }
                for j in 0..k {
                    if sel[j] {
                        let dl_ref = if denom_f32 > ROUTING_MIN_DENOM {
                            (dw_v[row * k + j] - dot_w) * (scores[j] * inv_d) * (1.0 - scores[j])
                        } else {
                            dw_v[row * k + j] * (scores[j] * ROUTING_INV_MIN_DENOM) * (1.0 - scores[j])
                        };
                        let err = (dl_got[row * k + j] - dl_ref).abs();
                        assert!(
                            err <= 2e-5 * dl_ref.abs().max(1.0),
                            "clamp boundary bwd flip K={k} tk={top_k} row={row} j={j}: got={} ref={} denom={denom_f32:e}",
                            dl_got[row * k + j],
                            dl_ref
                        );
                    }
                }
            }
        }

        // 3. K=32 (bit 31!) + top_k=3/8 + sigmoid underflow + all-masked + empty expert sparse MoE!
        for &(t, d, k, top_k, e_ff, all_masked) in &[
            (24usize, 64usize, 8usize, 2usize, 32usize, false),
            (19, 64, 8, 3, 32, false),
            (17, 64, 32, 8, 32, false),
            (12, 64, 8, 2, 32, true),
        ] {
            let x_v: Vec<f32> = (0..t * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5).collect();
            let ys_v: Vec<f32> = (0..t * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.3).collect();
            let mut l_v: Vec<f32> = (0..t * k).map(|_| (rng.next_f32() * 2.0 - 1.0) * 2.0).collect();
            let mut bias_v = vec![0.0f32; k];
            bias_v[0] = -10.0;
            bias_v[k - 1] = 0.6;
            for j in 0..k {
                l_v[j] = -100.0;
                l_v[k + j] = -50.0 - (j % 3) as f32;
            }
            let mask_v: Vec<f32> = if all_masked {
                vec![0.0f32; t]
            } else {
                (0..t).map(|i| if i == 2 { 0.0 } else { 1.0 }).collect()
            };
            let wgu_v: Vec<f32> = (0..k * d * 2 * e_ff)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.15)
                .collect();
            let wdn_v: Vec<f32> = (0..k * e_ff * d)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.15)
                .collect();
            let dy_v: Vec<f32> = (0..t * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5).collect();

            let xt = Tensor::<AdCuda, 2>::from_data(TensorData::new(x_v, [t, d]), (&device, DType::BF16))
                .require_grad();
            let yst = Tensor::<AdCuda, 2>::from_data(TensorData::new(ys_v, [t, d]), (&device, DType::BF16))
                .require_grad();
            let lt = Tensor::<AdCuda, 2>::from_data(TensorData::new(l_v, [t, k]), &device)
                .require_grad();
            let bt = Tensor::<AdCuda, 1>::from_data(TensorData::new(bias_v, [k]), &device);
            let mt = Tensor::<AdCuda, 1>::from_data(TensorData::new(mask_v, [t]), &device);
            let wgut = Tensor::<AdCuda, 3>::from_data(TensorData::new(wgu_v, [k, d, 2 * e_ff]), (&device, DType::BF16))
                .require_grad();
            let wdnt = Tensor::<AdCuda, 3>::from_data(TensorData::new(wdn_v, [k, e_ff, d]), (&device, DType::BF16))
                .require_grad();
            let dyt = Tensor::<AdCuda, 2>::from_data(TensorData::new(dy_v, [t, d]), (&device, DType::BF16));

            let (wt, _ct) = try_fused_moe_routing(lt.clone(), Some(bt), Some(mt), top_k).unwrap();
            let y = try_fused_moe_sparse_routed_bf16(
                xt.clone(),
                wt,
                wgut.clone(),
                wdnt.clone(),
                yst.clone(),
                top_k,
                true,
            )
            .unwrap();
            let g = (y.clone() * dyt).sum().backward();
            let y_v = y.into_data().convert::<f32>().to_vec::<f32>().unwrap();
            let dwgu_v = wgut.grad(&g).unwrap().into_data().convert::<f32>().to_vec::<f32>().unwrap();
            let dwdn_v = wdnt.grad(&g).unwrap().into_data().convert::<f32>().to_vec::<f32>().unwrap();
            assert!(y_v.iter().all(|v| v.is_finite()));
            assert!(dwgu_v[..d * 2 * e_ff].iter().all(|&v| v == 0.0), "empty expert 0 dW_gu non-zero");
            assert!(dwdn_v[..e_ff * d].iter().all(|&v| v == 0.0), "empty expert 0 dW_dn non-zero");
        }

        eprintln!("[Wave36A isolated pack + routing sum-order + K=32 sparse parity] ALL PASS");
    }

    #[test]
    fn wave39d_sparse_moe_unpermute_vec_parity() {
        let _guard = Wave34bResetGuard;
        set_wave34b_switches(true, true);
        set_wave35d_switches(true, true, true);
        set_wave36a_mode(W36A_DEFAULT_MODE);
        let device = CudaDevice::default();
        let client = CudaRuntime::client(&device);
        let mut rng = SplitMix64::new(39_501);

        // 1. Direct kernel-level bit-exact parity across dims (incl. d_vec > 32 loop wrap),
        //    top_k in {1, 2, 3, 8}, add_shared in {false, true}, BF16 & F32 outputs,
        //    missing-slot sentinel 0xFFFF_FFFF in every position, and non-commutative ascending-order values.
        let configs: &[(usize, usize, usize)] = &[
            (1, 16, 1),
            (7, 48, 2),
            (19, 80, 3),
            (65, 192, 2),
            (37, 256, 3),
            (29, 384, 8), // d_vec = 48 > 32 (2 loop iterations)
        ];

        for &(t_len, d_model, top_k) in configs {
            let m_rows = (t_len * top_k).max(1);
            let mut y_perm_f32: Vec<f32> = (0..m_rows * d_model)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 1.5)
                .collect();
            let y_shared_f32: Vec<f32> = (0..t_len * d_model)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.8)
                .collect();

            // Build tok_pos with sentinels in first/middle/last/all slots + non-commutative sum order on row 0
            let mut tok_pos_u32 = vec![0xFFFF_FFFFu32; t_len * top_k];
            let mut next_p = 0u32;
            for r in 0..t_len {
                for s in 0..top_k {
                    let is_missing = (r % 5 == 1 && s == 0)
                        || (r % 5 == 2 && s + 1 == top_k)
                        || (r % 5 == 3) // all slots missing!
                        || (r % 7 == 4 && top_k >= 3 && s == 1);
                    if !is_missing && (next_p as usize) < m_rows {
                        tok_pos_u32[r * top_k + s] = next_p;
                        next_p += 1;
                    }
                }
            }
            // Inject non-commutative ascending-order magnitudes on row 0 if top_k >= 3
            if top_k >= 3 && tok_pos_u32[0] != 0xFFFF_FFFF && tok_pos_u32[1] != 0xFFFF_FFFF && tok_pos_u32[2] != 0xFFFF_FFFF {
                let p0 = tok_pos_u32[0] as usize;
                let p1 = tok_pos_u32[1] as usize;
                let p2 = tok_pos_u32[2] as usize;
                for c in 0..d_model {
                    y_perm_f32[p0 * d_model + c] = 1024.0;
                    y_perm_f32[p1 * d_model + c] = 0.0625;
                    y_perm_f32[p2 * d_model + c] = -1024.0;
                }
            }

            let y_perm_t = Tensor::<InnerCuda, 2>::from_data(
                TensorData::new(y_perm_f32, [m_rows, d_model]),
                (&device, DType::BF16),
            )
            .into_primitive()
            .tensor();
            let y_shared_t = Tensor::<InnerCuda, 2>::from_data(
                TensorData::new(y_shared_f32, [t_len, d_model]),
                (&device, DType::BF16),
            )
            .into_primitive()
            .tensor();
            let tok_pos_i32: Vec<i32> = tok_pos_u32.iter().map(|&v| v as i32).collect();
            let tok_pos_t = Tensor::<InnerCuda, 1, burn_core::tensor::Int>::from_data(
                TensorData::new(tok_pos_i32, [t_len * top_k]),
                &device,
            )
            .into_primitive();

            for &add_shared in &[false, true] {
                for &out_bf16 in &[false, true] {
                    let out_dt = if out_bf16 { DType::BF16 } else { DType::F32 };
                    let out_scalar = empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([t_len, d_model]),
                        out_dt,
                    );
                    let out_vec = empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([t_len, d_model]),
                        out_dt,
                    );
                    unsafe {
                        moe_sparse_unpermute_add_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static(t_len.div_ceil(4) as u32, 1, 1),
                            CubeDim::new_2d(32, 4),
                            8usize,
                            y_perm_t.clone().into_array_arg(),
                            y_shared_t.clone().into_array_arg(),
                            tok_pos_t.clone().into_array_arg(),
                            out_scalar.clone().into_array_arg(),
                            t_len,
                            d_model / 8,
                            top_k,
                            add_shared,
                            out_dt.into(),
                        );
                        if out_bf16 {
                            moe_sparse_unpermute_add_bf16_w39d_kernel::launch_unchecked(
                                &client,
                                CubeCount::Static(t_len.div_ceil(4) as u32, 1, 1),
                                CubeDim::new_2d(32, 4),
                                y_perm_t.clone().into_array_arg(),
                                y_shared_t.clone().into_array_arg(),
                                tok_pos_t.clone().into_array_arg(),
                                out_vec.clone().into_array_arg(),
                                t_len,
                                d_model / 8,
                                top_k,
                                add_shared,
                            );
                        } else {
                            moe_sparse_unpermute_add_f32_w39d_kernel::launch_unchecked(
                                &client,
                                CubeCount::Static(t_len.div_ceil(4) as u32, 1, 1),
                                CubeDim::new_2d(32, 4),
                                y_perm_t.clone().into_array_arg(),
                                y_shared_t.clone().into_array_arg(),
                                tok_pos_t.clone().into_array_arg(),
                                out_vec.clone().into_array_arg(),
                                t_len,
                                d_model / 8,
                                top_k,
                                add_shared,
                            );
                        }
                    }
                    let got_s = Tensor::<InnerCuda, 2>::from_primitive(TensorPrimitive::Float(out_scalar))
                        .into_data()
                        .convert::<f32>()
                        .to_vec::<f32>()
                        .unwrap();
                    let got_v = Tensor::<InnerCuda, 2>::from_primitive(TensorPrimitive::Float(out_vec))
                        .into_data()
                        .convert::<f32>()
                        .to_vec::<f32>()
                        .unwrap();
                    assert_eq!(
                        got_s, got_v,
                        "W39D unpermute bit mismatch T={t_len} D={d_model} tk={top_k} add_shared={add_shared} bf16={out_bf16}"
                    );
                }
            }
        }

        // 2. End-to-end try_fused_moe_sparse_routed_bf16 fwd+bwd bit-exact parity (vec=false vs vec=true)
        for &out_bf16 in &[false, true] {
            let (t, d, k, top_k, e_ff) = (67usize, 192usize, 8usize, 2usize, 128usize);
            let x_v: Vec<f32> = (0..t * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5).collect();
            let ys_v: Vec<f32> = (0..t * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.4).collect();
            let wgu_v: Vec<f32> = (0..k * d * 2 * e_ff).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.12).collect();
            let wdn_v: Vec<f32> = (0..k * e_ff * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.12).collect();
            let dy_v: Vec<f32> = (0..t * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5).collect();
            let mut w_v = vec![0.0f32; t * k];
            for r in 0..t {
                if r % 9 == 2 { continue; }
                w_v[r * k + (r % k)] = 0.6;
                w_v[r * k + ((r + 3) % k)] = 0.4;
            }
            let run = |vec_on: bool| {
                set_wave39d_unperm_vec(vec_on);
                let x = Tensor::<AdCuda, 2>::from_data(TensorData::new(x_v.clone(), [t, d]), (&device, DType::BF16)).require_grad();
                let w = Tensor::<AdCuda, 2>::from_data(TensorData::new(w_v.clone(), [t, k]), (&device, DType::F32)).require_grad();
                let wgu = Tensor::<AdCuda, 3>::from_data(TensorData::new(wgu_v.clone(), [k, d, 2 * e_ff]), (&device, DType::BF16)).require_grad();
                let wdn = Tensor::<AdCuda, 3>::from_data(TensorData::new(wdn_v.clone(), [k, e_ff, d]), (&device, DType::BF16)).require_grad();
                let ys = Tensor::<AdCuda, 2>::from_data(TensorData::new(ys_v.clone(), [t, d]), (&device, DType::BF16)).require_grad();
                let dy = Tensor::<AdCuda, 2>::from_data(TensorData::new(dy_v.clone(), [t, d]), (&device, if out_bf16 { DType::BF16 } else { DType::F32 }));
                let y = try_fused_moe_sparse_routed_bf16(x.clone(), w.clone(), wgu.clone(), wdn.clone(), ys.clone(), top_k, out_bf16).unwrap();
                let g = (y.clone() * dy).sum().backward();
                (
                    y.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                    x.grad(&g).unwrap().into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                    w.grad(&g).unwrap().into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                )
            };
            let (y0, dx0, dw0) = run(false);
            let (y1, dx1, dw1) = run(true);
            assert_eq!(y0, y1, "W39D sparse_routed fwd bit mismatch out_bf16={out_bf16}");
            assert_eq!(dx0, dx1, "W39D sparse_routed dX bit mismatch out_bf16={out_bf16}");
            assert_eq!(dw0, dw1, "W39D sparse_routed dW bit mismatch out_bf16={out_bf16}");
        }
        eprintln!("[Wave39D sparse MoE unpermute vectorized writeback parity] ALL BIT-EXACT PASS");
    }

    #[ignore = "Wave 39D RTX 5070 Ti 2-run synced interleaved A/B: isolated MoE unpermute + full V4MoeModel"]
    #[test]
    fn wave39d_rtx5070ti_moe_unperm_ab_benchmark() {
        use std::fmt::Write as _;
        use std::time::Instant;
        use burn_core::tensor::Int as BurnInt;
        use crate::v4_config::{PAIR_JOINT_COUNT_TACTICAL, V4Config};
        use crate::v4_moe_burn::V4MoeModel;
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};

        let _guard = Wave34bResetGuard;
        set_wave34b_switches(true, true);
        set_wave35d_switches(true, true, true);
        set_wave36a_mode(W36A_DEFAULT_MODE);
        set_wave38b_mask(W38B_DEFAULT_MASK);

        let device = CudaDevice::default();
        let client = CudaRuntime::client(&device);
        let bs = 512usize;
        let ba = 16usize;
        let d_model = 192usize;
        let top_k = 2usize;

        for run in 1..=2usize {
            eprintln!("=== Wave 39D D2 MoE Unpermute A/B Run {run}/2 (B={bs}, A={ba}, D={d_model}) ===");

            // 1. Isolated unpermute kernel A/B (scalar vs vec) for BF16+shared, BF16 bwd, and F32+shared
            for &bn in &[16usize, 32, 64] {
                let t_len = bs * bn;
                let m_rows = t_len * top_k;
                let y_perm_t = empty_device_contiguous_dtype(client.clone(), device.clone(), Shape::from([m_rows, d_model]), DType::BF16);
                let y_shared_t = empty_device_contiguous_dtype(client.clone(), device.clone(), Shape::from([t_len, d_model]), DType::BF16);
                let mut rng = SplitMix64::new(39_600 + bn as u64);
                let tok_pos_i32: Vec<i32> = (0..t_len * top_k)
                    .map(|i| ((i * 7 + (rng.next_u64() as usize % 5)) % m_rows) as i32)
                    .collect();
                let tok_pos_t = Tensor::<InnerCuda, 1, BurnInt>::from_data(
                    TensorData::new(tok_pos_i32, [t_len * top_k]),
                    &device,
                )
                .into_primitive();

                for &(tag, out_bf16, add_shared) in &[
                    ("bf16+sh", true, true),
                    ("bf16_dx", true, false),
                    ("f32+sh ", false, true),
                ] {
                    let out_dt = if out_bf16 { DType::BF16 } else { DType::F32 };
                    let out_t = empty_device_contiguous_dtype(client.clone(), device.clone(), Shape::from([t_len, d_model]), out_dt);
                    let mut us_s = Vec::with_capacity(20);
                    let mut us_v = Vec::with_capacity(20);
                    let rep = 16usize;
                    let launch_one = |vec_on: bool| unsafe {
                        if vec_on {
                            if out_bf16 {
                                moe_sparse_unpermute_add_bf16_w39d_kernel::launch_unchecked(
                                    &client,
                                    CubeCount::Static(t_len.div_ceil(4) as u32, 1, 1),
                                    CubeDim::new_2d(32, 4),
                                    y_perm_t.clone().into_array_arg(),
                                    y_shared_t.clone().into_array_arg(),
                                    tok_pos_t.clone().into_array_arg(),
                                    out_t.clone().into_array_arg(),
                                    t_len,
                                    d_model / 8,
                                    top_k,
                                    add_shared,
                                );
                            } else {
                                moe_sparse_unpermute_add_f32_w39d_kernel::launch_unchecked(
                                    &client,
                                    CubeCount::Static(t_len.div_ceil(4) as u32, 1, 1),
                                    CubeDim::new_2d(32, 4),
                                    y_perm_t.clone().into_array_arg(),
                                    y_shared_t.clone().into_array_arg(),
                                    tok_pos_t.clone().into_array_arg(),
                                    out_t.clone().into_array_arg(),
                                    t_len,
                                    d_model / 8,
                                    top_k,
                                    add_shared,
                                );
                            }
                        } else {
                            moe_sparse_unpermute_add_kernel::launch_unchecked(
                                &client,
                                CubeCount::Static(t_len.div_ceil(4) as u32, 1, 1),
                                CubeDim::new_2d(32, 4),
                                8usize,
                                y_perm_t.clone().into_array_arg(),
                                y_shared_t.clone().into_array_arg(),
                                tok_pos_t.clone().into_array_arg(),
                                out_t.clone().into_array_arg(),
                                t_len,
                                d_model / 8,
                                top_k,
                                add_shared,
                                out_dt.into(),
                            );
                        }
                    };
                    for &vec_on in &[false, true] {
                        for _ in 0..4 { launch_one(vec_on); }
                        InnerCuda::sync(&device).expect("warm");
                    }
                    for _ in 0..20 {
                        for &vec_on in &[false, true] {
                            InnerCuda::sync(&device).expect("pre");
                            let t0 = Instant::now();
                            for _ in 0..rep { launch_one(vec_on); }
                            InnerCuda::sync(&device).expect("post");
                            let u = t0.elapsed().as_secs_f64() * 1e6 / rep as f64;
                            if vec_on { us_v.push(u); } else { us_s.push(u); }
                        }
                    }
                    us_s.sort_by(|a, b| a.total_cmp(b));
                    us_v.sort_by(|a, b| a.total_cmp(b));
                    let ms = us_s[us_s.len() / 2];
                    let mv = us_v[us_v.len() / 2];
                    eprintln!(
                        "[W39D ISO-UNPERM {tag} R{run} T={t_len:5} N={bn:2}] scalar={:6.1}/{ms:6.1}us vec={:6.1}/{mv:6.1}us ({:.2}x)",
                        us_s[0], us_v[0], ms / mv
                    );
                }
            }

            // 2. Full V4MoeModel (B=512, A=16, N in {16, 32, 64}): AMP-BF16 train+AdamW & pure-BF16 infer
            let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
            for &bn in &[16usize, 32, 64] {
                let mut rng = SplitMix64::new(39_700 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pair_t = Tensor::<AdCuda, 3, BurnInt>::from_data(TensorData::new(codes.clone(), [bs, bn, bn]), &device);
                let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.base.entity_dim], [bs, bn, cfg.base.entity_dim]), &device);
                let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]), &device);
                let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.base.action_dim], [bs, ba, cfg.base.action_dim]), &device);
                let ai_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);

                let m0 = V4MoeModel::<AdCuda>::new(cfg, &device).unwrap().with_amp_bf16(true);
                let mut models = [m0.clone(), m0];
                let mut optims = [
                    V4FusedAdamW::<AdCuda>::new(V4FusedAdamWConfig::default()),
                    V4FusedAdamW::<AdCuda>::new(V4FusedAdamWConfig::default()),
                ];
                let steps = 8usize;
                let mut tr_ms = [Vec::with_capacity(steps), Vec::with_capacity(steps)];
                for (ci, &vec_on) in [false, true].iter().enumerate() {
                    set_wave39d_unperm_vec(vec_on);
                    for _ in 0..2 {
                        let (o, _) = models[ci].forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                        let g = l.backward();
                        let m = models[ci].clone();
                        models[ci] = optims[ci].step(1e-4, m, g);
                    }
                }
                for _ in 0..steps {
                    for (ci, &vec_on) in [false, true].iter().enumerate() {
                        set_wave39d_unperm_vec(vec_on);
                        AdCuda::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        let (o, _) = models[ci].forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                        let g = l.backward();
                        let m = models[ci].clone();
                        models[ci] = optims[ci].step(1e-4, m, g);
                        AdCuda::sync(&device).expect("post");
                        tr_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                for v in &mut tr_ms { v.sort_by(|a, b| a.total_cmp(b)); }
                let (m0, m1) = (tr_ms[0][steps / 2], tr_ms[1][steps / 2]);
                let mut line_tr = format!("[W39D V4Moe TRAIN     R{run} A={ba:2} N={bn:2}]");
                let _ = write!(line_tr, " scalar={:5.2}/{m0:5.2}ms vec={:5.2}/{m1:5.2}ms ({:.3}x)", tr_ms[0][0], tr_ms[1][0], m0 / m1);
                eprintln!("{line_tr}");

                let bf_model = V4MoeModel::<CudaBf16>::new(cfg, &device).unwrap();
                let pair_b = Tensor::<CudaBf16, 3, BurnInt>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.base.entity_dim], [bs, bn, cfg.base.entity_dim]), (&device, DType::BF16));
                let mask_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let goal_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]), (&device, DType::BF16));
                let act_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.base.action_dim], [bs, ba, cfg.base.action_dim]), (&device, DType::BF16));
                let ai_b = Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_b = Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let mut inf_ms = [Vec::with_capacity(12), Vec::with_capacity(12)];
                for &vec_on in &[false, true] {
                    set_wave39d_unperm_vec(vec_on);
                    for _ in 0..3 {
                        let (o, _) = bf_model.forward_with_counts(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), ai_b.clone(), ti_b.clone());
                        std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits));
                    }
                    CudaBf16::sync(&device).expect("warm");
                }
                for _ in 0..12 {
                    for (ci, &vec_on) in [false, true].iter().enumerate() {
                        set_wave39d_unperm_vec(vec_on);
                        CudaBf16::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        let (o, _) = bf_model.forward_with_counts(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), ai_b.clone(), ti_b.clone());
                        std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits));
                        CudaBf16::sync(&device).expect("post");
                        inf_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                for v in &mut inf_ms { v.sort_by(|a, b| a.total_cmp(b)); }
                let (i0, i1) = (inf_ms[0][6], inf_ms[1][6]);
                eprintln!(
                    "[W39D V4Moe INFER     R{run} A={ba:2} N={bn:2}] scalar={:5.2}/{i0:5.2}ms vec={:5.2}/{i1:5.2}ms ({:.3}x)",
                    inf_ms[0][0], inf_ms[1][0], i0 / i1
                );
            }
        }
    }
}
