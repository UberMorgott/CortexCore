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
use std::sync::atomic::{AtomicBool, Ordering};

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
use burn_cuda::Cuda;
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
pub(crate) fn set_wave34b_switches(fused_routing: bool, interleaved_gu: bool) {
    ENABLE_FUSED_MOE_ROUTING.store(fused_routing, Ordering::Relaxed);
    ENABLE_FUSED_MOE_INTERLEAVED_GU.store(interleaved_gu, Ordering::Relaxed);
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
fn moe_routing_fwd_kernel<M: Float>(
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
                let sm_base = tid * 32usize;
                let mut j = 0usize;
                while j < k {
                    let z = logits[row_base + j];
                    s_scores[sm_base + j] = 1.0f32 / (1.0f32 + (0.0f32 - z).exp());
                    j += 1usize;
                }

                let mut denom = f32::new(0.0_f32);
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
                    denom += s_scores[sm_base + best_idx];
                    step += 1usize;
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
                    moe_routing_fwd_kernel::launch_unchecked(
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
                    moe_routing_fwd_kernel::launch_unchecked(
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

/// Attempts Wave 34B fused MoE Top-K Routing on `AdCuda`, `Cuda`, or `Cuda<bf16, i32>`.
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

    if w == 0.0f32 && !write_dw_row {
        if comptime!(need_dgu) {
            let zero_v = Vector::<F, N>::new(F::cast_from(0.0f32));
            let mut c = lane;
            while c < e_ff_vec {
                d_gate_up[gate_base + c] = zero_v;
                d_gate_up[up_base + c] = zero_v;
                c += 32usize;
            }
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
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dgu = if need_dgu { outs.next() } else { None };
    let dw = if need_dw { outs.next() } else { None };
    (dgu, dw)
}

#[derive(Debug)]
struct FusedMoeWeightedSwiGluInterleavedBwd;

impl Backward<Cuda, 2> for FusedMoeWeightedSwiGluInterleavedBwd {
    type State = (FusionTensor<CudaRt>, FusionTensor<CudaRt>, bool);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (gate_up, weights, prepend_one) = ops.state;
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
pub(crate) fn try_fused_moe_weighted_swiglu_interleaved<B: Backend>(
    gate_up: Tensor<B, 3>,
    weights: Tensor<B, 2>,
    prepend_one: bool,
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
                prep.finish((gu_p, w_p, prepend_one), out)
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
}
