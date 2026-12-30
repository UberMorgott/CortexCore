//! Wave 20: Custom fused CubeCL `#[cube]` CUDA kernels for `V4Model` with asynchronous
//! `burn-fusion` stream submission and exact analytic `burn-autodiff` `Backward` passes.
//!
//! Dispatched via zero-overhead `TypeId::of::<B>()` for both `Autodiff<Cuda>` (training)
//! and `Cuda` (`.valid()` inference), leaving `NdArray`/`Wgpu` fallbacks untouched.

use core::any::{Any, TypeId};
use std::collections::HashMap;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

use burn_autodiff::Autodiff;
use burn_autodiff::checkpoint::base::Checkpointer;
use burn_autodiff::checkpoint::strategy::NoCheckpointing;
use burn_autodiff::grads::Gradients;
use burn_autodiff::ops::{Backward, Ops, OpsKind};
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Int as BurnInt, Tensor, TensorPrimitive, bf16};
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

use crate::v4_config::PairBiasSpec;

type InnerCuda = CubeBackend<CudaRuntime, f32, i32, u8>;
type CudaRt = FusionCubeRuntime<CudaRuntime>;
type AdCuda = Autodiff<Cuda, NoCheckpointing>;
type CudaBf16 = Cuda<bf16, i32>;

#[cfg(test)]
static ENABLE_FUSED_SOFTMAX: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_FUSED_RMSNORM: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_FUSED_SWIGLU: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_FUSED_SWIGLU_BF16: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_FUSED_MOE_WEIGHTED_SWIGLU: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_FUSED_RES_RMSNORM_FILM: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_FLASH_ATTN: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_FLASH_PAIR_BIAS: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_BF16_FLASH_PAIR_BIAS: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_CMMA_FLASH_PAIR_BIAS_FWD: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_CMMA_FLASH_PAIR_BIAS_BWD: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static WAVE35B_PACKED_MODE: AtomicU8 = AtomicU8::new(3);
#[cfg(test)]
static WAVE36B_BWD_HIST_WARPS: AtomicU8 = AtomicU8::new(4);
#[cfg(test)]
static WAVE36B_BWD_BF16X2_IO: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static WAVE38C_FWD_BF16X2_IO: AtomicBool = AtomicBool::new(true);

#[cfg(test)]
pub(crate) fn set_kernel_switches(softmax: bool, rmsnorm: bool, swiglu: bool) {
    ENABLE_FUSED_SOFTMAX.store(softmax, Ordering::Relaxed);
    ENABLE_FUSED_RMSNORM.store(rmsnorm, Ordering::Relaxed);
    ENABLE_FUSED_SWIGLU.store(swiglu, Ordering::Relaxed);
    ENABLE_FUSED_SWIGLU_BF16.store(swiglu, Ordering::Relaxed);
    ENABLE_FUSED_MOE_WEIGHTED_SWIGLU.store(swiglu, Ordering::Relaxed);
    ENABLE_FUSED_RES_RMSNORM_FILM.store(rmsnorm, Ordering::Relaxed);
    ENABLE_FLASH_ATTN.store(false, Ordering::Relaxed);
    ENABLE_FLASH_PAIR_BIAS.store(false, Ordering::Relaxed);
    ENABLE_BF16_FLASH_PAIR_BIAS.store(false, Ordering::Relaxed);
    ENABLE_CMMA_FLASH_PAIR_BIAS_FWD.store(false, Ordering::Relaxed);
    ENABLE_CMMA_FLASH_PAIR_BIAS_BWD.store(false, Ordering::Relaxed);
    WAVE35B_PACKED_MODE.store(u8::from(swiglu), Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn set_all_kernel_switches(
    softmax: bool,
    rmsnorm: bool,
    swiglu: bool,
    flash_attn: bool,
) {
    ENABLE_FUSED_SOFTMAX.store(softmax, Ordering::Relaxed);
    ENABLE_FUSED_RMSNORM.store(rmsnorm, Ordering::Relaxed);
    ENABLE_FUSED_SWIGLU.store(swiglu, Ordering::Relaxed);
    ENABLE_FUSED_SWIGLU_BF16.store(swiglu, Ordering::Relaxed);
    ENABLE_FUSED_MOE_WEIGHTED_SWIGLU.store(swiglu, Ordering::Relaxed);
    ENABLE_FUSED_RES_RMSNORM_FILM.store(rmsnorm, Ordering::Relaxed);
    ENABLE_FLASH_ATTN.store(flash_attn, Ordering::Relaxed);
    ENABLE_FLASH_PAIR_BIAS.store(flash_attn, Ordering::Relaxed);
    ENABLE_BF16_FLASH_PAIR_BIAS.store(flash_attn, Ordering::Relaxed);
    ENABLE_CMMA_FLASH_PAIR_BIAS_FWD.store(flash_attn, Ordering::Relaxed);
    ENABLE_CMMA_FLASH_PAIR_BIAS_BWD.store(flash_attn, Ordering::Relaxed);
    WAVE35B_PACKED_MODE.store(
        u8::from(swiglu) | (u8::from(flash_attn) << 1),
        Ordering::Relaxed,
    );
}

#[cfg(test)]
pub(crate) fn set_wave35b_packed_mode(mode: u8) {
    WAVE35B_PACKED_MODE.store(mode & 3, Ordering::Relaxed);
}

#[inline]
pub(crate) fn wave35b_packed_gate_up_enabled() -> bool {
    #[cfg(test)]
    {
        swiglu_enabled() && (WAVE35B_PACKED_MODE.load(Ordering::Relaxed) & 1) != 0
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
pub(crate) fn wave35b_packed_qkv_enabled() -> bool {
    #[cfg(test)]
    {
        flash_pair_bias_enabled() && (WAVE35B_PACKED_MODE.load(Ordering::Relaxed) & 2) != 0
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[cfg(test)]
pub(crate) fn set_wave28_switches(flash_pair_bias: bool, bf16_flash_pair_bias: bool) {
    ENABLE_FLASH_PAIR_BIAS.store(flash_pair_bias, Ordering::Relaxed);
    ENABLE_BF16_FLASH_PAIR_BIAS.store(bf16_flash_pair_bias, Ordering::Relaxed);
    ENABLE_CMMA_FLASH_PAIR_BIAS_FWD.store(bf16_flash_pair_bias, Ordering::Relaxed);
    ENABLE_CMMA_FLASH_PAIR_BIAS_BWD.store(bf16_flash_pair_bias, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn set_wave34c_switches(cmma_fwd: bool, cmma_bwd: bool) {
    ENABLE_CMMA_FLASH_PAIR_BIAS_FWD.store(cmma_fwd, Ordering::Relaxed);
    ENABLE_CMMA_FLASH_PAIR_BIAS_BWD.store(cmma_bwd, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn set_wave36b_bwd_switches(hist_warps: u8, bf16x2_io: bool) {
    WAVE36B_BWD_HIST_WARPS.store(hist_warps.clamp(1, 4), Ordering::Relaxed);
    WAVE36B_BWD_BF16X2_IO.store(bf16x2_io, Ordering::Relaxed);
}

#[inline]
fn wave36b_bwd_max_hist_warps() -> u32 {
    #[cfg(test)]
    {
        u32::from(WAVE36B_BWD_HIST_WARPS.load(Ordering::Relaxed).clamp(1, 4))
    }
    #[cfg(not(test))]
    {
        4u32
    }
}

#[cfg(test)]
#[inline]
fn wave36b_bwd_bf16x2_io_enabled() -> bool {
    WAVE36B_BWD_BF16X2_IO.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn set_wave38c_fwd_bf16x2_io(enabled: bool) {
    WAVE38C_FWD_BF16X2_IO.store(enabled, Ordering::Relaxed);
}

#[cfg(test)]
#[inline]
fn wave38c_fwd_bf16x2_io_enabled() -> bool {
    WAVE38C_FWD_BF16X2_IO.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn set_wave31b_switches(
    bf16_swiglu: bool,
    moe_weighted_swiglu: bool,
    res_rmsnorm_film: bool,
) {
    ENABLE_FUSED_SWIGLU_BF16.store(bf16_swiglu, Ordering::Relaxed);
    ENABLE_FUSED_MOE_WEIGHTED_SWIGLU.store(moe_weighted_swiglu, Ordering::Relaxed);
    ENABLE_FUSED_RES_RMSNORM_FILM.store(res_rmsnorm_film, Ordering::Relaxed);
}

#[inline]
fn swiglu_bf16_enabled() -> bool {
    #[cfg(test)]
    {
        swiglu_enabled() && ENABLE_FUSED_SWIGLU_BF16.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn moe_weighted_swiglu_enabled() -> bool {
    #[cfg(test)]
    {
        swiglu_enabled() && ENABLE_FUSED_MOE_WEIGHTED_SWIGLU.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn res_rmsnorm_film_enabled() -> bool {
    #[cfg(test)]
    {
        rmsnorm_enabled() && ENABLE_FUSED_RES_RMSNORM_FILM.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn flash_attn_enabled() -> bool {
    #[cfg(test)]
    {
        ENABLE_FLASH_ATTN.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn flash_pair_bias_enabled() -> bool {
    #[cfg(test)]
    {
        ENABLE_FLASH_ATTN.load(Ordering::Relaxed) && ENABLE_FLASH_PAIR_BIAS.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn bf16_flash_pair_bias_enabled() -> bool {
    #[cfg(test)]
    {
        flash_pair_bias_enabled() && ENABLE_BF16_FLASH_PAIR_BIAS.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn cmma_flash_pair_bias_fwd_enabled() -> bool {
    #[cfg(test)]
    {
        bf16_flash_pair_bias_enabled() && ENABLE_CMMA_FLASH_PAIR_BIAS_FWD.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn cmma_flash_pair_bias_bwd_enabled() -> bool {
    #[cfg(test)]
    {
        bf16_flash_pair_bias_enabled() && ENABLE_CMMA_FLASH_PAIR_BIAS_BWD.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn softmax_enabled() -> bool {
    #[cfg(test)]
    {
        ENABLE_FUSED_SOFTMAX.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn rmsnorm_enabled() -> bool {
    #[cfg(test)]
    {
        ENABLE_FUSED_RMSNORM.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[inline]
fn swiglu_enabled() -> bool {
    #[cfg(test)]
    {
        ENABLE_FUSED_SWIGLU.load(Ordering::Relaxed)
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
fn cols_mode_for(cols: usize) -> u32 {
    if cols <= 32 {
        0
    } else if cols <= 64 {
        1
    } else {
        2
    }
}

// ============================================================================
// Kernel #1: Fused scale + [pair_bias] + pad_penalty + row-wise Softmax
// ============================================================================

#[cube(launch_unchecked)]
fn fused_softmax_fwd_kernel(
    qk: &Array<f32>,
    pair_bias: &Array<f32>,
    pad_penalty: &Array<f32>,
    out: &mut Array<f32>,
    scale: f32,
    rows_per_batch: usize,
    cols: usize,
    #[comptime] has_bias: bool,
    #[comptime] cols_mode: u32,
) {
    let lane = UNIT_POS_X as usize;
    let local_row = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if local_row >= rows_per_batch {
        terminate!();
    }

    let batch_idx = CUBE_POS_Y as usize;
    let row = batch_idx * rows_per_batch + local_row;
    let row_base = row * cols;
    let pad_base = batch_idx * cols;
    let neg_inf = f32::new(-3.4028234e38_f32);
    let zero = f32::new(0.0_f32);

    if comptime!(cols_mode == 0) {
        let b0 = lane < cols;
        let mut v0 = neg_inf;
        if b0 {
            let idx = row_base + lane;
            let mut s = qk[idx] * scale + pad_penalty[pad_base + lane];
            if comptime!(has_bias) {
                s += pair_bias[idx];
            }
            v0 = s;
        }
        let m = plane_max(v0);
        let mut e0 = zero;
        if b0 {
            e0 = (v0 - m).exp();
        }
        let inv_s = 1.0f32 / plane_sum(e0);
        if b0 {
            out[row_base + lane] = e0 * inv_s;
        }
    } else if comptime!(cols_mode == 1) {
        let c0 = lane;
        let c1 = lane + 32;
        let b0 = c0 < cols;
        let b1 = c1 < cols;
        let mut v0 = neg_inf;
        if b0 {
            let idx = row_base + c0;
            let mut s = qk[idx] * scale + pad_penalty[pad_base + c0];
            if comptime!(has_bias) {
                s += pair_bias[idx];
            }
            v0 = s;
        }
        let mut v1 = neg_inf;
        if b1 {
            let idx = row_base + c1;
            let mut s = qk[idx] * scale + pad_penalty[pad_base + c1];
            if comptime!(has_bias) {
                s += pair_bias[idx];
            }
            v1 = s;
        }
        let m = plane_max(v0.max(v1));
        let mut e0 = zero;
        if b0 {
            e0 = (v0 - m).exp();
        }
        let mut e1 = zero;
        if b1 {
            e1 = (v1 - m).exp();
        }
        let inv_s = 1.0f32 / plane_sum(e0 + e1);
        if b0 {
            out[row_base + c0] = e0 * inv_s;
        }
        if b1 {
            out[row_base + c1] = e1 * inv_s;
        }
    } else {
        let mut local_max = neg_inf;
        let mut c = lane;
        while c < cols {
            let idx = row_base + c;
            let mut s = qk[idx] * scale + pad_penalty[pad_base + c];
            if comptime!(has_bias) {
                s += pair_bias[idx];
            }
            local_max = local_max.max(s);
            c += 32;
        }
        let m = plane_max(local_max);
        let mut local_sum = zero;
        c = lane;
        while c < cols {
            let idx = row_base + c;
            let mut s = qk[idx] * scale + pad_penalty[pad_base + c];
            if comptime!(has_bias) {
                s += pair_bias[idx];
            }
            let e = (s - m).exp();
            out[idx] = e;
            local_sum += e;
            c += 32;
        }
        let inv_s = 1.0f32 / plane_sum(local_sum);
        c = lane;
        while c < cols {
            let idx = row_base + c;
            out[idx] = out[idx] * inv_s;
            c += 32;
        }
    }
}

#[cube(launch_unchecked)]
fn fused_softmax_bwd_2_kernel(
    probs: &Array<f32>,
    dprobs: &Array<f32>,
    d_qk: &mut Array<f32>,
    d_bias: &mut Array<f32>,
    scale: f32,
    num_rows: usize,
    cols: usize,
    #[comptime] cols_mode: u32,
) {
    let lane = UNIT_POS_X as usize;
    let row = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if row >= num_rows {
        terminate!();
    }
    let row_base = row * cols;
    let zero = f32::new(0.0_f32);

    if comptime!(cols_mode == 0) {
        let b0 = lane < cols;
        let mut p0 = zero;
        let mut dp0 = zero;
        if b0 {
            p0 = probs[row_base + lane];
            dp0 = dprobs[row_base + lane];
        }
        let dot = plane_sum(p0 * dp0);
        if b0 {
            let ds = p0 * (dp0 - dot);
            let idx = row_base + lane;
            d_bias[idx] = ds;
            d_qk[idx] = ds * scale;
        }
    } else if comptime!(cols_mode == 1) {
        let c0 = lane;
        let c1 = lane + 32;
        let b0 = c0 < cols;
        let b1 = c1 < cols;
        let mut p0 = zero;
        let mut dp0 = zero;
        if b0 {
            p0 = probs[row_base + c0];
            dp0 = dprobs[row_base + c0];
        }
        let mut p1 = zero;
        let mut dp1 = zero;
        if b1 {
            p1 = probs[row_base + c1];
            dp1 = dprobs[row_base + c1];
        }
        let dot = plane_sum(p0 * dp0 + p1 * dp1);
        if b0 {
            let ds0 = p0 * (dp0 - dot);
            let idx = row_base + c0;
            d_bias[idx] = ds0;
            d_qk[idx] = ds0 * scale;
        }
        if b1 {
            let ds1 = p1 * (dp1 - dot);
            let idx = row_base + c1;
            d_bias[idx] = ds1;
            d_qk[idx] = ds1 * scale;
        }
    } else {
        let mut local_dot = zero;
        let mut c = lane;
        while c < cols {
            let idx = row_base + c;
            local_dot += probs[idx] * dprobs[idx];
            c += 32;
        }
        let dot = plane_sum(local_dot);
        c = lane;
        while c < cols {
            let idx = row_base + c;
            let ds = probs[idx] * (dprobs[idx] - dot);
            d_bias[idx] = ds;
            d_qk[idx] = ds * scale;
            c += 32;
        }
    }
}

#[cube(launch_unchecked)]
fn fused_softmax_bwd_1_kernel(
    probs: &Array<f32>,
    dprobs: &Array<f32>,
    d_out: &mut Array<f32>,
    scale: f32,
    num_rows: usize,
    cols: usize,
    #[comptime] cols_mode: u32,
) {
    let lane = UNIT_POS_X as usize;
    let row = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if row >= num_rows {
        terminate!();
    }
    let row_base = row * cols;
    let zero = f32::new(0.0_f32);

    if comptime!(cols_mode == 0) {
        let b0 = lane < cols;
        let mut p0 = zero;
        let mut dp0 = zero;
        if b0 {
            p0 = probs[row_base + lane];
            dp0 = dprobs[row_base + lane];
        }
        let dot = plane_sum(p0 * dp0);
        if b0 {
            d_out[row_base + lane] = p0 * (dp0 - dot) * scale;
        }
    } else if comptime!(cols_mode == 1) {
        let c0 = lane;
        let c1 = lane + 32;
        let b0 = c0 < cols;
        let b1 = c1 < cols;
        let mut p0 = zero;
        let mut dp0 = zero;
        if b0 {
            p0 = probs[row_base + c0];
            dp0 = dprobs[row_base + c0];
        }
        let mut p1 = zero;
        let mut dp1 = zero;
        if b1 {
            p1 = probs[row_base + c1];
            dp1 = dprobs[row_base + c1];
        }
        let dot = plane_sum(p0 * dp0 + p1 * dp1);
        if b0 {
            d_out[row_base + c0] = p0 * (dp0 - dot) * scale;
        }
        if b1 {
            d_out[row_base + c1] = p1 * (dp1 - dot) * scale;
        }
    } else {
        let mut local_dot = zero;
        let mut c = lane;
        while c < cols {
            let idx = row_base + c;
            local_dot += probs[idx] * dprobs[idx];
            c += 32;
        }
        let dot = plane_sum(local_dot);
        c = lane;
        while c < cols {
            let idx = row_base + c;
            d_out[idx] = probs[idx] * (dprobs[idx] - dot) * scale;
            c += 32;
        }
    }
}

#[derive(Debug)]
struct SoftmaxFwdOp {
    qk: TensorIr,
    pair_bias: Option<TensorIr>,
    pad_penalty: TensorIr,
    out: TensorIr,
    scale: f32,
    rows_per_batch: usize,
}

impl Operation<CudaRt> for SoftmaxFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let qk = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.qk));
        let pad = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.pad_penalty));
        let bias = self
            .pair_bias
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCuda>(ir)));

        let shape = self.out.shape.clone();
        let cols = shape[shape.num_dims() - 1];
        let num_rows = shape.num_elements() / cols.max(1);
        let out = empty_device_contiguous_dtype(
            qk.client.clone(),
            qk.device.clone(),
            shape,
            DType::F32,
        );

        if num_rows > 0 && cols > 0 {
            let batch = num_rows / self.rows_per_batch;
            debug_assert_eq!(batch * self.rows_per_batch, num_rows);
            let has_bias = bias.is_some();
            let bias_arg = match bias {
                Some(b) => b.into_array_arg(),
                None => qk.clone().into_array_arg(),
            };
            let cube_dim = CubeDim::new_2d(32, 4);
            let cube_count = CubeCount::Static(
                self.rows_per_batch.div_ceil(4) as u32,
                batch as u32,
                1,
            );
            unsafe {
                fused_softmax_fwd_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    qk.into_array_arg(),
                    bias_arg,
                    pad.into_array_arg(),
                    out.clone().into_array_arg(),
                    self.scale,
                    self.rows_per_batch,
                    cols,
                    has_bias,
                    cols_mode_for(cols),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct SoftmaxBwd2Op {
    probs: TensorIr,
    dprobs: TensorIr,
    d_qk: TensorIr,
    d_bias: TensorIr,
    scale: f32,
}

impl Operation<CudaRt> for SoftmaxBwd2Op {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let probs = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.probs));
        let dprobs = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dprobs));
        let shape = self.d_qk.shape.clone();
        let cols = shape[shape.num_dims() - 1];
        let num_rows = shape.num_elements() / cols.max(1);
        let d_qk = empty_device_contiguous_dtype(
            probs.client.clone(),
            probs.device.clone(),
            shape.clone(),
            DType::F32,
        );
        let d_bias = empty_device_contiguous_dtype(
            probs.client.clone(),
            probs.device.clone(),
            shape,
            DType::F32,
        );

        if num_rows > 0 && cols > 0 {
            let cube_dim = CubeDim::new_2d(32, 4);
            let cube_count = CubeCount::Static(num_rows.div_ceil(4) as u32, 1, 1);
            unsafe {
                fused_softmax_bwd_2_kernel::launch_unchecked(
                    &d_qk.client,
                    cube_count,
                    cube_dim,
                    probs.into_array_arg(),
                    dprobs.into_array_arg(),
                    d_qk.clone().into_array_arg(),
                    d_bias.clone().into_array_arg(),
                    self.scale,
                    num_rows,
                    cols,
                    cols_mode_for(cols),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.d_qk.id, d_qk);
        handles.register_float_tensor::<InnerCuda>(&self.d_bias.id, d_bias);
    }
}

#[derive(Debug)]
struct SoftmaxBwd1Op {
    probs: TensorIr,
    dprobs: TensorIr,
    d_out: TensorIr,
    scale: f32,
}

impl Operation<CudaRt> for SoftmaxBwd1Op {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let probs = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.probs));
        let dprobs = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dprobs));
        let shape = self.d_out.shape.clone();
        let cols = shape[shape.num_dims() - 1];
        let num_rows = shape.num_elements() / cols.max(1);
        let d_out = empty_device_contiguous_dtype(
            probs.client.clone(),
            probs.device.clone(),
            shape,
            DType::F32,
        );

        if num_rows > 0 && cols > 0 {
            let cube_dim = CubeDim::new_2d(32, 4);
            let cube_count = CubeCount::Static(num_rows.div_ceil(4) as u32, 1, 1);
            unsafe {
                fused_softmax_bwd_1_kernel::launch_unchecked(
                    &d_out.client,
                    cube_count,
                    cube_dim,
                    probs.into_array_arg(),
                    dprobs.into_array_arg(),
                    d_out.clone().into_array_arg(),
                    self.scale,
                    num_rows,
                    cols,
                    cols_mode_for(cols),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.d_out.id, d_out);
    }
}

fn cuda_softmax_fwd(
    qk: FusionTensor<CudaRt>,
    pair_bias: Option<FusionTensor<CudaRt>>,
    pad_penalty: FusionTensor<CudaRt>,
    scale: f32,
    rows_per_batch: usize,
) -> FusionTensor<CudaRt> {
    let client = qk.client.clone();
    let out_shape = qk.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&qk);
    streams.tensor(&pad_penalty);
    if let Some(ref b) = pair_bias {
        streams.tensor(b);
    }
    let qk_ir = qk.into_ir();
    let pad_ir = pad_penalty.into_ir();
    let bias_ir = pair_bias.map(|b| b.into_ir());
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, DType::F32);

    let mut inputs = Vec::with_capacity(3);
    inputs.push(qk_ir.clone());
    inputs.push(pad_ir.clone());
    if let Some(ref b) = bias_ir {
        inputs.push(b.clone());
    }
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_fused_softmax_fwd",
        &inputs,
        core::slice::from_ref(&out_ir),
    ));
    let op = SoftmaxFwdOp {
        qk: qk_ir,
        pair_bias: bias_ir,
        pad_penalty: pad_ir,
        out: out_ir,
        scale,
        rows_per_batch,
    };
    client.register(streams, ir, op).pop().unwrap()
}

fn cuda_softmax_bwd_2(
    probs: FusionTensor<CudaRt>,
    dprobs: FusionTensor<CudaRt>,
    scale: f32,
) -> (FusionTensor<CudaRt>, FusionTensor<CudaRt>) {
    let client = probs.client.clone();
    let shape = probs.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&probs);
    streams.tensor(&dprobs);
    let p_ir = probs.into_ir();
    let dp_ir = dprobs.into_ir();
    let d_qk_ir = TensorIr::uninit(client.create_empty_handle(), shape.clone(), DType::F32);
    let d_bias_ir = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_fused_softmax_bwd_2",
        &[p_ir.clone(), dp_ir.clone()],
        &[d_qk_ir.clone(), d_bias_ir.clone()],
    ));
    let op = SoftmaxBwd2Op {
        probs: p_ir,
        dprobs: dp_ir,
        d_qk: d_qk_ir,
        d_bias: d_bias_ir,
        scale,
    };
    let mut outs = client.register(streams, ir, op);
    let d_bias = outs.pop().unwrap();
    let d_qk = outs.pop().unwrap();
    (d_qk, d_bias)
}

fn cuda_softmax_bwd_1(
    probs: FusionTensor<CudaRt>,
    dprobs: FusionTensor<CudaRt>,
    scale: f32,
) -> FusionTensor<CudaRt> {
    let client = probs.client.clone();
    let shape = probs.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&probs);
    streams.tensor(&dprobs);
    let p_ir = probs.into_ir();
    let dp_ir = dprobs.into_ir();
    let d_out_ir = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_fused_softmax_bwd_1",
        &[p_ir.clone(), dp_ir.clone()],
        core::slice::from_ref(&d_out_ir),
    ));
    let op = SoftmaxBwd1Op {
        probs: p_ir,
        dprobs: dp_ir,
        d_out: d_out_ir,
        scale,
    };
    client.register(streams, ir, op).pop().unwrap()
}

#[derive(Debug)]
struct FusedSoftmaxBiasBwd;

impl Backward<Cuda, 2> for FusedSoftmaxBiasBwd {
    type State = (FusionTensor<CudaRt>, f32);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (probs, scale) = ops.state;
        let dprobs = grads.consume::<Cuda>(&ops.node);
        let [parent_qk, parent_bias] = ops.parents;
        match (parent_qk, parent_bias) {
            (Some(n_qk), Some(n_bias)) => {
                let (d_qk, d_bias) = cuda_softmax_bwd_2(probs, dprobs, scale);
                grads.register::<Cuda>(n_qk.id, d_qk);
                grads.register::<Cuda>(n_bias.id, d_bias);
            }
            (Some(n_qk), None) => {
                let d_qk = cuda_softmax_bwd_1(probs, dprobs, scale);
                grads.register::<Cuda>(n_qk.id, d_qk);
            }
            (None, Some(n_bias)) => {
                let d_bias = cuda_softmax_bwd_1(probs, dprobs, 1.0);
                grads.register::<Cuda>(n_bias.id, d_bias);
            }
            (None, None) => {}
        }
    }
}

#[derive(Debug)]
struct FusedSoftmaxNoBiasBwd;

impl Backward<Cuda, 1> for FusedSoftmaxNoBiasBwd {
    type State = (FusionTensor<CudaRt>, f32);

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (probs, scale) = ops.state;
        let dprobs = grads.consume::<Cuda>(&ops.node);
        if let [Some(n_qk)] = ops.parents {
            let d_qk = cuda_softmax_bwd_1(probs, dprobs, scale);
            grads.register::<Cuda>(n_qk.id, d_qk);
        }
    }
}

/// Attempts fused CUDA `softmax(qk * scale + pair_bias + pad_penalty, last_dim)`.
/// Inputs: `qk: [B*H, Q, K]`, `pair_bias: [B*H, Q, K]`, `pad_penalty: [B, K]`.
/// Returns `Some(P: [B*H, Q, K])` on `Autodiff<Cuda>` / `Cuda`, or `None` for other backends.
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_fused_scale_bias_mask_softmax<B: Backend>(
    qk: Tensor<B, 3>,
    pair_bias: Tensor<B, 3>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    rows_per_batch: usize,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 2>)> {
    if !softmax_enabled() {
        return Err((qk, pair_bias, pad_penalty));
    }
    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let qk_c: Tensor<AdCuda, 3> = try_cast(qk).ok().unwrap();
        let pb_c: Tensor<AdCuda, 3> = try_cast(pair_bias).ok().unwrap();
        let pad_c: Tensor<AdCuda, 2> = try_cast(pad_penalty).ok().unwrap();

        let qk_ad = qk_c.into_primitive().tensor();
        let pb_ad = pb_c.into_primitive().tensor();
        let pad_prim = pad_c.into_primitive().tensor().primitive;

        let out_ad = match FusedSoftmaxBiasBwd
            .prepare::<NoCheckpointing>([qk_ad.node.clone(), pb_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let p = cuda_softmax_fwd(
                    qk_ad.primitive,
                    Some(pb_ad.primitive),
                    pad_prim,
                    scale,
                    rows_per_batch,
                );
                prep.finish((p.clone(), scale), p)
            }
            OpsKind::UnTracked(prep) => {
                let p = cuda_softmax_fwd(
                    qk_ad.primitive,
                    Some(pb_ad.primitive),
                    pad_prim,
                    scale,
                    rows_per_batch,
                );
                prep.finish(p)
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let qk_c: Tensor<Cuda, 3> = try_cast(qk).ok().unwrap();
        let pb_c: Tensor<Cuda, 3> = try_cast(pair_bias).ok().unwrap();
        let pad_c: Tensor<Cuda, 2> = try_cast(pad_penalty).ok().unwrap();
        let p = cuda_softmax_fwd(
            qk_c.into_primitive().tensor(),
            Some(pb_c.into_primitive().tensor()),
            pad_c.into_primitive().tensor(),
            scale,
            rows_per_batch,
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(p));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err((qk, pair_bias, pad_penalty))
    }
}

/// Attempts fused CUDA `softmax(qk * scale + pad_penalty, last_dim)` (policy cross-attention).
/// Inputs: `qk: [B*H, Q, K]`, `pad_penalty: [B, K]`.
#[inline]
pub(crate) fn try_fused_scale_mask_softmax<B: Backend>(
    qk: Tensor<B, 3>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    rows_per_batch: usize,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 2>)> {
    if !softmax_enabled() {
        return Err((qk, pad_penalty));
    }
    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let qk_c: Tensor<AdCuda, 3> = try_cast(qk).ok().unwrap();
        let pad_c: Tensor<AdCuda, 2> = try_cast(pad_penalty).ok().unwrap();

        let qk_ad = qk_c.into_primitive().tensor();
        let pad_prim = pad_c.into_primitive().tensor().primitive;

        let out_ad = match FusedSoftmaxNoBiasBwd
            .prepare::<NoCheckpointing>([qk_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let p = cuda_softmax_fwd(qk_ad.primitive, None, pad_prim, scale, rows_per_batch);
                prep.finish((p.clone(), scale), p)
            }
            OpsKind::UnTracked(prep) => {
                let p = cuda_softmax_fwd(qk_ad.primitive, None, pad_prim, scale, rows_per_batch);
                prep.finish(p)
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let qk_c: Tensor<Cuda, 3> = try_cast(qk).ok().unwrap();
        let pad_c: Tensor<Cuda, 2> = try_cast(pad_penalty).ok().unwrap();
        let p = cuda_softmax_fwd(
            qk_c.into_primitive().tensor(),
            None,
            pad_c.into_primitive().tensor(),
            scale,
            rows_per_batch,
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(p));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err((qk, pad_penalty))
    }
}

// ============================================================================
// Kernel #2: Fused V4RmsNorm (fwd + bwd)
// ============================================================================

#[cube(launch_unchecked)]
fn rmsnorm_fwd_save_kernel(
    x: &Array<f32>,
    gamma: &Array<f32>,
    out: &mut Array<f32>,
    inv_rms_out: &mut Array<f32>,
    eps: f32,
    num_rows: usize,
    d: usize,
) {
    let lane = UNIT_POS_X as usize;
    let row = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if row >= num_rows {
        terminate!();
    }
    let base = row * d;
    let mut sum_sq = 0.0f32;
    let mut c = lane;
    while c < d {
        let v = x[base + c];
        sum_sq += v * v;
        c += 32;
    }
    let total_sq = plane_sum(sum_sq);
    let inv_r = 1.0f32 / (total_sq / (d as f32) + eps).sqrt();
    if lane == 0 {
        inv_rms_out[row] = inv_r;
    }
    c = lane;
    while c < d {
        let idx = base + c;
        out[idx] = x[idx] * inv_r * gamma[c];
        c += 32;
    }
}

#[cube(launch_unchecked)]
fn rmsnorm_fwd_nosave_kernel(
    x: &Array<f32>,
    gamma: &Array<f32>,
    out: &mut Array<f32>,
    eps: f32,
    num_rows: usize,
    d: usize,
) {
    let lane = UNIT_POS_X as usize;
    let row = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if row >= num_rows {
        terminate!();
    }
    let base = row * d;
    let mut sum_sq = 0.0f32;
    let mut c = lane;
    while c < d {
        let v = x[base + c];
        sum_sq += v * v;
        c += 32;
    }
    let total_sq = plane_sum(sum_sq);
    let inv_r = 1.0f32 / (total_sq / (d as f32) + eps).sqrt();
    c = lane;
    while c < d {
        let idx = base + c;
        out[idx] = x[idx] * inv_r * gamma[c];
        c += 32;
    }
}

#[cube(launch_unchecked)]
fn rmsnorm_bwd_dx_kernel(
    x: &Array<f32>,
    gamma: &Array<f32>,
    dy: &Array<f32>,
    inv_rms: &Array<f32>,
    dx: &mut Array<f32>,
    num_rows: usize,
    d: usize,
) {
    let lane = UNIT_POS_X as usize;
    let row = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if row >= num_rows {
        terminate!();
    }
    let base = row * d;
    let inv_r = inv_rms[row];
    let mut dot = 0.0f32;
    let mut c = lane;
    while c < d {
        let idx = base + c;
        dot += dy[idx] * gamma[c] * x[idx];
        c += 32;
    }
    let dot_sum = plane_sum(dot);
    let coeff = (inv_r * inv_r / (d as f32)) * dot_sum;
    c = lane;
    while c < d {
        let idx = base + c;
        dx[idx] = inv_r * (dy[idx] * gamma[c] - x[idx] * coeff);
        c += 32;
    }
}

#[cube(launch_unchecked)]
fn rmsnorm_bwd_dgamma_stage1_kernel(
    x: &Array<f32>,
    dy: &Array<f32>,
    inv_rms: &Array<f32>,
    partials: &mut Array<f32>,
    num_rows: usize,
    d: usize,
    num_chunks: usize,
) {
    let col = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize) + (UNIT_POS_X as usize);
    let chunk = (CUBE_POS_Y as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if col >= d || chunk >= num_chunks {
        terminate!();
    }
    let mut acc = 0.0f32;
    let mut r = chunk;
    while r < num_rows {
        let idx = r * d + col;
        acc += dy[idx] * x[idx] * inv_rms[r];
        r += num_chunks;
    }
    partials[chunk * d + col] = acc;
}

#[cube(launch_unchecked)]
fn rmsnorm_bwd_dgamma_stage2_kernel(
    partials: &Array<f32>,
    d_gamma: &mut Array<f32>,
    d: usize,
    num_chunks: usize,
) {
    let col = ABSOLUTE_POS;
    if col >= d {
        terminate!();
    }
    let mut acc = 0.0f32;
    let mut k = 0usize;
    while k < num_chunks {
        acc += partials[k * d + col];
        k += 1;
    }
    d_gamma[col] = acc;
}

#[derive(Debug)]
struct RmsNormFwdOp {
    x: TensorIr,
    gamma: TensorIr,
    out: TensorIr,
    inv_rms: Option<TensorIr>,
    eps: f32,
}

impl Operation<CudaRt> for RmsNormFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.x));
        let gamma = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gamma));
        let shape = self.out.shape.clone();
        let d = shape[shape.num_dims() - 1];
        let num_rows = shape.num_elements() / d.max(1);
        let out = empty_device_contiguous_dtype(
            x.client.clone(),
            x.device.clone(),
            shape,
            DType::F32,
        );

        let cube_dim = CubeDim::new_2d(32, 4);
        let cube_count = CubeCount::Static(num_rows.div_ceil(4) as u32, 1, 1);

        if let Some(ref inv_ir) = self.inv_rms {
            let inv_rms = empty_device_contiguous_dtype(
                x.client.clone(),
                x.device.clone(),
                inv_ir.shape.clone(),
                DType::F32,
            );
            if num_rows > 0 && d > 0 {
                unsafe {
                    rmsnorm_fwd_save_kernel::launch_unchecked(
                        &out.client,
                        cube_count,
                        cube_dim,
                        x.into_array_arg(),
                        gamma.into_array_arg(),
                        out.clone().into_array_arg(),
                        inv_rms.clone().into_array_arg(),
                        self.eps,
                        num_rows,
                        d,
                    );
                }
            }
            handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
            handles.register_float_tensor::<InnerCuda>(&inv_ir.id, inv_rms);
        } else {
            if num_rows > 0 && d > 0 {
                unsafe {
                    rmsnorm_fwd_nosave_kernel::launch_unchecked(
                        &out.client,
                        cube_count,
                        cube_dim,
                        x.into_array_arg(),
                        gamma.into_array_arg(),
                        out.clone().into_array_arg(),
                        self.eps,
                        num_rows,
                        d,
                    );
                }
            }
            handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
        }
    }
}

#[derive(Debug)]
struct RmsNormBwdOp {
    x: TensorIr,
    gamma: TensorIr,
    dy: TensorIr,
    inv_rms: TensorIr,
    dx: Option<TensorIr>,
    d_gamma: Option<TensorIr>,
}

impl Operation<CudaRt> for RmsNormBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.x));
        let gamma = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gamma));
        let dy = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dy));
        let inv_rms = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.inv_rms));

        let x_shape = self.x.shape.clone();
        let d = x_shape[x_shape.num_dims() - 1];
        let num_rows = x_shape.num_elements() / d.max(1);

        if let Some(ref dx_ir) = self.dx {
            let dx = empty_device_contiguous_dtype(
                x.client.clone(),
                x.device.clone(),
                dx_ir.shape.clone(),
                DType::F32,
            );
            if num_rows > 0 && d > 0 {
                let cube_dim = CubeDim::new_2d(32, 4);
                let cube_count = CubeCount::Static(num_rows.div_ceil(4) as u32, 1, 1);
                unsafe {
                    rmsnorm_bwd_dx_kernel::launch_unchecked(
                        &dx.client,
                        cube_count,
                        cube_dim,
                        x.clone().into_array_arg(),
                        gamma.into_array_arg(),
                        dy.clone().into_array_arg(),
                        inv_rms.clone().into_array_arg(),
                        dx.clone().into_array_arg(),
                        num_rows,
                        d,
                    );
                }
            }
            handles.register_float_tensor::<InnerCuda>(&dx_ir.id, dx);
        }

        if let Some(ref dg_ir) = self.d_gamma {
            let d_gamma = empty_device_contiguous_dtype(
                x.client.clone(),
                x.device.clone(),
                dg_ir.shape.clone(),
                DType::F32,
            );
            if num_rows > 0 && d > 0 {
                let num_chunks = num_rows.div_ceil(32).clamp(1, 256);
                if num_chunks == 1 {
                    let cube_dim = CubeDim::new_2d(32, 1);
                    let cube_count = CubeCount::Static(d.div_ceil(32) as u32, 1, 1);
                    unsafe {
                        rmsnorm_bwd_dgamma_stage1_kernel::launch_unchecked(
                            &d_gamma.client,
                            cube_count,
                            cube_dim,
                            x.into_array_arg(),
                            dy.into_array_arg(),
                            inv_rms.into_array_arg(),
                            d_gamma.clone().into_array_arg(),
                            num_rows,
                            d,
                            1,
                        );
                    }
                } else {
                    let partials: CubeTensor<CudaRuntime> = empty_device_contiguous_dtype(
                        x.client.clone(),
                        x.device.clone(),
                        Shape::from([num_chunks, d]),
                        DType::F32,
                    );
                    let cube_dim1 = CubeDim::new_2d(32, 4);
                    let cube_count1 = CubeCount::Static(
                        d.div_ceil(32) as u32,
                        num_chunks.div_ceil(4) as u32,
                        1,
                    );
                    unsafe {
                        rmsnorm_bwd_dgamma_stage1_kernel::launch_unchecked(
                            &partials.client,
                            cube_count1,
                            cube_dim1,
                            x.into_array_arg(),
                            dy.into_array_arg(),
                            inv_rms.into_array_arg(),
                            partials.clone().into_array_arg(),
                            num_rows,
                            d,
                            num_chunks,
                        );
                    }
                    let cube_dim2 = CubeDim::new_1d(64);
                    let cube_count2 = CubeCount::Static(d.div_ceil(64) as u32, 1, 1);
                    unsafe {
                        rmsnorm_bwd_dgamma_stage2_kernel::launch_unchecked(
                            &d_gamma.client,
                            cube_count2,
                            cube_dim2,
                            partials.into_array_arg(),
                            d_gamma.clone().into_array_arg(),
                            d,
                            num_chunks,
                        );
                    }
                }
            }
            handles.register_float_tensor::<InnerCuda>(&dg_ir.id, d_gamma);
        }
    }
}

fn cuda_rmsnorm_fwd_save(
    x: FusionTensor<CudaRt>,
    gamma: FusionTensor<CudaRt>,
    eps: f32,
) -> (FusionTensor<CudaRt>, FusionTensor<CudaRt>) {
    let client = x.client.clone();
    let shape = x.shape.clone();
    let d = shape[shape.num_dims() - 1];
    let num_rows = shape.num_elements() / d.max(1);

    let mut streams = OperationStreams::default();
    streams.tensor(&x);
    streams.tensor(&gamma);
    let x_ir = x.into_ir();
    let g_ir = gamma.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
    let inv_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::from([num_rows]),
        DType::F32,
    );

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_rmsnorm_fwd_save",
        &[x_ir.clone(), g_ir.clone()],
        &[out_ir.clone(), inv_ir.clone()],
    ));
    let op = RmsNormFwdOp {
        x: x_ir,
        gamma: g_ir,
        out: out_ir,
        inv_rms: Some(inv_ir),
        eps,
    };
    let mut outs = client.register(streams, ir, op);
    let inv_rms = outs.pop().unwrap();
    let out = outs.pop().unwrap();
    (out, inv_rms)
}

fn cuda_rmsnorm_fwd_nosave(
    x: FusionTensor<CudaRt>,
    gamma: FusionTensor<CudaRt>,
    eps: f32,
) -> FusionTensor<CudaRt> {
    let client = x.client.clone();
    let shape = x.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&x);
    streams.tensor(&gamma);
    let x_ir = x.into_ir();
    let g_ir = gamma.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_rmsnorm_fwd_nosave",
        &[x_ir.clone(), g_ir.clone()],
        core::slice::from_ref(&out_ir),
    ));
    let op = RmsNormFwdOp {
        x: x_ir,
        gamma: g_ir,
        out: out_ir,
        inv_rms: None,
        eps,
    };
    client.register(streams, ir, op).pop().unwrap()
}

fn cuda_rmsnorm_bwd(
    x: FusionTensor<CudaRt>,
    gamma: FusionTensor<CudaRt>,
    dy: FusionTensor<CudaRt>,
    inv_rms: FusionTensor<CudaRt>,
    need_dx: bool,
    need_dg: bool,
) -> (Option<FusionTensor<CudaRt>>, Option<FusionTensor<CudaRt>>) {
    let client = x.client.clone();
    let x_shape = x.shape.clone();
    let g_shape = gamma.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&x);
    streams.tensor(&gamma);
    streams.tensor(&dy);
    streams.tensor(&inv_rms);
    let x_ir = x.into_ir();
    let g_ir = gamma.into_ir();
    let dy_ir = dy.into_ir();
    let inv_ir = inv_rms.into_ir();

    let dx_ir = need_dx.then(|| TensorIr::uninit(client.create_empty_handle(), x_shape, DType::F32));
    let dg_ir = need_dg.then(|| TensorIr::uninit(client.create_empty_handle(), g_shape, DType::F32));

    let mut out_irs = Vec::with_capacity(2);
    if let Some(ref d) = dx_ir {
        out_irs.push(d.clone());
    }
    if let Some(ref d) = dg_ir {
        out_irs.push(d.clone());
    }
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_rmsnorm_bwd",
        &[x_ir.clone(), g_ir.clone(), dy_ir.clone(), inv_ir.clone()],
        &out_irs,
    ));
    let op = RmsNormBwdOp {
        x: x_ir,
        gamma: g_ir,
        dy: dy_ir,
        inv_rms: inv_ir,
        dx: dx_ir,
        d_gamma: dg_ir,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dx = if need_dx { outs.next() } else { None };
    let dg = if need_dg { outs.next() } else { None };
    (dx, dg)
}

#[derive(Debug)]
struct FusedRmsNormBwd;

impl Backward<Cuda, 2> for FusedRmsNormBwd {
    type State = (FusionTensor<CudaRt>, FusionTensor<CudaRt>, FusionTensor<CudaRt>);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (x, gamma, inv_rms) = ops.state;
        let dy = grads.consume::<Cuda>(&ops.node);
        let [parent_x, parent_g] = ops.parents;
        let need_dx = parent_x.is_some();
        let need_dg = parent_g.is_some();
        if !need_dx && !need_dg {
            return;
        }
        let (dx, dg) = cuda_rmsnorm_bwd(x, gamma, dy, inv_rms, need_dx, need_dg);
        if let (Some(n_x), Some(gx)) = (parent_x, dx) {
            grads.register::<Cuda>(n_x.id, gx);
        }
        if let (Some(n_g), Some(gg)) = (parent_g, dg) {
            grads.register::<Cuda>(n_g.id, gg);
        }
    }
}

/// Attempts fused CUDA `V4RmsNorm(x: [B, N, D], gamma: [D], eps)` on `AdCuda`, `Cuda`, or
/// `Cuda<bf16, i32>` (Wave 31B: dual-dtype `{F32, BF16}` with exact IEEE `f32` internal math).
#[inline]
pub(crate) fn try_fused_rmsnorm<B: Backend>(
    x: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 1>)> {
    if !rmsnorm_enabled() {
        return Err((x, gamma));
    }
    let [b, n, d] = x.dims();
    let x_dt = x.dtype();
    let g_dt = gamma.dtype();
    // Wave 31B fast register-resident kernel covers D <= 256 for both F32 and BF16 (including CudaBf16).
    if res_rmsnorm_film_enabled()
        && matches!(x_dt, DType::F32 | DType::BF16)
        && g_dt == x_dt
        && b > 0
        && n > 0
        && d > 0
        && d <= 256
        && b <= 65_535
        && n.div_ceil(4) <= 65_535
    {
        return match try_fused_rmsnorm_film(x, gamma, eps, None, x_dt == DType::BF16) {
            Ok(out) => Ok(out),
            Err((x, gamma, _)) => Err((x, gamma)),
        };
    }
    if x_dt != DType::F32 || g_dt != DType::F32 {
        return Err((x, gamma));
    }
    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let x_c: Tensor<AdCuda, 3> = try_cast(x).ok().unwrap();
        let g_c: Tensor<AdCuda, 1> = try_cast(gamma).ok().unwrap();
        let x_ad = x_c.into_primitive().tensor();
        let g_ad = g_c.into_primitive().tensor();

        let out_ad = match FusedRmsNormBwd
            .prepare::<NoCheckpointing>([x_ad.node.clone(), g_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let x_p = x_ad.primitive;
                let g_p = g_ad.primitive;
                let (out, inv_rms) = cuda_rmsnorm_fwd_save(x_p.clone(), g_p.clone(), eps);
                prep.finish((x_p, g_p, inv_rms), out)
            }
            OpsKind::UnTracked(prep) => {
                let out = cuda_rmsnorm_fwd_nosave(x_ad.primitive, g_ad.primitive, eps);
                prep.finish(out)
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let x_c: Tensor<Cuda, 3> = try_cast(x).ok().unwrap();
        let g_c: Tensor<Cuda, 1> = try_cast(gamma).ok().unwrap();
        let out = cuda_rmsnorm_fwd_nosave(
            x_c.into_primitive().tensor(),
            g_c.into_primitive().tensor(),
            eps,
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err((x, gamma))
    }
}

// ============================================================================
// Kernel #3 (Wave 20 + Wave 31B): Dual-Dtype {F32, BF16} Fused SwiGLU
// `silu(gate) * up` (128-bit Vector<bf16, 8> / Vector<f32, 4> with 4/2/1 fallback,
// exact IEEE f32 internal math in fwd & bwd, AdCuda / Cuda / Cuda<bf16, i32>)
// ============================================================================

#[inline]
fn pick_elem_vec_size(len: usize, dtype: DType) -> VectorSize {
    if dtype == DType::BF16 && len.is_multiple_of(8) {
        8
    } else if len.is_multiple_of(4) {
        4
    } else if len.is_multiple_of(2) {
        2
    } else {
        1
    }
}

#[cube(launch_unchecked)]
fn swiglu_fwd_kernel<F: Float, N: Size>(
    gate: &Array<Vector<F, N>>,
    up: &Array<Vector<F, N>>,
    out: &mut Array<Vector<F, N>>,
    len_vec: usize,
    #[define(F)] _dt: StorageType,
) {
    let idx = ABSOLUTE_POS;
    if idx >= len_vec {
        terminate!();
    }
    let gv = gate[idx];
    let uv = up[idx];
    let vs = comptime!(gv.size());
    let mut ov = gv;
    #[unroll]
    for k in 0..vs {
        let g = f32::cast_from(gv[k]);
        let u = f32::cast_from(uv[k]);
        let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
        ov[k] = F::cast_from(g * s * u);
    }
    out[idx] = ov;
}

#[cube(launch_unchecked)]
fn swiglu_bwd_2_kernel<F: Float, N: Size>(
    gate: &Array<Vector<F, N>>,
    up: &Array<Vector<F, N>>,
    dy: &Array<Vector<F, N>>,
    d_gate: &mut Array<Vector<F, N>>,
    d_up: &mut Array<Vector<F, N>>,
    len_vec: usize,
    #[define(F)] _dt: StorageType,
) {
    let idx = ABSOLUTE_POS;
    if idx >= len_vec {
        terminate!();
    }
    let gv = gate[idx];
    let uv = up[idx];
    let dv = dy[idx];
    let vs = comptime!(gv.size());
    let mut dgv = gv;
    let mut duv = uv;
    #[unroll]
    for k in 0..vs {
        let g = f32::cast_from(gv[k]);
        let u = f32::cast_from(uv[k]);
        let d = f32::cast_from(dv[k]);
        let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
        dgv[k] = F::cast_from(d * u * s * (1.0f32 + g * (1.0f32 - s)));
        duv[k] = F::cast_from(d * g * s);
    }
    d_gate[idx] = dgv;
    d_up[idx] = duv;
}

#[cube(launch_unchecked)]
fn swiglu_bwd_gate_kernel<F: Float, N: Size>(
    gate: &Array<Vector<F, N>>,
    up: &Array<Vector<F, N>>,
    dy: &Array<Vector<F, N>>,
    d_gate: &mut Array<Vector<F, N>>,
    len_vec: usize,
    #[define(F)] _dt: StorageType,
) {
    let idx = ABSOLUTE_POS;
    if idx >= len_vec {
        terminate!();
    }
    let gv = gate[idx];
    let uv = up[idx];
    let dv = dy[idx];
    let vs = comptime!(gv.size());
    let mut dgv = gv;
    #[unroll]
    for k in 0..vs {
        let g = f32::cast_from(gv[k]);
        let u = f32::cast_from(uv[k]);
        let d = f32::cast_from(dv[k]);
        let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
        dgv[k] = F::cast_from(d * u * s * (1.0f32 + g * (1.0f32 - s)));
    }
    d_gate[idx] = dgv;
}

#[cube(launch_unchecked)]
fn swiglu_bwd_up_kernel<F: Float, N: Size>(
    gate: &Array<Vector<F, N>>,
    dy: &Array<Vector<F, N>>,
    d_up: &mut Array<Vector<F, N>>,
    len_vec: usize,
    #[define(F)] _dt: StorageType,
) {
    let idx = ABSOLUTE_POS;
    if idx >= len_vec {
        terminate!();
    }
    let gv = gate[idx];
    let dv = dy[idx];
    let vs = comptime!(gv.size());
    let mut duv = gv;
    #[unroll]
    for k in 0..vs {
        let g = f32::cast_from(gv[k]);
        let d = f32::cast_from(dv[k]);
        let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
        duv[k] = F::cast_from(d * g * s);
    }
    d_up[idx] = duv;
}

#[derive(Debug)]
struct SwiGluFwdOp {
    gate: TensorIr,
    up: TensorIr,
    out: TensorIr,
}

impl Operation<CudaRt> for SwiGluFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let gate = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gate));
        let up = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.up));
        let dt = gate.dtype;
        debug_assert_eq!(up.dtype, dt);
        let shape = self.out.shape.clone();
        let len = shape.num_elements();
        let out = empty_device_contiguous_dtype(gate.client.clone(), gate.device.clone(), shape, dt);
        if len > 0 {
            let vec_size = pick_elem_vec_size(len, dt);
            let len_vec = len / vec_size as usize;
            let cube_dim = CubeDim::new_1d(256);
            let cube_count = CubeCount::Static(len_vec.div_ceil(256) as u32, 1, 1);
            unsafe {
                swiglu_fwd_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    gate.into_array_arg(),
                    up.into_array_arg(),
                    out.clone().into_array_arg(),
                    len_vec,
                    dt.into(),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct SwiGluBwdOp {
    gate: TensorIr,
    up: TensorIr,
    dy: TensorIr,
    d_gate: Option<TensorIr>,
    d_up: Option<TensorIr>,
}

impl Operation<CudaRt> for SwiGluBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let gate = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gate));
        let up = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.up));
        let dy = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dy));
        let dt = gate.dtype;
        debug_assert_eq!(up.dtype, dt);
        debug_assert_eq!(dy.dtype, dt);
        let shape = self.gate.shape.clone();
        let len = shape.num_elements();
        let vec_size = pick_elem_vec_size(len, dt);
        let len_vec = len / vec_size as usize;
        let cube_dim = CubeDim::new_1d(256);
        let cube_count = CubeCount::Static(len_vec.div_ceil(256) as u32, 1, 1);

        match (&self.d_gate, &self.d_up) {
            (Some(dg_ir), Some(du_ir)) => {
                let d_gate = empty_device_contiguous_dtype(
                    gate.client.clone(),
                    gate.device.clone(),
                    shape.clone(),
                    dt,
                );
                let d_up =
                    empty_device_contiguous_dtype(gate.client.clone(), gate.device.clone(), shape, dt);
                if len > 0 {
                    unsafe {
                        swiglu_bwd_2_kernel::launch_unchecked(
                            &d_gate.client,
                            cube_count,
                            cube_dim,
                            vec_size,
                            gate.into_array_arg(),
                            up.into_array_arg(),
                            dy.into_array_arg(),
                            d_gate.clone().into_array_arg(),
                            d_up.clone().into_array_arg(),
                            len_vec,
                            dt.into(),
                        );
                    }
                }
                handles.register_float_tensor::<InnerCuda>(&dg_ir.id, d_gate);
                handles.register_float_tensor::<InnerCuda>(&du_ir.id, d_up);
            }
            (Some(dg_ir), None) => {
                let d_gate =
                    empty_device_contiguous_dtype(gate.client.clone(), gate.device.clone(), shape, dt);
                if len > 0 {
                    unsafe {
                        swiglu_bwd_gate_kernel::launch_unchecked(
                            &d_gate.client,
                            cube_count,
                            cube_dim,
                            vec_size,
                            gate.into_array_arg(),
                            up.into_array_arg(),
                            dy.into_array_arg(),
                            d_gate.clone().into_array_arg(),
                            len_vec,
                            dt.into(),
                        );
                    }
                }
                handles.register_float_tensor::<InnerCuda>(&dg_ir.id, d_gate);
            }
            (None, Some(du_ir)) => {
                let d_up =
                    empty_device_contiguous_dtype(gate.client.clone(), gate.device.clone(), shape, dt);
                if len > 0 {
                    unsafe {
                        swiglu_bwd_up_kernel::launch_unchecked(
                            &d_up.client,
                            cube_count,
                            cube_dim,
                            vec_size,
                            gate.into_array_arg(),
                            dy.into_array_arg(),
                            d_up.clone().into_array_arg(),
                            len_vec,
                            dt.into(),
                        );
                    }
                }
                handles.register_float_tensor::<InnerCuda>(&du_ir.id, d_up);
            }
            (None, None) => {}
        }
    }
}

fn cuda_swiglu_fwd(gate: FusionTensor<CudaRt>, up: FusionTensor<CudaRt>) -> FusionTensor<CudaRt> {
    let client = gate.client.clone();
    let shape = gate.shape.clone();
    let dt = gate.dtype;
    let mut streams = OperationStreams::default();
    streams.tensor(&gate);
    streams.tensor(&up);
    let g_ir = gate.into_ir();
    let u_ir = up.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), shape, dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_swiglu_fwd",
        &[g_ir.clone(), u_ir.clone()],
        core::slice::from_ref(&out_ir),
    ));
    let op = SwiGluFwdOp {
        gate: g_ir,
        up: u_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

fn cuda_swiglu_bwd(
    gate: FusionTensor<CudaRt>,
    up: FusionTensor<CudaRt>,
    dy: FusionTensor<CudaRt>,
    need_dg: bool,
    need_du: bool,
) -> (Option<FusionTensor<CudaRt>>, Option<FusionTensor<CudaRt>>) {
    let client = gate.client.clone();
    let shape = gate.shape.clone();
    let dt = gate.dtype;
    let mut streams = OperationStreams::default();
    streams.tensor(&gate);
    streams.tensor(&up);
    streams.tensor(&dy);
    let g_ir = gate.into_ir();
    let u_ir = up.into_ir();
    let dy_ir = dy.into_ir();

    let dg_ir =
        need_dg.then(|| TensorIr::uninit(client.create_empty_handle(), shape.clone(), dt));
    let du_ir = need_du.then(|| TensorIr::uninit(client.create_empty_handle(), shape, dt));
    let mut out_irs = Vec::with_capacity(2);
    if let Some(ref d) = dg_ir {
        out_irs.push(d.clone());
    }
    if let Some(ref d) = du_ir {
        out_irs.push(d.clone());
    }
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_swiglu_bwd",
        &[g_ir.clone(), u_ir.clone(), dy_ir.clone()],
        &out_irs,
    ));
    let op = SwiGluBwdOp {
        gate: g_ir,
        up: u_ir,
        dy: dy_ir,
        d_gate: dg_ir,
        d_up: du_ir,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dg = if need_dg { outs.next() } else { None };
    let du = if need_du { outs.next() } else { None };
    (dg, du)
}

#[derive(Debug)]
struct FusedSwiGluBwd;

impl Backward<Cuda, 2> for FusedSwiGluBwd {
    type State = (FusionTensor<CudaRt>, FusionTensor<CudaRt>);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (gate, up) = ops.state;
        let dy = grads.consume::<Cuda>(&ops.node);
        let [parent_g, parent_u] = ops.parents;
        let need_dg = parent_g.is_some();
        let need_du = parent_u.is_some();
        if !need_dg && !need_du {
            return;
        }
        let (dg, du) = cuda_swiglu_bwd(gate, up, dy, need_dg, need_du);
        if let (Some(n_g), Some(gg)) = (parent_g, dg) {
            grads.register::<Cuda>(n_g.id, gg);
        }
        if let (Some(n_u), Some(gu)) = (parent_u, du) {
            grads.register::<Cuda>(n_u.id, gu);
        }
    }
}

/// Attempts fused CUDA `silu(gate) * up` for `{F32, BF16}` on `AdCuda`, `Cuda`, or `Cuda<bf16, i32>`.
#[inline]
pub(crate) fn try_fused_swiglu<B: Backend>(
    gate: Tensor<B, 3>,
    up: Tensor<B, 3>,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 3>)> {
    if !swiglu_enabled() {
        return Err((gate, up));
    }
    let dt = gate.dtype();
    if up.dtype() != dt || !matches!(dt, DType::F32 | DType::BF16) {
        return Err((gate, up));
    }
    if dt == DType::BF16 && !swiglu_bf16_enabled() {
        return Err((gate, up));
    }
    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let g_c: Tensor<AdCuda, 3> = try_cast(gate).ok().unwrap();
        let u_c: Tensor<AdCuda, 3> = try_cast(up).ok().unwrap();
        let g_ad = g_c.into_primitive().tensor();
        let u_ad = u_c.into_primitive().tensor();

        let out_ad = match FusedSwiGluBwd
            .prepare::<NoCheckpointing>([g_ad.node.clone(), u_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let g_p = g_ad.primitive;
                let u_p = u_ad.primitive;
                let out = cuda_swiglu_fwd(g_p.clone(), u_p.clone());
                prep.finish((g_p, u_p), out)
            }
            OpsKind::UnTracked(prep) => {
                let out = cuda_swiglu_fwd(g_ad.primitive, u_ad.primitive);
                prep.finish(out)
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let g_c: Tensor<Cuda, 3> = try_cast(gate).ok().unwrap();
        let u_c: Tensor<Cuda, 3> = try_cast(up).ok().unwrap();
        let out = cuda_swiglu_fwd(
            g_c.into_primitive().tensor(),
            u_c.into_primitive().tensor(),
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let g_c: Tensor<CudaBf16, 3> = try_cast(gate).ok().unwrap();
        let u_c: Tensor<CudaBf16, 3> = try_cast(up).ok().unwrap();
        let out = cuda_swiglu_fwd(
            g_c.into_primitive().tensor(),
            u_c.into_primitive().tensor(),
        );
        let out_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err((gate, up))
    }
}

// ============================================================================
// Wave 35B Part A: Packed-Input Fused SwiGLU (`gu: [B, N, 2*d_ff] -> [B, N, d_ff]`)
//   - Single packed `gate_up` GEMM in fwd + single `d_gu: [B, N, 2*d_ff]` in bwd
//   - 100% coalesced 128-bit `Vector<bf16,8>`/`Vector<f32,4>` with `4/2/1` fallback
//   - Zero integer division/modulo via 2D CTA grid `(rows_blocks, col_blocks)`
// ============================================================================

#[inline]
fn pick_packed_swiglu_vec_size(d_ff: usize, dtype: DType) -> VectorSize {
    if dtype == DType::BF16 && d_ff.is_multiple_of(8) {
        8
    } else if d_ff.is_multiple_of(4) {
        4
    } else if d_ff.is_multiple_of(2) {
        2
    } else {
        1
    }
}

#[inline]
fn packed_swiglu_cube_dim(d_ff_vec: usize) -> (u32, u32) {
    if d_ff_vec <= 32 {
        (32, 8)
    } else if d_ff_vec <= 64 {
        (64, 4)
    } else if d_ff_vec <= 128 {
        (128, 2)
    } else {
        (256, 1)
    }
}

#[cube(launch_unchecked)]
fn swiglu_packed_fwd_kernel<F: Float, N: Size>(
    gu: &Array<Vector<F, N>>,
    out: &mut Array<Vector<F, N>>,
    rows: usize,
    d_ff_vec: usize,
    #[define(F)] _dt: StorageType,
) {
    let row = (CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let col = (CUBE_POS_Y * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row >= rows || col >= d_ff_vec {
        terminate!();
    }
    let gu_row = row * d_ff_vec * 2usize;
    let gv = gu[gu_row + col];
    let uv = gu[gu_row + d_ff_vec + col];
    let vs = comptime!(gv.size());
    let mut ov = gv;
    #[unroll]
    for k in 0..vs {
        let g = f32::cast_from(gv[k]);
        let u = f32::cast_from(uv[k]);
        let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
        ov[k] = F::cast_from(g * s * u);
    }
    out[row * d_ff_vec + col] = ov;
}

#[cube(launch_unchecked)]
fn swiglu_packed_bwd_kernel<F: Float, N: Size>(
    gu: &Array<Vector<F, N>>,
    dy: &Array<Vector<F, N>>,
    d_gu: &mut Array<Vector<F, N>>,
    rows: usize,
    d_ff_vec: usize,
    #[define(F)] _dt: StorageType,
) {
    let row = (CUBE_POS_X * CUBE_DIM_Y + UNIT_POS_Y) as usize;
    let col = (CUBE_POS_Y * CUBE_DIM_X + UNIT_POS_X) as usize;
    if row >= rows || col >= d_ff_vec {
        terminate!();
    }
    let gu_row = row * d_ff_vec * 2usize;
    let gv = gu[gu_row + col];
    let uv = gu[gu_row + d_ff_vec + col];
    let dv = dy[row * d_ff_vec + col];
    let vs = comptime!(gv.size());
    let mut dgv = gv;
    let mut duv = uv;
    #[unroll]
    for k in 0..vs {
        let g = f32::cast_from(gv[k]);
        let u = f32::cast_from(uv[k]);
        let d = f32::cast_from(dv[k]);
        let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
        dgv[k] = F::cast_from(d * u * s * (1.0f32 + g * (1.0f32 - s)));
        duv[k] = F::cast_from(d * g * s);
    }
    d_gu[gu_row + col] = dgv;
    d_gu[gu_row + d_ff_vec + col] = duv;
}

#[derive(Debug)]
struct SwiGluPackedFwdOp {
    gu: TensorIr,
    out: TensorIr,
    d_ff: usize,
}

impl Operation<CudaRt> for SwiGluPackedFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let gu = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gu));
        let dt = gu.dtype;
        let shape = self.out.shape.clone();
        let rows = shape[0] * shape[1];
        let out = empty_device_contiguous_dtype(gu.client.clone(), gu.device.clone(), shape, dt);
        if rows > 0 && self.d_ff > 0 {
            let vec_size = pick_packed_swiglu_vec_size(self.d_ff, dt);
            let d_ff_vec = self.d_ff / vec_size as usize;
            let (tx, ty) = packed_swiglu_cube_dim(d_ff_vec);
            let cube_dim = CubeDim::new_2d(tx, ty);
            let cube_count = CubeCount::Static(
                rows.div_ceil(ty as usize) as u32,
                d_ff_vec.div_ceil(tx as usize) as u32,
                1,
            );
            unsafe {
                swiglu_packed_fwd_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    gu.into_array_arg(),
                    out.clone().into_array_arg(),
                    rows,
                    d_ff_vec,
                    dt.into(),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct SwiGluPackedBwdOp {
    gu: TensorIr,
    dy: TensorIr,
    d_gu: TensorIr,
    d_ff: usize,
}

impl Operation<CudaRt> for SwiGluPackedBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let gu = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gu));
        let dy = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dy));
        let dt = gu.dtype;
        debug_assert_eq!(dy.dtype, dt);
        let shape = self.gu.shape.clone();
        let rows = shape[0] * shape[1];
        let d_gu = empty_device_contiguous_dtype(gu.client.clone(), gu.device.clone(), shape, dt);
        if rows > 0 && self.d_ff > 0 {
            let vec_size = pick_packed_swiglu_vec_size(self.d_ff, dt);
            let d_ff_vec = self.d_ff / vec_size as usize;
            let (tx, ty) = packed_swiglu_cube_dim(d_ff_vec);
            let cube_dim = CubeDim::new_2d(tx, ty);
            let cube_count = CubeCount::Static(
                rows.div_ceil(ty as usize) as u32,
                d_ff_vec.div_ceil(tx as usize) as u32,
                1,
            );
            unsafe {
                swiglu_packed_bwd_kernel::launch_unchecked(
                    &d_gu.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    gu.into_array_arg(),
                    dy.into_array_arg(),
                    d_gu.clone().into_array_arg(),
                    rows,
                    d_ff_vec,
                    dt.into(),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.d_gu.id, d_gu);
    }
}

fn cuda_swiglu_packed_fwd(gu: FusionTensor<CudaRt>, d_ff: usize) -> FusionTensor<CudaRt> {
    let client = gu.client.clone();
    let out_shape = Shape::from([gu.shape[0], gu.shape[1], d_ff]);
    let dt = gu.dtype;
    let mut streams = OperationStreams::default();
    streams.tensor(&gu);
    let gu_ir = gu.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_swiglu_packed_fwd",
        core::slice::from_ref(&gu_ir),
        core::slice::from_ref(&out_ir),
    ));
    let op = SwiGluPackedFwdOp {
        gu: gu_ir,
        out: out_ir,
        d_ff,
    };
    client.register(streams, ir, op).pop().unwrap()
}

fn cuda_swiglu_packed_bwd(
    gu: FusionTensor<CudaRt>,
    dy: FusionTensor<CudaRt>,
    d_ff: usize,
) -> FusionTensor<CudaRt> {
    let client = gu.client.clone();
    let shape = gu.shape.clone();
    let dt = gu.dtype;
    let mut streams = OperationStreams::default();
    streams.tensor(&gu);
    streams.tensor(&dy);
    let gu_ir = gu.into_ir();
    let dy_ir = dy.into_ir();
    let dgu_ir = TensorIr::uninit(client.create_empty_handle(), shape, dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_swiglu_packed_bwd",
        &[gu_ir.clone(), dy_ir.clone()],
        core::slice::from_ref(&dgu_ir),
    ));
    let op = SwiGluPackedBwdOp {
        gu: gu_ir,
        dy: dy_ir,
        d_gu: dgu_ir,
        d_ff,
    };
    client.register(streams, ir, op).pop().unwrap()
}

#[derive(Debug)]
struct FusedSwiGluPackedBwd;

impl Backward<Cuda, 1> for FusedSwiGluPackedBwd {
    type State = (FusionTensor<CudaRt>, usize);

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (gu, d_ff) = ops.state;
        let dy = grads.consume::<Cuda>(&ops.node);
        let [parent_gu] = ops.parents;
        if let Some(n_gu) = parent_gu {
            let d_gu = cuda_swiglu_packed_bwd(gu, dy, d_ff);
            grads.register::<Cuda>(n_gu.id, d_gu);
        }
    }
}

/// Returns `true` when Wave 35B single-GEMM packed `gate_up` -> `try_fused_swiglu_packed` can run.
#[inline]
pub(crate) fn can_fused_swiglu_packed<B: Backend>(use_bf16: bool) -> bool {
    if !wave35b_packed_gate_up_enabled() {
        return false;
    }
    let is_bf16_backend = TypeId::of::<B>() == TypeId::of::<CudaBf16>();
    let is_cuda_backend = TypeId::of::<B>() == TypeId::of::<AdCuda>()
        || TypeId::of::<B>() == TypeId::of::<Cuda>()
        || is_bf16_backend;
    if !is_cuda_backend {
        return false;
    }
    if (use_bf16 || is_bf16_backend) && !swiglu_bf16_enabled() {
        return false;
    }
    true
}

/// Wave 35B fused CUDA packed SwiGLU: `silu(gu[..., 0..d_ff]) * gu[..., d_ff..2*d_ff]`
/// for `{F32, BF16}` on `AdCuda`, `Cuda`, or `Cuda<bf16, i32>`, writing backward directly
/// into a single contiguous `d_gu: [B, N, 2*d_ff]`.
#[inline]
pub(crate) fn try_fused_swiglu_packed<B: Backend>(
    gu: Tensor<B, 3>,
    d_ff: usize,
) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
    if !wave35b_packed_gate_up_enabled() {
        return Err(gu);
    }
    let dt = gu.dtype();
    if !matches!(dt, DType::F32 | DType::BF16) || gu.dims()[2] != d_ff * 2 {
        return Err(gu);
    }
    if dt == DType::BF16 && !swiglu_bf16_enabled() {
        return Err(gu);
    }
    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let gu_c: Tensor<AdCuda, 3> = try_cast(gu).ok().unwrap();
        let gu_ad = gu_c.into_primitive().tensor();
        let out_ad = match FusedSwiGluPackedBwd
            .prepare::<NoCheckpointing>([gu_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let gu_p = gu_ad.primitive;
                let out = cuda_swiglu_packed_fwd(gu_p.clone(), d_ff);
                prep.finish((gu_p, d_ff), out)
            }
            OpsKind::UnTracked(prep) => {
                let out = cuda_swiglu_packed_fwd(gu_ad.primitive, d_ff);
                prep.finish(out)
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let gu_c: Tensor<Cuda, 3> = try_cast(gu).ok().unwrap();
        let out = cuda_swiglu_packed_fwd(gu_c.into_primitive().tensor(), d_ff);
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let gu_c: Tensor<CudaBf16, 3> = try_cast(gu).ok().unwrap();
        let out = cuda_swiglu_packed_fwd(gu_c.into_primitive().tensor(), d_ff);
        let out_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err(gu)
    }
}

// ============================================================================
// Kernel #4 (Wave 24): Single-Block XOR-Swizzled Bank-Conflict-Free
// FlashAttention-with-PairBias (N <= 64, head_dim == 32, fwd + bwd)
//   - Native 32-bit u32 block-local indexing, 8 warps/CTA (zero register spills)
//   - Forward: 2-row register tiling (2x s_k & s_v reuse) + linear s_p LDS broadcast (4x unroll)
//   - Backward: 1-row Phase 1 + 2-col Phase 2 (2x Q/dO reuse) + linear s_p/s_ds LDS broadcast (4x unroll)
//   - 3 tile tiers: N<=16 (5KB fwd / 6KB bwd), N<=32 (10KB / 16KB), N<=64 (20KB / 48KB exact)
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn flash_pair_attn_fwd_v3_kernel(
    q: &Array<f32>,
    k: &Array<f32>,
    v: &Array<f32>,
    pair_bias: &Array<f32>,
    pad_penalty: &Array<f32>,
    out: &mut Array<f32>,
    lse_out: &mut Array<f32>,
    scale: f32,
    n_u32: u32,
    n_heads_u32: u32,
    #[comptime] has_bias: bool,
    #[comptime] save_lse: bool,
    #[comptime] n_tile: u32,
    #[comptime] bnhd_layout: bool,
) {
    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    let mut s_k = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        512usize
    } else if n_tile == 1 {
        1024usize
    } else {
        2048usize
    }));
    let mut s_v = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        512usize
    } else if n_tile == 1 {
        1024usize
    } else {
        2048usize
    }));
    // 2 rows per warp x 8 warps = 16 rows of tile_n -> 256 / 512 / 1024 f32 (1 / 2 / 4 KB)
    let mut s_p = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        256usize
    } else if n_tile == 1 {
        512usize
    } else {
        1024usize
    }));

    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let qkv_row_stride = if comptime!(bnhd_layout) {
        n_heads * 32usize
    } else {
        usize::new(32i64)
    };
    let qkv_base = if comptime!(bnhd_layout) {
        (batch_idx as usize) * n * qkv_row_stride + (head_idx as usize) * 32usize
    } else {
        (bh_idx as usize) * n * 32usize
    };
    let bias_base = (bh_idx as usize) * n * n;
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * n * 2usize;

    let zero = f32::new(0.0_f32);
    let neg_inf = f32::new(-3.4028234e38_f32);

    // Step 1: Cooperative coalesced load of K & V into XOR-swizzled SMEM (8 warps, 0 bank conflicts).
    if comptime!(n_tile == 0) {
        #[unroll]
        for step in 0u32..2u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
            if r < n_u32 {
                let g_idx = qkv_base + (r as usize) * qkv_row_stride + (lane as usize);
                s_k[sm_idx] = k[g_idx];
                s_v[sm_idx] = v[g_idx];
            } else {
                s_k[sm_idx] = zero;
                s_v[sm_idx] = zero;
            }
        }
    } else if comptime!(n_tile == 1) {
        #[unroll]
        for step in 0u32..4u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
            if r < n_u32 {
                let g_idx = qkv_base + (r as usize) * qkv_row_stride + (lane as usize);
                s_k[sm_idx] = k[g_idx];
                s_v[sm_idx] = v[g_idx];
            } else {
                s_k[sm_idx] = zero;
                s_v[sm_idx] = zero;
            }
        }
    } else {
        #[unroll]
        for step in 0u32..8u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ (r & 31u32))) as usize;
            if r < n_u32 {
                let g_idx = qkv_base + (r as usize) * qkv_row_stride + (lane as usize);
                s_k[sm_idx] = k[g_idx];
                s_v[sm_idx] = v[g_idx];
            } else {
                s_k[sm_idx] = zero;
                s_v[sm_idx] = zero;
            }
        }
    }

    // Preload pad_penalty[batch_idx, lane / lane+32] once into registers.
    let b0 = lane < n_u32;
    let mut pad0 = zero;
    if b0 {
        pad0 = pad_penalty[pad_base + (lane as usize)];
    }
    let c1 = lane + 32u32;
    let b1 = comptime!(n_tile == 2) && (c1 < n_u32);
    let mut pad1 = zero;
    if b1 {
        pad1 = pad_penalty[pad_base + (c1 as usize)];
    }

    sync_cube();

    let tile_n = comptime!(if n_tile == 0 {
        16u32
    } else if n_tile == 1 {
        32u32
    } else {
        64u32
    });
    let sp_row0 = (warp_id * 2u32) * tile_n;
    let sp_row1 = sp_row0 + tile_n;
    let k_lane = if comptime!(n_tile == 0) {
        lane & 15u32
    } else {
        lane
    };
    let k_row0 = k_lane << 5u32;
    let k_row1 = (lane + 32u32) << 5u32;

    // 2-row register-tiled loop: i0 = warp_id + 16*t, i1 = i0 + 8.
    let mut i0 = warp_id;
    while i0 < n_u32 {
        let i1 = i0 + 8u32;
        let has_i1 = i1 < n_u32;

        let row_g0 = qkv_base + (i0 as usize) * qkv_row_stride + (lane as usize);
        let q0_d = q[row_g0] * scale;
        let row_g1 = qkv_base + (i1 as usize) * qkv_row_stride + (lane as usize);
        let mut q1_d = zero;
        if has_i1 {
            q1_d = q[row_g1] * scale;
        }

        // Step 2: 2-row Q @ K^T (2x SMEM reuse on s_k).
        let mut acc0_0 = zero;
        let mut acc1_0 = zero;
        let mut acc0_1 = zero;
        let mut acc1_1 = zero;
        #[unroll]
        for d in 0u32..32u32 {
            let q0_val = plane_broadcast(q0_d, d);
            let q1_val = plane_broadcast(q1_d, d);
            let c_swiz = d ^ k_lane;
            let k0 = s_k[(k_row0 | c_swiz) as usize];
            acc0_0 += q0_val * k0;
            acc1_0 += q1_val * k0;
            if comptime!(n_tile == 2) {
                let k1 = s_k[(k_row1 | c_swiz) as usize];
                acc0_1 += q0_val * k1;
                acc1_1 += q1_val * k1;
            }
        }

        // Step 3: Fused pair_bias + pad_penalty + softmax -> store into linear s_p.
        let b_row0 = bias_base + (i0 as usize) * n;
        let mut s0_0 = neg_inf;
        if b0 {
            let mut s = acc0_0 + pad0;
            if comptime!(has_bias) {
                s += pair_bias[b_row0 + (lane as usize)];
            }
            s0_0 = s;
        }
        if comptime!(n_tile < 2) {
            let m0 = plane_max(s0_0);
            let mut e0 = zero;
            if b0 {
                e0 = (s0_0 - m0).exp();
            }
            let l0 = plane_sum(e0);
            let inv_l0 = if l0 > zero {
                f32::new(1.0_f32) / l0
            } else {
                zero
            };
            let p0_0 = e0 * inv_l0;
            if comptime!(save_lse) {
                if lane == 0u32 {
                    let lse_idx = lse_base + (i0 as usize) * 2usize;
                    lse_out[lse_idx] = m0;
                    lse_out[lse_idx + 1usize] = inv_l0;
                }
            }
            if comptime!(n_tile == 0) {
                if lane < 16u32 {
                    s_p[(sp_row0 + lane) as usize] = p0_0;
                }
            } else {
                s_p[(sp_row0 + lane) as usize] = p0_0;
            }
        } else {
            let mut s0_1 = neg_inf;
            if b1 {
                let mut s = acc0_1 + pad1;
                if comptime!(has_bias) {
                    s += pair_bias[b_row0 + (c1 as usize)];
                }
                s0_1 = s;
            }
            let m0 = plane_max(s0_0.max(s0_1));
            let mut e0 = zero;
            if b0 {
                e0 = (s0_0 - m0).exp();
            }
            let mut e1 = zero;
            if b1 {
                e1 = (s0_1 - m0).exp();
            }
            let l0 = plane_sum(e0 + e1);
            let inv_l0 = if l0 > zero {
                f32::new(1.0_f32) / l0
            } else {
                zero
            };
            if comptime!(save_lse) {
                if lane == 0u32 {
                    let lse_idx = lse_base + (i0 as usize) * 2usize;
                    lse_out[lse_idx] = m0;
                    lse_out[lse_idx + 1usize] = inv_l0;
                }
            }
            s_p[(sp_row0 + lane) as usize] = e0 * inv_l0;
            s_p[(sp_row0 + c1) as usize] = e1 * inv_l0;
        }

        if has_i1 {
            let b_row1 = bias_base + (i1 as usize) * n;
            let mut s1_0 = neg_inf;
            if b0 {
                let mut s = acc1_0 + pad0;
                if comptime!(has_bias) {
                    s += pair_bias[b_row1 + (lane as usize)];
                }
                s1_0 = s;
            }
            if comptime!(n_tile < 2) {
                let m1 = plane_max(s1_0);
                let mut e0 = zero;
                if b0 {
                    e0 = (s1_0 - m1).exp();
                }
                let l1 = plane_sum(e0);
                let inv_l1 = if l1 > zero {
                    f32::new(1.0_f32) / l1
                } else {
                    zero
                };
                let p1_0 = e0 * inv_l1;
                if comptime!(save_lse) {
                    if lane == 0u32 {
                        let lse_idx = lse_base + (i1 as usize) * 2usize;
                        lse_out[lse_idx] = m1;
                        lse_out[lse_idx + 1usize] = inv_l1;
                    }
                }
                if comptime!(n_tile == 0) {
                    if lane < 16u32 {
                        s_p[(sp_row1 + lane) as usize] = p1_0;
                    }
                } else {
                    s_p[(sp_row1 + lane) as usize] = p1_0;
                }
            } else {
                let mut s1_1 = neg_inf;
                if b1 {
                    let mut s = acc1_1 + pad1;
                    if comptime!(has_bias) {
                        s += pair_bias[b_row1 + (c1 as usize)];
                    }
                    s1_1 = s;
                }
                let m1 = plane_max(s1_0.max(s1_1));
                let mut e0 = zero;
                if b0 {
                    e0 = (s1_0 - m1).exp();
                }
                let mut e1 = zero;
                if b1 {
                    e1 = (s1_1 - m1).exp();
                }
                let l1 = plane_sum(e0 + e1);
                let inv_l1 = if l1 > zero {
                    f32::new(1.0_f32) / l1
                } else {
                    zero
                };
                if comptime!(save_lse) {
                    if lane == 0u32 {
                        let lse_idx = lse_base + (i1 as usize) * 2usize;
                        lse_out[lse_idx] = m1;
                        lse_out[lse_idx + 1usize] = inv_l1;
                    }
                }
                s_p[(sp_row1 + lane) as usize] = e0 * inv_l1;
                s_p[(sp_row1 + c1) as usize] = e1 * inv_l1;
            }
        }

        sync_plane();

        // Step 4: 2-row P @ V via 4x-unrolled LDS broadcast (0 SHFL.SYNC, 2x s_v reuse!).
        let mut o0_d = zero;
        let mut o1_d = zero;
        let mut j = 0u32;
        while j + 4u32 <= n_u32 {
            #[unroll]
            for u in 0u32..4u32 {
                let ju = j + u;
                let v_jd = s_v[((ju << 5u32) | (lane ^ (ju & 31u32))) as usize];
                o0_d += s_p[(sp_row0 + ju) as usize] * v_jd;
                if has_i1 {
                    o1_d += s_p[(sp_row1 + ju) as usize] * v_jd;
                }
            }
            j += 4u32;
        }
        while j < n_u32 {
            let v_jd = s_v[((j << 5u32) | (lane ^ (j & 31u32))) as usize];
            o0_d += s_p[(sp_row0 + j) as usize] * v_jd;
            if has_i1 {
                o1_d += s_p[(sp_row1 + j) as usize] * v_jd;
            }
            j += 1u32;
        }

        out[row_g0] = o0_d;
        if has_i1 {
            out[row_g1] = o1_d;
        }

        i0 += 16u32;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn flash_pair_attn_bwd_v3_kernel(
    q: &Array<f32>,
    k: &Array<f32>,
    v: &Array<f32>,
    pair_bias: &Array<f32>,
    pad_penalty: &Array<f32>,
    out: &Array<f32>,
    lse: &Array<f32>,
    d_out: &Array<f32>,
    d_q: &mut Array<f32>,
    d_k: &mut Array<f32>,
    d_v: &mut Array<f32>,
    d_bias: &mut Array<f32>,
    scale: f32,
    n_u32: u32,
    n_heads_u32: u32,
    write_qkv_mask: u32,
    #[comptime] has_bias: bool,
    #[comptime] write_dbias: bool,
    #[comptime] n_tile: u32,
    #[comptime] bnhd_layout: bool,
) {
    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    // 6 KB for N<=16, 16 KB for N<=32, 48.0 KB exact (49,152 B) for N<=64 (8 warps = 0 spills).
    let mut s_a = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        512usize
    } else if n_tile == 1 {
        1024usize
    } else {
        2048usize
    }));
    let mut s_b = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        512usize
    } else if n_tile == 1 {
        1024usize
    } else {
        2048usize
    }));
    let mut s_p = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        256usize
    } else if n_tile == 1 {
        1024usize
    } else {
        4096usize
    }));
    let mut s_ds = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        256usize
    } else if n_tile == 1 {
        1024usize
    } else {
        4096usize
    }));

    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let qkv_row_stride = if comptime!(bnhd_layout) {
        n_heads * 32usize
    } else {
        usize::new(32i64)
    };
    let qkv_base = if comptime!(bnhd_layout) {
        (batch_idx as usize) * n * qkv_row_stride + (head_idx as usize) * 32usize
    } else {
        (bh_idx as usize) * n * 32usize
    };
    let bias_base = (bh_idx as usize) * n * n;
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * n * 2usize;

    let zero = f32::new(0.0_f32);

    // Phase 1 load: K -> s_a, V -> s_b (XOR-swizzled, 8 warps).
    if comptime!(n_tile == 0) {
        #[unroll]
        for step in 0u32..2u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
            if r < n_u32 {
                let g_idx = qkv_base + (r as usize) * qkv_row_stride + (lane as usize);
                s_a[sm_idx] = k[g_idx];
                s_b[sm_idx] = v[g_idx];
            } else {
                s_a[sm_idx] = zero;
                s_b[sm_idx] = zero;
            }
        }
    } else if comptime!(n_tile == 1) {
        #[unroll]
        for step in 0u32..4u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
            if r < n_u32 {
                let g_idx = qkv_base + (r as usize) * qkv_row_stride + (lane as usize);
                s_a[sm_idx] = k[g_idx];
                s_b[sm_idx] = v[g_idx];
            } else {
                s_a[sm_idx] = zero;
                s_b[sm_idx] = zero;
            }
        }
    } else {
        #[unroll]
        for step in 0u32..8u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ (r & 31u32))) as usize;
            if r < n_u32 {
                let g_idx = qkv_base + (r as usize) * qkv_row_stride + (lane as usize);
                s_a[sm_idx] = k[g_idx];
                s_b[sm_idx] = v[g_idx];
            } else {
                s_a[sm_idx] = zero;
                s_b[sm_idx] = zero;
            }
        }
    }

    let b0 = lane < n_u32;
    let mut pad0 = zero;
    if b0 {
        pad0 = pad_penalty[pad_base + (lane as usize)];
    }
    let c1 = lane + 32u32;
    let b1 = comptime!(n_tile == 2) && (c1 < n_u32);
    let mut pad1 = zero;
    if b1 {
        pad1 = pad_penalty[pad_base + (c1 as usize)];
    }

    // Sync #1: K, V ready in s_a, s_b.
    sync_cube();

    let tile_shift = comptime!(if n_tile == 0 {
        4u32
    } else if n_tile == 1 {
        5u32
    } else {
        6u32
    });
    let tile_stride = comptime!(if n_tile == 0 {
        16u32
    } else if n_tile == 1 {
        32u32
    } else {
        64u32
    });
    let write_dq = (write_qkv_mask & 1u32) != 0u32;
    let kv_lane = if comptime!(n_tile == 0) {
        lane & 15u32
    } else {
        lane
    };
    let kv_row0 = kv_lane << 5u32;
    let kv_row1 = (lane + 32u32) << 5u32;

    // Phase 1: 1-row low-register pass -> linear s_p, s_ds, optional dBias, and 4x-unrolled LDS dQ.
    let mut i = warp_id;
    while i < n_u32 {
        let row_g = qkv_base + (i as usize) * qkv_row_stride + (lane as usize);
        let q_d = q[row_g] * scale;
        let o_d = out[row_g];
        let do_d = d_out[row_g];
        let d_i = plane_sum(o_d * do_d);
        let lse_idx = lse_base + (i as usize) * 2usize;
        let m_i = lse[lse_idx];
        let inv_l_i = lse[lse_idx + 1usize];

        let mut s0 = zero;
        let mut dp0 = zero;
        let mut s1 = zero;
        let mut dp1 = zero;
        #[unroll]
        for d in 0u32..32u32 {
            let q_val = plane_broadcast(q_d, d);
            let do_val = plane_broadcast(do_d, d);
            let c_swiz = d ^ kv_lane;
            let idx0 = (kv_row0 | c_swiz) as usize;
            s0 += q_val * s_a[idx0];
            dp0 += do_val * s_b[idx0];
            if comptime!(n_tile == 2) {
                let idx1 = (kv_row1 | c_swiz) as usize;
                s1 += q_val * s_a[idx1];
                dp1 += do_val * s_b[idx1];
            }
        }

        let b_row = bias_base + (i as usize) * n;
        let mat_row = i << tile_shift;
        let mut p0 = zero;
        let mut ds0 = zero;
        if b0 {
            let mut sc = s0 + pad0;
            if comptime!(has_bias) {
                sc += pair_bias[b_row + (lane as usize)];
            }
            p0 = (sc - m_i).exp() * inv_l_i;
            ds0 = p0 * (dp0 - d_i);
            if comptime!(write_dbias) {
                d_bias[b_row + (lane as usize)] = ds0;
            }
        }
        if comptime!(n_tile == 0) {
            if lane < 16u32 {
                let sm = (mat_row + lane) as usize;
                s_p[sm] = p0;
                s_ds[sm] = ds0;
            }
        } else {
            let sm = (mat_row + lane) as usize;
            s_p[sm] = p0;
            s_ds[sm] = ds0;
        }

        if comptime!(n_tile == 2) {
            let mut p1 = zero;
            let mut ds1 = zero;
            if b1 {
                let mut sc = s1 + pad1;
                if comptime!(has_bias) {
                    sc += pair_bias[b_row + (c1 as usize)];
                }
                p1 = (sc - m_i).exp() * inv_l_i;
                ds1 = p1 * (dp1 - d_i);
                if comptime!(write_dbias) {
                    d_bias[b_row + (c1 as usize)] = ds1;
                }
            }
            let sm1 = (mat_row + c1) as usize;
            s_p[sm1] = p1;
            s_ds[sm1] = ds1;
        }

        sync_plane();

        if write_dq {
            let mut dq_d = zero;
            let mut j = 0u32;
            while j + 4u32 <= n_u32 {
                #[unroll]
                for u in 0u32..4u32 {
                    let ju = j + u;
                    let ds_ij = s_ds[(mat_row + ju) as usize];
                    let k_jd = s_a[((ju << 5u32) | (lane ^ (ju & 31u32))) as usize];
                    dq_d += ds_ij * k_jd;
                }
                j += 4u32;
            }
            while j < n_u32 {
                let ds_ij = s_ds[(mat_row + j) as usize];
                let k_jd = s_a[((j << 5u32) | (lane ^ (j & 31u32))) as usize];
                dq_d += ds_ij * k_jd;
                j += 1u32;
            }
            d_q[row_g] = dq_d * scale;
        }

        i += 8u32;
    }

    // Phase 2: overwrite s_a, s_b with Q, dO -> 2-col register-tiled dK, dV (4x unroll, 0 atomicAdd).
    let write_dk = (write_qkv_mask & 2u32) != 0u32;
    let write_dv = (write_qkv_mask & 4u32) != 0u32;
    if write_dk || write_dv {
        // Sync #2: Phase 1 finished reading s_a (K) and writing s_p, s_ds.
        sync_cube();

        if comptime!(n_tile == 0) {
            #[unroll]
            for step in 0u32..2u32 {
                let r = warp_id + step * 8u32;
                if r < n_u32 {
                    let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
                    let g_idx = qkv_base + (r as usize) * qkv_row_stride + (lane as usize);
                    s_a[sm_idx] = q[g_idx];
                    s_b[sm_idx] = d_out[g_idx];
                }
            }
        } else if comptime!(n_tile == 1) {
            #[unroll]
            for step in 0u32..4u32 {
                let r = warp_id + step * 8u32;
                if r < n_u32 {
                    let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
                    let g_idx = qkv_base + (r as usize) * qkv_row_stride + (lane as usize);
                    s_a[sm_idx] = q[g_idx];
                    s_b[sm_idx] = d_out[g_idx];
                }
            }
        } else {
            #[unroll]
            for step in 0u32..8u32 {
                let r = warp_id + step * 8u32;
                if r < n_u32 {
                    let sm_idx = ((r << 5u32) | (lane ^ (r & 31u32))) as usize;
                    let g_idx = qkv_base + (r as usize) * qkv_row_stride + (lane as usize);
                    s_a[sm_idx] = q[g_idx];
                    s_b[sm_idx] = d_out[g_idx];
                }
            }
        }

        // Sync #3: Q, dO ready in s_a, s_b.
        sync_cube();

        let mut j0 = warp_id;
        while j0 < n_u32 {
            let j1 = j0 + 8u32;
            let has_j1 = j1 < n_u32;
            let mut dk0_d = zero;
            let mut dv0_d = zero;
            let mut dk1_d = zero;
            let mut dv1_d = zero;

            let mut r = 0u32;
            let mut mat_base = 0u32;
            while r + 4u32 <= n_u32 {
                #[unroll]
                for u in 0u32..4u32 {
                    let ru = r + u;
                    let sm_rd = ((ru << 5u32) | (lane ^ (ru & 31u32))) as usize;
                    let q_rd = s_a[sm_rd];
                    let do_rd = s_b[sm_rd];
                    let mb = mat_base + u * tile_stride;
                    let idx0 = (mb + j0) as usize;
                    dk0_d += s_ds[idx0] * q_rd;
                    dv0_d += s_p[idx0] * do_rd;
                    if has_j1 {
                        let idx1 = (mb + j1) as usize;
                        dk1_d += s_ds[idx1] * q_rd;
                        dv1_d += s_p[idx1] * do_rd;
                    }
                }
                r += 4u32;
                mat_base += tile_stride * 4u32;
            }
            while r < n_u32 {
                let sm_rd = ((r << 5u32) | (lane ^ (r & 31u32))) as usize;
                let q_rd = s_a[sm_rd];
                let do_rd = s_b[sm_rd];
                let idx0 = (mat_base + j0) as usize;
                dk0_d += s_ds[idx0] * q_rd;
                dv0_d += s_p[idx0] * do_rd;
                if has_j1 {
                    let idx1 = (mat_base + j1) as usize;
                    dk1_d += s_ds[idx1] * q_rd;
                    dv1_d += s_p[idx1] * do_rd;
                }
                r += 1u32;
                mat_base += tile_stride;
            }

            let col_g0 = qkv_base + (j0 as usize) * qkv_row_stride + (lane as usize);
            if write_dk {
                d_k[col_g0] = dk0_d * scale;
            }
            if write_dv {
                d_v[col_g0] = dv0_d;
            }
            if has_j1 {
                let col_g1 = qkv_base + (j1 as usize) * qkv_row_stride + (lane as usize);
                if write_dk {
                    d_k[col_g1] = dk1_d * scale;
                }
                if write_dv {
                    d_v[col_g1] = dv1_d;
                }
            }

            j0 += 16u32;
        }
    }
}

#[derive(Debug)]
struct FlashAttnFwdOp {
    q: TensorIr,
    k: TensorIr,
    v: TensorIr,
    pair_bias: Option<TensorIr>,
    pad_penalty: TensorIr,
    out: TensorIr,
    lse: Option<TensorIr>,
    scale: f32,
    n_heads: usize,
    bnhd_layout: bool,
}

impl Operation<CudaRt> for FlashAttnFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let q = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.q));
        let k = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.k));
        let v = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.v));
        let pad = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.pad_penalty));
        let bias = self
            .pair_bias
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCuda>(ir)));

        let out_shape = self.out.shape.clone();
        let n = out_shape[1];
        let batch = if self.bnhd_layout {
            out_shape[0]
        } else {
            out_shape[0] / self.n_heads
        };

        let out = empty_device_contiguous_dtype(
            q.client.clone(),
            q.device.clone(),
            out_shape,
            DType::F32,
        );
        let lse_tensor = self.lse.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                q.client.clone(),
                q.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });

        if batch > 0 && self.n_heads > 0 && n > 0 {
            let has_bias = bias.is_some();
            let save_lse = lse_tensor.is_some();
            let n_tile: u32 = if n <= 16 {
                0
            } else if n <= 32 {
                1
            } else {
                2
            };
            let bias_arg = match bias {
                Some(b) => b.into_array_arg(),
                None => q.clone().into_array_arg(),
            };
            let lse_arg = match lse_tensor {
                Some(ref l) => l.clone().into_array_arg(),
                None => empty_device_contiguous_dtype(
                    q.client.clone(),
                    q.device.clone(),
                    Shape::from([1]),
                    DType::F32,
                )
                .into_array_arg(),
            };
            let cube_dim = CubeDim::new_2d(32, 8);
            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            unsafe {
                flash_pair_attn_fwd_v3_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    q.into_array_arg(),
                    k.into_array_arg(),
                    v.into_array_arg(),
                    bias_arg,
                    pad.into_array_arg(),
                    out.clone().into_array_arg(),
                    lse_arg,
                    self.scale,
                    n as u32,
                    self.n_heads as u32,
                    has_bias,
                    save_lse,
                    n_tile,
                    self.bnhd_layout,
                );
            }
        }

        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
        if let (Some(lse_ir), Some(lse_t)) = (&self.lse, lse_tensor) {
            handles.register_float_tensor::<InnerCuda>(&lse_ir.id, lse_t);
        }
    }
}

#[derive(Debug)]
struct FlashAttnBwdOp {
    q: TensorIr,
    k: TensorIr,
    v: TensorIr,
    pair_bias: Option<TensorIr>,
    pad_penalty: TensorIr,
    out: TensorIr,
    lse: TensorIr,
    d_out: TensorIr,
    d_q: Option<TensorIr>,
    d_k: Option<TensorIr>,
    d_v: Option<TensorIr>,
    d_bias: Option<TensorIr>,
    scale: f32,
    n_heads: usize,
    bnhd_layout: bool,
}

impl Operation<CudaRt> for FlashAttnBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let q = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.q));
        let k = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.k));
        let v = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.v));
        let pad = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.pad_penalty));
        let out = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.out));
        let lse = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.lse));
        let d_out = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.d_out));
        let bias = self
            .pair_bias
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCuda>(ir)));

        let q_shape = self.q.shape.clone();
        let n = q_shape[1];
        let batch = if self.bnhd_layout {
            q_shape[0]
        } else {
            q_shape[0] / self.n_heads
        };

        let make_out = |ir: &Option<TensorIr>| {
            ir.as_ref().map(|t| {
                empty_device_contiguous_dtype(
                    q.client.clone(),
                    q.device.clone(),
                    t.shape.clone(),
                    DType::F32,
                )
            })
        };
        let dq_t = make_out(&self.d_q);
        let dk_t = make_out(&self.d_k);
        let dv_t = make_out(&self.d_v);
        let dbias_t = make_out(&self.d_bias);

        let dummy = || {
            empty_device_contiguous_dtype(
                q.client.clone(),
                q.device.clone(),
                Shape::from([1]),
                DType::F32,
            )
        };

        if batch > 0 && self.n_heads > 0 && n > 0 {
            let has_bias = bias.is_some();
            let write_dbias = dbias_t.is_some();
            let n_tile: u32 = if n <= 16 {
                0
            } else if n <= 32 {
                1
            } else {
                2
            };
            let write_qkv_mask = u32::from(dq_t.is_some())
                | (u32::from(dk_t.is_some()) << 1)
                | (u32::from(dv_t.is_some()) << 2);

            let bias_arg = match bias {
                Some(b) => b.into_array_arg(),
                None => q.clone().into_array_arg(),
            };
            let dq_arg = dq_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy().into_array_arg());
            let dk_arg = dk_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy().into_array_arg());
            let dv_arg = dv_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy().into_array_arg());
            let dbias_arg = dbias_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy().into_array_arg());

            let cube_dim = CubeDim::new_2d(32, 8);
            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            unsafe {
                flash_pair_attn_bwd_v3_kernel::launch_unchecked(
                    &q.client,
                    cube_count,
                    cube_dim,
                    q.clone().into_array_arg(),
                    k.into_array_arg(),
                    v.into_array_arg(),
                    bias_arg,
                    pad.into_array_arg(),
                    out.into_array_arg(),
                    lse.into_array_arg(),
                    d_out.into_array_arg(),
                    dq_arg,
                    dk_arg,
                    dv_arg,
                    dbias_arg,
                    self.scale,
                    n as u32,
                    self.n_heads as u32,
                    write_qkv_mask,
                    has_bias,
                    write_dbias,
                    n_tile,
                    self.bnhd_layout,
                );
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_q, dq_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_k, dk_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_v, dv_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_bias, dbias_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cuda_flash_attn_fwd(
    q: FusionTensor<CudaRt>,
    k: FusionTensor<CudaRt>,
    v: FusionTensor<CudaRt>,
    pair_bias: Option<FusionTensor<CudaRt>>,
    pad_penalty: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    bnhd_layout: bool,
    save_lse: bool,
) -> (FusionTensor<CudaRt>, Option<FusionTensor<CudaRt>>) {
    let client = q.client.clone();
    let out_shape = q.shape.clone();
    let n = out_shape[1];
    let bh = if bnhd_layout {
        out_shape[0] * n_heads
    } else {
        out_shape[0]
    };

    let mut streams = OperationStreams::default();
    streams.tensor(&q);
    streams.tensor(&k);
    streams.tensor(&v);
    streams.tensor(&pad_penalty);
    if let Some(ref b) = pair_bias {
        streams.tensor(b);
    }

    let q_ir = q.into_ir();
    let k_ir = k.into_ir();
    let v_ir = v.into_ir();
    let pad_ir = pad_penalty.into_ir();
    let bias_ir = pair_bias.map(|b| b.into_ir());
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, DType::F32);
    let lse_ir = save_lse.then(|| {
        TensorIr::uninit(client.create_empty_handle(), Shape::from([bh, n, 2]), DType::F32)
    });

    let mut inputs = Vec::with_capacity(5);
    inputs.push(q_ir.clone());
    inputs.push(k_ir.clone());
    inputs.push(v_ir.clone());
    inputs.push(pad_ir.clone());
    if let Some(ref b) = bias_ir {
        inputs.push(b.clone());
    }
    let mut outputs = Vec::with_capacity(2);
    outputs.push(out_ir.clone());
    if let Some(ref l) = lse_ir {
        outputs.push(l.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new("v4_flash_pair_attn_fwd", &inputs, &outputs));
    let op = FlashAttnFwdOp {
        q: q_ir,
        k: k_ir,
        v: v_ir,
        pair_bias: bias_ir,
        pad_penalty: pad_ir,
        out: out_ir,
        lse: lse_ir,
        scale,
        n_heads,
        bnhd_layout,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let out = outs.next().unwrap();
    let lse = if save_lse { outs.next() } else { None };
    (out, lse)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cuda_flash_attn_bwd(
    q: FusionTensor<CudaRt>,
    k: FusionTensor<CudaRt>,
    v: FusionTensor<CudaRt>,
    pair_bias: Option<FusionTensor<CudaRt>>,
    pad_penalty: FusionTensor<CudaRt>,
    out: FusionTensor<CudaRt>,
    lse: FusionTensor<CudaRt>,
    d_out: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    bnhd_layout: bool,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dbias: bool,
) -> (
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
) {
    let client = q.client.clone();
    let q_shape = q.shape.clone();
    let bias_shape = pair_bias.as_ref().map(|b| b.shape.clone());

    let mut streams = OperationStreams::default();
    streams.tensor(&q);
    streams.tensor(&k);
    streams.tensor(&v);
    streams.tensor(&pad_penalty);
    streams.tensor(&out);
    streams.tensor(&lse);
    streams.tensor(&d_out);
    if let Some(ref b) = pair_bias {
        streams.tensor(b);
    }

    let q_ir = q.into_ir();
    let k_ir = k.into_ir();
    let v_ir = v.into_ir();
    let pad_ir = pad_penalty.into_ir();
    let out_ir = out.into_ir();
    let lse_ir = lse.into_ir();
    let do_ir = d_out.into_ir();
    let bias_ir = pair_bias.map(|b| b.into_ir());

    let dq_ir =
        need_dq.then(|| TensorIr::uninit(client.create_empty_handle(), q_shape.clone(), DType::F32));
    let dk_ir =
        need_dk.then(|| TensorIr::uninit(client.create_empty_handle(), q_shape.clone(), DType::F32));
    let dv_ir = need_dv.then(|| TensorIr::uninit(client.create_empty_handle(), q_shape, DType::F32));
    let dbias_ir = if need_dbias {
        bias_shape.map(|s| TensorIr::uninit(client.create_empty_handle(), s, DType::F32))
    } else {
        None
    };

    let mut inputs = Vec::with_capacity(8);
    inputs.push(q_ir.clone());
    inputs.push(k_ir.clone());
    inputs.push(v_ir.clone());
    inputs.push(pad_ir.clone());
    inputs.push(out_ir.clone());
    inputs.push(lse_ir.clone());
    inputs.push(do_ir.clone());
    if let Some(ref b) = bias_ir {
        inputs.push(b.clone());
    }

    let mut outputs = Vec::with_capacity(4);
    if let Some(ref d) = dq_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dk_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dv_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dbias_ir {
        outputs.push(d.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new("v4_flash_pair_attn_bwd", &inputs, &outputs));
    let op = FlashAttnBwdOp {
        q: q_ir,
        k: k_ir,
        v: v_ir,
        pair_bias: bias_ir,
        pad_penalty: pad_ir,
        out: out_ir,
        lse: lse_ir,
        d_out: do_ir,
        d_q: dq_ir,
        d_k: dk_ir,
        d_v: dv_ir,
        d_bias: dbias_ir,
        scale,
        n_heads,
        bnhd_layout,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dq = if need_dq { outs.next() } else { None };
    let dk = if need_dk { outs.next() } else { None };
    let dv = if need_dv { outs.next() } else { None };
    let dbias = if need_dbias { outs.next() } else { None };
    (dq, dk, dv, dbias)
}

#[derive(Clone, Debug)]
struct FlashAttnBiasState {
    q: FusionTensor<CudaRt>,
    k: FusionTensor<CudaRt>,
    v: FusionTensor<CudaRt>,
    pair_bias: FusionTensor<CudaRt>,
    pad_penalty: FusionTensor<CudaRt>,
    out: FusionTensor<CudaRt>,
    lse: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    bnhd_layout: bool,
}

#[derive(Debug)]
struct FlashAttnBiasBwd;

impl Backward<Cuda, 4> for FlashAttnBiasBwd {
    type State = FlashAttnBiasState;

    fn backward(
        self,
        ops: Ops<Self::State, 4>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let st = ops.state;
        let d_out = grads.consume::<Cuda>(&ops.node);
        let [parent_q, parent_k, parent_v, parent_bias] = ops.parents;
        let need_dq = parent_q.is_some();
        let need_dk = parent_k.is_some();
        let need_dv = parent_v.is_some();
        let need_dbias = parent_bias.is_some();
        if !need_dq && !need_dk && !need_dv && !need_dbias {
            return;
        }
        let (dq, dk, dv, dbias) = cuda_flash_attn_bwd(
            st.q,
            st.k,
            st.v,
            Some(st.pair_bias),
            st.pad_penalty,
            st.out,
            st.lse,
            d_out,
            st.scale,
            st.n_heads,
            st.bnhd_layout,
            need_dq,
            need_dk,
            need_dv,
            need_dbias,
        );
        if let (Some(n), Some(g)) = (parent_q, dq) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_k, dk) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_v, dv) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_bias, dbias) {
            grads.register::<Cuda>(n.id, g);
        }
    }
}

#[derive(Clone, Debug)]
struct FlashAttnNoBiasState {
    q: FusionTensor<CudaRt>,
    k: FusionTensor<CudaRt>,
    v: FusionTensor<CudaRt>,
    pad_penalty: FusionTensor<CudaRt>,
    out: FusionTensor<CudaRt>,
    lse: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    bnhd_layout: bool,
}

#[derive(Debug)]
struct FlashAttnNoBiasBwd;

impl Backward<Cuda, 3> for FlashAttnNoBiasBwd {
    type State = FlashAttnNoBiasState;

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let st = ops.state;
        let d_out = grads.consume::<Cuda>(&ops.node);
        let [parent_q, parent_k, parent_v] = ops.parents;
        let need_dq = parent_q.is_some();
        let need_dk = parent_k.is_some();
        let need_dv = parent_v.is_some();
        if !need_dq && !need_dk && !need_dv {
            return;
        }
        let (dq, dk, dv, _) = cuda_flash_attn_bwd(
            st.q,
            st.k,
            st.v,
            None,
            st.pad_penalty,
            st.out,
            st.lse,
            d_out,
            st.scale,
            st.n_heads,
            st.bnhd_layout,
            need_dq,
            need_dk,
            need_dv,
            false,
        );
        if let (Some(n), Some(g)) = (parent_q, dq) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_k, dk) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_v, dv) {
            grads.register::<Cuda>(n.id, g);
        }
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn dispatch_flash_pair_attn<B: Backend>(
    q: Tensor<B, 3>,
    k: Tensor<B, 3>,
    v: Tensor<B, 3>,
    pair_bias: Option<Tensor<B, 3>>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    n_heads: usize,
    bnhd_layout: bool,
) -> Result<
    Tensor<B, 3>,
    (
        Tensor<B, 3>,
        Tensor<B, 3>,
        Tensor<B, 3>,
        Option<Tensor<B, 3>>,
        Tensor<B, 2>,
    ),
> {
    if !flash_attn_enabled() {
        return Err((q, k, v, pair_bias, pad_penalty));
    }
    let [dim0, n, dim2] = q.dims();
    let (batch, head_dim) = if bnhd_layout {
        (dim0, dim2 / n_heads.max(1))
    } else {
        (dim0 / n_heads.max(1), dim2)
    };
    let valid_shape = head_dim == 32
        && (1..=64).contains(&n)
        && (1..=65_535).contains(&batch)
        && (1..=65_535).contains(&n_heads)
        && (!bnhd_layout || dim2 == n_heads * 32)
        && (bnhd_layout || dim0 == batch * n_heads);
    if !valid_shape {
        return Err((q, k, v, pair_bias, pad_penalty));
    }

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let q_c: Tensor<AdCuda, 3> = try_cast(q).ok().unwrap();
        let k_c: Tensor<AdCuda, 3> = try_cast(k).ok().unwrap();
        let v_c: Tensor<AdCuda, 3> = try_cast(v).ok().unwrap();
        let pad_c: Tensor<AdCuda, 2> = try_cast(pad_penalty).ok().unwrap();
        let pb_c: Option<Tensor<AdCuda, 3>> = pair_bias.map(|b| try_cast(b).ok().unwrap());

        let q_ad = q_c.into_primitive().tensor();
        let k_ad = k_c.into_primitive().tensor();
        let v_ad = v_c.into_primitive().tensor();
        let pad_prim = pad_c.into_primitive().tensor().primitive;

        let out_ad = if let Some(pb_t) = pb_c {
            let pb_ad = pb_t.into_primitive().tensor();
            match FlashAttnBiasBwd
                .prepare::<NoCheckpointing>([
                    q_ad.node.clone(),
                    k_ad.node.clone(),
                    v_ad.node.clone(),
                    pb_ad.node.clone(),
                ])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => {
                    let q_p = q_ad.primitive;
                    let k_p = k_ad.primitive;
                    let v_p = v_ad.primitive;
                    let pb_p = pb_ad.primitive;
                    let (out, lse) = cuda_flash_attn_fwd(
                        q_p.clone(),
                        k_p.clone(),
                        v_p.clone(),
                        Some(pb_p.clone()),
                        pad_prim.clone(),
                        scale,
                        n_heads,
                        bnhd_layout,
                        true,
                    );
                    let state = FlashAttnBiasState {
                        q: q_p,
                        k: k_p,
                        v: v_p,
                        pair_bias: pb_p,
                        pad_penalty: pad_prim,
                        out: out.clone(),
                        lse: lse.unwrap(),
                        scale,
                        n_heads,
                        bnhd_layout,
                    };
                    prep.finish(state, out)
                }
                OpsKind::UnTracked(prep) => {
                    let (out, _) = cuda_flash_attn_fwd(
                        q_ad.primitive,
                        k_ad.primitive,
                        v_ad.primitive,
                        Some(pb_ad.primitive),
                        pad_prim,
                        scale,
                        n_heads,
                        bnhd_layout,
                        false,
                    );
                    prep.finish(out)
                }
            }
        } else {
            match FlashAttnNoBiasBwd
                .prepare::<NoCheckpointing>([
                    q_ad.node.clone(),
                    k_ad.node.clone(),
                    v_ad.node.clone(),
                ])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => {
                    let q_p = q_ad.primitive;
                    let k_p = k_ad.primitive;
                    let v_p = v_ad.primitive;
                    let (out, lse) = cuda_flash_attn_fwd(
                        q_p.clone(),
                        k_p.clone(),
                        v_p.clone(),
                        None,
                        pad_prim.clone(),
                        scale,
                        n_heads,
                        bnhd_layout,
                        true,
                    );
                    let state = FlashAttnNoBiasState {
                        q: q_p,
                        k: k_p,
                        v: v_p,
                        pad_penalty: pad_prim,
                        out: out.clone(),
                        lse: lse.unwrap(),
                        scale,
                        n_heads,
                        bnhd_layout,
                    };
                    prep.finish(state, out)
                }
                OpsKind::UnTracked(prep) => {
                    let (out, _) = cuda_flash_attn_fwd(
                        q_ad.primitive,
                        k_ad.primitive,
                        v_ad.primitive,
                        None,
                        pad_prim,
                        scale,
                        n_heads,
                        bnhd_layout,
                        false,
                    );
                    prep.finish(out)
                }
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let q_c: Tensor<Cuda, 3> = try_cast(q).ok().unwrap();
        let k_c: Tensor<Cuda, 3> = try_cast(k).ok().unwrap();
        let v_c: Tensor<Cuda, 3> = try_cast(v).ok().unwrap();
        let pad_c: Tensor<Cuda, 2> = try_cast(pad_penalty).ok().unwrap();
        let pb_c: Option<Tensor<Cuda, 3>> = pair_bias.map(|b| try_cast(b).ok().unwrap());
        let (out, _) = cuda_flash_attn_fwd(
            q_c.into_primitive().tensor(),
            k_c.into_primitive().tensor(),
            v_c.into_primitive().tensor(),
            pb_c.map(|b| b.into_primitive().tensor()),
            pad_c.into_primitive().tensor(),
            scale,
            n_heads,
            bnhd_layout,
            false,
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err((q, k, v, pair_bias, pad_penalty))
    }
}

/// Wave 24 fused FlashAttention-with-PairBias for `[B*H, N, 32]` layout (`N <= 64, hd == 32`).
#[inline]
#[allow(dead_code, clippy::type_complexity)]
pub(crate) fn try_fused_flash_pair_attn<B: Backend>(
    q: Tensor<B, 3>,
    k: Tensor<B, 3>,
    v: Tensor<B, 3>,
    pair_bias: Option<Tensor<B, 3>>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    n_heads: usize,
) -> Result<
    Tensor<B, 3>,
    (
        Tensor<B, 3>,
        Tensor<B, 3>,
        Tensor<B, 3>,
        Option<Tensor<B, 3>>,
        Tensor<B, 2>,
    ),
> {
    dispatch_flash_pair_attn(q, k, v, pair_bias, pad_penalty, scale, n_heads, false)
}

/// Wave 24 zero-transpose fused FlashAttention-with-PairBias directly on `[B, N, H*32]`
/// (`N <= 64, hd == 32`), eliminating Q/K/V/O `swap_dims` materializations in both fwd & bwd.
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_fused_flash_pair_attn_bnhd<B: Backend>(
    q: Tensor<B, 3>,
    k: Tensor<B, 3>,
    v: Tensor<B, 3>,
    pair_bias: Option<Tensor<B, 3>>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    n_heads: usize,
) -> Result<
    Tensor<B, 3>,
    (
        Tensor<B, 3>,
        Tensor<B, 3>,
        Tensor<B, 3>,
        Option<Tensor<B, 3>>,
        Tensor<B, 2>,
    ),
> {
    dispatch_flash_pair_attn(q, k, v, pair_bias, pad_penalty, scale, n_heads, true)
}

// ============================================================================
// Kernel #5 (Wave 28): Fused In-Kernel PairBias (Static + Smolgen, Tactical
// 30-bit Packed LUT + Generic Direct Bucket) + FP32/BF16 I/O FlashAttention
// (`N <= 64, head_dim == 32, pb <= 64`, zero `[B, N², 32]` indicator, zero
// `[B, H, N, N]` pair_bias/dBias, <= 48.0 KB static SMEM, 0 atomics)
// ============================================================================

/// Builds the constant `[2304]` 30-bit packed tactical LUT (`9.2 KiB`, 100% L1-resident):
/// `b0` (0..4), `b1` (5..9), `b2` (10..14), `b3` (15..19), `b4` (20..24),
/// `b5` (25..29), `has_b5` (bit 30). Bit 31 is always 0.
pub(crate) fn build_packed_tactical_lut_u32() -> Vec<u32> {
    let mut lut = Vec::with_capacity(PairBiasSpec::JOINT_COUNT);
    for code in 0..PairBiasSpec::JOINT_COUNT {
        let ([b0, b1, b2, b3, b4], b5) = PairBiasSpec::bucket_indices(code as u32);
        let packed = (b0 as u32)
            | ((b1 as u32) << 5)
            | ((b2 as u32) << 10)
            | ((b3 as u32) << 15)
            | ((b4 as u32) << 20)
            | ((b5.unwrap_or(0) as u32) << 25)
            | (u32::from(b5.is_some()) << 30);
        lut.push(packed);
    }
    lut
}

fn get_or_init_packed_tactical_lut(
    client: &ComputeClient<CudaRuntime>,
    device: &CudaDevice,
) -> CubeTensor<CudaRuntime> {
    static CACHE: OnceLock<Mutex<HashMap<usize, CubeTensor<CudaRuntime>>>> = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = guard.get(&device.index) {
        return t.clone();
    }
    let lut = build_packed_tactical_lut_u32();
    let handle = client.create_from_slice(u32::as_bytes(&lut));
    let tensor = CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        Shape::from([PairBiasSpec::JOINT_COUNT]),
        handle,
        DType::U32,
    );
    guard.insert(device.index, tensor.clone());
    tensor
}

fn get_or_init_dummy_scalar(
    client: &ComputeClient<CudaRuntime>,
    device: &CudaDevice,
    dtype: DType,
) -> CubeTensor<CudaRuntime> {
    type DummyCache = OnceLock<Mutex<HashMap<(usize, DType), CubeTensor<CudaRuntime>>>>;
    static CACHE: DummyCache = OnceLock::new();
    let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let key = (device.index, dtype);
    if let Some(t) = guard.get(&key) {
        return t.clone();
    }
    let tensor = empty_device_contiguous_dtype(
        client.clone(),
        device.clone(),
        Shape::from([2]),
        dtype,
    );
    guard.insert(key, tensor.clone());
    tensor
}

#[cube]
fn clamp_pair_code(code_i32: i32, max_code_i32: i32) -> u32 {
    let mut c = code_i32;
    if c < 0i32 {
        c = 0i32;
    }
    if c > max_code_i32 {
        c = max_code_i32;
    }
    c as u32
}

#[cube]
fn eval_pair_bias_smem(
    code_i32: i32,
    max_code_i32: i32,
    packed_lut: &Array<u32>,
    s_weff: &SharedMemory<f32>,
    #[comptime] is_tactical: bool,
) -> f32 {
    let c = clamp_pair_code(code_i32, max_code_i32);
    if comptime!(is_tactical) {
        let p = packed_lut[c as usize];
        let mut pb = s_weff[(p & 31u32) as usize]
            + s_weff[((p >> 5u32) & 31u32) as usize]
            + s_weff[((p >> 10u32) & 31u32) as usize]
            + s_weff[((p >> 15u32) & 31u32) as usize]
            + s_weff[((p >> 20u32) & 31u32) as usize];
        if (p >> 30u32) != 0u32 {
            pb += s_weff[((p >> 25u32) & 31u32) as usize];
        }
        pb
    } else {
        s_weff[c as usize]
    }
}

/// Convergent warp-shuffle PairBias evaluation (0 SMEM bytes!). Must be called by all 32 lanes.
#[cube]
#[allow(clippy::too_many_arguments)]
fn eval_pair_bias_shfl(
    active: bool,
    code_idx: usize,
    max_code_i32: i32,
    pair_codes: &Array<i32>,
    packed_lut: &Array<u32>,
    r_weff0: f32,
    r_weff1: f32,
    #[comptime] is_tactical: bool,
    #[comptime] pb_gt_32: bool,
) -> f32 {
    let mut c = 0u32;
    if active {
        c = clamp_pair_code(pair_codes[code_idx], max_code_i32);
    }
    if comptime!(is_tactical) {
        let mut p = 0u32;
        if active {
            p = packed_lut[c as usize];
        }
        let w0 = plane_shuffle(r_weff0, p & 31u32);
        let w1 = plane_shuffle(r_weff0, (p >> 5u32) & 31u32);
        let w2 = plane_shuffle(r_weff0, (p >> 10u32) & 31u32);
        let w3 = plane_shuffle(r_weff0, (p >> 15u32) & 31u32);
        let w4 = plane_shuffle(r_weff0, (p >> 20u32) & 31u32);
        let w5 = plane_shuffle(r_weff0, (p >> 25u32) & 31u32);
        let mut pb = w0 + w1 + w2 + w3 + w4;
        if (p >> 30u32) != 0u32 {
            pb += w5;
        }
        pb
    } else if comptime!(pb_gt_32) {
        let v0 = plane_shuffle(r_weff0, c & 31u32);
        let v1 = plane_shuffle(r_weff1, c & 31u32);
        if c < 32u32 { v0 } else { v1 }
    } else {
        plane_shuffle(r_weff0, c)
    }
}

/// Race-free conflict-free per-thread SMEM histogram accumulation for Phase 3 `d_weff`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn accum_pair_bucket(
    hist: &mut SharedMemory<f32>,
    slot_stride: u32,
    local_tid: u32,
    code_i32: i32,
    max_code_i32: i32,
    ds_val: f32,
    packed_lut: &Array<u32>,
    #[comptime] is_tactical: bool,
) {
    let c = clamp_pair_code(code_i32, max_code_i32);
    if comptime!(is_tactical) {
        let p = packed_lut[c as usize];
        let i0 = ((p & 31u32) * slot_stride + local_tid) as usize;
        hist[i0] += ds_val;
        let i1 = (((p >> 5u32) & 31u32) * slot_stride + local_tid) as usize;
        hist[i1] += ds_val;
        let i2 = (((p >> 10u32) & 31u32) * slot_stride + local_tid) as usize;
        hist[i2] += ds_val;
        let i3 = (((p >> 15u32) & 31u32) * slot_stride + local_tid) as usize;
        hist[i3] += ds_val;
        let i4 = (((p >> 20u32) & 31u32) * slot_stride + local_tid) as usize;
        hist[i4] += ds_val;
        if (p >> 30u32) != 0u32 {
            let i5 = (((p >> 25u32) & 31u32) * slot_stride + local_tid) as usize;
            hist[i5] += ds_val;
        }
    } else {
        let idx = (c * slot_stride + local_tid) as usize;
        hist[idx] += ds_val;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn flash_fused_pair_attn_fwd_kernel<F: Float, W: Float>(
    q: &Array<F>,
    k: &Array<F>,
    v: &Array<F>,
    pair_codes: &Array<i32>,
    w_eff: &Array<W>,
    packed_lut: &Array<u32>,
    pad_penalty: &Array<W>,
    out: &mut Array<F>,
    lse_out: &mut Array<f32>,
    scale: f32,
    n_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    #[comptime] is_tactical: bool,
    #[comptime] weff_per_batch: bool,
    #[comptime] save_lse: bool,
    #[comptime] n_tile: u32,
    #[comptime] bnhd_layout: bool,
    #[comptime] packed_qkv: bool,
    #[define(F)] _qkv_dtype: StorageType,
    #[define(W)] _aux_dtype: StorageType,
) {
    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    let mut s_k = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        512usize
    } else if n_tile == 1 {
        1024usize
    } else {
        2048usize
    }));
    let mut s_v = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        512usize
    } else if n_tile == 1 {
        1024usize
    } else {
        2048usize
    }));
    let mut s_p = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        256usize
    } else if n_tile == 1 {
        512usize
    } else {
        1024usize
    }));
    // 128 B (tactical) or 256 B (generic pb<=64); 0 bank conflicts for pb<=32 (unique banks 0..31).
    let mut s_weff = SharedMemory::<f32>::new(comptime!(if is_tactical {
        32usize
    } else {
        64usize
    }));

    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let d_model = n_heads * 32usize;
    let out_row_stride = if comptime!(bnhd_layout) {
        d_model
    } else {
        usize::new(32i64)
    };
    let out_base = if comptime!(bnhd_layout) {
        (batch_idx as usize) * n * out_row_stride + (head_idx as usize) * 32usize
    } else {
        (bh_idx as usize) * n * 32usize
    };
    let qkv_row_stride = if comptime!(packed_qkv) {
        d_model * 3usize
    } else {
        out_row_stride
    };
    let q_base = if comptime!(packed_qkv) {
        (batch_idx as usize) * n * qkv_row_stride + (head_idx as usize) * 32usize
    } else {
        out_base
    };
    let k_base = if comptime!(packed_qkv) {
        q_base + d_model
    } else {
        q_base
    };
    let v_base = if comptime!(packed_qkv) {
        q_base + d_model * 2usize
    } else {
        q_base
    };
    let code_base = (batch_idx as usize) * n * n;
    let weff_base = if comptime!(weff_per_batch) {
        (bh_idx as usize) * pb
    } else {
        (head_idx as usize) * pb
    };
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * n * 2usize;
    let max_code_i32 = if comptime!(is_tactical) {
        i32::new(2303i64)
    } else {
        (pb_u32 - 1u32) as i32
    };

    let zero = f32::new(0.0_f32);
    let neg_inf = f32::new(-3.4028234e38_f32);

    // Step 1: Cooperative coalesced load of K, V (XOR-swizzled) & s_weff before single sync_cube.
    if comptime!(n_tile == 0) {
        #[unroll]
        for step in 0u32..2u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
            if r < n_u32 {
                let r_off = (r as usize) * qkv_row_stride + (lane as usize);
                s_k[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[k_base + r_off]
                } else {
                    k[k_base + r_off]
                });
                s_v[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[v_base + r_off]
                } else {
                    v[v_base + r_off]
                });
            } else {
                s_k[sm_idx] = zero;
                s_v[sm_idx] = zero;
            }
        }
    } else if comptime!(n_tile == 1) {
        #[unroll]
        for step in 0u32..4u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
            if r < n_u32 {
                let r_off = (r as usize) * qkv_row_stride + (lane as usize);
                s_k[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[k_base + r_off]
                } else {
                    k[k_base + r_off]
                });
                s_v[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[v_base + r_off]
                } else {
                    v[v_base + r_off]
                });
            } else {
                s_k[sm_idx] = zero;
                s_v[sm_idx] = zero;
            }
        }
    } else {
        #[unroll]
        for step in 0u32..8u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ (r & 31u32))) as usize;
            if r < n_u32 {
                let r_off = (r as usize) * qkv_row_stride + (lane as usize);
                s_k[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[k_base + r_off]
                } else {
                    k[k_base + r_off]
                });
                s_v[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[v_base + r_off]
                } else {
                    v[v_base + r_off]
                });
            } else {
                s_k[sm_idx] = zero;
                s_v[sm_idx] = zero;
            }
        }
    }

    if warp_id == 0u32 {
        if lane < pb_u32 {
            s_weff[lane as usize] = f32::cast_from(w_eff[weff_base + (lane as usize)]);
        }
        if comptime!(!is_tactical) {
            let l1 = lane + 32u32;
            if l1 < pb_u32 {
                s_weff[l1 as usize] = f32::cast_from(w_eff[weff_base + (l1 as usize)]);
            }
        }
    }

    let b0 = lane < n_u32;
    let mut pad0 = zero;
    if b0 {
        pad0 = f32::cast_from(pad_penalty[pad_base + (lane as usize)]);
    }
    let c1 = lane + 32u32;
    let b1 = comptime!(n_tile == 2) && (c1 < n_u32);
    let mut pad1 = zero;
    if b1 {
        pad1 = f32::cast_from(pad_penalty[pad_base + (c1 as usize)]);
    }

    sync_cube();

    let tile_n = comptime!(if n_tile == 0 {
        16u32
    } else if n_tile == 1 {
        32u32
    } else {
        64u32
    });
    let sp_row0 = (warp_id * 2u32) * tile_n;
    let sp_row1 = sp_row0 + tile_n;
    let k_lane = if comptime!(n_tile == 0) {
        lane & 15u32
    } else {
        lane
    };
    let k_row0 = k_lane << 5u32;
    let k_row1 = (lane + 32u32) << 5u32;

    let mut i0 = warp_id;
    while i0 < n_u32 {
        let i1 = i0 + 8u32;
        let has_i1 = i1 < n_u32;

        let row_q0 = q_base + (i0 as usize) * qkv_row_stride + (lane as usize);
        let q0_d = f32::cast_from(q[row_q0]) * scale;
        let row_q1 = q_base + (i1 as usize) * qkv_row_stride + (lane as usize);
        let mut q1_d = zero;
        if has_i1 {
            q1_d = f32::cast_from(q[row_q1]) * scale;
        }

        // Step 2: 2-row Q @ K^T (2x s_k reuse).
        let mut acc0_0 = zero;
        let mut acc1_0 = zero;
        let mut acc0_1 = zero;
        let mut acc1_1 = zero;
        #[unroll]
        for d in 0u32..32u32 {
            let q0_val = plane_broadcast(q0_d, d);
            let q1_val = plane_broadcast(q1_d, d);
            let c_swiz = d ^ k_lane;
            let k0 = s_k[(k_row0 | c_swiz) as usize];
            acc0_0 += q0_val * k0;
            acc1_0 += q1_val * k0;
            if comptime!(n_tile == 2) {
                let k1 = s_k[(k_row1 | c_swiz) as usize];
                acc0_1 += q0_val * k1;
                acc1_1 += q1_val * k1;
            }
        }

        // Step 3: In-kernel PairBias decode + pad_penalty + softmax -> linear s_p.
        let code_row0 = code_base + (i0 as usize) * n;
        let mut s0_0 = neg_inf;
        if b0 {
            let pb0 = eval_pair_bias_smem(
                pair_codes[code_row0 + (lane as usize)],
                max_code_i32,
                packed_lut,
                &s_weff,
                is_tactical,
            );
            s0_0 = acc0_0 + pad0 + pb0;
        }
        if comptime!(n_tile < 2) {
            let m0 = plane_max(s0_0);
            let mut e0 = zero;
            if b0 {
                e0 = (s0_0 - m0).exp();
            }
            let l0 = plane_sum(e0);
            let inv_l0 = if l0 > zero {
                f32::new(1.0_f32) / l0
            } else {
                zero
            };
            let p0_0 = e0 * inv_l0;
            if comptime!(save_lse) {
                if lane == 0u32 {
                    let lse_idx = lse_base + (i0 as usize) * 2usize;
                    lse_out[lse_idx] = m0;
                    lse_out[lse_idx + 1usize] = inv_l0;
                }
            }
            if comptime!(n_tile == 0) {
                if lane < 16u32 {
                    s_p[(sp_row0 + lane) as usize] = p0_0;
                }
            } else {
                s_p[(sp_row0 + lane) as usize] = p0_0;
            }
        } else {
            let mut s0_1 = neg_inf;
            if b1 {
                let pb1 = eval_pair_bias_smem(
                    pair_codes[code_row0 + (c1 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                s0_1 = acc0_1 + pad1 + pb1;
            }
            let m0 = plane_max(s0_0.max(s0_1));
            let mut e0 = zero;
            if b0 {
                e0 = (s0_0 - m0).exp();
            }
            let mut e1 = zero;
            if b1 {
                e1 = (s0_1 - m0).exp();
            }
            let l0 = plane_sum(e0 + e1);
            let inv_l0 = if l0 > zero {
                f32::new(1.0_f32) / l0
            } else {
                zero
            };
            if comptime!(save_lse) {
                if lane == 0u32 {
                    let lse_idx = lse_base + (i0 as usize) * 2usize;
                    lse_out[lse_idx] = m0;
                    lse_out[lse_idx + 1usize] = inv_l0;
                }
            }
            s_p[(sp_row0 + lane) as usize] = e0 * inv_l0;
            s_p[(sp_row0 + c1) as usize] = e1 * inv_l0;
        }

        if has_i1 {
            let code_row1 = code_base + (i1 as usize) * n;
            let mut s1_0 = neg_inf;
            if b0 {
                let pb0 = eval_pair_bias_smem(
                    pair_codes[code_row1 + (lane as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                s1_0 = acc1_0 + pad0 + pb0;
            }
            if comptime!(n_tile < 2) {
                let m1 = plane_max(s1_0);
                let mut e0 = zero;
                if b0 {
                    e0 = (s1_0 - m1).exp();
                }
                let l1 = plane_sum(e0);
                let inv_l1 = if l1 > zero {
                    f32::new(1.0_f32) / l1
                } else {
                    zero
                };
                let p1_0 = e0 * inv_l1;
                if comptime!(save_lse) {
                    if lane == 0u32 {
                        let lse_idx = lse_base + (i1 as usize) * 2usize;
                        lse_out[lse_idx] = m1;
                        lse_out[lse_idx + 1usize] = inv_l1;
                    }
                }
                if comptime!(n_tile == 0) {
                    if lane < 16u32 {
                        s_p[(sp_row1 + lane) as usize] = p1_0;
                    }
                } else {
                    s_p[(sp_row1 + lane) as usize] = p1_0;
                }
            } else {
                let mut s1_1 = neg_inf;
                if b1 {
                    let pb1 = eval_pair_bias_smem(
                        pair_codes[code_row1 + (c1 as usize)],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    s1_1 = acc1_1 + pad1 + pb1;
                }
                let m1 = plane_max(s1_0.max(s1_1));
                let mut e0 = zero;
                if b0 {
                    e0 = (s1_0 - m1).exp();
                }
                let mut e1 = zero;
                if b1 {
                    e1 = (s1_1 - m1).exp();
                }
                let l1 = plane_sum(e0 + e1);
                let inv_l1 = if l1 > zero {
                    f32::new(1.0_f32) / l1
                } else {
                    zero
                };
                if comptime!(save_lse) {
                    if lane == 0u32 {
                        let lse_idx = lse_base + (i1 as usize) * 2usize;
                        lse_out[lse_idx] = m1;
                        lse_out[lse_idx + 1usize] = inv_l1;
                    }
                }
                s_p[(sp_row1 + lane) as usize] = e0 * inv_l1;
                s_p[(sp_row1 + c1) as usize] = e1 * inv_l1;
            }
        }

        sync_plane();

        // Step 4: 2-row P @ V via 4x-unrolled LDS broadcast.
        let mut o0_d = zero;
        let mut o1_d = zero;
        let mut j = 0u32;
        while j + 4u32 <= n_u32 {
            #[unroll]
            for u in 0u32..4u32 {
                let ju = j + u;
                let v_jd = s_v[((ju << 5u32) | (lane ^ (ju & 31u32))) as usize];
                o0_d += s_p[(sp_row0 + ju) as usize] * v_jd;
                if has_i1 {
                    o1_d += s_p[(sp_row1 + ju) as usize] * v_jd;
                }
            }
            j += 4u32;
        }
        while j < n_u32 {
            let v_jd = s_v[((j << 5u32) | (lane ^ (j & 31u32))) as usize];
            o0_d += s_p[(sp_row0 + j) as usize] * v_jd;
            if has_i1 {
                o1_d += s_p[(sp_row1 + j) as usize] * v_jd;
            }
            j += 1u32;
        }

        let row_o0 = out_base + (i0 as usize) * out_row_stride + (lane as usize);
        out[row_o0] = F::cast_from(o0_d);
        if has_i1 {
            let row_o1 = out_base + (i1 as usize) * out_row_stride + (lane as usize);
            out[row_o1] = F::cast_from(o1_d);
        }

        i0 += 16u32;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn flash_fused_pair_attn_bwd_kernel<F: Float, W: Float>(
    q: &Array<F>,
    k: &Array<F>,
    v: &Array<F>,
    pair_codes: &Array<i32>,
    w_eff: &Array<W>,
    packed_lut: &Array<u32>,
    pad_penalty: &Array<W>,
    out: &Array<F>,
    lse: &Array<f32>,
    d_out: &Array<F>,
    d_q: &mut Array<F>,
    d_k: &mut Array<F>,
    d_v: &mut Array<F>,
    d_weff: &mut Array<W>,
    scale: f32,
    n_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    write_qkv_mask: u32,
    #[comptime] is_tactical: bool,
    #[comptime] pb_gt_32: bool,
    #[comptime] weff_per_batch: bool,
    #[comptime] write_dweff: bool,
    #[comptime] n_tile: u32,
    #[comptime] bnhd_layout: bool,
    #[comptime] packed_qkv: bool,
    #[define(F)] _qkv_dtype: StorageType,
    #[define(W)] _aux_dtype: StorageType,
) {
    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    // SMEM strictly <= 48.0 KB (49,152 B):
    //   n_tile=0, pb<=32: 10 KB; n_tile=1, pb<=32: 16 KB; n_tile=2: 48.0 KB exact.
    //   Phase 3 reuses dead s_a & s_b for bank-conflict-free per-thread histograms (0 atomics).
    let mut s_a = SharedMemory::<f32>::new(comptime!(if n_tile == 2 || pb_gt_32 {
        2048usize
    } else {
        1024usize
    }));
    let mut s_b = SharedMemory::<f32>::new(comptime!(if n_tile == 2 || pb_gt_32 {
        2048usize
    } else {
        1024usize
    }));
    let mut s_p = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        256usize
    } else if n_tile == 1 {
        1024usize
    } else {
        4096usize
    }));
    let mut s_ds = SharedMemory::<f32>::new(comptime!(if n_tile == 0 {
        256usize
    } else if n_tile == 1 {
        1024usize
    } else {
        4096usize
    }));

    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let d_model = n_heads * 32usize;
    let out_row_stride = if comptime!(bnhd_layout) {
        d_model
    } else {
        usize::new(32i64)
    };
    let out_base = if comptime!(bnhd_layout) {
        (batch_idx as usize) * n * out_row_stride + (head_idx as usize) * 32usize
    } else {
        (bh_idx as usize) * n * 32usize
    };
    let qkv_row_stride = if comptime!(packed_qkv) {
        d_model * 3usize
    } else {
        out_row_stride
    };
    let q_base = if comptime!(packed_qkv) {
        (batch_idx as usize) * n * qkv_row_stride + (head_idx as usize) * 32usize
    } else {
        out_base
    };
    let k_base = if comptime!(packed_qkv) {
        q_base + d_model
    } else {
        q_base
    };
    let v_base = if comptime!(packed_qkv) {
        q_base + d_model * 2usize
    } else {
        q_base
    };
    let code_base = (batch_idx as usize) * n * n;
    let weff_base = if comptime!(weff_per_batch) {
        (bh_idx as usize) * pb
    } else {
        (head_idx as usize) * pb
    };
    let dweff_base = (bh_idx as usize) * pb;
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * n * 2usize;
    let max_code_i32 = if comptime!(is_tactical) {
        i32::new(2303i64)
    } else {
        (pb_u32 - 1u32) as i32
    };

    let zero = f32::new(0.0_f32);

    // Preload w_eff into warp registers (0 SMEM bytes!).
    let mut r_weff0 = zero;
    if lane < pb_u32 {
        r_weff0 = f32::cast_from(w_eff[weff_base + (lane as usize)]);
    }
    let mut r_weff1 = zero;
    if comptime!(!is_tactical && pb_gt_32) {
        let l1 = lane + 32u32;
        if l1 < pb_u32 {
            r_weff1 = f32::cast_from(w_eff[weff_base + (l1 as usize)]);
        }
    }

    // Phase 1 load: K -> s_a, V -> s_b (XOR-swizzled, 8 warps).
    if comptime!(n_tile == 0) {
        #[unroll]
        for step in 0u32..2u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
            if r < n_u32 {
                let r_off = (r as usize) * qkv_row_stride + (lane as usize);
                s_a[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[k_base + r_off]
                } else {
                    k[k_base + r_off]
                });
                s_b[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[v_base + r_off]
                } else {
                    v[v_base + r_off]
                });
            } else {
                s_a[sm_idx] = zero;
                s_b[sm_idx] = zero;
            }
        }
    } else if comptime!(n_tile == 1) {
        #[unroll]
        for step in 0u32..4u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
            if r < n_u32 {
                let r_off = (r as usize) * qkv_row_stride + (lane as usize);
                s_a[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[k_base + r_off]
                } else {
                    k[k_base + r_off]
                });
                s_b[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[v_base + r_off]
                } else {
                    v[v_base + r_off]
                });
            } else {
                s_a[sm_idx] = zero;
                s_b[sm_idx] = zero;
            }
        }
    } else {
        #[unroll]
        for step in 0u32..8u32 {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ (r & 31u32))) as usize;
            if r < n_u32 {
                let r_off = (r as usize) * qkv_row_stride + (lane as usize);
                s_a[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[k_base + r_off]
                } else {
                    k[k_base + r_off]
                });
                s_b[sm_idx] = f32::cast_from(if comptime!(packed_qkv) {
                    q[v_base + r_off]
                } else {
                    v[v_base + r_off]
                });
            } else {
                s_a[sm_idx] = zero;
                s_b[sm_idx] = zero;
            }
        }
    }

    let b0 = lane < n_u32;
    let mut pad0 = zero;
    if b0 {
        pad0 = f32::cast_from(pad_penalty[pad_base + (lane as usize)]);
    }
    let c1 = lane + 32u32;
    let b1 = comptime!(n_tile == 2) && (c1 < n_u32);
    let mut pad1 = zero;
    if b1 {
        pad1 = f32::cast_from(pad_penalty[pad_base + (c1 as usize)]);
    }

    sync_cube();

    let tile_shift = comptime!(if n_tile == 0 {
        4u32
    } else if n_tile == 1 {
        5u32
    } else {
        6u32
    });
    let tile_stride = comptime!(if n_tile == 0 {
        16u32
    } else if n_tile == 1 {
        32u32
    } else {
        64u32
    });
    let write_dq = (write_qkv_mask & 1u32) != 0u32;
    let kv_lane = if comptime!(n_tile == 0) {
        lane & 15u32
    } else {
        lane
    };
    let kv_row0 = kv_lane << 5u32;
    let kv_row1 = (lane + 32u32) << 5u32;

    // Phase 1: recompute P & dS in SMEM (0 global dBias) + write dQ.
    let mut i = warp_id;
    while i < n_u32 {
        let row_q = q_base + (i as usize) * qkv_row_stride + (lane as usize);
        let row_o = out_base + (i as usize) * out_row_stride + (lane as usize);
        let q_d = f32::cast_from(q[row_q]) * scale;
        let o_d = f32::cast_from(out[row_o]);
        let do_d = f32::cast_from(d_out[row_o]);
        let d_i = plane_sum(o_d * do_d);
        let lse_idx = lse_base + (i as usize) * 2usize;
        let m_i = lse[lse_idx];
        let inv_l_i = lse[lse_idx + 1usize];

        let mut s0 = zero;
        let mut dp0 = zero;
        let mut s1 = zero;
        let mut dp1 = zero;
        #[unroll]
        for d in 0u32..32u32 {
            let q_val = plane_broadcast(q_d, d);
            let do_val = plane_broadcast(do_d, d);
            let c_swiz = d ^ kv_lane;
            let idx0 = (kv_row0 | c_swiz) as usize;
            s0 += q_val * s_a[idx0];
            dp0 += do_val * s_b[idx0];
            if comptime!(n_tile == 2) {
                let idx1 = (kv_row1 | c_swiz) as usize;
                s1 += q_val * s_a[idx1];
                dp1 += do_val * s_b[idx1];
            }
        }

        let code_row = code_base + (i as usize) * n;
        let mat_row = i << tile_shift;
        let pb0 = eval_pair_bias_shfl(
            b0,
            code_row + (lane as usize),
            max_code_i32,
            pair_codes,
            packed_lut,
            r_weff0,
            r_weff1,
            is_tactical,
            pb_gt_32,
        );
        let mut p0 = zero;
        let mut ds0 = zero;
        if b0 {
            let sc = s0 + pad0 + pb0;
            p0 = (sc - m_i).exp() * inv_l_i;
            ds0 = p0 * (dp0 - d_i);
        }
        if comptime!(n_tile == 0) {
            if lane < 16u32 {
                let sm = (mat_row + lane) as usize;
                s_p[sm] = p0;
                s_ds[sm] = ds0;
            }
        } else {
            let sm = (mat_row + lane) as usize;
            s_p[sm] = p0;
            s_ds[sm] = ds0;
        }

        if comptime!(n_tile == 2) {
            let pb1 = eval_pair_bias_shfl(
                b1,
                code_row + (c1 as usize),
                max_code_i32,
                pair_codes,
                packed_lut,
                r_weff0,
                r_weff1,
                is_tactical,
                pb_gt_32,
            );
            let mut p1 = zero;
            let mut ds1 = zero;
            if b1 {
                let sc = s1 + pad1 + pb1;
                p1 = (sc - m_i).exp() * inv_l_i;
                ds1 = p1 * (dp1 - d_i);
            }
            let sm1 = (mat_row + c1) as usize;
            s_p[sm1] = p1;
            s_ds[sm1] = ds1;
        }

        sync_plane();

        if write_dq {
            let mut dq_d = zero;
            let mut j = 0u32;
            while j + 4u32 <= n_u32 {
                #[unroll]
                for u in 0u32..4u32 {
                    let ju = j + u;
                    let ds_ij = s_ds[(mat_row + ju) as usize];
                    let k_jd = s_a[((ju << 5u32) | (lane ^ (ju & 31u32))) as usize];
                    dq_d += ds_ij * k_jd;
                }
                j += 4u32;
            }
            while j < n_u32 {
                let ds_ij = s_ds[(mat_row + j) as usize];
                let k_jd = s_a[((j << 5u32) | (lane ^ (j & 31u32))) as usize];
                dq_d += ds_ij * k_jd;
                j += 1u32;
            }
            d_q[row_q] = F::cast_from(dq_d * scale);
        }

        i += 8u32;
    }

    // Phase 2: overwrite s_a, s_b with Q, dO -> 2-col register-tiled dK, dV.
    let write_dk = (write_qkv_mask & 2u32) != 0u32;
    let write_dv = (write_qkv_mask & 4u32) != 0u32;
    if write_dk || write_dv {
        sync_cube();

        if comptime!(n_tile == 0) {
            #[unroll]
            for step in 0u32..2u32 {
                let r = warp_id + step * 8u32;
                if r < n_u32 {
                    let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
                    let g_q = q_base + (r as usize) * qkv_row_stride + (lane as usize);
                    let g_o = out_base + (r as usize) * out_row_stride + (lane as usize);
                    s_a[sm_idx] = f32::cast_from(q[g_q]);
                    s_b[sm_idx] = f32::cast_from(d_out[g_o]);
                }
            }
        } else if comptime!(n_tile == 1) {
            #[unroll]
            for step in 0u32..4u32 {
                let r = warp_id + step * 8u32;
                if r < n_u32 {
                    let sm_idx = ((r << 5u32) | (lane ^ r)) as usize;
                    let g_q = q_base + (r as usize) * qkv_row_stride + (lane as usize);
                    let g_o = out_base + (r as usize) * out_row_stride + (lane as usize);
                    s_a[sm_idx] = f32::cast_from(q[g_q]);
                    s_b[sm_idx] = f32::cast_from(d_out[g_o]);
                }
            }
        } else {
            #[unroll]
            for step in 0u32..8u32 {
                let r = warp_id + step * 8u32;
                if r < n_u32 {
                    let sm_idx = ((r << 5u32) | (lane ^ (r & 31u32))) as usize;
                    let g_q = q_base + (r as usize) * qkv_row_stride + (lane as usize);
                    let g_o = out_base + (r as usize) * out_row_stride + (lane as usize);
                    s_a[sm_idx] = f32::cast_from(q[g_q]);
                    s_b[sm_idx] = f32::cast_from(d_out[g_o]);
                }
            }
        }

        sync_cube();

        let mut j0 = warp_id;
        while j0 < n_u32 {
            let j1 = j0 + 8u32;
            let has_j1 = j1 < n_u32;
            let mut dk0_d = zero;
            let mut dv0_d = zero;
            let mut dk1_d = zero;
            let mut dv1_d = zero;

            let mut r = 0u32;
            let mut mat_base = 0u32;
            while r + 4u32 <= n_u32 {
                #[unroll]
                for u in 0u32..4u32 {
                    let ru = r + u;
                    let sm_rd = ((ru << 5u32) | (lane ^ (ru & 31u32))) as usize;
                    let q_rd = s_a[sm_rd];
                    let do_rd = s_b[sm_rd];
                    let mb = mat_base + u * tile_stride;
                    let idx0 = (mb + j0) as usize;
                    dk0_d += s_ds[idx0] * q_rd;
                    dv0_d += s_p[idx0] * do_rd;
                    if has_j1 {
                        let idx1 = (mb + j1) as usize;
                        dk1_d += s_ds[idx1] * q_rd;
                        dv1_d += s_p[idx1] * do_rd;
                    }
                }
                r += 4u32;
                mat_base += tile_stride * 4u32;
            }
            while r < n_u32 {
                let sm_rd = ((r << 5u32) | (lane ^ (r & 31u32))) as usize;
                let q_rd = s_a[sm_rd];
                let do_rd = s_b[sm_rd];
                let idx0 = (mat_base + j0) as usize;
                dk0_d += s_ds[idx0] * q_rd;
                dv0_d += s_p[idx0] * do_rd;
                if has_j1 {
                    let idx1 = (mat_base + j1) as usize;
                    dk1_d += s_ds[idx1] * q_rd;
                    dv1_d += s_p[idx1] * do_rd;
                }
                r += 1u32;
                mat_base += tile_stride;
            }

            let col_off0 = (j0 as usize) * qkv_row_stride + (lane as usize);
            if write_dk {
                if comptime!(packed_qkv) {
                    d_q[k_base + col_off0] = F::cast_from(dk0_d * scale);
                } else {
                    d_k[k_base + col_off0] = F::cast_from(dk0_d * scale);
                }
            }
            if write_dv {
                if comptime!(packed_qkv) {
                    d_q[v_base + col_off0] = F::cast_from(dv0_d);
                } else {
                    d_v[v_base + col_off0] = F::cast_from(dv0_d);
                }
            }
            if has_j1 {
                let col_off1 = (j1 as usize) * qkv_row_stride + (lane as usize);
                if write_dk {
                    if comptime!(packed_qkv) {
                        d_q[k_base + col_off1] = F::cast_from(dk1_d * scale);
                    } else {
                        d_k[k_base + col_off1] = F::cast_from(dk1_d * scale);
                    }
                }
                if write_dv {
                    if comptime!(packed_qkv) {
                        d_q[v_base + col_off1] = F::cast_from(dv1_d);
                    } else {
                        d_v[v_base + col_off1] = F::cast_from(dv1_d);
                    }
                }
            }

            j0 += 16u32;
        }
    }

    // Phase 3: Reuse dead s_a & s_b as bank-conflict-free per-thread bucket histograms
    // (`s_ds` is still live in SMEM; 0 atomics, 0 global dBias, 0 extra SMEM bytes!).
    if comptime!(write_dweff) {
        sync_cube();

        let hist_warps = comptime!(if n_tile == 2 && !pb_gt_32 { 4u32 } else { 2u32 });
        let half_warps = comptime!(if n_tile == 2 && !pb_gt_32 { 2u32 } else { 1u32 });
        let slot_stride = comptime!(if n_tile == 2 && !pb_gt_32 { 64u32 } else { 32u32 });
        let pb_slots = comptime!(if pb_gt_32 { 64u32 } else { 32u32 });

        if warp_id < half_warps {
            let local_tid = warp_id * 32u32 + lane;
            let mut bs = 0u32;
            while bs < pb_slots {
                s_a[(bs * slot_stride + local_tid) as usize] = zero;
                bs += 1u32;
            }
            let mut row = warp_id;
            while row < n_u32 {
                let mat_row = row << tile_shift;
                let code_row = code_base + (row as usize) * n;
                if b0 {
                    accum_pair_bucket(
                        &mut s_a,
                        slot_stride,
                        local_tid,
                        pair_codes[code_row + (lane as usize)],
                        max_code_i32,
                        s_ds[(mat_row + lane) as usize],
                        packed_lut,
                        is_tactical,
                    );
                }
                if comptime!(n_tile == 2) {
                    if b1 {
                        accum_pair_bucket(
                            &mut s_a,
                            slot_stride,
                            local_tid,
                            pair_codes[code_row + (c1 as usize)],
                            max_code_i32,
                            s_ds[(mat_row + c1) as usize],
                            packed_lut,
                            is_tactical,
                        );
                    }
                }
                row += hist_warps;
            }
        } else if warp_id < hist_warps {
            let local_tid = (warp_id - half_warps) * 32u32 + lane;
            let mut bs = 0u32;
            while bs < pb_slots {
                s_b[(bs * slot_stride + local_tid) as usize] = zero;
                bs += 1u32;
            }
            let mut row = warp_id;
            while row < n_u32 {
                let mat_row = row << tile_shift;
                let code_row = code_base + (row as usize) * n;
                if b0 {
                    accum_pair_bucket(
                        &mut s_b,
                        slot_stride,
                        local_tid,
                        pair_codes[code_row + (lane as usize)],
                        max_code_i32,
                        s_ds[(mat_row + lane) as usize],
                        packed_lut,
                        is_tactical,
                    );
                }
                if comptime!(n_tile == 2) {
                    if b1 {
                        accum_pair_bucket(
                            &mut s_b,
                            slot_stride,
                            local_tid,
                            pair_codes[code_row + (c1 as usize)],
                            max_code_i32,
                            s_ds[(mat_row + c1) as usize],
                            packed_lut,
                            is_tactical,
                        );
                    }
                }
                row += hist_warps;
            }
        }

        sync_cube();

        // Final warp-level reduction across s_a & s_b -> d_weff[b, h, 0..pb].
        let buckets_per_warp = comptime!(if pb_gt_32 { 8u32 } else { 4u32 });
        let mut k = 0u32;
        while k < buckets_per_warp {
            let b_idx = warp_id * buckets_per_warp + k;
            if b_idx < pb_u32 {
                let base = b_idx * slot_stride;
                let mut acc =
                    s_a[(base + lane) as usize] + s_b[(base + lane) as usize];
                if comptime!(n_tile == 2 && !pb_gt_32) {
                    acc += s_a[(base + lane + 32u32) as usize]
                        + s_b[(base + lane + 32u32) as usize];
                }
                let total = plane_sum(acc);
                if lane == 0u32 {
                    d_weff[dweff_base + (b_idx as usize)] = W::cast_from(total);
                }
            }
            k += 1u32;
        }
    }
}

// ============================================================================
// Wave 34C: Blackwell sm_120 Tensor-Core (`mma.sync.aligned.m16n8k16` BF16->F32
// + `ldmatrix.x4{.trans}`) Fused-PairBias FlashAttention (`F == BF16`,
// `N <= 64, head_dim == 32, pb <= 64`):
//   - Forward: 10.25 KB SMEM at N=64 (vs Wave 28's 20.1 KB); register-resident
//     S -> 2-shuffle FP32 softmax -> BF16 P -> O = P@V with zero SMEM round-trips
//     for Q/S/P/O and 0-way bank conflicts via padded stride=40.
//   - Backward: 32.1 KB SMEM at N=64 (vs Wave 28's 48.0 KB -> 3 CTAs/SM vs 2);
//     all 5 GEMMs (Q@K^T, dO@V^T, dS@K, dS^T@Q, P^T@dO) on Tensor Cores, exact
//     FP32 softmax bwd & zero-atomic Phase-3 d_weff histogram.
// ============================================================================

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

/// Loads a `16 x 16` `bf16` RowMajor tile into `mma.m16n8k16` `A` fragment registers directly
/// from global memory (zero SMEM staging for `Q` / `dO`; out-of-bounds rows zero-padded).
#[cfg(test)]
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_bf16_frag_a(
    src: &Array<bf16>,
    base: usize,
    row_stride: usize,
    r0: u32,
    r1: u32,
    n_u32: u32,
    c0: u32,
    d_off: u32,
) -> Array<Vector<bf16, Const<2>>> {
    let z = Vector::<bf16, Const<2>>::new(bf16::cast_from(f32::new(0.0_f32)));
    let mut v0 = z;
    let mut v1 = z;
    let mut v2 = z;
    let mut v3 = z;
    let c0_u = c0 as usize;
    if r0 < n_u32 {
        let row0 = base + (r0 as usize) * row_stride + (d_off as usize);
        v0[0] = src[row0 + c0_u];
        v0[1] = src[row0 + c0_u + 1usize];
        v2[0] = src[row0 + c0_u + 8usize];
        v2[1] = src[row0 + c0_u + 9usize];
    }
    if r1 < n_u32 {
        let row1 = base + (r1 as usize) * row_stride + (d_off as usize);
        v1[0] = src[row1 + c0_u];
        v1[1] = src[row1 + c0_u + 1usize];
        v3[0] = src[row1 + c0_u + 8usize];
        v3[1] = src[row1 + c0_u + 9usize];
    }
    let mut frag = Array::<Vector<bf16, Const<2>>>::new(4usize);
    frag[0] = v0;
    frag[1] = v1;
    frag[2] = v2;
    frag[3] = v3;
    frag
}

/// Wave 36B: Aligned 32-bit `Vector<bf16, Const<2>>` load of a `16 x 16` `bf16` RowMajor tile
/// into `mma.m16n8k16` `A` fragment registers (4 x 32-bit loads vs 8 x 16-bit scalar loads).
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_bf16x2_frag_a(
    src: &Array<Vector<bf16, Const<2>>>,
    base_v2: usize,
    row_stride_v2: usize,
    r0: u32,
    r1: u32,
    n_u32: u32,
    t: u32,
    d_off_v2: usize,
) -> Array<Vector<bf16, Const<2>>> {
    let z = Vector::<bf16, Const<2>>::new(bf16::cast_from(f32::new(0.0_f32)));
    let mut v0 = z;
    let mut v1 = z;
    let mut v2 = z;
    let mut v3 = z;
    let tu = t as usize;
    if r0 < n_u32 {
        let row0 = base_v2 + (r0 as usize) * row_stride_v2 + d_off_v2;
        v0 = src[row0 + tu];
        v2 = src[row0 + tu + 4usize];
    }
    if r1 < n_u32 {
        let row1 = base_v2 + (r1 as usize) * row_stride_v2 + d_off_v2;
        v1 = src[row1 + tu];
        v3 = src[row1 + tu + 4usize];
    }
    let mut frag = Array::<Vector<bf16, Const<2>>>::new(4usize);
    frag[0] = v0;
    frag[1] = v1;
    frag[2] = v2;
    frag[3] = v3;
    frag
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

#[cfg(test)]
#[cube]
#[allow(clippy::too_many_arguments)]
fn store_bf16_row_4tiles(
    dst: &mut Array<bf16>,
    base: usize,
    row_stride: usize,
    r: u32,
    n_u32: u32,
    c0: u32,
    reg_idx: usize,
    scale: f32,
    t0: &Array<Vector<f32, Const<2>>>,
    t1: &Array<Vector<f32, Const<2>>>,
    t2: &Array<Vector<f32, Const<2>>>,
    t3: &Array<Vector<f32, Const<2>>>,
) {
    if r < n_u32 {
        let row = base + (r as usize) * row_stride;
        let c = c0 as usize;
        let v0 = t0[reg_idx];
        let v1 = t1[reg_idx];
        let v2 = t2[reg_idx];
        let v3 = t3[reg_idx];
        dst[row + c] = bf16::cast_from(v0[0] * scale);
        dst[row + c + 1usize] = bf16::cast_from(v0[1] * scale);
        dst[row + c + 8usize] = bf16::cast_from(v1[0] * scale);
        dst[row + c + 9usize] = bf16::cast_from(v1[1] * scale);
        dst[row + c + 16usize] = bf16::cast_from(v2[0] * scale);
        dst[row + c + 17usize] = bf16::cast_from(v2[1] * scale);
        dst[row + c + 24usize] = bf16::cast_from(v3[0] * scale);
        dst[row + c + 25usize] = bf16::cast_from(v3[1] * scale);
    }
}

/// Wave 36B: Aligned 32-bit `Vector<bf16, Const<2>>` store of 4 MMA output tiles (4 x 32-bit
/// stores vs 8 x 16-bit scalar stores; preserves packed/unpacked row strides & tail row guard).
#[cube]
#[allow(clippy::too_many_arguments)]
fn store_bf16x2_row_4tiles(
    dst: &mut Array<Vector<bf16, Const<2>>>,
    base_v2: usize,
    row_stride_v2: usize,
    r: u32,
    n_u32: u32,
    t: u32,
    reg_idx: usize,
    scale: f32,
    t0: &Array<Vector<f32, Const<2>>>,
    t1: &Array<Vector<f32, Const<2>>>,
    t2: &Array<Vector<f32, Const<2>>>,
    t3: &Array<Vector<f32, Const<2>>>,
) {
    if r < n_u32 {
        let row = base_v2 + (r as usize) * row_stride_v2;
        let tu = t as usize;
        let v0 = t0[reg_idx];
        let v1 = t1[reg_idx];
        let v2 = t2[reg_idx];
        let v3 = t3[reg_idx];
        let mut o0 = Vector::<bf16, Const<2>>::empty();
        o0[0] = bf16::cast_from(v0[0] * scale);
        o0[1] = bf16::cast_from(v0[1] * scale);
        let mut o1 = Vector::<bf16, Const<2>>::empty();
        o1[0] = bf16::cast_from(v1[0] * scale);
        o1[1] = bf16::cast_from(v1[1] * scale);
        let mut o2 = Vector::<bf16, Const<2>>::empty();
        o2[0] = bf16::cast_from(v2[0] * scale);
        o2[1] = bf16::cast_from(v2[1] * scale);
        let mut o3 = Vector::<bf16, Const<2>>::empty();
        o3[0] = bf16::cast_from(v3[0] * scale);
        o3[1] = bf16::cast_from(v3[1] * scale);
        dst[row + tu] = o0;
        dst[row + tu + 4usize] = o1;
        dst[row + tu + 8usize] = o2;
        dst[row + tu + 12usize] = o3;
    }
}

#[cfg(test)]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn flash_fused_pair_attn_mma_fwd_kernel<W: Float>(
    q: &Array<bf16>,
    k: &Array<bf16>,
    v: &Array<bf16>,
    pair_codes: &Array<i32>,
    w_eff: &Array<W>,
    packed_lut: &Array<u32>,
    pad_penalty: &Array<W>,
    out: &mut Array<bf16>,
    lse_out: &mut Array<f32>,
    scale: f32,
    n_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    #[comptime] is_tactical: bool,
    #[comptime] weff_per_batch: bool,
    #[comptime] save_lse: bool,
    #[comptime] num_tiles: u32,
    #[comptime] bnhd_layout: bool,
    #[comptime] packed_qkv: bool,
    #[define(W)] _aux_dtype: StorageType,
) {
    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    // Stride 40 bf16 (80 B = 20 banks) => 16-byte aligned + 0-way bank conflicts for ldmatrix!
    // Total SMEM: 2.6 / 5.1 / 7.6 / 10.25 KB for N <= 16 / 32 / 48 / 64.
    let mut s_k =
        SharedMemory::<bf16>::new_aligned(comptime!((num_tiles as usize) * 16usize * 40usize), 16usize);
    let mut s_v =
        SharedMemory::<bf16>::new_aligned(comptime!((num_tiles as usize) * 16usize * 40usize), 16usize);
    let mut s_weff = SharedMemory::<f32>::new(comptime!(if is_tactical {
        32usize
    } else {
        64usize
    }));

    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let d_model = n_heads * 32usize;
    let out_row_stride = if comptime!(bnhd_layout) {
        d_model
    } else {
        usize::new(32i64)
    };
    let out_base = if comptime!(bnhd_layout) {
        (batch_idx as usize) * n * out_row_stride + (head_idx as usize) * 32usize
    } else {
        (bh_idx as usize) * n * 32usize
    };
    let qkv_row_stride = if comptime!(packed_qkv) {
        d_model * 3usize
    } else {
        out_row_stride
    };
    let q_base = if comptime!(packed_qkv) {
        (batch_idx as usize) * n * qkv_row_stride + (head_idx as usize) * 32usize
    } else {
        out_base
    };
    let k_base = if comptime!(packed_qkv) {
        q_base + d_model
    } else {
        q_base
    };
    let v_base = if comptime!(packed_qkv) {
        q_base + d_model * 2usize
    } else {
        q_base
    };
    let code_base = (batch_idx as usize) * n * n;
    let weff_base = if comptime!(weff_per_batch) {
        (bh_idx as usize) * pb
    } else {
        (head_idx as usize) * pb
    };
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * n * 2usize;
    let max_code_i32 = if comptime!(is_tactical) {
        i32::new(2303i64)
    } else {
        (pb_u32 - 1u32) as i32
    };

    let zero = f32::new(0.0_f32);
    let zero_bf16 = bf16::cast_from(zero);
    let neg_inf = f32::new(-3.4028234e38_f32);

    // Step 1: Cooperative load of K & V (16 rows per warp, zero-padded for r >= N) + s_weff.
    let warp_row_base = warp_id * 16u32;
    #[unroll]
    for ri in 0u32..16u32 {
        let r = warp_row_base + ri;
        let sm_idx = (r * 40u32 + lane) as usize;
        if r < n_u32 {
            let r_off = (r as usize) * qkv_row_stride + (lane as usize);
            s_k[sm_idx] = if comptime!(packed_qkv) {
                q[k_base + r_off]
            } else {
                k[k_base + r_off]
            };
            s_v[sm_idx] = if comptime!(packed_qkv) {
                q[v_base + r_off]
            } else {
                v[v_base + r_off]
            };
        } else {
            s_k[sm_idx] = zero_bf16;
            s_v[sm_idx] = zero_bf16;
        }
    }
    if warp_id == 0u32 {
        if lane < pb_u32 {
            s_weff[lane as usize] = f32::cast_from(w_eff[weff_base + (lane as usize)]);
        }
        if comptime!(!is_tactical) {
            let l1 = lane + 32u32;
            if l1 < pb_u32 {
                s_weff[l1 as usize] = f32::cast_from(w_eff[weff_base + (l1 as usize)]);
            }
        }
    }

    // Load warp's 16 query rows directly into MMA A-fragments (zero SMEM for Q).
    let g = lane >> 2u32;
    let t = lane & 3u32;
    let c0 = t * 2u32;
    let r0 = warp_row_base + g;
    let r1 = r0 + 8u32;
    let qa0 = load_bf16_frag_a(q, q_base, qkv_row_stride, r0, r1, n_u32, c0, 0u32);
    let qa1 = load_bf16_frag_a(q, q_base, qkv_row_stride, r0, r1, n_u32, c0, 16u32);

    sync_cube();

    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let sub_lane = lane & 7u32;
    let nth = lane >> 3u32;
    let ld_k_r_off = (nth >> 1u32) * 8u32 + sub_lane;
    let ld_k_c_off = (nth & 1u32) * 8u32;

    let mut zero_acc = Array::<Vector<f32, Const<2>>>::new(2usize);
    let zf2 = Vector::<f32, Const<2>>::new(zero);
    zero_acc[0] = zf2;
    zero_acc[1] = zf2;

    let mut b_lo = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut b_hi = Array::<Vector<bf16, Const<2>>>::new(2usize);

    // Register-resident score arrays: 4 cols/tile x num_tiles <= 16 f32 per row (32 regs max).
    let mut s_r0 = Array::<f32>::new(comptime!((num_tiles * 4u32) as usize));
    let mut s_r1 = Array::<f32>::new(comptime!((num_tiles * 4u32) as usize));

    let code_row0 = code_base + (r0 as usize) * n;
    let code_row1 = code_base + (r1 as usize) * n;
    let has_r0 = r0 < n_u32;
    let has_r1 = r1 < n_u32;

    // Step 2: Tensor-Core Q @ K^T + fused FP32 scale + PairBias + pad_penalty.
    #[unroll]
    for kt in 0u32..num_tiles {
        let k_base = kt * 16u32;
        let off0 = ((k_base + ld_k_r_off) * 40u32 + ld_k_c_off) as usize;
        let kb0 = def.load_matrix::<bf16, Const<2>>(
            &s_k.slice(off0, off0 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = kb0[0];
        b_lo[1] = kb0[1];
        b_hi[0] = kb0[2];
        b_hi[1] = kb0[3];
        let mut acc_lo = def.execute(&qa0, &b_lo, &zero_acc);
        let mut acc_hi = def.execute(&qa0, &b_hi, &zero_acc);

        let off1 = off0 + 16usize;
        let kb1 = def.load_matrix::<bf16, Const<2>>(
            &s_k.slice(off1, off1 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = kb1[0];
        b_lo[1] = kb1[1];
        b_hi[0] = kb1[2];
        b_hi[1] = kb1[3];
        mma_acc_inplace(&def, &qa1, &b_lo, &mut acc_lo);
        mma_acc_inplace(&def, &qa1, &b_hi, &mut acc_hi);

        let base_s = (kt * 4u32) as usize;
        let col0 = k_base + c0;
        let col1 = col0 + 1u32;
        let col2 = col0 + 8u32;
        let col3 = col0 + 9u32;

        // Col 0
        if col0 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col0 as usize)]);
            s_r0[base_s] = if has_r0 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row0 + (col0 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_lo[0][0] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
            s_r1[base_s] = if has_r1 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row1 + (col0 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_lo[1][0] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
        } else {
            s_r0[base_s] = neg_inf;
            s_r1[base_s] = neg_inf;
        }

        // Col 1
        if col1 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col1 as usize)]);
            s_r0[base_s + 1usize] = if has_r0 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row0 + (col1 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_lo[0][1] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
            s_r1[base_s + 1usize] = if has_r1 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row1 + (col1 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_lo[1][1] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
        } else {
            s_r0[base_s + 1usize] = neg_inf;
            s_r1[base_s + 1usize] = neg_inf;
        }

        // Col 2
        if col2 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col2 as usize)]);
            s_r0[base_s + 2usize] = if has_r0 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row0 + (col2 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_hi[0][0] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
            s_r1[base_s + 2usize] = if has_r1 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row1 + (col2 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_hi[1][0] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
        } else {
            s_r0[base_s + 2usize] = neg_inf;
            s_r1[base_s + 2usize] = neg_inf;
        }

        // Col 3
        if col3 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col3 as usize)]);
            s_r0[base_s + 3usize] = if has_r0 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row0 + (col3 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_hi[0][1] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
            s_r1[base_s + 3usize] = if has_r1 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row1 + (col3 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_hi[1][1] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
        } else {
            s_r0[base_s + 3usize] = neg_inf;
            s_r1[base_s + 3usize] = neg_inf;
        }
    }

    // Step 3: Exact FP32 register softmax (only 2 XOR shuffles across the 4 lanes per row!).
    let mut m0 = neg_inf;
    let mut m1 = neg_inf;
    #[unroll]
    for idx in 0usize..comptime!((num_tiles * 4u32) as usize) {
        m0 = m0.max(s_r0[idx]);
        m1 = m1.max(s_r1[idx]);
    }
    m0 = m0.max(plane_shuffle_xor(m0, 2u32));
    m0 = m0.max(plane_shuffle_xor(m0, 1u32));
    m1 = m1.max(plane_shuffle_xor(m1, 2u32));
    m1 = m1.max(plane_shuffle_xor(m1, 1u32));

    let mut l0 = zero;
    let mut l1 = zero;
    #[unroll]
    for kt in 0u32..num_tiles {
        let k_base = kt * 16u32;
        let base_s = (kt * 4u32) as usize;
        let col0 = k_base + c0;
        let col1 = col0 + 1u32;
        let col2 = col0 + 8u32;
        let col3 = col0 + 9u32;

        let e0_0 = if has_r0 && col0 < n_u32 { (s_r0[base_s] - m0).exp() } else { zero };
        let e0_1 = if has_r0 && col1 < n_u32 { (s_r0[base_s + 1usize] - m0).exp() } else { zero };
        let e0_2 = if has_r0 && col2 < n_u32 { (s_r0[base_s + 2usize] - m0).exp() } else { zero };
        let e0_3 = if has_r0 && col3 < n_u32 { (s_r0[base_s + 3usize] - m0).exp() } else { zero };
        s_r0[base_s] = e0_0;
        s_r0[base_s + 1usize] = e0_1;
        s_r0[base_s + 2usize] = e0_2;
        s_r0[base_s + 3usize] = e0_3;
        l0 += e0_0 + e0_1 + e0_2 + e0_3;

        let e1_0 = if has_r1 && col0 < n_u32 { (s_r1[base_s] - m1).exp() } else { zero };
        let e1_1 = if has_r1 && col1 < n_u32 { (s_r1[base_s + 1usize] - m1).exp() } else { zero };
        let e1_2 = if has_r1 && col2 < n_u32 { (s_r1[base_s + 2usize] - m1).exp() } else { zero };
        let e1_3 = if has_r1 && col3 < n_u32 { (s_r1[base_s + 3usize] - m1).exp() } else { zero };
        s_r1[base_s] = e1_0;
        s_r1[base_s + 1usize] = e1_1;
        s_r1[base_s + 2usize] = e1_2;
        s_r1[base_s + 3usize] = e1_3;
        l1 += e1_0 + e1_1 + e1_2 + e1_3;
    }
    l0 += plane_shuffle_xor(l0, 2u32);
    l0 += plane_shuffle_xor(l0, 1u32);
    l1 += plane_shuffle_xor(l1, 2u32);
    l1 += plane_shuffle_xor(l1, 1u32);

    let inv_l0 = if l0 > zero { f32::new(1.0_f32) / l0 } else { zero };
    let inv_l1 = if l1 > zero { f32::new(1.0_f32) / l1 } else { zero };

    if comptime!(save_lse) {
        if t == 0u32 {
            if has_r0 {
                let lse_idx = lse_base + (r0 as usize) * 2usize;
                lse_out[lse_idx] = m0;
                lse_out[lse_idx + 1usize] = inv_l0;
            }
            if has_r1 {
                let lse_idx = lse_base + (r1 as usize) * 2usize;
                lse_out[lse_idx] = m1;
                lse_out[lse_idx + 1usize] = inv_l1;
            }
        }
    }

    // Step 4: Tensor-Core O = P @ V (register-resident P -> A fragment, ldmatrix.x4.trans on s_v).
    let mut o0 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut o1 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut o2 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut o3 = Array::<Vector<f32, Const<2>>>::new(2usize);
    o0[0] = zf2;
    o0[1] = zf2;
    o1[0] = zf2;
    o1[1] = zf2;
    o2[0] = zf2;
    o2[1] = zf2;
    o3[0] = zf2;
    o3[1] = zf2;

    let mut pa = Array::<Vector<bf16, Const<2>>>::new(4usize);
    let ld_v_r_off = (nth & 1u32) * 8u32 + sub_lane;
    let ld_v_c_off = (nth >> 1u32) * 8u32;

    #[unroll]
    for kt in 0u32..num_tiles {
        let base_s = (kt * 4u32) as usize;
        let mut p0 = Vector::<bf16, Const<2>>::empty();
        p0[0] = bf16::cast_from(s_r0[base_s] * inv_l0);
        p0[1] = bf16::cast_from(s_r0[base_s + 1usize] * inv_l0);
        let mut p1 = Vector::<bf16, Const<2>>::empty();
        p1[0] = bf16::cast_from(s_r1[base_s] * inv_l1);
        p1[1] = bf16::cast_from(s_r1[base_s + 1usize] * inv_l1);
        let mut p2 = Vector::<bf16, Const<2>>::empty();
        p2[0] = bf16::cast_from(s_r0[base_s + 2usize] * inv_l0);
        p2[1] = bf16::cast_from(s_r0[base_s + 3usize] * inv_l0);
        let mut p3 = Vector::<bf16, Const<2>>::empty();
        p3[0] = bf16::cast_from(s_r1[base_s + 2usize] * inv_l1);
        p3[1] = bf16::cast_from(s_r1[base_s + 3usize] * inv_l1);
        pa[0] = p0;
        pa[1] = p1;
        pa[2] = p2;
        pa[3] = p3;

        let k_base = kt * 16u32;
        let v_off0 = ((k_base + ld_v_r_off) * 40u32 + ld_v_c_off) as usize;
        let vb0 = def.load_matrix::<bf16, Const<2>>(
            &s_v.slice(v_off0, v_off0 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            true,
        );
        b_lo[0] = vb0[0];
        b_lo[1] = vb0[1];
        b_hi[0] = vb0[2];
        b_hi[1] = vb0[3];
        mma_acc_inplace(&def, &pa, &b_lo, &mut o0);
        mma_acc_inplace(&def, &pa, &b_hi, &mut o1);

        let v_off1 = v_off0 + 16usize;
        let vb1 = def.load_matrix::<bf16, Const<2>>(
            &s_v.slice(v_off1, v_off1 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            true,
        );
        b_lo[0] = vb1[0];
        b_lo[1] = vb1[1];
        b_hi[0] = vb1[2];
        b_hi[1] = vb1[3];
        mma_acc_inplace(&def, &pa, &b_lo, &mut o2);
        mma_acc_inplace(&def, &pa, &b_hi, &mut o3);
    }

    // Step 5: Direct register-to-global store of O (zero SMEM staging).
    let one = f32::new(1.0_f32);
    store_bf16_row_4tiles(out, out_base, out_row_stride, r0, n_u32, c0, 0usize, one, &o0, &o1, &o2, &o3);
    store_bf16_row_4tiles(out, out_base, out_row_stride, r1, n_u32, c0, 1usize, one, &o0, &o1, &o2, &o3);
}

/// Wave 38C: Aligned 32-bit `Vector<bf16, Const<2>>` I/O variant of `flash_fused_pair_attn_mma_fwd`
/// (halving global load/store instructions for Q, K, V, O while preserving 40-BF16 SMEM stride,
/// guarded tail rows, and ascending MMA order).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn flash_fused_pair_attn_mma_fwd_v2_w38c_kernel<W: Float>(
    q: &Array<Vector<bf16, Const<2>>>,
    k: &Array<Vector<bf16, Const<2>>>,
    v: &Array<Vector<bf16, Const<2>>>,
    pair_codes: &Array<i32>,
    w_eff: &Array<W>,
    packed_lut: &Array<u32>,
    pad_penalty: &Array<W>,
    out: &mut Array<Vector<bf16, Const<2>>>,
    lse_out: &mut Array<f32>,
    scale: f32,
    n_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    #[comptime] is_tactical: bool,
    #[comptime] weff_per_batch: bool,
    #[comptime] save_lse: bool,
    #[comptime] num_tiles: u32,
    #[comptime] bnhd_layout: bool,
    #[comptime] packed_qkv: bool,
    #[define(W)] _aux_dtype: StorageType,
) {
    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    let mut s_k =
        SharedMemory::<bf16>::new_aligned(comptime!((num_tiles as usize) * 16usize * 40usize), 16usize);
    let mut s_v =
        SharedMemory::<bf16>::new_aligned(comptime!((num_tiles as usize) * 16usize * 40usize), 16usize);
    let mut s_weff = SharedMemory::<f32>::new(comptime!(if is_tactical {
        32usize
    } else {
        64usize
    }));

    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let d_model_v2 = n_heads * 16usize;
    let out_row_stride_v2 = if comptime!(bnhd_layout) {
        d_model_v2
    } else {
        usize::new(16i64)
    };
    let out_base_v2 = if comptime!(bnhd_layout) {
        (batch_idx as usize) * n * out_row_stride_v2 + (head_idx as usize) * 16usize
    } else {
        (bh_idx as usize) * n * 16usize
    };
    let qkv_row_stride_v2 = if comptime!(packed_qkv) {
        d_model_v2 * 3usize
    } else {
        out_row_stride_v2
    };
    let q_base_v2 = if comptime!(packed_qkv) {
        (batch_idx as usize) * n * qkv_row_stride_v2 + (head_idx as usize) * 16usize
    } else {
        out_base_v2
    };
    let k_base_v2 = if comptime!(packed_qkv) {
        q_base_v2 + d_model_v2
    } else {
        q_base_v2
    };
    let v_base_v2 = if comptime!(packed_qkv) {
        q_base_v2 + d_model_v2 * 2usize
    } else {
        q_base_v2
    };
    let code_base = (batch_idx as usize) * n * n;
    let weff_base = if comptime!(weff_per_batch) {
        (bh_idx as usize) * pb
    } else {
        (head_idx as usize) * pb
    };
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * n * 2usize;
    let max_code_i32 = if comptime!(is_tactical) {
        i32::new(2303i64)
    } else {
        (pb_u32 - 1u32) as i32
    };

    let zero = f32::new(0.0_f32);
    let zero_bf16 = bf16::cast_from(zero);
    let neg_inf = f32::new(-3.4028234e38_f32);

    // Step 1: Cooperative load of K & V (8 x coalesced 32-bit bf16x2 loads/warp, zero-padded for r >= N) + s_weff.
    let warp_row_base = warp_id * 16u32;
    let hw = lane >> 4u32;
    let col_v2 = lane & 15u32;
    let col_bf16 = col_v2 << 1u32;
    #[unroll]
    for bi in 0u32..8u32 {
        let r = warp_row_base + (bi << 1u32) + hw;
        let sm_idx = (r * 40u32 + col_bf16) as usize;
        if r < n_u32 {
            let r_off_v2 = (r as usize) * qkv_row_stride_v2 + (col_v2 as usize);
            let kv = if comptime!(packed_qkv) {
                q[k_base_v2 + r_off_v2]
            } else {
                k[k_base_v2 + r_off_v2]
            };
            let vv = if comptime!(packed_qkv) {
                q[v_base_v2 + r_off_v2]
            } else {
                v[v_base_v2 + r_off_v2]
            };
            s_k[sm_idx] = kv[0];
            s_k[sm_idx + 1usize] = kv[1];
            s_v[sm_idx] = vv[0];
            s_v[sm_idx + 1usize] = vv[1];
        } else {
            s_k[sm_idx] = zero_bf16;
            s_k[sm_idx + 1usize] = zero_bf16;
            s_v[sm_idx] = zero_bf16;
            s_v[sm_idx + 1usize] = zero_bf16;
        }
    }
    if warp_id == 0u32 {
        if lane < pb_u32 {
            s_weff[lane as usize] = f32::cast_from(w_eff[weff_base + (lane as usize)]);
        }
        if comptime!(!is_tactical) {
            let l1 = lane + 32u32;
            if l1 < pb_u32 {
                s_weff[l1 as usize] = f32::cast_from(w_eff[weff_base + (l1 as usize)]);
            }
        }
    }

    // Load warp's 16 query rows directly into MMA A-fragments via 32-bit bf16x2 loads (zero SMEM for Q).
    let g = lane >> 2u32;
    let t = lane & 3u32;
    let c0 = t * 2u32;
    let r0 = warp_row_base + g;
    let r1 = r0 + 8u32;
    let qa0 = load_bf16x2_frag_a(q, q_base_v2, qkv_row_stride_v2, r0, r1, n_u32, t, 0usize);
    let qa1 = load_bf16x2_frag_a(q, q_base_v2, qkv_row_stride_v2, r0, r1, n_u32, t, 8usize);

    sync_cube();

    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let sub_lane = lane & 7u32;
    let nth = lane >> 3u32;
    let ld_k_r_off = (nth >> 1u32) * 8u32 + sub_lane;
    let ld_k_c_off = (nth & 1u32) * 8u32;

    let mut zero_acc = Array::<Vector<f32, Const<2>>>::new(2usize);
    let zf2 = Vector::<f32, Const<2>>::new(zero);
    zero_acc[0] = zf2;
    zero_acc[1] = zf2;

    let mut b_lo = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut b_hi = Array::<Vector<bf16, Const<2>>>::new(2usize);

    let mut s_r0 = Array::<f32>::new(comptime!((num_tiles * 4u32) as usize));
    let mut s_r1 = Array::<f32>::new(comptime!((num_tiles * 4u32) as usize));

    let code_row0 = code_base + (r0 as usize) * n;
    let code_row1 = code_base + (r1 as usize) * n;
    let has_r0 = r0 < n_u32;
    let has_r1 = r1 < n_u32;

    // Step 2: Tensor-Core Q @ K^T + fused FP32 scale + PairBias + pad_penalty (ascending kt order).
    #[unroll]
    for kt in 0u32..num_tiles {
        let k_base = kt * 16u32;
        let off0 = ((k_base + ld_k_r_off) * 40u32 + ld_k_c_off) as usize;
        let kb0 = def.load_matrix::<bf16, Const<2>>(
            &s_k.slice(off0, off0 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = kb0[0];
        b_lo[1] = kb0[1];
        b_hi[0] = kb0[2];
        b_hi[1] = kb0[3];
        let mut acc_lo = def.execute(&qa0, &b_lo, &zero_acc);
        let mut acc_hi = def.execute(&qa0, &b_hi, &zero_acc);

        let off1 = off0 + 16usize;
        let kb1 = def.load_matrix::<bf16, Const<2>>(
            &s_k.slice(off1, off1 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = kb1[0];
        b_lo[1] = kb1[1];
        b_hi[0] = kb1[2];
        b_hi[1] = kb1[3];
        mma_acc_inplace(&def, &qa1, &b_lo, &mut acc_lo);
        mma_acc_inplace(&def, &qa1, &b_hi, &mut acc_hi);

        let base_s = (kt * 4u32) as usize;
        let col0 = k_base + c0;
        let col1 = col0 + 1u32;
        let col2 = col0 + 8u32;
        let col3 = col0 + 9u32;

        // Col 0
        if col0 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col0 as usize)]);
            s_r0[base_s] = if has_r0 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row0 + (col0 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_lo[0][0] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
            s_r1[base_s] = if has_r1 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row1 + (col0 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_lo[1][0] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
        } else {
            s_r0[base_s] = neg_inf;
            s_r1[base_s] = neg_inf;
        }

        // Col 1
        if col1 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col1 as usize)]);
            s_r0[base_s + 1usize] = if has_r0 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row0 + (col1 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_lo[0][1] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
            s_r1[base_s + 1usize] = if has_r1 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row1 + (col1 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_lo[1][1] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
        } else {
            s_r0[base_s + 1usize] = neg_inf;
            s_r1[base_s + 1usize] = neg_inf;
        }

        // Col 2
        if col2 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col2 as usize)]);
            s_r0[base_s + 2usize] = if has_r0 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row0 + (col2 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_hi[0][0] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
            s_r1[base_s + 2usize] = if has_r1 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row1 + (col2 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_hi[1][0] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
        } else {
            s_r0[base_s + 2usize] = neg_inf;
            s_r1[base_s + 2usize] = neg_inf;
        }

        // Col 3
        if col3 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col3 as usize)]);
            s_r0[base_s + 3usize] = if has_r0 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row0 + (col3 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_hi[0][1] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
            s_r1[base_s + 3usize] = if has_r1 {
                let pb_v = eval_pair_bias_smem(
                    pair_codes[code_row1 + (col3 as usize)],
                    max_code_i32,
                    packed_lut,
                    &s_weff,
                    is_tactical,
                );
                acc_hi[1][1] * scale + pad_v + pb_v
            } else {
                neg_inf
            };
        } else {
            s_r0[base_s + 3usize] = neg_inf;
            s_r1[base_s + 3usize] = neg_inf;
        }
    }

    // Step 3: Exact FP32 register softmax (only 2 XOR shuffles across the 4 lanes per row!).
    let mut m0 = neg_inf;
    let mut m1 = neg_inf;
    #[unroll]
    for idx in 0usize..comptime!((num_tiles * 4u32) as usize) {
        m0 = m0.max(s_r0[idx]);
        m1 = m1.max(s_r1[idx]);
    }
    m0 = m0.max(plane_shuffle_xor(m0, 2u32));
    m0 = m0.max(plane_shuffle_xor(m0, 1u32));
    m1 = m1.max(plane_shuffle_xor(m1, 2u32));
    m1 = m1.max(plane_shuffle_xor(m1, 1u32));

    let mut l0 = zero;
    let mut l1 = zero;
    #[unroll]
    for kt in 0u32..num_tiles {
        let k_base = kt * 16u32;
        let base_s = (kt * 4u32) as usize;
        let col0 = k_base + c0;
        let col1 = col0 + 1u32;
        let col2 = col0 + 8u32;
        let col3 = col0 + 9u32;

        let e0_0 = if has_r0 && col0 < n_u32 { (s_r0[base_s] - m0).exp() } else { zero };
        let e0_1 = if has_r0 && col1 < n_u32 { (s_r0[base_s + 1usize] - m0).exp() } else { zero };
        let e0_2 = if has_r0 && col2 < n_u32 { (s_r0[base_s + 2usize] - m0).exp() } else { zero };
        let e0_3 = if has_r0 && col3 < n_u32 { (s_r0[base_s + 3usize] - m0).exp() } else { zero };
        s_r0[base_s] = e0_0;
        s_r0[base_s + 1usize] = e0_1;
        s_r0[base_s + 2usize] = e0_2;
        s_r0[base_s + 3usize] = e0_3;
        l0 += e0_0 + e0_1 + e0_2 + e0_3;

        let e1_0 = if has_r1 && col0 < n_u32 { (s_r1[base_s] - m1).exp() } else { zero };
        let e1_1 = if has_r1 && col1 < n_u32 { (s_r1[base_s + 1usize] - m1).exp() } else { zero };
        let e1_2 = if has_r1 && col2 < n_u32 { (s_r1[base_s + 2usize] - m1).exp() } else { zero };
        let e1_3 = if has_r1 && col3 < n_u32 { (s_r1[base_s + 3usize] - m1).exp() } else { zero };
        s_r1[base_s] = e1_0;
        s_r1[base_s + 1usize] = e1_1;
        s_r1[base_s + 2usize] = e1_2;
        s_r1[base_s + 3usize] = e1_3;
        l1 += e1_0 + e1_1 + e1_2 + e1_3;
    }
    l0 += plane_shuffle_xor(l0, 2u32);
    l0 += plane_shuffle_xor(l0, 1u32);
    l1 += plane_shuffle_xor(l1, 2u32);
    l1 += plane_shuffle_xor(l1, 1u32);

    let inv_l0 = if l0 > zero { f32::new(1.0_f32) / l0 } else { zero };
    let inv_l1 = if l1 > zero { f32::new(1.0_f32) / l1 } else { zero };

    if comptime!(save_lse) {
        if t == 0u32 {
            if has_r0 {
                let lse_idx = lse_base + (r0 as usize) * 2usize;
                lse_out[lse_idx] = m0;
                lse_out[lse_idx + 1usize] = inv_l0;
            }
            if has_r1 {
                let lse_idx = lse_base + (r1 as usize) * 2usize;
                lse_out[lse_idx] = m1;
                lse_out[lse_idx + 1usize] = inv_l1;
            }
        }
    }

    // Step 4: Tensor-Core O = P @ V (register-resident P -> A fragment, ldmatrix.x4.trans on s_v).
    let mut o0 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut o1 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut o2 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut o3 = Array::<Vector<f32, Const<2>>>::new(2usize);
    o0[0] = zf2;
    o0[1] = zf2;
    o1[0] = zf2;
    o1[1] = zf2;
    o2[0] = zf2;
    o2[1] = zf2;
    o3[0] = zf2;
    o3[1] = zf2;

    let mut pa = Array::<Vector<bf16, Const<2>>>::new(4usize);
    let ld_v_r_off = (nth & 1u32) * 8u32 + sub_lane;
    let ld_v_c_off = (nth >> 1u32) * 8u32;

    #[unroll]
    for kt in 0u32..num_tiles {
        let base_s = (kt * 4u32) as usize;
        let mut p0 = Vector::<bf16, Const<2>>::empty();
        p0[0] = bf16::cast_from(s_r0[base_s] * inv_l0);
        p0[1] = bf16::cast_from(s_r0[base_s + 1usize] * inv_l0);
        let mut p1 = Vector::<bf16, Const<2>>::empty();
        p1[0] = bf16::cast_from(s_r1[base_s] * inv_l1);
        p1[1] = bf16::cast_from(s_r1[base_s + 1usize] * inv_l1);
        let mut p2 = Vector::<bf16, Const<2>>::empty();
        p2[0] = bf16::cast_from(s_r0[base_s + 2usize] * inv_l0);
        p2[1] = bf16::cast_from(s_r0[base_s + 3usize] * inv_l0);
        let mut p3 = Vector::<bf16, Const<2>>::empty();
        p3[0] = bf16::cast_from(s_r1[base_s + 2usize] * inv_l1);
        p3[1] = bf16::cast_from(s_r1[base_s + 3usize] * inv_l1);
        pa[0] = p0;
        pa[1] = p1;
        pa[2] = p2;
        pa[3] = p3;

        let k_base = kt * 16u32;
        let v_off0 = ((k_base + ld_v_r_off) * 40u32 + ld_v_c_off) as usize;
        let vb0 = def.load_matrix::<bf16, Const<2>>(
            &s_v.slice(v_off0, v_off0 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            true,
        );
        b_lo[0] = vb0[0];
        b_lo[1] = vb0[1];
        b_hi[0] = vb0[2];
        b_hi[1] = vb0[3];
        mma_acc_inplace(&def, &pa, &b_lo, &mut o0);
        mma_acc_inplace(&def, &pa, &b_hi, &mut o1);

        let v_off1 = v_off0 + 16usize;
        let vb1 = def.load_matrix::<bf16, Const<2>>(
            &s_v.slice(v_off1, v_off1 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            true,
        );
        b_lo[0] = vb1[0];
        b_lo[1] = vb1[1];
        b_hi[0] = vb1[2];
        b_hi[1] = vb1[3];
        mma_acc_inplace(&def, &pa, &b_lo, &mut o2);
        mma_acc_inplace(&def, &pa, &b_hi, &mut o3);
    }

    // Step 5: Direct register-to-global aligned 32-bit bf16x2 store of O (zero SMEM staging).
    let one = f32::new(1.0_f32);
    store_bf16x2_row_4tiles(out, out_base_v2, out_row_stride_v2, r0, n_u32, t, 0usize, one, &o0, &o1, &o2, &o3);
    store_bf16x2_row_4tiles(out, out_base_v2, out_row_stride_v2, r1, n_u32, t, 1usize, one, &o0, &o1, &o2, &o3);
}

/// Wave 36B: Phase-3 zero-atomic bank-conflict-free FP32 histogram for `d_weff` supporting
/// `hist_warps in {1, 2, 4}` (capped to `<= 2` when `pb > 32` so SMEM stays `<= 44.25 KiB`) with
/// independent `[bucket][warp][lane]` SMEM slots and deterministic warp reduction order.
#[cube]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn mma_bwd_phase3_dweff<W: Float>(
    s_ds: &SharedMemory<bf16>,
    s_hist: &mut SharedMemory<f32>,
    pair_codes: &Array<i32>,
    packed_lut: &Array<u32>,
    d_weff: &mut Array<W>,
    code_base: usize,
    dweff_base: usize,
    n: usize,
    n_u32: u32,
    pb_u32: u32,
    max_code_i32: i32,
    lane: u32,
    warp_id: u32,
    #[comptime] mat_stride: usize,
    #[comptime] is_tactical: bool,
    #[comptime] pb_gt_32: bool,
    #[comptime] num_tiles: u32,
    #[comptime] hist_warps: u32,
) {
    let zero = f32::new(0.0_f32);
    let pb_slots = comptime!(if pb_gt_32 { 64u32 } else { 32u32 });
    let slot_stride = comptime!(hist_warps * 32u32);

    if comptime!(hist_warps == 1u32) {
        if warp_id == 0u32 {
            let mut bs = 0u32;
            while bs < pb_slots {
                s_hist[(bs * 32u32 + lane) as usize] = zero;
                bs += 1u32;
            }
            let b0 = lane < n_u32;
            let c1 = lane + 32u32;
            let b1 = comptime!(num_tiles > 2u32) && (c1 < n_u32);
            let mut row = 0u32;
            while row < n_u32 {
                let sm_r = (row as usize) * mat_stride;
                let code_r = code_base + (row as usize) * n;
                if b0 {
                    accum_pair_bucket(
                        s_hist,
                        32u32,
                        lane,
                        pair_codes[code_r + (lane as usize)],
                        max_code_i32,
                        f32::cast_from(s_ds[sm_r + (lane as usize)]),
                        packed_lut,
                        is_tactical,
                    );
                }
                if comptime!(num_tiles > 2u32) {
                    if b1 {
                        accum_pair_bucket(
                            s_hist,
                            32u32,
                            lane,
                            pair_codes[code_r + (c1 as usize)],
                            max_code_i32,
                            f32::cast_from(s_ds[sm_r + (c1 as usize)]),
                            packed_lut,
                            is_tactical,
                        );
                    }
                }
                row += 1u32;
            }
            sync_plane();
            let mut b_idx = 0u32;
            while b_idx < pb_u32 {
                let total = plane_sum(s_hist[(b_idx * 32u32 + lane) as usize]);
                if lane == 0u32 {
                    d_weff[dweff_base + (b_idx as usize)] = W::cast_from(total);
                }
                b_idx += 1u32;
            }
        }
    } else {
        if warp_id < comptime!(hist_warps) {
            let local_tid = warp_id * 32u32 + lane;
            let mut bs = 0u32;
            while bs < pb_slots {
                s_hist[(bs * slot_stride + local_tid) as usize] = zero;
                bs += 1u32;
            }
            let b0 = lane < n_u32;
            let c1 = lane + 32u32;
            let b1 = comptime!(num_tiles > 2u32) && (c1 < n_u32);
            let mut row = warp_id;
            while row < n_u32 {
                let sm_r = (row as usize) * mat_stride;
                let code_r = code_base + (row as usize) * n;
                if b0 {
                    accum_pair_bucket(
                        s_hist,
                        slot_stride,
                        local_tid,
                        pair_codes[code_r + (lane as usize)],
                        max_code_i32,
                        f32::cast_from(s_ds[sm_r + (lane as usize)]),
                        packed_lut,
                        is_tactical,
                    );
                }
                if comptime!(num_tiles > 2u32) {
                    if b1 {
                        accum_pair_bucket(
                            s_hist,
                            slot_stride,
                            local_tid,
                            pair_codes[code_r + (c1 as usize)],
                            max_code_i32,
                            f32::cast_from(s_ds[sm_r + (c1 as usize)]),
                            packed_lut,
                            is_tactical,
                        );
                    }
                }
                row += comptime!(hist_warps);
            }
        }
        // Unconditional barrier across ALL warps in the CTA before cross-warp bucket reduction.
        sync_cube();
        let mut b_idx = warp_id;
        while b_idx < pb_u32 {
            let bucket_base = b_idx * slot_stride;
            let mut lane_acc = s_hist[(bucket_base + lane) as usize];
            #[unroll]
            for w in 1u32..hist_warps {
                lane_acc += s_hist[(bucket_base + w * 32u32 + lane) as usize];
            }
            let total = plane_sum(lane_acc);
            if lane == 0u32 {
                d_weff[dweff_base + (b_idx as usize)] = W::cast_from(total);
            }
            b_idx += comptime!(num_tiles);
        }
    }
}

#[cfg(test)]
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn flash_fused_pair_attn_mma_bwd_w36b_kernel<W: Float>(
    q: &Array<bf16>,
    k: &Array<bf16>,
    v: &Array<bf16>,
    pair_codes: &Array<i32>,
    w_eff: &Array<W>,
    packed_lut: &Array<u32>,
    pad_penalty: &Array<W>,
    out: &Array<bf16>,
    lse: &Array<f32>,
    d_out: &Array<bf16>,
    d_q: &mut Array<bf16>,
    d_k: &mut Array<bf16>,
    d_v: &mut Array<bf16>,
    d_weff: &mut Array<W>,
    scale: f32,
    n_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    write_qkv_mask: u32,
    #[comptime] is_tactical: bool,
    #[comptime] pb_gt_32: bool,
    #[comptime] weff_per_batch: bool,
    #[comptime] write_dweff: bool,
    #[comptime] num_tiles: u32,
    #[comptime] hist_warps: u32,
    #[comptime] bnhd_layout: bool,
    #[comptime] packed_qkv: bool,
    #[define(W)] _aux_dtype: StorageType,
) {
    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    // Padded strides (40 for D=32; 24/40/56/72 for N=16/32/48/64) => 16B aligned + 0-way conflicts.
    // SMEM at N=64: 28.125 KiB base + hist_warps * (4 KiB if pb<=32 else 8 KiB) <= 44.25 KiB.
    let mat_stride = comptime!((num_tiles * 16u32 + 8u32) as usize);
    let mut s_a =
        SharedMemory::<bf16>::new_aligned(comptime!((num_tiles as usize) * 16usize * 40usize), 16usize);
    let mut s_b =
        SharedMemory::<bf16>::new_aligned(comptime!((num_tiles as usize) * 16usize * 40usize), 16usize);
    let mut s_p = SharedMemory::<bf16>::new_aligned(
        comptime!((num_tiles as usize) * 16usize * mat_stride),
        16usize,
    );
    let mut s_ds = SharedMemory::<bf16>::new_aligned(
        comptime!((num_tiles as usize) * 16usize * mat_stride),
        16usize,
    );
    let mut s_weff = SharedMemory::<f32>::new(comptime!(if is_tactical {
        32usize
    } else {
        64usize
    }));
    let mut s_hist = SharedMemory::<f32>::new(comptime!(if !write_dweff {
        1usize
    } else if pb_gt_32 {
        (hist_warps as usize) * 2048usize
    } else {
        (hist_warps as usize) * 1024usize
    }));

    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let d_model = n_heads * 32usize;
    let out_row_stride = if comptime!(bnhd_layout) {
        d_model
    } else {
        usize::new(32i64)
    };
    let out_base = if comptime!(bnhd_layout) {
        (batch_idx as usize) * n * out_row_stride + (head_idx as usize) * 32usize
    } else {
        (bh_idx as usize) * n * 32usize
    };
    let qkv_row_stride = if comptime!(packed_qkv) {
        d_model * 3usize
    } else {
        out_row_stride
    };
    let q_base = if comptime!(packed_qkv) {
        (batch_idx as usize) * n * qkv_row_stride + (head_idx as usize) * 32usize
    } else {
        out_base
    };
    let k_base = if comptime!(packed_qkv) {
        q_base + d_model
    } else {
        q_base
    };
    let v_base = if comptime!(packed_qkv) {
        q_base + d_model * 2usize
    } else {
        q_base
    };
    let code_base = (batch_idx as usize) * n * n;
    let weff_base = if comptime!(weff_per_batch) {
        (bh_idx as usize) * pb
    } else {
        (head_idx as usize) * pb
    };
    let dweff_base = (bh_idx as usize) * pb;
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * n * 2usize;
    let max_code_i32 = if comptime!(is_tactical) {
        i32::new(2303i64)
    } else {
        (pb_u32 - 1u32) as i32
    };

    let zero = f32::new(0.0_f32);
    let zero_bf16 = bf16::cast_from(zero);

    // Phase 1 cooperative load: K -> s_a, V -> s_b, w_eff -> s_weff.
    let warp_row_base = warp_id * 16u32;
    #[unroll]
    for ri in 0u32..16u32 {
        let r = warp_row_base + ri;
        let sm_idx = (r * 40u32 + lane) as usize;
        if r < n_u32 {
            let r_off = (r as usize) * qkv_row_stride + (lane as usize);
            s_a[sm_idx] = if comptime!(packed_qkv) {
                q[k_base + r_off]
            } else {
                k[k_base + r_off]
            };
            s_b[sm_idx] = if comptime!(packed_qkv) {
                q[v_base + r_off]
            } else {
                v[v_base + r_off]
            };
        } else {
            s_a[sm_idx] = zero_bf16;
            s_b[sm_idx] = zero_bf16;
        }
    }
    if warp_id == 0u32 {
        if lane < pb_u32 {
            s_weff[lane as usize] = f32::cast_from(w_eff[weff_base + (lane as usize)]);
        }
        if comptime!(!is_tactical) {
            let l1 = lane + 32u32;
            if l1 < pb_u32 {
                s_weff[l1 as usize] = f32::cast_from(w_eff[weff_base + (l1 as usize)]);
            }
        }
    }

    let g = lane >> 2u32;
    let t = lane & 3u32;
    let c0 = t * 2u32;
    let r0 = warp_row_base + g;
    let r1 = r0 + 8u32;
    let has_r0 = r0 < n_u32;
    let has_r1 = r1 < n_u32;

    // Load Q, dO A-fragments & compute D_i = sum_d(O[i, d] * dO[i, d]) across 4 lanes (2 XOR shuffles).
    let qa0 = load_bf16_frag_a(q, q_base, qkv_row_stride, r0, r1, n_u32, c0, 0u32);
    let qa1 = load_bf16_frag_a(q, q_base, qkv_row_stride, r0, r1, n_u32, c0, 16u32);
    let doa0 = load_bf16_frag_a(d_out, out_base, out_row_stride, r0, r1, n_u32, c0, 0u32);
    let doa1 = load_bf16_frag_a(d_out, out_base, out_row_stride, r0, r1, n_u32, c0, 16u32);

    let mut d_r0 = zero;
    if has_r0 {
        let row0 = out_base + (r0 as usize) * out_row_stride;
        let cu = c0 as usize;
        d_r0 = f32::cast_from(out[row0 + cu]) * f32::cast_from(doa0[0][0])
            + f32::cast_from(out[row0 + cu + 1usize]) * f32::cast_from(doa0[0][1])
            + f32::cast_from(out[row0 + cu + 8usize]) * f32::cast_from(doa0[2][0])
            + f32::cast_from(out[row0 + cu + 9usize]) * f32::cast_from(doa0[2][1])
            + f32::cast_from(out[row0 + cu + 16usize]) * f32::cast_from(doa1[0][0])
            + f32::cast_from(out[row0 + cu + 17usize]) * f32::cast_from(doa1[0][1])
            + f32::cast_from(out[row0 + cu + 24usize]) * f32::cast_from(doa1[2][0])
            + f32::cast_from(out[row0 + cu + 25usize]) * f32::cast_from(doa1[2][1]);
    }
    d_r0 += plane_shuffle_xor(d_r0, 2u32);
    d_r0 += plane_shuffle_xor(d_r0, 1u32);

    let mut d_r1 = zero;
    if has_r1 {
        let row1 = out_base + (r1 as usize) * out_row_stride;
        let cu = c0 as usize;
        d_r1 = f32::cast_from(out[row1 + cu]) * f32::cast_from(doa0[1][0])
            + f32::cast_from(out[row1 + cu + 1usize]) * f32::cast_from(doa0[1][1])
            + f32::cast_from(out[row1 + cu + 8usize]) * f32::cast_from(doa0[3][0])
            + f32::cast_from(out[row1 + cu + 9usize]) * f32::cast_from(doa0[3][1])
            + f32::cast_from(out[row1 + cu + 16usize]) * f32::cast_from(doa1[1][0])
            + f32::cast_from(out[row1 + cu + 17usize]) * f32::cast_from(doa1[1][1])
            + f32::cast_from(out[row1 + cu + 24usize]) * f32::cast_from(doa1[3][0])
            + f32::cast_from(out[row1 + cu + 25usize]) * f32::cast_from(doa1[3][1]);
    }
    d_r1 += plane_shuffle_xor(d_r1, 2u32);
    d_r1 += plane_shuffle_xor(d_r1, 1u32);

    let mut m_r0 = zero;
    let mut inv_l_r0 = zero;
    if has_r0 {
        let idx = lse_base + (r0 as usize) * 2usize;
        m_r0 = lse[idx];
        inv_l_r0 = lse[idx + 1usize];
    }
    let mut m_r1 = zero;
    let mut inv_l_r1 = zero;
    if has_r1 {
        let idx = lse_base + (r1 as usize) * 2usize;
        m_r1 = lse[idx];
        inv_l_r1 = lse[idx + 1usize];
    }

    sync_cube();

    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let sub_lane = lane & 7u32;
    let nth = lane >> 3u32;
    let ld_k_r_off = (nth >> 1u32) * 8u32 + sub_lane;
    let ld_k_c_off = (nth & 1u32) * 8u32;
    let ld_t_r_off = (nth & 1u32) * 8u32 + sub_lane;
    let ld_t_c_off = (nth >> 1u32) * 8u32;

    let zf2 = Vector::<f32, Const<2>>::new(zero);
    let mut zero_acc = Array::<Vector<f32, Const<2>>>::new(2usize);
    zero_acc[0] = zf2;
    zero_acc[1] = zf2;

    let mut b_lo = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut b_hi = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut dsa = Array::<Vector<bf16, Const<2>>>::new(4usize);

    let write_dq = (write_qkv_mask & 1u32) != 0u32;
    let mut dq0 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut dq1 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut dq2 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut dq3 = Array::<Vector<f32, Const<2>>>::new(2usize);
    dq0[0] = zf2;
    dq0[1] = zf2;
    dq1[0] = zf2;
    dq1[1] = zf2;
    dq2[0] = zf2;
    dq2[1] = zf2;
    dq3[0] = zf2;
    dq3[1] = zf2;

    let code_row0 = code_base + (r0 as usize) * n;
    let code_row1 = code_base + (r1 as usize) * n;
    let sm_row0 = (r0 as usize) * mat_stride;
    let sm_row1 = (r1 as usize) * mat_stride;

    // Phase 1: Recompute S = Q@K^T & dP = dO@V^T, store P/dS to SMEM, accumulate dQ = dS@K.
    #[unroll]
    for kt in 0u32..num_tiles {
        let k_base = kt * 16u32;
        let off0 = ((k_base + ld_k_r_off) * 40u32 + ld_k_c_off) as usize;
        let off1 = off0 + 16usize;

        // S = Q @ K^T
        let kb0 = def.load_matrix::<bf16, Const<2>>(
            &s_a.slice(off0, off0 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = kb0[0];
        b_lo[1] = kb0[1];
        b_hi[0] = kb0[2];
        b_hi[1] = kb0[3];
        let mut s_lo = def.execute(&qa0, &b_lo, &zero_acc);
        let mut s_hi = def.execute(&qa0, &b_hi, &zero_acc);

        let kb1 = def.load_matrix::<bf16, Const<2>>(
            &s_a.slice(off1, off1 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = kb1[0];
        b_lo[1] = kb1[1];
        b_hi[0] = kb1[2];
        b_hi[1] = kb1[3];
        mma_acc_inplace(&def, &qa1, &b_lo, &mut s_lo);
        mma_acc_inplace(&def, &qa1, &b_hi, &mut s_hi);

        // dP = dO @ V^T
        let vb0 = def.load_matrix::<bf16, Const<2>>(
            &s_b.slice(off0, off0 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = vb0[0];
        b_lo[1] = vb0[1];
        b_hi[0] = vb0[2];
        b_hi[1] = vb0[3];
        let mut dp_lo = def.execute(&doa0, &b_lo, &zero_acc);
        let mut dp_hi = def.execute(&doa0, &b_hi, &zero_acc);

        let vb1 = def.load_matrix::<bf16, Const<2>>(
            &s_b.slice(off1, off1 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = vb1[0];
        b_lo[1] = vb1[1];
        b_hi[0] = vb1[2];
        b_hi[1] = vb1[3];
        mma_acc_inplace(&def, &doa1, &b_lo, &mut dp_lo);
        mma_acc_inplace(&def, &doa1, &b_hi, &mut dp_hi);

        let col0 = k_base + c0;
        let col1 = col0 + 1u32;
        let col2 = col0 + 8u32;
        let col3 = col0 + 9u32;

        let mut ds_v0 = Vector::<bf16, Const<2>>::new(zero_bf16);
        let mut ds_v1 = Vector::<bf16, Const<2>>::new(zero_bf16);
        let mut ds_v2 = Vector::<bf16, Const<2>>::new(zero_bf16);
        let mut ds_v3 = Vector::<bf16, Const<2>>::new(zero_bf16);

        // Col 0
        {
            let cu = col0 as usize;
            let mut p0_b = zero_bf16;
            let mut ds0_b = zero_bf16;
            let mut p1_b = zero_bf16;
            let mut ds1_b = zero_bf16;
            if col0 < n_u32 {
                let pad_v = f32::cast_from(pad_penalty[pad_base + cu]);
                if has_r0 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row0 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_lo[0][0] * scale + pad_v + pb_v;
                    let p = (sc - m_r0).exp() * inv_l_r0;
                    p0_b = bf16::cast_from(p);
                    ds0_b = bf16::cast_from(p * (dp_lo[0][0] - d_r0));
                }
                if has_r1 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row1 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_lo[1][0] * scale + pad_v + pb_v;
                    let p = (sc - m_r1).exp() * inv_l_r1;
                    p1_b = bf16::cast_from(p);
                    ds1_b = bf16::cast_from(p * (dp_lo[1][0] - d_r1));
                }
            }
            s_p[sm_row0 + cu] = p0_b;
            s_ds[sm_row0 + cu] = ds0_b;
            s_p[sm_row1 + cu] = p1_b;
            s_ds[sm_row1 + cu] = ds1_b;
            ds_v0[0] = ds0_b;
            ds_v1[0] = ds1_b;
        }
        // Col 1
        {
            let cu = col1 as usize;
            let mut p0_b = zero_bf16;
            let mut ds0_b = zero_bf16;
            let mut p1_b = zero_bf16;
            let mut ds1_b = zero_bf16;
            if col1 < n_u32 {
                let pad_v = f32::cast_from(pad_penalty[pad_base + cu]);
                if has_r0 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row0 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_lo[0][1] * scale + pad_v + pb_v;
                    let p = (sc - m_r0).exp() * inv_l_r0;
                    p0_b = bf16::cast_from(p);
                    ds0_b = bf16::cast_from(p * (dp_lo[0][1] - d_r0));
                }
                if has_r1 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row1 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_lo[1][1] * scale + pad_v + pb_v;
                    let p = (sc - m_r1).exp() * inv_l_r1;
                    p1_b = bf16::cast_from(p);
                    ds1_b = bf16::cast_from(p * (dp_lo[1][1] - d_r1));
                }
            }
            s_p[sm_row0 + cu] = p0_b;
            s_ds[sm_row0 + cu] = ds0_b;
            s_p[sm_row1 + cu] = p1_b;
            s_ds[sm_row1 + cu] = ds1_b;
            ds_v0[1] = ds0_b;
            ds_v1[1] = ds1_b;
        }
        // Col 2
        {
            let cu = col2 as usize;
            let mut p0_b = zero_bf16;
            let mut ds0_b = zero_bf16;
            let mut p1_b = zero_bf16;
            let mut ds1_b = zero_bf16;
            if col2 < n_u32 {
                let pad_v = f32::cast_from(pad_penalty[pad_base + cu]);
                if has_r0 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row0 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_hi[0][0] * scale + pad_v + pb_v;
                    let p = (sc - m_r0).exp() * inv_l_r0;
                    p0_b = bf16::cast_from(p);
                    ds0_b = bf16::cast_from(p * (dp_hi[0][0] - d_r0));
                }
                if has_r1 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row1 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_hi[1][0] * scale + pad_v + pb_v;
                    let p = (sc - m_r1).exp() * inv_l_r1;
                    p1_b = bf16::cast_from(p);
                    ds1_b = bf16::cast_from(p * (dp_hi[1][0] - d_r1));
                }
            }
            s_p[sm_row0 + cu] = p0_b;
            s_ds[sm_row0 + cu] = ds0_b;
            s_p[sm_row1 + cu] = p1_b;
            s_ds[sm_row1 + cu] = ds1_b;
            ds_v2[0] = ds0_b;
            ds_v3[0] = ds1_b;
        }
        // Col 3
        {
            let cu = col3 as usize;
            let mut p0_b = zero_bf16;
            let mut ds0_b = zero_bf16;
            let mut p1_b = zero_bf16;
            let mut ds1_b = zero_bf16;
            if col3 < n_u32 {
                let pad_v = f32::cast_from(pad_penalty[pad_base + cu]);
                if has_r0 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row0 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_hi[0][1] * scale + pad_v + pb_v;
                    let p = (sc - m_r0).exp() * inv_l_r0;
                    p0_b = bf16::cast_from(p);
                    ds0_b = bf16::cast_from(p * (dp_hi[0][1] - d_r0));
                }
                if has_r1 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row1 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_hi[1][1] * scale + pad_v + pb_v;
                    let p = (sc - m_r1).exp() * inv_l_r1;
                    p1_b = bf16::cast_from(p);
                    ds1_b = bf16::cast_from(p * (dp_hi[1][1] - d_r1));
                }
            }
            s_p[sm_row0 + cu] = p0_b;
            s_ds[sm_row0 + cu] = ds0_b;
            s_p[sm_row1 + cu] = p1_b;
            s_ds[sm_row1 + cu] = ds1_b;
            ds_v2[1] = ds0_b;
            ds_v3[1] = ds1_b;
        }

        if write_dq {
            dsa[0] = ds_v0;
            dsa[1] = ds_v1;
            dsa[2] = ds_v2;
            dsa[3] = ds_v3;
            let kt_off0 = ((k_base + ld_t_r_off) * 40u32 + ld_t_c_off) as usize;
            let kt0 = def.load_matrix::<bf16, Const<2>>(
                &s_a.slice(kt_off0, kt_off0 + 8usize),
                cmma::MatrixIdent::B,
                4usize,
                true,
            );
            b_lo[0] = kt0[0];
            b_lo[1] = kt0[1];
            b_hi[0] = kt0[2];
            b_hi[1] = kt0[3];
            mma_acc_inplace(&def, &dsa, &b_lo, &mut dq0);
            mma_acc_inplace(&def, &dsa, &b_hi, &mut dq1);

            let kt_off1 = kt_off0 + 16usize;
            let kt1 = def.load_matrix::<bf16, Const<2>>(
                &s_a.slice(kt_off1, kt_off1 + 8usize),
                cmma::MatrixIdent::B,
                4usize,
                true,
            );
            b_lo[0] = kt1[0];
            b_lo[1] = kt1[1];
            b_hi[0] = kt1[2];
            b_hi[1] = kt1[3];
            mma_acc_inplace(&def, &dsa, &b_lo, &mut dq2);
            mma_acc_inplace(&def, &dsa, &b_hi, &mut dq3);
        }
    }

    if write_dq {
        store_bf16_row_4tiles(d_q, q_base, qkv_row_stride, r0, n_u32, c0, 0usize, scale, &dq0, &dq1, &dq2, &dq3);
        store_bf16_row_4tiles(d_q, q_base, qkv_row_stride, r1, n_u32, c0, 1usize, scale, &dq0, &dq1, &dq2, &dq3);
    }

    // Phase 2: Overwrite s_a, s_b with Q, dO -> Tensor-Core dK = (dS^T @ Q)*scale & dV = P^T @ dO.
    let write_dk = (write_qkv_mask & 2u32) != 0u32;
    let write_dv = (write_qkv_mask & 4u32) != 0u32;
    if write_dk || write_dv {
        sync_cube();

        #[unroll]
        for ri in 0u32..16u32 {
            let r = warp_row_base + ri;
            let sm_idx = (r * 40u32 + lane) as usize;
            if r < n_u32 {
                let g_q = q_base + (r as usize) * qkv_row_stride + (lane as usize);
                let g_o = out_base + (r as usize) * out_row_stride + (lane as usize);
                s_a[sm_idx] = q[g_q];
                s_b[sm_idx] = d_out[g_o];
            } else {
                s_a[sm_idx] = zero_bf16;
                s_b[sm_idx] = zero_bf16;
            }
        }

        sync_cube();

        let j_base = warp_row_base;
        let mut dk0 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dk1 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dk2 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dk3 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dv0 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dv1 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dv2 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dv3 = Array::<Vector<f32, Const<2>>>::new(2usize);
        dk0[0] = zf2;
        dk0[1] = zf2;
        dk1[0] = zf2;
        dk1[1] = zf2;
        dk2[0] = zf2;
        dk2[1] = zf2;
        dk3[0] = zf2;
        dk3[1] = zf2;
        dv0[0] = zf2;
        dv0[1] = zf2;
        dv1[0] = zf2;
        dv1[1] = zf2;
        dv2[0] = zf2;
        dv2[1] = zf2;
        dv3[0] = zf2;
        dv3[1] = zf2;

        #[unroll]
        for it in 0u32..num_tiles {
            let i_base = it * 16u32;
            let mat_off = ((i_base + ld_k_r_off) as usize) * mat_stride + ((j_base + ld_k_c_off) as usize);
            let qdo_off0 = ((i_base + ld_t_r_off) * 40u32 + ld_t_c_off) as usize;
            let qdo_off1 = qdo_off0 + 16usize;

            if write_dk {
                let ds_t = def.load_matrix::<bf16, Const<2>>(
                    &s_ds.slice(mat_off, mat_off + 8usize),
                    cmma::MatrixIdent::A,
                    4usize,
                    true,
                );
                let qt0 = def.load_matrix::<bf16, Const<2>>(
                    &s_a.slice(qdo_off0, qdo_off0 + 8usize),
                    cmma::MatrixIdent::B,
                    4usize,
                    true,
                );
                b_lo[0] = qt0[0];
                b_lo[1] = qt0[1];
                b_hi[0] = qt0[2];
                b_hi[1] = qt0[3];
                mma_acc_inplace(&def, &ds_t, &b_lo, &mut dk0);
                mma_acc_inplace(&def, &ds_t, &b_hi, &mut dk1);

                let qt1 = def.load_matrix::<bf16, Const<2>>(
                    &s_a.slice(qdo_off1, qdo_off1 + 8usize),
                    cmma::MatrixIdent::B,
                    4usize,
                    true,
                );
                b_lo[0] = qt1[0];
                b_lo[1] = qt1[1];
                b_hi[0] = qt1[2];
                b_hi[1] = qt1[3];
                mma_acc_inplace(&def, &ds_t, &b_lo, &mut dk2);
                mma_acc_inplace(&def, &ds_t, &b_hi, &mut dk3);
            }

            if write_dv {
                let p_t = def.load_matrix::<bf16, Const<2>>(
                    &s_p.slice(mat_off, mat_off + 8usize),
                    cmma::MatrixIdent::A,
                    4usize,
                    true,
                );
                let dot0 = def.load_matrix::<bf16, Const<2>>(
                    &s_b.slice(qdo_off0, qdo_off0 + 8usize),
                    cmma::MatrixIdent::B,
                    4usize,
                    true,
                );
                b_lo[0] = dot0[0];
                b_lo[1] = dot0[1];
                b_hi[0] = dot0[2];
                b_hi[1] = dot0[3];
                mma_acc_inplace(&def, &p_t, &b_lo, &mut dv0);
                mma_acc_inplace(&def, &p_t, &b_hi, &mut dv1);

                let dot1 = def.load_matrix::<bf16, Const<2>>(
                    &s_b.slice(qdo_off1, qdo_off1 + 8usize),
                    cmma::MatrixIdent::B,
                    4usize,
                    true,
                );
                b_lo[0] = dot1[0];
                b_lo[1] = dot1[1];
                b_hi[0] = dot1[2];
                b_hi[1] = dot1[3];
                mma_acc_inplace(&def, &p_t, &b_lo, &mut dv2);
                mma_acc_inplace(&def, &p_t, &b_hi, &mut dv3);
            }
        }

        let one = f32::new(1.0_f32);
        if write_dk {
            if comptime!(packed_qkv) {
                store_bf16_row_4tiles(d_q, k_base, qkv_row_stride, r0, n_u32, c0, 0usize, scale, &dk0, &dk1, &dk2, &dk3);
                store_bf16_row_4tiles(d_q, k_base, qkv_row_stride, r1, n_u32, c0, 1usize, scale, &dk0, &dk1, &dk2, &dk3);
            } else {
                store_bf16_row_4tiles(d_k, k_base, qkv_row_stride, r0, n_u32, c0, 0usize, scale, &dk0, &dk1, &dk2, &dk3);
                store_bf16_row_4tiles(d_k, k_base, qkv_row_stride, r1, n_u32, c0, 1usize, scale, &dk0, &dk1, &dk2, &dk3);
            }
        }
        if write_dv {
            if comptime!(packed_qkv) {
                store_bf16_row_4tiles(d_q, v_base, qkv_row_stride, r0, n_u32, c0, 0usize, one, &dv0, &dv1, &dv2, &dv3);
                store_bf16_row_4tiles(d_q, v_base, qkv_row_stride, r1, n_u32, c0, 1usize, one, &dv0, &dv1, &dv2, &dv3);
            } else {
                store_bf16_row_4tiles(d_v, v_base, qkv_row_stride, r0, n_u32, c0, 0usize, one, &dv0, &dv1, &dv2, &dv3);
                store_bf16_row_4tiles(d_v, v_base, qkv_row_stride, r1, n_u32, c0, 1usize, one, &dv0, &dv1, &dv2, &dv3);
            }
        }
    }

    // Phase 3: Zero-atomic bank-conflict-free FP32 histogram for d_weff (s_ds is read-only).
    if comptime!(write_dweff) {
        if !(write_dk || write_dv) {
            sync_cube();
        }
        mma_bwd_phase3_dweff(
            &s_ds,
            &mut s_hist,
            pair_codes,
            packed_lut,
            d_weff,
            code_base,
            dweff_base,
            n,
            n_u32,
            pb_u32,
            max_code_i32,
            lane,
            warp_id,
            mat_stride,
            is_tactical,
            pb_gt_32,
            num_tiles,
            hist_warps,
        );
    }
}

/// Wave 36B: Aligned 32-bit `Vector<bf16, Const<2>>` I/O variant of `flash_fused_pair_attn_mma_bwd`
/// (halving global load/store instructions for Q, K, V, Out, dO, dQ, dK, dV while preserving
/// packed/unpacked row strides, guarded tail rows, and multi-warp Phase-3 `d_weff`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn flash_fused_pair_attn_mma_bwd_v2_w36b_kernel<W: Float>(
    q: &Array<Vector<bf16, Const<2>>>,
    k: &Array<Vector<bf16, Const<2>>>,
    v: &Array<Vector<bf16, Const<2>>>,
    pair_codes: &Array<i32>,
    w_eff: &Array<W>,
    packed_lut: &Array<u32>,
    pad_penalty: &Array<W>,
    out: &Array<Vector<bf16, Const<2>>>,
    lse: &Array<f32>,
    d_out: &Array<Vector<bf16, Const<2>>>,
    d_q: &mut Array<Vector<bf16, Const<2>>>,
    d_k: &mut Array<Vector<bf16, Const<2>>>,
    d_v: &mut Array<Vector<bf16, Const<2>>>,
    d_weff: &mut Array<W>,
    scale: f32,
    n_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    write_qkv_mask: u32,
    #[comptime] is_tactical: bool,
    #[comptime] pb_gt_32: bool,
    #[comptime] weff_per_batch: bool,
    #[comptime] write_dweff: bool,
    #[comptime] num_tiles: u32,
    #[comptime] hist_warps: u32,
    #[comptime] bnhd_layout: bool,
    #[comptime] packed_qkv: bool,
    #[define(W)] _aux_dtype: StorageType,
) {
    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    let mat_stride = comptime!((num_tiles * 16u32 + 8u32) as usize);
    let mut s_a =
        SharedMemory::<bf16>::new_aligned(comptime!((num_tiles as usize) * 16usize * 40usize), 16usize);
    let mut s_b =
        SharedMemory::<bf16>::new_aligned(comptime!((num_tiles as usize) * 16usize * 40usize), 16usize);
    let mut s_p = SharedMemory::<bf16>::new_aligned(
        comptime!((num_tiles as usize) * 16usize * mat_stride),
        16usize,
    );
    let mut s_ds = SharedMemory::<bf16>::new_aligned(
        comptime!((num_tiles as usize) * 16usize * mat_stride),
        16usize,
    );
    let mut s_weff = SharedMemory::<f32>::new(comptime!(if is_tactical {
        32usize
    } else {
        64usize
    }));
    let mut s_hist = SharedMemory::<f32>::new(comptime!(if !write_dweff {
        1usize
    } else if pb_gt_32 {
        (hist_warps as usize) * 2048usize
    } else {
        (hist_warps as usize) * 1024usize
    }));

    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let d_model_v2 = n_heads * 16usize;
    let out_row_stride_v2 = if comptime!(bnhd_layout) {
        d_model_v2
    } else {
        usize::new(16i64)
    };
    let out_base_v2 = if comptime!(bnhd_layout) {
        (batch_idx as usize) * n * out_row_stride_v2 + (head_idx as usize) * 16usize
    } else {
        (bh_idx as usize) * n * 16usize
    };
    let qkv_row_stride_v2 = if comptime!(packed_qkv) {
        d_model_v2 * 3usize
    } else {
        out_row_stride_v2
    };
    let q_base_v2 = if comptime!(packed_qkv) {
        (batch_idx as usize) * n * qkv_row_stride_v2 + (head_idx as usize) * 16usize
    } else {
        out_base_v2
    };
    let k_base_v2 = if comptime!(packed_qkv) {
        q_base_v2 + d_model_v2
    } else {
        q_base_v2
    };
    let v_base_v2 = if comptime!(packed_qkv) {
        q_base_v2 + d_model_v2 * 2usize
    } else {
        q_base_v2
    };
    let code_base = (batch_idx as usize) * n * n;
    let weff_base = if comptime!(weff_per_batch) {
        (bh_idx as usize) * pb
    } else {
        (head_idx as usize) * pb
    };
    let dweff_base = (bh_idx as usize) * pb;
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * n * 2usize;
    let max_code_i32 = if comptime!(is_tactical) {
        i32::new(2303i64)
    } else {
        (pb_u32 - 1u32) as i32
    };

    let zero = f32::new(0.0_f32);
    let zero_bf16 = bf16::cast_from(zero);

    // Phase 1 cooperative load: K -> s_a, V -> s_b (8 x coalesced 32-bit bf16x2 loads/warp), w_eff -> s_weff.
    let warp_row_base = warp_id * 16u32;
    let hw = lane >> 4u32;
    let col_v2 = lane & 15u32;
    let col_bf16 = col_v2 << 1u32;
    #[unroll]
    for bi in 0u32..8u32 {
        let r = warp_row_base + (bi << 1u32) + hw;
        let sm_idx = (r * 40u32 + col_bf16) as usize;
        if r < n_u32 {
            let r_off_v2 = (r as usize) * qkv_row_stride_v2 + (col_v2 as usize);
            let kv = if comptime!(packed_qkv) {
                q[k_base_v2 + r_off_v2]
            } else {
                k[k_base_v2 + r_off_v2]
            };
            let vv = if comptime!(packed_qkv) {
                q[v_base_v2 + r_off_v2]
            } else {
                v[v_base_v2 + r_off_v2]
            };
            s_a[sm_idx] = kv[0];
            s_a[sm_idx + 1usize] = kv[1];
            s_b[sm_idx] = vv[0];
            s_b[sm_idx + 1usize] = vv[1];
        } else {
            s_a[sm_idx] = zero_bf16;
            s_a[sm_idx + 1usize] = zero_bf16;
            s_b[sm_idx] = zero_bf16;
            s_b[sm_idx + 1usize] = zero_bf16;
        }
    }
    if warp_id == 0u32 {
        if lane < pb_u32 {
            s_weff[lane as usize] = f32::cast_from(w_eff[weff_base + (lane as usize)]);
        }
        if comptime!(!is_tactical) {
            let l1 = lane + 32u32;
            if l1 < pb_u32 {
                s_weff[l1 as usize] = f32::cast_from(w_eff[weff_base + (l1 as usize)]);
            }
        }
    }

    let g = lane >> 2u32;
    let t = lane & 3u32;
    let c0 = t * 2u32;
    let r0 = warp_row_base + g;
    let r1 = r0 + 8u32;
    let has_r0 = r0 < n_u32;
    let has_r1 = r1 < n_u32;

    // Load Q, dO A-fragments (4 x 32-bit bf16x2 loads/frag) & compute D_i = sum_d(O[i, d] * dO[i, d]).
    let qa0 = load_bf16x2_frag_a(q, q_base_v2, qkv_row_stride_v2, r0, r1, n_u32, t, 0usize);
    let qa1 = load_bf16x2_frag_a(q, q_base_v2, qkv_row_stride_v2, r0, r1, n_u32, t, 8usize);
    let doa0 = load_bf16x2_frag_a(d_out, out_base_v2, out_row_stride_v2, r0, r1, n_u32, t, 0usize);
    let doa1 = load_bf16x2_frag_a(d_out, out_base_v2, out_row_stride_v2, r0, r1, n_u32, t, 8usize);

    let mut d_r0 = zero;
    if has_r0 {
        let row0 = out_base_v2 + (r0 as usize) * out_row_stride_v2;
        let tu = t as usize;
        let o0 = out[row0 + tu];
        let o1 = out[row0 + tu + 4usize];
        let o2 = out[row0 + tu + 8usize];
        let o3 = out[row0 + tu + 12usize];
        d_r0 = f32::cast_from(o0[0]) * f32::cast_from(doa0[0][0])
            + f32::cast_from(o0[1]) * f32::cast_from(doa0[0][1])
            + f32::cast_from(o1[0]) * f32::cast_from(doa0[2][0])
            + f32::cast_from(o1[1]) * f32::cast_from(doa0[2][1])
            + f32::cast_from(o2[0]) * f32::cast_from(doa1[0][0])
            + f32::cast_from(o2[1]) * f32::cast_from(doa1[0][1])
            + f32::cast_from(o3[0]) * f32::cast_from(doa1[2][0])
            + f32::cast_from(o3[1]) * f32::cast_from(doa1[2][1]);
    }
    d_r0 += plane_shuffle_xor(d_r0, 2u32);
    d_r0 += plane_shuffle_xor(d_r0, 1u32);

    let mut d_r1 = zero;
    if has_r1 {
        let row1 = out_base_v2 + (r1 as usize) * out_row_stride_v2;
        let tu = t as usize;
        let o0 = out[row1 + tu];
        let o1 = out[row1 + tu + 4usize];
        let o2 = out[row1 + tu + 8usize];
        let o3 = out[row1 + tu + 12usize];
        d_r1 = f32::cast_from(o0[0]) * f32::cast_from(doa0[1][0])
            + f32::cast_from(o0[1]) * f32::cast_from(doa0[1][1])
            + f32::cast_from(o1[0]) * f32::cast_from(doa0[3][0])
            + f32::cast_from(o1[1]) * f32::cast_from(doa0[3][1])
            + f32::cast_from(o2[0]) * f32::cast_from(doa1[1][0])
            + f32::cast_from(o2[1]) * f32::cast_from(doa1[1][1])
            + f32::cast_from(o3[0]) * f32::cast_from(doa1[3][0])
            + f32::cast_from(o3[1]) * f32::cast_from(doa1[3][1]);
    }
    d_r1 += plane_shuffle_xor(d_r1, 2u32);
    d_r1 += plane_shuffle_xor(d_r1, 1u32);

    let mut m_r0 = zero;
    let mut inv_l_r0 = zero;
    if has_r0 {
        let idx = lse_base + (r0 as usize) * 2usize;
        m_r0 = lse[idx];
        inv_l_r0 = lse[idx + 1usize];
    }
    let mut m_r1 = zero;
    let mut inv_l_r1 = zero;
    if has_r1 {
        let idx = lse_base + (r1 as usize) * 2usize;
        m_r1 = lse[idx];
        inv_l_r1 = lse[idx + 1usize];
    }

    sync_cube();

    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let sub_lane = lane & 7u32;
    let nth = lane >> 3u32;
    let ld_k_r_off = (nth >> 1u32) * 8u32 + sub_lane;
    let ld_k_c_off = (nth & 1u32) * 8u32;
    let ld_t_r_off = (nth & 1u32) * 8u32 + sub_lane;
    let ld_t_c_off = (nth >> 1u32) * 8u32;

    let zf2 = Vector::<f32, Const<2>>::new(zero);
    let mut zero_acc = Array::<Vector<f32, Const<2>>>::new(2usize);
    zero_acc[0] = zf2;
    zero_acc[1] = zf2;

    let mut b_lo = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut b_hi = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut dsa = Array::<Vector<bf16, Const<2>>>::new(4usize);

    let write_dq = (write_qkv_mask & 1u32) != 0u32;
    let mut dq0 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut dq1 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut dq2 = Array::<Vector<f32, Const<2>>>::new(2usize);
    let mut dq3 = Array::<Vector<f32, Const<2>>>::new(2usize);
    dq0[0] = zf2;
    dq0[1] = zf2;
    dq1[0] = zf2;
    dq1[1] = zf2;
    dq2[0] = zf2;
    dq2[1] = zf2;
    dq3[0] = zf2;
    dq3[1] = zf2;

    let code_row0 = code_base + (r0 as usize) * n;
    let code_row1 = code_base + (r1 as usize) * n;
    let sm_row0 = (r0 as usize) * mat_stride;
    let sm_row1 = (r1 as usize) * mat_stride;

    // Phase 1: Recompute S = Q@K^T & dP = dO@V^T, store P/dS to SMEM, accumulate dQ = dS@K.
    #[unroll]
    for kt in 0u32..num_tiles {
        let k_base = kt * 16u32;
        let off0 = ((k_base + ld_k_r_off) * 40u32 + ld_k_c_off) as usize;
        let off1 = off0 + 16usize;

        let kb0 = def.load_matrix::<bf16, Const<2>>(
            &s_a.slice(off0, off0 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = kb0[0];
        b_lo[1] = kb0[1];
        b_hi[0] = kb0[2];
        b_hi[1] = kb0[3];
        let mut s_lo = def.execute(&qa0, &b_lo, &zero_acc);
        let mut s_hi = def.execute(&qa0, &b_hi, &zero_acc);

        let kb1 = def.load_matrix::<bf16, Const<2>>(
            &s_a.slice(off1, off1 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = kb1[0];
        b_lo[1] = kb1[1];
        b_hi[0] = kb1[2];
        b_hi[1] = kb1[3];
        mma_acc_inplace(&def, &qa1, &b_lo, &mut s_lo);
        mma_acc_inplace(&def, &qa1, &b_hi, &mut s_hi);

        let vb0 = def.load_matrix::<bf16, Const<2>>(
            &s_b.slice(off0, off0 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = vb0[0];
        b_lo[1] = vb0[1];
        b_hi[0] = vb0[2];
        b_hi[1] = vb0[3];
        let mut dp_lo = def.execute(&doa0, &b_lo, &zero_acc);
        let mut dp_hi = def.execute(&doa0, &b_hi, &zero_acc);

        let vb1 = def.load_matrix::<bf16, Const<2>>(
            &s_b.slice(off1, off1 + 8usize),
            cmma::MatrixIdent::B,
            4usize,
            false,
        );
        b_lo[0] = vb1[0];
        b_lo[1] = vb1[1];
        b_hi[0] = vb1[2];
        b_hi[1] = vb1[3];
        mma_acc_inplace(&def, &doa1, &b_lo, &mut dp_lo);
        mma_acc_inplace(&def, &doa1, &b_hi, &mut dp_hi);

        let col0 = k_base + c0;
        let col1 = col0 + 1u32;
        let col2 = col0 + 8u32;
        let col3 = col0 + 9u32;

        let mut ds_v0 = Vector::<bf16, Const<2>>::new(zero_bf16);
        let mut ds_v1 = Vector::<bf16, Const<2>>::new(zero_bf16);
        let mut ds_v2 = Vector::<bf16, Const<2>>::new(zero_bf16);
        let mut ds_v3 = Vector::<bf16, Const<2>>::new(zero_bf16);

        // Col 0
        {
            let cu = col0 as usize;
            let mut p0_b = zero_bf16;
            let mut ds0_b = zero_bf16;
            let mut p1_b = zero_bf16;
            let mut ds1_b = zero_bf16;
            if col0 < n_u32 {
                let pad_v = f32::cast_from(pad_penalty[pad_base + cu]);
                if has_r0 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row0 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_lo[0][0] * scale + pad_v + pb_v;
                    let p = (sc - m_r0).exp() * inv_l_r0;
                    p0_b = bf16::cast_from(p);
                    ds0_b = bf16::cast_from(p * (dp_lo[0][0] - d_r0));
                }
                if has_r1 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row1 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_lo[1][0] * scale + pad_v + pb_v;
                    let p = (sc - m_r1).exp() * inv_l_r1;
                    p1_b = bf16::cast_from(p);
                    ds1_b = bf16::cast_from(p * (dp_lo[1][0] - d_r1));
                }
            }
            s_p[sm_row0 + cu] = p0_b;
            s_ds[sm_row0 + cu] = ds0_b;
            s_p[sm_row1 + cu] = p1_b;
            s_ds[sm_row1 + cu] = ds1_b;
            ds_v0[0] = ds0_b;
            ds_v1[0] = ds1_b;
        }
        // Col 1
        {
            let cu = col1 as usize;
            let mut p0_b = zero_bf16;
            let mut ds0_b = zero_bf16;
            let mut p1_b = zero_bf16;
            let mut ds1_b = zero_bf16;
            if col1 < n_u32 {
                let pad_v = f32::cast_from(pad_penalty[pad_base + cu]);
                if has_r0 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row0 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_lo[0][1] * scale + pad_v + pb_v;
                    let p = (sc - m_r0).exp() * inv_l_r0;
                    p0_b = bf16::cast_from(p);
                    ds0_b = bf16::cast_from(p * (dp_lo[0][1] - d_r0));
                }
                if has_r1 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row1 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_lo[1][1] * scale + pad_v + pb_v;
                    let p = (sc - m_r1).exp() * inv_l_r1;
                    p1_b = bf16::cast_from(p);
                    ds1_b = bf16::cast_from(p * (dp_lo[1][1] - d_r1));
                }
            }
            s_p[sm_row0 + cu] = p0_b;
            s_ds[sm_row0 + cu] = ds0_b;
            s_p[sm_row1 + cu] = p1_b;
            s_ds[sm_row1 + cu] = ds1_b;
            ds_v0[1] = ds0_b;
            ds_v1[1] = ds1_b;
        }
        // Col 2
        {
            let cu = col2 as usize;
            let mut p0_b = zero_bf16;
            let mut ds0_b = zero_bf16;
            let mut p1_b = zero_bf16;
            let mut ds1_b = zero_bf16;
            if col2 < n_u32 {
                let pad_v = f32::cast_from(pad_penalty[pad_base + cu]);
                if has_r0 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row0 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_hi[0][0] * scale + pad_v + pb_v;
                    let p = (sc - m_r0).exp() * inv_l_r0;
                    p0_b = bf16::cast_from(p);
                    ds0_b = bf16::cast_from(p * (dp_hi[0][0] - d_r0));
                }
                if has_r1 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row1 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_hi[1][0] * scale + pad_v + pb_v;
                    let p = (sc - m_r1).exp() * inv_l_r1;
                    p1_b = bf16::cast_from(p);
                    ds1_b = bf16::cast_from(p * (dp_hi[1][0] - d_r1));
                }
            }
            s_p[sm_row0 + cu] = p0_b;
            s_ds[sm_row0 + cu] = ds0_b;
            s_p[sm_row1 + cu] = p1_b;
            s_ds[sm_row1 + cu] = ds1_b;
            ds_v2[0] = ds0_b;
            ds_v3[0] = ds1_b;
        }
        // Col 3
        {
            let cu = col3 as usize;
            let mut p0_b = zero_bf16;
            let mut ds0_b = zero_bf16;
            let mut p1_b = zero_bf16;
            let mut ds1_b = zero_bf16;
            if col3 < n_u32 {
                let pad_v = f32::cast_from(pad_penalty[pad_base + cu]);
                if has_r0 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row0 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_hi[0][1] * scale + pad_v + pb_v;
                    let p = (sc - m_r0).exp() * inv_l_r0;
                    p0_b = bf16::cast_from(p);
                    ds0_b = bf16::cast_from(p * (dp_hi[0][1] - d_r0));
                }
                if has_r1 {
                    let pb_v = eval_pair_bias_smem(
                        pair_codes[code_row1 + cu],
                        max_code_i32,
                        packed_lut,
                        &s_weff,
                        is_tactical,
                    );
                    let sc = s_hi[1][1] * scale + pad_v + pb_v;
                    let p = (sc - m_r1).exp() * inv_l_r1;
                    p1_b = bf16::cast_from(p);
                    ds1_b = bf16::cast_from(p * (dp_hi[1][1] - d_r1));
                }
            }
            s_p[sm_row0 + cu] = p0_b;
            s_ds[sm_row0 + cu] = ds0_b;
            s_p[sm_row1 + cu] = p1_b;
            s_ds[sm_row1 + cu] = ds1_b;
            ds_v2[1] = ds0_b;
            ds_v3[1] = ds1_b;
        }

        if write_dq {
            dsa[0] = ds_v0;
            dsa[1] = ds_v1;
            dsa[2] = ds_v2;
            dsa[3] = ds_v3;
            let kt_off0 = ((k_base + ld_t_r_off) * 40u32 + ld_t_c_off) as usize;
            let kt0 = def.load_matrix::<bf16, Const<2>>(
                &s_a.slice(kt_off0, kt_off0 + 8usize),
                cmma::MatrixIdent::B,
                4usize,
                true,
            );
            b_lo[0] = kt0[0];
            b_lo[1] = kt0[1];
            b_hi[0] = kt0[2];
            b_hi[1] = kt0[3];
            mma_acc_inplace(&def, &dsa, &b_lo, &mut dq0);
            mma_acc_inplace(&def, &dsa, &b_hi, &mut dq1);

            let kt_off1 = kt_off0 + 16usize;
            let kt1 = def.load_matrix::<bf16, Const<2>>(
                &s_a.slice(kt_off1, kt_off1 + 8usize),
                cmma::MatrixIdent::B,
                4usize,
                true,
            );
            b_lo[0] = kt1[0];
            b_lo[1] = kt1[1];
            b_hi[0] = kt1[2];
            b_hi[1] = kt1[3];
            mma_acc_inplace(&def, &dsa, &b_lo, &mut dq2);
            mma_acc_inplace(&def, &dsa, &b_hi, &mut dq3);
        }
    }

    if write_dq {
        store_bf16x2_row_4tiles(d_q, q_base_v2, qkv_row_stride_v2, r0, n_u32, t, 0usize, scale, &dq0, &dq1, &dq2, &dq3);
        store_bf16x2_row_4tiles(d_q, q_base_v2, qkv_row_stride_v2, r1, n_u32, t, 1usize, scale, &dq0, &dq1, &dq2, &dq3);
    }

    // Phase 2: Overwrite s_a, s_b with Q, dO (8 x 32-bit bf16x2 loads/warp) -> dK & dV.
    let write_dk = (write_qkv_mask & 2u32) != 0u32;
    let write_dv = (write_qkv_mask & 4u32) != 0u32;
    if write_dk || write_dv {
        sync_cube();

        #[unroll]
        for bi in 0u32..8u32 {
            let r = warp_row_base + (bi << 1u32) + hw;
            let sm_idx = (r * 40u32 + col_bf16) as usize;
            if r < n_u32 {
                let qv = q[q_base_v2 + (r as usize) * qkv_row_stride_v2 + (col_v2 as usize)];
                let dov = d_out[out_base_v2 + (r as usize) * out_row_stride_v2 + (col_v2 as usize)];
                s_a[sm_idx] = qv[0];
                s_a[sm_idx + 1usize] = qv[1];
                s_b[sm_idx] = dov[0];
                s_b[sm_idx + 1usize] = dov[1];
            } else {
                s_a[sm_idx] = zero_bf16;
                s_a[sm_idx + 1usize] = zero_bf16;
                s_b[sm_idx] = zero_bf16;
                s_b[sm_idx + 1usize] = zero_bf16;
            }
        }

        sync_cube();

        let j_base = warp_row_base;
        let mut dk0 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dk1 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dk2 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dk3 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dv0 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dv1 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dv2 = Array::<Vector<f32, Const<2>>>::new(2usize);
        let mut dv3 = Array::<Vector<f32, Const<2>>>::new(2usize);
        dk0[0] = zf2;
        dk0[1] = zf2;
        dk1[0] = zf2;
        dk1[1] = zf2;
        dk2[0] = zf2;
        dk2[1] = zf2;
        dk3[0] = zf2;
        dk3[1] = zf2;
        dv0[0] = zf2;
        dv0[1] = zf2;
        dv1[0] = zf2;
        dv1[1] = zf2;
        dv2[0] = zf2;
        dv2[1] = zf2;
        dv3[0] = zf2;
        dv3[1] = zf2;

        #[unroll]
        for it in 0u32..num_tiles {
            let i_base = it * 16u32;
            let mat_off = ((i_base + ld_k_r_off) as usize) * mat_stride + ((j_base + ld_k_c_off) as usize);
            let qdo_off0 = ((i_base + ld_t_r_off) * 40u32 + ld_t_c_off) as usize;
            let qdo_off1 = qdo_off0 + 16usize;

            if write_dk {
                let ds_t = def.load_matrix::<bf16, Const<2>>(
                    &s_ds.slice(mat_off, mat_off + 8usize),
                    cmma::MatrixIdent::A,
                    4usize,
                    true,
                );
                let qt0 = def.load_matrix::<bf16, Const<2>>(
                    &s_a.slice(qdo_off0, qdo_off0 + 8usize),
                    cmma::MatrixIdent::B,
                    4usize,
                    true,
                );
                b_lo[0] = qt0[0];
                b_lo[1] = qt0[1];
                b_hi[0] = qt0[2];
                b_hi[1] = qt0[3];
                mma_acc_inplace(&def, &ds_t, &b_lo, &mut dk0);
                mma_acc_inplace(&def, &ds_t, &b_hi, &mut dk1);

                let qt1 = def.load_matrix::<bf16, Const<2>>(
                    &s_a.slice(qdo_off1, qdo_off1 + 8usize),
                    cmma::MatrixIdent::B,
                    4usize,
                    true,
                );
                b_lo[0] = qt1[0];
                b_lo[1] = qt1[1];
                b_hi[0] = qt1[2];
                b_hi[1] = qt1[3];
                mma_acc_inplace(&def, &ds_t, &b_lo, &mut dk2);
                mma_acc_inplace(&def, &ds_t, &b_hi, &mut dk3);
            }

            if write_dv {
                let p_t = def.load_matrix::<bf16, Const<2>>(
                    &s_p.slice(mat_off, mat_off + 8usize),
                    cmma::MatrixIdent::A,
                    4usize,
                    true,
                );
                let dot0 = def.load_matrix::<bf16, Const<2>>(
                    &s_b.slice(qdo_off0, qdo_off0 + 8usize),
                    cmma::MatrixIdent::B,
                    4usize,
                    true,
                );
                b_lo[0] = dot0[0];
                b_lo[1] = dot0[1];
                b_hi[0] = dot0[2];
                b_hi[1] = dot0[3];
                mma_acc_inplace(&def, &p_t, &b_lo, &mut dv0);
                mma_acc_inplace(&def, &p_t, &b_hi, &mut dv1);

                let dot1 = def.load_matrix::<bf16, Const<2>>(
                    &s_b.slice(qdo_off1, qdo_off1 + 8usize),
                    cmma::MatrixIdent::B,
                    4usize,
                    true,
                );
                b_lo[0] = dot1[0];
                b_lo[1] = dot1[1];
                b_hi[0] = dot1[2];
                b_hi[1] = dot1[3];
                mma_acc_inplace(&def, &p_t, &b_lo, &mut dv2);
                mma_acc_inplace(&def, &p_t, &b_hi, &mut dv3);
            }
        }

        let one = f32::new(1.0_f32);
        if write_dk {
            if comptime!(packed_qkv) {
                store_bf16x2_row_4tiles(d_q, k_base_v2, qkv_row_stride_v2, r0, n_u32, t, 0usize, scale, &dk0, &dk1, &dk2, &dk3);
                store_bf16x2_row_4tiles(d_q, k_base_v2, qkv_row_stride_v2, r1, n_u32, t, 1usize, scale, &dk0, &dk1, &dk2, &dk3);
            } else {
                store_bf16x2_row_4tiles(d_k, k_base_v2, qkv_row_stride_v2, r0, n_u32, t, 0usize, scale, &dk0, &dk1, &dk2, &dk3);
                store_bf16x2_row_4tiles(d_k, k_base_v2, qkv_row_stride_v2, r1, n_u32, t, 1usize, scale, &dk0, &dk1, &dk2, &dk3);
            }
        }
        if write_dv {
            if comptime!(packed_qkv) {
                store_bf16x2_row_4tiles(d_q, v_base_v2, qkv_row_stride_v2, r0, n_u32, t, 0usize, one, &dv0, &dv1, &dv2, &dv3);
                store_bf16x2_row_4tiles(d_q, v_base_v2, qkv_row_stride_v2, r1, n_u32, t, 1usize, one, &dv0, &dv1, &dv2, &dv3);
            } else {
                store_bf16x2_row_4tiles(d_v, v_base_v2, qkv_row_stride_v2, r0, n_u32, t, 0usize, one, &dv0, &dv1, &dv2, &dv3);
                store_bf16x2_row_4tiles(d_v, v_base_v2, qkv_row_stride_v2, r1, n_u32, t, 1usize, one, &dv0, &dv1, &dv2, &dv3);
            }
        }
    }

    // Phase 3: Zero-atomic bank-conflict-free FP32 histogram for d_weff (s_ds is read-only).
    if comptime!(write_dweff) {
        if !(write_dk || write_dv) {
            sync_cube();
        }
        mma_bwd_phase3_dweff(
            &s_ds,
            &mut s_hist,
            pair_codes,
            packed_lut,
            d_weff,
            code_base,
            dweff_base,
            n,
            n_u32,
            pb_u32,
            max_code_i32,
            lane,
            warp_id,
            mat_stride,
            is_tactical,
            pb_gt_32,
            num_tiles,
            hist_warps,
        );
    }
}

#[derive(Debug)]
struct FlashFusedPairFwdOp {
    q: TensorIr,
    k: TensorIr,
    v: TensorIr,
    pair_codes: TensorIr,
    w_eff: TensorIr,
    pad_penalty: TensorIr,
    out: TensorIr,
    lse: Option<TensorIr>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    bnhd_layout: bool,
}

impl Operation<CudaRt> for FlashFusedPairFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let q = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.q));
        let k = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.k));
        let v = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.v));
        let pair_codes = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.pair_codes));
        let w_eff = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w_eff));
        let pad = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.pad_penalty));

        let q_dtype = q.dtype;
        let w_dtype = w_eff.dtype;
        debug_assert_eq!(k.dtype, q_dtype);
        debug_assert_eq!(v.dtype, q_dtype);
        debug_assert_eq!(pad.dtype, w_dtype);

        let out_shape = self.out.shape.clone();
        let n = out_shape[1];
        let batch = if self.bnhd_layout {
            out_shape[0]
        } else {
            out_shape[0] / self.n_heads
        };
        let pb = self.w_eff.shape[2];

        let out = empty_device_contiguous_dtype(
            q.client.clone(),
            q.device.clone(),
            out_shape,
            q_dtype,
        );
        let lse_tensor = self.lse.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                q.client.clone(),
                q.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });

        if batch > 0 && self.n_heads > 0 && n > 0 && pb > 0 {
            let save_lse = lse_tensor.is_some();
            let n_tile: u32 = if n <= 16 {
                0
            } else if n <= 32 {
                1
            } else {
                2
            };
            let packed_lut = get_or_init_packed_tactical_lut(&q.client, &q.device);
            let lse_arg = match lse_tensor {
                Some(ref l) => l.clone().into_array_arg(),
                None => get_or_init_dummy_scalar(&q.client, &q.device, DType::F32)
                    .into_array_arg(),
            };
            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            if q_dtype == DType::BF16
                && cmma_flash_pair_bias_fwd_enabled()
                && client_supports_bf16_mma(&out.client)
            {
                let num_tiles = n.div_ceil(16) as u32;
                let cube_dim = CubeDim::new_2d(32, num_tiles);
                #[cfg(not(test))]
                unsafe {
                    flash_fused_pair_attn_mma_fwd_v2_w38c_kernel::launch_unchecked(
                        &out.client,
                        cube_count,
                        cube_dim,
                        q.into_array_arg(),
                        k.into_array_arg(),
                        v.into_array_arg(),
                        pair_codes.into_array_arg(),
                        w_eff.into_array_arg(),
                        packed_lut.into_array_arg(),
                        pad.into_array_arg(),
                        out.clone().into_array_arg(),
                        lse_arg,
                        self.scale,
                        n as u32,
                        self.n_heads as u32,
                        pb as u32,
                        self.is_tactical,
                        self.weff_per_batch,
                        save_lse,
                        num_tiles,
                        self.bnhd_layout,
                        false,
                        w_dtype.into(),
                    );
                }
                #[cfg(test)]
                if wave38c_fwd_bf16x2_io_enabled() {
                    unsafe {
                        flash_fused_pair_attn_mma_fwd_v2_w38c_kernel::launch_unchecked(
                            &out.client,
                            cube_count,
                            cube_dim,
                            q.into_array_arg(),
                            k.into_array_arg(),
                            v.into_array_arg(),
                            pair_codes.into_array_arg(),
                            w_eff.into_array_arg(),
                            packed_lut.into_array_arg(),
                            pad.into_array_arg(),
                            out.clone().into_array_arg(),
                            lse_arg,
                            self.scale,
                            n as u32,
                            self.n_heads as u32,
                            pb as u32,
                            self.is_tactical,
                            self.weff_per_batch,
                            save_lse,
                            num_tiles,
                            self.bnhd_layout,
                            false,
                            w_dtype.into(),
                        );
                    }
                } else {
                    unsafe {
                        flash_fused_pair_attn_mma_fwd_kernel::launch_unchecked(
                            &out.client,
                            cube_count,
                            cube_dim,
                            q.into_array_arg(),
                            k.into_array_arg(),
                            v.into_array_arg(),
                            pair_codes.into_array_arg(),
                            w_eff.into_array_arg(),
                            packed_lut.into_array_arg(),
                            pad.into_array_arg(),
                            out.clone().into_array_arg(),
                            lse_arg,
                            self.scale,
                            n as u32,
                            self.n_heads as u32,
                            pb as u32,
                            self.is_tactical,
                            self.weff_per_batch,
                            save_lse,
                            num_tiles,
                            self.bnhd_layout,
                            false,
                            w_dtype.into(),
                        );
                    }
                }
            } else {
                let cube_dim = CubeDim::new_2d(32, 8);
                unsafe {
                    flash_fused_pair_attn_fwd_kernel::launch_unchecked(
                        &out.client,
                        cube_count,
                        cube_dim,
                        q.into_array_arg(),
                        k.into_array_arg(),
                        v.into_array_arg(),
                        pair_codes.into_array_arg(),
                        w_eff.into_array_arg(),
                        packed_lut.into_array_arg(),
                        pad.into_array_arg(),
                        out.clone().into_array_arg(),
                        lse_arg,
                        self.scale,
                        n as u32,
                        self.n_heads as u32,
                        pb as u32,
                        self.is_tactical,
                        self.weff_per_batch,
                        save_lse,
                        n_tile,
                        self.bnhd_layout,
                        false,
                        q_dtype.into(),
                        w_dtype.into(),
                    );
                }
            }
        }

        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
        if let (Some(lse_ir), Some(lse_t)) = (&self.lse, lse_tensor) {
            handles.register_float_tensor::<InnerCuda>(&lse_ir.id, lse_t);
        }
    }
}

#[derive(Debug)]
struct FlashFusedPairBwdOp {
    q: TensorIr,
    k: TensorIr,
    v: TensorIr,
    pair_codes: TensorIr,
    w_eff: TensorIr,
    pad_penalty: TensorIr,
    out: TensorIr,
    lse: TensorIr,
    d_out: TensorIr,
    d_q: Option<TensorIr>,
    d_k: Option<TensorIr>,
    d_v: Option<TensorIr>,
    d_weff: Option<TensorIr>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    bnhd_layout: bool,
}

impl Operation<CudaRt> for FlashFusedPairBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let q = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.q));
        let k = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.k));
        let v = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.v));
        let pair_codes = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.pair_codes));
        let w_eff = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w_eff));
        let pad = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.pad_penalty));
        let out = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.out));
        let lse = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.lse));
        let d_out = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.d_out));

        let q_dtype = q.dtype;
        let w_dtype = w_eff.dtype;
        debug_assert_eq!(d_out.dtype, q_dtype);
        debug_assert_eq!(out.dtype, q_dtype);
        debug_assert_eq!(pad.dtype, w_dtype);

        let q_shape = self.q.shape.clone();
        let n = q_shape[1];
        let batch = if self.bnhd_layout {
            q_shape[0]
        } else {
            q_shape[0] / self.n_heads
        };
        let pb = self.w_eff.shape[2];

        let make_out = |ir: &Option<TensorIr>, dt: DType| {
            ir.as_ref().map(|t| {
                empty_device_contiguous_dtype(
                    q.client.clone(),
                    q.device.clone(),
                    t.shape.clone(),
                    dt,
                )
            })
        };
        let dq_t = make_out(&self.d_q, q_dtype);
        let dk_t = make_out(&self.d_k, q_dtype);
        let dv_t = make_out(&self.d_v, q_dtype);
        let dweff_t = make_out(&self.d_weff, w_dtype);

        let dummy = |dt: DType| {
            empty_device_contiguous_dtype(q.client.clone(), q.device.clone(), Shape::from([2]), dt)
        };

        if batch > 0 && self.n_heads > 0 && n > 0 && pb > 0 {
            let write_dweff = dweff_t.is_some();
            let pb_gt_32 = pb > 32;
            let n_tile: u32 = if n <= 16 {
                0
            } else if n <= 32 {
                1
            } else {
                2
            };
            let write_qkv_mask = u32::from(dq_t.is_some())
                | (u32::from(dk_t.is_some()) << 1)
                | (u32::from(dv_t.is_some()) << 2);

            let packed_lut = get_or_init_packed_tactical_lut(&q.client, &q.device);
            let dq_arg = dq_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy(q_dtype).into_array_arg());
            let dk_arg = dk_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy(q_dtype).into_array_arg());
            let dv_arg = dv_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy(q_dtype).into_array_arg());
            let dweff_arg = dweff_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy(w_dtype).into_array_arg());

            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            if q_dtype == DType::BF16
                && cmma_flash_pair_bias_bwd_enabled()
                && client_supports_bf16_mma(&q.client)
            {
                let num_tiles = n.div_ceil(16) as u32;
                let max_hw = wave36b_bwd_max_hist_warps();
                let max_hw = if pb_gt_32 { max_hw.min(2) } else { max_hw };
                let hist_warps = num_tiles.min(max_hw).max(1);
                let cube_dim = CubeDim::new_2d(32, num_tiles);
                #[cfg(not(test))]
                unsafe {
                    flash_fused_pair_attn_mma_bwd_v2_w36b_kernel::launch_unchecked(
                        &q.client,
                        cube_count,
                        cube_dim,
                        q.clone().into_array_arg(),
                        k.into_array_arg(),
                        v.into_array_arg(),
                        pair_codes.into_array_arg(),
                        w_eff.into_array_arg(),
                        packed_lut.into_array_arg(),
                        pad.into_array_arg(),
                        out.into_array_arg(),
                        lse.into_array_arg(),
                        d_out.into_array_arg(),
                        dq_arg,
                        dk_arg,
                        dv_arg,
                        dweff_arg,
                        self.scale,
                        n as u32,
                        self.n_heads as u32,
                        pb as u32,
                        write_qkv_mask,
                        self.is_tactical,
                        pb_gt_32,
                        self.weff_per_batch,
                        write_dweff,
                        num_tiles,
                        hist_warps,
                        self.bnhd_layout,
                        false,
                        w_dtype.into(),
                    );
                }
                #[cfg(test)]
                if wave36b_bwd_bf16x2_io_enabled() {
                    unsafe {
                        flash_fused_pair_attn_mma_bwd_v2_w36b_kernel::launch_unchecked(
                            &q.client,
                            cube_count,
                            cube_dim,
                            q.clone().into_array_arg(),
                            k.into_array_arg(),
                            v.into_array_arg(),
                            pair_codes.into_array_arg(),
                            w_eff.into_array_arg(),
                            packed_lut.into_array_arg(),
                            pad.into_array_arg(),
                            out.into_array_arg(),
                            lse.into_array_arg(),
                            d_out.into_array_arg(),
                            dq_arg,
                            dk_arg,
                            dv_arg,
                            dweff_arg,
                            self.scale,
                            n as u32,
                            self.n_heads as u32,
                            pb as u32,
                            write_qkv_mask,
                            self.is_tactical,
                            pb_gt_32,
                            self.weff_per_batch,
                            write_dweff,
                            num_tiles,
                            hist_warps,
                            self.bnhd_layout,
                            false,
                            w_dtype.into(),
                        );
                    }
                } else {
                    unsafe {
                        flash_fused_pair_attn_mma_bwd_w36b_kernel::launch_unchecked(
                            &q.client,
                            cube_count,
                            cube_dim,
                            q.clone().into_array_arg(),
                            k.into_array_arg(),
                            v.into_array_arg(),
                            pair_codes.into_array_arg(),
                            w_eff.into_array_arg(),
                            packed_lut.into_array_arg(),
                            pad.into_array_arg(),
                            out.into_array_arg(),
                            lse.into_array_arg(),
                            d_out.into_array_arg(),
                            dq_arg,
                            dk_arg,
                            dv_arg,
                            dweff_arg,
                            self.scale,
                            n as u32,
                            self.n_heads as u32,
                            pb as u32,
                            write_qkv_mask,
                            self.is_tactical,
                            pb_gt_32,
                            self.weff_per_batch,
                            write_dweff,
                            num_tiles,
                            hist_warps,
                            self.bnhd_layout,
                            false,
                            w_dtype.into(),
                        );
                    }
                }
            } else {
                let cube_dim = CubeDim::new_2d(32, 8);
                unsafe {
                    flash_fused_pair_attn_bwd_kernel::launch_unchecked(
                        &q.client,
                        cube_count,
                        cube_dim,
                        q.clone().into_array_arg(),
                        k.into_array_arg(),
                        v.into_array_arg(),
                        pair_codes.into_array_arg(),
                        w_eff.into_array_arg(),
                        packed_lut.into_array_arg(),
                        pad.into_array_arg(),
                        out.into_array_arg(),
                        lse.into_array_arg(),
                        d_out.into_array_arg(),
                        dq_arg,
                        dk_arg,
                        dv_arg,
                        dweff_arg,
                        self.scale,
                        n as u32,
                        self.n_heads as u32,
                        pb as u32,
                        write_qkv_mask,
                        self.is_tactical,
                        pb_gt_32,
                        self.weff_per_batch,
                        write_dweff,
                        n_tile,
                        self.bnhd_layout,
                        false,
                        q_dtype.into(),
                        w_dtype.into(),
                    );
                }
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_q, dq_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_k, dk_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_v, dv_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_weff, dweff_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cuda_flash_fused_pair_fwd(
    q: FusionTensor<CudaRt>,
    k: FusionTensor<CudaRt>,
    v: FusionTensor<CudaRt>,
    pair_codes: FusionTensor<CudaRt>,
    w_eff: FusionTensor<CudaRt>,
    pad_penalty: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    bnhd_layout: bool,
    save_lse: bool,
) -> (FusionTensor<CudaRt>, Option<FusionTensor<CudaRt>>) {
    let client = q.client.clone();
    let q_dtype = q.dtype;
    let out_shape = q.shape.clone();
    let n = out_shape[1];
    let bh = if bnhd_layout {
        out_shape[0] * n_heads
    } else {
        out_shape[0]
    };

    let mut streams = OperationStreams::default();
    streams.tensor(&q);
    streams.tensor(&k);
    streams.tensor(&v);
    streams.tensor(&pair_codes);
    streams.tensor(&w_eff);
    streams.tensor(&pad_penalty);

    let q_ir = q.into_ir();
    let k_ir = k.into_ir();
    let v_ir = v.into_ir();
    let codes_ir = pair_codes.into_ir();
    let weff_ir = w_eff.into_ir();
    let pad_ir = pad_penalty.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, q_dtype);
    let lse_ir = save_lse.then(|| {
        TensorIr::uninit(client.create_empty_handle(), Shape::from([bh, n, 2]), DType::F32)
    });

    let inputs = [
        q_ir.clone(),
        k_ir.clone(),
        v_ir.clone(),
        codes_ir.clone(),
        weff_ir.clone(),
        pad_ir.clone(),
    ];
    let mut outputs = Vec::with_capacity(2);
    outputs.push(out_ir.clone());
    if let Some(ref l) = lse_ir {
        outputs.push(l.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_flash_fused_pair_attn_fwd",
        &inputs,
        &outputs,
    ));
    let op = FlashFusedPairFwdOp {
        q: q_ir,
        k: k_ir,
        v: v_ir,
        pair_codes: codes_ir,
        w_eff: weff_ir,
        pad_penalty: pad_ir,
        out: out_ir,
        lse: lse_ir,
        scale,
        n_heads,
        is_tactical,
        weff_per_batch,
        bnhd_layout,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let out = outs.next().unwrap();
    let lse = if save_lse { outs.next() } else { None };
    (out, lse)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cuda_flash_fused_pair_bwd(
    q: FusionTensor<CudaRt>,
    k: FusionTensor<CudaRt>,
    v: FusionTensor<CudaRt>,
    pair_codes: FusionTensor<CudaRt>,
    w_eff: FusionTensor<CudaRt>,
    pad_penalty: FusionTensor<CudaRt>,
    out: FusionTensor<CudaRt>,
    lse: FusionTensor<CudaRt>,
    d_out: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    bnhd_layout: bool,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dweff: bool,
) -> (
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
) {
    let client = q.client.clone();
    let q_dtype = q.dtype;
    let w_dtype = w_eff.dtype;
    let q_shape = q.shape.clone();
    let batch = if bnhd_layout {
        q_shape[0]
    } else {
        q_shape[0] / n_heads
    };
    let pb = w_eff.shape[2];

    let mut streams = OperationStreams::default();
    streams.tensor(&q);
    streams.tensor(&k);
    streams.tensor(&v);
    streams.tensor(&pair_codes);
    streams.tensor(&w_eff);
    streams.tensor(&pad_penalty);
    streams.tensor(&out);
    streams.tensor(&lse);
    streams.tensor(&d_out);

    let q_ir = q.into_ir();
    let k_ir = k.into_ir();
    let v_ir = v.into_ir();
    let codes_ir = pair_codes.into_ir();
    let weff_ir = w_eff.into_ir();
    let pad_ir = pad_penalty.into_ir();
    let out_ir = out.into_ir();
    let lse_ir = lse.into_ir();
    let do_ir = d_out.into_ir();

    let dq_ir =
        need_dq.then(|| TensorIr::uninit(client.create_empty_handle(), q_shape.clone(), q_dtype));
    let dk_ir =
        need_dk.then(|| TensorIr::uninit(client.create_empty_handle(), q_shape.clone(), q_dtype));
    let dv_ir = need_dv.then(|| TensorIr::uninit(client.create_empty_handle(), q_shape, q_dtype));
    let dweff_ir = need_dweff.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([batch, n_heads, pb]),
            w_dtype,
        )
    });

    let inputs = [
        q_ir.clone(),
        k_ir.clone(),
        v_ir.clone(),
        codes_ir.clone(),
        weff_ir.clone(),
        pad_ir.clone(),
        out_ir.clone(),
        lse_ir.clone(),
        do_ir.clone(),
    ];
    let mut outputs = Vec::with_capacity(4);
    if let Some(ref d) = dq_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dk_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dv_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dweff_ir {
        outputs.push(d.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_flash_fused_pair_attn_bwd",
        &inputs,
        &outputs,
    ));
    let op = FlashFusedPairBwdOp {
        q: q_ir,
        k: k_ir,
        v: v_ir,
        pair_codes: codes_ir,
        w_eff: weff_ir,
        pad_penalty: pad_ir,
        out: out_ir,
        lse: lse_ir,
        d_out: do_ir,
        d_q: dq_ir,
        d_k: dk_ir,
        d_v: dv_ir,
        d_weff: dweff_ir,
        scale,
        n_heads,
        is_tactical,
        weff_per_batch,
        bnhd_layout,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dq = if need_dq { outs.next() } else { None };
    let dk = if need_dk { outs.next() } else { None };
    let dv = if need_dv { outs.next() } else { None };
    let dweff = if need_dweff { outs.next() } else { None };
    (dq, dk, dv, dweff)
}

#[derive(Clone, Debug)]
struct FlashFusedPairState {
    q: FusionTensor<CudaRt>,
    k: FusionTensor<CudaRt>,
    v: FusionTensor<CudaRt>,
    pair_codes: FusionTensor<CudaRt>,
    w_eff: FusionTensor<CudaRt>,
    pad_penalty: FusionTensor<CudaRt>,
    out: FusionTensor<CudaRt>,
    lse: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    weff_reduce_batch: bool,
    bnhd_layout: bool,
}

#[derive(Debug)]
struct FlashFusedPairBwd;

impl Backward<Cuda, 4> for FlashFusedPairBwd {
    type State = FlashFusedPairState;

    fn backward(
        self,
        ops: Ops<Self::State, 4>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let st = ops.state;
        let d_out = grads.consume::<Cuda>(&ops.node);
        let [parent_q, parent_k, parent_v, parent_weff] = ops.parents;
        let need_dq = parent_q.is_some();
        let need_dk = parent_k.is_some();
        let need_dv = parent_v.is_some();
        let need_dweff = parent_weff.is_some();
        if !need_dq && !need_dk && !need_dv && !need_dweff {
            return;
        }
        let (dq, dk, dv, dweff) = cuda_flash_fused_pair_bwd(
            st.q,
            st.k,
            st.v,
            st.pair_codes,
            st.w_eff,
            st.pad_penalty,
            st.out,
            st.lse,
            d_out,
            st.scale,
            st.n_heads,
            st.is_tactical,
            st.weff_per_batch,
            st.bnhd_layout,
            need_dq,
            need_dk,
            need_dv,
            need_dweff,
        );
        if let (Some(n), Some(g)) = (parent_q, dq) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_k, dk) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_v, dv) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_weff, dweff) {
            let g_out = if st.weff_reduce_batch {
                Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(g))
                    .sum_dim(0)
                    .into_primitive()
                    .tensor()
            } else {
                g
            };
            grads.register::<Cuda>(n.id, g_out);
        }
    }
}

/// Returns `true` when Wave 28 fused in-kernel PairBias FlashAttention can run directly on `B`
/// (skipping `build_pair_indicator`, `gather_pair_biases`, and `indicator @ w_eff`).
#[inline]
pub(crate) fn can_fused_flash_pair_bias<B: Backend>(
    batch: usize,
    n: usize,
    n_heads: usize,
    head_dim: usize,
    pair_buckets: usize,
    use_bf16: bool,
) -> bool {
    if !flash_pair_bias_enabled() {
        return false;
    }
    let is_bf16_backend = TypeId::of::<B>() == TypeId::of::<CudaBf16>();
    let is_cuda_backend =
        TypeId::of::<B>() == TypeId::of::<AdCuda>() || TypeId::of::<B>() == TypeId::of::<Cuda>() || is_bf16_backend;
    if !is_cuda_backend {
        return false;
    }
    if (use_bf16 || is_bf16_backend) && !bf16_flash_pair_bias_enabled() {
        return false;
    }
    head_dim == 32
        && (1..=64).contains(&n)
        && (1..=64).contains(&pair_buckets)
        && (1..=65_535).contains(&batch)
        && (1..=65_535).contains(&n_heads)
}

/// Wave 28 fused in-kernel PairBias + FP32/BF16 FlashAttention on `[B, N, H*32]` layout.
/// `pair_codes: [B, N, N]` (`i32`), `w_eff: [1 or B, H, pb]` (`f32` or `bf16`),
/// `pad_penalty: [B, N]` (same dtype as `w_eff`).
#[inline]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn try_fused_flash_pair_bias_attn_bnhd<B: Backend>(
    q: Tensor<B, 3>,
    k: Tensor<B, 3>,
    v: Tensor<B, 3>,
    pair_codes: Tensor<B, 3, BurnInt>,
    w_eff: Tensor<B, 3>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
) -> Result<
    Tensor<B, 3>,
    (
        Tensor<B, 3>,
        Tensor<B, 3>,
        Tensor<B, 3>,
        Tensor<B, 3, BurnInt>,
        Tensor<B, 3>,
        Tensor<B, 2>,
    ),
> {
    let [batch, n, dim2] = q.dims();
    let [b_eff, h_w, pb] = w_eff.dims();
    let head_dim = dim2 / n_heads.max(1);
    let q_dt = q.dtype();
    let w_dt = w_eff.dtype();
    let use_bf16 = q_dt == DType::BF16;
    let valid_dtypes = matches!(q_dt, DType::F32 | DType::BF16)
        && k.dtype() == q_dt
        && v.dtype() == q_dt
        && matches!(w_dt, DType::F32 | DType::BF16)
        && pad_penalty.dtype() == w_dt;
    let valid_shape = can_fused_flash_pair_bias::<B>(batch, n, n_heads, head_dim, pb, use_bf16)
        && dim2 == n_heads * 32
        && k.dims() == [batch, n, dim2]
        && v.dims() == [batch, n, dim2]
        && pair_codes.dims() == [batch, n, n]
        && pad_penalty.dims() == [batch, n]
        && h_w == n_heads
        && (b_eff == 1 || b_eff == batch)
        && (!is_tactical || pb == PairBiasSpec::BUCKET_COUNT)
        && valid_dtypes;
    if !valid_shape {
        return Err((q, k, v, pair_codes, w_eff, pad_penalty));
    }

    let weff_per_batch = b_eff > 1;
    let weff_reduce_batch = b_eff == 1 && batch > 1;

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let q_c: Tensor<AdCuda, 3> = try_cast(q).ok().unwrap();
        let k_c: Tensor<AdCuda, 3> = try_cast(k).ok().unwrap();
        let v_c: Tensor<AdCuda, 3> = try_cast(v).ok().unwrap();
        let codes_c: Tensor<AdCuda, 3, BurnInt> = try_cast(pair_codes).ok().unwrap();
        let weff_c: Tensor<AdCuda, 3> = try_cast(w_eff).ok().unwrap();
        let pad_c: Tensor<AdCuda, 2> = try_cast(pad_penalty).ok().unwrap();

        let q_ad = q_c.into_primitive().tensor();
        let k_ad = k_c.into_primitive().tensor();
        let v_ad = v_c.into_primitive().tensor();
        let weff_ad = weff_c.into_primitive().tensor();
        let codes_prim = codes_c.into_primitive();
        let pad_prim = pad_c.into_primitive().tensor().primitive;

        let out_ad = match FlashFusedPairBwd
            .prepare::<NoCheckpointing>([
                q_ad.node.clone(),
                k_ad.node.clone(),
                v_ad.node.clone(),
                weff_ad.node.clone(),
            ])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let q_p = q_ad.primitive;
                let k_p = k_ad.primitive;
                let v_p = v_ad.primitive;
                let weff_p = weff_ad.primitive;
                let (out, lse) = cuda_flash_fused_pair_fwd(
                    q_p.clone(),
                    k_p.clone(),
                    v_p.clone(),
                    codes_prim.clone(),
                    weff_p.clone(),
                    pad_prim.clone(),
                    scale,
                    n_heads,
                    is_tactical,
                    weff_per_batch,
                    true,
                    true,
                );
                let state = FlashFusedPairState {
                    q: q_p,
                    k: k_p,
                    v: v_p,
                    pair_codes: codes_prim,
                    w_eff: weff_p,
                    pad_penalty: pad_prim,
                    out: out.clone(),
                    lse: lse.unwrap(),
                    scale,
                    n_heads,
                    is_tactical,
                    weff_per_batch,
                    weff_reduce_batch,
                    bnhd_layout: true,
                };
                prep.finish(state, out)
            }
            OpsKind::UnTracked(prep) => {
                let (out, _) = cuda_flash_fused_pair_fwd(
                    q_ad.primitive,
                    k_ad.primitive,
                    v_ad.primitive,
                    codes_prim,
                    weff_ad.primitive,
                    pad_prim,
                    scale,
                    n_heads,
                    is_tactical,
                    weff_per_batch,
                    true,
                    false,
                );
                prep.finish(out)
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let q_c: Tensor<Cuda, 3> = try_cast(q).ok().unwrap();
        let k_c: Tensor<Cuda, 3> = try_cast(k).ok().unwrap();
        let v_c: Tensor<Cuda, 3> = try_cast(v).ok().unwrap();
        let codes_c: Tensor<Cuda, 3, BurnInt> = try_cast(pair_codes).ok().unwrap();
        let weff_c: Tensor<Cuda, 3> = try_cast(w_eff).ok().unwrap();
        let pad_c: Tensor<Cuda, 2> = try_cast(pad_penalty).ok().unwrap();
        let (out, _) = cuda_flash_fused_pair_fwd(
            q_c.into_primitive().tensor(),
            k_c.into_primitive().tensor(),
            v_c.into_primitive().tensor(),
            codes_c.into_primitive(),
            weff_c.into_primitive().tensor(),
            pad_c.into_primitive().tensor(),
            scale,
            n_heads,
            is_tactical,
            weff_per_batch,
            true,
            false,
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let q_c: Tensor<CudaBf16, 3> = try_cast(q).ok().unwrap();
        let k_c: Tensor<CudaBf16, 3> = try_cast(k).ok().unwrap();
        let v_c: Tensor<CudaBf16, 3> = try_cast(v).ok().unwrap();
        let codes_c: Tensor<CudaBf16, 3, BurnInt> = try_cast(pair_codes).ok().unwrap();
        let weff_c: Tensor<CudaBf16, 3> = try_cast(w_eff).ok().unwrap();
        let pad_c: Tensor<CudaBf16, 2> = try_cast(pad_penalty).ok().unwrap();
        let (out, _) = cuda_flash_fused_pair_fwd(
            q_c.into_primitive().tensor(),
            k_c.into_primitive().tensor(),
            v_c.into_primitive().tensor(),
            codes_c.into_primitive(),
            weff_c.into_primitive().tensor(),
            pad_c.into_primitive().tensor(),
            scale,
            n_heads,
            is_tactical,
            weff_per_batch,
            true,
            false,
        );
        let out_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err((q, k, v, pair_codes, w_eff, pad_penalty))
    }
}

// ============================================================================
// Wave 35B Part B: Direct Packed-QKV (`[B, N, 3*D]`) Fused-PairBias FlashAttention
//   - Single packed `qkv` GEMM fwd + 2 GEMMs bwd (`dX`, `dW`) instead of 3 + 6
//   - Zero Burn `.slice()` / `slice_assign` / `dX` adds; reuses both Wave 34C
//     Tensor-Core BF16 MMA kernels and Wave 28 FP32 kernels via `packed_qkv = true`
// ============================================================================

#[derive(Debug)]
struct FlashFusedPairPackedFwdOp {
    qkv: TensorIr,
    pair_codes: TensorIr,
    w_eff: TensorIr,
    pad_penalty: TensorIr,
    out: TensorIr,
    lse: Option<TensorIr>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
}

impl Operation<CudaRt> for FlashFusedPairPackedFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let qkv = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.qkv));
        let pair_codes = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.pair_codes));
        let w_eff = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w_eff));
        let pad = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.pad_penalty));

        let q_dtype = qkv.dtype;
        let w_dtype = w_eff.dtype;
        debug_assert_eq!(pad.dtype, w_dtype);

        let out_shape = self.out.shape.clone();
        let batch = out_shape[0];
        let n = out_shape[1];
        let pb = self.w_eff.shape[2];

        let out = empty_device_contiguous_dtype(
            qkv.client.clone(),
            qkv.device.clone(),
            out_shape,
            q_dtype,
        );
        let lse_tensor = self.lse.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                qkv.client.clone(),
                qkv.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });

        if batch > 0 && self.n_heads > 0 && n > 0 && pb > 0 {
            let save_lse = lse_tensor.is_some();
            let n_tile: u32 = if n <= 16 {
                0
            } else if n <= 32 {
                1
            } else {
                2
            };
            let packed_lut = get_or_init_packed_tactical_lut(&qkv.client, &qkv.device);
            let dummy_q = get_or_init_dummy_scalar(&qkv.client, &qkv.device, q_dtype);
            let lse_arg = match lse_tensor {
                Some(ref l) => l.clone().into_array_arg(),
                None => get_or_init_dummy_scalar(&qkv.client, &qkv.device, DType::F32)
                    .into_array_arg(),
            };
            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            if q_dtype == DType::BF16
                && cmma_flash_pair_bias_fwd_enabled()
                && client_supports_bf16_mma(&out.client)
            {
                let num_tiles = n.div_ceil(16) as u32;
                let cube_dim = CubeDim::new_2d(32, num_tiles);
                #[cfg(not(test))]
                unsafe {
                    flash_fused_pair_attn_mma_fwd_v2_w38c_kernel::launch_unchecked(
                        &out.client,
                        cube_count,
                        cube_dim,
                        qkv.into_array_arg(),
                        dummy_q.clone().into_array_arg(),
                        dummy_q.into_array_arg(),
                        pair_codes.into_array_arg(),
                        w_eff.into_array_arg(),
                        packed_lut.into_array_arg(),
                        pad.into_array_arg(),
                        out.clone().into_array_arg(),
                        lse_arg,
                        self.scale,
                        n as u32,
                        self.n_heads as u32,
                        pb as u32,
                        self.is_tactical,
                        self.weff_per_batch,
                        save_lse,
                        num_tiles,
                        true,
                        true,
                        w_dtype.into(),
                    );
                }
                #[cfg(test)]
                if wave38c_fwd_bf16x2_io_enabled() {
                    unsafe {
                        flash_fused_pair_attn_mma_fwd_v2_w38c_kernel::launch_unchecked(
                            &out.client,
                            cube_count,
                            cube_dim,
                            qkv.into_array_arg(),
                            dummy_q.clone().into_array_arg(),
                            dummy_q.into_array_arg(),
                            pair_codes.into_array_arg(),
                            w_eff.into_array_arg(),
                            packed_lut.into_array_arg(),
                            pad.into_array_arg(),
                            out.clone().into_array_arg(),
                            lse_arg,
                            self.scale,
                            n as u32,
                            self.n_heads as u32,
                            pb as u32,
                            self.is_tactical,
                            self.weff_per_batch,
                            save_lse,
                            num_tiles,
                            true,
                            true,
                            w_dtype.into(),
                        );
                    }
                } else {
                    unsafe {
                        flash_fused_pair_attn_mma_fwd_kernel::launch_unchecked(
                            &out.client,
                            cube_count,
                            cube_dim,
                            qkv.into_array_arg(),
                            dummy_q.clone().into_array_arg(),
                            dummy_q.into_array_arg(),
                            pair_codes.into_array_arg(),
                            w_eff.into_array_arg(),
                            packed_lut.into_array_arg(),
                            pad.into_array_arg(),
                            out.clone().into_array_arg(),
                            lse_arg,
                            self.scale,
                            n as u32,
                            self.n_heads as u32,
                            pb as u32,
                            self.is_tactical,
                            self.weff_per_batch,
                            save_lse,
                            num_tiles,
                            true,
                            true,
                            w_dtype.into(),
                        );
                    }
                }
            } else {
                let cube_dim = CubeDim::new_2d(32, 8);
                unsafe {
                    flash_fused_pair_attn_fwd_kernel::launch_unchecked(
                        &out.client,
                        cube_count,
                        cube_dim,
                        qkv.into_array_arg(),
                        dummy_q.clone().into_array_arg(),
                        dummy_q.into_array_arg(),
                        pair_codes.into_array_arg(),
                        w_eff.into_array_arg(),
                        packed_lut.into_array_arg(),
                        pad.into_array_arg(),
                        out.clone().into_array_arg(),
                        lse_arg,
                        self.scale,
                        n as u32,
                        self.n_heads as u32,
                        pb as u32,
                        self.is_tactical,
                        self.weff_per_batch,
                        save_lse,
                        n_tile,
                        true,
                        true,
                        q_dtype.into(),
                        w_dtype.into(),
                    );
                }
            }
        }

        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
        if let (Some(lse_ir), Some(lse_t)) = (&self.lse, lse_tensor) {
            handles.register_float_tensor::<InnerCuda>(&lse_ir.id, lse_t);
        }
    }
}

#[derive(Debug)]
struct FlashFusedPairPackedBwdOp {
    qkv: TensorIr,
    pair_codes: TensorIr,
    w_eff: TensorIr,
    pad_penalty: TensorIr,
    out: TensorIr,
    lse: TensorIr,
    d_out: TensorIr,
    d_qkv: Option<TensorIr>,
    d_weff: Option<TensorIr>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
}

impl Operation<CudaRt> for FlashFusedPairPackedBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let qkv = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.qkv));
        let pair_codes = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.pair_codes));
        let w_eff = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w_eff));
        let pad = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.pad_penalty));
        let out = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.out));
        let lse = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.lse));
        let d_out = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.d_out));

        let q_dtype = qkv.dtype;
        let w_dtype = w_eff.dtype;
        debug_assert_eq!(d_out.dtype, q_dtype);
        debug_assert_eq!(out.dtype, q_dtype);
        debug_assert_eq!(pad.dtype, w_dtype);

        let batch = self.qkv.shape[0];
        let n = self.qkv.shape[1];
        let pb = self.w_eff.shape[2];

        let dqkv_t = self.d_qkv.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                qkv.client.clone(),
                qkv.device.clone(),
                ir.shape.clone(),
                q_dtype,
            )
        });
        let dweff_t = self.d_weff.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                qkv.client.clone(),
                qkv.device.clone(),
                ir.shape.clone(),
                w_dtype,
            )
        });

        if batch > 0 && self.n_heads > 0 && n > 0 && pb > 0 {
            let write_dweff = dweff_t.is_some();
            let pb_gt_32 = pb > 32;
            let n_tile: u32 = if n <= 16 {
                0
            } else if n <= 32 {
                1
            } else {
                2
            };
            let write_qkv_mask = if dqkv_t.is_some() { 7u32 } else { 0u32 };

            let packed_lut = get_or_init_packed_tactical_lut(&qkv.client, &qkv.device);
            let dummy_q = get_or_init_dummy_scalar(&qkv.client, &qkv.device, q_dtype);
            let dq_arg = dqkv_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy_q.clone().into_array_arg());
            let dweff_arg = dweff_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| {
                    get_or_init_dummy_scalar(&qkv.client, &qkv.device, w_dtype).into_array_arg()
                });

            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            if q_dtype == DType::BF16
                && cmma_flash_pair_bias_bwd_enabled()
                && client_supports_bf16_mma(&qkv.client)
            {
                let num_tiles = n.div_ceil(16) as u32;
                let max_hw = wave36b_bwd_max_hist_warps();
                let max_hw = if pb_gt_32 { max_hw.min(2) } else { max_hw };
                let hist_warps = num_tiles.min(max_hw).max(1);
                let cube_dim = CubeDim::new_2d(32, num_tiles);
                #[cfg(not(test))]
                unsafe {
                    flash_fused_pair_attn_mma_bwd_v2_w36b_kernel::launch_unchecked(
                        &qkv.client,
                        cube_count,
                        cube_dim,
                        qkv.clone().into_array_arg(),
                        dummy_q.clone().into_array_arg(),
                        dummy_q.clone().into_array_arg(),
                        pair_codes.into_array_arg(),
                        w_eff.into_array_arg(),
                        packed_lut.into_array_arg(),
                        pad.into_array_arg(),
                        out.into_array_arg(),
                        lse.into_array_arg(),
                        d_out.into_array_arg(),
                        dq_arg,
                        dummy_q.clone().into_array_arg(),
                        dummy_q.into_array_arg(),
                        dweff_arg,
                        self.scale,
                        n as u32,
                        self.n_heads as u32,
                        pb as u32,
                        write_qkv_mask,
                        self.is_tactical,
                        pb_gt_32,
                        self.weff_per_batch,
                        write_dweff,
                        num_tiles,
                        hist_warps,
                        true,
                        true,
                        w_dtype.into(),
                    );
                }
                #[cfg(test)]
                if wave36b_bwd_bf16x2_io_enabled() {
                    unsafe {
                        flash_fused_pair_attn_mma_bwd_v2_w36b_kernel::launch_unchecked(
                            &qkv.client,
                            cube_count,
                            cube_dim,
                            qkv.clone().into_array_arg(),
                            dummy_q.clone().into_array_arg(),
                            dummy_q.clone().into_array_arg(),
                            pair_codes.into_array_arg(),
                            w_eff.into_array_arg(),
                            packed_lut.into_array_arg(),
                            pad.into_array_arg(),
                            out.into_array_arg(),
                            lse.into_array_arg(),
                            d_out.into_array_arg(),
                            dq_arg,
                            dummy_q.clone().into_array_arg(),
                            dummy_q.into_array_arg(),
                            dweff_arg,
                            self.scale,
                            n as u32,
                            self.n_heads as u32,
                            pb as u32,
                            write_qkv_mask,
                            self.is_tactical,
                            pb_gt_32,
                            self.weff_per_batch,
                            write_dweff,
                            num_tiles,
                            hist_warps,
                            true,
                            true,
                            w_dtype.into(),
                        );
                    }
                } else {
                    unsafe {
                        flash_fused_pair_attn_mma_bwd_w36b_kernel::launch_unchecked(
                            &qkv.client,
                            cube_count,
                            cube_dim,
                            qkv.clone().into_array_arg(),
                            dummy_q.clone().into_array_arg(),
                            dummy_q.clone().into_array_arg(),
                            pair_codes.into_array_arg(),
                            w_eff.into_array_arg(),
                            packed_lut.into_array_arg(),
                            pad.into_array_arg(),
                            out.into_array_arg(),
                            lse.into_array_arg(),
                            d_out.into_array_arg(),
                            dq_arg,
                            dummy_q.clone().into_array_arg(),
                            dummy_q.into_array_arg(),
                            dweff_arg,
                            self.scale,
                            n as u32,
                            self.n_heads as u32,
                            pb as u32,
                            write_qkv_mask,
                            self.is_tactical,
                            pb_gt_32,
                            self.weff_per_batch,
                            write_dweff,
                            num_tiles,
                            hist_warps,
                            true,
                            true,
                            w_dtype.into(),
                        );
                    }
                }
            } else {
                let cube_dim = CubeDim::new_2d(32, 8);
                unsafe {
                    flash_fused_pair_attn_bwd_kernel::launch_unchecked(
                        &qkv.client,
                        cube_count,
                        cube_dim,
                        qkv.clone().into_array_arg(),
                        dummy_q.clone().into_array_arg(),
                        dummy_q.clone().into_array_arg(),
                        pair_codes.into_array_arg(),
                        w_eff.into_array_arg(),
                        packed_lut.into_array_arg(),
                        pad.into_array_arg(),
                        out.into_array_arg(),
                        lse.into_array_arg(),
                        d_out.into_array_arg(),
                        dq_arg,
                        dummy_q.clone().into_array_arg(),
                        dummy_q.into_array_arg(),
                        dweff_arg,
                        self.scale,
                        n as u32,
                        self.n_heads as u32,
                        pb as u32,
                        write_qkv_mask,
                        self.is_tactical,
                        pb_gt_32,
                        self.weff_per_batch,
                        write_dweff,
                        n_tile,
                        true,
                        true,
                        q_dtype.into(),
                        w_dtype.into(),
                    );
                }
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_qkv, dqkv_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_weff, dweff_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cuda_flash_fused_pair_packed_fwd(
    qkv: FusionTensor<CudaRt>,
    pair_codes: FusionTensor<CudaRt>,
    w_eff: FusionTensor<CudaRt>,
    pad_penalty: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    save_lse: bool,
) -> (FusionTensor<CudaRt>, Option<FusionTensor<CudaRt>>) {
    let client = qkv.client.clone();
    let q_dtype = qkv.dtype;
    let batch = qkv.shape[0];
    let n = qkv.shape[1];
    let d_model = n_heads * 32;
    let out_shape = Shape::from([batch, n, d_model]);
    let bh = batch * n_heads;

    let mut streams = OperationStreams::default();
    streams.tensor(&qkv);
    streams.tensor(&pair_codes);
    streams.tensor(&w_eff);
    streams.tensor(&pad_penalty);

    let qkv_ir = qkv.into_ir();
    let codes_ir = pair_codes.into_ir();
    let weff_ir = w_eff.into_ir();
    let pad_ir = pad_penalty.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, q_dtype);
    let lse_ir = save_lse.then(|| {
        TensorIr::uninit(client.create_empty_handle(), Shape::from([bh, n, 2]), DType::F32)
    });

    let inputs = [
        qkv_ir.clone(),
        codes_ir.clone(),
        weff_ir.clone(),
        pad_ir.clone(),
    ];
    let mut outputs = Vec::with_capacity(2);
    outputs.push(out_ir.clone());
    if let Some(ref l) = lse_ir {
        outputs.push(l.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_flash_fused_pair_attn_packed_fwd",
        &inputs,
        &outputs,
    ));
    let op = FlashFusedPairPackedFwdOp {
        qkv: qkv_ir,
        pair_codes: codes_ir,
        w_eff: weff_ir,
        pad_penalty: pad_ir,
        out: out_ir,
        lse: lse_ir,
        scale,
        n_heads,
        is_tactical,
        weff_per_batch,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let out = outs.next().unwrap();
    let lse = if save_lse { outs.next() } else { None };
    (out, lse)
}

#[allow(clippy::too_many_arguments)]
fn cuda_flash_fused_pair_packed_bwd(
    qkv: FusionTensor<CudaRt>,
    pair_codes: FusionTensor<CudaRt>,
    w_eff: FusionTensor<CudaRt>,
    pad_penalty: FusionTensor<CudaRt>,
    out: FusionTensor<CudaRt>,
    lse: FusionTensor<CudaRt>,
    d_out: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    need_dqkv: bool,
    need_dweff: bool,
) -> (Option<FusionTensor<CudaRt>>, Option<FusionTensor<CudaRt>>) {
    let client = qkv.client.clone();
    let q_dtype = qkv.dtype;
    let w_dtype = w_eff.dtype;
    let qkv_shape = qkv.shape.clone();
    let batch = qkv_shape[0];
    let pb = w_eff.shape[2];

    let mut streams = OperationStreams::default();
    streams.tensor(&qkv);
    streams.tensor(&pair_codes);
    streams.tensor(&w_eff);
    streams.tensor(&pad_penalty);
    streams.tensor(&out);
    streams.tensor(&lse);
    streams.tensor(&d_out);

    let qkv_ir = qkv.into_ir();
    let codes_ir = pair_codes.into_ir();
    let weff_ir = w_eff.into_ir();
    let pad_ir = pad_penalty.into_ir();
    let out_ir = out.into_ir();
    let lse_ir = lse.into_ir();
    let do_ir = d_out.into_ir();

    let dqkv_ir =
        need_dqkv.then(|| TensorIr::uninit(client.create_empty_handle(), qkv_shape, q_dtype));
    let dweff_ir = need_dweff.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([batch, n_heads, pb]),
            w_dtype,
        )
    });

    let inputs = [
        qkv_ir.clone(),
        codes_ir.clone(),
        weff_ir.clone(),
        pad_ir.clone(),
        out_ir.clone(),
        lse_ir.clone(),
        do_ir.clone(),
    ];
    let mut outputs = Vec::with_capacity(2);
    if let Some(ref d) = dqkv_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dweff_ir {
        outputs.push(d.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_flash_fused_pair_attn_packed_bwd",
        &inputs,
        &outputs,
    ));
    let op = FlashFusedPairPackedBwdOp {
        qkv: qkv_ir,
        pair_codes: codes_ir,
        w_eff: weff_ir,
        pad_penalty: pad_ir,
        out: out_ir,
        lse: lse_ir,
        d_out: do_ir,
        d_qkv: dqkv_ir,
        d_weff: dweff_ir,
        scale,
        n_heads,
        is_tactical,
        weff_per_batch,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dqkv = if need_dqkv { outs.next() } else { None };
    let dweff = if need_dweff { outs.next() } else { None };
    (dqkv, dweff)
}

#[derive(Clone, Debug)]
struct FlashFusedPairPackedState {
    qkv: FusionTensor<CudaRt>,
    pair_codes: FusionTensor<CudaRt>,
    w_eff: FusionTensor<CudaRt>,
    pad_penalty: FusionTensor<CudaRt>,
    out: FusionTensor<CudaRt>,
    lse: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    weff_reduce_batch: bool,
}

#[derive(Debug)]
struct FlashFusedPairPackedBwd;

impl Backward<Cuda, 2> for FlashFusedPairPackedBwd {
    type State = FlashFusedPairPackedState;

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let st = ops.state;
        let d_out = grads.consume::<Cuda>(&ops.node);
        let [parent_qkv, parent_weff] = ops.parents;
        let need_dqkv = parent_qkv.is_some();
        let need_dweff = parent_weff.is_some();
        if !need_dqkv && !need_dweff {
            return;
        }
        let (dqkv, dweff) = cuda_flash_fused_pair_packed_bwd(
            st.qkv,
            st.pair_codes,
            st.w_eff,
            st.pad_penalty,
            st.out,
            st.lse,
            d_out,
            st.scale,
            st.n_heads,
            st.is_tactical,
            st.weff_per_batch,
            need_dqkv,
            need_dweff,
        );
        if let (Some(n), Some(g)) = (parent_qkv, dqkv) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_weff, dweff) {
            let g_out = if st.weff_reduce_batch {
                Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(g))
                    .sum_dim(0)
                    .into_primitive()
                    .tensor()
            } else {
                g
            };
            grads.register::<Cuda>(n.id, g_out);
        }
    }
}

/// Wave 35B direct packed-QKV (`qkv: [B, N, 3*H*32]`) fused in-kernel PairBias +
/// FP32/BF16 FlashAttention, writing `dQ/dK/dV` directly into contiguous `d_qkv: [B, N, 3*H*32]`.
#[inline]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn try_fused_flash_pair_bias_attn_packed_qkv<B: Backend>(
    qkv: Tensor<B, 3>,
    pair_codes: Tensor<B, 3, BurnInt>,
    w_eff: Tensor<B, 3>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
) -> Result<
    Tensor<B, 3>,
    (
        Tensor<B, 3>,
        Tensor<B, 3, BurnInt>,
        Tensor<B, 3>,
        Tensor<B, 2>,
    ),
> {
    if !wave35b_packed_qkv_enabled() {
        return Err((qkv, pair_codes, w_eff, pad_penalty));
    }
    let [batch, n, dim3] = qkv.dims();
    let [b_eff, h_w, pb] = w_eff.dims();
    let d_model = n_heads * 32;
    let q_dt = qkv.dtype();
    let w_dt = w_eff.dtype();
    let use_bf16 = q_dt == DType::BF16;
    let valid_dtypes = matches!(q_dt, DType::F32 | DType::BF16)
        && matches!(w_dt, DType::F32 | DType::BF16)
        && pad_penalty.dtype() == w_dt;
    let valid_shape = can_fused_flash_pair_bias::<B>(batch, n, n_heads, 32, pb, use_bf16)
        && dim3 == d_model * 3
        && pair_codes.dims() == [batch, n, n]
        && pad_penalty.dims() == [batch, n]
        && h_w == n_heads
        && (b_eff == 1 || b_eff == batch)
        && (!is_tactical || pb == PairBiasSpec::BUCKET_COUNT)
        && valid_dtypes;
    if !valid_shape {
        return Err((qkv, pair_codes, w_eff, pad_penalty));
    }

    let weff_per_batch = b_eff > 1;
    let weff_reduce_batch = b_eff == 1 && batch > 1;

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let qkv_c: Tensor<AdCuda, 3> = try_cast(qkv).ok().unwrap();
        let codes_c: Tensor<AdCuda, 3, BurnInt> = try_cast(pair_codes).ok().unwrap();
        let weff_c: Tensor<AdCuda, 3> = try_cast(w_eff).ok().unwrap();
        let pad_c: Tensor<AdCuda, 2> = try_cast(pad_penalty).ok().unwrap();

        let qkv_ad = qkv_c.into_primitive().tensor();
        let weff_ad = weff_c.into_primitive().tensor();
        let codes_prim = codes_c.into_primitive();
        let pad_prim = pad_c.into_primitive().tensor().primitive;

        let out_ad = match FlashFusedPairPackedBwd
            .prepare::<NoCheckpointing>([qkv_ad.node.clone(), weff_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let qkv_p = qkv_ad.primitive;
                let weff_p = weff_ad.primitive;
                let (out, lse) = cuda_flash_fused_pair_packed_fwd(
                    qkv_p.clone(),
                    codes_prim.clone(),
                    weff_p.clone(),
                    pad_prim.clone(),
                    scale,
                    n_heads,
                    is_tactical,
                    weff_per_batch,
                    true,
                );
                let state = FlashFusedPairPackedState {
                    qkv: qkv_p,
                    pair_codes: codes_prim,
                    w_eff: weff_p,
                    pad_penalty: pad_prim,
                    out: out.clone(),
                    lse: lse.unwrap(),
                    scale,
                    n_heads,
                    is_tactical,
                    weff_per_batch,
                    weff_reduce_batch,
                };
                prep.finish(state, out)
            }
            OpsKind::UnTracked(prep) => {
                let (out, _) = cuda_flash_fused_pair_packed_fwd(
                    qkv_ad.primitive,
                    codes_prim,
                    weff_ad.primitive,
                    pad_prim,
                    scale,
                    n_heads,
                    is_tactical,
                    weff_per_batch,
                    false,
                );
                prep.finish(out)
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let qkv_c: Tensor<Cuda, 3> = try_cast(qkv).ok().unwrap();
        let codes_c: Tensor<Cuda, 3, BurnInt> = try_cast(pair_codes).ok().unwrap();
        let weff_c: Tensor<Cuda, 3> = try_cast(w_eff).ok().unwrap();
        let pad_c: Tensor<Cuda, 2> = try_cast(pad_penalty).ok().unwrap();
        let (out, _) = cuda_flash_fused_pair_packed_fwd(
            qkv_c.into_primitive().tensor(),
            codes_c.into_primitive(),
            weff_c.into_primitive().tensor(),
            pad_c.into_primitive().tensor(),
            scale,
            n_heads,
            is_tactical,
            weff_per_batch,
            false,
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let qkv_c: Tensor<CudaBf16, 3> = try_cast(qkv).ok().unwrap();
        let codes_c: Tensor<CudaBf16, 3, BurnInt> = try_cast(pair_codes).ok().unwrap();
        let weff_c: Tensor<CudaBf16, 3> = try_cast(w_eff).ok().unwrap();
        let pad_c: Tensor<CudaBf16, 2> = try_cast(pad_penalty).ok().unwrap();
        let (out, _) = cuda_flash_fused_pair_packed_fwd(
            qkv_c.into_primitive().tensor(),
            codes_c.into_primitive(),
            weff_c.into_primitive().tensor(),
            pad_c.into_primitive().tensor(),
            scale,
            n_heads,
            is_tactical,
            weff_per_batch,
            false,
        );
        let out_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err((qkv, pair_codes, w_eff, pad_penalty))
    }
}

// ============================================================================
// Kernel #6 (Wave 31B): Fused MoE Weighted-SwiGLU
//   `h[t, e, c] = F(silu(gate[t, e, c]) * up[t, e, c] * w_f32[t, e])`
//   - Optional `prepend_one` folds shared expert (`e == 0`, implicit `w = 1.0f32`) with routed
//     experts (`e >= 1`, `weights[t, e - 1]`), eliminating `[T, E, e_ff]` `swiglu` intermediate,
//     `Tensor::ones`, `Tensor::cat`, and `weights.cast(BF16)`.
//   - Forward skips `gate`/`up` loads & `exp()` completely when `w == 0.0` (66% of MoE rows!).
//   - Backward computes exact FP32 `d_w[t, k]` via single-pass warp `plane_sum` (0 atomics).
// ============================================================================

#[inline]
fn pick_row_vec_size(e_ff: usize, dtype: DType) -> VectorSize {
    if dtype == DType::BF16 && e_ff >= 256 && e_ff.is_multiple_of(8) {
        8
    } else if e_ff >= 128 && e_ff.is_multiple_of(4) {
        4
    } else if e_ff >= 64 && e_ff.is_multiple_of(2) {
        2
    } else {
        1
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn moe_weighted_swiglu_fwd_kernel<F: Float, N: Size>(
    gate: &Array<Vector<F, N>>,
    up: &Array<Vector<F, N>>,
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
    let row_base = (t_idx * e_count + e_idx) * e_ff_vec;
    if w == 0.0f32 {
        let zero_v = Vector::<F, N>::new(F::cast_from(0.0f32));
        let mut c = lane;
        while c < e_ff_vec {
            out[row_base + c] = zero_v;
            c += 32usize;
        }
        terminate!();
    }
    let mut c = lane;
    while c < e_ff_vec {
        let idx = row_base + c;
        let gv = gate[idx];
        let uv = up[idx];
        let vs = comptime!(gv.size());
        let mut ov = gv;
        #[unroll]
        for j in 0..vs {
            let g = f32::cast_from(gv[j]);
            let u = f32::cast_from(uv[j]);
            let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
            ov[j] = F::cast_from(g * s * u * w);
        }
        out[idx] = ov;
        c += 32usize;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn moe_weighted_swiglu_bwd_kernel<F: Float, N: Size>(
    gate: &Array<Vector<F, N>>,
    up: &Array<Vector<F, N>>,
    weights: &Array<f32>,
    dy: &Array<Vector<F, N>>,
    d_gate: &mut Array<Vector<F, N>>,
    d_up: &mut Array<Vector<F, N>>,
    d_w: &mut Array<f32>,
    t_len: usize,
    e_count: usize,
    k_routed: usize,
    e_ff_vec: usize,
    #[comptime] prepend_one: bool,
    #[comptime] need_dg: bool,
    #[comptime] need_du: bool,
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
    let row_base = (t_idx * e_count + e_idx) * e_ff_vec;

    if w == 0.0f32 && !write_dw_row {
        let zero_v = Vector::<F, N>::new(F::cast_from(0.0f32));
        let mut c = lane;
        while c < e_ff_vec {
            let idx = row_base + c;
            if comptime!(need_dg) {
                d_gate[idx] = zero_v;
            }
            if comptime!(need_du) {
                d_up[idx] = zero_v;
            }
            c += 32usize;
        }
        terminate!();
    }

    let mut dw_acc = f32::new(0.0_f32);
    let mut c = lane;
    while c < e_ff_vec {
        let idx = row_base + c;
        let gv = gate[idx];
        let uv = up[idx];
        let dv = dy[idx];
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
            if comptime!(need_dg) {
                dgv[j] = F::cast_from(d * w * u * s * (1.0f32 + g * (1.0f32 - s)));
            }
            if comptime!(need_du) {
                duv[j] = F::cast_from(d * w * gs);
            }
        }
        if comptime!(need_dg) {
            d_gate[idx] = dgv;
        }
        if comptime!(need_du) {
            d_up[idx] = duv;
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
struct MoeWeightedSwiGluFwdOp {
    gate: TensorIr,
    up: TensorIr,
    weights: TensorIr,
    out: TensorIr,
    prepend_one: bool,
}

impl Operation<CudaRt> for MoeWeightedSwiGluFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let gate = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gate));
        let up = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.up));
        let weights = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.weights));
        let dt = gate.dtype;
        debug_assert_eq!(up.dtype, dt);
        debug_assert_eq!(weights.dtype, DType::F32);

        let shape = self.out.shape.clone();
        let t_len = shape[0];
        let e_count = shape[1];
        let e_ff = shape[2];
        let k_routed = self.weights.shape[1];
        let out = empty_device_contiguous_dtype(gate.client.clone(), gate.device.clone(), shape, dt);
        if t_len > 0 && e_count > 0 && e_ff > 0 {
            let vec_size = pick_row_vec_size(e_ff, dt);
            let e_ff_vec = e_ff / vec_size as usize;
            let cube_dim = CubeDim::new_2d(32, 4);
            let cube_count = CubeCount::Static(t_len.div_ceil(4) as u32, e_count as u32, 1);
            unsafe {
                moe_weighted_swiglu_fwd_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    gate.into_array_arg(),
                    up.into_array_arg(),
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
struct MoeWeightedSwiGluBwdOp {
    gate: TensorIr,
    up: TensorIr,
    weights: TensorIr,
    dy: TensorIr,
    d_gate: Option<TensorIr>,
    d_up: Option<TensorIr>,
    d_w: Option<TensorIr>,
    prepend_one: bool,
}

impl Operation<CudaRt> for MoeWeightedSwiGluBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let gate = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gate));
        let up = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.up));
        let weights = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.weights));
        let dy = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dy));
        let dt = gate.dtype;
        debug_assert_eq!(up.dtype, dt);
        debug_assert_eq!(dy.dtype, dt);
        debug_assert_eq!(weights.dtype, DType::F32);

        let shape = self.gate.shape.clone();
        let t_len = shape[0];
        let e_count = shape[1];
        let e_ff = shape[2];
        let k_routed = self.weights.shape[1];

        let dg_t = self.d_gate.as_ref().map(|ir| {
            empty_device_contiguous_dtype(gate.client.clone(), gate.device.clone(), ir.shape.clone(), dt)
        });
        let du_t = self.d_up.as_ref().map(|ir| {
            empty_device_contiguous_dtype(gate.client.clone(), gate.device.clone(), ir.shape.clone(), dt)
        });
        let dw_t = self.d_w.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                gate.client.clone(),
                gate.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });

        let dummy_f = |d_type: DType, elems: usize| {
            empty_device_contiguous_dtype(
                gate.client.clone(),
                gate.device.clone(),
                Shape::from([elems]),
                d_type,
            )
        };

        if t_len > 0 && e_count > 0 && e_ff > 0 {
            let vec_size = pick_row_vec_size(e_ff, dt);
            let e_ff_vec = e_ff / vec_size as usize;
            let cube_dim = CubeDim::new_2d(32, 4);
            let cube_count = CubeCount::Static(t_len.div_ceil(4) as u32, e_count as u32, 1);
            let dg_arg = dg_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy_f(dt, vec_size as usize).into_array_arg());
            let du_arg = du_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy_f(dt, vec_size as usize).into_array_arg());
            let dw_arg = dw_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy_f(DType::F32, 1).into_array_arg());
            unsafe {
                moe_weighted_swiglu_bwd_kernel::launch_unchecked(
                    &gate.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    gate.clone().into_array_arg(),
                    up.into_array_arg(),
                    weights.into_array_arg(),
                    dy.into_array_arg(),
                    dg_arg,
                    du_arg,
                    dw_arg,
                    t_len,
                    e_count,
                    k_routed,
                    e_ff_vec,
                    self.prepend_one,
                    dg_t.is_some(),
                    du_t.is_some(),
                    dw_t.is_some(),
                    dt.into(),
                );
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_gate, dg_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_up, du_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_w, dw_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

fn cuda_moe_weighted_swiglu_fwd(
    gate: FusionTensor<CudaRt>,
    up: FusionTensor<CudaRt>,
    weights: FusionTensor<CudaRt>,
    prepend_one: bool,
) -> FusionTensor<CudaRt> {
    let client = gate.client.clone();
    let shape = gate.shape.clone();
    let dt = gate.dtype;
    let mut streams = OperationStreams::default();
    streams.tensor(&gate);
    streams.tensor(&up);
    streams.tensor(&weights);
    let g_ir = gate.into_ir();
    let u_ir = up.into_ir();
    let w_ir = weights.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), shape, dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_moe_weighted_swiglu_fwd",
        &[g_ir.clone(), u_ir.clone(), w_ir.clone()],
        core::slice::from_ref(&out_ir),
    ));
    let op = MoeWeightedSwiGluFwdOp {
        gate: g_ir,
        up: u_ir,
        weights: w_ir,
        out: out_ir,
        prepend_one,
    };
    client.register(streams, ir, op).pop().unwrap()
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cuda_moe_weighted_swiglu_bwd(
    gate: FusionTensor<CudaRt>,
    up: FusionTensor<CudaRt>,
    weights: FusionTensor<CudaRt>,
    dy: FusionTensor<CudaRt>,
    prepend_one: bool,
    need_dg: bool,
    need_du: bool,
    need_dw: bool,
) -> (
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
) {
    let client = gate.client.clone();
    let shape = gate.shape.clone();
    let w_shape = weights.shape.clone();
    let dt = gate.dtype;
    let mut streams = OperationStreams::default();
    streams.tensor(&gate);
    streams.tensor(&up);
    streams.tensor(&weights);
    streams.tensor(&dy);
    let g_ir = gate.into_ir();
    let u_ir = up.into_ir();
    let w_ir = weights.into_ir();
    let dy_ir = dy.into_ir();

    let dg_ir =
        need_dg.then(|| TensorIr::uninit(client.create_empty_handle(), shape.clone(), dt));
    let du_ir = need_du.then(|| TensorIr::uninit(client.create_empty_handle(), shape, dt));
    let dw_ir =
        need_dw.then(|| TensorIr::uninit(client.create_empty_handle(), w_shape, DType::F32));

    let mut out_irs = Vec::with_capacity(3);
    if let Some(ref d) = dg_ir {
        out_irs.push(d.clone());
    }
    if let Some(ref d) = du_ir {
        out_irs.push(d.clone());
    }
    if let Some(ref d) = dw_ir {
        out_irs.push(d.clone());
    }
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_moe_weighted_swiglu_bwd",
        &[g_ir.clone(), u_ir.clone(), w_ir.clone(), dy_ir.clone()],
        &out_irs,
    ));
    let op = MoeWeightedSwiGluBwdOp {
        gate: g_ir,
        up: u_ir,
        weights: w_ir,
        dy: dy_ir,
        d_gate: dg_ir,
        d_up: du_ir,
        d_w: dw_ir,
        prepend_one,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dg = if need_dg { outs.next() } else { None };
    let du = if need_du { outs.next() } else { None };
    let dw = if need_dw { outs.next() } else { None };
    (dg, du, dw)
}

#[derive(Debug)]
struct FusedMoeWeightedSwiGluBwd;

impl Backward<Cuda, 3> for FusedMoeWeightedSwiGluBwd {
    type State = (
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
        bool,
    );

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (gate, up, weights, prepend_one) = ops.state;
        let dy = grads.consume::<Cuda>(&ops.node);
        let [parent_g, parent_u, parent_w] = ops.parents;
        let need_dg = parent_g.is_some();
        let need_du = parent_u.is_some();
        let need_dw = parent_w.is_some();
        if !need_dg && !need_du && !need_dw {
            return;
        }
        let (dg, du, dw) = cuda_moe_weighted_swiglu_bwd(
            gate,
            up,
            weights,
            dy,
            prepend_one,
            need_dg,
            need_du,
            need_dw,
        );
        if let (Some(n), Some(g)) = (parent_g, dg) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_u, du) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_w, dw) {
            grads.register::<Cuda>(n.id, g);
        }
    }
}

/// Attempts fused MoE Weighted-SwiGLU `F(silu(gate) * up * w_f32)` on `AdCuda`, `Cuda`, or
/// `Cuda<bf16, i32>` with exact FP32 `d_w`.
/// - `gate, up: [T, E, e_ff]` in `{F32, BF16}`
/// - `weights: [T, K]` in `F32` (`E == K + 1` when `prepend_one`, else `E == K`).
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_fused_moe_weighted_swiglu<B: Backend>(
    gate: Tensor<B, 3>,
    up: Tensor<B, 3>,
    weights: Tensor<B, 2>,
    prepend_one: bool,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 2>)> {
    if !moe_weighted_swiglu_enabled() {
        return Err((gate, up, weights));
    }
    let [t, e_count, e_ff] = gate.dims();
    let [tw, k] = weights.dims();
    let dt = gate.dtype();
    let expected_e = if prepend_one { k + 1 } else { k };
    let valid = up.dtype() == dt
        && matches!(dt, DType::F32 | DType::BF16)
        && weights.dtype() == DType::F32
        && t > 0
        && tw == t
        && k > 0
        && e_count == expected_e
        && e_ff > 0
        && t.div_ceil(4) <= 65_535
        && e_count <= 65_535;
    if !valid {
        return Err((gate, up, weights));
    }
    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let g_c: Tensor<AdCuda, 3> = try_cast(gate).ok().unwrap();
        let u_c: Tensor<AdCuda, 3> = try_cast(up).ok().unwrap();
        let w_c: Tensor<AdCuda, 2> = try_cast(weights).ok().unwrap();
        let g_ad = g_c.into_primitive().tensor();
        let u_ad = u_c.into_primitive().tensor();
        let w_ad = w_c.into_primitive().tensor();

        let out_ad = match FusedMoeWeightedSwiGluBwd
            .prepare::<NoCheckpointing>([
                g_ad.node.clone(),
                u_ad.node.clone(),
                w_ad.node.clone(),
            ])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let g_p = g_ad.primitive;
                let u_p = u_ad.primitive;
                let w_p = w_ad.primitive;
                let out = cuda_moe_weighted_swiglu_fwd(
                    g_p.clone(),
                    u_p.clone(),
                    w_p.clone(),
                    prepend_one,
                );
                prep.finish((g_p, u_p, w_p, prepend_one), out)
            }
            OpsKind::UnTracked(prep) => {
                let out = cuda_moe_weighted_swiglu_fwd(
                    g_ad.primitive,
                    u_ad.primitive,
                    w_ad.primitive,
                    prepend_one,
                );
                prep.finish(out)
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let g_c: Tensor<Cuda, 3> = try_cast(gate).ok().unwrap();
        let u_c: Tensor<Cuda, 3> = try_cast(up).ok().unwrap();
        let w_c: Tensor<Cuda, 2> = try_cast(weights).ok().unwrap();
        let out = cuda_moe_weighted_swiglu_fwd(
            g_c.into_primitive().tensor(),
            u_c.into_primitive().tensor(),
            w_c.into_primitive().tensor(),
            prepend_one,
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let g_c: Tensor<CudaBf16, 3> = try_cast(gate).ok().unwrap();
        let u_c: Tensor<CudaBf16, 3> = try_cast(up).ok().unwrap();
        let w_c: Tensor<CudaBf16, 2> = try_cast(weights).ok().unwrap();
        let out = cuda_moe_weighted_swiglu_fwd(
            g_c.into_primitive().tensor(),
            u_c.into_primitive().tensor(),
            w_c.into_primitive().tensor(),
            prepend_one,
        );
        let out_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        Err((gate, up, weights))
    }
}

// ============================================================================
// Kernel #7 (Wave 31B): Fused [ResidualAdd(BF16/F32->F32)] + RMSNorm + [FiLM]
//   + [Cast->BF16/F32] (`D <= 256`, register-resident fwd, single-pass CTA/batch
//   bwd fusing `d_x`, `d_film`, and `d_gamma` partials with algebraic `A[b, c]`
//   factorization; preserves Smolgen pre-norm `h0` by returning `(x_sum, y)`).
// ============================================================================

#[inline]
fn rmsnorm_d_mode(d: usize) -> (u32, bool) {
    if d <= 128 {
        (0, d == 128)
    } else if d == 192 {
        (1, true)
    } else {
        (2, d == 256)
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn res_rmsnorm_film_fwd_kernel<X: Float, R: Float, G: Float, Y: Float>(
    x: &Array<X>,
    res: &Array<R>,
    gamma: &Array<G>,
    film: &Array<G>,
    x_sum: &mut Array<X>,
    out: &mut Array<Y>,
    inv_rms_out: &mut Array<f32>,
    eps: f32,
    n_len: usize,
    d: usize,
    #[comptime] has_res: bool,
    #[comptime] write_x_sum: bool,
    #[comptime] has_film: bool,
    #[comptime] save_inv_rms: bool,
    #[comptime] d_mode: u32,
    #[comptime] exact_d: bool,
    #[define(X)] _x_dt: StorageType,
    #[define(R)] _r_dt: StorageType,
    #[define(G)] _g_dt: StorageType,
    #[define(Y)] _y_dt: StorageType,
) {
    let lane = UNIT_POS_X as usize;
    let tok = (CUBE_POS_X as usize) * (CUBE_DIM_Y as usize) + (UNIT_POS_Y as usize);
    if tok >= n_len {
        terminate!();
    }
    let batch_idx = CUBE_POS_Y as usize;
    let row = batch_idx * n_len + tok;
    let base = row * d;
    let film_base = batch_idx * (2usize * d);

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let mut sum_sq = zero;

    // Pass 1: Load x (+ res), optionally write x_sum, keep s_k in registers, accumulate sum_sq.
    let c0 = lane;
    let mut s0 = zero;
    if comptime!(exact_d) || c0 < d {
        let mut v = f32::cast_from(x[base + c0]);
        if comptime!(has_res) {
            v += f32::cast_from(res[base + c0]);
            if comptime!(write_x_sum) {
                x_sum[base + c0] = X::cast_from(v);
            }
        }
        s0 = v;
        sum_sq += v * v;
    }

    let c1 = lane + 32usize;
    let mut s1 = zero;
    if comptime!(exact_d) || c1 < d {
        let mut v = f32::cast_from(x[base + c1]);
        if comptime!(has_res) {
            v += f32::cast_from(res[base + c1]);
            if comptime!(write_x_sum) {
                x_sum[base + c1] = X::cast_from(v);
            }
        }
        s1 = v;
        sum_sq += v * v;
    }

    let c2 = lane + 64usize;
    let mut s2 = zero;
    if comptime!(exact_d) || c2 < d {
        let mut v = f32::cast_from(x[base + c2]);
        if comptime!(has_res) {
            v += f32::cast_from(res[base + c2]);
            if comptime!(write_x_sum) {
                x_sum[base + c2] = X::cast_from(v);
            }
        }
        s2 = v;
        sum_sq += v * v;
    }

    let c3 = lane + 96usize;
    let mut s3 = zero;
    if comptime!(exact_d) || c3 < d {
        let mut v = f32::cast_from(x[base + c3]);
        if comptime!(has_res) {
            v += f32::cast_from(res[base + c3]);
            if comptime!(write_x_sum) {
                x_sum[base + c3] = X::cast_from(v);
            }
        }
        s3 = v;
        sum_sq += v * v;
    }

    let c4 = lane + 128usize;
    let mut s4 = zero;
    if comptime!(d_mode >= 1) {
        if comptime!(exact_d) || c4 < d {
            let mut v = f32::cast_from(x[base + c4]);
            if comptime!(has_res) {
                v += f32::cast_from(res[base + c4]);
                if comptime!(write_x_sum) {
                    x_sum[base + c4] = X::cast_from(v);
                }
            }
            s4 = v;
            sum_sq += v * v;
        }
    }

    let c5 = lane + 160usize;
    let mut s5 = zero;
    if comptime!(d_mode >= 1) {
        if comptime!(exact_d) || c5 < d {
            let mut v = f32::cast_from(x[base + c5]);
            if comptime!(has_res) {
                v += f32::cast_from(res[base + c5]);
                if comptime!(write_x_sum) {
                    x_sum[base + c5] = X::cast_from(v);
                }
            }
            s5 = v;
            sum_sq += v * v;
        }
    }

    let c6 = lane + 192usize;
    let mut s6 = zero;
    if comptime!(d_mode == 2) {
        if comptime!(exact_d) || c6 < d {
            let mut v = f32::cast_from(x[base + c6]);
            if comptime!(has_res) {
                v += f32::cast_from(res[base + c6]);
                if comptime!(write_x_sum) {
                    x_sum[base + c6] = X::cast_from(v);
                }
            }
            s6 = v;
            sum_sq += v * v;
        }
    }

    let c7 = lane + 224usize;
    let mut s7 = zero;
    if comptime!(d_mode == 2) {
        if comptime!(exact_d) || c7 < d {
            let mut v = f32::cast_from(x[base + c7]);
            if comptime!(has_res) {
                v += f32::cast_from(res[base + c7]);
                if comptime!(write_x_sum) {
                    x_sum[base + c7] = X::cast_from(v);
                }
            }
            s7 = v;
            sum_sq += v * v;
        }
    }

    let total_sq = plane_sum(sum_sq);
    let inv_r = one / (total_sq / (d as f32) + eps).sqrt();
    if comptime!(save_inv_rms) {
        if lane == 0usize {
            inv_rms_out[row] = inv_r;
        }
    }

    // Pass 2: Normalize + optional FiLM + cast directly from registers (0 reloads of x/res!).
    if comptime!(exact_d) || c0 < d {
        let mut h = s0 * inv_r * f32::cast_from(gamma[c0]);
        if comptime!(has_film) {
            h = (one + f32::cast_from(film[film_base + c0])) * h
                + f32::cast_from(film[film_base + d + c0]);
        }
        out[base + c0] = Y::cast_from(h);
    }
    if comptime!(exact_d) || c1 < d {
        let mut h = s1 * inv_r * f32::cast_from(gamma[c1]);
        if comptime!(has_film) {
            h = (one + f32::cast_from(film[film_base + c1])) * h
                + f32::cast_from(film[film_base + d + c1]);
        }
        out[base + c1] = Y::cast_from(h);
    }
    if comptime!(exact_d) || c2 < d {
        let mut h = s2 * inv_r * f32::cast_from(gamma[c2]);
        if comptime!(has_film) {
            h = (one + f32::cast_from(film[film_base + c2])) * h
                + f32::cast_from(film[film_base + d + c2]);
        }
        out[base + c2] = Y::cast_from(h);
    }
    if comptime!(exact_d) || c3 < d {
        let mut h = s3 * inv_r * f32::cast_from(gamma[c3]);
        if comptime!(has_film) {
            h = (one + f32::cast_from(film[film_base + c3])) * h
                + f32::cast_from(film[film_base + d + c3]);
        }
        out[base + c3] = Y::cast_from(h);
    }
    if comptime!(d_mode >= 1) {
        if comptime!(exact_d) || c4 < d {
            let mut h = s4 * inv_r * f32::cast_from(gamma[c4]);
            if comptime!(has_film) {
                h = (one + f32::cast_from(film[film_base + c4])) * h
                    + f32::cast_from(film[film_base + d + c4]);
            }
            out[base + c4] = Y::cast_from(h);
        }
        if comptime!(exact_d) || c5 < d {
            let mut h = s5 * inv_r * f32::cast_from(gamma[c5]);
            if comptime!(has_film) {
                h = (one + f32::cast_from(film[film_base + c5])) * h
                    + f32::cast_from(film[film_base + d + c5]);
            }
            out[base + c5] = Y::cast_from(h);
        }
    }
    if comptime!(d_mode == 2) {
        if comptime!(exact_d) || c6 < d {
            let mut h = s6 * inv_r * f32::cast_from(gamma[c6]);
            if comptime!(has_film) {
                h = (one + f32::cast_from(film[film_base + c6])) * h
                    + f32::cast_from(film[film_base + d + c6]);
            }
            out[base + c6] = Y::cast_from(h);
        }
        if comptime!(exact_d) || c7 < d {
            let mut h = s7 * inv_r * f32::cast_from(gamma[c7]);
            if comptime!(has_film) {
                h = (one + f32::cast_from(film[film_base + c7])) * h
                    + f32::cast_from(film[film_base + d + c7]);
            }
            out[base + c7] = Y::cast_from(h);
        }
    }
}

/// Single-pass CTA-per-batch backward kernel for `RMSNorm + [FiLM] + [Cast]`:
/// reads `x_sum` and `dy` ONCE, computes `dx`, complete `d_film[b, 0..2*D]`, and per-batch
/// `d_gamma_partials[b, 0..D]` using the algebraic factorization
/// `A[b, c] = sum_n (dy[b, n, c] * inv_r[b, n] * x_sum[b, n, c])`:
/// - `d_fg[b, c] = gamma[c] * A[b, c]`
/// - `d_gamma_partial[b, c] = (1 + fg[b, c]) * A[b, c]`
/// - `d_fb[b, c] = sum_n dy[b, n, c]`
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn rmsnorm_film_bwd_kernel<X: Float, G: Float, Y: Float>(
    x_sum: &Array<X>,
    gamma: &Array<G>,
    film: &Array<G>,
    dy: &Array<Y>,
    inv_rms: &Array<f32>,
    dx: &mut Array<X>,
    d_film: &mut Array<G>,
    d_gamma_partials: &mut Array<f32>,
    n_len: usize,
    d: usize,
    #[comptime] has_film: bool,
    #[comptime] need_dx: bool,
    #[comptime] need_dg: bool,
    #[comptime] need_dfilm: bool,
    #[comptime] d_mode: u32,
    #[comptime] exact_d: bool,
    #[define(X)] _x_dt: StorageType,
    #[define(G)] _g_dt: StorageType,
    #[define(Y)] _y_dt: StorageType,
) {
    let lane = UNIT_POS_X as usize;
    let warp_id = UNIT_POS_Y as usize;
    let batch_idx = CUBE_POS_X as usize;
    let film_base = batch_idx * (2usize * d);

    let smem_stride = comptime!(if d_mode == 0 {
        128usize
    } else if d_mode == 1 {
        192usize
    } else {
        256usize
    });
    let mut s_a = SharedMemory::<f32>::new(comptime!(if need_dg || need_dfilm {
        4usize * smem_stride
    } else {
        1usize
    }));
    let mut s_fb = SharedMemory::<f32>::new(comptime!(if need_dfilm {
        4usize * smem_stride
    } else {
        1usize
    }));

    let zero = f32::new(0.0_f32);
    let one = f32::new(1.0_f32);
    let inv_d = one / (d as f32);

    let c0 = lane;
    let c1 = lane + 32usize;
    let c2 = lane + 64usize;
    let c3 = lane + 96usize;
    let c4 = lane + 128usize;
    let c5 = lane + 160usize;
    let c6 = lane + 192usize;
    let c7 = lane + 224usize;

    // Preload eff_g[k] = gamma[c] * (1 + fg[b, c]) once per batch.
    let mut eg0 = zero;
    if comptime!(exact_d) || c0 < d {
        let mut g = f32::cast_from(gamma[c0]);
        if comptime!(has_film) {
            g *= one + f32::cast_from(film[film_base + c0]);
        }
        eg0 = g;
    }
    let mut eg1 = zero;
    if comptime!(exact_d) || c1 < d {
        let mut g = f32::cast_from(gamma[c1]);
        if comptime!(has_film) {
            g *= one + f32::cast_from(film[film_base + c1]);
        }
        eg1 = g;
    }
    let mut eg2 = zero;
    if comptime!(exact_d) || c2 < d {
        let mut g = f32::cast_from(gamma[c2]);
        if comptime!(has_film) {
            g *= one + f32::cast_from(film[film_base + c2]);
        }
        eg2 = g;
    }
    let mut eg3 = zero;
    if comptime!(exact_d) || c3 < d {
        let mut g = f32::cast_from(gamma[c3]);
        if comptime!(has_film) {
            g *= one + f32::cast_from(film[film_base + c3]);
        }
        eg3 = g;
    }
    let mut eg4 = zero;
    let mut eg5 = zero;
    if comptime!(d_mode >= 1) {
        if comptime!(exact_d) || c4 < d {
            let mut g = f32::cast_from(gamma[c4]);
            if comptime!(has_film) {
                g *= one + f32::cast_from(film[film_base + c4]);
            }
            eg4 = g;
        }
        if comptime!(exact_d) || c5 < d {
            let mut g = f32::cast_from(gamma[c5]);
            if comptime!(has_film) {
                g *= one + f32::cast_from(film[film_base + c5]);
            }
            eg5 = g;
        }
    }
    let mut eg6 = zero;
    let mut eg7 = zero;
    if comptime!(d_mode == 2) {
        if comptime!(exact_d) || c6 < d {
            let mut g = f32::cast_from(gamma[c6]);
            if comptime!(has_film) {
                g *= one + f32::cast_from(film[film_base + c6]);
            }
            eg6 = g;
        }
        if comptime!(exact_d) || c7 < d {
            let mut g = f32::cast_from(gamma[c7]);
            if comptime!(has_film) {
                g *= one + f32::cast_from(film[film_base + c7]);
            }
            eg7 = g;
        }
    }

    let mut aa0 = zero;
    let mut aa1 = zero;
    let mut aa2 = zero;
    let mut aa3 = zero;
    let mut aa4 = zero;
    let mut aa5 = zero;
    let mut aa6 = zero;
    let mut aa7 = zero;

    let mut fb0 = zero;
    let mut fb1 = zero;
    let mut fb2 = zero;
    let mut fb3 = zero;
    let mut fb4 = zero;
    let mut fb5 = zero;
    let mut fb6 = zero;
    let mut fb7 = zero;

    let mut tok = warp_id;
    while tok < n_len {
        let row = batch_idx * n_len + tok;
        let base = row * d;
        let inv_r = inv_rms[row];
        let mut dot = zero;

        let mut s0 = zero;
        let mut y0 = zero;
        if comptime!(exact_d) || c0 < d {
            s0 = f32::cast_from(x_sum[base + c0]);
            y0 = f32::cast_from(dy[base + c0]);
            if comptime!(need_dx) {
                dot += eg0 * y0 * s0;
            }
            if comptime!(need_dg || need_dfilm) {
                aa0 += (y0 * inv_r) * s0;
            }
            if comptime!(need_dfilm) {
                fb0 += y0;
            }
        }
        let mut s1 = zero;
        let mut y1 = zero;
        if comptime!(exact_d) || c1 < d {
            s1 = f32::cast_from(x_sum[base + c1]);
            y1 = f32::cast_from(dy[base + c1]);
            if comptime!(need_dx) {
                dot += eg1 * y1 * s1;
            }
            if comptime!(need_dg || need_dfilm) {
                aa1 += (y1 * inv_r) * s1;
            }
            if comptime!(need_dfilm) {
                fb1 += y1;
            }
        }
        let mut s2 = zero;
        let mut y2 = zero;
        if comptime!(exact_d) || c2 < d {
            s2 = f32::cast_from(x_sum[base + c2]);
            y2 = f32::cast_from(dy[base + c2]);
            if comptime!(need_dx) {
                dot += eg2 * y2 * s2;
            }
            if comptime!(need_dg || need_dfilm) {
                aa2 += (y2 * inv_r) * s2;
            }
            if comptime!(need_dfilm) {
                fb2 += y2;
            }
        }
        let mut s3 = zero;
        let mut y3 = zero;
        if comptime!(exact_d) || c3 < d {
            s3 = f32::cast_from(x_sum[base + c3]);
            y3 = f32::cast_from(dy[base + c3]);
            if comptime!(need_dx) {
                dot += eg3 * y3 * s3;
            }
            if comptime!(need_dg || need_dfilm) {
                aa3 += (y3 * inv_r) * s3;
            }
            if comptime!(need_dfilm) {
                fb3 += y3;
            }
        }
        let mut s4 = zero;
        let mut y4 = zero;
        let mut s5 = zero;
        let mut y5 = zero;
        if comptime!(d_mode >= 1) {
            if comptime!(exact_d) || c4 < d {
                s4 = f32::cast_from(x_sum[base + c4]);
                y4 = f32::cast_from(dy[base + c4]);
                if comptime!(need_dx) {
                    dot += eg4 * y4 * s4;
                }
                if comptime!(need_dg || need_dfilm) {
                    aa4 += (y4 * inv_r) * s4;
                }
                if comptime!(need_dfilm) {
                    fb4 += y4;
                }
            }
            if comptime!(exact_d) || c5 < d {
                s5 = f32::cast_from(x_sum[base + c5]);
                y5 = f32::cast_from(dy[base + c5]);
                if comptime!(need_dx) {
                    dot += eg5 * y5 * s5;
                }
                if comptime!(need_dg || need_dfilm) {
                    aa5 += (y5 * inv_r) * s5;
                }
                if comptime!(need_dfilm) {
                    fb5 += y5;
                }
            }
        }
        let mut s6 = zero;
        let mut y6 = zero;
        let mut s7 = zero;
        let mut y7 = zero;
        if comptime!(d_mode == 2) {
            if comptime!(exact_d) || c6 < d {
                s6 = f32::cast_from(x_sum[base + c6]);
                y6 = f32::cast_from(dy[base + c6]);
                if comptime!(need_dx) {
                    dot += eg6 * y6 * s6;
                }
                if comptime!(need_dg || need_dfilm) {
                    aa6 += (y6 * inv_r) * s6;
                }
                if comptime!(need_dfilm) {
                    fb6 += y6;
                }
            }
            if comptime!(exact_d) || c7 < d {
                s7 = f32::cast_from(x_sum[base + c7]);
                y7 = f32::cast_from(dy[base + c7]);
                if comptime!(need_dx) {
                    dot += eg7 * y7 * s7;
                }
                if comptime!(need_dg || need_dfilm) {
                    aa7 += (y7 * inv_r) * s7;
                }
                if comptime!(need_dfilm) {
                    fb7 += y7;
                }
            }
        }

        if comptime!(need_dx) {
            let dot_sum = plane_sum(dot);
            let coeff = inv_r * inv_r * inv_d * dot_sum;
            if comptime!(exact_d) || c0 < d {
                dx[base + c0] = X::cast_from(inv_r * (eg0 * y0 - s0 * coeff));
            }
            if comptime!(exact_d) || c1 < d {
                dx[base + c1] = X::cast_from(inv_r * (eg1 * y1 - s1 * coeff));
            }
            if comptime!(exact_d) || c2 < d {
                dx[base + c2] = X::cast_from(inv_r * (eg2 * y2 - s2 * coeff));
            }
            if comptime!(exact_d) || c3 < d {
                dx[base + c3] = X::cast_from(inv_r * (eg3 * y3 - s3 * coeff));
            }
            if comptime!(d_mode >= 1) {
                if comptime!(exact_d) || c4 < d {
                    dx[base + c4] = X::cast_from(inv_r * (eg4 * y4 - s4 * coeff));
                }
                if comptime!(exact_d) || c5 < d {
                    dx[base + c5] = X::cast_from(inv_r * (eg5 * y5 - s5 * coeff));
                }
            }
            if comptime!(d_mode == 2) {
                if comptime!(exact_d) || c6 < d {
                    dx[base + c6] = X::cast_from(inv_r * (eg6 * y6 - s6 * coeff));
                }
                if comptime!(exact_d) || c7 < d {
                    dx[base + c7] = X::cast_from(inv_r * (eg7 * y7 - s7 * coeff));
                }
            }
        }

        tok += 4usize;
    }

    // Cross-warp reduction of A[b, c] & fb[b, c] via SMEM (zero atomics).
    if comptime!(need_dg || need_dfilm) {
        let w_off = warp_id * smem_stride;
        if comptime!(exact_d) || c0 < d {
            s_a[w_off + c0] = aa0;
            if comptime!(need_dfilm) {
                s_fb[w_off + c0] = fb0;
            }
        }
        if comptime!(exact_d) || c1 < d {
            s_a[w_off + c1] = aa1;
            if comptime!(need_dfilm) {
                s_fb[w_off + c1] = fb1;
            }
        }
        if comptime!(exact_d) || c2 < d {
            s_a[w_off + c2] = aa2;
            if comptime!(need_dfilm) {
                s_fb[w_off + c2] = fb2;
            }
        }
        if comptime!(exact_d) || c3 < d {
            s_a[w_off + c3] = aa3;
            if comptime!(need_dfilm) {
                s_fb[w_off + c3] = fb3;
            }
        }
        if comptime!(d_mode >= 1) {
            if comptime!(exact_d) || c4 < d {
                s_a[w_off + c4] = aa4;
                if comptime!(need_dfilm) {
                    s_fb[w_off + c4] = fb4;
                }
            }
            if comptime!(exact_d) || c5 < d {
                s_a[w_off + c5] = aa5;
                if comptime!(need_dfilm) {
                    s_fb[w_off + c5] = fb5;
                }
            }
        }
        if comptime!(d_mode == 2) {
            if comptime!(exact_d) || c6 < d {
                s_a[w_off + c6] = aa6;
                if comptime!(need_dfilm) {
                    s_fb[w_off + c6] = fb6;
                }
            }
            if comptime!(exact_d) || c7 < d {
                s_a[w_off + c7] = aa7;
                if comptime!(need_dfilm) {
                    s_fb[w_off + c7] = fb7;
                }
            }
        }

        sync_cube();

        if warp_id == 0usize {
            let s1_off = smem_stride;
            let s2_off = 2usize * smem_stride;
            let s3_off = 3usize * smem_stride;
            let dg_base = batch_idx * d;

            if comptime!(exact_d) || c0 < d {
                let ta = s_a[c0] + s_a[s1_off + c0] + s_a[s2_off + c0] + s_a[s3_off + c0];
                if comptime!(need_dfilm) {
                    let tfb = s_fb[c0] + s_fb[s1_off + c0] + s_fb[s2_off + c0] + s_fb[s3_off + c0];
                    d_film[film_base + c0] = G::cast_from(f32::cast_from(gamma[c0]) * ta);
                    d_film[film_base + d + c0] = G::cast_from(tfb);
                }
                if comptime!(need_dg) {
                    let sc = if comptime!(has_film) {
                        one + f32::cast_from(film[film_base + c0])
                    } else {
                        one
                    };
                    d_gamma_partials[dg_base + c0] = sc * ta;
                }
            }
            if comptime!(exact_d) || c1 < d {
                let ta = s_a[c1] + s_a[s1_off + c1] + s_a[s2_off + c1] + s_a[s3_off + c1];
                if comptime!(need_dfilm) {
                    let tfb = s_fb[c1] + s_fb[s1_off + c1] + s_fb[s2_off + c1] + s_fb[s3_off + c1];
                    d_film[film_base + c1] = G::cast_from(f32::cast_from(gamma[c1]) * ta);
                    d_film[film_base + d + c1] = G::cast_from(tfb);
                }
                if comptime!(need_dg) {
                    let sc = if comptime!(has_film) {
                        one + f32::cast_from(film[film_base + c1])
                    } else {
                        one
                    };
                    d_gamma_partials[dg_base + c1] = sc * ta;
                }
            }
            if comptime!(exact_d) || c2 < d {
                let ta = s_a[c2] + s_a[s1_off + c2] + s_a[s2_off + c2] + s_a[s3_off + c2];
                if comptime!(need_dfilm) {
                    let tfb = s_fb[c2] + s_fb[s1_off + c2] + s_fb[s2_off + c2] + s_fb[s3_off + c2];
                    d_film[film_base + c2] = G::cast_from(f32::cast_from(gamma[c2]) * ta);
                    d_film[film_base + d + c2] = G::cast_from(tfb);
                }
                if comptime!(need_dg) {
                    let sc = if comptime!(has_film) {
                        one + f32::cast_from(film[film_base + c2])
                    } else {
                        one
                    };
                    d_gamma_partials[dg_base + c2] = sc * ta;
                }
            }
            if comptime!(exact_d) || c3 < d {
                let ta = s_a[c3] + s_a[s1_off + c3] + s_a[s2_off + c3] + s_a[s3_off + c3];
                if comptime!(need_dfilm) {
                    let tfb = s_fb[c3] + s_fb[s1_off + c3] + s_fb[s2_off + c3] + s_fb[s3_off + c3];
                    d_film[film_base + c3] = G::cast_from(f32::cast_from(gamma[c3]) * ta);
                    d_film[film_base + d + c3] = G::cast_from(tfb);
                }
                if comptime!(need_dg) {
                    let sc = if comptime!(has_film) {
                        one + f32::cast_from(film[film_base + c3])
                    } else {
                        one
                    };
                    d_gamma_partials[dg_base + c3] = sc * ta;
                }
            }
            if comptime!(d_mode >= 1) {
                if comptime!(exact_d) || c4 < d {
                    let ta = s_a[c4] + s_a[s1_off + c4] + s_a[s2_off + c4] + s_a[s3_off + c4];
                    if comptime!(need_dfilm) {
                        let tfb =
                            s_fb[c4] + s_fb[s1_off + c4] + s_fb[s2_off + c4] + s_fb[s3_off + c4];
                        d_film[film_base + c4] = G::cast_from(f32::cast_from(gamma[c4]) * ta);
                        d_film[film_base + d + c4] = G::cast_from(tfb);
                    }
                    if comptime!(need_dg) {
                        let sc = if comptime!(has_film) {
                            one + f32::cast_from(film[film_base + c4])
                        } else {
                            one
                        };
                        d_gamma_partials[dg_base + c4] = sc * ta;
                    }
                }
                if comptime!(exact_d) || c5 < d {
                    let ta = s_a[c5] + s_a[s1_off + c5] + s_a[s2_off + c5] + s_a[s3_off + c5];
                    if comptime!(need_dfilm) {
                        let tfb =
                            s_fb[c5] + s_fb[s1_off + c5] + s_fb[s2_off + c5] + s_fb[s3_off + c5];
                        d_film[film_base + c5] = G::cast_from(f32::cast_from(gamma[c5]) * ta);
                        d_film[film_base + d + c5] = G::cast_from(tfb);
                    }
                    if comptime!(need_dg) {
                        let sc = if comptime!(has_film) {
                            one + f32::cast_from(film[film_base + c5])
                        } else {
                            one
                        };
                        d_gamma_partials[dg_base + c5] = sc * ta;
                    }
                }
            }
            if comptime!(d_mode == 2) {
                if comptime!(exact_d) || c6 < d {
                    let ta = s_a[c6] + s_a[s1_off + c6] + s_a[s2_off + c6] + s_a[s3_off + c6];
                    if comptime!(need_dfilm) {
                        let tfb =
                            s_fb[c6] + s_fb[s1_off + c6] + s_fb[s2_off + c6] + s_fb[s3_off + c6];
                        d_film[film_base + c6] = G::cast_from(f32::cast_from(gamma[c6]) * ta);
                        d_film[film_base + d + c6] = G::cast_from(tfb);
                    }
                    if comptime!(need_dg) {
                        let sc = if comptime!(has_film) {
                            one + f32::cast_from(film[film_base + c6])
                        } else {
                            one
                        };
                        d_gamma_partials[dg_base + c6] = sc * ta;
                    }
                }
                if comptime!(exact_d) || c7 < d {
                    let ta = s_a[c7] + s_a[s1_off + c7] + s_a[s2_off + c7] + s_a[s3_off + c7];
                    if comptime!(need_dfilm) {
                        let tfb =
                            s_fb[c7] + s_fb[s1_off + c7] + s_fb[s2_off + c7] + s_fb[s3_off + c7];
                        d_film[film_base + c7] = G::cast_from(f32::cast_from(gamma[c7]) * ta);
                        d_film[film_base + d + c7] = G::cast_from(tfb);
                    }
                    if comptime!(need_dg) {
                        let sc = if comptime!(has_film) {
                            one + f32::cast_from(film[film_base + c7])
                        } else {
                            one
                        };
                        d_gamma_partials[dg_base + c7] = sc * ta;
                    }
                }
            }
        }
    }
}

#[derive(Debug)]
struct ResRmsNormFilmFwdOp {
    x: TensorIr,
    res: Option<TensorIr>,
    gamma: TensorIr,
    film: Option<TensorIr>,
    x_sum: Option<TensorIr>,
    out: TensorIr,
    inv_rms: Option<TensorIr>,
    eps: f32,
}

impl Operation<CudaRt> for ResRmsNormFilmFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.x));
        let res = self
            .res
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCuda>(ir)));
        let gamma = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gamma));
        let film = self
            .film
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCuda>(ir)));

        let x_dt = x.dtype;
        let r_dt = res.as_ref().map(|t| t.dtype).unwrap_or(x_dt);
        let g_dt = gamma.dtype;
        let y_dt = self.out.dtype;

        let shape = self.out.shape.clone();
        let b = shape[0];
        let n = shape[1];
        let d = shape[2];

        let out = empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), shape, y_dt);
        let x_sum_t = self.x_sum.as_ref().map(|ir| {
            empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), ir.shape.clone(), x_dt)
        });
        let inv_rms_t = self.inv_rms.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                x.client.clone(),
                x.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });

        let dummy = |dt: DType| {
            empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), Shape::from([1]), dt)
        };

        if b > 0 && n > 0 && d > 0 {
            let has_res = res.is_some();
            let write_x_sum = x_sum_t.is_some();
            let has_film = film.is_some();
            let save_inv_rms = inv_rms_t.is_some();
            let (d_mode, exact_d) = rmsnorm_d_mode(d);

            let warps = n.min(4);
            let cube_dim = CubeDim::new_2d(32, warps as u32);
            let cube_count = CubeCount::Static(n.div_ceil(warps) as u32, b as u32, 1);

            let res_arg = match res {
                Some(r) => r.into_array_arg(),
                None => x.clone().into_array_arg(),
            };
            let film_arg = match film {
                Some(f) => f.into_array_arg(),
                None => gamma.clone().into_array_arg(),
            };
            let x_sum_arg = x_sum_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy(x_dt).into_array_arg());
            let inv_arg = inv_rms_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy(DType::F32).into_array_arg());

            unsafe {
                res_rmsnorm_film_fwd_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    x.into_array_arg(),
                    res_arg,
                    gamma.into_array_arg(),
                    film_arg,
                    x_sum_arg,
                    out.clone().into_array_arg(),
                    inv_arg,
                    self.eps,
                    n,
                    d,
                    has_res,
                    write_x_sum,
                    has_film,
                    save_inv_rms,
                    d_mode,
                    exact_d,
                    x_dt.into(),
                    r_dt.into(),
                    g_dt.into(),
                    y_dt.into(),
                );
            }
        }

        if let (Some(ir), Some(t)) = (&self.x_sum, x_sum_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
        if let (Some(ir), Some(t)) = (&self.inv_rms, inv_rms_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

#[derive(Debug)]
struct RmsNormFilmBwdOp {
    x_sum: TensorIr,
    gamma: TensorIr,
    film: Option<TensorIr>,
    dy: TensorIr,
    inv_rms: TensorIr,
    dx: Option<TensorIr>,
    d_gamma: Option<TensorIr>,
    d_film: Option<TensorIr>,
}

impl Operation<CudaRt> for RmsNormFilmBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let x_sum = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.x_sum));
        let gamma = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.gamma));
        let film = self
            .film
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCuda>(ir)));
        let dy = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dy));
        let inv_rms = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.inv_rms));

        let x_dt = x_sum.dtype;
        let g_dt = gamma.dtype;
        let y_dt = dy.dtype;
        let shape = self.x_sum.shape.clone();
        let b = shape[0];
        let n = shape[1];
        let d = shape[2];

        let dx_t = self.dx.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                x_sum.client.clone(),
                x_sum.device.clone(),
                ir.shape.clone(),
                x_dt,
            )
        });
        let dg_t = self.d_gamma.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                x_sum.client.clone(),
                x_sum.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });
        let dfilm_t = self.d_film.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                x_sum.client.clone(),
                x_sum.device.clone(),
                ir.shape.clone(),
                g_dt,
            )
        });

        let dummy = |dt: DType| {
            empty_device_contiguous_dtype(
                x_sum.client.clone(),
                x_sum.device.clone(),
                Shape::from([1]),
                dt,
            )
        };

        if b > 0 && n > 0 && d > 0 {
            let has_film = film.is_some();
            let need_dx = dx_t.is_some();
            let need_dg = dg_t.is_some();
            let need_dfilm = dfilm_t.is_some();
            let (d_mode, exact_d) = rmsnorm_d_mode(d);

            let partials_t = if need_dg && b > 1 {
                Some(empty_device_contiguous_dtype(
                    x_sum.client.clone(),
                    x_sum.device.clone(),
                    Shape::from([b, d]),
                    DType::F32,
                ))
            } else {
                None
            };

            let film_arg = match film {
                Some(f) => f.into_array_arg(),
                None => gamma.clone().into_array_arg(),
            };
            let dx_arg = dx_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy(x_dt).into_array_arg());
            let dfilm_arg = dfilm_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy(g_dt).into_array_arg());
            let dg_part_arg = if let Some(ref p) = partials_t {
                p.clone().into_array_arg()
            } else if let Some(ref dg) = dg_t {
                dg.clone().into_array_arg()
            } else {
                dummy(DType::F32).into_array_arg()
            };

            let cube_dim = CubeDim::new_2d(32, 4);
            let cube_count = CubeCount::Static(b as u32, 1, 1);
            unsafe {
                rmsnorm_film_bwd_kernel::launch_unchecked(
                    &x_sum.client,
                    cube_count,
                    cube_dim,
                    x_sum.clone().into_array_arg(),
                    gamma.into_array_arg(),
                    film_arg,
                    dy.into_array_arg(),
                    inv_rms.into_array_arg(),
                    dx_arg,
                    dfilm_arg,
                    dg_part_arg,
                    n,
                    d,
                    has_film,
                    need_dx,
                    need_dg,
                    need_dfilm,
                    d_mode,
                    exact_d,
                    x_dt.into(),
                    g_dt.into(),
                    y_dt.into(),
                );
            }

            if let (Some(partials), Some(dg)) = (partials_t, &dg_t) {
                let cube_dim2 = CubeDim::new_1d(64);
                let cube_count2 = CubeCount::Static(d.div_ceil(64) as u32, 1, 1);
                unsafe {
                    rmsnorm_bwd_dgamma_stage2_kernel::launch_unchecked(
                        &dg.client,
                        cube_count2,
                        cube_dim2,
                        partials.into_array_arg(),
                        dg.clone().into_array_arg(),
                        d,
                        b,
                    );
                }
            }
        }

        if let (Some(ir), Some(t)) = (&self.dx, dx_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_gamma, dg_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_film, dfilm_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cuda_res_rmsnorm_film_fwd(
    x: FusionTensor<CudaRt>,
    res: Option<FusionTensor<CudaRt>>,
    gamma: FusionTensor<CudaRt>,
    film: Option<FusionTensor<CudaRt>>,
    eps: f32,
    out_dtype: DType,
    write_x_sum: bool,
    save_inv_rms: bool,
) -> (
    Option<FusionTensor<CudaRt>>,
    FusionTensor<CudaRt>,
    Option<FusionTensor<CudaRt>>,
) {
    let client = x.client.clone();
    let shape = x.shape.clone();
    let x_dt = x.dtype;
    let num_rows = shape[0] * shape[1];

    let mut streams = OperationStreams::default();
    streams.tensor(&x);
    if let Some(ref r) = res {
        streams.tensor(r);
    }
    streams.tensor(&gamma);
    if let Some(ref f) = film {
        streams.tensor(f);
    }

    let x_ir = x.into_ir();
    let res_ir = res.map(|r| r.into_ir());
    let g_ir = gamma.into_ir();
    let film_ir = film.map(|f| f.into_ir());

    let x_sum_ir =
        write_x_sum.then(|| TensorIr::uninit(client.create_empty_handle(), shape.clone(), x_dt));
    let out_ir = TensorIr::uninit(client.create_empty_handle(), shape, out_dtype);
    let inv_ir = save_inv_rms.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([num_rows]),
            DType::F32,
        )
    });

    let mut inputs = Vec::with_capacity(4);
    inputs.push(x_ir.clone());
    if let Some(ref r) = res_ir {
        inputs.push(r.clone());
    }
    inputs.push(g_ir.clone());
    if let Some(ref f) = film_ir {
        inputs.push(f.clone());
    }

    let mut outputs = Vec::with_capacity(3);
    if let Some(ref s) = x_sum_ir {
        outputs.push(s.clone());
    }
    outputs.push(out_ir.clone());
    if let Some(ref i) = inv_ir {
        outputs.push(i.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_res_rmsnorm_film_fwd",
        &inputs,
        &outputs,
    ));
    let op = ResRmsNormFilmFwdOp {
        x: x_ir,
        res: res_ir,
        gamma: g_ir,
        film: film_ir,
        x_sum: x_sum_ir,
        out: out_ir,
        inv_rms: inv_ir,
        eps,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let x_sum = if write_x_sum { outs.next() } else { None };
    let out = outs.next().unwrap();
    let inv_rms = if save_inv_rms { outs.next() } else { None };
    (x_sum, out, inv_rms)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cuda_rmsnorm_film_bwd(
    x_sum: FusionTensor<CudaRt>,
    gamma: FusionTensor<CudaRt>,
    film: Option<FusionTensor<CudaRt>>,
    dy: FusionTensor<CudaRt>,
    inv_rms: FusionTensor<CudaRt>,
    need_dx: bool,
    need_dg: bool,
    need_dfilm: bool,
) -> (
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
) {
    let client = x_sum.client.clone();
    let x_shape = x_sum.shape.clone();
    let x_dt = x_sum.dtype;
    let g_shape = gamma.shape.clone();
    let g_dt = gamma.dtype;
    let f_shape = film.as_ref().map(|f| f.shape.clone());

    let mut streams = OperationStreams::default();
    streams.tensor(&x_sum);
    streams.tensor(&gamma);
    if let Some(ref f) = film {
        streams.tensor(f);
    }
    streams.tensor(&dy);
    streams.tensor(&inv_rms);

    let x_ir = x_sum.into_ir();
    let g_ir = gamma.into_ir();
    let f_ir = film.map(|f| f.into_ir());
    let dy_ir = dy.into_ir();
    let inv_ir = inv_rms.into_ir();

    let dx_ir = need_dx.then(|| TensorIr::uninit(client.create_empty_handle(), x_shape, x_dt));
    let dg_ir =
        need_dg.then(|| TensorIr::uninit(client.create_empty_handle(), g_shape, DType::F32));
    let df_ir = if need_dfilm {
        f_shape.map(|s| TensorIr::uninit(client.create_empty_handle(), s, g_dt))
    } else {
        None
    };

    let mut inputs = Vec::with_capacity(5);
    inputs.push(x_ir.clone());
    inputs.push(g_ir.clone());
    if let Some(ref f) = f_ir {
        inputs.push(f.clone());
    }
    inputs.push(dy_ir.clone());
    inputs.push(inv_ir.clone());

    let mut outputs = Vec::with_capacity(3);
    if let Some(ref d) = dx_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dg_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = df_ir {
        outputs.push(d.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_rmsnorm_film_bwd",
        &inputs,
        &outputs,
    ));
    let op = RmsNormFilmBwdOp {
        x_sum: x_ir,
        gamma: g_ir,
        film: f_ir,
        dy: dy_ir,
        inv_rms: inv_ir,
        dx: dx_ir,
        d_gamma: dg_ir,
        d_film: df_ir,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dx = if need_dx { outs.next() } else { None };
    let dg = if need_dg { outs.next() } else { None };
    let df = if need_dfilm { outs.next() } else { None };
    (dx, dg, df)
}

#[inline]
fn cast_fusion_if_needed(t: FusionTensor<CudaRt>, target: DType) -> FusionTensor<CudaRt> {
    if t.dtype == target {
        t
    } else {
        let fd = match target {
            DType::BF16 => burn_core::tensor::FloatDType::BF16,
            DType::F16 => burn_core::tensor::FloatDType::F16,
            DType::F64 => burn_core::tensor::FloatDType::F64,
            _ => burn_core::tensor::FloatDType::F32,
        };
        Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(t))
            .cast(fd)
            .into_primitive()
            .tensor()
    }
}

#[derive(Debug)]
struct FusedResAddBwd;

impl Backward<Cuda, 2> for FusedResAddBwd {
    type State = (DType, DType);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (x_dt, res_dt) = ops.state;
        let d_sum = grads.consume::<Cuda>(&ops.node);
        let [parent_x, parent_r] = ops.parents;
        match (parent_x, parent_r) {
            (Some(nx), Some(nr)) => {
                grads.register::<Cuda>(nx.id, cast_fusion_if_needed(d_sum.clone(), x_dt));
                grads.register::<Cuda>(nr.id, cast_fusion_if_needed(d_sum, res_dt));
            }
            (Some(nx), None) => {
                grads.register::<Cuda>(nx.id, cast_fusion_if_needed(d_sum, x_dt));
            }
            (None, Some(nr)) => {
                grads.register::<Cuda>(nr.id, cast_fusion_if_needed(d_sum, res_dt));
            }
            (None, None) => {}
        }
    }
}

#[derive(Debug)]
struct FusedRmsNormFilm2Bwd;

impl Backward<Cuda, 2> for FusedRmsNormFilm2Bwd {
    type State = (
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
    );

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (x_sum, gamma, inv_rms) = ops.state;
        let dy = grads.consume::<Cuda>(&ops.node);
        let [parent_x, parent_g] = ops.parents;
        let need_dx = parent_x.is_some();
        let need_dg = parent_g.is_some();
        if !need_dx && !need_dg {
            return;
        }
        let (dx, dg, _) =
            cuda_rmsnorm_film_bwd(x_sum, gamma, None, dy, inv_rms, need_dx, need_dg, false);
        if let (Some(n), Some(g)) = (parent_x, dx) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_g, dg) {
            grads.register::<Cuda>(n.id, g);
        }
    }
}

#[derive(Debug)]
struct FusedRmsNormFilm3Bwd;

impl Backward<Cuda, 3> for FusedRmsNormFilm3Bwd {
    type State = (
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
    );

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (x_sum, gamma, film, inv_rms) = ops.state;
        let dy = grads.consume::<Cuda>(&ops.node);
        let [parent_x, parent_g, parent_f] = ops.parents;
        let need_dx = parent_x.is_some();
        let need_dg = parent_g.is_some();
        let need_df = parent_f.is_some();
        if !need_dx && !need_dg && !need_df {
            return;
        }
        let (dx, dg, df) = cuda_rmsnorm_film_bwd(
            x_sum,
            gamma,
            Some(film),
            dy,
            inv_rms,
            need_dx,
            need_dg,
            need_df,
        );
        if let (Some(n), Some(g)) = (parent_x, dx) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_g, dg) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_f, df) {
            grads.register::<Cuda>(n.id, g);
        }
    }
}

/// Returns `true` when Wave 31B fused `[ResidualAdd] + RMSNorm + [FiLM] + [Cast]` can run on `B`.
#[inline]
pub(crate) fn can_fused_res_rmsnorm_film<B: Backend>(b: usize, n: usize, d: usize) -> bool {
    if !res_rmsnorm_film_enabled() {
        return false;
    }
    let is_cuda = TypeId::of::<B>() == TypeId::of::<AdCuda>()
        || TypeId::of::<B>() == TypeId::of::<Cuda>()
        || TypeId::of::<B>() == TypeId::of::<CudaBf16>();
    is_cuda && b > 0 && n > 0 && d > 0 && d <= 256 && b <= 65_535 && n.div_ceil(4) <= 65_535
}

/// Wave 31B fused `x_sum = x + res; y = cast([FiLM](RMSNorm(x_sum, gamma, eps)))`.
/// Returns `(x_sum, y)` so Smolgen can read pre-`norm1` `h0 = x_sum[:, 0:1, :]`.
/// `film` (if `Some`) has shape `[B, 2*D]` (`[fg, fb]`) and same dtype as `gamma`.
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_fused_res_rmsnorm_film<B: Backend>(
    x: Tensor<B, 3>,
    res: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
    film: Option<Tensor<B, 2>>,
    out_bf16: bool,
) -> Result<
    (Tensor<B, 3>, Tensor<B, 3>),
    (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 1>, Option<Tensor<B, 2>>),
> {
    let [b, n, d] = x.dims();
    let x_dt = x.dtype();
    let r_dt = res.dtype();
    let g_dt = gamma.dtype();
    let film_ok = film
        .as_ref()
        .is_none_or(|f| f.dims() == [b, 2 * d] && f.dtype() == g_dt);
    let valid = can_fused_res_rmsnorm_film::<B>(b, n, d)
        && res.dims() == [b, n, d]
        && gamma.dims() == [d]
        && matches!(x_dt, DType::F32 | DType::BF16)
        && matches!(r_dt, DType::F32 | DType::BF16)
        && matches!(g_dt, DType::F32 | DType::BF16)
        && film_ok;
    if !valid {
        return Err((x, res, gamma, film));
    }
    let out_dt = if out_bf16 || x_dt == DType::BF16 {
        DType::BF16
    } else {
        DType::F32
    };

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let any_tracked = x.is_require_grad()
            || res.is_require_grad()
            || gamma.is_require_grad()
            || film.as_ref().is_some_and(|f| f.is_require_grad());
        let x_c: Tensor<AdCuda, 3> = try_cast(x).ok().unwrap();
        let r_c: Tensor<AdCuda, 3> = try_cast(res).ok().unwrap();
        let g_c: Tensor<AdCuda, 1> = try_cast(gamma).ok().unwrap();
        let f_c: Option<Tensor<AdCuda, 2>> = film.map(|f| try_cast(f).ok().unwrap());

        let x_ad = x_c.into_primitive().tensor();
        let r_ad = r_c.into_primitive().tensor();
        let g_ad = g_c.into_primitive().tensor();
        let f_ad = f_c.map(|f| f.into_primitive().tensor());

        let (x_sum_opt, y_prim, inv_opt) = cuda_res_rmsnorm_film_fwd(
            x_ad.primitive,
            Some(r_ad.primitive),
            g_ad.primitive.clone(),
            f_ad.as_ref().map(|f| f.primitive.clone()),
            eps,
            out_dt,
            true,
            any_tracked,
        );
        let x_sum_prim = x_sum_opt.unwrap();

        let x_sum_ad = match FusedResAddBwd
            .prepare::<NoCheckpointing>([x_ad.node.clone(), r_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => prep.finish((x_dt, r_dt), x_sum_prim.clone()),
            OpsKind::UnTracked(prep) => prep.finish(x_sum_prim.clone()),
        };

        let y_ad = if let Some(f_tensor) = f_ad {
            match FusedRmsNormFilm3Bwd
                .prepare::<NoCheckpointing>([
                    x_sum_ad.node.clone(),
                    g_ad.node.clone(),
                    f_tensor.node.clone(),
                ])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => prep.finish(
                    (
                        x_sum_prim,
                        g_ad.primitive,
                        f_tensor.primitive,
                        inv_opt.unwrap(),
                    ),
                    y_prim,
                ),
                OpsKind::UnTracked(prep) => prep.finish(y_prim),
            }
        } else {
            match FusedRmsNormFilm2Bwd
                .prepare::<NoCheckpointing>([x_sum_ad.node.clone(), g_ad.node.clone()])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => {
                    prep.finish((x_sum_prim, g_ad.primitive, inv_opt.unwrap()), y_prim)
                }
                OpsKind::UnTracked(prep) => prep.finish(y_prim),
            }
        };

        let xs_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(x_sum_ad));
        let y_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(y_ad));
        Ok((try_cast(xs_t).ok().unwrap(), try_cast(y_t).ok().unwrap()))
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let x_c: Tensor<Cuda, 3> = try_cast(x).ok().unwrap();
        let r_c: Tensor<Cuda, 3> = try_cast(res).ok().unwrap();
        let g_c: Tensor<Cuda, 1> = try_cast(gamma).ok().unwrap();
        let f_c: Option<Tensor<Cuda, 2>> = film.map(|f| try_cast(f).ok().unwrap());
        let (x_sum_opt, y_prim, _) = cuda_res_rmsnorm_film_fwd(
            x_c.into_primitive().tensor(),
            Some(r_c.into_primitive().tensor()),
            g_c.into_primitive().tensor(),
            f_c.map(|f| f.into_primitive().tensor()),
            eps,
            out_dt,
            true,
            false,
        );
        let xs_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(x_sum_opt.unwrap()));
        let y_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(y_prim));
        Ok((try_cast(xs_t).ok().unwrap(), try_cast(y_t).ok().unwrap()))
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let x_c: Tensor<CudaBf16, 3> = try_cast(x).ok().unwrap();
        let r_c: Tensor<CudaBf16, 3> = try_cast(res).ok().unwrap();
        let g_c: Tensor<CudaBf16, 1> = try_cast(gamma).ok().unwrap();
        let f_c: Option<Tensor<CudaBf16, 2>> = film.map(|f| try_cast(f).ok().unwrap());
        let (x_sum_opt, y_prim, _) = cuda_res_rmsnorm_film_fwd(
            x_c.into_primitive().tensor(),
            Some(r_c.into_primitive().tensor()),
            g_c.into_primitive().tensor(),
            f_c.map(|f| f.into_primitive().tensor()),
            eps,
            out_dt,
            true,
            false,
        );
        let xs_t =
            Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(x_sum_opt.unwrap()));
        let y_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(y_prim));
        Ok((try_cast(xs_t).ok().unwrap(), try_cast(y_t).ok().unwrap()))
    } else {
        Err((x, res, gamma, film))
    }
}

/// Wave 31B fused residual-less `y = cast([FiLM](RMSNorm(x, gamma, eps)))` (L0 `norm1` &
/// standalone dual-dtype `V4RmsNorm`).
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_fused_rmsnorm_film<B: Backend>(
    x: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
    film: Option<Tensor<B, 2>>,
    out_bf16: bool,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 1>, Option<Tensor<B, 2>>)> {
    let [b, n, d] = x.dims();
    let x_dt = x.dtype();
    let g_dt = gamma.dtype();
    let film_ok = film
        .as_ref()
        .is_none_or(|f| f.dims() == [b, 2 * d] && f.dtype() == g_dt);
    let valid = can_fused_res_rmsnorm_film::<B>(b, n, d)
        && gamma.dims() == [d]
        && matches!(x_dt, DType::F32 | DType::BF16)
        && matches!(g_dt, DType::F32 | DType::BF16)
        && film_ok;
    if !valid {
        return Err((x, gamma, film));
    }
    let out_dt = if out_bf16 || x_dt == DType::BF16 {
        DType::BF16
    } else {
        DType::F32
    };

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let any_tracked = x.is_require_grad()
            || gamma.is_require_grad()
            || film.as_ref().is_some_and(|f| f.is_require_grad());
        let x_c: Tensor<AdCuda, 3> = try_cast(x).ok().unwrap();
        let g_c: Tensor<AdCuda, 1> = try_cast(gamma).ok().unwrap();
        let f_c: Option<Tensor<AdCuda, 2>> = film.map(|f| try_cast(f).ok().unwrap());

        let x_ad = x_c.into_primitive().tensor();
        let g_ad = g_c.into_primitive().tensor();
        let f_ad = f_c.map(|f| f.into_primitive().tensor());

        let (_, y_prim, inv_opt) = cuda_res_rmsnorm_film_fwd(
            x_ad.primitive.clone(),
            None,
            g_ad.primitive.clone(),
            f_ad.as_ref().map(|f| f.primitive.clone()),
            eps,
            out_dt,
            false,
            any_tracked,
        );

        let y_ad = if let Some(f_tensor) = f_ad {
            match FusedRmsNormFilm3Bwd
                .prepare::<NoCheckpointing>([
                    x_ad.node.clone(),
                    g_ad.node.clone(),
                    f_tensor.node.clone(),
                ])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => prep.finish(
                    (
                        x_ad.primitive,
                        g_ad.primitive,
                        f_tensor.primitive,
                        inv_opt.unwrap(),
                    ),
                    y_prim,
                ),
                OpsKind::UnTracked(prep) => prep.finish(y_prim),
            }
        } else {
            match FusedRmsNormFilm2Bwd
                .prepare::<NoCheckpointing>([x_ad.node.clone(), g_ad.node.clone()])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => {
                    prep.finish((x_ad.primitive, g_ad.primitive, inv_opt.unwrap()), y_prim)
                }
                OpsKind::UnTracked(prep) => prep.finish(y_prim),
            }
        };

        let y_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(y_ad));
        Ok(try_cast(y_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let x_c: Tensor<Cuda, 3> = try_cast(x).ok().unwrap();
        let g_c: Tensor<Cuda, 1> = try_cast(gamma).ok().unwrap();
        let f_c: Option<Tensor<Cuda, 2>> = film.map(|f| try_cast(f).ok().unwrap());
        let (_, y_prim, _) = cuda_res_rmsnorm_film_fwd(
            x_c.into_primitive().tensor(),
            None,
            g_c.into_primitive().tensor(),
            f_c.map(|f| f.into_primitive().tensor()),
            eps,
            out_dt,
            false,
            false,
        );
        let y_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(y_prim));
        Ok(try_cast(y_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let x_c: Tensor<CudaBf16, 3> = try_cast(x).ok().unwrap();
        let g_c: Tensor<CudaBf16, 1> = try_cast(gamma).ok().unwrap();
        let f_c: Option<Tensor<CudaBf16, 2>> = film.map(|f| try_cast(f).ok().unwrap());
        let (_, y_prim, _) = cuda_res_rmsnorm_film_fwd(
            x_c.into_primitive().tensor(),
            None,
            g_c.into_primitive().tensor(),
            f_c.map(|f| f.into_primitive().tensor()),
            eps,
            out_dt,
            false,
            false,
        );
        let y_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(y_prim));
        Ok(try_cast(y_t).ok().unwrap())
    } else {
        Err((x, gamma, film))
    }
}

/// Wave 31B fused `final_norm(x + res)`: skips writing `x_sum` in inference (`!any_tracked`).
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_fused_res_rmsnorm_only<B: Backend>(
    x: Tensor<B, 3>,
    res: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 1>)> {
    let [b, n, d] = x.dims();
    let x_dt = x.dtype();
    let r_dt = res.dtype();
    let g_dt = gamma.dtype();
    let valid = can_fused_res_rmsnorm_film::<B>(b, n, d)
        && res.dims() == [b, n, d]
        && gamma.dims() == [d]
        && matches!(x_dt, DType::F32 | DType::BF16)
        && matches!(r_dt, DType::F32 | DType::BF16)
        && matches!(g_dt, DType::F32 | DType::BF16);
    if !valid {
        return Err((x, res, gamma));
    }
    let out_dt = x_dt;
    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let any_tracked = x.is_require_grad() || res.is_require_grad() || gamma.is_require_grad();
        let x_c: Tensor<AdCuda, 3> = try_cast(x).ok().unwrap();
        let r_c: Tensor<AdCuda, 3> = try_cast(res).ok().unwrap();
        let g_c: Tensor<AdCuda, 1> = try_cast(gamma).ok().unwrap();
        let x_ad = x_c.into_primitive().tensor();
        let r_ad = r_c.into_primitive().tensor();
        let g_ad = g_c.into_primitive().tensor();

        let (x_sum_opt, y_prim, inv_opt) = cuda_res_rmsnorm_film_fwd(
            x_ad.primitive,
            Some(r_ad.primitive),
            g_ad.primitive.clone(),
            None,
            eps,
            out_dt,
            any_tracked,
            any_tracked,
        );
        let y_ad = if any_tracked {
            let x_sum_prim = x_sum_opt.unwrap();
            let x_sum_ad = match FusedResAddBwd
                .prepare::<NoCheckpointing>([x_ad.node.clone(), r_ad.node.clone()])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => prep.finish((x_dt, r_dt), x_sum_prim.clone()),
                OpsKind::UnTracked(prep) => prep.finish(x_sum_prim.clone()),
            };
            match FusedRmsNormFilm2Bwd
                .prepare::<NoCheckpointing>([x_sum_ad.node.clone(), g_ad.node.clone()])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => {
                    prep.finish((x_sum_prim, g_ad.primitive, inv_opt.unwrap()), y_prim)
                }
                OpsKind::UnTracked(prep) => prep.finish(y_prim),
            }
        } else {
            match FusedRmsNormFilm2Bwd
                .prepare::<NoCheckpointing>([x_ad.node.clone(), g_ad.node.clone()])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(_) => unreachable!("any_tracked was false"),
                OpsKind::UnTracked(prep) => prep.finish(y_prim),
            }
        };
        let y_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(y_ad));
        Ok(try_cast(y_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let x_c: Tensor<Cuda, 3> = try_cast(x).ok().unwrap();
        let r_c: Tensor<Cuda, 3> = try_cast(res).ok().unwrap();
        let g_c: Tensor<Cuda, 1> = try_cast(gamma).ok().unwrap();
        let (_, y_prim, _) = cuda_res_rmsnorm_film_fwd(
            x_c.into_primitive().tensor(),
            Some(r_c.into_primitive().tensor()),
            g_c.into_primitive().tensor(),
            None,
            eps,
            out_dt,
            false,
            false,
        );
        let y_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(y_prim));
        Ok(try_cast(y_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<CudaBf16>() {
        let x_c: Tensor<CudaBf16, 3> = try_cast(x).ok().unwrap();
        let r_c: Tensor<CudaBf16, 3> = try_cast(res).ok().unwrap();
        let g_c: Tensor<CudaBf16, 1> = try_cast(gamma).ok().unwrap();
        let (_, y_prim, _) = cuda_res_rmsnorm_film_fwd(
            x_c.into_primitive().tensor(),
            Some(r_c.into_primitive().tensor()),
            g_c.into_primitive().tensor(),
            None,
            eps,
            out_dt,
            false,
            false,
        );
        let y_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(y_prim));
        Ok(try_cast(y_t).ok().unwrap())
    } else {
        Err((x, res, gamma))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_core::module::AutodiffModule;
    use burn_core::tensor::activation::{silu, softmax};
    use burn_core::tensor::{Int, TensorData};
    use burn_cuda::CudaDevice;
    use cortex_env::SplitMix64;

    use crate::v4_burn::{V4Model, V4RmsNorm, masked_t2_kl_loss};
    use crate::v4_config::{PAIR_JOINT_COUNT_TACTICAL, RMS_NORM_EPS, V4Config};
    use crate::v4_cpu::CpuV4Net;

    static SWITCH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct SwitchGuard(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
    impl SwitchGuard {
        fn new() -> Self {
            let g = SWITCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            set_all_kernel_switches(true, true, true, true);
            set_wave36b_bwd_switches(4, true);
            set_wave38c_fwd_bf16x2_io(true);
            Self(g)
        }
    }
    impl Drop for SwitchGuard {
        fn drop(&mut self) {
            set_all_kernel_switches(true, true, true, true);
            set_wave36b_bwd_switches(4, true);
            set_wave38c_fwd_bf16x2_io(true);
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| {
                assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                (x - y).abs()
            })
            .fold(0.0f32, f32::max)
    }

    fn rand_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        (0..n).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
    }

    #[test]
    fn wave20_individual_kernel_fwd_bwd_and_valid_parity() {
        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();

        // 1. Fused scale_bias_mask_softmax & scale_mask_softmax across N = 1, 16, 32, 48, 64, 70
        for &n in &[1usize, 16, 32, 48, 64, 70] {
            let b = 3usize;
            let h = 6usize;
            let bh = b * h;
            let scale = 1.0f32 / (32.0f32).sqrt();
            let qk_data = rand_vec(bh * n * n, 1000 + n as u64, 2.0);
            let pb_data = rand_vec(bh * n * n, 2000 + n as u64, 1.5);
            let mut pad_data = vec![0.0f32; b * n];
            if n >= 3 {
                pad_data[n - 1] = -1e9;
                pad_data[n + n - 2] = -1e9;
                pad_data[n + n - 1] = -1e9;
            }
            let w_data = rand_vec(bh * n * n, 3000 + n as u64, 1.0);

            // With pair_bias (also test non-contiguous pair_bias via swap_dims)
            let qk_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(qk_data.clone(), [bh, n, n]), &device).require_grad();
            let pb_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(pb_data.clone(), [bh, n, n]), &device).require_grad();
            let pad_ref = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_data.clone(), [b, n]), &device);
            let w_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_data.clone(), [bh, n, n]), &device);

            let scores_ref = qk_ref.clone().reshape([b, h, n, n]) * scale
                + pb_ref.clone().swap_dims(1, 2).reshape([b, h, n, n])
                + pad_ref.reshape([b, 1, 1, n]);
            let p_ref = softmax(scores_ref, 3).reshape([bh, n, n]);
            let loss_ref = (p_ref.clone() * w_ref).sum();
            let g_ref = loss_ref.backward();

            let qk_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(qk_data.clone(), [bh, n, n]), &device).require_grad();
            let pb_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(pb_data.clone(), [bh, n, n]), &device).require_grad();
            let pad_f = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_data.clone(), [b, n]), &device);
            let w_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_data.clone(), [bh, n, n]), &device);

            let p_f = try_fused_scale_bias_mask_softmax(
                qk_f.clone(),
                pb_f.clone().swap_dims(1, 2),
                pad_f,
                scale,
                h * n,
            )
            .expect("cuda softmax");
            let loss_f = (p_f.clone() * w_f).sum();
            let g_f = loss_f.backward();

            let fwd_err = max_abs_diff(
                &p_ref.into_data().to_vec::<f32>().unwrap(),
                &p_f.into_data().to_vec::<f32>().unwrap(),
            );
            let gqk_err = max_abs_diff(
                &qk_ref.grad(&g_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                &qk_f.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap(),
            );
            let gpb_err = max_abs_diff(
                &pb_ref.grad(&g_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                &pb_f.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap(),
            );
            assert!(fwd_err < 1e-4, "softmax+bias N={n} fwd_err={fwd_err}");
            assert!(gqk_err < 1e-4, "softmax+bias N={n} gqk_err={gqk_err}");
            assert!(gpb_err < 1e-4, "softmax+bias N={n} gpb_err={gpb_err}");

            // Valid (non-autodiff Cuda) inference parity
            let qk_v = Tensor::<Cuda, 3>::from_data(TensorData::new(qk_data.clone(), [bh, n, n]), &device);
            let pb_v = Tensor::<Cuda, 3>::from_data(TensorData::new(pb_data.clone(), [bh, n, n]), &device);
            let pad_v = Tensor::<Cuda, 2>::from_data(TensorData::new(pad_data.clone(), [b, n]), &device);
            let p_v_ref = softmax(
                qk_v.clone().reshape([b, h, n, n]) * scale
                    + pb_v.clone().reshape([b, h, n, n])
                    + pad_v.clone().reshape([b, 1, 1, n]),
                3,
            )
            .reshape([bh, n, n]);
            let p_v_f = try_fused_scale_bias_mask_softmax(qk_v, pb_v, pad_v, scale, h * n).unwrap();
            let v_err = max_abs_diff(
                &p_v_ref.into_data().to_vec::<f32>().unwrap(),
                &p_v_f.into_data().to_vec::<f32>().unwrap(),
            );
            assert!(v_err < 1e-4, "softmax+bias valid N={n} err={v_err}");

            // No-bias policy cross-attention softmax: [B*4, A=16, N]
            let a = 16usize;
            let ph = 4usize;
            let pbh = b * ph;
            let pqk_data = rand_vec(pbh * a * n, 4000 + n as u64, 2.0);
            let pw_data = rand_vec(pbh * a * n, 5000 + n as u64, 1.0);
            let pqk_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(pqk_data.clone(), [pbh, a, n]), &device).require_grad();
            let ppad_ref = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_data.clone(), [b, n]), &device);
            let pw_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(pw_data.clone(), [pbh, a, n]), &device);
            let pp_ref = softmax(
                pqk_ref.clone().reshape([b, ph, a, n]) * scale + ppad_ref.reshape([b, 1, 1, n]),
                3,
            )
            .reshape([pbh, a, n]);
            let pg_ref = (pp_ref.clone() * pw_ref).sum().backward();

            let pqk_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(pqk_data, [pbh, a, n]), &device).require_grad();
            let ppad_f = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_data, [b, n]), &device);
            let pw_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(pw_data, [pbh, a, n]), &device);
            let pp_f = try_fused_scale_mask_softmax(pqk_f.clone(), ppad_f, scale, ph * a).unwrap();
            let pg_f = (pp_f.clone() * pw_f).sum().backward();

            let pfwd_err = max_abs_diff(
                &pp_ref.into_data().to_vec::<f32>().unwrap(),
                &pp_f.into_data().to_vec::<f32>().unwrap(),
            );
            let pgqk_err = max_abs_diff(
                &pqk_ref.grad(&pg_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                &pqk_f.grad(&pg_f).unwrap().into_data().to_vec::<f32>().unwrap(),
            );
            assert!(pfwd_err < 1e-4, "softmax_nobias N={n} fwd_err={pfwd_err}");
            assert!(pgqk_err < 1e-4, "softmax_nobias N={n} gqk_err={pgqk_err}");
        }

        // 2. Fused V4RmsNorm across small & large row counts (num_chunks==1 and >1) and non-32 D
        for &(b, n, d) in &[(1usize, 1usize, 32usize), (2, 7, 70), (4, 16, 192), (16, 64, 192), (8, 32, 256)] {
            let x_data = rand_vec(b * n * d, 6000 + (b * n + d) as u64, 2.0);
            let g_data = rand_vec(d, 7000 + d as u64, 1.5);
            let w_data = rand_vec(b * n * d, 8000 + (b * n + d) as u64, 1.0);

            set_kernel_switches(false, false, false);
            let norm_ref = V4RmsNorm {
                gamma: burn_core::module::Param::from_tensor(
                    Tensor::<AdCuda, 1>::from_data(TensorData::new(g_data.clone(), [d]), &device).require_grad(),
                ),
                eps: RMS_NORM_EPS,
            };
            let x_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(x_data.clone(), [b, n, d]), &device).require_grad();
            let w_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_data.clone(), [b, n, d]), &device);
            let y_ref = norm_ref.forward(x_ref.clone());
            let gr_ref = (y_ref.clone() * w_ref).sum().backward();

            set_kernel_switches(true, true, true);
            let norm_f = V4RmsNorm {
                gamma: burn_core::module::Param::from_tensor(
                    Tensor::<AdCuda, 1>::from_data(TensorData::new(g_data.clone(), [d]), &device).require_grad(),
                ),
                eps: RMS_NORM_EPS,
            };
            let x_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(x_data.clone(), [b, n, d]), &device).require_grad();
            let w_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_data, [b, n, d]), &device);
            let y_f = norm_f.forward(x_f.clone());
            let gr_f = (y_f.clone() * w_f).sum().backward();

            let y_err = max_abs_diff(
                &y_ref.into_data().to_vec::<f32>().unwrap(),
                &y_f.into_data().to_vec::<f32>().unwrap(),
            );
            let gx_err = max_abs_diff(
                &x_ref.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                &x_f.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
            );
            let gg_err = max_abs_diff(
                &norm_ref.gamma.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                &norm_f.gamma.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
            );
            assert!(y_err < 1e-4, "rmsnorm ({b},{n},{d}) y_err={y_err}");
            assert!(gx_err < 1e-3, "rmsnorm ({b},{n},{d}) gx_err={gx_err}");
            assert!(gg_err < 1e-3, "rmsnorm ({b},{n},{d}) gg_err={gg_err}");

            // Valid (non-autodiff) inference parity
            let x_v = Tensor::<Cuda, 3>::from_data(TensorData::new(x_data, [b, n, d]), &device);
            let nv = norm_f.valid();
            set_kernel_switches(false, false, false);
            let yv_ref = nv.forward(x_v.clone());
            set_kernel_switches(true, true, true);
            let yv_f = nv.forward(x_v);
            let yv_err = max_abs_diff(
                &yv_ref.into_data().to_vec::<f32>().unwrap(),
                &yv_f.into_data().to_vec::<f32>().unwrap(),
            );
            assert!(yv_err < 1e-4, "rmsnorm valid ({b},{n},{d}) err={yv_err}");
        }

        // 3. Fused SwiGLU parity (including extreme gate values)
        for &(b, n, d_ff) in &[(1usize, 1usize, 17usize), (4, 16, 512), (2, 70, 128)] {
            let mut g_data = rand_vec(b * n * d_ff, 9000 + n as u64, 5.0);
            if g_data.len() >= 4 {
                g_data[0] = -100.0;
                g_data[1] = 100.0;
                g_data[2] = 0.0;
            }
            let u_data = rand_vec(b * n * d_ff, 9500 + n as u64, 2.0);
            let w_data = rand_vec(b * n * d_ff, 9900 + n as u64, 1.0);

            let g_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(g_data.clone(), [b, n, d_ff]), &device).require_grad();
            let u_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(u_data.clone(), [b, n, d_ff]), &device).require_grad();
            let w_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_data.clone(), [b, n, d_ff]), &device);
            let y_ref = silu(g_ref.clone()) * u_ref.clone();
            let gr_ref = (y_ref.clone() * w_ref).sum().backward();

            let g_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(g_data.clone(), [b, n, d_ff]), &device).require_grad();
            let u_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(u_data.clone(), [b, n, d_ff]), &device).require_grad();
            let w_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_data, [b, n, d_ff]), &device);
            let y_f = try_fused_swiglu(g_f.clone(), u_f.clone()).unwrap();
            let gr_f = (y_f.clone() * w_f).sum().backward();

            let y_err = max_abs_diff(
                &y_ref.into_data().to_vec::<f32>().unwrap(),
                &y_f.into_data().to_vec::<f32>().unwrap(),
            );
            let gg_err = max_abs_diff(
                &g_ref.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                &g_f.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
            );
            let gu_err = max_abs_diff(
                &u_ref.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                &u_f.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
            );
            assert!(y_err < 1e-4, "swiglu ({b},{n},{d_ff}) y_err={y_err}");
            assert!(gg_err < 1e-4, "swiglu ({b},{n},{d_ff}) gg_err={gg_err}");
            assert!(gu_err < 1e-4, "swiglu ({b},{n},{d_ff}) gu_err={gu_err}");

            // Valid inference parity
            let gv = Tensor::<Cuda, 3>::from_data(TensorData::new(g_data, [b, n, d_ff]), &device);
            let uv = Tensor::<Cuda, 3>::from_data(TensorData::new(u_data, [b, n, d_ff]), &device);
            let yv_ref = silu(gv.clone()) * uv.clone();
            let yv_f = try_fused_swiglu(gv, uv).unwrap();
            let yv_err = max_abs_diff(
                &yv_ref.into_data().to_vec::<f32>().unwrap(),
                &yv_f.into_data().to_vec::<f32>().unwrap(),
            );
            assert!(yv_err < 1e-4, "swiglu valid ({b},{n},{d_ff}) err={yv_err}");
        }
    }

    #[test]
    fn wave20_full_v4_model_parity_across_modes_and_seq_lens() {
        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();

        // Check static/Smolgen x QAT off/on across N = 1, 16, 32, 48, 64, 70 + .valid() inference
        let cases: &[(bool, bool, &[usize])] = &[
            (false, false, &[1, 16, 32, 48, 64, 70]),
            (true, false, &[1, 16, 48, 70]),
            (false, true, &[16, 48]),
            (true, true, &[16, 70]),
        ];

        for &(has_smolgen, qat, ns) in cases {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let cpu = CpuV4Net::deterministic_init(cfg, 20_2026 + if has_smolgen { 7 } else { 0 })
                .expect("deterministic v4 init");
            let model = V4Model::<AdCuda>::new(cfg, &device)
                .load_weights_from_flat(cpu.weights(), &device)
                .expect("load deterministic weights")
                .with_qat(qat);

            for &n in ns {
                let b = 2usize;
                let a = 8usize;
                let mut rng = SplitMix64::new(20_000 + n as u64 + if has_smolgen { 100 } else { 0 });
                let ent_d: Vec<f32> = (0..b * n * cfg.entity_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let mut mask_d = vec![1.0f32; b * n];
                if n >= 4 {
                    mask_d[n - 1] = 0.0;
                    mask_d[n + n - 1] = 0.0;
                    mask_d[n + n - 2] = 0.0;
                }
                let codes_d: Vec<i32> = (0..b * n * n)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let goal_d: Vec<f32> = (0..b * cfg.goal_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let act_d: Vec<f32> = (0..b * a * cfg.action_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let ai_d: Vec<i32> = (0..b * a).map(|k| if k % 5 == 0 { -1 } else { (k % n) as i32 }).collect();
                let ti_d: Vec<i32> = (0..b * a).map(|k| if k % 4 == 0 { -1 } else { ((k + 1) % n) as i32 }).collect();
                let t_pol_d = vec![1.0f32 / a as f32; b * a];
                let a_mask_d = vec![1.0f32; b * a];

                let make_inputs = || {
                    (
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), &device),
                        Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdCuda, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), &device)),
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(t_pol_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(a_mask_d.clone(), [b, a]), &device),
                    )
                };

                // Generic fallback baseline
                set_kernel_switches(false, false, false);
                let (e, m, c, g, ac, ai, ti, tp, am) = make_inputs();
                let out_ref = model.forward(e, m, c, g, ac, ai, ti);
                let loss_ref = masked_t2_kl_loss(out_ref.policy_q.policy_logits.clone(), tp, am, 2.0)
                    + out_ref.value.hl_logits.clone().mean()
                    + out_ref.policy_q.sibling_q.clone().mean();
                let grads_ref = loss_ref.backward();

                // Fused Wave 20 kernels
                set_kernel_switches(true, true, true);
                let (e, m, c, g, ac, ai, ti, tp, am) = make_inputs();
                let out_f = model.forward(e, m, c, g, ac, ai, ti);
                let loss_f = masked_t2_kl_loss(out_f.policy_q.policy_logits.clone(), tp, am, 2.0)
                    + out_f.value.hl_logits.clone().mean()
                    + out_f.policy_q.sibling_q.clone().mean();
                let grads_f = loss_f.backward();

                let check_vec = |name: &str, r: &[f32], f: &[f32]| {
                    let max_err = max_abs_diff(r, f);
                    let max_mag = r.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    if !qat {
                        let eff_tol = 1e-3f32 * (1.0 + max_mag * 0.25);
                        assert!(
                            max_err < eff_tol,
                            "smolgen={has_smolgen} qat={qat} N={n} {name} max_err={max_err:.3e} >= {eff_tol:.3e} (max_mag={max_mag:.2e})"
                        );
                    } else {
                        let mean_err: f32 = r
                            .iter()
                            .zip(f.iter())
                            .map(|(a, b)| (a - b).abs())
                            .sum::<f32>()
                            / r.len().max(1) as f32;
                        let mae_tol = 2e-2f32 * (1.0 + max_mag);
                        assert!(
                            mean_err < mae_tol,
                            "smolgen={has_smolgen} qat={qat} N={n} {name} max_err={max_err:.3e} mean_err={mean_err:.3e} >= {mae_tol:.3e}"
                        );
                    }
                };
                check_vec(
                    "tokens",
                    &out_ref.tokens.into_data().to_vec::<f32>().unwrap(),
                    &out_f.tokens.into_data().to_vec::<f32>().unwrap(),
                );
                check_vec(
                    "policy_logits",
                    &out_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                    &out_f.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                );
                check_vec(
                    "hl_logits",
                    &out_ref.value.hl_logits.into_data().to_vec::<f32>().unwrap(),
                    &out_f.value.hl_logits.into_data().to_vec::<f32>().unwrap(),
                );

                // Backward gradient parity
                let check_grad = |name: &str, r: Vec<f32>, f: Vec<f32>| {
                    check_vec(&format!("grad.{name}"), &r, &f);
                };
                check_grad(
                    "pair_table",
                    model.pair_table.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    model.pair_table.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                check_grad(
                    "enc_linear",
                    model.enc_linear.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    model.enc_linear.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                check_grad(
                    "norm1.gamma",
                    model.layers[0].norm1.gamma.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    model.layers[0].norm1.gamma.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                check_grad(
                    "final_norm.gamma",
                    model.final_norm.gamma.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    model.final_norm.gamma.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                check_grad(
                    "gate_up",
                    model.layers[0].gate_up.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    model.layers[0].gate_up.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                check_grad(
                    "qkv",
                    model.layers[0].qkv.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    model.layers[0].qkv.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                if has_smolgen {
                    let sg = model.layers[0].smolgen_proj.as_ref().unwrap();
                    check_grad(
                        "smolgen_proj",
                        sg.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                        sg.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                    );
                }

                // .valid() inference parity
                if !qat && (n == 16 || n == 70) {
                    let vmodel = model.valid();
                    let make_v = || {
                        (
                            Tensor::<Cuda, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), &device),
                            Tensor::<Cuda, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), &device),
                            Tensor::<Cuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                            Some(Tensor::<Cuda, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), &device)),
                            Tensor::<Cuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), &device),
                            Tensor::<Cuda, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                            Tensor::<Cuda, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                        )
                    };
                    set_kernel_switches(false, false, false);
                    let (e, m, c, g, ac, ai, ti) = make_v();
                    let ov_ref = vmodel.forward(e, m, c, g, ac, ai, ti);
                    set_kernel_switches(true, true, true);
                    let (e, m, c, g, ac, ai, ti) = make_v();
                    let ov_f = vmodel.forward(e, m, c, g, ac, ai, ti);
                    let verr = max_abs_diff(
                        &ov_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                        &ov_f.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                    );
                    assert!(verr < 1e-3, "valid smolgen={has_smolgen} N={n} err={verr}");
                }
            }
        }
    }

    #[ignore = "Wave 20 per-kernel RTX 5070 Ti A/B benchmark"]
    #[test]
    fn wave20_cuda_kernel_ab_benchmark() {
        use std::time::Instant;

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();

        let vram = || -> String {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader"])
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default()
        };

        let bs = 512usize;
        let ba = 16usize;
        let mode_env = std::env::var("CORTEX_W20_MODE").unwrap_or_else(|_| "ab".to_string());
        let configs: Vec<(&str, bool, bool, bool)> = match mode_env.as_str() {
            "w17_only" => vec![("w17_base", false, false, false)],
            "w20_only" => vec![("wave20", true, true, true)],
            "smax_rms" => vec![("smax_rms", true, true, false)],
            _ => vec![
                ("w17_base", false, false, false),
                ("+softmax", true, false, false),
                ("+rmsnorm", false, true, false),
                ("+swiglu", false, false, true),
                ("+smax+rms", true, true, false),
                ("+all3", true, true, true),
            ],
        };

        for &(has_smolgen, qat) in &[(false, false), (true, false), (false, true), (true, true)] {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let model = V4Model::<AdCuda>::new(cfg, &device).with_qat(qat);
            let tag = format!(
                "{}_{}",
                if has_smolgen { "smolgen" } else { "static" },
                if qat { "qat" } else { "fp32" }
            );

            for &bn in &[16usize, 32, 64] {
                let mut rng = SplitMix64::new(20_900 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pair_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_t = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
                    &device,
                );
                let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<AdCuda, 2>::from_data(
                    TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
                    &device,
                );
                let act_t = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
                    &device,
                );
                let ai_t = Tensor::<AdCuda, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    &device,
                );
                let ti_t = Tensor::<AdCuda, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    &device,
                );
                let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                let steps = if bn >= 64 { 8usize } else { 12usize };
                // Interleaved per-step timing across configs to cancel any background GPU load.
                let mut per_cfg_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); configs.len()];
                // Warmup all configs first
                for &(name, s_on, r_on, g_on) in &configs {
                    let _ = name;
                    set_kernel_switches(s_on, r_on, g_on);
                    for _ in 0..2 {
                        let o = model.forward(
                            ent_t.clone(),
                            mask_t.clone(),
                            pair_t.clone(),
                            Some(goal_t.clone()),
                            act_t.clone(),
                            ai_t.clone(),
                            ti_t.clone(),
                        );
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grads = l.backward();
                        let chk = (model.pair_table.grad(&grads).unwrap().sum()
                            + model.enc_linear.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].qkv.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].gate_up.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].norm1.gamma.grad(&grads).unwrap().sum()
                            + model.pol_fc2.weight.grad(&grads).unwrap().sum())
                        .into_data()
                        .to_vec::<f32>()
                        .unwrap()[0];
                        assert!(chk.is_finite());
                    }
                }
                // Interleaved rounds: 2 steps per config per round
                for _round in 0..steps {
                    for (ci, &(_name, s_on, r_on, g_on)) in configs.iter().enumerate() {
                        set_kernel_switches(s_on, r_on, g_on);
                        AdCuda::sync(&device).expect("sync pre");
                        let t0 = Instant::now();
                        let o = model.forward(
                            ent_t.clone(),
                            mask_t.clone(),
                            pair_t.clone(),
                            Some(goal_t.clone()),
                            act_t.clone(),
                            ai_t.clone(),
                            ti_t.clone(),
                        );
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grads = l.backward();
                        let s = model.pair_table.grad(&grads).unwrap().sum()
                            + model.enc_linear.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].qkv.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].gate_up.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].norm1.gamma.grad(&grads).unwrap().sum()
                            + model.pol_fc2.weight.grad(&grads).unwrap().sum();
                        let chk = s.into_data().to_vec::<f32>().unwrap()[0];
                        assert!(chk.is_finite());
                        AdCuda::sync(&device).expect("sync post");
                        per_cfg_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line = format!("[Wave20 AB {tag:12} N={bn:2}]");
                for (ci, &(name, _, _, _)) in configs.iter().enumerate() {
                    let mut v = per_cfg_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let min_ms = v[0];
                    let med_ms = v[v.len() / 2];
                    let _ = std::fmt::Write::write_fmt(
                        &mut line,
                        format_args!(" {name}={min_ms:5.2}/{med_ms:5.2}ms"),
                    );
                }
                let _ = std::fmt::Write::write_fmt(&mut line, format_args!(" | vram={}", vram()));
                eprintln!("{line}");
            }
        }
    }

    #[ignore = "Wave 20 isolated per-kernel RTX 5070 Ti microbenchmark (fwd+bwd)"]
    #[test]
    fn wave20_isolated_kernel_microbench() {
        use std::time::Instant;

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let b = 512usize;
        let h = 6usize;
        let d = 192usize;
        let d_ff = 512usize;
        let scale = 1.0f32 / (32.0f32).sqrt();
        let rounds = 10usize;
        let inner = 8usize;

        for &n in &[16usize, 32, 64] {
            let bh = b * h;
            // 1. Softmax+Bias+Mask fwd+bwd (x3 layers equivalent per step)
            let qk_d = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bh * n * n], [bh, n, n]), &device);
            let pb_d = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.05f32; bh * n * n], [bh, n, n]), &device);
            let pad_d = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.0f32; b * n], [b, n]), &device);
            let dy_s = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.02f32; bh * n * n], [bh, n, n]), &device);

            let run_smax_batch = |fused: bool, reps: usize| {
                let mut last = None;
                for _ in 0..reps {
                    let qk = qk_d.clone().require_grad();
                    let pb = pb_d.clone().require_grad();
                    let p = if fused {
                        try_fused_scale_bias_mask_softmax(qk.clone(), pb.clone(), pad_d.clone(), scale, h * n).unwrap()
                    } else {
                        let s = qk.clone().reshape([b, h, n, n]) * scale
                            + pb.clone().reshape([b, h, n, n])
                            + pad_d.clone().reshape([b, 1, 1, n]);
                        softmax(s, 3).reshape([bh, n, n])
                    };
                    let g = (p * dy_s.clone()).sum().backward();
                    last = Some(qk.grad(&g).unwrap().sum() + pb.grad(&g).unwrap().sum());
                }
                let chk = last.unwrap().into_data().to_vec::<f32>().unwrap()[0];
                assert!(chk.is_finite());
            };
            run_smax_batch(false, 2);
            run_smax_batch(true, 2);
            let (mut old_v, mut new_v) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
            for _ in 0..rounds {
                AdCuda::sync(&device).unwrap();
                let t0 = Instant::now();
                run_smax_batch(false, inner);
                AdCuda::sync(&device).unwrap();
                old_v.push(t0.elapsed().as_secs_f64() * 1e3 / inner as f64);

                AdCuda::sync(&device).unwrap();
                let t1 = Instant::now();
                run_smax_batch(true, inner);
                AdCuda::sync(&device).unwrap();
                new_v.push(t1.elapsed().as_secs_f64() * 1e3 / inner as f64);
            }
            old_v.sort_by(|a, b| a.total_cmp(b));
            new_v.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "[Micro Softmax N={n:2} B={b}] burn={:.3}/{:.3}ms -> cube={:.3}/{:.3}ms (min {:.2}x, x3={:+.2}ms)",
                old_v[0], old_v[rounds / 2], new_v[0], new_v[rounds / 2], old_v[0] / new_v[0], 3.0 * (new_v[0] - old_v[0])
            );

            // 2. RmsNorm fwd+bwd (x7 calls per step)
            let x_d = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.3f32; b * n * d], [b, n, d]), &device);
            let dy_r = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.02f32; b * n * d], [b, n, d]), &device);
            let norm = V4RmsNorm::<AdCuda>::new(d, &device);
            let run_rms_batch = |fused: bool, reps: usize| {
                set_kernel_switches(true, fused, true);
                let mut last = None;
                for _ in 0..reps {
                    let x = x_d.clone().require_grad();
                    let y = norm.forward(x.clone());
                    let g = (y * dy_r.clone()).sum().backward();
                    last = Some(x.grad(&g).unwrap().sum() + norm.gamma.grad(&g).unwrap().sum());
                }
                let chk = last.unwrap().into_data().to_vec::<f32>().unwrap()[0];
                assert!(chk.is_finite());
            };
            run_rms_batch(false, 2);
            run_rms_batch(true, 2);
            let (mut old_v, mut new_v) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
            for _ in 0..rounds {
                AdCuda::sync(&device).unwrap();
                let t0 = Instant::now();
                run_rms_batch(false, inner);
                AdCuda::sync(&device).unwrap();
                old_v.push(t0.elapsed().as_secs_f64() * 1e3 / inner as f64);

                AdCuda::sync(&device).unwrap();
                let t1 = Instant::now();
                run_rms_batch(true, inner);
                AdCuda::sync(&device).unwrap();
                new_v.push(t1.elapsed().as_secs_f64() * 1e3 / inner as f64);
            }
            old_v.sort_by(|a, b| a.total_cmp(b));
            new_v.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "[Micro RmsNorm N={n:2} B={b}] burn={:.3}/{:.3}ms -> cube={:.3}/{:.3}ms (min {:.2}x, x7={:+.2}ms)",
                old_v[0], old_v[rounds / 2], new_v[0], new_v[rounds / 2], old_v[0] / new_v[0], 7.0 * (new_v[0] - old_v[0])
            );

            // 3. SwiGLU fwd+bwd (x3 layers per step)
            let g_d = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.3f32; b * n * d_ff], [b, n, d_ff]), &device);
            let u_d = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.2f32; b * n * d_ff], [b, n, d_ff]), &device);
            let dy_g = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.02f32; b * n * d_ff], [b, n, d_ff]), &device);
            let run_swi_batch = |fused: bool, reps: usize| {
                let mut last = None;
                for _ in 0..reps {
                    let gt = g_d.clone().require_grad();
                    let up = u_d.clone().require_grad();
                    let y = if fused {
                        try_fused_swiglu(gt.clone(), up.clone()).unwrap()
                    } else {
                        silu(gt.clone()) * up.clone()
                    };
                    let g = (y * dy_g.clone()).sum().backward();
                    last = Some(gt.grad(&g).unwrap().sum() + up.grad(&g).unwrap().sum());
                }
                let chk = last.unwrap().into_data().to_vec::<f32>().unwrap()[0];
                assert!(chk.is_finite());
            };
            run_swi_batch(false, 2);
            run_swi_batch(true, 2);
            let (mut old_v, mut new_v) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
            for _ in 0..rounds {
                AdCuda::sync(&device).unwrap();
                let t0 = Instant::now();
                run_swi_batch(false, inner);
                AdCuda::sync(&device).unwrap();
                old_v.push(t0.elapsed().as_secs_f64() * 1e3 / inner as f64);

                AdCuda::sync(&device).unwrap();
                let t1 = Instant::now();
                run_swi_batch(true, inner);
                AdCuda::sync(&device).unwrap();
                new_v.push(t1.elapsed().as_secs_f64() * 1e3 / inner as f64);
            }
            old_v.sort_by(|a, b| a.total_cmp(b));
            new_v.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "[Micro SwiGLU  N={n:2} B={b}] burn={:.3}/{:.3}ms -> cube={:.3}/{:.3}ms (min {:.2}x, x3={:+.2}ms)",
                old_v[0], old_v[rounds / 2], new_v[0], new_v[rounds / 2], old_v[0] / new_v[0], 3.0 * (new_v[0] - old_v[0])
            );
        }
    }

    #[test]
    fn wave24_flash_attn_fwd_bwd_valid_and_finitediff_parity() {
        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let hd = 32usize;
        let scale = 1.0f32 / (hd as f32).sqrt();

        // Verify fallback triggers cleanly on N > 64 or hd != 32.
        {
            let q65 = Tensor::<Cuda, 3>::zeros([2, 65, 32], &device);
            let k65 = Tensor::<Cuda, 3>::zeros([2, 65, 32], &device);
            let v65 = Tensor::<Cuda, 3>::zeros([2, 65, 32], &device);
            let pad65 = Tensor::<Cuda, 2>::zeros([1, 65], &device);
            assert!(try_fused_flash_pair_attn(q65, k65, v65, None, pad65, scale, 2).is_err());

            let q16 = Tensor::<Cuda, 3>::zeros([2, 16, 16], &device);
            let k16 = Tensor::<Cuda, 3>::zeros([2, 16, 16], &device);
            let v16 = Tensor::<Cuda, 3>::zeros([2, 16, 16], &device);
            let pad16 = Tensor::<Cuda, 2>::zeros([1, 16], &device);
            assert!(try_fused_flash_pair_attn(q16, k16, v16, None, pad16, scale, 2).is_err());
        }

        type CpuAttnRefOut = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>);
        // Exact FP64 CPU reference for attention fwd+bwd so we distinguish true IEEE FP32 accuracy
        // from cubek TF32 matmul rounding (~2e-4) in Burn's CUDA matmul.
        let cpu_fp64_attn_ref = |b: usize,
                                 h: usize,
                                 n: usize,
                                 q: &[f32],
                                 k: &[f32],
                                 v: &[f32],
                                 bias_t: Option<&[f32]>, // transposed [bh, j, i] if swapped
                                 pad: &[f32],
                                 w: &[f32],
                                 sc: f32|
         -> CpuAttnRefOut {
            let bh = b * h;
            let mut o_out = vec![0.0f32; bh * n * hd];
            let mut dq_out = vec![0.0f32; bh * n * hd];
            let mut dk_out = vec![0.0f32; bh * n * hd];
            let mut dv_out = vec![0.0f32; bh * n * hd];
            let mut db_out = bias_t.map(|_| vec![0.0f32; bh * n * n]);
            let sc64 = sc as f64;
            for bi in 0..b {
                for hi in 0..h {
                    let bhi = bi * h + hi;
                    let qkv_off = bhi * n * hd;
                    let bias_off = bhi * n * n;
                    let pad_off = bi * n;
                    let mut p_mat = vec![0.0f64; n * n];
                    let mut ds_mat = vec![0.0f64; n * n];
                    for i in 0..n {
                        let mut s_row = vec![0.0f64; n];
                        let mut m = f64::NEG_INFINITY;
                        for j in 0..n {
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += (q[qkv_off + i * hd + d] as f64)
                                    * (k[qkv_off + j * hd + d] as f64);
                            }
                            let mut s_f32 = (dot * sc64) as f32 + pad[pad_off + j];
                            if let Some(bt) = bias_t {
                                // bias was passed as pb.swap_dims(1, 2), so element (i, j) is bt[j * n + i]
                                s_f32 += bt[bias_off + j * n + i];
                            }
                            let s = s_f32 as f64;
                            s_row[j] = s;
                            if s > m {
                                m = s;
                            }
                        }
                        let mut l = 0.0f64;
                        for j in 0..n {
                            let e = (s_row[j] - m).exp();
                            p_mat[i * n + j] = e;
                            l += e;
                        }
                        for j in 0..n {
                            p_mat[i * n + j] /= l;
                        }
                        let mut d_i = 0.0f64;
                        for d in 0..hd {
                            let mut ov = 0.0f64;
                            for j in 0..n {
                                ov += p_mat[i * n + j] * (v[qkv_off + j * hd + d] as f64);
                            }
                            o_out[qkv_off + i * hd + d] = ov as f32;
                            d_i += ov * (w[qkv_off + i * hd + d] as f64);
                        }
                        for j in 0..n {
                            let mut dp = 0.0f64;
                            for d in 0..hd {
                                dp += (w[qkv_off + i * hd + d] as f64)
                                    * (v[qkv_off + j * hd + d] as f64);
                            }
                            let ds = p_mat[i * n + j] * (dp - d_i);
                            ds_mat[i * n + j] = ds;
                            if let Some(ref mut db) = db_out {
                                // pb_ref was swapped (1, 2), so d(pb)[j, i] = ds[i, j]
                                db[bias_off + j * n + i] = ds as f32;
                            }
                        }
                        for d in 0..hd {
                            let mut dq = 0.0f64;
                            for j in 0..n {
                                dq += ds_mat[i * n + j] * (k[qkv_off + j * hd + d] as f64);
                            }
                            dq_out[qkv_off + i * hd + d] = (dq * sc64) as f32;
                        }
                    }
                    for j in 0..n {
                        for d in 0..hd {
                            let mut dk = 0.0f64;
                            let mut dv = 0.0f64;
                            for i in 0..n {
                                dk += ds_mat[i * n + j] * (q[qkv_off + i * hd + d] as f64);
                                dv += p_mat[i * n + j] * (w[qkv_off + i * hd + d] as f64);
                            }
                            dk_out[qkv_off + j * hd + d] = (dk * sc64) as f32;
                            dv_out[qkv_off + j * hd + d] = dv as f32;
                        }
                    }
                }
            }
            (o_out, dq_out, dk_out, dv_out, db_out)
        };

        // Sweep N in [1, 7, 16, 17, 32, 48, 64] and H in [1, 4, 6], with & without pair_bias,
        // masked padding rows (including an all-masked batch row), non-contiguous inputs,
        // untracked bias, both [BH, N, 32] and zero-transpose [B, N, H*32] layouts, and .valid().
        let mut max_fwd_err = 0.0f32;
        let mut max_dq_err = 0.0f32;
        let mut max_dk_err = 0.0f32;
        let mut max_dv_err = 0.0f32;
        let mut max_db_err = 0.0f32;
        let mut max_burn_diff = 0.0f32;

        for &n in &[1usize, 7, 16, 17, 32, 48, 64] {
            for &h in &[1usize, 4, 6] {
                let b = 3usize;
                let bh = b * h;
                let seed_base = (n as u64) * 100 + (h as u64) * 10;
                let q_d = rand_vec(bh * n * hd, 24_000 + seed_base, 1.2);
                let k_d = rand_vec(bh * n * hd, 24_100 + seed_base, 1.2);
                let v_d = rand_vec(bh * n * hd, 24_200 + seed_base, 1.2);
                let pb_d = rand_vec(bh * n * n, 24_300 + seed_base, 1.0);
                let w_d = rand_vec(bh * n * hd, 24_400 + seed_base, 1.0);

                // Batch 0: valid + tail mask; Batch 1: half masked; Batch 2: ALL masked (-1e9)
                let mut pad_d = vec![0.0f32; b * n];
                if n >= 2 {
                    pad_d[n - 1] = -1e9;
                    for j in (n / 2)..n {
                        pad_d[n + j] = -1e9;
                    }
                }
                for j in 0..n {
                    pad_d[2 * n + j] = -1e9;
                }

                for &with_bias in &[true, false] {
                    let (o_ref_v, dq_ref_v, dk_ref_v, dv_ref_v, db_ref_v) = cpu_fp64_attn_ref(
                        b,
                        h,
                        n,
                        &q_d,
                        &k_d,
                        &v_d,
                        with_bias.then_some(pb_d.as_slice()),
                        &pad_d,
                        &w_d,
                        scale,
                    );

                    // Wave 24 FlashAttention ([BH, N, 32], non-contiguous bias via swap_dims)
                    let q_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [bh, n, hd]), &device).require_grad();
                    let k_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [bh, n, hd]), &device).require_grad();
                    let v_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [bh, n, hd]), &device).require_grad();
                    let pad_f = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                    let w_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_d.clone(), [bh, n, hd]), &device);
                    let pb_f = with_bias.then(|| {
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(pb_d.clone(), [bh, n, n]), &device).require_grad()
                    });

                    let o_f = try_fused_flash_pair_attn(
                        q_f.clone(),
                        k_f.clone(),
                        v_f.clone(),
                        pb_f.as_ref().map(|p| p.clone().swap_dims(1, 2)),
                        pad_f,
                        scale,
                        h,
                    )
                    .expect("flash attn");
                    let g_f = (o_f.clone() * w_f).sum().backward();

                    let o_f_v = o_f.into_data().to_vec::<f32>().unwrap();
                    let dq_f_v = q_f.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap();
                    let dk_f_v = k_f.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap();
                    let dv_f_v = v_f.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap();

                    let fwd_err = max_abs_diff(&o_ref_v, &o_f_v);
                    let dq_err = max_abs_diff(&dq_ref_v, &dq_f_v);
                    let dk_err = max_abs_diff(&dk_ref_v, &dk_f_v);
                    let dv_err = max_abs_diff(&dv_ref_v, &dv_f_v);
                    max_fwd_err = max_fwd_err.max(fwd_err);
                    max_dq_err = max_dq_err.max(dq_err);
                    max_dk_err = max_dk_err.max(dk_err);
                    max_dv_err = max_dv_err.max(dv_err);
                    assert!(fwd_err < 1e-4, "flash vs fp64 N={n} H={h} bias={with_bias} fwd_err={fwd_err:.3e}");
                    assert!(dq_err < 1e-4, "flash vs fp64 N={n} H={h} bias={with_bias} dq_err={dq_err:.3e}");
                    assert!(dk_err < 1e-4, "flash vs fp64 N={n} H={h} bias={with_bias} dk_err={dk_err:.3e}");
                    assert!(dv_err < 1e-4, "flash vs fp64 N={n} H={h} bias={with_bias} dv_err={dv_err:.3e}");
                    if let (Some(dbr), Some(pf)) = (&db_ref_v, &pb_f) {
                        let db_f_v = pf.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap();
                        let db_err = max_abs_diff(dbr, &db_f_v);
                        max_db_err = max_db_err.max(db_err);
                        assert!(db_err < 1e-4, "flash vs fp64 N={n} H={h} db_err={db_err:.3e}");
                    }

                    // Cross-check against explicit Burn CUDA attention on H=6 (all N) and H=1 (N=7,32)
                    if (h == 6 || (h == 1 && (n == 7 || n == 32))) && with_bias {
                        let q_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [bh, n, hd]), &device).require_grad();
                        let k_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [bh, n, hd]), &device).require_grad();
                        let v_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [bh, n, hd]), &device).require_grad();
                        let pad_ref = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                        let w_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_d.clone(), [bh, n, hd]), &device);
                        let pb_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(pb_d.clone(), [bh, n, n]), &device).require_grad();
                        let scores_ref = q_ref.clone().matmul(k_ref.clone().swap_dims(1, 2)).reshape([b, h, n, n]) * scale
                            + pad_ref.reshape([b, 1, 1, n])
                            + pb_ref.clone().swap_dims(1, 2).reshape([b, h, n, n]);
                        let o_ref = softmax(scores_ref, 3).reshape([bh, n, n]).matmul(v_ref.clone());
                        let g_ref = (o_ref.clone() * w_ref).sum().backward();

                        let bo = max_abs_diff(&o_ref.into_data().to_vec::<f32>().unwrap(), &o_f_v);
                        let bq = max_abs_diff(&q_ref.grad(&g_ref).unwrap().into_data().to_vec::<f32>().unwrap(), &dq_f_v);
                        let bk = max_abs_diff(&k_ref.grad(&g_ref).unwrap().into_data().to_vec::<f32>().unwrap(), &dk_f_v);
                        let bv = max_abs_diff(&v_ref.grad(&g_ref).unwrap().into_data().to_vec::<f32>().unwrap(), &dv_f_v);
                        let bb = max_abs_diff(
                            &pb_ref.grad(&g_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                            &pb_f.as_ref().unwrap().grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                        );
                        max_burn_diff = max_burn_diff.max(bo).max(bq).max(bk).max(bv).max(bb);
                        // Burn CUDA matmul may use TF32 (~1e-3); exact FP64 check above is < 1e-4.
                        assert!(bo < 1e-3 && bq < 1e-3 && bk < 1e-3 && bv < 1e-3 && bb < 1e-3,
                            "flash vs burn-cuda N={n} H={h}: o={bo:.2e} dq={bq:.2e} dk={bk:.2e} dv={bv:.2e} db={bb:.2e}");
                    }

                    // Also test untracked bias (write_dbias == false) & zero-transpose [B, N, H*32]
                    if with_bias && h == 6 {
                        let d_model = h * hd;
                        let q_bnhd = Tensor::<AdCuda, 4>::from_data(TensorData::new(q_d.clone(), [b, h, n, hd]), &device)
                            .swap_dims(1, 2)
                            .reshape([b, n, d_model])
                            .detach()
                            .require_grad();
                        let k_bnhd = Tensor::<AdCuda, 4>::from_data(TensorData::new(k_d.clone(), [b, h, n, hd]), &device)
                            .swap_dims(1, 2)
                            .reshape([b, n, d_model])
                            .detach()
                            .require_grad();
                        let v_bnhd = Tensor::<AdCuda, 4>::from_data(TensorData::new(v_d.clone(), [b, h, n, hd]), &device)
                            .swap_dims(1, 2)
                            .reshape([b, n, d_model])
                            .detach()
                            .require_grad();
                        let pb_untracked = Tensor::<AdCuda, 3>::from_data(TensorData::new(pb_d.clone(), [bh, n, n]), &device)
                            .swap_dims(1, 2);
                        let pad_bnhd = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                        let w_bnhd = Tensor::<AdCuda, 4>::from_data(TensorData::new(w_d.clone(), [b, h, n, hd]), &device)
                            .swap_dims(1, 2)
                            .reshape([b, n, d_model]);
                        let o_bnhd = try_fused_flash_pair_attn_bnhd(
                            q_bnhd.clone(),
                            k_bnhd.clone(),
                            v_bnhd.clone(),
                            Some(pb_untracked),
                            pad_bnhd,
                            scale,
                            h,
                        )
                        .expect("flash bnhd");
                        let g_bnhd = (o_bnhd.clone() * w_bnhd).sum().backward();
                        let o_bnhd_bh = o_bnhd
                            .reshape([b, n, h, hd])
                            .swap_dims(1, 2)
                            .reshape([bh, n, hd])
                            .into_data()
                            .to_vec::<f32>()
                            .unwrap();
                        let bnhd_err = max_abs_diff(&o_ref_v, &o_bnhd_bh);
                        assert!(bnhd_err < 1e-4, "flash bnhd N={n} fwd_err={bnhd_err:.3e}");
                        let dq_bnhd = q_bnhd
                            .grad(&g_bnhd)
                            .unwrap()
                            .reshape([b, n, h, hd])
                            .swap_dims(1, 2)
                            .reshape([bh, n, hd])
                            .into_data()
                            .to_vec::<f32>()
                            .unwrap();
                        let dq_bnhd_err = max_abs_diff(&dq_ref_v, &dq_bnhd);
                        assert!(dq_bnhd_err < 1e-4, "flash bnhd N={n} dq_err={dq_bnhd_err:.3e}");
                    }

                    // .valid() (non-autodiff Cuda) inference parity
                    if h == 4 {
                        let q_v = Tensor::<Cuda, 3>::from_data(TensorData::new(q_d.clone(), [bh, n, hd]), &device);
                        let k_v = Tensor::<Cuda, 3>::from_data(TensorData::new(k_d.clone(), [bh, n, hd]), &device);
                        let v_v = Tensor::<Cuda, 3>::from_data(TensorData::new(v_d.clone(), [bh, n, hd]), &device);
                        let pad_v = Tensor::<Cuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                        let pb_v = with_bias.then(|| {
                            Tensor::<Cuda, 3>::from_data(TensorData::new(pb_d.clone(), [bh, n, n]), &device).swap_dims(1, 2)
                        });
                        let o_v = try_fused_flash_pair_attn(q_v, k_v, v_v, pb_v, pad_v, scale, h)
                            .expect("valid flash");
                        let v_err = max_abs_diff(&o_ref_v, &o_v.into_data().to_vec::<f32>().unwrap());
                        assert!(v_err < 1e-4, "flash valid N={n} bias={with_bias} err={v_err:.3e}");
                    }
                }
            }
        }

        // Numerical central finite-difference gradient check for both N <= 32 (N=7) and N > 32 (N=35).
        let mut max_fd_err = 0.0f32;
        for &n in &[7usize, 35usize] {
            let b = 1usize;
            let h = 2usize;
            let bh = b * h;
            let q_d = rand_vec(bh * n * hd, 24_900 + n as u64, 0.5);
            let k_d = rand_vec(bh * n * hd, 24_910 + n as u64, 0.5);
            let v_d = rand_vec(bh * n * hd, 24_920 + n as u64, 0.5);
            let pb_d = rand_vec(bh * n * n, 24_930 + n as u64, 0.5);
            let w_d = rand_vec(bh * n * hd, 24_940 + n as u64, 0.5);
            let mut pad_d = vec![0.0f32; b * n];
            pad_d[n - 1] = -1e9;

            let q_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [bh, n, hd]), &device).require_grad();
            let k_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [bh, n, hd]), &device).require_grad();
            let v_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [bh, n, hd]), &device).require_grad();
            let pb_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(pb_d.clone(), [bh, n, n]), &device).require_grad();
            let pad_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
            let w_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_d.clone(), [bh, n, hd]), &device);
            let o = try_fused_flash_pair_attn(q_t.clone(), k_t.clone(), v_t.clone(), Some(pb_t.clone()), pad_t, scale, h).unwrap();
            let g = (o * w_t).sum().backward();
            let dq = q_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let dk = k_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let dv = v_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let db = pb_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();

            let eval_loss = |qv: &[f32], kv: &[f32], vv: &[f32], pbv: &[f32]| -> f64 {
                let qt = Tensor::<Cuda, 3>::from_data(TensorData::new(qv.to_vec(), [bh, n, hd]), &device);
                let kt = Tensor::<Cuda, 3>::from_data(TensorData::new(kv.to_vec(), [bh, n, hd]), &device);
                let vt = Tensor::<Cuda, 3>::from_data(TensorData::new(vv.to_vec(), [bh, n, hd]), &device);
                let pbt = Tensor::<Cuda, 3>::from_data(TensorData::new(pbv.to_vec(), [bh, n, n]), &device);
                let padt = Tensor::<Cuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                let ov = try_fused_flash_pair_attn(qt, kt, vt, Some(pbt), padt, scale, h)
                    .unwrap()
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                ov.iter().zip(w_d.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
            };

            let eps = 2e-3f32;
            let sample_idxs: &[usize] = &[0, 5, 31, 33, bh * n * hd - 33, bh * n * hd - 1];
            for &idx in sample_idxs {
                if idx < q_d.len() {
                    let mut qp = q_d.clone();
                    let mut qm = q_d.clone();
                    qp[idx] += eps;
                    qm[idx] -= eps;
                    let fd = ((eval_loss(&qp, &k_d, &v_d, &pb_d) - eval_loss(&qm, &k_d, &v_d, &pb_d))
                        / (2.0 * eps as f64)) as f32;
                    let err = (dq[idx] - fd).abs();
                    max_fd_err = max_fd_err.max(err);
                    assert!(err < 5e-4, "fd dQ N={n} idx={idx}: analytic={} fd={} err={err}", dq[idx], fd);

                    let mut kp = k_d.clone();
                    let mut km = k_d.clone();
                    kp[idx] += eps;
                    km[idx] -= eps;
                    let fd = ((eval_loss(&q_d, &kp, &v_d, &pb_d) - eval_loss(&q_d, &km, &v_d, &pb_d))
                        / (2.0 * eps as f64)) as f32;
                    let err = (dk[idx] - fd).abs();
                    max_fd_err = max_fd_err.max(err);
                    assert!(err < 5e-4, "fd dK N={n} idx={idx}: analytic={} fd={} err={err}", dk[idx], fd);

                    let mut vp = v_d.clone();
                    let mut vm = v_d.clone();
                    vp[idx] += eps;
                    vm[idx] -= eps;
                    let fd = ((eval_loss(&q_d, &k_d, &vp, &pb_d) - eval_loss(&q_d, &k_d, &vm, &pb_d))
                        / (2.0 * eps as f64)) as f32;
                    let err = (dv[idx] - fd).abs();
                    max_fd_err = max_fd_err.max(err);
                    assert!(err < 5e-4, "fd dV N={n} idx={idx}: analytic={} fd={} err={err}", dv[idx], fd);
                }
            }
            for &idx in &[0usize, 1, n - 1, n + 2, bh * n * n - 2, bh * n * n - 1] {
                if idx < pb_d.len() {
                    let mut pp = pb_d.clone();
                    let mut pm = pb_d.clone();
                    pp[idx] += eps;
                    pm[idx] -= eps;
                    let fd = ((eval_loss(&q_d, &k_d, &v_d, &pp) - eval_loss(&q_d, &k_d, &v_d, &pm))
                        / (2.0 * eps as f64)) as f32;
                    let err = (db[idx] - fd).abs();
                    max_fd_err = max_fd_err.max(err);
                    assert!(err < 5e-4, "fd dBias N={n} idx={idx}: analytic={} fd={} err={err}", db[idx], fd);
                }
            }
        }
        eprintln!(
            "[Wave24 isolated parity] vs_fp64: fwd={max_fwd_err:.2e} dQ={max_dq_err:.2e} dK={max_dk_err:.2e} dV={max_dv_err:.2e} dBias={max_db_err:.2e} | vs_burn_cuda={max_burn_diff:.2e} | max_fd={max_fd_err:.2e}"
        );
    }

    #[test]
    fn wave24_full_v4_model_parity_across_modes_and_seq_lens() {
        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();

        let cases: &[(bool, bool, &[usize])] = &[
            (false, false, &[1, 16, 32, 48, 64, 70]),
            (true, false, &[1, 16, 32, 48, 64, 70]),
            (false, true, &[16, 32, 64]),
            (true, true, &[16, 48, 70]),
        ];

        let mut worst_fp32_fwd = 0.0f32;
        let mut worst_fp32_grad = 0.0f32;

        for &(has_smolgen, qat, ns) in cases {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let cpu = CpuV4Net::deterministic_init(cfg, 24_2026 + if has_smolgen { 11 } else { 0 })
                .expect("deterministic v4 init");
            let model = V4Model::<AdCuda>::new(cfg, &device)
                .load_weights_from_flat(cpu.weights(), &device)
                .expect("load weights")
                .with_qat(qat);

            for &n in ns {
                let b = 2usize;
                let a = 8usize;
                let mut rng = SplitMix64::new(24_500 + n as u64 + if has_smolgen { 200 } else { 0 });
                let ent_d: Vec<f32> = (0..b * n * cfg.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let mut mask_d = vec![1.0f32; b * n];
                if n >= 4 {
                    mask_d[n - 1] = 0.0;
                    mask_d[n + n - 1] = 0.0;
                    mask_d[n + n - 2] = 0.0;
                }
                let codes_d: Vec<i32> = (0..b * n * n)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let goal_d: Vec<f32> = (0..b * cfg.goal_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let act_d: Vec<f32> = (0..b * a * cfg.action_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let ai_d: Vec<i32> = (0..b * a).map(|k| if k % 5 == 0 { -1 } else { (k % n) as i32 }).collect();
                let ti_d: Vec<i32> = (0..b * a).map(|k| if k % 4 == 0 { -1 } else { ((k + 1) % n) as i32 }).collect();
                let t_pol_d = vec![1.0f32 / a as f32; b * a];
                let a_mask_d = vec![1.0f32; b * a];

                let make_inputs = || {
                    (
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), &device),
                        Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdCuda, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), &device)),
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(t_pol_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(a_mask_d.clone(), [b, a]), &device),
                    )
                };

                // Wave 20 explicit attention baseline
                set_all_kernel_switches(true, true, true, false);
                let (e, m, c, g, ac, ai, ti, tp, am) = make_inputs();
                let out_ref = model.forward(e, m, c, g, ac, ai, ti);
                let loss_ref = masked_t2_kl_loss(out_ref.policy_q.policy_logits.clone(), tp, am, 2.0)
                    + out_ref.value.hl_logits.clone().mean()
                    + out_ref.policy_q.sibling_q.clone().mean();
                let grads_ref = loss_ref.backward();

                // Wave 24 FlashAttention (isolate Wave 24 vs Wave 20)
                set_all_kernel_switches(true, true, true, true);
                set_wave28_switches(false, false);
                let (e, m, c, g, ac, ai, ti, tp, am) = make_inputs();
                let out_f = model.forward(e, m, c, g, ac, ai, ti);
                let loss_f = masked_t2_kl_loss(out_f.policy_q.policy_logits.clone(), tp, am, 2.0)
                    + out_f.value.hl_logits.clone().mean()
                    + out_f.policy_q.sibling_q.clone().mean();
                let grads_f = loss_f.backward();

                let mut check_vec = |name: &str, is_grad: bool, r: &[f32], f: &[f32]| {
                    let max_err = max_abs_diff(r, f);
                    let max_mag = r.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    if !qat {
                        if is_grad {
                            worst_fp32_grad = worst_fp32_grad.max(max_err);
                        } else {
                            worst_fp32_fwd = worst_fp32_fwd.max(max_err);
                        }
                        let eff_tol = 1e-3f32 * (1.0 + max_mag * 0.25);
                        assert!(
                            max_err < eff_tol,
                            "wave24 smolgen={has_smolgen} qat={qat} N={n} {name} max_err={max_err:.3e} >= {eff_tol:.3e}"
                        );
                    } else {
                        let mean_err: f32 = r.iter().zip(f.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
                            / r.len().max(1) as f32;
                        let mae_tol = 2e-2f32 * (1.0 + max_mag);
                        assert!(
                            mean_err < mae_tol,
                            "wave24 smolgen={has_smolgen} qat={qat} N={n} {name} mean_err={mean_err:.3e} >= {mae_tol:.3e}"
                        );
                    }
                };

                check_vec(
                    "tokens",
                    false,
                    &out_ref.tokens.into_data().to_vec::<f32>().unwrap(),
                    &out_f.tokens.into_data().to_vec::<f32>().unwrap(),
                );
                check_vec(
                    "policy_logits",
                    false,
                    &out_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                    &out_f.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                );
                check_vec(
                    "hl_logits",
                    false,
                    &out_ref.value.hl_logits.into_data().to_vec::<f32>().unwrap(),
                    &out_f.value.hl_logits.into_data().to_vec::<f32>().unwrap(),
                );

                check_vec(
                    "grad.pair_table",
                    true,
                    &model.pair_table.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    &model.pair_table.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                check_vec(
                    "grad.enc_linear",
                    true,
                    &model.enc_linear.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    &model.enc_linear.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                for (l, layer) in model.layers.iter().enumerate().take(cfg.n_layers) {
                    check_vec(
                        &format!("grad.L{l}.qkv"),
                        true,
                        &layer.qkv.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                        &layer.qkv.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                    );
                    check_vec(
                        &format!("grad.L{l}.o_proj"),
                        true,
                        &layer.o_proj.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                        &layer.o_proj.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                    );
                    if has_smolgen {
                        let sg = layer.smolgen_proj.as_ref().unwrap();
                        check_vec(
                            &format!("grad.L{l}.smolgen_proj"),
                            true,
                            &sg.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                            &sg.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                        );
                    }
                }
                if has_smolgen {
                    let pt_dyn = model.pair_table_dyn.as_ref().unwrap();
                    check_vec(
                        "grad.pair_table_dyn",
                        true,
                        &pt_dyn.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                        &pt_dyn.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                    );
                }

                // .valid() inference parity (covering both FlashAttention N<=64 and fallback N=70)
                if !qat && (n == 16 || n == 64 || n == 70) {
                    let vmodel = model.valid();
                    let make_v = || {
                        (
                            Tensor::<Cuda, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), &device),
                            Tensor::<Cuda, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), &device),
                            Tensor::<Cuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                            Some(Tensor::<Cuda, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), &device)),
                            Tensor::<Cuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), &device),
                            Tensor::<Cuda, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                            Tensor::<Cuda, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                        )
                    };
                    set_all_kernel_switches(true, true, true, false);
                    let (e, m, c, g, ac, ai, ti) = make_v();
                    let ov_ref = vmodel.forward(e, m, c, g, ac, ai, ti);
                    set_all_kernel_switches(true, true, true, true);
                    set_wave28_switches(false, false);
                    let (e, m, c, g, ac, ai, ti) = make_v();
                    let ov_f = vmodel.forward(e, m, c, g, ac, ai, ti);
                    let verr = max_abs_diff(
                        &ov_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                        &ov_f.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                    );
                    assert!(verr < 1e-3, "wave24 valid smolgen={has_smolgen} N={n} err={verr:.3e}");
                }
            }
        }
        eprintln!(
            "[Wave24 full V4Model parity] worst_fp32_fwd={worst_fp32_fwd:.2e} worst_fp32_grad={worst_fp32_grad:.2e}"
        );
    }

    #[ignore = "Wave 24 isolated FlashAttention-with-PairBias RTX 5070 Ti microbenchmark"]
    #[test]
    fn wave24_isolated_flash_attn_microbench() {
        use std::time::Instant;

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let bs: usize = std::env::var("CORTEX_W24_BS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(512);
        let h = 6usize;
        let hd = 32usize;
        let d_model = h * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let rounds = 10usize;
        let inner = 6usize;

        let vram = || -> String {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"])
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default()
        };

        for &n in &[16usize, 32, 48, 64] {
            let bh = bs * h;
            let q_raw_d = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.12f32; bs * n * d_model], [bs, n, d_model]), &device);
            let k_raw_d = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.11f32; bs * n * d_model], [bs, n, d_model]), &device);
            let v_raw_d = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.09f32; bs * n * d_model], [bs, n, d_model]), &device);
            let pb_d = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.05f32; bh * n * n], [bh, n, n]), &device);
            let pad_d = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.0f32; bs * n], [bs, n]), &device);
            let dy_d = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.02f32; bs * n * d_model], [bs, n, d_model]), &device);

            // Mode 0: Wave 20 explicit Q@K^T -> fused softmax -> P@V (with BNHD->BHND transposes)
            // Mode 1: Wave 24 FlashAttention on [BH, N, 32] (still with BNHD->BHND transposes)
            // Mode 2: Wave 24 FlashAttention zero-transpose directly on [B, N, H*32]
            let run_batch = |mode: usize, reps: usize| {
                let mut last = None;
                for _ in 0..reps {
                    let qr = q_raw_d.clone().require_grad();
                    let kr = k_raw_d.clone().require_grad();
                    let vr = v_raw_d.clone().require_grad();
                    let pb = pb_d.clone().require_grad();
                    let out = match mode {
                        0 => {
                            let q = qr.clone().reshape([bs, n, h, hd]).swap_dims(1, 2).reshape([bh, n, hd]);
                            let k_t = kr.clone().reshape([bs, n, h, hd]).swap_dims(1, 2).reshape([bh, n, hd]).swap_dims(1, 2);
                            let v = vr.clone().reshape([bs, n, h, hd]).swap_dims(1, 2).reshape([bh, n, hd]);
                            let qk = q.matmul(k_t);
                            let p = try_fused_scale_bias_mask_softmax(qk, pb.clone(), pad_d.clone(), scale, h * n).unwrap();
                            p.matmul(v).reshape([bs, h, n, hd]).swap_dims(1, 2).reshape([bs, n, d_model])
                        }
                        1 => {
                            let q = qr.clone().reshape([bs, n, h, hd]).swap_dims(1, 2).reshape([bh, n, hd]);
                            let k = kr.clone().reshape([bs, n, h, hd]).swap_dims(1, 2).reshape([bh, n, hd]);
                            let v = vr.clone().reshape([bs, n, h, hd]).swap_dims(1, 2).reshape([bh, n, hd]);
                            try_fused_flash_pair_attn(q, k, v, Some(pb.clone()), pad_d.clone(), scale, h)
                                .unwrap()
                                .reshape([bs, h, n, hd])
                                .swap_dims(1, 2)
                                .reshape([bs, n, d_model])
                        }
                        _ => try_fused_flash_pair_attn_bnhd(
                            qr.clone(),
                            kr.clone(),
                            vr.clone(),
                            Some(pb.clone()),
                            pad_d.clone(),
                            scale,
                            h,
                        )
                        .unwrap(),
                    };
                    let g = (out * dy_d.clone()).sum().backward();
                    last = Some(
                        qr.grad(&g).unwrap().sum()
                            + kr.grad(&g).unwrap().sum()
                            + vr.grad(&g).unwrap().sum()
                            + pb.grad(&g).unwrap().sum(),
                    );
                }
                let chk = last.unwrap().into_data().to_vec::<f32>().unwrap()[0];
                assert!(chk.is_finite());
            };

            for m in 0..3 {
                run_batch(m, 2);
            }
            let mut times = [Vec::with_capacity(rounds), Vec::with_capacity(rounds), Vec::with_capacity(rounds)];
            for _ in 0..rounds {
                for (m, tm) in times.iter_mut().enumerate() {
                    AdCuda::sync(&device).unwrap();
                    let t0 = Instant::now();
                    run_batch(m, inner);
                    AdCuda::sync(&device).unwrap();
                    tm.push(t0.elapsed().as_secs_f64() * 1e3 / inner as f64);
                }
            }
            for t in &mut times {
                t.sort_by(|a, b| a.total_cmp(b));
            }
            let w20_min = times[0][0];
            let w20_med = times[0][rounds / 2];
            let bh_min = times[1][0];
            let bh_med = times[1][rounds / 2];
            let bnhd_min = times[2][0];
            let bnhd_med = times[2][rounds / 2];
            eprintln!(
                "[Wave24 Micro Attn B={bs} N={n:2}] w20={w20_min:.3}/{w20_med:.3}ms | flash_bh={bh_min:.3}/{bh_med:.3}ms ({:.2}x) | flash_bnhd={bnhd_min:.3}/{bnhd_med:.3}ms ({:.2}x, x3={:+.2}ms) | gpu={}",
                w20_min / bh_min,
                w20_min / bnhd_min,
                3.0 * (bnhd_min - w20_min),
                vram()
            );
        }
    }

    #[ignore = "Wave 24 full V4Model RTX 5070 Ti A/B benchmark (Wave 20 vs Wave 24)"]
    #[test]
    fn wave24_full_v4_model_ab_benchmark() {
        use std::fmt::Write as _;
        use std::time::Instant;

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let bs: usize = std::env::var("CORTEX_W24_BS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(512);
        let ba = 16usize;
        let mode_env = std::env::var("CORTEX_W24_MODE").unwrap_or_else(|_| "ab".to_string());
        let configs: Vec<(&str, bool)> = match mode_env.as_str() {
            "w20_only" => vec![("wave20", false)],
            "w24_only" => vec![("wave24", true)],
            _ => vec![("wave20", false), ("wave24", true)],
        };

        let vram = || -> String {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"])
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default()
        };

        let only_n: Option<usize> = std::env::var("CORTEX_W24_N").ok().and_then(|s| s.parse().ok());
        let only_tag = std::env::var("CORTEX_W24_TAG").ok();

        for &(has_smolgen, qat) in &[(false, false), (true, false), (false, true), (true, true)] {
            let tag = format!(
                "{}_{}",
                if has_smolgen { "smolgen" } else { "static" },
                if qat { "qat" } else { "fp32" }
            );
            if let Some(ref want) = only_tag
                && want != &tag
            {
                continue;
            }
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let model = V4Model::<AdCuda>::new(cfg, &device).with_qat(qat);

            for &bn in &[16usize, 32, 64] {
                if let Some(wn) = only_n
                    && wn != bn
                {
                    continue;
                }
                let mut rng = SplitMix64::new(24_800 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pair_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_t = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
                    &device,
                );
                let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<AdCuda, 2>::from_data(
                    TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
                    &device,
                );
                let act_t = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
                    &device,
                );
                let ai_t = Tensor::<AdCuda, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    &device,
                );
                let ti_t = Tensor::<AdCuda, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    &device,
                );
                let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                let steps = if bn >= 64 { 10usize } else { 14usize };
                let mut per_cfg_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); configs.len()];

                for &(_name, flash_on) in &configs {
                    set_all_kernel_switches(true, true, true, flash_on);
                    set_wave28_switches(false, false);
                    for _ in 0..2 {
                        let o = model.forward(
                            ent_t.clone(),
                            mask_t.clone(),
                            pair_t.clone(),
                            Some(goal_t.clone()),
                            act_t.clone(),
                            ai_t.clone(),
                            ti_t.clone(),
                        );
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grads = l.backward();
                        let chk = (model.pair_table.grad(&grads).unwrap().sum()
                            + model.enc_linear.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].qkv.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].gate_up.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].norm1.gamma.grad(&grads).unwrap().sum()
                            + model.pol_fc2.weight.grad(&grads).unwrap().sum())
                        .into_data()
                        .to_vec::<f32>()
                        .unwrap()[0];
                        assert!(chk.is_finite());
                    }
                }

                for _round in 0..steps {
                    for (ci, &(_name, flash_on)) in configs.iter().enumerate() {
                        set_all_kernel_switches(true, true, true, flash_on);
                        set_wave28_switches(false, false);
                        AdCuda::sync(&device).expect("sync pre");
                        let t0 = Instant::now();
                        let o = model.forward(
                            ent_t.clone(),
                            mask_t.clone(),
                            pair_t.clone(),
                            Some(goal_t.clone()),
                            act_t.clone(),
                            ai_t.clone(),
                            ti_t.clone(),
                        );
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grads = l.backward();
                        let s = model.pair_table.grad(&grads).unwrap().sum()
                            + model.enc_linear.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].qkv.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].gate_up.weight.grad(&grads).unwrap().sum()
                            + model.layers[0].norm1.gamma.grad(&grads).unwrap().sum()
                            + model.pol_fc2.weight.grad(&grads).unwrap().sum();
                        let chk = s.into_data().to_vec::<f32>().unwrap()[0];
                        assert!(chk.is_finite());
                        AdCuda::sync(&device).expect("sync post");
                        per_cfg_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }

                let mut line = format!("[Wave24 AB B={bs} {tag:12} N={bn:2}]");
                for (ci, &(name, _)) in configs.iter().enumerate() {
                    let mut v = per_cfg_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let min_ms = v[0];
                    let med_ms = v[v.len() / 2];
                    let sps = bs as f64 / (min_ms * 1e-3);
                    let _ = write!(line, " {name}={min_ms:5.2}/{med_ms:5.2}ms ({sps:7.0} s/s)");
                }
                if configs.len() == 2 {
                    let mut v0 = per_cfg_ms[0].clone();
                    let mut v1 = per_cfg_ms[1].clone();
                    v0.sort_by(|a, b| a.total_cmp(b));
                    v1.sort_by(|a, b| a.total_cmp(b));
                    let _ = write!(
                        line,
                        " | speedup={:.2}x (med {:.2}x)",
                        v0[0] / v1[0],
                        v0[v0.len() / 2] / v1[v1.len() / 2]
                    );
                }
                let _ = write!(line, " | gpu={}", vram());
                eprintln!("{line}");
            }
        }
    }

    #[test]
    fn wave28_packed_tactical_lut_exhaustive_and_isolated_parity_and_fd() {
        use burn_core::tensor::FloatDType;

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();

        // 1. Exhaustive bit-for-bit verification of 30-bit packed tactical LUT for all 2304 codes.
        let packed = build_packed_tactical_lut_u32();
        assert_eq!(packed.len(), PAIR_JOINT_COUNT_TACTICAL);
        for (code, &p) in packed.iter().enumerate() {
            assert_eq!(p >> 31, 0, "bit 31 must stay 0 for code={code}");
            let ([b0, b1, b2, b3, b4], b5_opt) = PairBiasSpec::bucket_indices(code as u32);
            assert_eq!((p & 31) as usize, b0);
            assert_eq!(((p >> 5) & 31) as usize, b1);
            assert_eq!(((p >> 10) & 31) as usize, b2);
            assert_eq!(((p >> 15) & 31) as usize, b3);
            assert_eq!(((p >> 20) & 31) as usize, b4);
            let has_b5 = (p >> 30) != 0;
            assert_eq!(has_b5, b5_opt.is_some());
            if let Some(b5) = b5_opt {
                assert_eq!(((p >> 25) & 31) as usize, b5);
            }
        }

        // 2. Fallback checks for unsupported shapes (N=65, hd!=32, pb=65).
        {
            let mk = |b: usize, n: usize, h: usize, hd: usize, pb: usize| {
                (
                    Tensor::<AdCuda, 3>::zeros([b, n, h * hd], &device),
                    Tensor::<AdCuda, 3>::zeros([b, n, h * hd], &device),
                    Tensor::<AdCuda, 3>::zeros([b, n, h * hd], &device),
                    Tensor::<AdCuda, 3, Int>::zeros([b, n, n], &device),
                    Tensor::<AdCuda, 3>::zeros([1, h, pb], &device),
                    Tensor::<AdCuda, 2>::zeros([b, n], &device),
                )
            };
            let (q, k, v, c, w, p) = mk(2, 65, 2, 32, 32);
            assert!(try_fused_flash_pair_bias_attn_bnhd(q, k, v, c, w, p, 0.176, 2, true).is_err());
            let (q, k, v, c, w, p) = mk(2, 16, 2, 16, 32);
            assert!(try_fused_flash_pair_bias_attn_bnhd(q, k, v, c, w, p, 0.25, 2, true).is_err());
            let (q, k, v, c, w, p) = mk(2, 16, 2, 32, 65);
            assert!(try_fused_flash_pair_bias_attn_bnhd(q, k, v, c, w, p, 0.176, 2, false).is_err());
        }

        // Exact FP64 CPU reference for fused PairBias + Attention fwd & bwd (dQ, dK, dV, d_weff).
        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        let cpu_fp64_fused_ref = |b: usize,
                                  h: usize,
                                  n: usize,
                                  pb: usize,
                                  is_tactical: bool,
                                  b_eff: usize,
                                  q_bnhd: &[f32],
                                  k_bnhd: &[f32],
                                  v_bnhd: &[f32],
                                  codes: &[i32],
                                  w_eff: &[f32],
                                  pad: &[f32],
                                  dy_bnhd: &[f32],
                                  scale: f32|
         -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let hd = 32usize;
            let d_model = h * hd;
            let mut o_out = vec![0.0f32; b * n * d_model];
            let mut dq_out = vec![0.0f32; b * n * d_model];
            let mut dk_out = vec![0.0f32; b * n * d_model];
            let mut dv_out = vec![0.0f32; b * n * d_model];
            let mut dweff_out = vec![0.0f64; b_eff * h * pb];
            let sc64 = scale as f64;
            let max_code = if is_tactical {
                (PAIR_JOINT_COUNT_TACTICAL - 1) as i32
            } else {
                (pb - 1) as i32
            };

            let eval_pb = |bi: usize, hi: usize, raw_code: i32| -> f64 {
                let c = raw_code.clamp(0, max_code) as u32;
                let wb = if b_eff > 1 { bi } else { 0 };
                let off = (wb * h + hi) * pb;
                if is_tactical {
                    let ([b0, b1, b2, b3, b4], b5) = PairBiasSpec::bucket_indices(c);
                    let mut s = w_eff[off + b0] as f64
                        + w_eff[off + b1] as f64
                        + w_eff[off + b2] as f64
                        + w_eff[off + b3] as f64
                        + w_eff[off + b4] as f64;
                    if let Some(sp) = b5 {
                        s += w_eff[off + sp] as f64;
                    }
                    s
                } else {
                    w_eff[off + c as usize] as f64
                }
            };

            for bi in 0..b {
                for hi in 0..h {
                    let mut probs = vec![0.0f64; n * n];
                    let mut dscores = vec![0.0f64; n * n];
                    for i in 0..n {
                        let mut scores = vec![0.0f64; n];
                        let mut mx = f64::NEG_INFINITY;
                        for j in 0..n {
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                let qv = q_bnhd[(bi * n + i) * d_model + hi * hd + d] as f64;
                                let kv = k_bnhd[(bi * n + j) * d_model + hi * hd + d] as f64;
                                dot += qv * kv;
                            }
                            let pb_ij = eval_pb(bi, hi, codes[(bi * n + i) * n + j]);
                            let sc = ((dot * sc64) as f32 + pad[bi * n + j] + pb_ij as f32) as f64;
                            scores[j] = sc;
                            mx = mx.max(sc);
                        }
                        let mut sum = 0.0f64;
                        for j in 0..n {
                            let e = (scores[j] - mx).exp();
                            probs[i * n + j] = e;
                            sum += e;
                        }
                        for j in 0..n {
                            probs[i * n + j] /= sum;
                        }
                        let mut di = 0.0f64;
                        for d in 0..hd {
                            let mut ov = 0.0f64;
                            for j in 0..n {
                                ov += probs[i * n + j]
                                    * v_bnhd[(bi * n + j) * d_model + hi * hd + d] as f64;
                            }
                            let o_idx = (bi * n + i) * d_model + hi * hd + d;
                            o_out[o_idx] = ov as f32;
                            di += ov * dy_bnhd[o_idx] as f64;
                        }
                        for j in 0..n {
                            let mut dp = 0.0f64;
                            for d in 0..hd {
                                dp += dy_bnhd[(bi * n + i) * d_model + hi * hd + d] as f64
                                    * v_bnhd[(bi * n + j) * d_model + hi * hd + d] as f64;
                            }
                            let ds = probs[i * n + j] * (dp - di);
                            dscores[i * n + j] = ds;

                            let c = codes[(bi * n + i) * n + j].clamp(0, max_code) as u32;
                            let wb = if b_eff > 1 { bi } else { 0 };
                            let off = (wb * h + hi) * pb;
                            if is_tactical {
                                let ([b0, b1, b2, b3, b4], b5) = PairBiasSpec::bucket_indices(c);
                                dweff_out[off + b0] += ds;
                                dweff_out[off + b1] += ds;
                                dweff_out[off + b2] += ds;
                                dweff_out[off + b3] += ds;
                                dweff_out[off + b4] += ds;
                                if let Some(sp) = b5 {
                                    dweff_out[off + sp] += ds;
                                }
                            } else {
                                dweff_out[off + c as usize] += ds;
                            }
                        }
                        for d in 0..hd {
                            let mut dq = 0.0f64;
                            for j in 0..n {
                                dq += dscores[i * n + j]
                                    * k_bnhd[(bi * n + j) * d_model + hi * hd + d] as f64;
                            }
                            dq_out[(bi * n + i) * d_model + hi * hd + d] = (dq * sc64) as f32;
                        }
                    }
                    for j in 0..n {
                        for d in 0..hd {
                            let mut dk = 0.0f64;
                            let mut dv = 0.0f64;
                            for i in 0..n {
                                dk += dscores[i * n + j]
                                    * q_bnhd[(bi * n + i) * d_model + hi * hd + d] as f64;
                                dv += probs[i * n + j]
                                    * dy_bnhd[(bi * n + i) * d_model + hi * hd + d] as f64;
                            }
                            dk_out[(bi * n + j) * d_model + hi * hd + d] = (dk * sc64) as f32;
                            dv_out[(bi * n + j) * d_model + hi * hd + d] = dv as f32;
                        }
                    }
                }
            }
            let dweff_f32 = dweff_out.into_iter().map(|v| v as f32).collect();
            (o_out, dq_out, dk_out, dv_out, dweff_f32)
        };

        let hd = 32usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut max_fp32_fwd = 0.0f32;
        let mut max_fp32_dq = 0.0f32;
        let mut max_fp32_dk = 0.0f32;
        let mut max_fp32_dv = 0.0f32;
        let mut max_fp32_dweff = 0.0f32;
        let mut max_bf16_amp_fwd = 0.0f32;
        let mut max_bf16_amp_grad = 0.0f32;
        let mut max_bf16_pure_fwd = 0.0f32;

        // 3. Sweep N, H, Tactical (pb=32) & Generic Direct (pb=1, 13, 48, 64), Static & Smolgen,
        //    including negative & OOB codes, masked & all-masked rows, FP32, AMP-BF16, .valid(),
        //    and pure Cuda<bf16>.
        for &n in &[1usize, 7, 16, 17, 32, 48, 64] {
            for &h in &[1usize, 4, 6] {
                let b = 3usize;
                let d_model = h * hd;
                let seed_base = (n as u64) * 1000 + (h as u64) * 100;
                let q_d = rand_vec(b * n * d_model, 28_000 + seed_base, 1.0);
                let k_d = rand_vec(b * n * d_model, 28_100 + seed_base, 1.0);
                let v_d = rand_vec(b * n * d_model, 28_200 + seed_base, 1.0);
                let w_d = rand_vec(b * n * d_model, 28_300 + seed_base, 0.8);

                let mut pad_d = vec![0.0f32; b * n];
                if n >= 2 {
                    pad_d[n - 1] = -1e9;
                    for j in (n / 2)..n {
                        pad_d[n + j] = -1e9;
                    }
                }
                for j in 0..n {
                    pad_d[2 * n + j] = -1e9;
                }

                // Choose domain specs per H so all (tactical, direct<=32, direct>32) are hit across all N
                let specs: &[(usize, bool)] = match h {
                    6 => &[(32, true), (48, false)],
                    4 => &[(32, true), (13, false), (64, false)],
                    _ => &[(32, true), (1, false)],
                };
                for &(pb, is_tactical) in specs {
                    let mut rng = SplitMix64::new(28_400 + seed_base + pb as u64);
                    let upper = if is_tactical {
                        PAIR_JOINT_COUNT_TACTICAL as i32
                    } else {
                        pb as i32
                    };
                    let mut codes_d: Vec<i32> = (0..b * n * n)
                        .map(|idx| match idx % 19 {
                            0 => -5,          // negative clamp test
                            1 => upper + 17,  // OOB upper clamp test
                            2 if is_tactical => ((rng.next_u64() % 1152) * 2 + 1) as i32, // 6-bucket (special=1)
                            3 if is_tactical => ((rng.next_u64() % 1152) * 2) as i32,     // 5-bucket (special=0)
                            _ => (rng.next_u64() % upper as u64) as i32,
                        })
                        .collect();
                    if n == 1 {
                        codes_d[0] = -3;
                        codes_d[1] = upper + 9;
                        codes_d[2] = upper - 1;
                    }

                    for &is_smolgen in &[false, true] {
                        let b_eff = if is_smolgen { b } else { 1 };
                        let weff_d = rand_vec(
                            b_eff * h * pb,
                            28_500 + seed_base + pb as u64 + u64::from(is_smolgen),
                            0.3,
                        );

                        let (o_ref, dq_ref, dk_ref, dv_ref, dw_ref) = cpu_fp64_fused_ref(
                            b,
                            h,
                            n,
                            pb,
                            is_tactical,
                            b_eff,
                            &q_d,
                            &k_d,
                            &v_d,
                            &codes_d,
                            &weff_d,
                            &pad_d,
                            &w_d,
                            scale,
                        );

                        // (a) FP32 Autodiff<Cuda>
                        let q_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), &device).require_grad();
                        let k_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), &device).require_grad();
                        let v_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), &device).require_grad();
                        let c_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                        let we_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device).require_grad();
                        let p_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                        let dy_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_d.clone(), [b, n, d_model]), &device);

                        let o_t = try_fused_flash_pair_bias_attn_bnhd(
                            q_t.clone(),
                            k_t.clone(),
                            v_t.clone(),
                            c_t,
                            we_t.clone(),
                            p_t,
                            scale,
                            h,
                            is_tactical,
                        )
                        .expect("wave28 fp32");
                        assert_eq!(o_t.dtype(), DType::F32);
                        let g = (o_t.clone() * dy_t).sum().backward();

                        let eo = max_abs_diff(&o_ref, &o_t.into_data().to_vec::<f32>().unwrap());
                        let edq = max_abs_diff(&dq_ref, &q_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap());
                        let edk = max_abs_diff(&dk_ref, &k_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap());
                        let edv = max_abs_diff(&dv_ref, &v_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap());
                        let edw = max_abs_diff(&dw_ref, &we_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap());
                        max_fp32_fwd = max_fp32_fwd.max(eo);
                        max_fp32_dq = max_fp32_dq.max(edq);
                        max_fp32_dk = max_fp32_dk.max(edk);
                        max_fp32_dv = max_fp32_dv.max(edv);
                        max_fp32_dweff = max_fp32_dweff.max(edw);
                        assert!(eo < 1e-4, "W28 FP32 N={n} H={h} pb={pb} tact={is_tactical} sg={is_smolgen} eo={eo:.3e}");
                        assert!(edq < 1e-4, "W28 FP32 N={n} H={h} pb={pb} tact={is_tactical} sg={is_smolgen} edq={edq:.3e}");
                        assert!(edk < 1e-4, "W28 FP32 N={n} H={h} pb={pb} tact={is_tactical} sg={is_smolgen} edk={edk:.3e}");
                        assert!(edv < 1e-4, "W28 FP32 N={n} H={h} pb={pb} tact={is_tactical} sg={is_smolgen} edv={edv:.3e}");
                        assert!(edw < 1e-4, "W28 FP32 N={n} H={h} pb={pb} tact={is_tactical} sg={is_smolgen} edw={edw:.3e}");

                        // (b) .valid() Cuda<f32> inference
                        if h == 6 || n == 17 {
                            let q_v = Tensor::<Cuda, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), &device);
                            let k_v = Tensor::<Cuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), &device);
                            let v_v = Tensor::<Cuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), &device);
                            let c_v = Tensor::<Cuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                            let we_v = Tensor::<Cuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device);
                            let p_v = Tensor::<Cuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                            let o_v = try_fused_flash_pair_bias_attn_bnhd(q_v, k_v, v_v, c_v, we_v, p_v, scale, h, is_tactical)
                                .expect("wave28 valid");
                            let ev = max_abs_diff(&o_ref, &o_v.into_data().to_vec::<f32>().unwrap());
                            assert!(ev < 1e-4, "W28 valid N={n} H={h} pb={pb} ev={ev:.3e}");
                        }

                        // (c) AMP-BF16 (F=BF16 Q/K/V/O, W=F32 w_eff/pad/d_weff) on Autodiff<Cuda>
                        if h == 6 || (h == 4 && n == 32) {
                            let q_b = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), &device).require_grad();
                            let k_b = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), &device).require_grad();
                            let v_b = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), &device).require_grad();
                            let c_b = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                            let we_b = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device).require_grad();
                            let p_b = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                            let dy_b = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_d.clone(), [b, n, d_model]), &device);

                            let o_b = try_fused_flash_pair_bias_attn_bnhd(
                                q_b.clone().cast(FloatDType::BF16),
                                k_b.clone().cast(FloatDType::BF16),
                                v_b.clone().cast(FloatDType::BF16),
                                c_b,
                                we_b.clone(),
                                p_b,
                                scale,
                                h,
                                is_tactical,
                            )
                            .expect("wave28 amp bf16");
                            assert_eq!(o_b.dtype(), DType::BF16);
                            let g_b = (o_b.clone().cast(FloatDType::F32) * dy_b).sum().backward();
                            let eo_b = max_abs_diff(&o_ref, &o_b.cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap());
                            let edq_b = max_abs_diff(&dq_ref, &q_b.grad(&g_b).unwrap().into_data().to_vec::<f32>().unwrap());
                            let edk_b = max_abs_diff(&dk_ref, &k_b.grad(&g_b).unwrap().into_data().to_vec::<f32>().unwrap());
                            let edv_b = max_abs_diff(&dv_ref, &v_b.grad(&g_b).unwrap().into_data().to_vec::<f32>().unwrap());
                            let gwe_b = we_b.grad(&g_b).unwrap();
                            assert_eq!(gwe_b.dtype(), DType::F32, "AMP-BF16 d_weff must stay F32");
                            let edw_b = max_abs_diff(&dw_ref, &gwe_b.into_data().to_vec::<f32>().unwrap());
                            max_bf16_amp_fwd = max_bf16_amp_fwd.max(eo_b);
                            max_bf16_amp_grad = max_bf16_amp_grad.max(edq_b).max(edk_b).max(edv_b).max(edw_b);
                            let dw_mag = dw_ref.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                            assert!(eo_b < 2e-2, "W28 AMP-BF16 N={n} H={h} pb={pb} eo={eo_b:.3e}");
                            assert!(edq_b < 5e-2 && edk_b < 5e-2 && edv_b < 5e-2,
                                "W28 AMP-BF16 N={n} H={h} pb={pb} edq={edq_b:.2e} edk={edk_b:.2e} edv={edv_b:.2e}");
                            assert!(edw_b < 5e-2 * (1.0 + dw_mag), "W28 AMP-BF16 d_weff N={n} H={h} pb={pb} edw={edw_b:.3e}");

                            // (d) Pure Cuda<bf16, i32> (F=BF16, W=BF16)
                            let q_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                            let k_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                            let v_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                            let c_p = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                            let we_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), (&device, DType::BF16));
                            let p_p = Tensor::<CudaBf16, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), (&device, DType::BF16));
                            let o_p = try_fused_flash_pair_bias_attn_bnhd(q_p, k_p, v_p, c_p, we_p, p_p, scale, h, is_tactical)
                                .expect("wave28 pure bf16");
                            assert_eq!(o_p.dtype(), DType::BF16);
                            let o_p_f32 = o_p.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                            let ep = max_abs_diff(&o_ref, &o_p_f32);
                            max_bf16_pure_fwd = max_bf16_pure_fwd.max(ep);
                            assert!(ep < 2e-2, "W28 pure BF16 N={n} H={h} pb={pb} ep={ep:.3e}");
                        }
                    }
                }
            }
        }

        // 4. Numerical central finite-difference gradient check for N=7 & N=35 across Tactical/Direct & Static/Smolgen.
        let mut max_fd_err = 0.0f32;
        for &(n, pb, is_tactical, is_smolgen) in &[
            (7usize, 32usize, true, false),
            (7usize, 32usize, true, true),
            (35usize, 32usize, true, false),
            (35usize, 48usize, false, true),
        ] {
            let b = 2usize;
            let h = 2usize;
            let d_model = h * hd;
            let b_eff = if is_smolgen { b } else { 1 };
            let q_d = rand_vec(b * n * d_model, 28_900 + n as u64, 0.5);
            let k_d = rand_vec(b * n * d_model, 28_910 + n as u64, 0.5);
            let v_d = rand_vec(b * n * d_model, 28_920 + n as u64, 0.5);
            let we_d = rand_vec(b_eff * h * pb, 28_930 + n as u64, 0.4);
            let w_d = rand_vec(b * n * d_model, 28_940 + n as u64, 0.5);
            let mut rng = SplitMix64::new(28_950 + n as u64 + pb as u64);
            let upper = if is_tactical { PAIR_JOINT_COUNT_TACTICAL as u64 } else { pb as u64 };
            let codes_d: Vec<i32> = (0..b * n * n).map(|_| (rng.next_u64() % upper) as i32).collect();
            let mut pad_d = vec![0.0f32; b * n];
            pad_d[n - 1] = -1e9;

            let q_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), &device).require_grad();
            let k_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), &device).require_grad();
            let v_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), &device).require_grad();
            let c_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
            let we_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(we_d.clone(), [b_eff, h, pb]), &device).require_grad();
            let p_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
            let dy_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_d.clone(), [b, n, d_model]), &device);
            let o = try_fused_flash_pair_bias_attn_bnhd(q_t.clone(), k_t.clone(), v_t.clone(), c_t, we_t.clone(), p_t, scale, h, is_tactical).unwrap();
            let g = (o * dy_t).sum().backward();
            let dq = q_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let dk = k_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let dv = v_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
            let dw = we_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();

            let eval_loss = |qv: &[f32], kv: &[f32], vv: &[f32], wev: &[f32]| -> f64 {
                let qt = Tensor::<Cuda, 3>::from_data(TensorData::new(qv.to_vec(), [b, n, d_model]), &device);
                let kt = Tensor::<Cuda, 3>::from_data(TensorData::new(kv.to_vec(), [b, n, d_model]), &device);
                let vt = Tensor::<Cuda, 3>::from_data(TensorData::new(vv.to_vec(), [b, n, d_model]), &device);
                let ct = Tensor::<Cuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                let wet = Tensor::<Cuda, 3>::from_data(TensorData::new(wev.to_vec(), [b_eff, h, pb]), &device);
                let pt = Tensor::<Cuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                let ov = try_fused_flash_pair_bias_attn_bnhd(qt, kt, vt, ct, wet, pt, scale, h, is_tactical)
                    .unwrap()
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                ov.iter().zip(w_d.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
            };

            let eps = 2e-3f32;
            for &idx in &[0usize, 5, 33, b * n * d_model - 1] {
                if idx < q_d.len() {
                    let (mut qp, mut qm) = (q_d.clone(), q_d.clone());
                    qp[idx] += eps;
                    qm[idx] -= eps;
                    let fd = ((eval_loss(&qp, &k_d, &v_d, &we_d) - eval_loss(&qm, &k_d, &v_d, &we_d)) / (2.0 * eps as f64)) as f32;
                    let err = (dq[idx] - fd).abs();
                    max_fd_err = max_fd_err.max(err);
                    assert!(err < 5e-4, "W28 fd dQ N={n} idx={idx}: analytic={} fd={}", dq[idx], fd);

                    let (mut kp, mut km) = (k_d.clone(), k_d.clone());
                    kp[idx] += eps;
                    km[idx] -= eps;
                    let fd = ((eval_loss(&q_d, &kp, &v_d, &we_d) - eval_loss(&q_d, &km, &v_d, &we_d)) / (2.0 * eps as f64)) as f32;
                    let err = (dk[idx] - fd).abs();
                    max_fd_err = max_fd_err.max(err);
                    assert!(err < 5e-4, "W28 fd dK N={n} idx={idx}: analytic={} fd={}", dk[idx], fd);

                    let (mut vp, mut vm) = (v_d.clone(), v_d.clone());
                    vp[idx] += eps;
                    vm[idx] -= eps;
                    let fd = ((eval_loss(&q_d, &k_d, &vp, &we_d) - eval_loss(&q_d, &k_d, &vm, &we_d)) / (2.0 * eps as f64)) as f32;
                    let err = (dv[idx] - fd).abs();
                    max_fd_err = max_fd_err.max(err);
                    assert!(err < 5e-4, "W28 fd dV N={n} idx={idx}: analytic={} fd={}", dv[idx], fd);
                }
            }
            for &idx in &[0usize, 1, 16, 25, pb - 1, we_d.len() - 1] {
                if idx < we_d.len() {
                    let (mut wp, mut wm) = (we_d.clone(), we_d.clone());
                    wp[idx] += eps;
                    wm[idx] -= eps;
                    let fd = ((eval_loss(&q_d, &k_d, &v_d, &wp) - eval_loss(&q_d, &k_d, &v_d, &wm)) / (2.0 * eps as f64)) as f32;
                    let err = (dw[idx] - fd).abs();
                    max_fd_err = max_fd_err.max(err);
                    assert!(err < 1e-3, "W28 fd d_weff N={n} pb={pb} sg={is_smolgen} idx={idx}: analytic={} fd={} err={err}", dw[idx], fd);
                }
            }
        }
        eprintln!(
            "[Wave28 isolated parity] FP32 vs FP64: fwd={max_fp32_fwd:.2e} dQ={max_fp32_dq:.2e} dK={max_fp32_dk:.2e} dV={max_fp32_dv:.2e} dWeff={max_fp32_dweff:.2e} | AMP-BF16: fwd={max_bf16_amp_fwd:.2e} grad={max_bf16_amp_grad:.2e} | pure-BF16: fwd={max_bf16_pure_fwd:.2e} | max_fd={max_fd_err:.2e}"
        );
    }

    #[test]
    fn wave28_full_v4_model_parity_across_all_modes_and_seq_lens() {
        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();

        // Tactical 192x3: (has_smolgen, amp_bf16, qat, seq_lens)
        let cases: &[(bool, bool, bool, &[usize])] = &[
            (false, false, false, &[1, 16, 32, 48, 64, 70]),
            (true, false, false, &[1, 16, 32, 48, 64, 70]),
            (false, true, false, &[1, 16, 32, 48, 64, 70]),
            (true, true, false, &[1, 16, 32, 48, 64, 70]),
            (false, false, true, &[16, 32, 64, 70]),
            (true, false, true, &[16, 48, 64, 70]),
        ];

        let mut worst_fp32_fwd = 0.0f32;
        let mut worst_fp32_grad = 0.0f32;
        let mut worst_bf16_fwd = 0.0f32;
        let mut worst_bf16_grad = 0.0f32;
        let mut worst_pure_bf16 = 0.0f32;

        for &(has_smolgen, amp_bf16, qat, ns) in cases {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let mut cpu = CpuV4Net::deterministic_init(cfg, 28_2026 + u64::from(has_smolgen) * 11)
                .expect("deterministic v4 init");
            if has_smolgen {
                // Activate non-zero Smolgen LUT2 & projections so g1 != 1 and g2 != 0 are tested.
                let mut flat = cpu.weights().to_vec();
                let layout = cfg.layout();
                let mut wrng = SplitMix64::new(28_2099);
                if let Some(ptd) = layout.pair_table_dyn {
                    for v in &mut flat[ptd.off..ptd.off + ptd.len] {
                        *v = (wrng.next_f32() * 2.0 - 1.0) * 0.2;
                    }
                }
                for sg in &layout.smolgen_projs {
                    for v in &mut flat[sg.w_off..sg.w_off + sg.d_in * sg.d_out] {
                        *v = (wrng.next_f32() * 2.0 - 1.0) * 0.1;
                    }
                    for v in &mut flat[sg.b_off..sg.b_off + sg.d_out] {
                        *v = (wrng.next_f32() * 2.0 - 1.0) * 0.1;
                    }
                }
                cpu = CpuV4Net::from_weights(cfg, flat).expect("active smolgen init");
            }
            let model = V4Model::<AdCuda>::new(cfg, &device)
                .load_weights_from_flat(cpu.weights(), &device)
                .expect("load weights")
                .with_amp_bf16(amp_bf16)
                .with_qat(qat);

            for &n in ns {
                let b = 2usize;
                let a = 8usize;
                let mut rng = SplitMix64::new(28_500 + n as u64 + u64::from(has_smolgen) * 200);
                let ent_d: Vec<f32> = (0..b * n * cfg.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let mut mask_d = vec![1.0f32; b * n];
                if n >= 4 {
                    mask_d[n - 1] = 0.0;
                    mask_d[n + n - 1] = 0.0;
                    mask_d[n + n - 2] = 0.0;
                }
                let codes_d: Vec<i32> = (0..b * n * n)
                    .map(|idx| match idx % 31 {
                        0 => -1,
                        1 => PAIR_JOINT_COUNT_TACTICAL as i32 + 5,
                        _ => (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32,
                    })
                    .collect();
                let goal_d: Vec<f32> = (0..b * cfg.goal_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let act_d: Vec<f32> = (0..b * a * cfg.action_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let ai_d: Vec<i32> = (0..b * a).map(|k| if k % 5 == 0 { -1 } else { (k % n) as i32 }).collect();
                let ti_d: Vec<i32> = (0..b * a).map(|k| if k % 4 == 0 { -1 } else { ((k + 1) % n) as i32 }).collect();
                let t_pol_d = vec![1.0f32 / a as f32; b * a];
                let a_mask_d = vec![1.0f32; b * a];

                let make_inputs = || {
                    (
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), &device),
                        Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdCuda, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), &device)),
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(t_pol_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(a_mask_d.clone(), [b, a]), &device),
                    )
                };

                // Baseline: Wave 24 (FP32/QAT) or Wave 23B explicit BF16 (AMP-BF16).
                // For Smolgen N<=64, use exact 16-aligned gather_pair_biases + forward_trunk_with_pair_biases
                // as reference (avoids Burn 0.21 cubek-matmul [2, 1024, 32] @ [2, 32, 6] bug at N=32, which
                // Wave 28 also eliminates in production!).
                set_all_kernel_switches(true, true, true, true);
                set_wave28_switches(false, false);
                let (e, m, c, g, ac, ai, ti, tp, am) = make_inputs();
                let out_ref = if has_smolgen && n <= 64 {
                    let (pb1, pb2) = model.gather_pair_biases(c);
                    let tokens = model.forward_trunk_with_pair_biases(e, m.clone(), pb1, pb2, g);
                    let value = model.forward_value(&tokens);
                    let policy_q = model.forward_policy_q(&tokens, &m, ac, ai, ti);
                    crate::v4_burn::V4Output { tokens, value, policy_q }
                } else {
                    model.forward(e, m, c, g, ac, ai, ti)
                };
                let loss_ref = masked_t2_kl_loss(out_ref.policy_q.policy_logits.clone(), tp, am, 2.0)
                    + out_ref.value.hl_logits.clone().mean()
                    + out_ref.policy_q.sibling_q.clone().mean();
                let grads_ref = loss_ref.backward();

                // Wave 28: Fused in-kernel PairBias + FP32/BF16 FlashAttention (falls back at N=70)
                set_wave28_switches(true, true);
                let (e, m, c, g, ac, ai, ti, tp, am) = make_inputs();
                let out_f = model.forward(e, m, c, g, ac, ai, ti);
                let loss_f = masked_t2_kl_loss(out_f.policy_q.policy_logits.clone(), tp, am, 2.0)
                    + out_f.value.hl_logits.clone().mean()
                    + out_f.policy_q.sibling_q.clone().mean();
                let grads_f = loss_f.backward();

                let mut check_vec = |name: &str, is_grad: bool, r: &[f32], f: &[f32]| {
                    let max_err = max_abs_diff(r, f);
                    let max_mag = r.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    if !qat && !amp_bf16 {
                        if is_grad {
                            worst_fp32_grad = worst_fp32_grad.max(max_err);
                        } else {
                            worst_fp32_fwd = worst_fp32_fwd.max(max_err);
                        }
                        let eff_tol = 1e-3f32 * (1.0 + max_mag * 0.25);
                        assert!(
                            max_err < eff_tol,
                            "W28 FP32 sg={has_smolgen} N={n} {name} max_err={max_err:.3e} >= {eff_tol:.3e}"
                        );
                    } else if amp_bf16 {
                        if is_grad {
                            worst_bf16_grad = worst_bf16_grad.max(max_err);
                        } else {
                            worst_bf16_fwd = worst_bf16_fwd.max(max_err);
                        }
                        let eff_tol = 3e-2f32 * (1.0 + max_mag);
                        assert!(
                            max_err < eff_tol,
                            "W28 AMP-BF16 sg={has_smolgen} N={n} {name} max_err={max_err:.3e} >= {eff_tol:.3e}"
                        );
                    } else {
                        let mean_err: f32 = r.iter().zip(f.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>()
                            / r.len().max(1) as f32;
                        let mae_tol = 2e-2f32 * (1.0 + max_mag);
                        assert!(
                            mean_err < mae_tol,
                            "W28 QAT sg={has_smolgen} N={n} {name} mean_err={mean_err:.3e} >= {mae_tol:.3e}"
                        );
                    }
                };

                let tok_ref = out_ref.tokens.into_data().to_vec::<f32>().unwrap();
                let tok_f = out_f.tokens.into_data().to_vec::<f32>().unwrap();
                if !qat && !amp_bf16 && n <= 64 {
                    // Also cross-check Wave 28 directly against CpuV4Net ground truth!
                    let mut sc = crate::v4_cpu::CpuV4Scratch::for_config(&cfg, n, a, 1);
                    let u32_codes_b0: Vec<u32> = codes_d[0..n * n]
                        .iter()
                        .map(|&c| c.clamp(0, (PAIR_JOINT_COUNT_TACTICAL - 1) as i32) as u32)
                        .collect();
                    let u32_codes_b1: Vec<u32> = codes_d[n * n..2 * n * n]
                        .iter()
                        .map(|&c| c.clamp(0, (PAIR_JOINT_COUNT_TACTICAL - 1) as i32) as u32)
                        .collect();
                    let mut cpu_tok = vec![0.0f32; b * n * cfg.d_model];
                    cpu.forward_trunk(
                        &ent_d[0..n * cfg.entity_dim],
                        &mask_d[0..n],
                        &u32_codes_b0,
                        &goal_d[0..cfg.goal_dim],
                        &mut sc,
                    );
                    cpu_tok[0..n * cfg.d_model]
                        .copy_from_slice(&sc.slots[0].h[0..n * cfg.d_model]);
                    cpu.forward_trunk(
                        &ent_d[n * cfg.entity_dim..2 * n * cfg.entity_dim],
                        &mask_d[n..2 * n],
                        &u32_codes_b1,
                        &goal_d[cfg.goal_dim..2 * cfg.goal_dim],
                        &mut sc,
                    );
                    cpu_tok[n * cfg.d_model..2 * n * cfg.d_model]
                        .copy_from_slice(&sc.slots[0].h[0..n * cfg.d_model]);
                    let cpu_err = max_abs_diff(&tok_f, &cpu_tok);
                    assert!(cpu_err < 5e-3, "W28 vs CpuV4Net sg={has_smolgen} N={n} err={cpu_err:.3e}");
                }
                check_vec("tokens", false, &tok_ref, &tok_f);
                check_vec("policy_logits", false, &out_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(), &out_f.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap());
                check_vec("hl_logits", false, &out_ref.value.hl_logits.into_data().to_vec::<f32>().unwrap(), &out_f.value.hl_logits.into_data().to_vec::<f32>().unwrap());
                check_vec("grad.pair_table", true, &model.pair_table.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(), &model.pair_table.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap());
                check_vec("grad.enc_linear", true, &model.enc_linear.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(), &model.enc_linear.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap());
                for (l, layer) in model.layers.iter().enumerate() {
                    check_vec(&format!("grad.L{l}.qkv"), true, &layer.qkv.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(), &layer.qkv.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap());
                    check_vec(&format!("grad.L{l}.o_proj"), true, &layer.o_proj.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(), &layer.o_proj.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap());
                    if has_smolgen {
                        let sg = layer.smolgen_proj.as_ref().unwrap();
                        check_vec(&format!("grad.L{l}.smolgen_proj"), true, &sg.weight.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(), &sg.weight.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap());
                    }
                }
                if has_smolgen {
                    let ptd = model.pair_table_dyn.as_ref().unwrap();
                    check_vec("grad.pair_table_dyn", true, &ptd.grad(&grads_ref).unwrap().into_data().to_vec::<f32>().unwrap(), &ptd.grad(&grads_f).unwrap().into_data().to_vec::<f32>().unwrap());
                }

                // .valid() + pure Cuda<bf16> inference parity
                if !qat && !amp_bf16 && (n == 1 || n == 16 || n == 64 || n == 70) {
                    let vmodel = model.valid();
                    let make_v = || {
                        (
                            Tensor::<Cuda, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), &device),
                            Tensor::<Cuda, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), &device),
                            Tensor::<Cuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                            Some(Tensor::<Cuda, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), &device)),
                            Tensor::<Cuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), &device),
                            Tensor::<Cuda, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                            Tensor::<Cuda, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                        )
                    };
                    set_wave28_switches(false, false);
                    let (e, m, c, g, ac, ai, ti) = make_v();
                    let ov_ref = if has_smolgen && n <= 64 {
                        let (pb1, pb2) = vmodel.gather_pair_biases(c);
                        let tokens = vmodel.forward_trunk_with_pair_biases(e, m.clone(), pb1, pb2, g);
                        let value = vmodel.forward_value(&tokens);
                        let policy_q = vmodel.forward_policy_q(&tokens, &m, ac, ai, ti);
                        crate::v4_burn::V4Output { tokens, value, policy_q }
                    } else {
                        vmodel.forward(e, m, c, g, ac, ai, ti)
                    };
                    set_wave28_switches(true, true);
                    let (e, m, c, g, ac, ai, ti) = make_v();
                    let ov_f = vmodel.forward(e, m, c, g, ac, ai, ti);
                    let verr = max_abs_diff(
                        &ov_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                        &ov_f.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                    );
                    assert!(verr < 1e-3, "W28 valid sg={has_smolgen} N={n} err={verr:.3e}");

                    // Pure Cuda<bf16, i32> model
                    let bf_model = vmodel.cast_to_bf16_inference(&device);
                    let make_bf = || {
                        (
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                            Some(Tensor::<CudaBf16, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), (&device, DType::BF16))),
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                        )
                    };
                    set_wave28_switches(false, false);
                    let (e, m, c, g, ac, ai, ti) = make_bf();
                    let ob_ref = if has_smolgen && n <= 64 {
                        let (pb1, pb2) = bf_model.gather_pair_biases(c);
                        let tokens = bf_model.forward_trunk_with_pair_biases(e, m.clone(), pb1, pb2, g);
                        let value = bf_model.forward_value(&tokens);
                        let policy_q = bf_model.forward_policy_q(&tokens, &m, ac, ai, ti);
                        crate::v4_burn::V4Output { tokens, value, policy_q }
                    } else {
                        bf_model.forward(e, m, c, g, ac, ai, ti)
                    };
                    set_wave28_switches(true, true);
                    let (e, m, c, g, ac, ai, ti) = make_bf();
                    let ob_f = bf_model.forward(e, m, c, g, ac, ai, ti);
                    let berr = max_abs_diff(
                        &ob_ref.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                        &ob_f.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                    );
                    worst_pure_bf16 = worst_pure_bf16.max(berr);
                    assert!(berr < 3e-2, "W28 pure-BF16 sg={has_smolgen} N={n} err={berr:.3e}");
                }
            }
        }

        // Generic Direct domain parity (pb=13 <=32 and pb=48 >32, Static & Smolgen)
        for &(pb, has_smolgen) in &[(13usize, false), (13, true), (48, false), (48, true)] {
            let cfg = V4Config::for_domain(24, 16, 8, pb, 128, 4, 2, 256, 64).with_smolgen(has_smolgen);
            let cpu = CpuV4Net::deterministic_init(cfg, 28_700 + pb as u64 + u64::from(has_smolgen))
                .expect("generic init");
            let model = V4Model::<AdCuda>::new(cfg, &device)
                .load_weights_from_flat(cpu.weights(), &device)
                .expect("load generic");
            for &n in &[7usize, 32, 64] {
                let b = 2usize;
                let a = 6usize;
                let mut rng = SplitMix64::new(28_750 + n as u64 + pb as u64);
                let ent_d = rand_vec(b * n * cfg.entity_dim, 28_760 + n as u64, 0.8);
                let mask_d = vec![1.0f32; b * n];
                let codes_d: Vec<i32> = (0..b * n * n)
                    .map(|idx| match idx % 23 {
                        0 => -2,
                        1 => pb as i32 + 7,
                        _ => (rng.next_u64() % pb as u64) as i32,
                    })
                    .collect();
                let goal_d = rand_vec(b * cfg.goal_dim, 28_770 + n as u64, 0.8);
                let act_d = rand_vec(b * a * cfg.action_dim, 28_780 + n as u64, 0.8);
                let ai_d: Vec<i32> = (0..b * a).map(|k| (k % n) as i32).collect();
                let ti_d: Vec<i32> = (0..b * a).map(|k| ((k + 1) % n) as i32).collect();
                let mk = || {
                    (
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), &device),
                        Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdCuda, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), &device)),
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                    )
                };
                set_all_kernel_switches(true, true, true, true);
                set_wave28_switches(false, false);
                let (e, m, c, g, ac, ai, ti) = mk();
                let o_ref = if has_smolgen {
                    let (pb1, pb2) = model.gather_pair_biases(c);
                    let tokens = model.forward_trunk_with_pair_biases(e, m.clone(), pb1, pb2, g);
                    let value = model.forward_value(&tokens);
                    let policy_q = model.forward_policy_q(&tokens, &m, ac, ai, ti);
                    crate::v4_burn::V4Output { tokens, value, policy_q }
                } else {
                    model.forward(e, m, c, g, ac, ai, ti)
                };
                let g_ref = (o_ref.tokens.clone().mean() + o_ref.policy_q.policy_logits.clone().mean()).backward();
                set_wave28_switches(true, true);
                let (e, m, c, g, ac, ai, ti) = mk();
                let o_f = model.forward(e, m, c, g, ac, ai, ti);
                let g_f = (o_f.tokens.clone().mean() + o_f.policy_q.policy_logits.clone().mean()).backward();

                let o_ref_v = o_ref.tokens.into_data().to_vec::<f32>().unwrap();
                let o_f_v = o_f.tokens.into_data().to_vec::<f32>().unwrap();
                let ef = max_abs_diff(&o_ref_v, &o_f_v);
                let max_mag = o_ref_v.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let eff_tol = 1e-3f32 * (1.0 + max_mag * 0.25);
                let ep = max_abs_diff(
                    &model.pair_table.grad(&g_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    &model.pair_table.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                assert!(
                    ef < eff_tol && ep < 1e-3,
                    "W28 generic pb={pb} sg={has_smolgen} N={n} ef={ef:.2e} (tol={eff_tol:.2e} mag={max_mag:.2}) ep={ep:.2e}"
                );
            }
        }

        eprintln!(
            "[Wave28 full V4Model parity] FP32: fwd={worst_fp32_fwd:.2e} grad={worst_fp32_grad:.2e} | AMP-BF16: fwd={worst_bf16_fwd:.2e} grad={worst_bf16_grad:.2e} | pure-BF16: {worst_pure_bf16:.2e}"
        );
    }

    #[ignore = "Wave 28 full V4Model RTX 5070 Ti A/B benchmark (Wave 24/23B vs Wave 28 + optional V4FusedAdamW)"]
    #[test]
    fn wave28_full_v4_model_ab_benchmark() {
        use std::fmt::Write as _;
        use std::time::Instant;

        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let bs: usize = std::env::var("CORTEX_W28_BS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(512);
        let ba = 16usize;
        let with_optim = std::env::var("CORTEX_W28_OPTIM").as_deref() == Ok("1");
        let mode_env = std::env::var("CORTEX_W28_MODE").unwrap_or_else(|_| "ab".to_string());
        let configs: Vec<(&str, bool)> = match mode_env.as_str() {
            "w24_only" => vec![("base", false)],
            "w28_only" => vec![("w28", true)],
            _ => vec![("base", false), ("w28", true)],
        };
        let only_n: Option<usize> = std::env::var("CORTEX_W28_N").ok().and_then(|s| s.parse().ok());
        let only_tag = std::env::var("CORTEX_W28_TAG").ok();

        let vram = || -> String {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"])
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default()
        };

        for &(has_smolgen, amp_bf16) in &[(false, false), (true, false), (false, true), (true, true)] {
            let tag = format!(
                "{}_{}",
                if has_smolgen { "smolgen" } else { "static" },
                if amp_bf16 { "amp_bf16" } else { "fp32" }
            );
            if let Some(ref want) = only_tag
                && want != &tag
            {
                continue;
            }
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);

            for &bn in &[16usize, 32, 64] {
                if let Some(wn) = only_n
                    && wn != bn
                {
                    continue;
                }
                let mut rng = SplitMix64::new(28_800 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pair_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_t = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
                    &device,
                );
                let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<AdCuda, 2>::from_data(
                    TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
                    &device,
                );
                let act_t = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
                    &device,
                );
                let ai_t = Tensor::<AdCuda, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    &device,
                );
                let ti_t = Tensor::<AdCuda, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    &device,
                );
                let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                let steps = if bn >= 64 || bs >= 1024 { 10usize } else { 14usize };
                let mut per_cfg_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); configs.len()];

                let mut models: Vec<V4Model<AdCuda>> = configs
                    .iter()
                    .map(|_| V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(amp_bf16))
                    .collect();
                let mut optims: Vec<V4FusedAdamW<AdCuda>> = configs
                    .iter()
                    .map(|_| V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995))))
                    .collect();

                let mut run_one = |ci: usize, w28_on: bool| {
                    set_all_kernel_switches(true, true, true, true);
                    set_wave28_switches(w28_on, w28_on);
                    let o = models[ci].forward(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        ai_t.clone(),
                        ti_t.clone(),
                    );
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.mean()
                        + o.policy_q.sibling_q.mean();
                    let grads = l.backward();
                    if with_optim {
                        let m = models[ci].clone();
                        models[ci] = optims[ci].step(1e-3, m, grads);
                    } else {
                        let chk = (models[ci].pair_table.grad(&grads).unwrap().sum()
                            + models[ci].enc_linear.weight.grad(&grads).unwrap().sum()
                            + models[ci].layers[0].qkv.weight.grad(&grads).unwrap().sum()
                            + models[ci].layers[0].gate_up.weight.grad(&grads).unwrap().sum()
                            + models[ci].layers[0].norm1.gamma.grad(&grads).unwrap().sum()
                            + models[ci].pol_fc2.weight.grad(&grads).unwrap().sum())
                        .into_data()
                        .to_vec::<f32>()
                        .unwrap()[0];
                        assert!(chk.is_finite());
                    }
                };

                for (ci, &(_, w28_on)) in configs.iter().enumerate() {
                    for _ in 0..2 {
                        run_one(ci, w28_on);
                    }
                }
                for _round in 0..steps {
                    for (ci, &(_, w28_on)) in configs.iter().enumerate() {
                        AdCuda::sync(&device).expect("sync pre");
                        let t0 = Instant::now();
                        run_one(ci, w28_on);
                        AdCuda::sync(&device).expect("sync post");
                        per_cfg_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }

                let kind = if with_optim { "STEP+ADAMW" } else { "FWD+BWD" };
                let mut line = format!("[Wave28 {kind} B={bs} {tag:16} N={bn:2}]");
                for (ci, &(name, _)) in configs.iter().enumerate() {
                    let mut v = per_cfg_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let min_ms = v[0];
                    let med_ms = v[v.len() / 2];
                    let sps = bs as f64 / (min_ms * 1e-3);
                    let _ = write!(line, " {name}={min_ms:5.2}/{med_ms:5.2}ms ({sps:7.0} s/s)");
                }
                if configs.len() == 2 {
                    let mut v0 = per_cfg_ms[0].clone();
                    let mut v1 = per_cfg_ms[1].clone();
                    v0.sort_by(|a, b| a.total_cmp(b));
                    v1.sort_by(|a, b| a.total_cmp(b));
                    let _ = write!(
                        line,
                        " | speedup={:.2}x (med {:.2}x)",
                        v0[0] / v1[0],
                        v0[v0.len() / 2] / v1[v1.len() / 2]
                    );
                }
                let _ = write!(line, " | gpu={}", vram());
                eprintln!("{line}");
            }
        }
    }

    #[ignore = "Wave 28 pure Cuda<bf16> inference RTX 5070 Ti A/B benchmark (Wave 23B vs Wave 28)"]
    #[test]
    fn wave28_pure_bf16_infer_ab_benchmark() {
        use std::fmt::Write as _;
        use std::time::Instant;

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let bs: usize = std::env::var("CORTEX_W28_BS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(512);
        let ba = 32usize;
        let mode_env = std::env::var("CORTEX_W28_MODE").unwrap_or_else(|_| "ab".to_string());
        let configs: Vec<(&str, bool)> = match mode_env.as_str() {
            "w23b_only" => vec![("w23b", false)],
            "w28_only" => vec![("w28", true)],
            _ => vec![("w23b", false), ("w28", true)],
        };
        let only_n: Option<usize> = std::env::var("CORTEX_W28_N").ok().and_then(|s| s.parse().ok());
        let only_tag = std::env::var("CORTEX_W28_TAG").ok();

        let vram = || -> String {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"])
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_default()
        };

        for &has_smolgen in &[false, true] {
            let tag = if has_smolgen { "smolgen" } else { "static" };
            if let Some(ref want) = only_tag
                && want != tag
            {
                continue;
            }
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let model = V4Model::<CudaBf16>::new(cfg, &device);

            for &bn in &[16usize, 32, 64] {
                if let Some(wn) = only_n
                    && wn != bn
                {
                    continue;
                }
                let mut rng = SplitMix64::new(28_990 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pair_t = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_t = Tensor::<CudaBf16, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]),
                    (&device, DType::BF16),
                );
                let mask_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let goal_t = Tensor::<CudaBf16, 2>::from_data(
                    TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]),
                    (&device, DType::BF16),
                );
                let act_t = Tensor::<CudaBf16, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]),
                    (&device, DType::BF16),
                );
                let ai_t = Tensor::<CudaBf16, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    &device,
                );
                let ti_t = Tensor::<CudaBf16, 2, Int>::from_data(
                    TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]),
                    &device,
                );

                let steps = 14usize;
                let mut per_cfg_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); configs.len()];

                let run_one = |w28_on: bool| {
                    set_all_kernel_switches(true, true, true, true);
                    set_wave28_switches(w28_on, w28_on);
                    let o = model.forward(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        ai_t.clone(),
                        ti_t.clone(),
                    );
                    let chk = (o.value.hl_logits.sum() + o.policy_q.policy_logits.sum())
                        .into_data()
                        .convert::<f32>()
                        .to_vec::<f32>()
                        .unwrap()[0];
                    assert!(chk.is_finite());
                };

                for &(_, w28_on) in &configs {
                    for _ in 0..3 {
                        run_one(w28_on);
                    }
                }
                for _round in 0..steps {
                    for (ci, &(_, w28_on)) in configs.iter().enumerate() {
                        CudaBf16::sync(&device).expect("sync pre");
                        let t0 = Instant::now();
                        run_one(w28_on);
                        CudaBf16::sync(&device).expect("sync post");
                        per_cfg_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }

                let mut line = format!("[Wave28 PureBF16 B={bs} {tag:8} N={bn:2}]");
                for (ci, &(name, _)) in configs.iter().enumerate() {
                    let mut v = per_cfg_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let min_ms = v[0];
                    let med_ms = v[v.len() / 2];
                    let sps = bs as f64 / (min_ms * 1e-3);
                    let _ = write!(line, " {name}={min_ms:5.2}/{med_ms:5.2}ms ({sps:7.0} s/s)");
                }
                if configs.len() == 2 {
                    let mut v0 = per_cfg_ms[0].clone();
                    let mut v1 = per_cfg_ms[1].clone();
                    v0.sort_by(|a, b| a.total_cmp(b));
                    v1.sort_by(|a, b| a.total_cmp(b));
                    let _ = write!(
                        line,
                        " | speedup={:.2}x (med {:.2}x)",
                        v0[0] / v1[0],
                        v0[v0.len() / 2] / v1[v1.len() / 2]
                    );
                }
                let _ = write!(line, " | gpu={}", vram());
                eprintln!("{line}");
            }
        }
    }

    #[test]
    fn wave31b_isolated_fp64_and_fd_parity() {
        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();

        // 1. Dual-dtype {F32, BF16} SwiGLU parity (AdCuda FP32 & AMP-BF16, Cuda, CudaBf16) vs FP64
        let mut max_swiglu_f32_fwd = 0.0f32;
        let mut max_swiglu_f32_grad = 0.0f32;
        let mut max_swiglu_bf16_fwd = 0.0f32;
        let mut max_swiglu_bf16_grad = 0.0f32;
        let mut max_swiglu_pure_bf16 = 0.0f32;

        for &(b, n, d_ff) in &[(1usize, 1usize, 17usize), (2, 7, 128), (4, 16, 512)] {
            let mut g_d = rand_vec(b * n * d_ff, 31_100 + (b * n + d_ff) as u64, 4.0);
            if g_d.len() >= 4 {
                g_d[0] = -40.0;
                g_d[1] = 40.0;
                g_d[2] = 0.0;
            }
            let u_d = rand_vec(b * n * d_ff, 31_200 + (b * n + d_ff) as u64, 2.0);
            let dy_d = rand_vec(b * n * d_ff, 31_300 + (b * n + d_ff) as u64, 1.0);

            // Exact FP64 oracle
            let mut y64 = vec![0.0f32; g_d.len()];
            let mut dg64 = vec![0.0f32; g_d.len()];
            let mut du64 = vec![0.0f32; g_d.len()];
            for i in 0..g_d.len() {
                let g = g_d[i] as f64;
                let u = u_d[i] as f64;
                let d = dy_d[i] as f64;
                let s = 1.0 / (1.0 + (-g).exp());
                y64[i] = (g * s * u) as f32;
                dg64[i] = (d * u * s * (1.0 + g * (1.0 - s))) as f32;
                du64[i] = (d * g * s) as f32;
            }

            // F32 AdCuda
            let g_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(g_d.clone(), [b, n, d_ff]), &device).require_grad();
            let u_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(u_d.clone(), [b, n, d_ff]), &device).require_grad();
            let w_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, n, d_ff]), &device);
            let y_f = try_fused_swiglu(g_f.clone(), u_f.clone()).unwrap();
            let gr_f = (y_f.clone() * w_f).sum().backward();
            let e_y = max_abs_diff(&y64, &y_f.into_data().to_vec::<f32>().unwrap());
            let e_dg = max_abs_diff(&dg64, &g_f.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap());
            let e_du = max_abs_diff(&du64, &u_f.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap());
            max_swiglu_f32_fwd = max_swiglu_f32_fwd.max(e_y);
            max_swiglu_f32_grad = max_swiglu_f32_grad.max(e_dg).max(e_du);
            assert!(e_y < 1e-4 && e_dg < 1e-4 && e_du < 1e-4, "W31B swiglu F32 ({b},{n},{d_ff}): y={e_y} dg={e_dg} du={e_du}");

            // BF16 AdCuda (AMP-BF16: bf16 inputs -> bf16 output -> bf16 grads)
            let g_bf = Tensor::<AdCuda, 3>::from_data(TensorData::new(g_d.clone(), [b, n, d_ff]), (&device, DType::BF16)).require_grad();
            let u_bf = Tensor::<AdCuda, 3>::from_data(TensorData::new(u_d.clone(), [b, n, d_ff]), (&device, DType::BF16)).require_grad();
            let w_bf = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, n, d_ff]), (&device, DType::BF16));
            let y_bf = try_fused_swiglu(g_bf.clone(), u_bf.clone()).unwrap();
            assert_eq!(y_bf.dtype(), DType::BF16);
            let gr_bf = (y_bf.clone() * w_bf).sum().backward();
            let y_bf_v = y_bf.into_data().convert::<f32>().to_vec::<f32>().unwrap();
            let dg_bf_v = g_bf.grad(&gr_bf).unwrap().into_data().convert::<f32>().to_vec::<f32>().unwrap();
            let du_bf_v = u_bf.grad(&gr_bf).unwrap().into_data().convert::<f32>().to_vec::<f32>().unwrap();
            // Compare against FP64 evaluated on the BF16-rounded inputs!
            let g_q: Vec<f64> = g_d.iter().map(|&v| bf16::from_f32(v).to_f32() as f64).collect();
            let u_q: Vec<f64> = u_d.iter().map(|&v| bf16::from_f32(v).to_f32() as f64).collect();
            let d_q: Vec<f64> = dy_d.iter().map(|&v| bf16::from_f32(v).to_f32() as f64).collect();
            let mut y64_q = vec![0.0f32; g_q.len()];
            let mut dg64_q = vec![0.0f32; g_q.len()];
            let mut du64_q = vec![0.0f32; g_q.len()];
            for i in 0..g_q.len() {
                let s = 1.0 / (1.0 + (-g_q[i]).exp());
                y64_q[i] = bf16::from_f32((g_q[i] * s * u_q[i]) as f32).to_f32();
                dg64_q[i] = bf16::from_f32((d_q[i] * u_q[i] * s * (1.0 + g_q[i] * (1.0 - s))) as f32).to_f32();
                du64_q[i] = bf16::from_f32((d_q[i] * g_q[i] * s) as f32).to_f32();
            }
            let e_y_bf = max_abs_diff(&y64_q, &y_bf_v);
            let e_dg_bf = max_abs_diff(&dg64_q, &dg_bf_v);
            let e_du_bf = max_abs_diff(&du64_q, &du_bf_v);
            max_swiglu_bf16_fwd = max_swiglu_bf16_fwd.max(e_y_bf);
            max_swiglu_bf16_grad = max_swiglu_bf16_grad.max(e_dg_bf).max(e_du_bf);
            // 1 ULP of BF16 at magnitude ~40 is ~0.25; relative tolerance 1.5e-2
            for i in 0..y64_q.len() {
                let tol_y = 2e-2 * (1.0 + y64_q[i].abs());
                let tol_g = 2e-2 * (1.0 + dg64_q[i].abs());
                let tol_u = 2e-2 * (1.0 + du64_q[i].abs());
                assert!((y64_q[i] - y_bf_v[i]).abs() <= tol_y, "W31B swiglu BF16 y i={i}: {} vs {}", y64_q[i], y_bf_v[i]);
                assert!((dg64_q[i] - dg_bf_v[i]).abs() <= tol_g, "W31B swiglu BF16 dg i={i}: {} vs {}", dg64_q[i], dg_bf_v[i]);
                assert!((du64_q[i] - du_bf_v[i]).abs() <= tol_u, "W31B swiglu BF16 du i={i}: {} vs {}", du64_q[i], du_bf_v[i]);
            }

            // Pure Cuda<bf16, i32>
            let g_pb = Tensor::<CudaBf16, 3>::from_data(TensorData::new(g_d, [b, n, d_ff]), (&device, DType::BF16));
            let u_pb = Tensor::<CudaBf16, 3>::from_data(TensorData::new(u_d, [b, n, d_ff]), (&device, DType::BF16));
            let y_pb = try_fused_swiglu(g_pb, u_pb).unwrap();
            assert_eq!(y_pb.dtype(), DType::BF16);
            let e_pb = max_abs_diff(&y_bf_v, &y_pb.into_data().convert::<f32>().to_vec::<f32>().unwrap());
            max_swiglu_pure_bf16 = max_swiglu_pure_bf16.max(e_pb);
            assert!(e_pb == 0.0, "W31B swiglu pure-BF16 != AMP-BF16: {e_pb}");
        }

        // 2. Fused MoE Weighted-SwiGLU parity vs FP64 + central FD (F32 & BF16, prepend_one true/false, sparse zero weights)
        let mut max_moe_f32_fwd = 0.0f32;
        let mut max_moe_f32_dw = 0.0f32;
        let mut max_moe_fd = 0.0f32;
        for &(t, k, e_ff, prepend_one, is_bf16) in &[
            (5usize, 4usize, 37usize, true, false),
            (17, 8, 128, true, false),
            (17, 8, 128, true, true),
            (9, 8, 64, false, false),
            (9, 8, 64, false, true),
            (4, 4, 256, true, true),
        ] {
            let e_count = if prepend_one { k + 1 } else { k };
            let g_d = rand_vec(t * e_count * e_ff, 31_400 + (t + e_ff) as u64, 2.5);
            let u_d = rand_vec(t * e_count * e_ff, 31_450 + (t + e_ff) as u64, 1.5);
            let dy_d = rand_vec(t * e_count * e_ff, 31_500 + (t + e_ff) as u64, 1.0);
            let mut w_d = vec![0.0f32; t * k];
            let mut rng = SplitMix64::new(31_550 + t as u64 + k as u64);
            for ti in 0..t {
                // Sparse top-2 weights (75% zero!)
                let a = (rng.next_u64() as usize) % k;
                let b = (a + 1) % k;
                w_d[ti * k + a] = 0.65;
                w_d[ti * k + b] = 0.35;
            }

            let dt = if is_bf16 { DType::BF16 } else { DType::F32 };
            let g_q: Vec<f64> = g_d.iter().map(|&v| if is_bf16 { bf16::from_f32(v).to_f32() as f64 } else { v as f64 }).collect();
            let u_q: Vec<f64> = u_d.iter().map(|&v| if is_bf16 { bf16::from_f32(v).to_f32() as f64 } else { v as f64 }).collect();
            let dy_q: Vec<f64> = dy_d.iter().map(|&v| if is_bf16 { bf16::from_f32(v).to_f32() as f64 } else { v as f64 }).collect();

            let mut y64 = vec![0.0f32; g_d.len()];
            let mut dg64 = vec![0.0f32; g_d.len()];
            let mut du64 = vec![0.0f32; g_d.len()];
            let mut dw64 = vec![0.0f32; t * k];
            for ti in 0..t {
                for ei in 0..e_count {
                    let is_sh = prepend_one && ei == 0;
                    let w = if is_sh { 1.0f64 } else { w_d[ti * k + ei - usize::from(prepend_one)] as f64 };
                    let mut dw_acc = 0.0f64;
                    for ci in 0..e_ff {
                        let idx = (ti * e_count + ei) * e_ff + ci;
                        let g = g_q[idx];
                        let u = u_q[idx];
                        let d = dy_q[idx];
                        let s = 1.0 / (1.0 + (-g).exp());
                        let sw = g * s * u;
                        y64[idx] = (sw * w) as f32;
                        dg64[idx] = (d * w * u * s * (1.0 + g * (1.0 - s))) as f32;
                        du64[idx] = (d * w * g * s) as f32;
                        dw_acc += d * sw;
                    }
                    if !is_sh {
                        dw64[ti * k + ei - usize::from(prepend_one)] = dw_acc as f32;
                    }
                }
            }

            let gt = Tensor::<AdCuda, 3>::from_data(TensorData::new(g_d.clone(), [t, e_count, e_ff]), (&device, dt)).require_grad();
            let ut = Tensor::<AdCuda, 3>::from_data(TensorData::new(u_d.clone(), [t, e_count, e_ff]), (&device, dt)).require_grad();
            let wt = Tensor::<AdCuda, 2>::from_data(TensorData::new(w_d.clone(), [t, k]), (&device, DType::F32)).require_grad();
            let dyt = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [t, e_count, e_ff]), (&device, dt));
            let y_out = try_fused_moe_weighted_swiglu(gt.clone(), ut.clone(), wt.clone(), prepend_one).unwrap();
            assert_eq!(y_out.dtype(), dt);
            let grads = (y_out.clone() * dyt).sum().backward();

            let y_v = y_out.into_data().convert::<f32>().to_vec::<f32>().unwrap();
            let dg_v = gt.grad(&grads).unwrap().into_data().convert::<f32>().to_vec::<f32>().unwrap();
            let du_v = ut.grad(&grads).unwrap().into_data().convert::<f32>().to_vec::<f32>().unwrap();
            let dw_t = wt.grad(&grads).unwrap();
            assert_eq!(dw_t.dtype(), DType::F32, "MoE weighted SwiGLU d_w must be F32");
            let dw_v = dw_t.into_data().to_vec::<f32>().unwrap();

            let e_dw = max_abs_diff(&dw64, &dw_v);
            if !is_bf16 {
                let e_y = max_abs_diff(&y64, &y_v);
                let e_dg = max_abs_diff(&dg64, &dg_v);
                let e_du = max_abs_diff(&du64, &du_v);
                max_moe_f32_fwd = max_moe_f32_fwd.max(e_y);
                max_moe_f32_dw = max_moe_f32_dw.max(e_dw);
                assert!(e_y < 1e-4 && e_dg < 1e-4 && e_du < 1e-4 && e_dw < 5e-4, "W31B MoE WSwiGLU F32 ({t},{k},{e_ff}): y={e_y} dg={e_dg} du={e_du} dw={e_dw}");
            } else {
                for i in 0..y64.len() {
                    let ty = 2e-2 * (1.0 + y64[i].abs());
                    let tg = 2e-2 * (1.0 + dg64[i].abs());
                    let tu = 2e-2 * (1.0 + du64[i].abs());
                    assert!((y64[i] - y_v[i]).abs() <= ty, "W31B MoE WSwiGLU BF16 y i={i}");
                    assert!((dg64[i] - dg_v[i]).abs() <= tg, "W31B MoE WSwiGLU BF16 dg i={i}");
                    assert!((du64[i] - du_v[i]).abs() <= tu, "W31B MoE WSwiGLU BF16 du i={i}");
                }
                // d_w is accumulated in exact FP32!
                assert!(e_dw < 2e-3, "W31B MoE WSwiGLU BF16 d_w err={e_dw}");

                // Also test pure CudaBf16 forward with F32 weights
                let g_pb = Tensor::<CudaBf16, 3>::from_data(TensorData::new(g_d.clone(), [t, e_count, e_ff]), (&device, DType::BF16));
                let u_pb = Tensor::<CudaBf16, 3>::from_data(TensorData::new(u_d.clone(), [t, e_count, e_ff]), (&device, DType::BF16));
                let w_pb = Tensor::<CudaBf16, 2>::from_data(TensorData::new(w_d.clone(), [t, k]), (&device, DType::F32));
                let y_pb = try_fused_moe_weighted_swiglu(g_pb, u_pb, w_pb, prepend_one).unwrap();
                assert_eq!(y_pb.dtype(), DType::BF16);
                let e_pb = max_abs_diff(&y_v, &y_pb.into_data().convert::<f32>().to_vec::<f32>().unwrap());
                assert!(e_pb == 0.0, "W31B MoE WSwiGLU pure-BF16 != AMP-BF16: {e_pb}");
            }

            // Central FD on F32 case
            if !is_bf16 && t == 5 {
                let eps = 2e-3f32;
                let eval_l = |gv: &[f32], uv: &[f32], wv: &[f32]| -> f64 {
                    let g0 = Tensor::<Cuda, 3>::from_data(TensorData::new(gv.to_vec(), [t, e_count, e_ff]), &device);
                    let u0 = Tensor::<Cuda, 3>::from_data(TensorData::new(uv.to_vec(), [t, e_count, e_ff]), &device);
                    let w0 = Tensor::<Cuda, 2>::from_data(TensorData::new(wv.to_vec(), [t, k]), &device);
                    let y0 = try_fused_moe_weighted_swiglu(g0, u0, w0, prepend_one).unwrap().into_data().to_vec::<f32>().unwrap();
                    y0.iter().zip(dy_d.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
                };
                for &idx in &[0usize, 1, 7, t * k - 1] {
                    let (mut wp, mut wm) = (w_d.clone(), w_d.clone());
                    wp[idx] += eps;
                    wm[idx] -= eps;
                    let fd = ((eval_l(&g_d, &u_d, &wp) - eval_l(&g_d, &u_d, &wm)) / (2.0 * eps as f64)) as f32;
                    let err = (dw_v[idx] - fd).abs();
                    max_moe_fd = max_moe_fd.max(err);
                    assert!(err < 1e-3, "W31B MoE WSwiGLU FD d_w idx={idx}: {} vs {}", dw_v[idx], fd);
                }
            }
        }

        // 3. Fused [ResidualAdd] + RMSNorm + [FiLM] + [Cast->BF16/F32] parity vs FP64 + FD
        //    Tests BOTH outputs (x_sum and y) receiving independent downstream gradients!
        let mut max_norm_f32_fwd = 0.0f32;
        let mut max_norm_f32_grad = 0.0f32;
        let mut max_norm_bf16_fwd = 0.0f32;
        let mut max_norm_fd = 0.0f32;

        for &(b, n, d, has_res, res_bf16, has_film, out_bf16) in &[
            (1usize, 1usize, 32usize, true, false, true, false),
            (2, 7, 70, true, false, true, false),
            (2, 7, 70, true, true, true, true),
            (4, 16, 128, true, true, true, true),
            (4, 16, 192, true, false, true, false),
            (4, 16, 192, true, true, true, true),
            (4, 16, 192, true, true, false, false),
            (4, 16, 192, false, false, true, true),
            (2, 32, 256, true, true, true, true),
            (3, 64, 192, true, true, true, true),
        ] {
            let x_d = rand_vec(b * n * d, 31_600 + (b + n + d) as u64, 1.5);
            let r_d = rand_vec(b * n * d, 31_650 + (b + n + d) as u64, 1.0);
            let g_d = rand_vec(d, 31_700 + d as u64, 1.2);
            let f_d = rand_vec(b * 2 * d, 31_750 + (b + d) as u64, 0.5);
            let dy_d = rand_vec(b * n * d, 31_800 + (b + n + d) as u64, 0.8);
            let dxs_d = rand_vec(b * n * d, 31_850 + (b + n + d) as u64, 0.6);

            let r_dt = if res_bf16 { DType::BF16 } else { DType::F32 };
            let y_dt = if out_bf16 { DType::BF16 } else { DType::F32 };
            let r_q: Vec<f64> = r_d.iter().map(|&v| if res_bf16 { bf16::from_f32(v).to_f32() as f64 } else { v as f64 }).collect();
            let dy_q: Vec<f64> = dy_d.iter().map(|&v| if out_bf16 { bf16::from_f32(v).to_f32() as f64 } else { v as f64 }).collect();

            // Exact FP64 oracle
            let mut xs64 = vec![0.0f32; b * n * d];
            let mut y64 = vec![0.0f32; b * n * d];
            let mut dx64 = vec![0.0f32; b * n * d];
            let mut dg64 = vec![0.0f32; d];
            let mut df64 = vec![0.0f32; b * 2 * d];
            for bi in 0..b {
                for ni in 0..n {
                    let base = (bi * n + ni) * d;
                    let mut sq = 0.0f64;
                    let mut sv = vec![0.0f64; d];
                    for ci in 0..d {
                        let s = (x_d[base + ci] as f64) + if has_res { r_q[base + ci] } else { 0.0 };
                        sv[ci] = s;
                        xs64[base + ci] = s as f32;
                        sq += s * s;
                    }
                    let inv_r = 1.0 / (sq / d as f64 + RMS_NORM_EPS as f64).sqrt();
                    let mut dot = 0.0f64;
                    for ci in 0..d {
                        let fg = if has_film { f_d[bi * 2 * d + ci] as f64 } else { 0.0 };
                        let fb = if has_film { f_d[bi * 2 * d + d + ci] as f64 } else { 0.0 };
                        let gv = g_d[ci] as f64;
                        let h = sv[ci] * inv_r * gv;
                        y64[base + ci] = ((1.0 + fg) * h + fb) as f32;
                        let dyv = dy_q[base + ci];
                        let dh = dyv * (1.0 + fg);
                        dot += dh * gv * sv[ci];
                        dg64[ci] += (dh * sv[ci] * inv_r) as f32;
                        if has_film {
                            df64[bi * 2 * d + ci] += (dyv * h) as f32;
                            df64[bi * 2 * d + d + ci] += dyv as f32;
                        }
                    }
                    let coeff = inv_r * inv_r / d as f64 * dot;
                    for ci in 0..d {
                        let fg = if has_film { f_d[bi * 2 * d + ci] as f64 } else { 0.0 };
                        let gv = g_d[ci] as f64;
                        let dh = dy_q[base + ci] * (1.0 + fg);
                        let ds_norm = inv_r * (dh * gv - sv[ci] * coeff);
                        let ds_tot = ds_norm + if has_res { dxs_d[base + ci] as f64 } else { 0.0 };
                        dx64[base + ci] = ds_tot as f32;
                    }
                }
            }

            let xt = Tensor::<AdCuda, 3>::from_data(TensorData::new(x_d.clone(), [b, n, d]), &device).require_grad();
            let gt = Tensor::<AdCuda, 1>::from_data(TensorData::new(g_d.clone(), [d]), &device).require_grad();
            let ft = has_film.then(|| Tensor::<AdCuda, 2>::from_data(TensorData::new(f_d.clone(), [b, 2 * d]), &device).require_grad());
            let dyt = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, n, d]), (&device, y_dt));

            if has_res {
                let rt = Tensor::<AdCuda, 3>::from_data(TensorData::new(r_d.clone(), [b, n, d]), (&device, r_dt)).require_grad();
                let dxst = Tensor::<AdCuda, 3>::from_data(TensorData::new(dxs_d.clone(), [b, n, d]), &device);
                let (xs_out, y_out) = try_fused_res_rmsnorm_film(xt.clone(), rt.clone(), gt.clone(), RMS_NORM_EPS, ft.clone(), out_bf16).unwrap();
                assert_eq!(xs_out.dtype(), DType::F32);
                assert_eq!(y_out.dtype(), y_dt);
                let loss = (y_out.clone() * dyt).sum().cast(burn_core::tensor::FloatDType::F32) + (xs_out.clone() * dxst).sum();
                let grads = loss.backward();

                let xs_v = xs_out.into_data().to_vec::<f32>().unwrap();
                let y_v = y_out.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                let dx_v = xt.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();
                let dr_t = rt.grad(&grads).unwrap();
                assert_eq!(dr_t.dtype(), r_dt);
                let dr_v = dr_t.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                let dg_v = gt.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();

                let e_xs = max_abs_diff(&xs64, &xs_v);
                assert!(e_xs < 1e-5, "W31B res_norm x_sum err={e_xs}");
                let e_dx = max_abs_diff(&dx64, &dx_v);
                let e_dg = max_abs_diff(&dg64, &dg_v);
                assert!(e_dx < 5e-4, "W31B res_norm dx err={e_dx} (b={b},n={n},d={d})");
                assert!(e_dg < 5e-3, "W31B res_norm dg err={e_dg} (b={b},n={n},d={d})");
                if !out_bf16 {
                    let e_y = max_abs_diff(&y64, &y_v);
                    max_norm_f32_fwd = max_norm_f32_fwd.max(e_y);
                    max_norm_f32_grad = max_norm_f32_grad.max(e_dx).max(e_dg);
                    assert!(e_y < 1e-4, "W31B res_norm F32 y err={e_y}");
                } else {
                    let e_y = max_abs_diff(&y64, &y_v);
                    max_norm_bf16_fwd = max_norm_bf16_fwd.max(e_y);
                    for i in 0..y64.len() {
                        assert!((y64[i] - y_v[i]).abs() <= 2e-2 * (1.0 + y64[i].abs()), "W31B res_norm BF16 y i={i}: {} vs {}", y64[i], y_v[i]);
                    }
                }
                if !res_bf16 {
                    assert!(max_abs_diff(&dx64, &dr_v) < 5e-4);
                } else {
                    for i in 0..dx64.len() {
                        assert!((dx64[i] - dr_v[i]).abs() <= 2e-2 * (1.0 + dx64[i].abs()), "W31B res_norm BF16 dr i={i}");
                    }
                }
                if let Some(ref f_t) = ft {
                    let df_v = f_t.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();
                    let e_df = max_abs_diff(&df64, &df_v);
                    assert!(e_df < 2e-3, "W31B res_norm dfilm err={e_df}");
                }

                // Pure Cuda<bf16, i32> forward parity
                if res_bf16 && out_bf16 {
                    let x_pb = Tensor::<CudaBf16, 3>::from_data(TensorData::new(x_d.clone(), [b, n, d]), (&device, DType::BF16));
                    let r_pb = Tensor::<CudaBf16, 3>::from_data(TensorData::new(r_d.clone(), [b, n, d]), (&device, DType::BF16));
                    let g_pb = Tensor::<CudaBf16, 1>::from_data(TensorData::new(g_d.clone(), [d]), (&device, DType::BF16));
                    let f_pb = has_film.then(|| Tensor::<CudaBf16, 2>::from_data(TensorData::new(f_d.clone(), [b, 2 * d]), (&device, DType::BF16)));
                    let (xs_pb, y_pb) = try_fused_res_rmsnorm_film(x_pb, r_pb, g_pb, RMS_NORM_EPS, f_pb, true).unwrap();
                    assert_eq!(xs_pb.dtype(), DType::BF16);
                    assert_eq!(y_pb.dtype(), DType::BF16);
                    let y_pb_v = y_pb.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let e_pb = max_abs_diff(&y64, &y_pb_v);
                    assert!(e_pb < 1.5e-1, "W31B pure-BF16 res_norm err={e_pb}");
                }
            } else {
                let y_out = try_fused_rmsnorm_film(xt.clone(), gt.clone(), RMS_NORM_EPS, ft.clone(), out_bf16).unwrap();
                assert_eq!(y_out.dtype(), y_dt);
                let grads = (y_out.clone() * dyt).sum().backward();
                let dx_v = xt.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();
                let dg_v = gt.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();
                assert!(max_abs_diff(&dx64, &dx_v) < 5e-4);
                assert!(max_abs_diff(&dg64, &dg_v) < 5e-3);
                if let Some(ref f_t) = ft {
                    let df_v = f_t.grad(&grads).unwrap().into_data().to_vec::<f32>().unwrap();
                    assert!(max_abs_diff(&df64, &df_v) < 2e-3);
                }
            }

            // Central FD on (2, 7, 70, res=true, film=true, F32)
            if b == 2 && n == 7 && d == 70 && !res_bf16 && !out_bf16 {
                let eps = 2e-3f32;
                let eval_l = |xv: &[f32], rv: &[f32], gv: &[f32], fv: &[f32]| -> f64 {
                    let x0 = Tensor::<Cuda, 3>::from_data(TensorData::new(xv.to_vec(), [b, n, d]), &device);
                    let r0 = Tensor::<Cuda, 3>::from_data(TensorData::new(rv.to_vec(), [b, n, d]), &device);
                    let g0 = Tensor::<Cuda, 1>::from_data(TensorData::new(gv.to_vec(), [d]), &device);
                    let f0 = Tensor::<Cuda, 2>::from_data(TensorData::new(fv.to_vec(), [b, 2 * d]), &device);
                    let (xs0, y0) = try_fused_res_rmsnorm_film(x0, r0, g0, RMS_NORM_EPS, Some(f0), false).unwrap();
                    let xsv = xs0.into_data().to_vec::<f32>().unwrap();
                    let yv = y0.into_data().to_vec::<f32>().unwrap();
                    let ly: f64 = yv.iter().zip(dy_d.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                    let lx: f64 = xsv.iter().zip(dxs_d.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                    ly + lx
                };
                for &idx in &[0usize, 33, 69, b * n * d - 1] {
                    let (mut xp, mut xm) = (x_d.clone(), x_d.clone());
                    xp[idx] += eps;
                    xm[idx] -= eps;
                    let fd = ((eval_l(&xp, &r_d, &g_d, &f_d) - eval_l(&xm, &r_d, &g_d, &f_d)) / (2.0 * eps as f64)) as f32;
                    let err = (dx64[idx] - fd).abs();
                    max_norm_fd = max_norm_fd.max(err);
                    assert!(err < 1e-3, "W31B res_norm FD dx idx={idx}: {} vs {}", dx64[idx], fd);
                }
                for &idx in &[0usize, 31, 69] {
                    let (mut gp, mut gm) = (g_d.clone(), g_d.clone());
                    gp[idx] += eps;
                    gm[idx] -= eps;
                    let fd = ((eval_l(&x_d, &r_d, &gp, &f_d) - eval_l(&x_d, &r_d, &gm, &f_d)) / (2.0 * eps as f64)) as f32;
                    let err = (dg64[idx] - fd).abs();
                    max_norm_fd = max_norm_fd.max(err);
                    assert!(err < 1e-3, "W31B res_norm FD dg idx={idx}: {} vs {}", dg64[idx], fd);
                }
                for &idx in &[0usize, 69, 70, 139, b * 2 * d - 1] {
                    let (mut fp, mut fm) = (f_d.clone(), f_d.clone());
                    fp[idx] += eps;
                    fm[idx] -= eps;
                    let fd = ((eval_l(&x_d, &r_d, &g_d, &fp) - eval_l(&x_d, &r_d, &g_d, &fm)) / (2.0 * eps as f64)) as f32;
                    let err = (df64[idx] - fd).abs();
                    max_norm_fd = max_norm_fd.max(err);
                    assert!(err < 1e-3, "W31B res_norm FD df idx={idx}: {} vs {}", df64[idx], fd);
                }
            }
        }

        // 4. Fused try_fused_res_rmsnorm_only (final_norm) parity in AdCuda, Cuda, CudaBf16
        {
            let (b, n, d) = (3usize, 16usize, 192usize);
            let x_d = rand_vec(b * n * d, 31_900, 1.2);
            let r_d = rand_vec(b * n * d, 31_901, 0.8);
            let g_d = rand_vec(d, 31_902, 1.1);
            let dy_d = rand_vec(b * n * d, 31_903, 0.9);
            let xt = Tensor::<AdCuda, 3>::from_data(TensorData::new(x_d.clone(), [b, n, d]), &device).require_grad();
            let rt = Tensor::<AdCuda, 3>::from_data(TensorData::new(r_d.clone(), [b, n, d]), (&device, DType::BF16)).require_grad();
            let gt = Tensor::<AdCuda, 1>::from_data(TensorData::new(g_d.clone(), [d]), &device).require_grad();
            let dyt = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, n, d]), &device);
            let y_only = try_fused_res_rmsnorm_only(xt.clone(), rt.clone(), gt.clone(), RMS_NORM_EPS).unwrap();
            let g_only = (y_only.clone() * dyt.clone()).sum().backward();

            let x2 = Tensor::<AdCuda, 3>::from_data(TensorData::new(x_d.clone(), [b, n, d]), &device).require_grad();
            let r2 = Tensor::<AdCuda, 3>::from_data(TensorData::new(r_d.clone(), [b, n, d]), (&device, DType::BF16)).require_grad();
            let g2 = Tensor::<AdCuda, 1>::from_data(TensorData::new(g_d.clone(), [d]), &device).require_grad();
            let (_, y_pair) = try_fused_res_rmsnorm_film(x2.clone(), r2.clone(), g2.clone(), RMS_NORM_EPS, None, false).unwrap();
            let g_pair = (y_pair.clone() * dyt).sum().backward();
            assert_eq!(max_abs_diff(&y_only.into_data().to_vec::<f32>().unwrap(), &y_pair.into_data().to_vec::<f32>().unwrap()), 0.0);
            assert_eq!(max_abs_diff(&xt.grad(&g_only).unwrap().into_data().to_vec::<f32>().unwrap(), &x2.grad(&g_pair).unwrap().into_data().to_vec::<f32>().unwrap()), 0.0);
            assert_eq!(max_abs_diff(&gt.grad(&g_only).unwrap().into_data().to_vec::<f32>().unwrap(), &g2.grad(&g_pair).unwrap().into_data().to_vec::<f32>().unwrap()), 0.0);

            // Pure CudaBf16 inference
            let x_pb = Tensor::<CudaBf16, 3>::from_data(TensorData::new(x_d, [b, n, d]), (&device, DType::BF16));
            let r_pb = Tensor::<CudaBf16, 3>::from_data(TensorData::new(r_d, [b, n, d]), (&device, DType::BF16));
            let g_pb = Tensor::<CudaBf16, 1>::from_data(TensorData::new(g_d, [d]), (&device, DType::BF16));
            let y_pb = try_fused_res_rmsnorm_only(x_pb, r_pb, g_pb, RMS_NORM_EPS).unwrap();
            assert_eq!(y_pb.dtype(), DType::BF16);
        }

        eprintln!(
            "[Wave31B isolated parity] SwiGLU F32(fwd={max_swiglu_f32_fwd:.2e} grad={max_swiglu_f32_grad:.2e}) BF16(fwd={max_swiglu_bf16_fwd:.2e} grad={max_swiglu_bf16_grad:.2e} pure={max_swiglu_pure_bf16:.2e}) | MoE-WSwiGLU F32(fwd={max_moe_f32_fwd:.2e} dw={max_moe_f32_dw:.2e} fd={max_moe_fd:.2e}) | ResRMSNormFiLM F32(fwd={max_norm_f32_fwd:.2e} grad={max_norm_f32_grad:.2e}) BF16(fwd={max_norm_bf16_fwd:.2e}) fd={max_norm_fd:.2e}"
        );
    }

    #[test]
    fn wave31b_full_v4_model_parity() {
        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();

        for &(has_smolgen, amp_bf16, ns) in &[
            (false, false, &[1usize, 16, 32, 64, 70][..]),
            (true, false, &[1, 16, 32, 64, 70]),
            (false, true, &[1, 16, 32, 64, 70]),
            (true, true, &[1, 16, 32, 64, 70]),
        ] {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let mut cpu = CpuV4Net::deterministic_init(cfg, 31_800 + u64::from(has_smolgen) * 19)
                .expect("init cpu");
            // Populate non-zero film_proj and smolgen_proj so FiLM & Smolgen grads are non-trivial!
            let mut flat = cpu.weights().to_vec();
            let layout = cfg.layout();
            let mut wrng = SplitMix64::new(31_809);
            if let Some(fp) = layout.film_proj {
                for v in &mut flat[fp.w_off..fp.w_off + fp.d_in * fp.d_out] {
                    *v = (wrng.next_f32() * 2.0 - 1.0) * 0.05;
                }
            }
            if let Some(ptd) = layout.pair_table_dyn {
                for v in &mut flat[ptd.off..ptd.off + ptd.len] {
                    *v = (wrng.next_f32() * 2.0 - 1.0) * 0.2;
                }
            }
            for sg in &layout.smolgen_projs {
                for v in &mut flat[sg.w_off..sg.w_off + sg.d_in * sg.d_out] {
                    *v = (wrng.next_f32() * 2.0 - 1.0) * 0.1;
                }
            }
            cpu = CpuV4Net::from_weights(cfg, flat).expect("load active weights");

            let model = V4Model::<AdCuda>::new(cfg, &device)
                .load_weights_from_flat(cpu.weights(), &device)
                .expect("load weights")
                .with_amp_bf16(amp_bf16);

            for &n in ns {
                let b = 2usize;
                let a = 8usize;
                let mut rng = SplitMix64::new(31_820 + n as u64 + u64::from(has_smolgen) * 100);
                let ent_d = rand_vec(b * n * cfg.entity_dim, 31_830 + n as u64, 1.0);
                let mut mask_d = vec![1.0f32; b * n];
                if n >= 4 {
                    mask_d[n - 1] = 0.0;
                }
                let codes_d: Vec<i32> = (0..b * n * n)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let goal_d = rand_vec(b * cfg.goal_dim, 31_840 + n as u64, 0.8);
                let act_d = rand_vec(b * a * cfg.action_dim, 31_850 + n as u64, 0.8);
                let ai_d: Vec<i32> = (0..b * a).map(|k| (k % n) as i32).collect();
                let ti_d: Vec<i32> = (0..b * a).map(|k| ((k + 1) % n) as i32).collect();
                let t_pol_d = vec![1.0f32 / a as f32; b * a];
                let a_mask_d = vec![1.0f32; b * a];

                let mk = || {
                    (
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), &device),
                        Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdCuda, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), &device)),
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(t_pol_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(a_mask_d.clone(), [b, a]), &device),
                    )
                };

                // Baseline (Wave 28 without Wave 31B)
                set_all_kernel_switches(true, true, true, true);
                set_wave31b_switches(false, false, false);
                let (e, m, c, g, ac, ai, ti, tp, am) = mk();
                let o_ref = model.forward(e, m, c, g, ac, ai, ti);
                let l_ref = masked_t2_kl_loss(o_ref.policy_q.policy_logits.clone(), tp, am, 2.0)
                    + o_ref.value.hl_logits.clone().mean()
                    + o_ref.policy_q.sibling_q.clone().mean();
                let gr_ref = l_ref.backward();

                // Wave 31B enabled
                set_wave31b_switches(true, true, true);
                let (e, m, c, g, ac, ai, ti, tp, am) = mk();
                let o_f = model.forward(e, m, c, g, ac, ai, ti);
                let l_f = masked_t2_kl_loss(o_f.policy_q.policy_logits.clone(), tp, am, 2.0)
                    + o_f.value.hl_logits.clone().mean()
                    + o_f.policy_q.sibling_q.clone().mean();
                let gr_f = l_f.backward();

                let tol = if amp_bf16 { 4e-2f32 } else { 1e-3f32 };
                let e_tok = max_abs_diff(&o_ref.tokens.into_data().to_vec::<f32>().unwrap(), &o_f.tokens.into_data().to_vec::<f32>().unwrap());
                let e_pol = max_abs_diff(&o_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(), &o_f.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap());
                let e_hl = max_abs_diff(&o_ref.value.hl_logits.into_data().to_vec::<f32>().unwrap(), &o_f.value.hl_logits.into_data().to_vec::<f32>().unwrap());
                let e_fp = max_abs_diff(
                    &model.film_proj.as_ref().unwrap().weight.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    &model.film_proj.as_ref().unwrap().weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                let e_enc = max_abs_diff(
                    &model.enc_linear.weight.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    &model.enc_linear.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                let e_n1 = max_abs_diff(
                    &model.layers[1].norm1.gamma.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    &model.layers[1].norm1.gamma.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                let e_fn = max_abs_diff(
                    &model.final_norm.gamma.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    &model.final_norm.gamma.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                assert!(
                    e_tok < tol && e_pol < tol && e_hl < tol && e_fp < tol && e_enc < tol && e_n1 < tol && e_fn < tol,
                    "W31B V4Model sg={has_smolgen} amp={amp_bf16} N={n}: tok={e_tok:.2e} pol={e_pol:.2e} hl={e_hl:.2e} film={e_fp:.2e} enc={e_enc:.2e} n1={e_n1:.2e} fn={e_fn:.2e}"
                );
                if has_smolgen {
                    let sg = model.layers[1].smolgen_proj.as_ref().unwrap();
                    let e_sg = max_abs_diff(
                        &sg.weight.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                        &sg.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                    );
                    assert!(e_sg < tol, "W31B V4Model L1 smolgen_proj grad err={e_sg:.2e}");
                }

                // Pure Cuda<bf16, i32> parity (at N=16, 64)
                if !amp_bf16 && (n == 16 || n == 64) {
                    let bf_model = model.valid().cast_to_bf16_inference(&device);
                    let mk_bf = || {
                        (
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                            Some(Tensor::<CudaBf16, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), (&device, DType::BF16))),
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                        )
                    };
                    set_wave31b_switches(false, false, false);
                    let (e, m, c, g, ac, ai, ti) = mk_bf();
                    let ob_ref = bf_model.forward(e, m, c, g, ac, ai, ti);
                    set_wave31b_switches(true, true, true);
                    let (e, m, c, g, ac, ai, ti) = mk_bf();
                    let ob_f = bf_model.forward(e, m, c, g, ac, ai, ti);
                    let e_bf = max_abs_diff(
                        &ob_ref.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                        &ob_f.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                    );
                    assert!(e_bf < 3e-2, "W31B pure-BF16 V4Model sg={has_smolgen} N={n} err={e_bf:.2e}");
                }
            }
        }
        eprintln!("[Wave31B full V4Model parity] ALL PASS (FP32 + AMP-BF16 + pure-BF16 x static/Smolgen x N=1,16,32,64,70)");
    }

    #[ignore = "Wave 31B RTX 5070 Ti A/B benchmark for V4Model (sub-kernel breakdown + AMP-BF16+W28+V4FusedAdamW + pure Cuda<bf16> + VRAM)"]
    #[test]
    fn wave31b_v4_model_ab_benchmark() {
        use std::fmt::Write as _;
        use std::time::Instant;

        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let bs = 512usize;
        let ba = 16usize;

        let query_vram_mib = || -> u64 {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };

        // Optional isolated single-case VRAM mode:
        // W31B_V4_VRAM_MODE=<train_base|train_w31b|infer_base|infer_w31b>:<static|smolgen>:<n>
        if let Ok(spec) = std::env::var("W31B_V4_VRAM_MODE") {
            let parts: Vec<&str> = spec.split(':').collect();
            assert_eq!(parts.len(), 3);
            let mode = parts[0];
            let has_smolgen = parts[1] == "smolgen";
            let bn: usize = parts[2].parse().unwrap();
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let w31b_on = mode.ends_with("w31b");
            set_all_kernel_switches(true, true, true, true);
            set_wave28_switches(true, true);
            set_wave31b_switches(w31b_on, w31b_on, w31b_on);

            let v0 = query_vram_mib();
            let ms = if mode.starts_with("train") {
                let mut model = V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true);
                let mut optim = V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995)));
                let mut rng = SplitMix64::new(31_900 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn).map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32).collect();
                let pair_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), &device);
                let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), &device);
                let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
                let ai_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);
                for _ in 0..3 {
                    let o = model.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0) + o.value.hl_logits.mean() + o.policy_q.sibling_q.mean();
                    let grads = l.backward();
                    model = optim.step(1e-3, model, grads);
                }
                AdCuda::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 12usize;
                for _ in 0..iters {
                    let o = model.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0) + o.value.hl_logits.mean() + o.policy_q.sibling_q.mean();
                    let grads = l.backward();
                    model = optim.step(1e-3, model, grads);
                }
                AdCuda::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            } else {
                let model = V4Model::<CudaBf16>::new(cfg, &device);
                let mut rng = SplitMix64::new(31_910 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn).map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32).collect();
                let pair_t = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), (&device, DType::BF16));
                let mask_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let goal_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), (&device, DType::BF16));
                let act_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), (&device, DType::BF16));
                let ai_t = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_t = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                for _ in 0..4 {
                    let o = model.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    let _ = o.value.hl_logits.sum().into_data();
                }
                CudaBf16::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 20usize;
                for _ in 0..iters {
                    let o = model.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits));
                }
                CudaBf16::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let v1 = query_vram_mib();
            eprintln!(
                "W31B_V4_VRAM mode={mode} kind={} N={bn} ms={ms:.2} sps={:.0} vram_before={v0}MiB vram_after={v1}MiB delta={}MiB",
                parts[1],
                bs as f64 / (ms * 1e-3),
                v1.saturating_sub(v0),
            );
            return;
        }

        // Sub-kernel interleaved A/B for V4Model AMP-BF16+W28+V4FusedAdamW and pure Cuda<bf16>
        let cfgs: &[(&str, bool, bool)] = &[
            ("base", false, false),
            ("+swi", true, false),
            ("+nrm", false, true),
            ("all", true, true),
        ];

        for &has_smolgen in &[false, true] {
            let tag = if has_smolgen { "smolgen" } else { "static" };
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);

            for &bn in &[16usize, 32, 64] {
                let mut rng = SplitMix64::new(31_950 + bn as u64 + u64::from(has_smolgen) * 10);
                let codes: Vec<i32> = (0..bs * bn * bn).map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32).collect();
                let pair_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes.clone(), [bs, bn, bn]), &device);
                let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), &device);
                let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), &device);
                let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
                let ai_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                let mut models: Vec<V4Model<AdCuda>> = cfgs.iter().map(|_| V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true)).collect();
                let mut optims: Vec<V4FusedAdamW<AdCuda>> = cfgs.iter().map(|_| V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995)))).collect();
                let steps = if bn >= 64 { 10usize } else { 14usize };
                let mut per_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); cfgs.len()];

                let mut run_tr = |ci: usize, swi: bool, nrm: bool| {
                    set_all_kernel_switches(true, true, true, true);
                    set_wave28_switches(true, true);
                    set_wave31b_switches(swi, swi, nrm);
                    let o = models[ci].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0) + o.value.hl_logits.mean() + o.policy_q.sibling_q.mean();
                    let grads = l.backward();
                    let m = models[ci].clone();
                    models[ci] = optims[ci].step(1e-3, m, grads);
                };

                for (ci, &(_, swi, nrm)) in cfgs.iter().enumerate() {
                    for _ in 0..2 {
                        run_tr(ci, swi, nrm);
                    }
                }
                for _ in 0..steps {
                    for (ci, &(_, swi, nrm)) in cfgs.iter().enumerate() {
                        AdCuda::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_tr(ci, swi, nrm);
                        AdCuda::sync(&device).expect("post");
                        per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line = format!("[W31B V4 TRAIN+ADAMW {tag:7} N={bn:2}]");
                let mut base_med = 1.0f64;
                for (ci, &(name, _, _)) in cfgs.iter().enumerate() {
                    let mut v = per_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_med = med;
                    }
                    let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_med / med);
                }
                eprintln!("{line}");

                // Pure Cuda<bf16> inference interleaved A/B
                let bf_model = V4Model::<CudaBf16>::new(cfg, &device);
                let pair_b = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), (&device, DType::BF16));
                let mask_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let goal_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), (&device, DType::BF16));
                let act_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), (&device, DType::BF16));
                let ai_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);

                let mut inf_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(14); cfgs.len()];
                let run_inf = |swi: bool, nrm: bool| {
                    set_all_kernel_switches(true, true, true, true);
                    set_wave28_switches(true, true);
                    set_wave31b_switches(swi, swi, nrm);
                    let o = bf_model.forward(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), ai_b.clone(), ti_b.clone());
                    let chk = o.value.hl_logits.sum().into_data().convert::<f32>().to_vec::<f32>().unwrap()[0];
                    assert!(chk.is_finite());
                };
                for &(_, swi, nrm) in cfgs {
                    for _ in 0..3 {
                        run_inf(swi, nrm);
                    }
                }
                for _ in 0..14 {
                    for (ci, &(_, swi, nrm)) in cfgs.iter().enumerate() {
                        CudaBf16::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_inf(swi, nrm);
                        CudaBf16::sync(&device).expect("post");
                        inf_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line_i = format!("[W31B V4 PURE-BF16   {tag:7} N={bn:2}]");
                let mut base_imed = 1.0f64;
                for (ci, &(name, _, _)) in cfgs.iter().enumerate() {
                    let mut v = inf_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_imed = med;
                    }
                    let _ = write!(line_i, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_imed / med);
                }
                eprintln!("{line_i}");
            }
        }
    }

    #[test]
    fn wave34c_cmma_flash_pair_bias_isolated_and_full_model_parity() {
        use burn_core::tensor::FloatDType;
        use crate::v4_moe_burn::V4MoeModel;

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();

        // 1. Isolated BF16 Tensor-Core MMA parity vs Wave 28 scalar BF16 across
        //    N in {1, 7, 16, 17, 32, 35, 48, 64}, Tactical (pb=32) & Generic (pb=13, 48, 64),
        //    Static & Smolgen, masked & all-masked rows, AMP-BF16 & pure Cuda<bf16>.
        let hd = 32usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut worst_amp_fwd = 0.0f32;
        let mut worst_amp_dq = 0.0f32;
        let mut worst_amp_dk = 0.0f32;
        let mut worst_amp_dv = 0.0f32;
        let mut worst_amp_dw = 0.0f32;
        let mut worst_pure_fwd = 0.0f32;

        for &n in &[1usize, 7, 16, 17, 32, 35, 48, 64] {
            let b = 3usize;
            let h = 6usize;
            let d_model = h * hd;
            let seed = 34_000 + (n as u64) * 100;
            let q_d = rand_vec(b * n * d_model, seed + 1, 1.0);
            let k_d = rand_vec(b * n * d_model, seed + 2, 1.0);
            let v_d = rand_vec(b * n * d_model, seed + 3, 1.0);
            let dy_d = rand_vec(b * n * d_model, seed + 4, 0.8);
            let mut pad_d = vec![0.0f32; b * n];
            if n >= 2 {
                pad_d[n - 1] = -1e9;
                for j in (n / 2)..n {
                    pad_d[n + j] = -1e9;
                }
            }
            for j in 0..n {
                pad_d[2 * n + j] = -1e9; // all-masked row
            }

            let specs: &[(usize, bool)] = match n {
                16 | 32 | 64 => &[(32, true), (13, false), (48, false), (64, false)],
                _ => &[(32, true), (48, false)],
            };
            for &(pb, is_tactical) in specs {
                let mut rng = SplitMix64::new(seed + pb as u64);
                let upper = if is_tactical {
                    PAIR_JOINT_COUNT_TACTICAL as i32
                } else {
                    pb as i32
                };
                let codes_d: Vec<i32> = (0..b * n * n)
                    .map(|idx| match idx % 17 {
                        0 => -3,
                        1 => upper + 5,
                        _ => (rng.next_u64() % upper as u64) as i32,
                    })
                    .collect();

                for &is_smolgen in &[false, true] {
                    let b_eff = if is_smolgen { b } else { 1 };
                    let weff_d = rand_vec(b_eff * h * pb, seed + pb as u64 + u64::from(is_smolgen) * 7, 0.3);

                    let run_amp = |cmma_on: bool| {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave34c_switches(cmma_on, cmma_on);
                        let q_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), &device).require_grad();
                        let k_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), &device).require_grad();
                        let v_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), &device).require_grad();
                        let c_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                        let we_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device).require_grad();
                        let p_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                        let dy_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, n, d_model]), &device);
                        let o_t = try_fused_flash_pair_bias_attn_bnhd(
                            q_t.clone().cast(FloatDType::BF16),
                            k_t.clone().cast(FloatDType::BF16),
                            v_t.clone().cast(FloatDType::BF16),
                            c_t,
                            we_t.clone(),
                            p_t,
                            scale,
                            h,
                            is_tactical,
                        )
                        .expect("wave34c amp");
                        assert_eq!(o_t.dtype(), DType::BF16);
                        let g = (o_t.clone().cast(FloatDType::F32) * dy_t).sum().backward();
                        (
                            o_t.cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap(),
                            q_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap(),
                            k_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap(),
                            v_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap(),
                            we_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap(),
                        )
                    };

                    let (o_ref, dq_ref, dk_ref, dv_ref, dw_ref) = run_amp(false);
                    let (o_m, dq_m, dk_m, dv_m, dw_m) = run_amp(true);

                    let eo = max_abs_diff(&o_ref, &o_m);
                    let edq = max_abs_diff(&dq_ref, &dq_m);
                    let edk = max_abs_diff(&dk_ref, &dk_m);
                    let edv = max_abs_diff(&dv_ref, &dv_m);
                    let edw = max_abs_diff(&dw_ref, &dw_m);
                    worst_amp_fwd = worst_amp_fwd.max(eo);
                    worst_amp_dq = worst_amp_dq.max(edq);
                    worst_amp_dk = worst_amp_dk.max(edk);
                    worst_amp_dv = worst_amp_dv.max(edv);
                    worst_amp_dw = worst_amp_dw.max(edw);

                    let dw_mag = dw_ref.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    assert!(eo < 1e-2, "W34C AMP fwd N={n} pb={pb} tact={is_tactical} sg={is_smolgen} eo={eo:.3e}");
                    assert!(edq < 3e-2 && edk < 3e-2 && edv < 3e-2, "W34C AMP qkv N={n} pb={pb} sg={is_smolgen} dq={edq:.2e} dk={edk:.2e} dv={edv:.2e}");
                    assert!(edw < 3e-2 * (1.0 + dw_mag), "W34C AMP dweff N={n} pb={pb} sg={is_smolgen} edw={edw:.3e} mag={dw_mag:.2e}");
                    // Finite non-zero grads check (for n >= 2 where softmax Jacobian is non-zero)
                    if n >= 2 {
                        assert!(dq_m.iter().any(|&v| v.abs() > 1e-5), "zero dQ at N={n}");
                        assert!(dk_m.iter().any(|&v| v.abs() > 1e-5), "zero dK at N={n}");
                        assert!(dv_m.iter().any(|&v| v.abs() > 1e-5), "zero dV at N={n}");
                        assert!(dw_m.iter().any(|&v| v.abs() > 1e-5), "zero dWeff at N={n}");
                    }

                    // Pure Cuda<bf16, i32> forward parity
                    let run_pure = |cmma_on: bool| {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave34c_switches(cmma_on, cmma_on);
                        let q_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                        let k_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                        let v_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                        let c_p = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                        let we_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), (&device, DType::BF16));
                        let p_p = Tensor::<CudaBf16, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), (&device, DType::BF16));
                        try_fused_flash_pair_bias_attn_bnhd(q_p, k_p, v_p, c_p, we_p, p_p, scale, h, is_tactical)
                            .expect("wave34c pure bf16")
                            .into_data()
                            .convert::<f32>()
                            .to_vec::<f32>()
                            .unwrap()
                    };
                    let ep = max_abs_diff(&run_pure(false), &run_pure(true));
                    worst_pure_fwd = worst_pure_fwd.max(ep);
                    assert!(ep < 1e-2, "W34C pure BF16 N={n} pb={pb} sg={is_smolgen} ep={ep:.3e}");
                }
            }
        }

        // 2. Full V4Model & V4MoeModel AMP-BF16 parity (Wave 34C vs Wave 28) at N=16, 32, 64
        for &has_smolgen in &[false, true] {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let dense = V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true);
            let moe = V4MoeModel::<AdCuda>::new(cfg.with_moe(8, 2, 128, 128), &device)
                .unwrap()
                .with_amp_bf16(true);
            for &n in &[16usize, 32, 64] {
                let b = 2usize;
                let a = 8usize;
                let mut rng = SplitMix64::new(34_500 + n as u64 + u64::from(has_smolgen) * 97);
                let ent_d = rand_vec(b * n * cfg.entity_dim, 34_510 + n as u64, 1.0);
                let mut mask_d = vec![1.0f32; b * n];
                mask_d[n - 1] = 0.0;
                let codes_d: Vec<i32> = (0..b * n * n)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let goal_d = rand_vec(b * cfg.goal_dim, 34_520 + n as u64, 0.8);
                let act_d = rand_vec(b * a * cfg.action_dim, 34_530 + n as u64, 0.8);
                let ai_d: Vec<i32> = (0..b * a).map(|k| (k % n) as i32).collect();
                let ti_d: Vec<i32> = (0..b * a).map(|k| ((k + 1) % n) as i32).collect();

                let mk = || {
                    (
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), &device),
                        Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdCuda, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), &device)),
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                    )
                };

                set_all_kernel_switches(true, true, true, true);
                set_wave34c_switches(false, false);
                let (e, m, c, g, ac, ai, ti) = mk();
                let od_ref = dense.forward(e, m, c, g, ac, ai, ti);
                let gd_ref = (od_ref.policy_q.policy_logits.clone().mean() + od_ref.value.hl_logits.clone().mean()).backward();

                set_wave34c_switches(true, true);
                let (e, m, c, g, ac, ai, ti) = mk();
                let od_new = dense.forward(e, m, c, g, ac, ai, ti);
                let gd_new = (od_new.policy_q.policy_logits.clone().mean() + od_new.value.hl_logits.clone().mean()).backward();

                let e_pol = max_abs_diff(
                    &od_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                    &od_new.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                );
                let e_enc = max_abs_diff(
                    &dense.enc_linear.weight.grad(&gd_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    &dense.enc_linear.weight.grad(&gd_new).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                assert!(e_pol < 3e-2 && e_enc < 3e-2, "W34C V4Model sg={has_smolgen} N={n}: pol={e_pol:.2e} enc={e_enc:.2e}");

                // V4MoeModel AMP-BF16 forward+backward
                set_wave34c_switches(false, false);
                let (e, m, c, g, ac, ai, ti) = mk();
                let (om_ref, _) = moe.forward_with_counts(e, m, c, g, ac, ai, ti);
                let gm_ref = (om_ref.policy_q.policy_logits.clone().mean() + om_ref.value.hl_logits.clone().mean()).backward();

                set_wave34c_switches(true, true);
                let (e, m, c, g, ac, ai, ti) = mk();
                let (om_new, _) = moe.forward_with_counts(e, m, c, g, ac, ai, ti);
                let gm_new = (om_new.policy_q.policy_logits.clone().mean() + om_new.value.hl_logits.clone().mean()).backward();

                let e_mpol = max_abs_diff(
                    &om_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                    &om_new.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                );
                let e_menc = max_abs_diff(
                    &moe.enc_linear.weight.grad(&gm_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                    &moe.enc_linear.weight.grad(&gm_new).unwrap().into_data().to_vec::<f32>().unwrap(),
                );
                assert!(e_mpol < 3e-2 && e_menc < 3e-2, "W34C V4MoeModel sg={has_smolgen} N={n}: pol={e_mpol:.2e} enc={e_menc:.2e}");
            }
        }

        eprintln!(
            "[Wave34C MMA parity] isolated AMP-BF16 vs W28: fwd={worst_amp_fwd:.2e} dQ={worst_amp_dq:.2e} dK={worst_amp_dk:.2e} dV={worst_amp_dv:.2e} dWeff={worst_amp_dw:.2e} | pure-BF16={worst_pure_fwd:.2e} | full V4Model+V4MoeModel PASS"
        );
    }

    #[ignore = "Wave 34C RTX 5070 Ti 2-run synced A/B benchmark (W28+31B vs W34C fwd-only vs W34C fwd+bwd)"]
    #[test]
    fn wave34c_rtx5070ti_ab_benchmark() {
        use std::fmt::Write as _;
        use std::time::Instant;

        use crate::v4_moe_burn::V4MoeModel;
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let ba = 16usize;

        // 0. Microbenchmark: isolated BF16 FlashPairBias Attn (B=512, H=6, D=32, N=16/32/64)
        for &bn in &[16usize, 32, 64] {
            let bs = 512usize;
            let h = 6usize;
            let d = h * 32;
            let scale = 1.0f32 / 32.0f32.sqrt();
            let mut rng = SplitMix64::new(34_800 + bn as u64);
            let codes: Vec<i32> = (0..bs * bn * bn)
                .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                .collect();
            let q = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16)).require_grad();
            let k = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16)).require_grad();
            let v = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16)).require_grad();
            let c = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
            let we = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.05f32; h * 32], [1, h, 32]), &device).require_grad();
            let pad = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.0f32; bs * bn], [bs, bn]), &device);

            let modes: &[(&str, bool, bool)] = &[("w28", false, false), ("fwd", true, false), ("all", true, true)];
            let mut line = format!("[W34C MICRO-ATTN B=512 N={bn:2}]");
            let mut base_med = 1.0f64;
            for (mi, &(name, cf, cb)) in modes.iter().enumerate() {
                set_all_kernel_switches(true, true, true, true);
                set_wave34c_switches(cf, cb);
                for _ in 0..4 {
                    let o = try_fused_flash_pair_bias_attn_bnhd(q.clone(), k.clone(), v.clone(), c.clone(), we.clone(), pad.clone(), scale, h, true).unwrap();
                    let _g = o.sum().backward();
                }
                let mut vms = Vec::with_capacity(12);
                for _ in 0..12 {
                    AdCuda::sync(&device).expect("pre");
                    let t0 = Instant::now();
                    let o = try_fused_flash_pair_bias_attn_bnhd(q.clone(), k.clone(), v.clone(), c.clone(), we.clone(), pad.clone(), scale, h, true).unwrap();
                    let _g = o.sum().backward();
                    AdCuda::sync(&device).expect("post");
                    vms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                vms.sort_by(|a, b| a.total_cmp(b));
                let med = vms[vms.len() / 2];
                if mi == 0 {
                    base_med = med;
                }
                let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", vms[0], base_med / med);
            }
            eprintln!("{line}");
        }

        // 1. Dense V4Model AMP-BF16+W28+W31B+V4FusedAdamW & Pure Cuda<bf16> Inference (B=512 & B=1024)
        let train_cfgs: &[(&str, bool, bool)] = &[
            ("w28", false, false),
            ("fwd", true, false),
            ("all", true, true),
        ];
        let infer_cfgs: &[(&str, bool)] = &[("w28", false), ("mma", true)];

        for &bs in &[512usize, 1024] {
            for &has_smolgen in &[false, true] {
                let tag = if has_smolgen { "smolgen" } else { "static" };
                let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);

                for &bn in &[16usize, 32, 64] {
                    let mut rng = SplitMix64::new(34_900 + bs as u64 + bn as u64 + u64::from(has_smolgen) * 73);
                    let codes: Vec<i32> = (0..bs * bn * bn)
                        .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                        .collect();

                    // Train A/B (interleaved)
                    let pair_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes.clone(), [bs, bn, bn]), &device);
                    let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), &device);
                    let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                    let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), &device);
                    let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
                    let ai_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let ti_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                    let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                    let mut models: Vec<V4Model<AdCuda>> = train_cfgs.iter().map(|_| V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true)).collect();
                    let mut optims: Vec<V4FusedAdamW<AdCuda>> = train_cfgs.iter().map(|_| V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995)))).collect();
                    let steps = if bs >= 1024 && bn >= 64 { 8usize } else { 10usize };
                    let mut per_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); train_cfgs.len()];

                    let mut run_tr = |ci: usize, cf: bool, cb: bool| {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave34c_switches(cf, cb);
                        let o = models[ci].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grads = l.backward();
                        let m = models[ci].clone();
                        models[ci] = optims[ci].step(1e-3, m, grads);
                    };

                    for (ci, &(_, cf, cb)) in train_cfgs.iter().enumerate() {
                        for _ in 0..2 {
                            run_tr(ci, cf, cb);
                        }
                    }
                    for _ in 0..steps {
                        for (ci, &(_, cf, cb)) in train_cfgs.iter().enumerate() {
                            AdCuda::sync(&device).expect("pre");
                            let t0 = Instant::now();
                            run_tr(ci, cf, cb);
                            AdCuda::sync(&device).expect("post");
                            per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    let mut line = format!("[W34C V4 TRAIN+ADAMW B={bs:4} {tag:7} N={bn:2}]");
                    let mut base_med = 1.0f64;
                    for (ci, &(name, _, _)) in train_cfgs.iter().enumerate() {
                        let mut v = per_ms[ci].clone();
                        v.sort_by(|a, b| a.total_cmp(b));
                        let med = v[v.len() / 2];
                        if ci == 0 {
                            base_med = med;
                        }
                        let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_med / med);
                    }
                    eprintln!("{line}");

                    // Pure Cuda<bf16> inference A/B (interleaved)
                    let bf_model = V4Model::<CudaBf16>::new(cfg, &device);
                    let pair_b = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                    let ent_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), (&device, DType::BF16));
                    let mask_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                    let goal_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), (&device, DType::BF16));
                    let act_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), (&device, DType::BF16));
                    let ai_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let ti_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);

                    let mut inf_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(12); infer_cfgs.len()];
                    let run_inf = |cf: bool| {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave34c_switches(cf, cf);
                        let o = bf_model.forward(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), ai_b.clone(), ti_b.clone());
                        let chk = o.value.hl_logits.sum().into_data().convert::<f32>().to_vec::<f32>().unwrap()[0];
                        assert!(chk.is_finite());
                    };
                    for &(_, cf) in infer_cfgs {
                        for _ in 0..3 {
                            run_inf(cf);
                        }
                    }
                    for _ in 0..12 {
                        for (ci, &(_, cf)) in infer_cfgs.iter().enumerate() {
                            CudaBf16::sync(&device).expect("pre");
                            let t0 = Instant::now();
                            run_inf(cf);
                            CudaBf16::sync(&device).expect("post");
                            inf_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    let mut line_i = format!("[W34C V4 PURE-BF16   B={bs:4} {tag:7} N={bn:2}]");
                    let mut base_imed = 1.0f64;
                    for (ci, &(name, _)) in infer_cfgs.iter().enumerate() {
                        let mut v = inf_ms[ci].clone();
                        v.sort_by(|a, b| a.total_cmp(b));
                        let med = v[v.len() / 2];
                        if ci == 0 {
                            base_imed = med;
                        }
                        let _ = write!(line_i, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_imed / med);
                    }
                    eprintln!("{line_i}");
                }
            }
        }

        // 2. V4MoeModel AMP-BF16+W28+W31B+V4FusedAdamW (B=512, N=16/32/64, static & smolgen)
        let bs = 512usize;
        for &has_smolgen in &[false, true] {
            let tag = if has_smolgen { "smolgen" } else { "static" };
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen).with_moe(8, 2, 128, 128);
            for &bn in &[16usize, 32, 64] {
                let mut rng = SplitMix64::new(34_950 + bn as u64 + u64::from(has_smolgen) * 79);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pair_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.base.entity_dim], [bs, bn, cfg.base.entity_dim]), &device);
                let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]), &device);
                let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.base.action_dim], [bs, ba, cfg.base.action_dim]), &device);
                let ai_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);

                let mut models: Vec<V4MoeModel<AdCuda>> = train_cfgs.iter().map(|_| V4MoeModel::<AdCuda>::new(cfg, &device).unwrap().with_amp_bf16(true)).collect();
                let mut optims: Vec<V4FusedAdamW<AdCuda>> = train_cfgs.iter().map(|_| V4FusedAdamW::new(V4FusedAdamWConfig::default())).collect();
                let steps = 8usize;
                let mut per_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); train_cfgs.len()];

                let mut run_moe = |ci: usize, cf: bool, cb: bool| {
                    set_all_kernel_switches(true, true, true, true);
                    set_wave34c_switches(cf, cb);
                    let (o, lc) = models[ci].forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    let l = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let grads = l.backward();
                    let m = models[ci].clone();
                    let mut next = optims[ci].step(1e-4, m, grads);
                    next.apply_routing_bias_updates_device(&lc);
                    models[ci] = next;
                };

                for (ci, &(_, cf, cb)) in train_cfgs.iter().enumerate() {
                    for _ in 0..2 {
                        run_moe(ci, cf, cb);
                    }
                }
                for _ in 0..steps {
                    for (ci, &(_, cf, cb)) in train_cfgs.iter().enumerate() {
                        AdCuda::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_moe(ci, cf, cb);
                        AdCuda::sync(&device).expect("post");
                        per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line = format!("[W34C MOE TRAIN+ADAMW B={bs:4} {tag:7} N={bn:2}]");
                let mut base_med = 1.0f64;
                for (ci, &(name, _, _)) in train_cfgs.iter().enumerate() {
                    let mut v = per_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_med = med;
                    }
                    let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_med / med);
                }
                eprintln!("{line}");
            }
        }
    }

    #[test]
    fn wave35b_packed_swiglu_and_qkv_isolated_parity_and_fd() {
        use burn_core::tensor::FloatDType;

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        set_all_kernel_switches(true, true, true, true);
        set_wave35b_packed_mode(3);

        // 0. Upfront shape validation guards (reject malformed pair_codes/pad_penalty/k/v cleanly).
        {
            let qkv_ok = Tensor::<Cuda, 3>::zeros([2, 16, 3 * 64], &device);
            let bad_codes = Tensor::<Cuda, 3, Int>::zeros([2, 15, 16], &device);
            let ok_codes = Tensor::<Cuda, 3, Int>::zeros([2, 16, 16], &device);
            let weff_ok = Tensor::<Cuda, 3>::zeros([1, 2, 32], &device);
            let bad_pad = Tensor::<Cuda, 2>::zeros([2, 15], &device);
            let ok_pad = Tensor::<Cuda, 2>::zeros([2, 16], &device);
            assert!(try_fused_flash_pair_bias_attn_packed_qkv(
                qkv_ok.clone(), bad_codes.clone(), weff_ok.clone(), ok_pad.clone(), 0.176, 2, true
            ).is_err());
            assert!(try_fused_flash_pair_bias_attn_packed_qkv(
                qkv_ok, ok_codes.clone(), weff_ok.clone(), bad_pad.clone(), 0.176, 2, true
            ).is_err());
            let q_ok = Tensor::<Cuda, 3>::zeros([2, 16, 64], &device);
            let bad_k = Tensor::<Cuda, 3>::zeros([2, 15, 64], &device);
            assert!(try_fused_flash_pair_bias_attn_bnhd(
                q_ok.clone(), bad_k, q_ok.clone(), ok_codes.clone(), weff_ok.clone(), ok_pad.clone(), 0.176, 2, true
            ).is_err());
            assert!(try_fused_flash_pair_bias_attn_bnhd(
                q_ok.clone(), q_ok.clone(), q_ok.clone(), bad_codes, weff_ok.clone(), ok_pad, 0.176, 2, true
            ).is_err());
            assert!(try_fused_flash_pair_bias_attn_bnhd(
                q_ok.clone(), q_ok.clone(), q_ok, ok_codes, weff_ok, bad_pad, 0.176, 2, true
            ).is_err());
        }

        // 1. Isolated try_fused_swiglu_packed vs FP64 reference & central FD across vector sizes.
        let mut worst_swi_f32_fwd = 0.0f32;
        let mut worst_swi_f32_bwd = 0.0f32;
        let mut worst_swi_bf16_fwd = 0.0f32;
        let mut worst_swi_bf16_bwd = 0.0f32;
        let mut worst_swi_fd = 0.0f32;

        for &(b, n, d_ff) in &[(2usize, 3usize, 1usize), (2, 5, 7), (2, 7, 16), (3, 11, 64), (4, 16, 512)] {
            let rows = b * n;
            let gu_d = rand_vec(rows * 2 * d_ff, 35_000 + d_ff as u64, 1.5);
            let dy_d = rand_vec(rows * d_ff, 35_100 + d_ff as u64, 1.0);

            let mut out_ref = vec![0.0f32; rows * d_ff];
            let mut dgu_ref = vec![0.0f32; rows * 2 * d_ff];
            for r in 0..rows {
                for c in 0..d_ff {
                    let g = gu_d[r * 2 * d_ff + c] as f64;
                    let u = gu_d[r * 2 * d_ff + d_ff + c] as f64;
                    let d = dy_d[r * d_ff + c] as f64;
                    let s = 1.0 / (1.0 + (-g).exp());
                    out_ref[r * d_ff + c] = (g * s * u) as f32;
                    dgu_ref[r * 2 * d_ff + c] = (d * u * s * (1.0 + g * (1.0 - s))) as f32;
                    dgu_ref[r * 2 * d_ff + d_ff + c] = (d * g * s) as f32;
                }
            }

            // FP32 AdCuda tracked + untracked + valid Cuda
            let gu_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(gu_d.clone(), [b, n, 2 * d_ff]), &device)
                .require_grad();
            let dy_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, n, d_ff]), &device);
            let out_t = try_fused_swiglu_packed(gu_t.clone(), d_ff).expect("packed swiglu f32");
            let g_t = (out_t.clone() * dy_t).sum().backward();
            let out_v = out_t.into_data().to_vec::<f32>().unwrap();
            let dgu_v = gu_t.grad(&g_t).unwrap().into_data().to_vec::<f32>().unwrap();
            let ef = max_abs_diff(&out_ref, &out_v);
            let eb = max_abs_diff(&dgu_ref, &dgu_v);
            worst_swi_f32_fwd = worst_swi_f32_fwd.max(ef);
            worst_swi_f32_bwd = worst_swi_f32_bwd.max(eb);
            assert!(ef < 1e-5 && eb < 1e-5, "W35B swiglu F32 d_ff={d_ff}: ef={ef:.2e} eb={eb:.2e}");

            let gu_val = Tensor::<Cuda, 3>::from_data(TensorData::new(gu_d.clone(), [b, n, 2 * d_ff]), &device);
            let out_val = try_fused_swiglu_packed(gu_val, d_ff)
                .expect("packed swiglu valid")
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert!(max_abs_diff(&out_ref, &out_val) < 1e-5);

            // BF16 AdCuda + pure Cuda<bf16>
            let gu_bf = Tensor::<AdCuda, 3>::from_data(TensorData::new(gu_d.clone(), [b, n, 2 * d_ff]), &device)
                .cast(FloatDType::BF16)
                .detach()
                .require_grad();
            let dy_bf = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, n, d_ff]), &device)
                .cast(FloatDType::BF16);
            let out_bf = try_fused_swiglu_packed(gu_bf.clone(), d_ff).expect("packed swiglu bf16");
            assert_eq!(out_bf.dtype(), DType::BF16);
            let g_bf = (out_bf.clone() * dy_bf).sum().backward();
            let out_bf_v = out_bf.cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap();
            let dgu_bf_v = gu_bf
                .grad(&g_bf)
                .unwrap()
                .cast(FloatDType::F32)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let ebf = max_abs_diff(&out_ref, &out_bf_v);
            let ebb = max_abs_diff(&dgu_ref, &dgu_bf_v);
            worst_swi_bf16_fwd = worst_swi_bf16_fwd.max(ebf);
            worst_swi_bf16_bwd = worst_swi_bf16_bwd.max(ebb);
            assert!(ebf < 3e-2 && ebb < 4e-2, "W35B swiglu BF16 d_ff={d_ff}: ef={ebf:.2e} eb={ebb:.2e}");

            let gu_p = Tensor::<CudaBf16, 3>::from_data(
                TensorData::new(gu_d.clone(), [b, n, 2 * d_ff]),
                (&device, DType::BF16),
            );
            let out_p = try_fused_swiglu_packed(gu_p, d_ff)
                .expect("packed swiglu pure bf16")
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(max_abs_diff(&out_bf_v, &out_p), 0.0);

            // Central FD on d_ff=7 (scalar fallback) and d_ff=16 (vec4/vec8)
            if d_ff == 7 || d_ff == 16 {
                let eps = 1e-3f32;
                let eval_loss = |v: &[f32]| -> f64 {
                    let t = Tensor::<Cuda, 3>::from_data(TensorData::new(v.to_vec(), [b, n, 2 * d_ff]), &device);
                    let o = try_fused_swiglu_packed(t, d_ff).unwrap().into_data().to_vec::<f32>().unwrap();
                    o.iter().zip(dy_d.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
                };
                for &idx in &[0usize, d_ff - 1, d_ff, 2 * d_ff - 1, rows * 2 * d_ff - 1] {
                    let mut gp = gu_d.clone();
                    let mut gm = gu_d.clone();
                    gp[idx] += eps;
                    gm[idx] -= eps;
                    let fd = ((eval_loss(&gp) - eval_loss(&gm)) / (2.0 * eps as f64)) as f32;
                    let err = (fd - dgu_v[idx]).abs();
                    worst_swi_fd = worst_swi_fd.max(err);
                    assert!(err < 3e-3, "W35B swiglu FD d_ff={d_ff} idx={idx}: an={} fd={fd}", dgu_v[idx]);
                }
            }
        }

        // 2. Isolated try_fused_flash_pair_bias_attn_packed_qkv:
        //    FP32 vs exact FP64 + central FD, AMP-BF16 & pure-BF16 vs unpacked Wave 34C.
        let hd = 32usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut worst_qkv_f32_fwd = 0.0f32;
        let mut worst_qkv_f32_dqkv = 0.0f32;
        let mut worst_qkv_f32_dw = 0.0f32;
        let mut worst_qkv_bf16_fwd = 0.0f32;
        let mut worst_qkv_bf16_dqkv = 0.0f32;
        let mut worst_qkv_bf16_dw = 0.0f32;
        let mut worst_qkv_pure = 0.0f32;
        let mut worst_qkv_fd = 0.0f32;

        #[allow(clippy::too_many_arguments, clippy::type_complexity)]
        let cpu_fp64_packed_ref = |b: usize,
                                   h: usize,
                                   n: usize,
                                   pb: usize,
                                   is_tactical: bool,
                                   b_eff: usize,
                                   qkv_d: &[f32],
                                   codes: &[i32],
                                   w_eff: &[f32],
                                   pad: &[f32],
                                   dy_d: &[f32]|
         -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let d_model = h * hd;
            let mut o_out = vec![0.0f32; b * n * d_model];
            let mut dqkv_out = vec![0.0f32; b * n * 3 * d_model];
            let mut dw_out = vec![0.0f64; b_eff * h * pb];
            let sc64 = scale as f64;
            let max_code = if is_tactical {
                (PAIR_JOINT_COUNT_TACTICAL - 1) as i32
            } else {
                (pb - 1) as i32
            };
            for bi in 0..b {
                for hi in 0..h {
                    let wb = if b_eff > 1 { bi } else { 0 };
                    let woff = (wb * h + hi) * pb;
                    let mut p_mat = vec![0.0f64; n * n];
                    let mut ds_mat = vec![0.0f64; n * n];
                    for i in 0..n {
                        let mut s_row = vec![0.0f64; n];
                        let mut m = f64::NEG_INFINITY;
                        for j in 0..n {
                            let mut dot = 0.0f64;
                            for k in 0..hd {
                                let qi = (bi * n + i) * 3 * d_model + hi * hd + k;
                                let kj = (bi * n + j) * 3 * d_model + d_model + hi * hd + k;
                                dot += (qkv_d[qi] as f64) * (qkv_d[kj] as f64);
                            }
                            let c = codes[(bi * n + i) * n + j].clamp(0, max_code) as u32;
                            let pb_v = if is_tactical {
                                let ([b0, b1, b2, b3, b4], b5) = PairBiasSpec::bucket_indices(c);
                                let mut s = w_eff[woff + b0] as f64
                                    + w_eff[woff + b1] as f64
                                    + w_eff[woff + b2] as f64
                                    + w_eff[woff + b3] as f64
                                    + w_eff[woff + b4] as f64;
                                if let Some(sp) = b5 {
                                    s += w_eff[woff + sp] as f64;
                                }
                                s
                            } else {
                                w_eff[woff + c as usize] as f64
                            };
                            let sc = ((dot * sc64) as f32 + pad[bi * n + j] + pb_v as f32) as f64;
                            s_row[j] = sc;
                            if sc > m {
                                m = sc;
                            }
                        }
                        let mut denom = 0.0f64;
                        for j in 0..n {
                            let e = (s_row[j] - m).exp();
                            p_mat[i * n + j] = e;
                            denom += e;
                        }
                        let inv_l = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                        for j in 0..n {
                            p_mat[i * n + j] *= inv_l;
                        }
                        let mut d_i = 0.0f64;
                        for k in 0..hd {
                            let mut o_ik = 0.0f64;
                            for j in 0..n {
                                let vj = (bi * n + j) * 3 * d_model + 2 * d_model + hi * hd + k;
                                o_ik += p_mat[i * n + j] * (qkv_d[vj] as f64);
                            }
                            let oidx = (bi * n + i) * d_model + hi * hd + k;
                            o_out[oidx] = o_ik as f32;
                            d_i += o_ik * (dy_d[oidx] as f64);
                        }
                        for j in 0..n {
                            let mut dp = 0.0f64;
                            for k in 0..hd {
                                let oidx = (bi * n + i) * d_model + hi * hd + k;
                                let vj = (bi * n + j) * 3 * d_model + 2 * d_model + hi * hd + k;
                                dp += (dy_d[oidx] as f64) * (qkv_d[vj] as f64);
                            }
                            let ds = p_mat[i * n + j] * (dp - d_i);
                            ds_mat[i * n + j] = ds;
                            let c = codes[(bi * n + i) * n + j].clamp(0, max_code) as u32;
                            if is_tactical {
                                let ([b0, b1, b2, b3, b4], b5) = PairBiasSpec::bucket_indices(c);
                                dw_out[woff + b0] += ds;
                                dw_out[woff + b1] += ds;
                                dw_out[woff + b2] += ds;
                                dw_out[woff + b3] += ds;
                                dw_out[woff + b4] += ds;
                                if let Some(sp) = b5 {
                                    dw_out[woff + sp] += ds;
                                }
                            } else {
                                dw_out[woff + c as usize] += ds;
                            }
                        }
                        for k in 0..hd {
                            let mut dq_ik = 0.0f64;
                            for j in 0..n {
                                let kj = (bi * n + j) * 3 * d_model + d_model + hi * hd + k;
                                dq_ik += ds_mat[i * n + j] * (qkv_d[kj] as f64);
                            }
                            let qi = (bi * n + i) * 3 * d_model + hi * hd + k;
                            dqkv_out[qi] = (dq_ik * sc64) as f32;
                        }
                    }
                    for j in 0..n {
                        for k in 0..hd {
                            let mut dk_jk = 0.0f64;
                            let mut dv_jk = 0.0f64;
                            for i in 0..n {
                                let qi = (bi * n + i) * 3 * d_model + hi * hd + k;
                                let oi = (bi * n + i) * d_model + hi * hd + k;
                                dk_jk += ds_mat[i * n + j] * (qkv_d[qi] as f64);
                                dv_jk += p_mat[i * n + j] * (dy_d[oi] as f64);
                            }
                            let kj = (bi * n + j) * 3 * d_model + d_model + hi * hd + k;
                            let vj = (bi * n + j) * 3 * d_model + 2 * d_model + hi * hd + k;
                            dqkv_out[kj] = (dk_jk * sc64) as f32;
                            dqkv_out[vj] = dv_jk as f32;
                        }
                    }
                }
            }
            (o_out, dqkv_out, dw_out.into_iter().map(|v| v as f32).collect())
        };

        for &n in &[1usize, 7, 16, 32, 64] {
            for &(is_tactical, pb) in &[(true, 32usize), (false, 64usize)] {
                for &is_smolgen in &[false, true] {
                    let b = 2usize;
                    let h = 4usize;
                    let d_model = h * hd;
                    let b_eff = if is_smolgen { b } else { 1 };
                    let seed = 35_200 + n as u64 * 17 + pb as u64 + u64::from(is_smolgen) * 101;
                    let mut rng = SplitMix64::new(seed);
                    let q_d = rand_vec(b * n * d_model, seed + 1, 0.7);
                    let k_d = rand_vec(b * n * d_model, seed + 2, 0.7);
                    let v_d = rand_vec(b * n * d_model, seed + 3, 0.7);
                    let mut qkv_d = vec![0.0f32; b * n * 3 * d_model];
                    for r in 0..(b * n) {
                        qkv_d[r * 3 * d_model..r * 3 * d_model + d_model]
                            .copy_from_slice(&q_d[r * d_model..(r + 1) * d_model]);
                        qkv_d[r * 3 * d_model + d_model..r * 3 * d_model + 2 * d_model]
                            .copy_from_slice(&k_d[r * d_model..(r + 1) * d_model]);
                        qkv_d[r * 3 * d_model + 2 * d_model..(r + 1) * 3 * d_model]
                            .copy_from_slice(&v_d[r * d_model..(r + 1) * d_model]);
                    }
                    let dy_d = rand_vec(b * n * d_model, seed + 4, 0.7);
                    let weff_d = rand_vec(b_eff * h * pb, seed + 5, 0.4);
                    let max_c = if is_tactical {
                        PAIR_JOINT_COUNT_TACTICAL as u64
                    } else {
                        pb as u64
                    };
                    let codes_d: Vec<i32> = (0..b * n * n).map(|_| (rng.next_u64() % max_c) as i32).collect();
                    // Batch 0: partial mask (last col masked when n>1); Batch 1: all-masked at n=7/16
                    let mut pad_d = vec![0.0f32; b * n];
                    if n > 1 {
                        pad_d[n - 1] = -1e9;
                    }
                    if n == 7 || n == 16 {
                        for j in 0..n {
                            pad_d[n + j] = -1e9;
                        }
                    }

                    // A. FP32 packed vs exact FP64 reference
                    let (o_ref, dqkv_ref, dw_ref) = cpu_fp64_packed_ref(
                        b, h, n, pb, is_tactical, b_eff, &qkv_d, &codes_d, &weff_d, &pad_d, &dy_d,
                    );
                    let qkv_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(qkv_d.clone(), [b, n, 3 * d_model]), &device)
                        .require_grad();
                    let codes_f = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                    let weff_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device)
                        .require_grad();
                    let pad_f = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                    let dy_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, n, d_model]), &device);
                    let o_f = try_fused_flash_pair_bias_attn_packed_qkv(
                        qkv_f.clone(), codes_f.clone(), weff_f.clone(), pad_f.clone(), scale, h, is_tactical,
                    )
                    .expect("packed qkv f32");
                    let g_f = (o_f.clone() * dy_f.clone()).sum().backward();
                    let o_fv = o_f.into_data().to_vec::<f32>().unwrap();
                    let dqkv_fv = qkv_f.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap();
                    let dw_fv = weff_f.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap();
                    let ef = max_abs_diff(&o_ref, &o_fv);
                    let eq = max_abs_diff(&dqkv_ref, &dqkv_fv);
                    let ew = max_abs_diff(&dw_ref, &dw_fv);
                    worst_qkv_f32_fwd = worst_qkv_f32_fwd.max(ef);
                    worst_qkv_f32_dqkv = worst_qkv_f32_dqkv.max(eq);
                    worst_qkv_f32_dw = worst_qkv_f32_dw.max(ew);
                    assert!(
                        ef < 2e-4 && eq < 3e-4 && ew < 5e-4,
                        "W35B QKV F32 N={n} pb={pb} sg={is_smolgen}: fwd={ef:.2e} dqkv={eq:.2e} dw={ew:.2e}"
                    );

                    // Valid non-autodiff Cuda + partial grad tracking (only w_eff tracked; only qkv tracked)
                    if n == 16 && is_tactical && !is_smolgen {
                        let qkv_v = Tensor::<Cuda, 3>::from_data(TensorData::new(qkv_d.clone(), [b, n, 3 * d_model]), &device);
                        let c_v = Tensor::<Cuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                        let w_v = Tensor::<Cuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device);
                        let p_v = Tensor::<Cuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                        let o_v = try_fused_flash_pair_bias_attn_packed_qkv(qkv_v, c_v, w_v, p_v, scale, h, is_tactical)
                            .expect("packed valid")
                            .into_data()
                            .to_vec::<f32>()
                            .unwrap();
                        assert!(max_abs_diff(&o_ref, &o_v) < 2e-4);

                        // Only w_eff tracked (write_qkv_mask == 0)
                        let qkv_un = Tensor::<AdCuda, 3>::from_data(TensorData::new(qkv_d.clone(), [b, n, 3 * d_model]), &device);
                        let we_tr = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device)
                            .require_grad();
                        let o_u = try_fused_flash_pair_bias_attn_packed_qkv(
                            qkv_un, codes_f.clone(), we_tr.clone(), pad_f.clone(), scale, h, is_tactical,
                        )
                        .unwrap();
                        let g_u = (o_u * dy_f.clone()).sum().backward();
                        let dw_u = we_tr.grad(&g_u).unwrap().into_data().to_vec::<f32>().unwrap();
                        assert!(max_abs_diff(&dw_ref, &dw_u) < 5e-4);

                        // Only qkv tracked (write_dweff == false)
                        let qkv_tr = Tensor::<AdCuda, 3>::from_data(TensorData::new(qkv_d.clone(), [b, n, 3 * d_model]), &device)
                            .require_grad();
                        let we_un = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device);
                        let o_u2 = try_fused_flash_pair_bias_attn_packed_qkv(
                            qkv_tr.clone(), codes_f.clone(), we_un, pad_f.clone(), scale, h, is_tactical,
                        )
                        .unwrap();
                        let g_u2 = (o_u2 * dy_f).sum().backward();
                        let dqkv_u2 = qkv_tr.grad(&g_u2).unwrap().into_data().to_vec::<f32>().unwrap();
                        assert!(max_abs_diff(&dqkv_ref, &dqkv_u2) < 3e-4);
                    }

                    // B. AMP-BF16 packed vs unpacked Wave 34C MMA (identical math -> bit-exact!)
                    let q_u = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), &device)
                        .cast(FloatDType::BF16).detach().require_grad();
                    let k_u = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), &device)
                        .cast(FloatDType::BF16).detach().require_grad();
                    let v_u = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), &device)
                        .cast(FloatDType::BF16).detach().require_grad();
                    let we_u = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device)
                        .require_grad();
                    let c_u = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                    let p_u = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                    let dy_u = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, n, d_model]), &device)
                        .cast(FloatDType::BF16);
                    let o_unp = try_fused_flash_pair_bias_attn_bnhd(
                        q_u.clone(), k_u.clone(), v_u.clone(), c_u.clone(), we_u.clone(), p_u.clone(), scale, h, is_tactical,
                    )
                    .expect("unpacked w34c");
                    let g_unp = (o_unp.clone() * dy_u.clone()).sum().backward();
                    let o_unp_v = o_unp.cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap();
                    let dq_u = q_u.grad(&g_unp).unwrap().cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap();
                    let dk_u = k_u.grad(&g_unp).unwrap().cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap();
                    let dv_u = v_u.grad(&g_unp).unwrap().cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap();
                    let dw_u = we_u.grad(&g_unp).unwrap().into_data().to_vec::<f32>().unwrap();
                    let mut dqkv_unp = vec![0.0f32; b * n * 3 * d_model];
                    for r in 0..(b * n) {
                        dqkv_unp[r * 3 * d_model..r * 3 * d_model + d_model]
                            .copy_from_slice(&dq_u[r * d_model..(r + 1) * d_model]);
                        dqkv_unp[r * 3 * d_model + d_model..r * 3 * d_model + 2 * d_model]
                            .copy_from_slice(&dk_u[r * d_model..(r + 1) * d_model]);
                        dqkv_unp[r * 3 * d_model + 2 * d_model..(r + 1) * 3 * d_model]
                            .copy_from_slice(&dv_u[r * d_model..(r + 1) * d_model]);
                    }

                    let qkv_b = Tensor::<AdCuda, 3>::from_data(TensorData::new(qkv_d.clone(), [b, n, 3 * d_model]), &device)
                        .cast(FloatDType::BF16).detach().require_grad();
                    let we_b = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device)
                        .require_grad();
                    let o_pk = try_fused_flash_pair_bias_attn_packed_qkv(
                        qkv_b.clone(), c_u, we_b.clone(), p_u, scale, h, is_tactical,
                    )
                    .expect("packed w35b bf16");
                    let g_pk = (o_pk.clone() * dy_u).sum().backward();
                    let o_pk_v = o_pk.cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap();
                    let dqkv_pk_v = qkv_b.grad(&g_pk).unwrap().cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap();
                    let dw_pk_v = we_b.grad(&g_pk).unwrap().into_data().to_vec::<f32>().unwrap();

                    let ebf = max_abs_diff(&o_unp_v, &o_pk_v);
                    let ebq = max_abs_diff(&dqkv_unp, &dqkv_pk_v);
                    let ebw = max_abs_diff(&dw_u, &dw_pk_v);
                    worst_qkv_bf16_fwd = worst_qkv_bf16_fwd.max(ebf);
                    worst_qkv_bf16_dqkv = worst_qkv_bf16_dqkv.max(ebq);
                    worst_qkv_bf16_dw = worst_qkv_bf16_dw.max(ebw);
                    assert!(
                        ebf < 1e-6 && ebq < 1e-6 && ebw < 1e-5,
                        "W35B AMP-BF16 packed vs unpacked N={n} pb={pb} sg={is_smolgen}: fwd={ebf:.2e} dqkv={ebq:.2e} dw={ebw:.2e}"
                    );

                    // C. Pure Cuda<bf16, i32> packed vs unpacked
                    let q_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(q_d, [b, n, d_model]), (&device, DType::BF16));
                    let k_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(k_d, [b, n, d_model]), (&device, DType::BF16));
                    let v_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(v_d, [b, n, d_model]), (&device, DType::BF16));
                    let qkv_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(qkv_d.clone(), [b, n, 3 * d_model]), (&device, DType::BF16));
                    let c_p = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                    let we_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), (&device, DType::BF16));
                    let pad_p = Tensor::<CudaBf16, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), (&device, DType::BF16));
                    let op_u = try_fused_flash_pair_bias_attn_bnhd(q_p, k_p, v_p, c_p.clone(), we_p.clone(), pad_p.clone(), scale, h, is_tactical)
                        .expect("pure unpacked")
                        .into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let op_pk = try_fused_flash_pair_bias_attn_packed_qkv(qkv_p, c_p, we_p, pad_p, scale, h, is_tactical)
                        .expect("pure packed")
                        .into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let ep = max_abs_diff(&op_u, &op_pk);
                    worst_qkv_pure = worst_qkv_pure.max(ep);
                    assert!(ep < 1e-6, "W35B pure BF16 packed vs unpacked N={n} pb={pb} sg={is_smolgen}: ep={ep:.2e}");

                    // D. Central FD on FP32 packed QKV (N=7 tactical static, N=32 generic smolgen)
                    if (n == 7 && is_tactical && !is_smolgen) || (n == 32 && !is_tactical && is_smolgen) {
                        let eps = 2e-3f32;
                        let eval_qkv = |qv: &[f32]| -> f64 {
                            let qt = Tensor::<Cuda, 3>::from_data(TensorData::new(qv.to_vec(), [b, n, 3 * d_model]), &device);
                            let ct = Tensor::<Cuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                            let wt = Tensor::<Cuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device);
                            let pt = Tensor::<Cuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                            let o = try_fused_flash_pair_bias_attn_packed_qkv(qt, ct, wt, pt, scale, h, is_tactical)
                                .unwrap().into_data().to_vec::<f32>().unwrap();
                            o.iter().zip(dy_d.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
                        };
                        for &idx in &[0usize, d_model + 5, 2 * d_model + 11, b * n * 3 * d_model - 1] {
                            let mut qp = qkv_d.clone();
                            let mut qm = qkv_d.clone();
                            qp[idx] += eps;
                            qm[idx] -= eps;
                            let fd = ((eval_qkv(&qp) - eval_qkv(&qm)) / (2.0 * eps as f64)) as f32;
                            let err = (fd - dqkv_fv[idx]).abs();
                            worst_qkv_fd = worst_qkv_fd.max(err);
                            assert!(err < 5e-3, "W35B QKV FD N={n} idx={idx}: an={} fd={fd}", dqkv_fv[idx]);
                        }
                    }
                }
            }
        }

        eprintln!(
            "[Wave35B isolated parity] SwiGLU-packed F32=({worst_swi_f32_fwd:.2e}/{worst_swi_f32_bwd:.2e}) BF16=({worst_swi_bf16_fwd:.2e}/{worst_swi_bf16_bwd:.2e}) FD={worst_swi_fd:.2e} | QKV-packed F32-vs-FP64=({worst_qkv_f32_fwd:.2e}/{worst_qkv_f32_dqkv:.2e}/{worst_qkv_f32_dw:.2e}) AMP-BF16-vs-W34C=({worst_qkv_bf16_fwd:.2e}/{worst_qkv_bf16_dqkv:.2e}/{worst_qkv_bf16_dw:.2e}) pure-BF16={worst_qkv_pure:.2e} FD={worst_qkv_fd:.2e}"
        );
    }

    #[test]
    fn wave35b_full_v4_model_parity_and_5step_adamw() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();

        let mut worst_fp32_pol = 0.0f32;
        let mut worst_fp32_grad = 0.0f32;
        let mut worst_amp_pol = 0.0f32;
        let mut worst_amp_grad = 0.0f32;
        let mut worst_pure_pol = 0.0f32;

        // 1. Full V4Model parity (FP32, AMP-BF16, pure Cuda<bf16>) across static & smolgen, N={16,32,64}
        for &has_smolgen in &[false, true] {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let model_f32 = V4Model::<AdCuda>::new(cfg, &device);
            let model_amp = model_f32.clone().with_amp_bf16(true);
            let model_bf = V4Model::<CudaBf16>::new(cfg, &device);

            for &n in &[16usize, 32, 64] {
                let b = 2usize;
                let a = 8usize;
                let seed = 35_600 + n as u64 + u64::from(has_smolgen) * 97;
                let mut rng = SplitMix64::new(seed);
                let ent_d = rand_vec(b * n * cfg.entity_dim, seed + 1, 0.8);
                let mut mask_d = vec![1.0f32; b * n];
                mask_d[n - 1] = 0.0;
                let codes_d: Vec<i32> = (0..b * n * n)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let goal_d = rand_vec(b * cfg.goal_dim, seed + 2, 0.6);
                let act_d = rand_vec(b * a * cfg.action_dim, seed + 3, 0.6);
                let ai_d: Vec<i32> = (0..b * a).map(|k| (k % n) as i32).collect();
                let ti_d: Vec<i32> = (0..b * a).map(|k| ((k + 1) % n) as i32).collect();

                let mk_ad = || {
                    (
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), &device),
                        Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdCuda, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), &device)),
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                    )
                };

                // FP32 mode=0 vs mode=3
                set_all_kernel_switches(true, true, true, true);
                set_wave35b_packed_mode(0);
                let (e, m, c, g, ac, ai, ti) = mk_ad();
                let o0 = model_f32.forward(e, m, c, g, ac, ai, ti);
                let g0 = (o0.policy_q.policy_logits.clone().mean() + o0.value.hl_logits.clone().mean()).backward();
                let p0 = o0.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
                let qkv_g0 = model_f32.layers[0].qkv.weight.grad(&g0).unwrap().into_data().to_vec::<f32>().unwrap();
                let gu_g0 = model_f32.layers[0].gate_up.weight.grad(&g0).unwrap().into_data().to_vec::<f32>().unwrap();
                let enc_g0 = model_f32.enc_linear.weight.grad(&g0).unwrap().into_data().to_vec::<f32>().unwrap();

                for mode in [1u8, 2, 3] {
                    set_wave35b_packed_mode(mode);
                    let (e, m, c, g, ac, ai, ti) = mk_ad();
                    let om = model_f32.forward(e, m, c, g, ac, ai, ti);
                    let gm = (om.policy_q.policy_logits.clone().mean() + om.value.hl_logits.clone().mean()).backward();
                    let pm = om.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
                    let qkv_gm = model_f32.layers[0].qkv.weight.grad(&gm).unwrap().into_data().to_vec::<f32>().unwrap();
                    let gu_gm = model_f32.layers[0].gate_up.weight.grad(&gm).unwrap().into_data().to_vec::<f32>().unwrap();
                    let enc_gm = model_f32.enc_linear.weight.grad(&gm).unwrap().into_data().to_vec::<f32>().unwrap();
                    let ep = max_abs_diff(&p0, &pm);
                    let eg = max_abs_diff(&qkv_g0, &qkv_gm)
                        .max(max_abs_diff(&gu_g0, &gu_gm))
                        .max(max_abs_diff(&enc_g0, &enc_gm));
                    worst_fp32_pol = worst_fp32_pol.max(ep);
                    worst_fp32_grad = worst_fp32_grad.max(eg);
                    assert!(ep < 2e-3 && eg < 2e-3, "W35B FP32 sg={has_smolgen} N={n} mode={mode}: ep={ep:.2e} eg={eg:.2e}");
                }

                // AMP-BF16 mode=0 vs mode=1,2,3
                set_wave35b_packed_mode(0);
                let (e, m, c, g, ac, ai, ti) = mk_ad();
                let oa0 = model_amp.forward(e, m, c, g, ac, ai, ti);
                let ga0 = (oa0.policy_q.policy_logits.clone().mean() + oa0.value.hl_logits.clone().mean()).backward();
                let pa0 = oa0.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
                let qkv_ga0 = model_amp.layers[0].qkv.weight.grad(&ga0).unwrap().into_data().to_vec::<f32>().unwrap();
                let gu_ga0 = model_amp.layers[0].gate_up.weight.grad(&ga0).unwrap().into_data().to_vec::<f32>().unwrap();
                let enc_ga0 = model_amp.enc_linear.weight.grad(&ga0).unwrap().into_data().to_vec::<f32>().unwrap();

                for mode in [1u8, 2, 3] {
                    set_wave35b_packed_mode(mode);
                    let (e, m, c, g, ac, ai, ti) = mk_ad();
                    let oam = model_amp.forward(e, m, c, g, ac, ai, ti);
                    let gam = (oam.policy_q.policy_logits.clone().mean() + oam.value.hl_logits.clone().mean()).backward();
                    let pam = oam.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
                    let qkv_gam = model_amp.layers[0].qkv.weight.grad(&gam).unwrap().into_data().to_vec::<f32>().unwrap();
                    let gu_gam = model_amp.layers[0].gate_up.weight.grad(&gam).unwrap().into_data().to_vec::<f32>().unwrap();
                    let enc_gam = model_amp.enc_linear.weight.grad(&gam).unwrap().into_data().to_vec::<f32>().unwrap();
                    let ep = max_abs_diff(&pa0, &pam);
                    let eg = max_abs_diff(&qkv_ga0, &qkv_gam)
                        .max(max_abs_diff(&gu_ga0, &gu_gam))
                        .max(max_abs_diff(&enc_ga0, &enc_gam));
                    worst_amp_pol = worst_amp_pol.max(ep);
                    worst_amp_grad = worst_amp_grad.max(eg);
                    assert!(ep < 2e-2 && eg < 2e-2, "W35B AMP-BF16 sg={has_smolgen} N={n} mode={mode}: ep={ep:.2e} eg={eg:.2e}");
                }

                // Pure Cuda<bf16, i32> mode=0 vs mode=3
                let run_pure = |mode: u8| {
                    set_all_kernel_switches(true, true, true, true);
                    set_wave35b_packed_mode(mode);
                    let eb = Tensor::<CudaBf16, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), (&device, DType::BF16));
                    let mb = Tensor::<CudaBf16, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), (&device, DType::BF16));
                    let cb = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                    let gb = Some(Tensor::<CudaBf16, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), (&device, DType::BF16)));
                    let acb = Tensor::<CudaBf16, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), (&device, DType::BF16));
                    let aib = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device);
                    let tib = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device);
                    model_bf.forward(eb, mb, cb, gb, acb, aib, tib)
                        .policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap()
                };
                let ep_bf = max_abs_diff(&run_pure(0), &run_pure(3));
                worst_pure_pol = worst_pure_pol.max(ep_bf);
                assert!(ep_bf < 2e-2, "W35B pure BF16 sg={has_smolgen} N={n}: ep={ep_bf:.2e}");
            }
        }

        // 2. 5-step V4FusedAdamW convergence parity (mode=0 vs mode=3, AMP-BF16, static & smolgen)
        let mut worst_5step_loss = 0.0f32;
        for &has_smolgen in &[false, true] {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let b = 4usize;
            let n = 32usize;
            let a = 8usize;
            let seed = 35_700 + u64::from(has_smolgen) * 41;
            let mut rng = SplitMix64::new(seed);
            let ent = Tensor::<AdCuda, 3>::from_data(TensorData::new(rand_vec(b * n * cfg.entity_dim, seed + 1, 0.5), [b, n, cfg.entity_dim]), &device);
            let mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; b * n], [b, n]), &device);
            let codes = Tensor::<AdCuda, 3, Int>::from_data(
                TensorData::new((0..b * n * n).map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32).collect::<Vec<_>>(), [b, n, n]),
                &device,
            );
            let goal = Tensor::<AdCuda, 2>::from_data(TensorData::new(rand_vec(b * cfg.goal_dim, seed + 2, 0.5), [b, cfg.goal_dim]), &device);
            let act = Tensor::<AdCuda, 3>::from_data(TensorData::new(rand_vec(b * a * cfg.action_dim, seed + 3, 0.5), [b, a, cfg.action_dim]), &device);
            let ai = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..b * a).map(|k| (k % n) as i32).collect::<Vec<_>>(), [b, a]), &device);
            let ti = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..b * a).map(|k| ((k + 2) % n) as i32).collect::<Vec<_>>(), [b, a]), &device);
            let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0 / a as f32; b * a], [b, a]), &device);
            let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; b * a], [b, a]), &device);

            let base_model = V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true);
            let mut m0 = base_model.clone();
            let mut m3 = base_model;
            let mut opt0 = V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.99)));
            let mut opt3 = V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.99)));

            let mut loss0_first = 0.0f32;
            let mut loss3_first = 0.0f32;
            let mut loss0_last = 0.0f32;
            let mut loss3_last = 0.0f32;

            for step in 0..5 {
                set_all_kernel_switches(true, true, true, true);
                set_wave35b_packed_mode(0);
                let o0 = m0.forward(ent.clone(), mask.clone(), codes.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                let l0 = masked_t2_kl_loss(o0.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o0.value.hl_logits.powf_scalar(2.0).mean();
                let l0_v = l0.clone().into_data().to_vec::<f32>().unwrap()[0];
                let g0 = l0.backward();
                m0 = opt0.step(1e-3, m0, g0);

                set_wave35b_packed_mode(3);
                let o3 = m3.forward(ent.clone(), mask.clone(), codes.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                let l3 = masked_t2_kl_loss(o3.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o3.value.hl_logits.powf_scalar(2.0).mean();
                let l3_v = l3.clone().into_data().to_vec::<f32>().unwrap()[0];
                let g3 = l3.backward();
                m3 = opt3.step(1e-3, m3, g3);

                assert!(l0_v.is_finite() && l3_v.is_finite());
                if step == 0 {
                    loss0_first = l0_v;
                    loss3_first = l3_v;
                }
                loss0_last = l0_v;
                loss3_last = l3_v;
                worst_5step_loss = worst_5step_loss.max((l0_v - l3_v).abs());
            }
            assert!(
                loss0_last < loss0_first && loss3_last < loss3_first,
                "W35B 5-step sg={has_smolgen} did not converge: m0 {loss0_first:.4}->{loss0_last:.4} m3 {loss3_first:.4}->{loss3_last:.4}"
            );
            assert!(
                (loss0_last - loss3_last).abs() < 3e-2,
                "W35B 5-step sg={has_smolgen} loss drift: {loss0_last:.4} vs {loss3_last:.4}"
            );
        }

        eprintln!(
            "[Wave35B full V4Model parity] FP32=({worst_fp32_pol:.2e}/{worst_fp32_grad:.2e}) AMP-BF16=({worst_amp_pol:.2e}/{worst_amp_grad:.2e}) pure-BF16={worst_pure_pol:.2e} 5-step-AdamW-loss-diff={worst_5step_loss:.2e}"
        );
    }

    #[ignore = "Wave 35B RTX 5070 Ti 2-run synced A/B benchmark (off vs gate_up vs qkv vs both)"]
    #[test]
    fn wave35b_rtx5070ti_ab_benchmark() {
        use std::fmt::Write as _;
        use std::time::Instant;

        use burn_nn::LinearConfig;

        use crate::v4_burn::{init_linear, linear_forward_3d_impl, linear_split_3d_impl};
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let ba = 16usize;

        // 0. Isolated microbenchmarks: gate_up+SwiGLU and qkv+FlashPairBias at B=512, N=16/32/64
        for &bn in &[16usize, 32, 64] {
            let bs = 512usize;
            let d = 192usize;
            let d_ff = 512usize;
            let h = 6usize;
            let scale = 1.0f32 / 32.0f32.sqrt();
            let mut rng = SplitMix64::new(35_800 + bn as u64);
            let codes: Vec<i32> = (0..bs * bn * bn)
                .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                .collect();

            // Micro A: gate_up + SwiGLU (AMP-BF16 fwd+bwd)
            let lin_gu = init_linear::<AdCuda>(LinearConfig::new(d, 2 * d_ff).with_bias(false), &device);
            let x_gu = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16))
                .require_grad();
            let mut gu_ms = [Vec::with_capacity(12), Vec::with_capacity(12)];
            let run_gu = |packed: bool| {
                set_all_kernel_switches(true, true, true, true);
                set_wave35b_packed_mode(if packed { 3 } else { 0 });
                let o = if packed {
                    let gu = linear_forward_3d_impl(&lin_gu, x_gu.clone(), false, true, true);
                    try_fused_swiglu_packed(gu, d_ff).unwrap()
                } else {
                    let [g, u] = linear_split_3d_impl::<AdCuda, 2>(&lin_gu, x_gu.clone(), false, true, true, d_ff);
                    try_fused_swiglu(g, u).unwrap()
                };
                let _gr = o.sum().backward();
            };
            for &pk in &[false, true] {
                for _ in 0..3 {
                    run_gu(pk);
                }
            }
            for _ in 0..12 {
                for (ci, &pk) in [false, true].iter().enumerate() {
                    AdCuda::sync(&device).expect("pre");
                    let t0 = Instant::now();
                    run_gu(pk);
                    AdCuda::sync(&device).expect("post");
                    gu_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            gu_ms[0].sort_by(|a, b| a.total_cmp(b));
            gu_ms[1].sort_by(|a, b| a.total_cmp(b));
            let m0 = gu_ms[0][gu_ms[0].len() / 2];
            let m1 = gu_ms[1][gu_ms[1].len() / 2];
            eprintln!(
                "[W35B MICRO-GATEUP B=512 N={bn:2}] split={:5.2}/{m0:5.2}ms packed={:5.2}/{m1:5.2}ms ({:.2}x)",
                gu_ms[0][0], gu_ms[1][0], m0 / m1
            );

            // Micro B: qkv + FlashPairBias (AMP-BF16 fwd+bwd)
            let lin_qkv = init_linear::<AdCuda>(LinearConfig::new(d, 3 * d).with_bias(false), &device);
            let x_qkv = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16))
                .require_grad();
            let c_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
            let we_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.05f32; h * 32], [1, h, 32]), &device)
                .require_grad();
            let pad_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.0f32; bs * bn], [bs, bn]), &device);
            let mut qkv_ms = [Vec::with_capacity(12), Vec::with_capacity(12)];
            let run_qkv = |packed: bool| {
                set_all_kernel_switches(true, true, true, true);
                set_wave35b_packed_mode(if packed { 3 } else { 0 });
                let o = if packed {
                    let qkv = linear_forward_3d_impl(&lin_qkv, x_qkv.clone(), false, true, true);
                    try_fused_flash_pair_bias_attn_packed_qkv(qkv, c_t.clone(), we_t.clone(), pad_t.clone(), scale, h, true).unwrap()
                } else {
                    let [q, k, v] = linear_split_3d_impl::<AdCuda, 3>(&lin_qkv, x_qkv.clone(), false, true, true, d);
                    try_fused_flash_pair_bias_attn_bnhd(q, k, v, c_t.clone(), we_t.clone(), pad_t.clone(), scale, h, true).unwrap()
                };
                let _gr = o.sum().backward();
            };
            for &pk in &[false, true] {
                for _ in 0..3 {
                    run_qkv(pk);
                }
            }
            for _ in 0..12 {
                for (ci, &pk) in [false, true].iter().enumerate() {
                    AdCuda::sync(&device).expect("pre");
                    let t0 = Instant::now();
                    run_qkv(pk);
                    AdCuda::sync(&device).expect("post");
                    qkv_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            qkv_ms[0].sort_by(|a, b| a.total_cmp(b));
            qkv_ms[1].sort_by(|a, b| a.total_cmp(b));
            let q0 = qkv_ms[0][qkv_ms[0].len() / 2];
            let q1 = qkv_ms[1][qkv_ms[1].len() / 2];
            eprintln!(
                "[W35B MICRO-QKV+AT B=512 N={bn:2}] split={:5.2}/{q0:5.2}ms packed={:5.2}/{q1:5.2}ms ({:.2}x)",
                qkv_ms[0][0], qkv_ms[1][0], q0 / q1
            );
        }

        // 1. Full Dense V4Model 192x3 AMP-BF16 train+AdamW & pure Cuda<bf16> infer (B=512 & B=1024)
        let modes: &[(&str, u8)] = &[("off", 0), ("gu", 1), ("qkv", 2), ("both", 3)];
        for &bs in &[512usize, 1024] {
            for &has_smolgen in &[false, true] {
                let tag = if has_smolgen { "smolgen" } else { "static" };
                let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);

                for &bn in &[16usize, 32, 64] {
                    let mut rng = SplitMix64::new(35_900 + bs as u64 + bn as u64 + u64::from(has_smolgen) * 73);
                    let codes: Vec<i32> = (0..bs * bn * bn)
                        .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                        .collect();

                    let pair_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes.clone(), [bs, bn, bn]), &device);
                    let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), &device);
                    let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                    let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), &device);
                    let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
                    let ai_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let ti_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                    let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                    let mut models: Vec<V4Model<AdCuda>> = modes
                        .iter()
                        .map(|_| V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true))
                        .collect();
                    let mut optims: Vec<V4FusedAdamW<AdCuda>> = modes
                        .iter()
                        .map(|_| V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995))))
                        .collect();
                    let steps = if bs >= 1024 && bn >= 64 { 8usize } else { 10usize };
                    let mut per_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); modes.len()];

                    let mut run_tr = |ci: usize, mode: u8| {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave35b_packed_mode(mode);
                        let o = models[ci].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grads = l.backward();
                        let m = models[ci].clone();
                        models[ci] = optims[ci].step(1e-3, m, grads);
                    };

                    for (ci, &(_, mode)) in modes.iter().enumerate() {
                        for _ in 0..2 {
                            run_tr(ci, mode);
                        }
                    }
                    for _ in 0..steps {
                        for (ci, &(_, mode)) in modes.iter().enumerate() {
                            AdCuda::sync(&device).expect("pre");
                            let t0 = Instant::now();
                            run_tr(ci, mode);
                            AdCuda::sync(&device).expect("post");
                            per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    let mut line = format!("[W35B V4 TRAIN+ADAMW B={bs:4} {tag:7} N={bn:2}]");
                    let mut base_med = 1.0f64;
                    for (ci, &(name, _)) in modes.iter().enumerate() {
                        let mut v = per_ms[ci].clone();
                        v.sort_by(|a, b| a.total_cmp(b));
                        let med = v[v.len() / 2];
                        if ci == 0 {
                            base_med = med;
                        }
                        let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_med / med);
                    }
                    eprintln!("{line}");

                    // Pure Cuda<bf16> inference A/B (interleaved)
                    let bf_model = V4Model::<CudaBf16>::new(cfg, &device);
                    let pair_b = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                    let ent_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), (&device, DType::BF16));
                    let mask_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                    let goal_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), (&device, DType::BF16));
                    let act_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), (&device, DType::BF16));
                    let ai_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let ti_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);

                    let mut inf_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(12); modes.len()];
                    let run_inf = |mode: u8| {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave35b_packed_mode(mode);
                        let o = bf_model.forward(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), ai_b.clone(), ti_b.clone());
                        let chk = o.value.hl_logits.sum().into_data().convert::<f32>().to_vec::<f32>().unwrap()[0];
                        assert!(chk.is_finite());
                    };
                    for &(_, mode) in modes {
                        for _ in 0..3 {
                            run_inf(mode);
                        }
                    }
                    for _ in 0..12 {
                        for (ci, &(_, mode)) in modes.iter().enumerate() {
                            CudaBf16::sync(&device).expect("pre");
                            let t0 = Instant::now();
                            run_inf(mode);
                            CudaBf16::sync(&device).expect("post");
                            inf_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    let mut line_i = format!("[W35B V4 PURE-BF16   B={bs:4} {tag:7} N={bn:2}]");
                    let mut base_imed = 1.0f64;
                    for (ci, &(name, _)) in modes.iter().enumerate() {
                        let mut v = inf_ms[ci].clone();
                        v.sort_by(|a, b| a.total_cmp(b));
                        let med = v[v.len() / 2];
                        if ci == 0 {
                            base_imed = med;
                        }
                        let _ = write!(line_i, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_imed / med);
                    }
                    eprintln!("{line_i}");
                }
            }
        }
    }

    #[ignore = "Wave 35B separate-process nvidia-smi VRAM probe at B=512 N=64 (set WAVE35B_VRAM_MODE=0..3)"]
    #[test]
    fn wave35b_vram_probe() {
        use std::process::Command;

        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let mode: u8 = std::env::var("WAVE35B_VRAM_MODE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3);
        let has_smolgen = std::env::var("WAVE35B_VRAM_SMOLGEN")
            .ok()
            .map(|s| s == "1" || s == "true")
            .unwrap_or(false);
        let bs = 512usize;
        let bn = 64usize;
        let ba = 16usize;
        let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);

        let query_gpu_mib = || -> (i64, i64) {
            let total = Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .and_then(|s| s.lines().next().and_then(|l| l.trim().parse::<i64>().ok()))
                .unwrap_or(-1);
            let pid_str = std::process::id().to_string();
            let proc_mib = Command::new("nvidia-smi")
                .args(["--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .and_then(|s| {
                    s.lines().find_map(|l| {
                        let mut parts = l.split(',');
                        let p = parts.next()?.trim();
                        let m = parts.next()?.trim();
                        (p == pid_str).then(|| m.parse::<i64>().ok()).flatten()
                    })
                })
                .unwrap_or(-1);
            (total, proc_mib)
        };

        let (base_total, _) = query_gpu_mib();
        set_all_kernel_switches(true, true, true, true);
        set_wave35b_packed_mode(mode);

        let mut rng = SplitMix64::new(35_999);
        let codes: Vec<i32> = (0..bs * bn * bn)
            .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
            .collect();
        let pair_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
        let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), &device);
        let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
        let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), &device);
        let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
        let ai_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
        let ti_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
        let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
        let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

        let mut model = V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true);
        let mut optim = V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995)));
        let mut peak_proc = -1i64;
        let mut peak_total = -1i64;
        for _ in 0..6 {
            let o = model.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
            let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                + o.value.hl_logits.mean()
                + o.policy_q.sibling_q.mean();
            let grads = l.backward();
            model = optim.step(1e-3, model, grads);
            AdCuda::sync(&device).expect("sync");
            let (tot, proc_m) = query_gpu_mib();
            peak_total = peak_total.max(tot);
            peak_proc = peak_proc.max(proc_m);
        }
        eprintln!(
            "[W35B VRAM B=512 N=64 smolgen={has_smolgen} mode={mode}] base_total={base_total} MiB peak_total={peak_total} MiB delta_total={} MiB proc_peak={peak_proc} MiB",
            peak_total - base_total
        );
    }

    /// Exact FP64 CPU reference for fused PairBias attention forward + backward (supporting
    /// tactical 30-bit packed LUT and generic direct buckets, static batch-summed and per-batch
    /// Smolgen `w_eff`, and arbitrary `N <= 64`, `pb <= 64`).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn cpu_fp64_pair_attn_fwd_bwd(
        q_bnhd: &[f32],
        k_bnhd: &[f32],
        v_bnhd: &[f32],
        codes: &[i32],
        w_eff: &[f32],
        pad: &[f32],
        do_bnhd: &[f32],
        b: usize,
        n: usize,
        h: usize,
        pb: usize,
        scale: f32,
        is_tactical: bool,
        weff_per_batch: bool,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let hd = 32usize;
        let d_model = h * hd;
        let mut out = vec![0.0f32; b * n * d_model];
        let mut dq = vec![0.0f32; b * n * d_model];
        let mut dk = vec![0.0f32; b * n * d_model];
        let mut dv = vec![0.0f32; b * n * d_model];
        let b_eff = if weff_per_batch { b } else { 1 };
        let mut d_weff = vec![0.0f64; b_eff * h * pb];

        let packed_lut = if is_tactical {
            build_packed_tactical_lut_u32()
        } else {
            Vec::new()
        };
        let max_code = if is_tactical {
            (PAIR_JOINT_COUNT_TACTICAL as i32) - 1
        } else {
            (pb as i32) - 1
        };

        // Round inputs to bf16 -> f64 so FP64 reference matches BF16 kernel inputs exactly.
        let rbf = |x: f32| f64::from(f32::from(bf16::from_f32(x)));
        let scale64 = f64::from(scale);

        for bi in 0..b {
            for hi in 0..h {
                let we_base = if weff_per_batch {
                    (bi * h + hi) * pb
                } else {
                    hi * pb
                };
                let mut scores = vec![0.0f64; n * n];
                let mut probs = vec![0.0f64; n * n];
                let mut ds = vec![0.0f64; n * n];
                let mut o_head = vec![0.0f64; n * hd];

                // Forward scores + softmax + O = P @ V
                for i in 0..n {
                    let q_off = (bi * n + i) * d_model + hi * hd;
                    let mut row_max = f64::NEG_INFINITY;
                    for j in 0..n {
                        let k_off = (bi * n + j) * d_model + hi * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += rbf(q_bnhd[q_off + d]) * rbf(k_bnhd[k_off + d]);
                        }
                        let raw_c = codes[(bi * n + i) * n + j].clamp(0, max_code) as usize;
                        let pb_val = if is_tactical {
                            let p = packed_lut[raw_c];
                            let mut s = f64::from(w_eff[we_base + (p & 31) as usize])
                                + f64::from(w_eff[we_base + ((p >> 5) & 31) as usize])
                                + f64::from(w_eff[we_base + ((p >> 10) & 31) as usize])
                                + f64::from(w_eff[we_base + ((p >> 15) & 31) as usize])
                                + f64::from(w_eff[we_base + ((p >> 20) & 31) as usize]);
                            if (p >> 30) != 0 {
                                s += f64::from(w_eff[we_base + ((p >> 25) & 31) as usize]);
                            }
                            s
                        } else {
                            f64::from(w_eff[we_base + raw_c])
                        };
                        let sc = dot * scale64 + f64::from(pad[bi * n + j]) + pb_val;
                        scores[i * n + j] = sc;
                        if sc > row_max {
                            row_max = sc;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for j in 0..n {
                        let e = (scores[i * n + j] - row_max).exp();
                        probs[i * n + j] = e;
                        sum_e += e;
                    }
                    let inv = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                    for j in 0..n {
                        probs[i * n + j] *= inv;
                    }
                    let o_off = (bi * n + i) * d_model + hi * hd;
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for j in 0..n {
                            let v_off = (bi * n + j) * d_model + hi * hd;
                            acc += probs[i * n + j] * rbf(v_bnhd[v_off + d]);
                        }
                        o_head[i * hd + d] = acc;
                        out[o_off + d] = acc as f32;
                    }
                }

                // Backward: dP = dO @ V^T, D_i = sum_d O_i * dO_i, dS = P * (dP - D_i)
                for i in 0..n {
                    let do_off = (bi * n + i) * d_model + hi * hd;
                    let mut di = 0.0f64;
                    for d in 0..hd {
                        di += o_head[i * hd + d] * rbf(do_bnhd[do_off + d]);
                    }
                    for j in 0..n {
                        let v_off = (bi * n + j) * d_model + hi * hd;
                        let mut dp = 0.0f64;
                        for d in 0..hd {
                            dp += rbf(do_bnhd[do_off + d]) * rbf(v_bnhd[v_off + d]);
                        }
                        let dsv = probs[i * n + j] * (dp - di);
                        ds[i * n + j] = dsv;

                        let raw_c = codes[(bi * n + i) * n + j].clamp(0, max_code) as usize;
                        if is_tactical {
                            let p = packed_lut[raw_c];
                            d_weff[we_base + (p & 31) as usize] += dsv;
                            d_weff[we_base + ((p >> 5) & 31) as usize] += dsv;
                            d_weff[we_base + ((p >> 10) & 31) as usize] += dsv;
                            d_weff[we_base + ((p >> 15) & 31) as usize] += dsv;
                            d_weff[we_base + ((p >> 20) & 31) as usize] += dsv;
                            if (p >> 30) != 0 {
                                d_weff[we_base + ((p >> 25) & 31) as usize] += dsv;
                            }
                        } else {
                            d_weff[we_base + raw_c] += dsv;
                        }
                    }
                }

                // dQ = (dS @ K) * scale, dK = (dS^T @ Q) * scale, dV = P^T @ dO
                for i in 0..n {
                    let dq_off = (bi * n + i) * d_model + hi * hd;
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for j in 0..n {
                            let k_off = (bi * n + j) * d_model + hi * hd;
                            acc += ds[i * n + j] * rbf(k_bnhd[k_off + d]);
                        }
                        dq[dq_off + d] = (acc * scale64) as f32;
                    }
                }
                for j in 0..n {
                    let dk_off = (bi * n + j) * d_model + hi * hd;
                    for d in 0..hd {
                        let mut acc_k = 0.0f64;
                        let mut acc_v = 0.0f64;
                        for i in 0..n {
                            let q_off = (bi * n + i) * d_model + hi * hd;
                            acc_k += ds[i * n + j] * rbf(q_bnhd[q_off + d]);
                            acc_v += probs[i * n + j] * rbf(do_bnhd[q_off + d]);
                        }
                        dk[dk_off + d] = (acc_k * scale64) as f32;
                        dv[dk_off + d] = acc_v as f32;
                    }
                }
            }
        }

        let d_weff_f32: Vec<f32> = d_weff.into_iter().map(|v| v as f32).collect();
        (out, dq, dk, dv, d_weff_f32)
    }

    #[test]
    fn wave36b_w34c_edge_and_dweff_parity() {
        use burn_core::tensor::FloatDType;

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let hd = 32usize;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let variants: &[(u8, bool)] = &[
            (1, false),
            (2, false),
            (4, false),
            (1, true),
            (2, true),
            (4, true),
        ];

        let mut worst_fp64_qkv = 0.0f32;
        let mut worst_fp64_dw = 0.0f32;
        let mut worst_dweff_only = 0.0f32;
        let mut worst_v2_vs_scalar = 0.0f32;

        // 1. Edge N in {15, 31, 33, 47, 63} x pb in {32 (tactical), 33, 64} x static & Smolgen
        //    with repeated pair buckets + cancellation-sensitive d_weff + d_weff-only backward!
        for &n in &[15usize, 31, 33, 47, 63] {
            let b = 2usize;
            let h = 4usize;
            let d_model = h * hd;
            let seed = 36_400 + (n as u64) * 100;
            let q_d = rand_vec(b * n * d_model, seed + 1, 0.8);
            let k_d = rand_vec(b * n * d_model, seed + 2, 0.8);
            let v_d = rand_vec(b * n * d_model, seed + 3, 0.8);
            // Alternate sign across rows to create cancellation-sensitive d_weff buckets!
            let mut dy_d = rand_vec(b * n * d_model, seed + 4, 1.5);
            for bi in 0..b {
                for i in 0..n {
                    let sign = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
                    let off = (bi * n + i) * d_model;
                    for d in 0..d_model {
                        dy_d[off + d] = dy_d[off + d].abs() * sign + 0.1 * ((d % 3) as f32 - 1.0);
                    }
                }
            }
            let mut pad_d = vec![0.0f32; b * n];
            pad_d[n - 1] = -1e9;
            pad_d[n + n - 1] = -1e9;

            for &(pb, is_tactical) in &[(32usize, true), (33usize, false), (64usize, false)] {
                let mut rng = SplitMix64::new(seed + pb as u64);
                let upper = if is_tactical {
                    PAIR_JOINT_COUNT_TACTICAL as i32
                } else {
                    pb as i32
                };
                // Heavy repeated pair buckets (50% collide on bucket 0 / upper-1, plus OOB clamp tests)
                let codes_d: Vec<i32> = (0..b * n * n)
                    .map(|idx| match idx % 8 {
                        0 | 1 => 0,
                        2 | 3 => upper - 1,
                        4 => -5,
                        5 => upper + 7,
                        _ => (rng.next_u64() % upper as u64) as i32,
                    })
                    .collect();

                for &is_smolgen in &[false, true] {
                    let b_eff = if is_smolgen { b } else { 1 };
                    let weff_d = rand_vec(b_eff * h * pb, seed + pb as u64 + u64::from(is_smolgen) * 19, 0.35);

                    let (_o_ref, dq_ref, dk_ref, dv_ref, dw_ref) = cpu_fp64_pair_attn_fwd_bwd(
                        &q_d,
                        &k_d,
                        &v_d,
                        &codes_d,
                        &weff_d,
                        &pad_d,
                        &dy_d,
                        b,
                        n,
                        h,
                        pb,
                        scale,
                        is_tactical,
                        is_smolgen,
                    );
                    let qkv_mag = dq_ref
                        .iter()
                        .chain(dk_ref.iter())
                        .chain(dv_ref.iter())
                        .map(|v| v.abs())
                        .fold(0.0f32, f32::max);
                    let dw_mag = dw_ref.iter().map(|v| v.abs()).fold(0.0f32, f32::max);

                    type GradQuad = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
                    let mut scalar_res: HashMap<u8, GradQuad> = HashMap::new();

                    for &(hw, v2) in variants {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave34c_switches(true, true);
                        set_wave36b_bwd_switches(hw, v2);

                        // A. Full unpacked backward (dQ, dK, dV, d_weff)
                        let q_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), &device).require_grad();
                        let k_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), &device).require_grad();
                        let v_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), &device).require_grad();
                        let c_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                        let we_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device).require_grad();
                        let p_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                        let dy_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                        let o_t = try_fused_flash_pair_bias_attn_bnhd(
                            q_t.clone().cast(FloatDType::BF16),
                            k_t.clone().cast(FloatDType::BF16),
                            v_t.clone().cast(FloatDType::BF16),
                            c_t.clone(),
                            we_t.clone(),
                            p_t.clone(),
                            scale,
                            h,
                            is_tactical,
                        )
                        .expect("w36b bnhd");
                        let g = (o_t.cast(FloatDType::F32) * dy_t.clone().cast(FloatDType::F32))
                            .sum()
                            .backward();
                        let dq = q_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
                        let dk = k_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
                        let dv = v_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
                        let dw = we_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();

                        let eq = max_abs_diff(&dq, &dq_ref);
                        let ek = max_abs_diff(&dk, &dk_ref);
                        let ev = max_abs_diff(&dv, &dv_ref);
                        let edw = max_abs_diff(&dw, &dw_ref);
                        worst_fp64_qkv = worst_fp64_qkv.max(eq).max(ek).max(ev);
                        worst_fp64_dw = worst_fp64_dw.max(edw);

                        let qkv_tol = 4e-2 * (1.0 + qkv_mag);
                        let dw_tol = 5e-2 * (1.0 + dw_mag);
                        assert!(
                            eq < qkv_tol && ek < qkv_tol && ev < qkv_tol,
                            "W36B FP64 qkv N={n} pb={pb} sg={is_smolgen} hw={hw} v2={v2}: eq={eq:.3e} ek={ek:.3e} ev={ev:.3e} tol={qkv_tol:.2e}"
                        );
                        assert!(
                            edw < dw_tol,
                            "W36B FP64 dweff N={n} pb={pb} sg={is_smolgen} hw={hw} v2={v2}: edw={edw:.3e} tol={dw_tol:.2e}"
                        );

                        if !v2 {
                            scalar_res.insert(hw, (dq.clone(), dk.clone(), dv.clone(), dw.clone()));
                        } else if let Some((sq, sk, sv, sw)) = scalar_res.get(&hw) {
                            let d_v2 = max_abs_diff(&dq, sq)
                                .max(max_abs_diff(&dk, sk))
                                .max(max_abs_diff(&dv, sv))
                                .max(max_abs_diff(&dw, sw));
                            worst_v2_vs_scalar = worst_v2_vs_scalar.max(d_v2);
                            assert!(
                                d_v2 == 0.0,
                                "bf16x2 vs scalar must be bit-exact (N={n} pb={pb} sg={is_smolgen} hw={hw}: diff={d_v2:.3e})"
                            );
                        }

                        // B. Packed QKV backward parity (verifies packed row strides + tail rows!)
                        let mut qkv_d = Vec::with_capacity(b * n * 3 * d_model);
                        for bi in 0..b {
                            for i in 0..n {
                                let off = (bi * n + i) * d_model;
                                qkv_d.extend_from_slice(&q_d[off..off + d_model]);
                                qkv_d.extend_from_slice(&k_d[off..off + d_model]);
                                qkv_d.extend_from_slice(&v_d[off..off + d_model]);
                            }
                        }
                        let qkv_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(qkv_d, [b, n, 3 * d_model]), &device).require_grad();
                        let we_p = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device).require_grad();
                        let op = try_fused_flash_pair_bias_attn_packed_qkv(
                            qkv_t.clone().cast(FloatDType::BF16),
                            c_t.clone(),
                            we_p.clone(),
                            p_t.clone(),
                            scale,
                            h,
                            is_tactical,
                        )
                        .expect("w36b packed");
                        let gp = (op.cast(FloatDType::F32) * dy_t.clone().cast(FloatDType::F32))
                            .sum()
                            .backward();
                        let dqkv_p = qkv_t.grad(&gp).unwrap().into_data().to_vec::<f32>().unwrap();
                        let dw_p = we_p.grad(&gp).unwrap().into_data().to_vec::<f32>().unwrap();
                        let mut dq_p = Vec::with_capacity(dq.len());
                        let mut dk_p = Vec::with_capacity(dk.len());
                        let mut dv_p = Vec::with_capacity(dv.len());
                        for bi in 0..b {
                            for i in 0..n {
                                let off = (bi * n + i) * 3 * d_model;
                                dq_p.extend_from_slice(&dqkv_p[off..off + d_model]);
                                dk_p.extend_from_slice(&dqkv_p[off + d_model..off + 2 * d_model]);
                                dv_p.extend_from_slice(&dqkv_p[off + 2 * d_model..off + 3 * d_model]);
                            }
                        }
                        assert!(
                            max_abs_diff(&dq_p, &dq) == 0.0
                                && max_abs_diff(&dk_p, &dk) == 0.0
                                && max_abs_diff(&dv_p, &dv) == 0.0
                                && max_abs_diff(&dw_p, &dw) < 1e-6,
                            "W36B packed vs unpacked mismatch N={n} pb={pb} sg={is_smolgen} hw={hw} v2={v2}"
                        );

                        // C. d_weff-ONLY backward (`q/k/v` detached -> write_qkv_mask == 0, exercises
                        //    Phase-3 sync_cube barrier when Phase 2 is skipped!)
                        let q_det = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                        let k_det = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                        let v_det = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                        let we_only = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device).require_grad();
                        let o_only = try_fused_flash_pair_bias_attn_bnhd(
                            q_det,
                            k_det,
                            v_det,
                            c_t,
                            we_only.clone(),
                            p_t,
                            scale,
                            h,
                            is_tactical,
                        )
                        .expect("w36b dweff-only");
                        let g_only = (o_only.cast(FloatDType::F32) * dy_t.cast(FloatDType::F32))
                            .sum()
                            .backward();
                        let dw_only = we_only.grad(&g_only).unwrap().into_data().to_vec::<f32>().unwrap();
                        let edw_only = max_abs_diff(&dw_only, &dw);
                        worst_dweff_only = worst_dweff_only.max(edw_only);
                        assert!(
                            edw_only < 1e-5,
                            "W36B dweff-only mismatch N={n} pb={pb} sg={is_smolgen} hw={hw} v2={v2}: diff={edw_only:.3e}"
                        );
                    }
                }
            }
        }
        eprintln!(
            "[Wave36B W34C edge+dweff parity] N={{15,31,33,47,63}} x pb={{32,33,64}} x static/Smolgen x packed/unpacked x dweff-only: vs_FP64 qkv={worst_fp64_qkv:.2e} dweff={worst_fp64_dw:.2e} | dweff_only={worst_dweff_only:.2e} | v2_vs_scalar={worst_v2_vs_scalar:.2e} PASS"
        );
    }

    #[ignore = "Wave 36B RTX 5070 Ti A/B benchmark for W34C Bwd Phase-3 multi-warp d_weff (1/2/4) x bf16x2 I/O"]
    #[test]
    fn wave36b_w34c_bwd_ab_bench() {
        use std::fmt::Write as _;
        use std::time::Instant;

        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig, set_wave36b_adamw_group_size};

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();

        let modes: &[(&str, u8, bool)] = &[
            ("h1_s", 1, false),
            ("h2_s", 2, false),
            ("h4_s", 4, false),
            ("h1_v2", 1, true),
            ("h2_v2", 2, true),
            ("h4_v2", 4, true),
        ];

        // 1. Isolated micro-attn (B=512, H=6, D=32, N={16,32,64}, pb=32 tactical & pb=64 generic)
        for &(ptag, pb, is_tactical, packed) in &[
            ("pb32_unp", 32usize, true, false),
            ("pb32_pck", 32usize, true, true),
            ("pb64_unp", 64usize, false, false),
        ] {
            for &bn in &[16usize, 32, 64] {
                let bs = 512usize;
                let h = 6usize;
                let d = h * 32;
                let scale = 1.0f32 / 32.0f32.sqrt();
                let upper = if is_tactical {
                    PAIR_JOINT_COUNT_TACTICAL as u64
                } else {
                    pb as u64
                };
                let mut rng = SplitMix64::new(36_800 + bn as u64 + pb as u64);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % upper) as i32)
                    .collect();
                let c = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let we = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.05f32; h * pb], [1, h, pb]), &device).require_grad();
                let pad = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.0f32; bs * bn], [bs, bn]), &device);

                let q = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16)).require_grad();
                let k = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16)).require_grad();
                let v = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16)).require_grad();
                let qkv = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * 3 * d], [bs, bn, 3 * d]), (&device, DType::BF16)).require_grad();

                let mut vms: Vec<Vec<f64>> = vec![Vec::with_capacity(14); modes.len()];
                for &(_, hw, v2) in modes {
                    set_all_kernel_switches(true, true, true, true);
                    set_wave34c_switches(true, true);
                    set_wave36b_bwd_switches(hw, v2);
                    for _ in 0..3 {
                        let o = if packed {
                            try_fused_flash_pair_bias_attn_packed_qkv(qkv.clone(), c.clone(), we.clone(), pad.clone(), scale, h, is_tactical).unwrap()
                        } else {
                            try_fused_flash_pair_bias_attn_bnhd(q.clone(), k.clone(), v.clone(), c.clone(), we.clone(), pad.clone(), scale, h, is_tactical).unwrap()
                        };
                        let _g = o.sum().backward();
                    }
                }
                AdCuda::sync(&device).unwrap();
                for _ in 0..14 {
                    for (mi, &(_, hw, v2)) in modes.iter().enumerate() {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave34c_switches(true, true);
                        set_wave36b_bwd_switches(hw, v2);
                        AdCuda::sync(&device).unwrap();
                        let t0 = Instant::now();
                        let o = if packed {
                            try_fused_flash_pair_bias_attn_packed_qkv(qkv.clone(), c.clone(), we.clone(), pad.clone(), scale, h, is_tactical).unwrap()
                        } else {
                            try_fused_flash_pair_bias_attn_bnhd(q.clone(), k.clone(), v.clone(), c.clone(), we.clone(), pad.clone(), scale, h, is_tactical).unwrap()
                        };
                        let _g = o.sum().backward();
                        AdCuda::sync(&device).unwrap();
                        vms[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line = format!("[W36B MICRO {ptag} N={bn:2}]");
                let mut base_med = 1.0f64;
                for (mi, &(name, _, _)) in modes.iter().enumerate() {
                    vms[mi].sort_by(|a, b| a.total_cmp(b));
                    let med = vms[mi][vms[mi].len() / 2];
                    if mi == 0 {
                        base_med = med;
                    }
                    let _ = write!(line, " {name}={:4.2}/{med:4.2}ms({:.2}x)", vms[mi][0], base_med / med);
                }
                eprintln!("{line}");
            }
        }

        // 2. Full V4Model AMP-BF16 train A/B (B=512, N={16,32,64}, static & smolgen; G=1 AdamW fixed)
        set_wave36b_adamw_group_size(1);
        let bs = 512usize;
        let ba = 16usize;
        let full_modes: &[(&str, u8, bool)] = &[
            ("h1_s", 1, false),
            ("h2_s", 2, false),
            ("h4_s", 4, false),
            ("h1_v2", 1, true),
            ("h4_v2", 4, true),
        ];
        for &has_smolgen in &[false, true] {
            let tag = if has_smolgen { "smolgen" } else { "static" };
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            for &bn in &[16usize, 32, 64] {
                let mut rng = SplitMix64::new(36_900 + bn as u64 + u64::from(has_smolgen) * 73);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pair_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), &device);
                let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), &device);
                let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
                let ai_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                let mut models: Vec<V4Model<AdCuda>> = full_modes.iter().map(|_| V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true)).collect();
                let mut optims: Vec<V4FusedAdamW<AdCuda>> = full_modes.iter().map(|_| V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995)))).collect();
                let steps = if bn >= 64 { 8usize } else { 10usize };
                let mut per_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); full_modes.len()];

                for (ci, &(_, hw, v2)) in full_modes.iter().enumerate() {
                    set_all_kernel_switches(true, true, true, true);
                    set_wave34c_switches(true, true);
                    set_wave36b_bwd_switches(hw, v2);
                    for _ in 0..2 {
                        let o = models[ci].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grads = l.backward();
                        let m = models[ci].clone();
                        models[ci] = optims[ci].step(1e-3, m, grads);
                    }
                }
                for _ in 0..steps {
                    for (ci, &(_, hw, v2)) in full_modes.iter().enumerate() {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave34c_switches(true, true);
                        set_wave36b_bwd_switches(hw, v2);
                        AdCuda::sync(&device).unwrap();
                        let t0 = Instant::now();
                        let o = models[ci].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grads = l.backward();
                        let m = models[ci].clone();
                        models[ci] = optims[ci].step(1e-3, m, grads);
                        AdCuda::sync(&device).unwrap();
                        per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line = format!("[W36B V4-BWD {tag:7} N={bn:2} B={bs}]");
                let mut base_med = 1.0f64;
                for (ci, &(name, _, _)) in full_modes.iter().enumerate() {
                    per_ms[ci].sort_by(|a, b| a.total_cmp(b));
                    let med = per_ms[ci][steps / 2];
                    if ci == 0 {
                        base_med = med;
                    }
                    let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", per_ms[ci][0], base_med / med);
                }
                eprintln!("{line}");
            }
        }
        set_wave36b_adamw_group_size(8);
    }

    #[test]
    fn wave38c_mma_fwd_bf16x2_parity() {
        use burn_core::tensor::FloatDType;

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        let hd = 32usize;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let modes: &[(&str, bool)] = &[("base", false), ("c2", true)];

        let mut worst_fp64_o = 0.0f32;
        let mut worst_fp64_qkv = 0.0f32;
        let mut worst_fp64_dw = 0.0f32;
        let mut worst_c2_vs_base = 0.0f32;
        let mut worst_dweff_only = 0.0f32;

        for &n in &[15usize, 31, 33, 47, 63, 64] {
            let b = 2usize;
            let h = 6usize;
            let d_model = h * hd;
            let seed = 38_400 + (n as u64) * 100;
            let q_d = rand_vec(b * n * d_model, seed + 1, 0.8);
            let k_d = rand_vec(b * n * d_model, seed + 2, 0.8);
            let v_d = rand_vec(b * n * d_model, seed + 3, 0.8);
            let dy_d = rand_vec(b * n * d_model, seed + 4, 1.2);
            let mut pad_d = vec![0.0f32; b * n];
            pad_d[n - 1] = -1e9;
            pad_d[n + n - 1] = -1e9;

            for &(pb, is_tactical) in &[(32usize, true), (33usize, false), (64usize, false)] {
                let mut rng = SplitMix64::new(seed + pb as u64);
                let upper = if is_tactical {
                    PAIR_JOINT_COUNT_TACTICAL as i32
                } else {
                    pb as i32
                };
                let codes_d: Vec<i32> = (0..b * n * n)
                    .map(|idx| match idx % 10 {
                        0 => 0,
                        1 => upper - 1,
                        2 => -3,
                        3 => upper + 5,
                        _ => (rng.next_u64() % upper as u64) as i32,
                    })
                    .collect();

                for &is_smolgen in &[false, true] {
                    let b_eff = if is_smolgen { b } else { 1 };
                    let weff_d = rand_vec(b_eff * h * pb, seed + pb as u64 + u64::from(is_smolgen) * 31, 0.35);

                    let (o_ref, dq_ref, dk_ref, dv_ref, dw_ref) = cpu_fp64_pair_attn_fwd_bwd(
                        &q_d,
                        &k_d,
                        &v_d,
                        &codes_d,
                        &weff_d,
                        &pad_d,
                        &dy_d,
                        b,
                        n,
                        h,
                        pb,
                        scale,
                        is_tactical,
                        is_smolgen,
                    );
                    let o_mag = o_ref.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let qkv_mag = dq_ref
                        .iter()
                        .chain(dk_ref.iter())
                        .chain(dv_ref.iter())
                        .map(|v| v.abs())
                        .fold(0.0f32, f32::max);
                    let dw_mag = dw_ref.iter().map(|v| v.abs()).fold(0.0f32, f32::max);

                    type OutGradFive = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
                    let mut base_unp: Option<OutGradFive> = None;

                    for &(mname, fwd_v2) in modes {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave34c_switches(true, true);
                        set_wave36b_bwd_switches(4, true);
                        set_wave38c_fwd_bf16x2_io(fwd_v2);

                        // A. Unpacked fwd+bwd
                        let q_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), &device).require_grad();
                        let k_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), &device).require_grad();
                        let v_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), &device).require_grad();
                        let c_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device);
                        let we_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device).require_grad();
                        let p_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                        let dy_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                        let o_t = try_fused_flash_pair_bias_attn_bnhd(
                            q_t.clone().cast(FloatDType::BF16),
                            k_t.clone().cast(FloatDType::BF16),
                            v_t.clone().cast(FloatDType::BF16),
                            c_t.clone(),
                            we_t.clone(),
                            p_t.clone(),
                            scale,
                            h,
                            is_tactical,
                        )
                        .expect("w38c bnhd");
                        let o_v = o_t.clone().cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap();
                        let g = (o_t.cast(FloatDType::F32) * dy_t.clone().cast(FloatDType::F32))
                            .sum()
                            .backward();
                        let dq = q_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
                        let dk = k_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
                        let dv = v_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();
                        let dw = we_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap();

                        let eo = max_abs_diff(&o_v, &o_ref);
                        let eq = max_abs_diff(&dq, &dq_ref);
                        let ek = max_abs_diff(&dk, &dk_ref);
                        let ev = max_abs_diff(&dv, &dv_ref);
                        let edw = max_abs_diff(&dw, &dw_ref);
                        worst_fp64_o = worst_fp64_o.max(eo);
                        worst_fp64_qkv = worst_fp64_qkv.max(eq).max(ek).max(ev);
                        worst_fp64_dw = worst_fp64_dw.max(edw);

                        assert!(eo < 3e-2 * (1.0 + o_mag), "W38C FP64 out {mname} N={n} pb={pb} sg={is_smolgen}: {eo:.3e}");
                        let qkv_tol = 4e-2 * (1.0 + qkv_mag);
                        let dw_tol = 5e-2 * (1.0 + dw_mag);
                        assert!(eq < qkv_tol && ek < qkv_tol && ev < qkv_tol, "W38C FP64 qkv {mname} N={n} pb={pb} sg={is_smolgen}");
                        assert!(edw < dw_tol, "W38C FP64 dw {mname} N={n} pb={pb} sg={is_smolgen}: {edw:.3e}");

                        if let Some((bo, bq, bk, bv, bw)) = base_unp.as_ref() {
                            let d = max_abs_diff(&o_v, bo)
                                .max(max_abs_diff(&dq, bq))
                                .max(max_abs_diff(&dk, bk))
                                .max(max_abs_diff(&dv, bv))
                                .max(max_abs_diff(&dw, bw));
                            worst_c2_vs_base = worst_c2_vs_base.max(d);
                            assert!(
                                d == 0.0,
                                "W38C {mname} vs base must be bit-exact (0.00e0) for N={n} pb={pb} sg={is_smolgen}: diff={d:.3e}"
                            );
                        } else {
                            base_unp = Some((o_v.clone(), dq.clone(), dk.clone(), dv.clone(), dw.clone()));
                        }

                        // B. Packed QKV parity (forward + backward)
                        let mut qkv_d = Vec::with_capacity(b * n * 3 * d_model);
                        for bi in 0..b {
                            for i in 0..n {
                                let off = (bi * n + i) * d_model;
                                qkv_d.extend_from_slice(&q_d[off..off + d_model]);
                                qkv_d.extend_from_slice(&k_d[off..off + d_model]);
                                qkv_d.extend_from_slice(&v_d[off..off + d_model]);
                            }
                        }
                        let qkv_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(qkv_d, [b, n, 3 * d_model]), &device).require_grad();
                        let we_p = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device).require_grad();
                        let op = try_fused_flash_pair_bias_attn_packed_qkv(
                            qkv_t.clone().cast(FloatDType::BF16),
                            c_t.clone(),
                            we_p.clone(),
                            p_t.clone(),
                            scale,
                            h,
                            is_tactical,
                        )
                        .expect("w38c packed");
                        let op_v = op.clone().cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap();
                        let gp = (op.cast(FloatDType::F32) * dy_t.clone().cast(FloatDType::F32))
                            .sum()
                            .backward();
                        let dqkv_p = qkv_t.grad(&gp).unwrap().into_data().to_vec::<f32>().unwrap();
                        let dw_p = we_p.grad(&gp).unwrap().into_data().to_vec::<f32>().unwrap();
                        let mut dq_p = Vec::with_capacity(dq.len());
                        let mut dk_p = Vec::with_capacity(dk.len());
                        let mut dv_p = Vec::with_capacity(dv.len());
                        for bi in 0..b {
                            for i in 0..n {
                                let off = (bi * n + i) * 3 * d_model;
                                dq_p.extend_from_slice(&dqkv_p[off..off + d_model]);
                                dk_p.extend_from_slice(&dqkv_p[off + d_model..off + 2 * d_model]);
                                dv_p.extend_from_slice(&dqkv_p[off + 2 * d_model..off + 3 * d_model]);
                            }
                        }
                        assert!(
                            max_abs_diff(&op_v, &o_v) == 0.0
                                && max_abs_diff(&dq_p, &dq) == 0.0
                                && max_abs_diff(&dk_p, &dk) == 0.0
                                && max_abs_diff(&dv_p, &dv) == 0.0
                                && max_abs_diff(&dw_p, &dw) < 1e-6,
                            "W38C packed vs unpacked mismatch {mname} N={n} pb={pb} sg={is_smolgen}"
                        );

                        // C. d_weff-only backward
                        let q_det = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                        let k_det = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                        let v_det = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_model]), (&device, DType::BF16));
                        let we_only = Tensor::<AdCuda, 3>::from_data(TensorData::new(weff_d.clone(), [b_eff, h, pb]), &device).require_grad();
                        let o_only = try_fused_flash_pair_bias_attn_bnhd(
                            q_det,
                            k_det,
                            v_det,
                            c_t,
                            we_only.clone(),
                            p_t,
                            scale,
                            h,
                            is_tactical,
                        )
                        .expect("w38c dweff-only");
                        let g_only = (o_only.cast(FloatDType::F32) * dy_t.cast(FloatDType::F32))
                            .sum()
                            .backward();
                        let dw_only = we_only.grad(&g_only).unwrap().into_data().to_vec::<f32>().unwrap();
                        let edw_only = max_abs_diff(&dw_only, &dw);
                        worst_dweff_only = worst_dweff_only.max(edw_only);
                        assert!(
                            edw_only < 1e-5,
                            "W38C dweff-only mismatch {mname} N={n} pb={pb} sg={is_smolgen}: {edw_only:.3e}"
                        );
                    }
                }
            }
        }

        eprintln!(
            "[Wave38C MMA fwd bf16x2 parity] N={{15,31,33,47,63,64}} x pb={{32,33,64}} x static/Smolgen x packed/unpacked x dweff-only: vs_FP64 out={worst_fp64_o:.2e} qkv={worst_fp64_qkv:.2e} dw={worst_fp64_dw:.2e} | c2_vs_base={worst_c2_vs_base:.2e} | dweff_only={worst_dweff_only:.2e} PASS"
        );
    }

    #[ignore = "Wave 38C 2-run synced solo RTX 5070 Ti interleaved A/B benchmark (baseline scalar vs C2 bf16x2 fwd)"]
    #[test]
    fn wave38c_rtx5070ti_ab_bench() {
        use std::fmt::Write as _;
        use std::time::Instant;

        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};

        let _guard = SwitchGuard::new();
        let device = CudaDevice::default();
        // Lock Burn 0.21's global DeviceSettingsRegistry on CudaDevice(0) to F32 before any
        // `Cuda<bf16, i32>` tensor runs (matching `wave31b`/`wave35b` and real training procs).
        let _init_f32_registry = Tensor::<AdCuda, 1>::zeros([1], &device);

        let modes: &[(&str, bool)] = &[("base", false), ("c2", true)];

        for run in 1..=2usize {
            eprintln!("========== WAVE 38C A/B RUN {run}/2 ==========");

            // 1. Isolated micro-attn: fwd-only (pure BF16) + fwd+bwd (grads consumed!)
            for &(ptag, pb, is_tactical, packed) in &[
                ("pb32_unp", 32usize, true, false),
                ("pb32_pck", 32usize, true, true),
                ("pb64_unp", 64usize, false, false),
            ] {
                for &bn in &[32usize, 64] {
                    let bs = 512usize;
                    let h = 6usize;
                    let d = h * 32;
                    let scale = 1.0f32 / 32.0f32.sqrt();
                    let upper = if is_tactical {
                        PAIR_JOINT_COUNT_TACTICAL as u64
                    } else {
                        pb as u64
                    };
                    let mut rng = SplitMix64::new(38_800 + bn as u64 + pb as u64 + run as u64);
                    let codes: Vec<i32> = (0..bs * bn * bn)
                        .map(|_| (rng.next_u64() % upper) as i32)
                        .collect();

                    // 1a. Fwd-only pure BF16 (`CudaBf16`)
                    let c_i = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes.clone(), [bs, bn, bn]), &device);
                    let we_i = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.05f32; h * pb], [1, h, pb]), (&device, DType::BF16));
                    let pad_i = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                    let q_i = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16));
                    let k_i = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16));
                    let v_i = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16));
                    let qkv_i = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * 3 * d], [bs, bn, 3 * d]), (&device, DType::BF16));

                    let iters = 15usize;
                    let mut fwd_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(iters); modes.len()];
                    for &(_, fv2) in modes {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave34c_switches(true, true);
                        set_wave36b_bwd_switches(4, true);
                        set_wave38c_fwd_bf16x2_io(fv2);
                        for _ in 0..3 {
                            let o = if packed {
                                try_fused_flash_pair_bias_attn_packed_qkv(qkv_i.clone(), c_i.clone(), we_i.clone(), pad_i.clone(), scale, h, is_tactical).unwrap()
                            } else {
                                try_fused_flash_pair_bias_attn_bnhd(q_i.clone(), k_i.clone(), v_i.clone(), c_i.clone(), we_i.clone(), pad_i.clone(), scale, h, is_tactical).unwrap()
                            };
                            let _ = o.dims();
                        }
                    }
                    CudaBf16::sync(&device).unwrap();
                    for _ in 0..iters {
                        for (mi, &(_, fv2)) in modes.iter().enumerate() {
                            set_wave38c_fwd_bf16x2_io(fv2);
                            CudaBf16::sync(&device).unwrap();
                            let t0 = Instant::now();
                            let o = if packed {
                                try_fused_flash_pair_bias_attn_packed_qkv(qkv_i.clone(), c_i.clone(), we_i.clone(), pad_i.clone(), scale, h, is_tactical).unwrap()
                            } else {
                                try_fused_flash_pair_bias_attn_bnhd(q_i.clone(), k_i.clone(), v_i.clone(), c_i.clone(), we_i.clone(), pad_i.clone(), scale, h, is_tactical).unwrap()
                            };
                            CudaBf16::sync(&device).unwrap();
                            fwd_ms[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                            std::hint::black_box(o);
                        }
                    }
                    let mut line = format!("[R{run} MICRO-FWD {ptag} N={bn:2}]");
                    let mut base_med = 1.0f64;
                    for (mi, &(name, _)) in modes.iter().enumerate() {
                        fwd_ms[mi].sort_by(|a, b| a.total_cmp(b));
                        let med = fwd_ms[mi][iters / 2];
                        if mi == 0 {
                            base_med = med;
                        }
                        let _ = write!(line, " {name}={:4.2}/{med:4.2}ms({:.3}x)", fwd_ms[mi][0], base_med / med);
                    }
                    eprintln!("{line}");

                    // 1b. Fwd+Bwd (`AdCuda`, grads explicitly consumed!)
                    let c = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                    let we = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.05f32; h * pb], [1, h, pb]), &device).require_grad();
                    let pad = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.0f32; bs * bn], [bs, bn]), &device);
                    let q = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16)).require_grad();
                    let k = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16)).require_grad();
                    let v = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d], [bs, bn, d]), (&device, DType::BF16)).require_grad();
                    let qkv = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * 3 * d], [bs, bn, 3 * d]), (&device, DType::BF16)).require_grad();

                    let mut fb_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(iters); modes.len()];
                    for &(_, fv2) in modes {
                        set_wave38c_fwd_bf16x2_io(fv2);
                        for _ in 0..3 {
                            let o = if packed {
                                try_fused_flash_pair_bias_attn_packed_qkv(qkv.clone(), c.clone(), we.clone(), pad.clone(), scale, h, is_tactical).unwrap()
                            } else {
                                try_fused_flash_pair_bias_attn_bnhd(q.clone(), k.clone(), v.clone(), c.clone(), we.clone(), pad.clone(), scale, h, is_tactical).unwrap()
                            };
                            let g = o.sum().backward();
                            let dw = we.grad(&g).unwrap();
                            std::hint::black_box(dw);
                        }
                    }
                    AdCuda::sync(&device).unwrap();
                    for _ in 0..iters {
                        for (mi, &(_, fv2)) in modes.iter().enumerate() {
                            set_wave38c_fwd_bf16x2_io(fv2);
                            AdCuda::sync(&device).unwrap();
                            let t0 = Instant::now();
                            let o = if packed {
                                try_fused_flash_pair_bias_attn_packed_qkv(qkv.clone(), c.clone(), we.clone(), pad.clone(), scale, h, is_tactical).unwrap()
                            } else {
                                try_fused_flash_pair_bias_attn_bnhd(q.clone(), k.clone(), v.clone(), c.clone(), we.clone(), pad.clone(), scale, h, is_tactical).unwrap()
                            };
                            let g = o.sum().backward();
                            let dw = we.grad(&g).unwrap();
                            let dq_g = if packed { qkv.grad(&g).unwrap() } else { q.grad(&g).unwrap() };
                            AdCuda::sync(&device).unwrap();
                            fb_ms[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                            std::hint::black_box((dw, dq_g));
                        }
                    }
                    let mut line = format!("[R{run} MICRO-F+B {ptag} N={bn:2}]");
                    let mut base_med = 1.0f64;
                    for (mi, &(name, _)) in modes.iter().enumerate() {
                        fb_ms[mi].sort_by(|a, b| a.total_cmp(b));
                        let med = fb_ms[mi][iters / 2];
                        if mi == 0 {
                            base_med = med;
                        }
                        let _ = write!(line, " {name}={:4.2}/{med:4.2}ms({:.3}x)", fb_ms[mi][0], base_med / med);
                    }
                    eprintln!("{line}");
                }
            }

            // 2. Full V4Model 192x3 B=512 A=16 AMP-BF16 train & pure-BF16 infer (static & smolgen, N={16,32,64})
            let bs = 512usize;
            let ba = 16usize;
            for &has_smolgen in &[false, true] {
                let tag = if has_smolgen { "smolgen" } else { "static" };
                let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
                for &bn in &[16usize, 32, 64] {
                    let mut rng = SplitMix64::new(38_900 + bn as u64 + u64::from(has_smolgen) * 73 + run as u64);
                    let codes: Vec<i32> = (0..bs * bn * bn)
                        .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                        .collect();

                    // 2a. Train step (grads consumed via V4FusedAdamW::step)
                    let pair_t = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes.clone(), [bs, bn, bn]), &device);
                    let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), &device);
                    let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                    let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), &device);
                    let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
                    let ai_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let ti_t = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                    let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                    let mut models: Vec<V4Model<AdCuda>> = modes.iter().map(|_| V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true)).collect();
                    let mut optims: Vec<V4FusedAdamW<AdCuda>> = modes.iter().map(|_| V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995)))).collect();
                    let steps = if bn >= 64 { 9usize } else { 11usize };
                    let mut tr_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); modes.len()];

                    for (ci, &(_, fv2)) in modes.iter().enumerate() {
                        set_all_kernel_switches(true, true, true, true);
                        set_wave34c_switches(true, true);
                        set_wave36b_bwd_switches(4, true);
                        set_wave38c_fwd_bf16x2_io(fv2);
                        for _ in 0..2 {
                            let o = models[ci].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                            let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                + o.value.hl_logits.mean()
                                + o.policy_q.sibling_q.mean();
                            let grads = l.backward();
                            let m = models[ci].clone();
                            models[ci] = optims[ci].step(1e-3, m, grads);
                        }
                    }
                    for _ in 0..steps {
                        for (ci, &(_, fv2)) in modes.iter().enumerate() {
                            set_wave38c_fwd_bf16x2_io(fv2);
                            AdCuda::sync(&device).unwrap();
                            let t0 = Instant::now();
                            let o = models[ci].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                            let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                + o.value.hl_logits.mean()
                                + o.policy_q.sibling_q.mean();
                            let grads = l.backward();
                            let m = models[ci].clone();
                            models[ci] = optims[ci].step(1e-3, m, grads);
                            AdCuda::sync(&device).unwrap();
                            tr_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    let mut line = format!("[R{run} V4-TRAIN {tag:7} N={bn:2} B={bs}]");
                    let mut base_med = 1.0f64;
                    for (ci, &(name, _)) in modes.iter().enumerate() {
                        tr_ms[ci].sort_by(|a, b| a.total_cmp(b));
                        let med = tr_ms[ci][steps / 2];
                        if ci == 0 {
                            base_med = med;
                        }
                        let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.3}x)", tr_ms[ci][0], base_med / med);
                    }
                    eprintln!("{line}");

                    // 2b. Pure-BF16 inference (`CudaBf16`)
                    let bf_model = models[0].valid().cast_to_bf16_inference(&device);
                    let pair_bf = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                    let ent_bf = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), (&device, DType::BF16));
                    let mask_bf = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                    let goal_bf = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), (&device, DType::BF16));
                    let act_bf = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), (&device, DType::BF16));
                    let ai_bf = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let ti_bf = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);

                    let inf_iters = 13usize;
                    let mut inf_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(inf_iters); modes.len()];
                    for &(_, fv2) in modes {
                        set_wave38c_fwd_bf16x2_io(fv2);
                        for _ in 0..3 {
                            let o = bf_model.forward(ent_bf.clone(), mask_bf.clone(), pair_bf.clone(), Some(goal_bf.clone()), act_bf.clone(), ai_bf.clone(), ti_bf.clone());
                            std::hint::black_box(o.policy_q.policy_logits);
                        }
                    }
                    CudaBf16::sync(&device).unwrap();
                    for _ in 0..inf_iters {
                        for (ci, &(_, fv2)) in modes.iter().enumerate() {
                            set_wave38c_fwd_bf16x2_io(fv2);
                            CudaBf16::sync(&device).unwrap();
                            let t0 = Instant::now();
                            let o = bf_model.forward(ent_bf.clone(), mask_bf.clone(), pair_bf.clone(), Some(goal_bf.clone()), act_bf.clone(), ai_bf.clone(), ti_bf.clone());
                            CudaBf16::sync(&device).unwrap();
                            inf_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                            std::hint::black_box(o.policy_q.policy_logits);
                        }
                    }
                    let mut line = format!("[R{run} V4-INFER {tag:7} N={bn:2} B={bs}]");
                    let mut base_med = 1.0f64;
                    for (ci, &(name, _)) in modes.iter().enumerate() {
                        inf_ms[ci].sort_by(|a, b| a.total_cmp(b));
                        let med = inf_ms[ci][inf_iters / 2];
                        if ci == 0 {
                            base_med = med;
                        }
                        let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.3}x)", inf_ms[ci][0], base_med / med);
                    }
                    eprintln!("{line}");
                }
            }
        }
    }
}
