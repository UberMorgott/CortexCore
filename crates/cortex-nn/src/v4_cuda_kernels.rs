//! Wave 20: Custom fused CubeCL `#[cube]` CUDA kernels for `V4Model` with asynchronous
//! `burn-fusion` stream submission and exact analytic `burn-autodiff` `Backward` passes.
//!
//! Dispatched via zero-overhead `TypeId::of::<B>()` for both `Autodiff<Cuda>` (training)
//! and `Cuda` (`.valid()` inference), leaving `NdArray`/`Wgpu` fallbacks untouched.

use core::any::{Any, TypeId};
#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};

use burn_autodiff::Autodiff;
use burn_autodiff::checkpoint::base::Checkpointer;
use burn_autodiff::checkpoint::strategy::NoCheckpointing;
use burn_autodiff::grads::Gradients;
use burn_autodiff::ops::{Backward, Ops, OpsKind};
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Tensor, TensorPrimitive};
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

#[cfg(test)]
static ENABLE_FUSED_SOFTMAX: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_FUSED_RMSNORM: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static ENABLE_FUSED_SWIGLU: AtomicBool = AtomicBool::new(true);

#[cfg(test)]
pub(crate) fn set_kernel_switches(softmax: bool, rmsnorm: bool, swiglu: bool) {
    ENABLE_FUSED_SOFTMAX.store(softmax, Ordering::Relaxed);
    ENABLE_FUSED_RMSNORM.store(rmsnorm, Ordering::Relaxed);
    ENABLE_FUSED_SWIGLU.store(swiglu, Ordering::Relaxed);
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

/// Attempts fused CUDA `V4RmsNorm(x: [B, N, D], gamma: [D], eps)`.
#[inline]
pub(crate) fn try_fused_rmsnorm<B: Backend>(
    x: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 1>)> {
    if !rmsnorm_enabled() {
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
// Kernel #3: Fused SwiGLU `silu(gate) * up` (fwd + bwd, 128-bit Vector<f32, N>)
// ============================================================================

#[cube(launch_unchecked)]
fn swiglu_fwd_kernel<N: Size>(
    gate: &Array<Vector<f32, N>>,
    up: &Array<Vector<f32, N>>,
    out: &mut Array<Vector<f32, N>>,
    len_vec: usize,
) {
    let idx = ABSOLUTE_POS;
    if idx >= len_vec {
        terminate!();
    }
    let g = gate[idx];
    let one = Vector::new(1.0_f32);
    let s = one / (one + (Vector::new(0.0_f32) - g).exp());
    out[idx] = g * s * up[idx];
}

#[cube(launch_unchecked)]
fn swiglu_bwd_2_kernel<N: Size>(
    gate: &Array<Vector<f32, N>>,
    up: &Array<Vector<f32, N>>,
    dy: &Array<Vector<f32, N>>,
    d_gate: &mut Array<Vector<f32, N>>,
    d_up: &mut Array<Vector<f32, N>>,
    len_vec: usize,
) {
    let idx = ABSOLUTE_POS;
    if idx >= len_vec {
        terminate!();
    }
    let g = gate[idx];
    let u = up[idx];
    let d = dy[idx];
    let one = Vector::new(1.0_f32);
    let s = one / (one + (Vector::new(0.0_f32) - g).exp());
    d_gate[idx] = d * u * s * (one + g * (one - s));
    d_up[idx] = d * g * s;
}

#[cube(launch_unchecked)]
fn swiglu_bwd_gate_kernel<N: Size>(
    gate: &Array<Vector<f32, N>>,
    up: &Array<Vector<f32, N>>,
    dy: &Array<Vector<f32, N>>,
    d_gate: &mut Array<Vector<f32, N>>,
    len_vec: usize,
) {
    let idx = ABSOLUTE_POS;
    if idx >= len_vec {
        terminate!();
    }
    let g = gate[idx];
    let one = Vector::new(1.0_f32);
    let s = one / (one + (Vector::new(0.0_f32) - g).exp());
    d_gate[idx] = dy[idx] * up[idx] * s * (one + g * (one - s));
}

#[cube(launch_unchecked)]
fn swiglu_bwd_up_kernel<N: Size>(
    gate: &Array<Vector<f32, N>>,
    dy: &Array<Vector<f32, N>>,
    d_up: &mut Array<Vector<f32, N>>,
    len_vec: usize,
) {
    let idx = ABSOLUTE_POS;
    if idx >= len_vec {
        terminate!();
    }
    let g = gate[idx];
    let one = Vector::new(1.0_f32);
    let s = one / (one + (Vector::new(0.0_f32) - g).exp());
    d_up[idx] = dy[idx] * g * s;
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
        let shape = self.out.shape.clone();
        let len = shape.num_elements();
        let out = empty_device_contiguous_dtype(
            gate.client.clone(),
            gate.device.clone(),
            shape,
            DType::F32,
        );
        if len > 0 {
            let vec_size: VectorSize = if len.is_multiple_of(4) { 4 } else { 1 };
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
        let shape = self.gate.shape.clone();
        let len = shape.num_elements();
        let vec_size: VectorSize = if len.is_multiple_of(4) { 4 } else { 1 };
        let len_vec = len / vec_size as usize;
        let cube_dim = CubeDim::new_1d(256);
        let cube_count = CubeCount::Static(len_vec.div_ceil(256) as u32, 1, 1);

        match (&self.d_gate, &self.d_up) {
            (Some(dg_ir), Some(du_ir)) => {
                let d_gate = empty_device_contiguous_dtype(
                    gate.client.clone(),
                    gate.device.clone(),
                    shape.clone(),
                    DType::F32,
                );
                let d_up = empty_device_contiguous_dtype(
                    gate.client.clone(),
                    gate.device.clone(),
                    shape,
                    DType::F32,
                );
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
                        );
                    }
                }
                handles.register_float_tensor::<InnerCuda>(&dg_ir.id, d_gate);
                handles.register_float_tensor::<InnerCuda>(&du_ir.id, d_up);
            }
            (Some(dg_ir), None) => {
                let d_gate = empty_device_contiguous_dtype(
                    gate.client.clone(),
                    gate.device.clone(),
                    shape,
                    DType::F32,
                );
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
                        );
                    }
                }
                handles.register_float_tensor::<InnerCuda>(&dg_ir.id, d_gate);
            }
            (None, Some(du_ir)) => {
                let d_up = empty_device_contiguous_dtype(
                    gate.client.clone(),
                    gate.device.clone(),
                    shape,
                    DType::F32,
                );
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
    let mut streams = OperationStreams::default();
    streams.tensor(&gate);
    streams.tensor(&up);
    let g_ir = gate.into_ir();
    let u_ir = up.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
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
    let mut streams = OperationStreams::default();
    streams.tensor(&gate);
    streams.tensor(&up);
    streams.tensor(&dy);
    let g_ir = gate.into_ir();
    let u_ir = up.into_ir();
    let dy_ir = dy.into_ir();

    let dg_ir =
        need_dg.then(|| TensorIr::uninit(client.create_empty_handle(), shape.clone(), DType::F32));
    let du_ir = need_du.then(|| TensorIr::uninit(client.create_empty_handle(), shape, DType::F32));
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

/// Attempts fused CUDA `silu(gate) * up`.
#[inline]
pub(crate) fn try_fused_swiglu<B: Backend>(
    gate: Tensor<B, 3>,
    up: Tensor<B, 3>,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 3>)> {
    if !swiglu_enabled() {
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
    } else {
        Err((gate, up))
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
            set_kernel_switches(true, true, true);
            Self(g)
        }
    }
    impl Drop for SwitchGuard {
        fn drop(&mut self) {
            set_kernel_switches(true, true, true);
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
                    line.push_str(&format!(" {name}={min_ms:5.2}/{med_ms:5.2}ms"));
                }
                line.push_str(&format!(" | vram={}", vram()));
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
}
