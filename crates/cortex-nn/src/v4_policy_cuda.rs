//! Wave 35C: Custom fused CubeCL `#[cube]` CUDA kernels for `V4Model` outside-trunk hot paths:
//! 1. `try_fused_extract_row0`: zero-overhead `[B, N, D] -> [B, D]` row-0 extraction with
//!    zero-allocation in-place row-0 gradient accumulation (`grads.remove` + `can_mut()`).
//! 2. `try_fused_smolgen_blend`: fused `[B, 2*H]` tanh-gate + dual-basis `[1, H, pb]` blend
//!    (fwd + zero-atomic bwd).
//! 3. `try_fused_gather_pair_add`: deterministic zero-atomic fused dual-gather + add
//!    `act_e + gather(actor_e, actor_idx) + gather(target_e, target_idx)` with sentinel/OOB zero
//!    masking, mixed `act_e=F32, actor_e/target_e=BF16` AMP-BF16 support, and zero-copy `d_act_e`.
//! 4. `try_fused_policy_cross_attn`: rectangular `[B, A, H*32] x [B, N, H*32]` (`A, N <= 64`,
//!    `head_dim == 32`, dual-dtype `{F32, BF16}`, mixed `Q=F32, K/V/O=BF16` AMP-BF16 support,
//!    Blackwell Tensor-Core `mma.m16n8k16` for `BF16` + XOR-swizzled IEEE-FP32 scalar fallback).

use core::any::{Any, TypeId};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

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
type AdFloat = burn_tensor::ops::FloatTensor<AdCuda>;
type CudaBf16 = Cuda<bf16, i32>;

/// Runtime/test A/B switch for Wave 35C kernels:
/// - `0`: off (legacy Burn slice / gather-GEMM / unfused policy cross-attention)
/// - `1`: `extract_row0` (+ `smolgen_blend`) only
/// - `2`: `gather_tokens` + `policy_cross_attn` only
/// - `3`: both (default)
static WAVE35C_MODE: LazyLock<AtomicU8> = LazyLock::new(|| {
    let init = std::env::var("W35C_MODE")
        .ok()
        .and_then(|s| s.parse::<u8>().ok())
        .unwrap_or(3)
        & 3;
    AtomicU8::new(init)
});
static WAVE35C_SMOLGEN_BLEND: LazyLock<AtomicBool> = LazyLock::new(|| {
    let init = std::env::var("W35C_SG_BLEND")
        .ok()
        .map(|s| s != "0")
        .unwrap_or(true);
    AtomicBool::new(init)
});
#[cfg(test)]
static WAVE35C_GATHER_ON: AtomicBool = AtomicBool::new(true);
#[cfg(test)]
static WAVE35C_XATTN_ON: AtomicBool = AtomicBool::new(true);
/// Test-only Wave 39D A/B toggle for 1-warp `bf16x8` rectangular Policy Cross-Attention (`A <= 16`).
#[cfg(test)]
static ENABLE_W39D_POLICY_1W_V8: AtomicBool = AtomicBool::new(true);

#[cfg(test)]
pub(crate) fn set_wave39d_policy_1w_v8(enabled: bool) {
    ENABLE_W39D_POLICY_1W_V8.store(enabled, Ordering::Relaxed);
}

#[inline]
fn wave39d_policy_1w_v8_enabled() -> bool {
    #[cfg(test)]
    {
        ENABLE_W39D_POLICY_1W_V8.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn set_wave35c_mode(mode: u8) {
    WAVE35C_MODE.store(mode & 3, Ordering::Relaxed);
}

#[allow(dead_code)]
#[inline]
pub(crate) fn wave35c_mode() -> u8 {
    WAVE35C_MODE.load(Ordering::Relaxed)
}

#[inline]
pub(crate) fn wave35c_row0_enabled() -> bool {
    (WAVE35C_MODE.load(Ordering::Relaxed) & 1) != 0
}

#[inline]
pub(crate) fn wave35c_policy_enabled() -> bool {
    (WAVE35C_MODE.load(Ordering::Relaxed) & 2) != 0
}

#[inline]
pub(crate) fn wave35c_gather_enabled() -> bool {
    #[cfg(test)]
    {
        wave35c_policy_enabled() && WAVE35C_GATHER_ON.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        wave35c_policy_enabled()
    }
}

#[inline]
pub(crate) fn wave35c_xattn_enabled() -> bool {
    #[cfg(test)]
    {
        wave35c_policy_enabled() && WAVE35C_XATTN_ON.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        wave35c_policy_enabled()
    }
}

#[inline]
pub(crate) fn wave35c_smolgen_blend_enabled() -> bool {
    wave35c_row0_enabled() && WAVE35C_SMOLGEN_BLEND.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn set_wave35c_smolgen_blend(enabled: bool) {
    WAVE35C_SMOLGEN_BLEND.store(enabled, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn set_wave35c_policy_parts(gather: bool, xattn: bool) {
    WAVE35C_GATHER_ON.store(gather, Ordering::Relaxed);
    WAVE35C_XATTN_ON.store(xattn, Ordering::Relaxed);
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
fn is_cuda_backend<B: Backend>() -> bool {
    TypeId::of::<B>() == TypeId::of::<AdCuda>()
        || TypeId::of::<B>() == TypeId::of::<Cuda>()
        || TypeId::of::<B>() == TypeId::of::<CudaBf16>()
}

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
fn vec_width_for(dt: DType, dim: usize) -> usize {
    match dt {
        DType::BF16 if dim.is_multiple_of(8) => 8,
        DType::F32 | DType::BF16 if dim.is_multiple_of(4) => 4,
        DType::F32 | DType::BF16 if dim.is_multiple_of(2) => 2,
        _ => 1,
    }
}

#[inline]
fn take_owned_contiguous(t: CubeTensor<CudaRuntime>) -> CubeTensor<CudaRuntime> {
    if t.can_mut() && t.is_contiguous() {
        t
    } else {
        let c = into_contiguous(t);
        if c.can_mut() { c } else { c.copy() }
    }
}

// ============================================================================
// Kernel #1: Fused `extract_row0` (`[B, N, D] -> [B, D]`) with in-place row-0
// backward accumulation when parent gradient already exists in `Gradients`.
// ============================================================================

#[cube(launch_unchecked)]
fn extract_row0_fwd_vec_kernel<F: Float, V: Size>(
    x: &Array<Vector<F, V>>,
    out: &mut Array<Vector<F, V>>,
    batch_u32: u32,
    n_u32: u32,
    d_vec_u32: u32,
    #[define(F)] _dt: StorageType,
) {
    let c = CUBE_POS_X * 32u32 + UNIT_POS_X;
    let b = CUBE_POS_Y * 8u32 + UNIT_POS_Y;
    if b >= batch_u32 || c >= d_vec_u32 {
        terminate!();
    }
    let d_vec = d_vec_u32 as usize;
    let dst = (b as usize) * d_vec + (c as usize);
    let src = (b as usize) * (n_u32 as usize) * d_vec + (c as usize);
    out[dst] = x[src];
}

#[cube(launch_unchecked)]
fn extract_row0_bwd_add_vec_kernel<F: Float, V: Size>(
    dx: &mut Array<Vector<F, V>>,
    dy: &Array<Vector<F, V>>,
    batch_u32: u32,
    n_u32: u32,
    d_vec_u32: u32,
    #[define(F)] _dt: StorageType,
) {
    let c = CUBE_POS_X * 32u32 + UNIT_POS_X;
    let b = CUBE_POS_Y * 8u32 + UNIT_POS_Y;
    if b >= batch_u32 || c >= d_vec_u32 {
        terminate!();
    }
    let d_vec = d_vec_u32 as usize;
    let dy_idx = (b as usize) * d_vec + (c as usize);
    let dx_idx = (b as usize) * (n_u32 as usize) * d_vec + (c as usize);
    let a = dx[dx_idx];
    let g = dy[dy_idx];
    let mut out = Vector::<F, V>::empty();
    #[unroll]
    for i in 0..V::value() {
        out[i] = F::cast_from(f32::cast_from(a[i]) + f32::cast_from(g[i]));
    }
    dx[dx_idx] = out;
}

#[cube(launch_unchecked)]
fn extract_row0_bwd_add_mixed_kernel<X: Float, Y: Float>(
    dx: &mut Array<X>,
    dy: &Array<Y>,
    batch_u32: u32,
    n_u32: u32,
    d_u32: u32,
    #[define(X)] _x_dt: StorageType,
    #[define(Y)] _y_dt: StorageType,
) {
    let c = CUBE_POS_X * 32u32 + UNIT_POS_X;
    let b = CUBE_POS_Y * 8u32 + UNIT_POS_Y;
    if b >= batch_u32 || c >= d_u32 {
        terminate!();
    }
    let d = d_u32 as usize;
    let dy_idx = (b as usize) * d + (c as usize);
    let dx_idx = (b as usize) * (n_u32 as usize) * d + (c as usize);
    dx[dx_idx] = X::cast_from(f32::cast_from(dx[dx_idx]) + f32::cast_from(dy[dy_idx]));
}

#[cube(launch_unchecked)]
fn extract_row0_bwd_zero_vec_kernel<F: Float, V: Size>(
    dy: &Array<Vector<F, V>>,
    dx: &mut Array<Vector<F, V>>,
    n_u32: u32,
    d_vec_u32: u32,
    #[define(F)] _dt: StorageType,
) {
    let c = CUBE_POS_X * 32u32 + UNIT_POS_X;
    let row = CUBE_POS_Y * 8u32 + UNIT_POS_Y;
    let b = CUBE_POS_Z;
    if row >= n_u32 || c >= d_vec_u32 {
        terminate!();
    }
    let d_vec = d_vec_u32 as usize;
    let dx_idx = ((b as usize) * (n_u32 as usize) + (row as usize)) * d_vec + (c as usize);
    if row == 0u32 {
        dx[dx_idx] = dy[(b as usize) * d_vec + (c as usize)];
    } else {
        dx[dx_idx] = Vector::<F, V>::new(F::cast_from(f32::new(0.0_f32)));
    }
}

#[derive(Debug)]
struct ExtractRow0FwdOp {
    x: TensorIr,
    out: TensorIr,
}

impl Operation<CudaRt> for ExtractRow0FwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.x));
        let dt = x.dtype;
        let b = self.x.shape[0];
        let n = self.x.shape[1];
        let d = self.x.shape[2];

        let out = empty_device_contiguous_dtype(
            x.client.clone(),
            x.device.clone(),
            self.out.shape.clone(),
            dt,
        );
        if b > 0 && n > 0 && d > 0 {
            let vw = vec_width_for(dt, d);
            let d_vec = d / vw;
            let cube_count =
                CubeCount::Static(d_vec.div_ceil(32) as u32, b.div_ceil(8) as u32, 1);
            let cube_dim = CubeDim::new_2d(32, 8);
            unsafe {
                extract_row0_fwd_vec_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    vw,
                    x.into_array_arg(),
                    out.clone().into_array_arg(),
                    b as u32,
                    n as u32,
                    d_vec as u32,
                    dt.into(),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct ExtractRow0BwdAddOp {
    dx_prev: TensorIr,
    dy: TensorIr,
    out: TensorIr,
}

impl Operation<CudaRt> for ExtractRow0BwdAddOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let dx_raw = handles.get_float_tensor::<InnerCuda>(&self.dx_prev);
        let dy = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dy));
        let dx = take_owned_contiguous(dx_raw);

        let dx_dt = dx.dtype;
        let dy_dt = dy.dtype;
        let b = self.dx_prev.shape[0];
        let n = self.dx_prev.shape[1];
        let d = self.dx_prev.shape[2];

        if b > 0 && n > 0 && d > 0 {
            let cube_dim = CubeDim::new_2d(32, 8);
            if dx_dt == dy_dt {
                let vw = vec_width_for(dx_dt, d);
                let d_vec = d / vw;
                let cube_count =
                    CubeCount::Static(d_vec.div_ceil(32) as u32, b.div_ceil(8) as u32, 1);
                unsafe {
                    extract_row0_bwd_add_vec_kernel::launch_unchecked(
                        &dx.client,
                        cube_count,
                        cube_dim,
                        vw,
                        dx.clone().into_array_arg(),
                        dy.into_array_arg(),
                        b as u32,
                        n as u32,
                        d_vec as u32,
                        dx_dt.into(),
                    );
                }
            } else {
                let cube_count =
                    CubeCount::Static(d.div_ceil(32) as u32, b.div_ceil(8) as u32, 1);
                unsafe {
                    extract_row0_bwd_add_mixed_kernel::launch_unchecked(
                        &dx.client,
                        cube_count,
                        cube_dim,
                        dx.clone().into_array_arg(),
                        dy.into_array_arg(),
                        b as u32,
                        n as u32,
                        d as u32,
                        dx_dt.into(),
                        dy_dt.into(),
                    );
                }
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.out.id, dx);
    }
}

#[derive(Debug)]
struct ExtractRow0BwdZeroOp {
    dy: TensorIr,
    out: TensorIr,
}

impl Operation<CudaRt> for ExtractRow0BwdZeroOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let dy = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.dy));
        let dt = dy.dtype;
        let b = self.out.shape[0];
        let n = self.out.shape[1];
        let d = self.out.shape[2];

        let out = empty_device_contiguous_dtype(
            dy.client.clone(),
            dy.device.clone(),
            self.out.shape.clone(),
            dt,
        );
        if b > 0 && n > 0 && d > 0 {
            let vw = vec_width_for(dt, d);
            let d_vec = d / vw;
            let cube_count =
                CubeCount::Static(d_vec.div_ceil(32) as u32, n.div_ceil(8) as u32, b as u32);
            let cube_dim = CubeDim::new_2d(32, 8);
            unsafe {
                extract_row0_bwd_zero_vec_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    vw,
                    dy.into_array_arg(),
                    out.clone().into_array_arg(),
                    n as u32,
                    d_vec as u32,
                    dt.into(),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
    }
}

fn cuda_extract_row0_fwd(x: FusionTensor<CudaRt>) -> FusionTensor<CudaRt> {
    let client = x.client.clone();
    let dt = x.dtype;
    let b = x.shape[0];
    let d = x.shape[2];
    let mut streams = OperationStreams::default();
    streams.tensor(&x);
    let x_ir = x.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::from([b, d]), dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_extract_row0_fwd",
        std::slice::from_ref(&x_ir),
        std::slice::from_ref(&out_ir),
    ));
    let op = ExtractRow0FwdOp {
        x: x_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

fn cuda_extract_row0_bwd_add(
    dx_prev: FusionTensor<CudaRt>,
    dy: FusionTensor<CudaRt>,
) -> FusionTensor<CudaRt> {
    let client = dx_prev.client.clone();
    let dt = dx_prev.dtype;
    let shape = dx_prev.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&dx_prev);
    streams.tensor(&dy);
    let dx_ir = dx_prev.into_ir();
    let dy_ir = dy.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), shape, dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_extract_row0_bwd_add",
        &[dx_ir.clone(), dy_ir.clone()],
        std::slice::from_ref(&out_ir),
    ));
    let op = ExtractRow0BwdAddOp {
        dx_prev: dx_ir,
        dy: dy_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

fn cuda_extract_row0_bwd_zero(dy: FusionTensor<CudaRt>, n: usize) -> FusionTensor<CudaRt> {
    let client = dy.client.clone();
    let dt = dy.dtype;
    let b = dy.shape[0];
    let d = dy.shape[1];
    let mut streams = OperationStreams::default();
    streams.tensor(&dy);
    let dy_ir = dy.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::from([b, n, d]), dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_extract_row0_bwd_zero",
        std::slice::from_ref(&dy_ir),
        std::slice::from_ref(&out_ir),
    ));
    let op = ExtractRow0BwdZeroOp {
        dy: dy_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

#[derive(Debug)]
struct FusedExtractRow0Bwd;

impl Backward<Cuda, 1> for FusedExtractRow0Bwd {
    type State = usize;

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let n = ops.state;
        let dy = grads.consume::<Cuda>(&ops.node);
        let [parent] = ops.parents;
        if let Some(node) = parent {
            let existing = {
                let mut probe = AdFloat::new(dy.clone());
                probe.node = node.clone();
                grads.remove::<Cuda>(&probe)
            };
            let dx = match existing {
                Some(dx_prev) => cuda_extract_row0_bwd_add(dx_prev, dy),
                None => cuda_extract_row0_bwd_zero(dy, n),
            };
            grads.register::<Cuda>(node.id, dx);
        }
    }
}

/// Fused CUDA row-0 extraction `[B, N, D] -> [B, D]` for `{F32, BF16}` on `AdCuda`, `Cuda`,
/// and `Cuda<bf16, i32>`. Backward accumulates into an existing parent gradient in-place when
/// present (0 `[B, N, D]` allocations), or fuses zero-fill + row-0 write into 1 kernel otherwise.
#[inline]
pub(crate) fn try_fused_extract_row0<B: Backend>(
    x: Tensor<B, 3>,
) -> Result<Tensor<B, 2>, Tensor<B, 3>> {
    if !wave35c_row0_enabled() || !is_cuda_backend::<B>() {
        return Err(x);
    }
    let [b, n, d] = x.dims();
    if b == 0 || b > 65_535 || n == 0 || d == 0 || !matches!(x.dtype(), DType::F32 | DType::BF16) {
        return Err(x);
    }
    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let x_c: Tensor<AdCuda, 3> = try_cast(x).ok().unwrap();
        let x_ad = x_c.into_primitive().tensor();
        let out_ad = match FusedExtractRow0Bwd
            .prepare::<NoCheckpointing>([x_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let out = cuda_extract_row0_fwd(x_ad.primitive);
                prep.finish(n, out)
            }
            OpsKind::UnTracked(prep) => {
                let out = cuda_extract_row0_fwd(x_ad.primitive);
                prep.finish(out)
            }
        };
        let out_t = Tensor::<AdCuda, 2>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let x_c: Tensor<Cuda, 3> = try_cast(x).ok().unwrap();
        let out = cuda_extract_row0_fwd(x_c.into_primitive().tensor());
        let out_t = Tensor::<Cuda, 2>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        let x_c: Tensor<CudaBf16, 3> = try_cast(x).ok().unwrap();
        let out = cuda_extract_row0_fwd(x_c.into_primitive().tensor());
        let out_t = Tensor::<CudaBf16, 2>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    }
}

// ============================================================================
// Kernel #2: Fused Smolgen Gate + Dual-Basis Blend
//   ab: [B, 2*H], w1: [1, H, pb], w2: [1, H, pb] -> w_eff: [B, H, pb]
//   w_eff[b, h, p] = w1[h, p] * (1 + 0.5*tanh(alpha)) + w2[h, p] * (0.5*tanh(beta))
// ============================================================================

#[cube(launch_unchecked)]
fn smolgen_blend_fwd_kernel<F: Float>(
    ab: &Array<F>,
    w1: &Array<F>,
    w2: &Array<F>,
    out: &mut Array<F>,
    batch_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    #[define(F)] _dt: StorageType,
) {
    let lane = UNIT_POS_X;
    let b = CUBE_POS_Y * 8u32 + UNIT_POS_Y;
    let h = CUBE_POS_X;
    if b >= batch_u32 {
        terminate!();
    }
    let nh = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let ab_base = (b as usize) * 2usize * nh;
    let alpha = f32::cast_from(ab[ab_base + (h as usize)]);
    let beta = f32::cast_from(ab[ab_base + nh + (h as usize)]);
    let g1 = alpha.tanh() * f32::new(0.5_f32) + f32::new(1.0_f32);
    let g2 = beta.tanh() * f32::new(0.5_f32);

    let w_base = (h as usize) * pb;
    let o_base = ((b as usize) * nh + (h as usize)) * pb;
    let mut p = lane;
    while p < pb_u32 {
        let pu = p as usize;
        let v = f32::cast_from(w1[w_base + pu]) * g1 + f32::cast_from(w2[w_base + pu]) * g2;
        out[o_base + pu] = F::cast_from(v);
        p += 32u32;
    }
}

#[cube(launch_unchecked)]
fn smolgen_blend_bwd_ab_kernel<F: Float>(
    ab: &Array<F>,
    w1: &Array<F>,
    w2: &Array<F>,
    d_weff: &Array<F>,
    d_ab: &mut Array<F>,
    batch_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    #[define(F)] _dt: StorageType,
) {
    let lane = UNIT_POS_X;
    let b = CUBE_POS_Y * 8u32 + UNIT_POS_Y;
    let h = CUBE_POS_X;
    if b >= batch_u32 {
        terminate!();
    }
    let nh = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let w_base = (h as usize) * pb;
    let o_base = ((b as usize) * nh + (h as usize)) * pb;

    let mut s1 = f32::new(0.0_f32);
    let mut s2 = f32::new(0.0_f32);
    let mut p = lane;
    while p < pb_u32 {
        let pu = p as usize;
        let dw = f32::cast_from(d_weff[o_base + pu]);
        s1 += dw * f32::cast_from(w1[w_base + pu]);
        s2 += dw * f32::cast_from(w2[w_base + pu]);
        p += 32u32;
    }
    let dg1 = plane_sum(s1);
    let dg2 = plane_sum(s2);
    if lane == 0u32 {
        let ab_base = (b as usize) * 2usize * nh;
        let t1 = f32::cast_from(ab[ab_base + (h as usize)]).tanh();
        let t2 = f32::cast_from(ab[ab_base + nh + (h as usize)]).tanh();
        let half = f32::new(0.5_f32);
        let one = f32::new(1.0_f32);
        d_ab[ab_base + (h as usize)] = F::cast_from(dg1 * half * (one - t1 * t1));
        d_ab[ab_base + nh + (h as usize)] = F::cast_from(dg2 * half * (one - t2 * t2));
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn smolgen_blend_bwd_w_kernel<F: Float>(
    ab: &Array<F>,
    d_weff: &Array<F>,
    d_w1: &mut Array<F>,
    d_w2: &mut Array<F>,
    batch_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    #[comptime] write_w1: bool,
    #[comptime] write_w2: bool,
    #[define(F)] _dt: StorageType,
) {
    let tid = UNIT_POS_X;
    let p = CUBE_POS_X;
    let h = CUBE_POS_Y;
    let nh = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let hu = h as usize;
    let pu = p as usize;

    let mut s1 = f32::new(0.0_f32);
    let mut s2 = f32::new(0.0_f32);
    let half = f32::new(0.5_f32);
    let one = f32::new(1.0_f32);

    let mut b = tid;
    while b < batch_u32 {
        let bu = b as usize;
        let dw = f32::cast_from(d_weff[(bu * nh + hu) * pb + pu]);
        let ab_base = bu * 2usize * nh;
        if comptime!(write_w1) {
            let g1 = f32::cast_from(ab[ab_base + hu]).tanh() * half + one;
            s1 += dw * g1;
        }
        if comptime!(write_w2) {
            let g2 = f32::cast_from(ab[ab_base + nh + hu]).tanh() * half;
            s2 += dw * g2;
        }
        b += 256u32;
    }

    let mut buf1 = SharedMemory::<f32>::new(256usize);
    let mut buf2 = SharedMemory::<f32>::new(256usize);
    buf1[tid as usize] = s1;
    buf2[tid as usize] = s2;
    sync_cube();

    let mut stride = 128u32;
    while stride > 0u32 {
        if tid < stride {
            if comptime!(write_w1) {
                buf1[tid as usize] = buf1[tid as usize] + buf1[(tid + stride) as usize];
            }
            if comptime!(write_w2) {
                buf2[tid as usize] = buf2[tid as usize] + buf2[(tid + stride) as usize];
            }
        }
        sync_cube();
        stride >>= 1u32;
    }

    if tid == 0u32 {
        let w_idx = hu * pb + pu;
        if comptime!(write_w1) {
            d_w1[w_idx] = F::cast_from(buf1[0usize]);
        }
        if comptime!(write_w2) {
            d_w2[w_idx] = F::cast_from(buf2[0usize]);
        }
    }
}

#[derive(Debug)]
struct SmolgenBlendFwdOp {
    ab: TensorIr,
    w1: TensorIr,
    w2: TensorIr,
    out: TensorIr,
}

impl Operation<CudaRt> for SmolgenBlendFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let ab = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.ab));
        let w1 = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w1));
        let w2 = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w2));
        let dt = ab.dtype;
        let b = self.ab.shape[0];
        let nh = self.w1.shape[1];
        let pb = self.w1.shape[2];

        let out = empty_device_contiguous_dtype(
            ab.client.clone(),
            ab.device.clone(),
            self.out.shape.clone(),
            dt,
        );
        if b > 0 && nh > 0 && pb > 0 {
            let cube_count = CubeCount::Static(nh as u32, b.div_ceil(8) as u32, 1);
            let cube_dim = CubeDim::new_2d(32, 8);
            unsafe {
                smolgen_blend_fwd_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    ab.into_array_arg(),
                    w1.into_array_arg(),
                    w2.into_array_arg(),
                    out.clone().into_array_arg(),
                    b as u32,
                    nh as u32,
                    pb as u32,
                    dt.into(),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct SmolgenBlendBwdOp {
    ab: TensorIr,
    w1: TensorIr,
    w2: TensorIr,
    d_weff: TensorIr,
    d_ab: Option<TensorIr>,
    d_w1: Option<TensorIr>,
    d_w2: Option<TensorIr>,
}

impl Operation<CudaRt> for SmolgenBlendBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let ab = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.ab));
        let w1 = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w1));
        let w2 = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.w2));
        let d_weff = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.d_weff));
        let dt = ab.dtype;
        let b = self.ab.shape[0];
        let nh = self.w1.shape[1];
        let pb = self.w1.shape[2];

        let mk = |ir: &Option<TensorIr>| {
            ir.as_ref().map(|t| {
                empty_device_contiguous_dtype(
                    ab.client.clone(),
                    ab.device.clone(),
                    t.shape.clone(),
                    dt,
                )
            })
        };
        let d_ab_t = mk(&self.d_ab);
        let d_w1_t = mk(&self.d_w1);
        let d_w2_t = mk(&self.d_w2);

        if b > 0 && nh > 0 && pb > 0 {
            if let Some(ref dab) = d_ab_t {
                let cube_count = CubeCount::Static(nh as u32, b.div_ceil(8) as u32, 1);
                let cube_dim = CubeDim::new_2d(32, 8);
                unsafe {
                    smolgen_blend_bwd_ab_kernel::launch_unchecked(
                        &ab.client,
                        cube_count,
                        cube_dim,
                        ab.clone().into_array_arg(),
                        w1.into_array_arg(),
                        w2.into_array_arg(),
                        d_weff.clone().into_array_arg(),
                        dab.clone().into_array_arg(),
                        b as u32,
                        nh as u32,
                        pb as u32,
                        dt.into(),
                    );
                }
            }
            if d_w1_t.is_some() || d_w2_t.is_some() {
                let dummy = || {
                    empty_device_contiguous_dtype(
                        ab.client.clone(),
                        ab.device.clone(),
                        Shape::from([1]),
                        dt,
                    )
                };
                let dw1_arg = d_w1_t
                    .as_ref()
                    .map(|t| t.clone().into_array_arg())
                    .unwrap_or_else(|| dummy().into_array_arg());
                let dw2_arg = d_w2_t
                    .as_ref()
                    .map(|t| t.clone().into_array_arg())
                    .unwrap_or_else(|| dummy().into_array_arg());
                let cube_count = CubeCount::Static(pb as u32, nh as u32, 1);
                let cube_dim = CubeDim::new_1d(256);
                let client = ab.client.clone();
                unsafe {
                    smolgen_blend_bwd_w_kernel::launch_unchecked(
                        &client,
                        cube_count,
                        cube_dim,
                        ab.into_array_arg(),
                        d_weff.into_array_arg(),
                        dw1_arg,
                        dw2_arg,
                        b as u32,
                        nh as u32,
                        pb as u32,
                        d_w1_t.is_some(),
                        d_w2_t.is_some(),
                        dt.into(),
                    );
                }
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_ab, d_ab_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_w1, d_w1_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_w2, d_w2_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

fn cuda_smolgen_blend_fwd(
    ab: FusionTensor<CudaRt>,
    w1: FusionTensor<CudaRt>,
    w2: FusionTensor<CudaRt>,
) -> FusionTensor<CudaRt> {
    let client = ab.client.clone();
    let dt = ab.dtype;
    let b = ab.shape[0];
    let nh = w1.shape[1];
    let pb = w1.shape[2];
    let mut streams = OperationStreams::default();
    streams.tensor(&ab);
    streams.tensor(&w1);
    streams.tensor(&w2);
    let ab_ir = ab.into_ir();
    let w1_ir = w1.into_ir();
    let w2_ir = w2.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::from([b, nh, pb]), dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_smolgen_blend_fwd",
        &[ab_ir.clone(), w1_ir.clone(), w2_ir.clone()],
        std::slice::from_ref(&out_ir),
    ));
    let op = SmolgenBlendFwdOp {
        ab: ab_ir,
        w1: w1_ir,
        w2: w2_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

#[allow(clippy::type_complexity)]
fn cuda_smolgen_blend_bwd(
    ab: FusionTensor<CudaRt>,
    w1: FusionTensor<CudaRt>,
    w2: FusionTensor<CudaRt>,
    d_weff: FusionTensor<CudaRt>,
    need_dab: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> (
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
) {
    let client = ab.client.clone();
    let dt = ab.dtype;
    let ab_shape = ab.shape.clone();
    let w1_shape = w1.shape.clone();
    let w2_shape = w2.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&ab);
    streams.tensor(&w1);
    streams.tensor(&w2);
    streams.tensor(&d_weff);
    let ab_ir = ab.into_ir();
    let w1_ir = w1.into_ir();
    let w2_ir = w2.into_ir();
    let dw_ir = d_weff.into_ir();
    let dab_ir = need_dab.then(|| TensorIr::uninit(client.create_empty_handle(), ab_shape, dt));
    let dw1_ir = need_dw1.then(|| TensorIr::uninit(client.create_empty_handle(), w1_shape, dt));
    let dw2_ir = need_dw2.then(|| TensorIr::uninit(client.create_empty_handle(), w2_shape, dt));
    let mut outs_ir = Vec::with_capacity(3);
    if let Some(ref t) = dab_ir {
        outs_ir.push(t.clone());
    }
    if let Some(ref t) = dw1_ir {
        outs_ir.push(t.clone());
    }
    if let Some(ref t) = dw2_ir {
        outs_ir.push(t.clone());
    }
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_smolgen_blend_bwd",
        &[ab_ir.clone(), w1_ir.clone(), w2_ir.clone(), dw_ir.clone()],
        &outs_ir,
    ));
    let op = SmolgenBlendBwdOp {
        ab: ab_ir,
        w1: w1_ir,
        w2: w2_ir,
        d_weff: dw_ir,
        d_ab: dab_ir,
        d_w1: dw1_ir,
        d_w2: dw2_ir,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dab = if need_dab { outs.next() } else { None };
    let dw1 = if need_dw1 { outs.next() } else { None };
    let dw2 = if need_dw2 { outs.next() } else { None };
    (dab, dw1, dw2)
}

#[derive(Debug)]
struct FusedSmolgenBlendBwd;

impl Backward<Cuda, 3> for FusedSmolgenBlendBwd {
    type State = (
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
        let (ab, w1, w2) = ops.state;
        let d_weff = grads.consume::<Cuda>(&ops.node);
        let [p_ab, p_w1, p_w2] = ops.parents;
        let need_dab = p_ab.is_some();
        let need_dw1 = p_w1.is_some();
        let need_dw2 = p_w2.is_some();
        if !need_dab && !need_dw1 && !need_dw2 {
            return;
        }
        let (dab, dw1, dw2) =
            cuda_smolgen_blend_bwd(ab, w1, w2, d_weff, need_dab, need_dw1, need_dw2);
        if let (Some(n), Some(g)) = (p_ab, dab) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_w1, dw1) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_w2, dw2) {
            grads.register::<Cuda>(n.id, g);
        }
    }
}

/// Fused CUDA Smolgen gate + dual-basis blend `w1*(1 + 0.5*tanh(a)) + w2*(0.5*tanh(b))`.
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_fused_smolgen_blend<B: Backend>(
    ab: Tensor<B, 2>,
    w1: Tensor<B, 3>,
    w2: Tensor<B, 3>,
) -> Result<Tensor<B, 3>, (Tensor<B, 2>, Tensor<B, 3>, Tensor<B, 3>)> {
    if !wave35c_smolgen_blend_enabled() || !is_cuda_backend::<B>() {
        return Err((ab, w1, w2));
    }
    let [b, ab_dim] = ab.dims();
    let [b1, nh, pb] = w1.dims();
    let [b2, nh2, pb2] = w2.dims();
    let dt = ab.dtype();
    let valid = b > 0
        && b <= 65_535
        && nh > 0
        && nh <= 65_535
        && pb > 0
        && pb <= 65_535
        && b1 == 1
        && b2 == 1
        && nh2 == nh
        && pb2 == pb
        && ab_dim == 2 * nh
        && matches!(dt, DType::F32 | DType::BF16)
        && w1.dtype() == dt
        && w2.dtype() == dt;
    if !valid {
        return Err((ab, w1, w2));
    }

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let ab_c: Tensor<AdCuda, 2> = try_cast(ab).ok().unwrap();
        let w1_c: Tensor<AdCuda, 3> = try_cast(w1).ok().unwrap();
        let w2_c: Tensor<AdCuda, 3> = try_cast(w2).ok().unwrap();
        let ab_ad = ab_c.into_primitive().tensor();
        let w1_ad = w1_c.into_primitive().tensor();
        let w2_ad = w2_c.into_primitive().tensor();
        let out_ad = match FusedSmolgenBlendBwd
            .prepare::<NoCheckpointing>([
                ab_ad.node.clone(),
                w1_ad.node.clone(),
                w2_ad.node.clone(),
            ])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let ab_p = ab_ad.primitive;
                let w1_p = w1_ad.primitive;
                let w2_p = w2_ad.primitive;
                let out = cuda_smolgen_blend_fwd(ab_p.clone(), w1_p.clone(), w2_p.clone());
                prep.finish((ab_p, w1_p, w2_p), out)
            }
            OpsKind::UnTracked(prep) => {
                let out = cuda_smolgen_blend_fwd(ab_ad.primitive, w1_ad.primitive, w2_ad.primitive);
                prep.finish(out)
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let ab_c: Tensor<Cuda, 2> = try_cast(ab).ok().unwrap();
        let w1_c: Tensor<Cuda, 3> = try_cast(w1).ok().unwrap();
        let w2_c: Tensor<Cuda, 3> = try_cast(w2).ok().unwrap();
        let out = cuda_smolgen_blend_fwd(
            ab_c.into_primitive().tensor(),
            w1_c.into_primitive().tensor(),
            w2_c.into_primitive().tensor(),
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        let ab_c: Tensor<CudaBf16, 2> = try_cast(ab).ok().unwrap();
        let w1_c: Tensor<CudaBf16, 3> = try_cast(w1).ok().unwrap();
        let w2_c: Tensor<CudaBf16, 3> = try_cast(w2).ok().unwrap();
        let out = cuda_smolgen_blend_fwd(
            ab_c.into_primitive().tensor(),
            w1_c.into_primitive().tensor(),
            w2_c.into_primitive().tensor(),
        );
        let out_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    }
}

// ============================================================================
// Kernel #3: Fused Dual-Gather + Add (`q_a = act_e + gather(actor_e, ai) + gather(target_e, ti)`)
//   - Keeps 4-way shared `linear_multi_3d_impl([actor_proj, target_proj, pol_k, pol_v], tokens)`
//     intact while eliminating `n_range`, `actor_oh`, `target_oh`, 2x gather-GEMMs, 4x BF16<->F32
//     casts, and 2x `+` in ONE fused forward kernel + ONE fused zero-atomic backward kernel
//     (d_act_e is zero-copy pass-through!).
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn gather_pair_add_fwd_kernel<A: Float, E: Float>(
    act_e: &Array<A>,
    actor_e: &Array<E>,
    target_e: &Array<E>,
    actor_idx: &Array<i32>,
    target_idx: &Array<i32>,
    out: &mut Array<A>,
    n_u32: u32,
    a_u32: u32,
    d_u32: u32,
    #[define(A)] _a_dt: StorageType,
    #[define(E)] _e_dt: StorageType,
) {
    let lane = UNIT_POS_X;
    let a_row = CUBE_POS_X * 8u32 + UNIT_POS_Y;
    let b = CUBE_POS_Y;
    if a_row >= a_u32 {
        terminate!();
    }
    let idx_pos = (b as usize) * (a_u32 as usize) + (a_row as usize);
    let ai = actor_idx[idx_pos];
    let ti = target_idx[idx_pos];
    let n_i32 = n_u32 as i32;
    let has_a = ai >= i32::new(0i64) && ai < n_i32;
    let has_t = ti >= i32::new(0i64) && ti < n_i32;
    let d = d_u32 as usize;
    let dst_base = idx_pos * d;
    let b_tok_base = (b as usize) * (n_u32 as usize) * d;
    let a_src = if has_a { b_tok_base + (ai as usize) * d } else { usize::new(0i64) };
    let t_src = if has_t { b_tok_base + (ti as usize) * d } else { usize::new(0i64) };

    let mut c = lane;
    while c < d_u32 {
        let cu = c as usize;
        let mut v = f32::cast_from(act_e[dst_base + cu]);
        if has_a {
            v += f32::cast_from(actor_e[a_src + cu]);
        }
        if has_t {
            v += f32::cast_from(target_e[t_src + cu]);
        }
        out[dst_base + cu] = A::cast_from(v);
        c += 32u32;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gather_pair_add_bwd_reg_kernel<A: Float, E: Float>(
    d_out: &Array<A>,
    actor_idx: &Array<i32>,
    target_idx: &Array<i32>,
    d_actor: &mut Array<E>,
    d_target: &mut Array<E>,
    n_u32: u32,
    a_u32: u32,
    d_u32: u32,
    #[comptime] write_actor: bool,
    #[comptime] write_target: bool,
    #[comptime] d_chunks: u32,
    #[define(A)] _a_dt: StorageType,
    #[define(E)] _e_dt: StorageType,
) {
    let lane = UNIT_POS_X;
    let n_row = CUBE_POS_X * 8u32 + UNIT_POS_Y;
    let b = CUBE_POS_Y;
    let tid = UNIT_POS_Y * 32u32 + lane;
    let active = n_row < n_u32;
    let n_i32 = n_row as i32;

    let mut s_ai = SharedMemory::<i32>::new(64usize);
    let mut s_ti = SharedMemory::<i32>::new(64usize);
    let idx_base = (b as usize) * (a_u32 as usize);
    let d = d_u32 as usize;
    let dy_batch_base = (b as usize) * (a_u32 as usize) * d;

    let zero = f32::new(0.0_f32);
    let mut acc_a = Array::<f32>::new(comptime!(d_chunks as usize));
    let mut acc_t = Array::<f32>::new(comptime!(d_chunks as usize));
    #[unroll]
    for t in 0u32..d_chunks {
        acc_a[t as usize] = zero;
        acc_t[t as usize] = zero;
    }

    let mut a_base = 0u32;
    while a_base < a_u32 {
        let rem = a_u32 - a_base;
        let chunk = if rem < 64u32 { rem } else { u32::new(64i64) };
        if tid < chunk {
            let p = idx_base + ((a_base + tid) as usize);
            if comptime!(write_actor) {
                s_ai[tid as usize] = actor_idx[p];
            }
            if comptime!(write_target) {
                s_ti[tid as usize] = target_idx[p];
            }
        }
        sync_cube();

        if active {
            let mut k = 0u32;
            while k < chunk {
                let hit_a = comptime!(write_actor) && (s_ai[k as usize] == n_i32);
                let hit_t = comptime!(write_target) && (s_ti[k as usize] == n_i32);
                if hit_a || hit_t {
                    let row_off = dy_batch_base + ((a_base + k) as usize) * d;
                    #[unroll]
                    for t in 0u32..d_chunks {
                        let c = lane + t * 32u32;
                        if c < d_u32 {
                            let dy_v = f32::cast_from(d_out[row_off + (c as usize)]);
                            if hit_a {
                                acc_a[t as usize] = acc_a[t as usize] + dy_v;
                            }
                            if hit_t {
                                acc_t[t as usize] = acc_t[t as usize] + dy_v;
                            }
                        }
                    }
                }
                k += 1u32;
            }
        }
        sync_cube();
        a_base += 64u32;
    }

    if active {
        let dx_base = ((b as usize) * (n_u32 as usize) + (n_row as usize)) * d;
        #[unroll]
        for t in 0u32..d_chunks {
            let c = lane + t * 32u32;
            if c < d_u32 {
                let di = dx_base + (c as usize);
                if comptime!(write_actor) {
                    d_actor[di] = E::cast_from(acc_a[t as usize]);
                }
                if comptime!(write_target) {
                    d_target[di] = E::cast_from(acc_t[t as usize]);
                }
            }
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn gather_pair_add_bwd_general_kernel<A: Float, E: Float>(
    d_out: &Array<A>,
    actor_idx: &Array<i32>,
    target_idx: &Array<i32>,
    d_actor: &mut Array<E>,
    d_target: &mut Array<E>,
    n_u32: u32,
    a_u32: u32,
    d_u32: u32,
    #[comptime] write_actor: bool,
    #[comptime] write_target: bool,
    #[define(A)] _a_dt: StorageType,
    #[define(E)] _e_dt: StorageType,
) {
    let c = CUBE_POS_X * 32u32 + UNIT_POS_X;
    let n_row = CUBE_POS_Y * 8u32 + UNIT_POS_Y;
    let b = CUBE_POS_Z;
    let tid = UNIT_POS_Y * 32u32 + UNIT_POS_X;
    let active = n_row < n_u32 && c < d_u32;
    let n_i32 = n_row as i32;

    let mut s_ai = SharedMemory::<i32>::new(64usize);
    let mut s_ti = SharedMemory::<i32>::new(64usize);
    let idx_base = (b as usize) * (a_u32 as usize);
    let d = d_u32 as usize;
    let dy_batch_base = (b as usize) * (a_u32 as usize) * d;

    let mut acc_a = f32::new(0.0_f32);
    let mut acc_t = f32::new(0.0_f32);

    let mut a_base = 0u32;
    while a_base < a_u32 {
        let rem = a_u32 - a_base;
        let chunk = if rem < 64u32 { rem } else { u32::new(64i64) };
        if tid < chunk {
            let p = idx_base + ((a_base + tid) as usize);
            if comptime!(write_actor) {
                s_ai[tid as usize] = actor_idx[p];
            }
            if comptime!(write_target) {
                s_ti[tid as usize] = target_idx[p];
            }
        }
        sync_cube();

        if active {
            let mut k = 0u32;
            while k < chunk {
                let hit_a = comptime!(write_actor) && (s_ai[k as usize] == n_i32);
                let hit_t = comptime!(write_target) && (s_ti[k as usize] == n_i32);
                if hit_a || hit_t {
                    let dy_v = f32::cast_from(
                        d_out[dy_batch_base + ((a_base + k) as usize) * d + (c as usize)],
                    );
                    if hit_a {
                        acc_a += dy_v;
                    }
                    if hit_t {
                        acc_t += dy_v;
                    }
                }
                k += 1u32;
            }
        }
        sync_cube();
        a_base += 64u32;
    }

    if active {
        let di = ((b as usize) * (n_u32 as usize) + (n_row as usize)) * d + (c as usize);
        if comptime!(write_actor) {
            d_actor[di] = E::cast_from(acc_a);
        }
        if comptime!(write_target) {
            d_target[di] = E::cast_from(acc_t);
        }
    }
}

#[derive(Debug)]
struct GatherPairAddFwdOp {
    act_e: TensorIr,
    actor_e: TensorIr,
    target_e: TensorIr,
    actor_idx: TensorIr,
    target_idx: TensorIr,
    out: TensorIr,
}

impl Operation<CudaRt> for GatherPairAddFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let act_e = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.act_e));
        let actor_e = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.actor_e));
        let target_e = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.target_e));
        let actor_idx = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.actor_idx));
        let target_idx = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.target_idx));

        let a_dt = act_e.dtype;
        let e_dt = actor_e.dtype;
        let b = self.actor_e.shape[0];
        let n = self.actor_e.shape[1];
        let d = self.actor_e.shape[2];
        let a = self.act_e.shape[1];

        let out = empty_device_contiguous_dtype(
            act_e.client.clone(),
            act_e.device.clone(),
            self.out.shape.clone(),
            a_dt,
        );
        if b > 0 && n > 0 && a > 0 && d > 0 {
            let cube_count = CubeCount::Static(a.div_ceil(8) as u32, b as u32, 1);
            let cube_dim = CubeDim::new_2d(32, 8);
            unsafe {
                gather_pair_add_fwd_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    act_e.into_array_arg(),
                    actor_e.into_array_arg(),
                    target_e.into_array_arg(),
                    actor_idx.into_array_arg(),
                    target_idx.into_array_arg(),
                    out.clone().into_array_arg(),
                    n as u32,
                    a as u32,
                    d as u32,
                    a_dt.into(),
                    e_dt.into(),
                );
            }
        }
        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct GatherPairAddBwdOp {
    d_out: TensorIr,
    actor_idx: TensorIr,
    target_idx: TensorIr,
    d_actor: Option<TensorIr>,
    d_target: Option<TensorIr>,
    e_dtype: DType,
    n: usize,
}

impl Operation<CudaRt> for GatherPairAddBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let d_out = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.d_out));
        let actor_idx = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.actor_idx));
        let target_idx = into_contiguous(handles.get_int_tensor::<InnerCuda>(&self.target_idx));

        let a_dt = d_out.dtype;
        let e_dt = self.e_dtype;
        let b = self.d_out.shape[0];
        let a = self.d_out.shape[1];
        let d = self.d_out.shape[2];
        let n = self.n;

        let mk = |ir: &Option<TensorIr>| {
            ir.as_ref().map(|t| {
                empty_device_contiguous_dtype(
                    d_out.client.clone(),
                    d_out.device.clone(),
                    t.shape.clone(),
                    e_dt,
                )
            })
        };
        let da_t = mk(&self.d_actor);
        let dt_t = mk(&self.d_target);
        let dummy = || {
            empty_device_contiguous_dtype(
                d_out.client.clone(),
                d_out.device.clone(),
                Shape::from([1]),
                e_dt,
            )
        };

        if b > 0 && n > 0 && d > 0 && (da_t.is_some() || dt_t.is_some()) {
            let client = d_out.client.clone();
            let da_arg = da_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy().into_array_arg());
            let dt_arg = dt_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy().into_array_arg());
            let cube_dim = CubeDim::new_2d(32, 8);
            if d <= 256 {
                let d_chunks = d.div_ceil(32) as u32;
                let cube_count = CubeCount::Static(n.div_ceil(8) as u32, b as u32, 1);
                unsafe {
                    gather_pair_add_bwd_reg_kernel::launch_unchecked(
                        &client,
                        cube_count,
                        cube_dim,
                        d_out.into_array_arg(),
                        actor_idx.into_array_arg(),
                        target_idx.into_array_arg(),
                        da_arg,
                        dt_arg,
                        n as u32,
                        a as u32,
                        d as u32,
                        da_t.is_some(),
                        dt_t.is_some(),
                        d_chunks,
                        a_dt.into(),
                        e_dt.into(),
                    );
                }
            } else {
                let cube_count =
                    CubeCount::Static(d.div_ceil(32) as u32, n.div_ceil(8) as u32, b as u32);
                unsafe {
                    gather_pair_add_bwd_general_kernel::launch_unchecked(
                        &client,
                        cube_count,
                        cube_dim,
                        d_out.into_array_arg(),
                        actor_idx.into_array_arg(),
                        target_idx.into_array_arg(),
                        da_arg,
                        dt_arg,
                        n as u32,
                        a as u32,
                        d as u32,
                        da_t.is_some(),
                        dt_t.is_some(),
                        a_dt.into(),
                        e_dt.into(),
                    );
                }
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_actor, da_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_target, dt_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

fn cuda_gather_pair_add_fwd(
    act_e: FusionTensor<CudaRt>,
    actor_e: FusionTensor<CudaRt>,
    target_e: FusionTensor<CudaRt>,
    actor_idx: FusionTensor<CudaRt>,
    target_idx: FusionTensor<CudaRt>,
) -> FusionTensor<CudaRt> {
    let client = act_e.client.clone();
    let a_dt = act_e.dtype;
    let out_shape = act_e.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&act_e);
    streams.tensor(&actor_e);
    streams.tensor(&target_e);
    streams.tensor(&actor_idx);
    streams.tensor(&target_idx);
    let act_ir = act_e.into_ir();
    let ae_ir = actor_e.into_ir();
    let te_ir = target_e.into_ir();
    let ai_ir = actor_idx.into_ir();
    let ti_ir = target_idx.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, a_dt);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_gather_pair_add_fwd",
        &[
            act_ir.clone(),
            ae_ir.clone(),
            te_ir.clone(),
            ai_ir.clone(),
            ti_ir.clone(),
        ],
        std::slice::from_ref(&out_ir),
    ));
    let op = GatherPairAddFwdOp {
        act_e: act_ir,
        actor_e: ae_ir,
        target_e: te_ir,
        actor_idx: ai_ir,
        target_idx: ti_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

#[allow(clippy::too_many_arguments)]
fn cuda_gather_pair_add_bwd(
    d_out: FusionTensor<CudaRt>,
    actor_idx: FusionTensor<CudaRt>,
    target_idx: FusionTensor<CudaRt>,
    n: usize,
    e_dtype: DType,
    need_actor: bool,
    need_target: bool,
) -> (Option<FusionTensor<CudaRt>>, Option<FusionTensor<CudaRt>>) {
    let client = d_out.client.clone();
    let b = d_out.shape[0];
    let d = d_out.shape[2];
    let e_shape = Shape::from([b, n, d]);
    let mut streams = OperationStreams::default();
    streams.tensor(&d_out);
    streams.tensor(&actor_idx);
    streams.tensor(&target_idx);
    let dout_ir = d_out.into_ir();
    let ai_ir = actor_idx.into_ir();
    let ti_ir = target_idx.into_ir();
    let da_ir = need_actor.then(|| TensorIr::uninit(client.create_empty_handle(), e_shape.clone(), e_dtype));
    let dt_ir = need_target.then(|| TensorIr::uninit(client.create_empty_handle(), e_shape, e_dtype));
    let mut outputs = Vec::with_capacity(2);
    if let Some(ref t) = da_ir {
        outputs.push(t.clone());
    }
    if let Some(ref t) = dt_ir {
        outputs.push(t.clone());
    }
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_gather_pair_add_bwd",
        &[dout_ir.clone(), ai_ir.clone(), ti_ir.clone()],
        &outputs,
    ));
    let op = GatherPairAddBwdOp {
        d_out: dout_ir,
        actor_idx: ai_ir,
        target_idx: ti_ir,
        d_actor: da_ir,
        d_target: dt_ir,
        e_dtype,
        n,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let da = if need_actor { outs.next() } else { None };
    let dt = if need_target { outs.next() } else { None };
    (da, dt)
}

#[derive(Debug)]
struct FusedGatherPairAddBwd;

impl Backward<Cuda, 3> for FusedGatherPairAddBwd {
    type State = (usize, DType, FusionTensor<CudaRt>, FusionTensor<CudaRt>);

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (n, e_dtype, actor_idx, target_idx) = ops.state;
        let d_out = grads.consume::<Cuda>(&ops.node);
        let [p_act, p_actor, p_target] = ops.parents;
        if let Some(n_act) = p_act {
            grads.register::<Cuda>(n_act.id, d_out.clone());
        }
        let need_actor = p_actor.is_some();
        let need_target = p_target.is_some();
        if !need_actor && !need_target {
            return;
        }
        let (da, dt) =
            cuda_gather_pair_add_bwd(d_out, actor_idx, target_idx, n, e_dtype, need_actor, need_target);
        if let (Some(n_a), Some(g_a)) = (p_actor, da) {
            grads.register::<Cuda>(n_a.id, g_a);
        }
        if let (Some(n_t), Some(g_t)) = (p_target, dt) {
            grads.register::<Cuda>(n_t.id, g_t);
        }
    }
}

/// Fused CUDA `act_e + gather(actor_e, actor_idx) + gather(target_e, target_idx)` for `{F32, BF16}`
/// (including mixed `act_e = F32, actor_e/target_e = BF16` under AMP-BF16).
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_fused_gather_pair_add<B: Backend>(
    act_e: Tensor<B, 3>,
    actor_e: Tensor<B, 3>,
    target_e: Tensor<B, 3>,
    actor_idx: Tensor<B, 2, BurnInt>,
    target_idx: Tensor<B, 2, BurnInt>,
) -> Result<
    Tensor<B, 3>,
    (
        Tensor<B, 3>,
        Tensor<B, 3>,
        Tensor<B, 3>,
        Tensor<B, 2, BurnInt>,
        Tensor<B, 2, BurnInt>,
    ),
> {
    if !wave35c_gather_enabled() || !is_cuda_backend::<B>() {
        return Err((act_e, actor_e, target_e, actor_idx, target_idx));
    }
    let [b, a, d] = act_e.dims();
    let [ba, n, da] = actor_e.dims();
    let [bt, nt, dt_dim] = target_e.dims();
    let [bai, aai] = actor_idx.dims();
    let [bti, ati] = target_idx.dims();
    let a_dt = act_e.dtype();
    let e_dt = actor_e.dtype();
    let valid = (1..=65_535).contains(&b)
        && a > 0
        && n > 0
        && d > 0
        && ba == b
        && bt == b
        && bai == b
        && bti == b
        && nt == n
        && aai == a
        && ati == a
        && da == d
        && dt_dim == d
        && target_e.dtype() == e_dt
        && matches!(a_dt, DType::F32 | DType::BF16)
        && matches!(e_dt, DType::F32 | DType::BF16);
    if !valid {
        return Err((act_e, actor_e, target_e, actor_idx, target_idx));
    }

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let act_c: Tensor<AdCuda, 3> = try_cast(act_e).ok().unwrap();
        let ae_c: Tensor<AdCuda, 3> = try_cast(actor_e).ok().unwrap();
        let te_c: Tensor<AdCuda, 3> = try_cast(target_e).ok().unwrap();
        let ai_c: Tensor<AdCuda, 2, BurnInt> = try_cast(actor_idx).ok().unwrap();
        let ti_c: Tensor<AdCuda, 2, BurnInt> = try_cast(target_idx).ok().unwrap();

        let act_ad = act_c.into_primitive().tensor();
        let ae_ad = ae_c.into_primitive().tensor();
        let te_ad = te_c.into_primitive().tensor();
        let ai_p = ai_c.into_primitive();
        let ti_p = ti_c.into_primitive();

        let out_ad = match FusedGatherPairAddBwd
            .prepare::<NoCheckpointing>([
                act_ad.node.clone(),
                ae_ad.node.clone(),
                te_ad.node.clone(),
            ])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let out = cuda_gather_pair_add_fwd(
                    act_ad.primitive,
                    ae_ad.primitive,
                    te_ad.primitive,
                    ai_p.clone(),
                    ti_p.clone(),
                );
                prep.finish((n, e_dt, ai_p, ti_p), out)
            }
            OpsKind::UnTracked(prep) => {
                let out = cuda_gather_pair_add_fwd(
                    act_ad.primitive,
                    ae_ad.primitive,
                    te_ad.primitive,
                    ai_p,
                    ti_p,
                );
                prep.finish(out)
            }
        };
        let out_t = Tensor::<AdCuda, 3>::from_primitive(TensorPrimitive::Float(out_ad));
        Ok(try_cast(out_t).ok().unwrap())
    } else if TypeId::of::<B>() == TypeId::of::<Cuda>() {
        let act_c: Tensor<Cuda, 3> = try_cast(act_e).ok().unwrap();
        let ae_c: Tensor<Cuda, 3> = try_cast(actor_e).ok().unwrap();
        let te_c: Tensor<Cuda, 3> = try_cast(target_e).ok().unwrap();
        let ai_c: Tensor<Cuda, 2, BurnInt> = try_cast(actor_idx).ok().unwrap();
        let ti_c: Tensor<Cuda, 2, BurnInt> = try_cast(target_idx).ok().unwrap();
        let out = cuda_gather_pair_add_fwd(
            act_c.into_primitive().tensor(),
            ae_c.into_primitive().tensor(),
            te_c.into_primitive().tensor(),
            ai_c.into_primitive(),
            ti_c.into_primitive(),
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        let act_c: Tensor<CudaBf16, 3> = try_cast(act_e).ok().unwrap();
        let ae_c: Tensor<CudaBf16, 3> = try_cast(actor_e).ok().unwrap();
        let te_c: Tensor<CudaBf16, 3> = try_cast(target_e).ok().unwrap();
        let ai_c: Tensor<CudaBf16, 2, BurnInt> = try_cast(actor_idx).ok().unwrap();
        let ti_c: Tensor<CudaBf16, 2, BurnInt> = try_cast(target_idx).ok().unwrap();
        let out = cuda_gather_pair_add_fwd(
            act_c.into_primitive().tensor(),
            ae_c.into_primitive().tensor(),
            te_c.into_primitive().tensor(),
            ai_c.into_primitive(),
            ti_c.into_primitive(),
        );
        let out_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    }
}

// ============================================================================
// Kernel #4: Fused Rectangular Policy Cross-Attention (`[B, A, H*32] x [B, N, H*32]`)
//   - `head_dim == 32`, `1 <= A <= 64`, `1 <= N <= 64`, zero permutes/casts.
//   - Dual-dtype `{F32, BF16}` + mixed `Q = F32, K/V/O = BF16` for zero-cast AMP-BF16.
//   - Blackwell Tensor-Core `mma.m16n8k16` (`ldmatrix.x4{.trans}`) when `K/V == BF16` and
//     supported; XOR-swizzled bank-conflict-free IEEE-FP32 scalar kernel otherwise.
// ============================================================================

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_bf16_frag_a<Q: Float>(
    src: &Array<Q>,
    base: usize,
    row_stride: usize,
    r0: u32,
    r1: u32,
    rows_u32: u32,
    c0: u32,
    d_off: u32,
) -> Array<Vector<bf16, Const<2>>> {
    let z = Vector::<bf16, Const<2>>::new(bf16::cast_from(f32::new(0.0_f32)));
    let mut v0 = z;
    let mut v1 = z;
    let mut v2 = z;
    let mut v3 = z;
    let c0_u = c0 as usize;
    if r0 < rows_u32 {
        let row0 = base + (r0 as usize) * row_stride + (d_off as usize);
        v0[0] = bf16::cast_from(src[row0 + c0_u]);
        v0[1] = bf16::cast_from(src[row0 + c0_u + 1usize]);
        v2[0] = bf16::cast_from(src[row0 + c0_u + 8usize]);
        v2[1] = bf16::cast_from(src[row0 + c0_u + 9usize]);
    }
    if r1 < rows_u32 {
        let row1 = base + (r1 as usize) * row_stride + (d_off as usize);
        v1[0] = bf16::cast_from(src[row1 + c0_u]);
        v1[1] = bf16::cast_from(src[row1 + c0_u + 1usize]);
        v3[0] = bf16::cast_from(src[row1 + c0_u + 8usize]);
        v3[1] = bf16::cast_from(src[row1 + c0_u + 9usize]);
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

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_row_4tiles<F: Float>(
    dst: &mut Array<F>,
    base: usize,
    row_stride: usize,
    r: u32,
    rows_u32: u32,
    c0: u32,
    reg_idx: usize,
    scale: f32,
    t0: &Array<Vector<f32, Const<2>>>,
    t1: &Array<Vector<f32, Const<2>>>,
    t2: &Array<Vector<f32, Const<2>>>,
    t3: &Array<Vector<f32, Const<2>>>,
) {
    if r < rows_u32 {
        let row = base + (r as usize) * row_stride;
        let c = c0 as usize;
        let v0 = t0[reg_idx];
        let v1 = t1[reg_idx];
        let v2 = t2[reg_idx];
        let v3 = t3[reg_idx];
        dst[row + c] = F::cast_from(v0[0] * scale);
        dst[row + c + 1usize] = F::cast_from(v0[1] * scale);
        dst[row + c + 8usize] = F::cast_from(v1[0] * scale);
        dst[row + c + 9usize] = F::cast_from(v1[1] * scale);
        dst[row + c + 16usize] = F::cast_from(v2[0] * scale);
        dst[row + c + 17usize] = F::cast_from(v2[1] * scale);
        dst[row + c + 24usize] = F::cast_from(v3[0] * scale);
        dst[row + c + 25usize] = F::cast_from(v3[1] * scale);
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn policy_cross_attn_mma_fwd_kernel<Q: Float, W: Float>(
    q: &Array<Q>,
    k: &Array<bf16>,
    v: &Array<bf16>,
    pad_penalty: &Array<W>,
    out: &mut Array<bf16>,
    lse_out: &mut Array<f32>,
    scale: f32,
    a_u32: u32,
    n_u32: u32,
    n_heads_u32: u32,
    #[comptime] save_lse: bool,
    #[comptime] num_q_tiles: u32,
    #[comptime] num_k_tiles: u32,
    #[define(Q)] _q_dt: StorageType,
    #[define(W)] _w_dt: StorageType,
) {
    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    let mut s_k = SharedMemory::<bf16>::new_aligned(
        comptime!((num_k_tiles as usize) * 16usize * 40usize),
        16usize,
    );
    let mut s_v = SharedMemory::<bf16>::new_aligned(
        comptime!((num_k_tiles as usize) * 16usize * 40usize),
        16usize,
    );

    let a = a_u32 as usize;
    let n = n_u32 as usize;
    let qkv_row_stride = (n_heads_u32 as usize) * 32usize;
    let q_base = (batch_idx as usize) * a * qkv_row_stride + (head_idx as usize) * 32usize;
    let kv_base = (batch_idx as usize) * n * qkv_row_stride + (head_idx as usize) * 32usize;
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * a * 2usize;

    let zero = f32::new(0.0_f32);
    let zero_bf16 = bf16::cast_from(zero);
    let neg_inf = f32::new(-3.4028234e38_f32);

    // Cooperative coalesced load of K & V into padded-stride (40 bf16 = 0 bank conflicts) SMEM.
    let warp_row_base = warp_id * 16u32;
    if warp_id < comptime!(num_k_tiles) {
        #[unroll]
        for ri in 0u32..16u32 {
            let r = warp_row_base + ri;
            let sm_idx = (r * 40u32 + lane) as usize;
            if r < n_u32 {
                let g_idx = kv_base + (r as usize) * qkv_row_stride + (lane as usize);
                s_k[sm_idx] = k[g_idx];
                s_v[sm_idx] = v[g_idx];
            } else {
                s_k[sm_idx] = zero_bf16;
                s_v[sm_idx] = zero_bf16;
            }
        }
    }

    sync_cube();

    if warp_id >= comptime!(num_q_tiles) {
        terminate!();
    }

    let g = lane >> 2u32;
    let t = lane & 3u32;
    let c0 = t * 2u32;
    let r0 = warp_row_base + g;
    let r1 = r0 + 8u32;
    let has_r0 = r0 < a_u32;
    let has_r1 = r1 < a_u32;

    let qa0 = load_bf16_frag_a(q, q_base, qkv_row_stride, r0, r1, a_u32, c0, 0u32);
    let qa1 = load_bf16_frag_a(q, q_base, qkv_row_stride, r0, r1, a_u32, c0, 16u32);

    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let sub_lane = lane & 7u32;
    let nth = lane >> 3u32;
    let ld_k_r_off = (nth >> 1u32) * 8u32 + sub_lane;
    let ld_k_c_off = (nth & 1u32) * 8u32;
    let ld_v_r_off = (nth & 1u32) * 8u32 + sub_lane;
    let ld_v_c_off = (nth >> 1u32) * 8u32;

    let zf2 = Vector::<f32, Const<2>>::new(zero);
    let mut zero_acc = Array::<Vector<f32, Const<2>>>::new(2usize);
    zero_acc[0] = zf2;
    zero_acc[1] = zf2;

    let mut b_lo = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut b_hi = Array::<Vector<bf16, Const<2>>>::new(2usize);

    let mut s_r0 = Array::<f32>::new(comptime!((num_k_tiles * 4u32) as usize));
    let mut s_r1 = Array::<f32>::new(comptime!((num_k_tiles * 4u32) as usize));

    #[unroll]
    for kt in 0u32..num_k_tiles {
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

        if col0 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col0 as usize)]);
            s_r0[base_s] = if has_r0 { acc_lo[0][0] * scale + pad_v } else { neg_inf };
            s_r1[base_s] = if has_r1 { acc_lo[1][0] * scale + pad_v } else { neg_inf };
        } else {
            s_r0[base_s] = neg_inf;
            s_r1[base_s] = neg_inf;
        }
        if col1 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col1 as usize)]);
            s_r0[base_s + 1usize] = if has_r0 { acc_lo[0][1] * scale + pad_v } else { neg_inf };
            s_r1[base_s + 1usize] = if has_r1 { acc_lo[1][1] * scale + pad_v } else { neg_inf };
        } else {
            s_r0[base_s + 1usize] = neg_inf;
            s_r1[base_s + 1usize] = neg_inf;
        }
        if col2 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col2 as usize)]);
            s_r0[base_s + 2usize] = if has_r0 { acc_hi[0][0] * scale + pad_v } else { neg_inf };
            s_r1[base_s + 2usize] = if has_r1 { acc_hi[1][0] * scale + pad_v } else { neg_inf };
        } else {
            s_r0[base_s + 2usize] = neg_inf;
            s_r1[base_s + 2usize] = neg_inf;
        }
        if col3 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col3 as usize)]);
            s_r0[base_s + 3usize] = if has_r0 { acc_hi[0][1] * scale + pad_v } else { neg_inf };
            s_r1[base_s + 3usize] = if has_r1 { acc_hi[1][1] * scale + pad_v } else { neg_inf };
        } else {
            s_r0[base_s + 3usize] = neg_inf;
            s_r1[base_s + 3usize] = neg_inf;
        }
    }

    // 2-shuffle exact FP32 register softmax.
    let mut m0 = neg_inf;
    let mut m1 = neg_inf;
    #[unroll]
    for idx in 0usize..comptime!((num_k_tiles * 4u32) as usize) {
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
    for kt in 0u32..num_k_tiles {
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
    #[unroll]
    for kt in 0u32..num_k_tiles {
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

    let one = f32::new(1.0_f32);
    store_row_4tiles(out, q_base, qkv_row_stride, r0, a_u32, c0, 0usize, one, &o0, &o1, &o2, &o3);
    store_row_4tiles(out, q_base, qkv_row_stride, r1, a_u32, c0, 1usize, one, &o0, &o1, &o2, &o3);
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_bf16x2_frag_a_generic<Q: Float>(
    src: &Array<Vector<Q, Const<2>>>,
    base_v2: usize,
    row_stride_v2: usize,
    r0: u32,
    r1: u32,
    rows_u32: u32,
    t: u32,
    d_off_v2: usize,
) -> Array<Vector<bf16, Const<2>>> {
    let z = Vector::<bf16, Const<2>>::new(bf16::cast_from(f32::new(0.0_f32)));
    let mut v0 = z;
    let mut v1 = z;
    let mut v2 = z;
    let mut v3 = z;
    let tu = t as usize;
    if r0 < rows_u32 {
        let row0 = base_v2 + (r0 as usize) * row_stride_v2 + d_off_v2;
        let p0 = src[row0 + tu];
        let p2 = src[row0 + tu + 4usize];
        v0[0] = bf16::cast_from(p0[0]);
        v0[1] = bf16::cast_from(p0[1]);
        v2[0] = bf16::cast_from(p2[0]);
        v2[1] = bf16::cast_from(p2[1]);
    }
    if r1 < rows_u32 {
        let row1 = base_v2 + (r1 as usize) * row_stride_v2 + d_off_v2;
        let p1 = src[row1 + tu];
        let p3 = src[row1 + tu + 4usize];
        v1[0] = bf16::cast_from(p1[0]);
        v1[1] = bf16::cast_from(p1[1]);
        v3[0] = bf16::cast_from(p3[0]);
        v3[1] = bf16::cast_from(p3[1]);
    }
    let mut frag = Array::<Vector<bf16, Const<2>>>::new(4usize);
    frag[0] = v0;
    frag[1] = v1;
    frag[2] = v2;
    frag[3] = v3;
    frag
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_bf16x2_row_4tiles(
    dst: &mut Array<Vector<bf16, Const<2>>>,
    base_v2: usize,
    row_stride_v2: usize,
    r: u32,
    rows_u32: u32,
    t: u32,
    reg_idx: usize,
    t0: &Array<Vector<f32, Const<2>>>,
    t1: &Array<Vector<f32, Const<2>>>,
    t2: &Array<Vector<f32, Const<2>>>,
    t3: &Array<Vector<f32, Const<2>>>,
) {
    if r < rows_u32 {
        let row = base_v2 + (r as usize) * row_stride_v2;
        let tu = t as usize;
        let v0 = t0[reg_idx];
        let v1 = t1[reg_idx];
        let v2 = t2[reg_idx];
        let v3 = t3[reg_idx];
        let mut o0 = Vector::<bf16, Const<2>>::empty();
        o0[0] = bf16::cast_from(v0[0]);
        o0[1] = bf16::cast_from(v0[1]);
        let mut o1 = Vector::<bf16, Const<2>>::empty();
        o1[0] = bf16::cast_from(v1[0]);
        o1[1] = bf16::cast_from(v1[1]);
        let mut o2 = Vector::<bf16, Const<2>>::empty();
        o2[0] = bf16::cast_from(v2[0]);
        o2[1] = bf16::cast_from(v2[1]);
        let mut o3 = Vector::<bf16, Const<2>>::empty();
        o3[0] = bf16::cast_from(v3[0]);
        o3[1] = bf16::cast_from(v3[1]);
        dst[row + tu] = o0;
        dst[row + tu + 4usize] = o1;
        dst[row + tu + 8usize] = o2;
        dst[row + tu + 12usize] = o3;
    }
}

/// Wave 39D: 1-warp streaming rectangular Policy Cross-Attention MMA forward (`A <= 16`).
/// Streams K/V tiles through a single stride-40 `16x40` SMEM tile (1.28 KiB, zero dead warps,
/// `sync_plane()` only) using 128-bit `bf16x8` (`Vector<bf16, Const<8>>`) K/V loads,
/// `Vector<Q, Const<2>>` Q loads, and `bf16x2` O stores.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn policy_cross_attn_mma_fwd_1w_v8_w39d_kernel<Q: Float, W: Float>(
    q: &Array<Vector<Q, Const<2>>>,
    k: &Array<Vector<bf16, Const<8>>>,
    v: &Array<Vector<bf16, Const<8>>>,
    pad_penalty: &Array<W>,
    out: &mut Array<Vector<bf16, Const<2>>>,
    lse_out: &mut Array<f32>,
    scale: f32,
    a_u32: u32,
    n_u32: u32,
    n_heads_u32: u32,
    #[comptime] save_lse: bool,
    #[comptime] num_k_tiles: u32,
    #[define(Q)] _q_dt: StorageType,
    #[define(W)] _w_dt: StorageType,
) {
    let lane = UNIT_POS_X;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    let mut s_kv = SharedMemory::<bf16>::new_aligned(16usize * 40usize, 16usize);

    let a = a_u32 as usize;
    let n = n_u32 as usize;
    let qkv_row_stride_v2 = (n_heads_u32 as usize) * 16usize;
    let qkv_row_stride_v8 = (n_heads_u32 as usize) * 4usize;
    let q_base_v2 = (batch_idx as usize) * a * qkv_row_stride_v2 + (head_idx as usize) * 16usize;
    let kv_base_v8 = (batch_idx as usize) * n * qkv_row_stride_v8 + (head_idx as usize) * 4usize;
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * a * 2usize;

    let zero = f32::new(0.0_f32);
    let zero_bf16 = bf16::cast_from(zero);
    let neg_inf = f32::new(-3.4028234e38_f32);

    let g = lane >> 2u32;
    let t = lane & 3u32;
    let c0 = t * 2u32;
    let r0 = g;
    let r1 = g + 8u32;
    let has_r0 = r0 < a_u32;
    let has_r1 = r1 < a_u32;

    let qa0 = load_bf16x2_frag_a_generic(q, q_base_v2, qkv_row_stride_v2, r0, r1, a_u32, t, 0usize);
    let qa1 = load_bf16x2_frag_a_generic(q, q_base_v2, qkv_row_stride_v2, r0, r1, a_u32, t, 8usize);

    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let sub_lane = lane & 7u32;
    let nth = lane >> 3u32;
    let ld_k_r_off = (nth >> 1u32) * 8u32 + sub_lane;
    let ld_k_c_off = (nth & 1u32) * 8u32;
    let ld_v_r_off = (nth & 1u32) * 8u32 + sub_lane;
    let ld_v_c_off = (nth >> 1u32) * 8u32;
    let k_off0 = (ld_k_r_off * 40u32 + ld_k_c_off) as usize;
    let k_off1 = k_off0 + 16usize;
    let v_off0 = (ld_v_r_off * 40u32 + ld_v_c_off) as usize;
    let v_off1 = v_off0 + 16usize;

    let col_v8 = t;
    let col_bf16 = col_v8 << 3u32;

    let zf2 = Vector::<f32, Const<2>>::new(zero);
    let mut zero_acc = Array::<Vector<f32, Const<2>>>::new(2usize);
    zero_acc[0] = zf2;
    zero_acc[1] = zf2;

    let mut b_lo = Array::<Vector<bf16, Const<2>>>::new(2usize);
    let mut b_hi = Array::<Vector<bf16, Const<2>>>::new(2usize);

    let mut s_r0 = Array::<f32>::new(comptime!((num_k_tiles * 4u32) as usize));
    let mut s_r1 = Array::<f32>::new(comptime!((num_k_tiles * 4u32) as usize));

    #[unroll]
    for kt in 0u32..num_k_tiles {
        let k_base = kt * 16u32;
        #[unroll]
        for bi in 0u32..2u32 {
            let r_local = (bi << 3u32) + g;
            let r = k_base + r_local;
            let sm_idx = (r_local * 40u32 + col_bf16) as usize;
            if r < n_u32 {
                let kv = k[kv_base_v8 + (r as usize) * qkv_row_stride_v8 + (col_v8 as usize)];
                #[unroll]
                for j in 0usize..8usize {
                    s_kv[sm_idx + j] = kv[j];
                }
            } else {
                #[unroll]
                for j in 0usize..8usize {
                    s_kv[sm_idx + j] = zero_bf16;
                }
            }
        }
        sync_plane();

        let kb0 = def.load_matrix::<bf16, Const<2>>(
            &s_kv.slice(k_off0, k_off0 + 8usize),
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

        let kb1 = def.load_matrix::<bf16, Const<2>>(
            &s_kv.slice(k_off1, k_off1 + 8usize),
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
        sync_plane();

        let base_s = (kt * 4u32) as usize;
        let col0 = k_base + c0;
        let col1 = col0 + 1u32;
        let col2 = col0 + 8u32;
        let col3 = col0 + 9u32;

        if col0 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col0 as usize)]);
            s_r0[base_s] = if has_r0 { acc_lo[0][0] * scale + pad_v } else { neg_inf };
            s_r1[base_s] = if has_r1 { acc_lo[1][0] * scale + pad_v } else { neg_inf };
        } else {
            s_r0[base_s] = neg_inf;
            s_r1[base_s] = neg_inf;
        }
        if col1 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col1 as usize)]);
            s_r0[base_s + 1usize] = if has_r0 { acc_lo[0][1] * scale + pad_v } else { neg_inf };
            s_r1[base_s + 1usize] = if has_r1 { acc_lo[1][1] * scale + pad_v } else { neg_inf };
        } else {
            s_r0[base_s + 1usize] = neg_inf;
            s_r1[base_s + 1usize] = neg_inf;
        }
        if col2 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col2 as usize)]);
            s_r0[base_s + 2usize] = if has_r0 { acc_hi[0][0] * scale + pad_v } else { neg_inf };
            s_r1[base_s + 2usize] = if has_r1 { acc_hi[1][0] * scale + pad_v } else { neg_inf };
        } else {
            s_r0[base_s + 2usize] = neg_inf;
            s_r1[base_s + 2usize] = neg_inf;
        }
        if col3 < n_u32 {
            let pad_v = f32::cast_from(pad_penalty[pad_base + (col3 as usize)]);
            s_r0[base_s + 3usize] = if has_r0 { acc_hi[0][1] * scale + pad_v } else { neg_inf };
            s_r1[base_s + 3usize] = if has_r1 { acc_hi[1][1] * scale + pad_v } else { neg_inf };
        } else {
            s_r0[base_s + 3usize] = neg_inf;
            s_r1[base_s + 3usize] = neg_inf;
        }
    }

    let mut m0 = neg_inf;
    let mut m1 = neg_inf;
    #[unroll]
    for idx in 0usize..comptime!((num_k_tiles * 4u32) as usize) {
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
    for kt in 0u32..num_k_tiles {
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
    #[unroll]
    for kt in 0u32..num_k_tiles {
        let k_base = kt * 16u32;
        #[unroll]
        for bi in 0u32..2u32 {
            let r_local = (bi << 3u32) + g;
            let r = k_base + r_local;
            let sm_idx = (r_local * 40u32 + col_bf16) as usize;
            if r < n_u32 {
                let vv = v[kv_base_v8 + (r as usize) * qkv_row_stride_v8 + (col_v8 as usize)];
                #[unroll]
                for j in 0usize..8usize {
                    s_kv[sm_idx + j] = vv[j];
                }
            } else {
                #[unroll]
                for j in 0usize..8usize {
                    s_kv[sm_idx + j] = zero_bf16;
                }
            }
        }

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

        sync_plane();

        let vb0 = def.load_matrix::<bf16, Const<2>>(
            &s_kv.slice(v_off0, v_off0 + 8usize),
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

        let vb1 = def.load_matrix::<bf16, Const<2>>(
            &s_kv.slice(v_off1, v_off1 + 8usize),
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
        sync_plane();
    }

    store_bf16x2_row_4tiles(out, q_base_v2, qkv_row_stride_v2, r0, a_u32, t, 0usize, &o0, &o1, &o2, &o3);
    store_bf16x2_row_4tiles(out, q_base_v2, qkv_row_stride_v2, r1, a_u32, t, 1usize, &o0, &o1, &o2, &o3);
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn policy_cross_attn_mma_bwd_kernel<Q: Float, W: Float>(
    q: &Array<Q>,
    k: &Array<bf16>,
    v: &Array<bf16>,
    pad_penalty: &Array<W>,
    out: &Array<bf16>,
    lse: &Array<f32>,
    d_out: &Array<bf16>,
    d_q: &mut Array<Q>,
    d_k: &mut Array<bf16>,
    d_v: &mut Array<bf16>,
    scale: f32,
    a_u32: u32,
    n_u32: u32,
    n_heads_u32: u32,
    write_qkv_mask: u32,
    #[comptime] num_q_tiles: u32,
    #[comptime] num_k_tiles: u32,
    #[comptime] num_warps: u32,
    #[define(Q)] _q_dt: StorageType,
    #[define(W)] _w_dt: StorageType,
) {
    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    let mat_stride = comptime!((num_k_tiles * 16u32 + 8u32) as usize);
    let mut s_a = SharedMemory::<bf16>::new_aligned(
        comptime!((num_warps as usize) * 16usize * 40usize),
        16usize,
    );
    let mut s_b = SharedMemory::<bf16>::new_aligned(
        comptime!((num_warps as usize) * 16usize * 40usize),
        16usize,
    );
    let mut s_p = SharedMemory::<bf16>::new_aligned(
        comptime!((num_q_tiles as usize) * 16usize * mat_stride),
        16usize,
    );
    let mut s_ds = SharedMemory::<bf16>::new_aligned(
        comptime!((num_q_tiles as usize) * 16usize * mat_stride),
        16usize,
    );

    let a = a_u32 as usize;
    let n = n_u32 as usize;
    let qkv_row_stride = (n_heads_u32 as usize) * 32usize;
    let q_base = (batch_idx as usize) * a * qkv_row_stride + (head_idx as usize) * 32usize;
    let kv_base = (batch_idx as usize) * n * qkv_row_stride + (head_idx as usize) * 32usize;
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * a * 2usize;

    let zero = f32::new(0.0_f32);
    let zero_bf16 = bf16::cast_from(zero);

    let warp_row_base = warp_id * 16u32;
    if warp_id < comptime!(num_k_tiles) {
        #[unroll]
        for ri in 0u32..16u32 {
            let r = warp_row_base + ri;
            let sm_idx = (r * 40u32 + lane) as usize;
            if r < n_u32 {
                let g_idx = kv_base + (r as usize) * qkv_row_stride + (lane as usize);
                s_a[sm_idx] = k[g_idx];
                s_b[sm_idx] = v[g_idx];
            } else {
                s_a[sm_idx] = zero_bf16;
                s_b[sm_idx] = zero_bf16;
            }
        }
    }

    sync_cube();

    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 8usize, 16usize);
    let g = lane >> 2u32;
    let t = lane & 3u32;
    let c0 = t * 2u32;
    let r0 = warp_row_base + g;
    let r1 = r0 + 8u32;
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

    if warp_id < comptime!(num_q_tiles) {
        let has_r0 = r0 < a_u32;
        let has_r1 = r1 < a_u32;
        let qa0 = load_bf16_frag_a(q, q_base, qkv_row_stride, r0, r1, a_u32, c0, 0u32);
        let qa1 = load_bf16_frag_a(q, q_base, qkv_row_stride, r0, r1, a_u32, c0, 16u32);
        let doa0 = load_bf16_frag_a(d_out, q_base, qkv_row_stride, r0, r1, a_u32, c0, 0u32);
        let doa1 = load_bf16_frag_a(d_out, q_base, qkv_row_stride, r0, r1, a_u32, c0, 16u32);

        let mut d_r0 = zero;
        if has_r0 {
            let row0 = q_base + (r0 as usize) * qkv_row_stride;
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
            let row1 = q_base + (r1 as usize) * qkv_row_stride;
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

        let write_dq = (write_qkv_mask & 1u32) != 0u32;
        let mut dsa = Array::<Vector<bf16, Const<2>>>::new(4usize);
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

        let sm_row0 = (r0 as usize) * mat_stride;
        let sm_row1 = (r1 as usize) * mat_stride;

        #[unroll]
        for kt in 0u32..num_k_tiles {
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
                        let p = (s_lo[0][0] * scale + pad_v - m_r0).exp() * inv_l_r0;
                        p0_b = bf16::cast_from(p);
                        ds0_b = bf16::cast_from(p * (dp_lo[0][0] - d_r0));
                    }
                    if has_r1 {
                        let p = (s_lo[1][0] * scale + pad_v - m_r1).exp() * inv_l_r1;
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
                        let p = (s_lo[0][1] * scale + pad_v - m_r0).exp() * inv_l_r0;
                        p0_b = bf16::cast_from(p);
                        ds0_b = bf16::cast_from(p * (dp_lo[0][1] - d_r0));
                    }
                    if has_r1 {
                        let p = (s_lo[1][1] * scale + pad_v - m_r1).exp() * inv_l_r1;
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
                        let p = (s_hi[0][0] * scale + pad_v - m_r0).exp() * inv_l_r0;
                        p0_b = bf16::cast_from(p);
                        ds0_b = bf16::cast_from(p * (dp_hi[0][0] - d_r0));
                    }
                    if has_r1 {
                        let p = (s_hi[1][0] * scale + pad_v - m_r1).exp() * inv_l_r1;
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
                        let p = (s_hi[0][1] * scale + pad_v - m_r0).exp() * inv_l_r0;
                        p0_b = bf16::cast_from(p);
                        ds0_b = bf16::cast_from(p * (dp_hi[0][1] - d_r0));
                    }
                    if has_r1 {
                        let p = (s_hi[1][1] * scale + pad_v - m_r1).exp() * inv_l_r1;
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
            store_row_4tiles(d_q, q_base, qkv_row_stride, r0, a_u32, c0, 0usize, scale, &dq0, &dq1, &dq2, &dq3);
            store_row_4tiles(d_q, q_base, qkv_row_stride, r1, a_u32, c0, 1usize, scale, &dq0, &dq1, &dq2, &dq3);
        }
    }

    let write_dk = (write_qkv_mask & 2u32) != 0u32;
    let write_dv = (write_qkv_mask & 4u32) != 0u32;
    if write_dk || write_dv {
        sync_cube();

        if warp_id < comptime!(num_q_tiles) {
            #[unroll]
            for ri in 0u32..16u32 {
                let r = warp_row_base + ri;
                let sm_idx = (r * 40u32 + lane) as usize;
                if r < a_u32 {
                    let g_idx = q_base + (r as usize) * qkv_row_stride + (lane as usize);
                    s_a[sm_idx] = bf16::cast_from(q[g_idx]);
                    s_b[sm_idx] = d_out[g_idx];
                } else {
                    s_a[sm_idx] = zero_bf16;
                    s_b[sm_idx] = zero_bf16;
                }
            }
        }

        sync_cube();

        if warp_id < comptime!(num_k_tiles) {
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
            for it in 0u32..num_q_tiles {
                let i_base = it * 16u32;
                let mat_off = ((i_base + ld_k_r_off) as usize) * mat_stride
                    + ((j_base + ld_k_c_off) as usize);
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
                store_row_4tiles(d_k, kv_base, qkv_row_stride, r0, n_u32, c0, 0usize, scale, &dk0, &dk1, &dk2, &dk3);
                store_row_4tiles(d_k, kv_base, qkv_row_stride, r1, n_u32, c0, 1usize, scale, &dk0, &dk1, &dk2, &dk3);
            }
            if write_dv {
                store_row_4tiles(d_v, kv_base, qkv_row_stride, r0, n_u32, c0, 0usize, one, &dv0, &dv1, &dv2, &dv3);
                store_row_4tiles(d_v, kv_base, qkv_row_stride, r1, n_u32, c0, 1usize, one, &dv0, &dv1, &dv2, &dv3);
            }
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn policy_cross_attn_scalar_fwd_kernel<Q: Float, F: Float, W: Float>(
    q: &Array<Q>,
    k: &Array<F>,
    v: &Array<F>,
    pad_penalty: &Array<W>,
    out: &mut Array<F>,
    lse_out: &mut Array<f32>,
    scale: f32,
    a_u32: u32,
    n_u32: u32,
    n_heads_u32: u32,
    #[comptime] save_lse: bool,
    #[comptime] n_tile: u32,
    #[define(Q)] _q_dt: StorageType,
    #[define(F)] _f_dt: StorageType,
    #[define(W)] _w_dt: StorageType,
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

    let a = a_u32 as usize;
    let n = n_u32 as usize;
    let qkv_row_stride = (n_heads_u32 as usize) * 32usize;
    let q_base = (batch_idx as usize) * a * qkv_row_stride + (head_idx as usize) * 32usize;
    let kv_base = (batch_idx as usize) * n * qkv_row_stride + (head_idx as usize) * 32usize;
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * a * 2usize;

    let zero = f32::new(0.0_f32);
    let neg_inf = f32::new(-3.4028234e38_f32);

    let kv_steps = comptime!(if n_tile == 0 {
        2u32
    } else if n_tile == 1 {
        4u32
    } else {
        8u32
    });
    #[unroll]
    for step in 0u32..kv_steps {
        let r = warp_id + step * 8u32;
        let sm_idx = ((r << 5u32) | (lane ^ (r & 31u32))) as usize;
        if r < n_u32 {
            let g_idx = kv_base + (r as usize) * qkv_row_stride + (lane as usize);
            s_k[sm_idx] = f32::cast_from(k[g_idx]);
            s_v[sm_idx] = f32::cast_from(v[g_idx]);
        } else {
            s_k[sm_idx] = zero;
            s_v[sm_idx] = zero;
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
    while i0 < a_u32 {
        let i1 = i0 + 8u32;
        let has_i1 = i1 < a_u32;

        let row_g0 = q_base + (i0 as usize) * qkv_row_stride + (lane as usize);
        let q0_d = f32::cast_from(q[row_g0]) * scale;
        let row_g1 = q_base + (i1 as usize) * qkv_row_stride + (lane as usize);
        let mut q1_d = zero;
        if has_i1 {
            q1_d = f32::cast_from(q[row_g1]) * scale;
        }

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

        // Row i0 softmax
        let s0_0 = if b0 { acc0_0 + pad0 } else { neg_inf };
        if comptime!(n_tile < 2) {
            let m0 = plane_max(s0_0);
            let e0 = if b0 { (s0_0 - m0).exp() } else { zero };
            let l0 = plane_sum(e0);
            let inv_l0 = if l0 > zero { f32::new(1.0_f32) / l0 } else { zero };
            if comptime!(save_lse) {
                if lane == 0u32 {
                    let lse_idx = lse_base + (i0 as usize) * 2usize;
                    lse_out[lse_idx] = m0;
                    lse_out[lse_idx + 1usize] = inv_l0;
                }
            }
            if comptime!(n_tile == 0) {
                if lane < 16u32 {
                    s_p[(sp_row0 + lane) as usize] = e0 * inv_l0;
                }
            } else {
                s_p[(sp_row0 + lane) as usize] = e0 * inv_l0;
            }
        } else {
            let s0_1 = if b1 { acc0_1 + pad1 } else { neg_inf };
            let m0 = plane_max(s0_0.max(s0_1));
            let e0 = if b0 { (s0_0 - m0).exp() } else { zero };
            let e1 = if b1 { (s0_1 - m0).exp() } else { zero };
            let l0 = plane_sum(e0 + e1);
            let inv_l0 = if l0 > zero { f32::new(1.0_f32) / l0 } else { zero };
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

        // Row i1 softmax
        if has_i1 {
            let s1_0 = if b0 { acc1_0 + pad0 } else { neg_inf };
            if comptime!(n_tile < 2) {
                let m1 = plane_max(s1_0);
                let e0 = if b0 { (s1_0 - m1).exp() } else { zero };
                let l1 = plane_sum(e0);
                let inv_l1 = if l1 > zero { f32::new(1.0_f32) / l1 } else { zero };
                if comptime!(save_lse) {
                    if lane == 0u32 {
                        let lse_idx = lse_base + (i1 as usize) * 2usize;
                        lse_out[lse_idx] = m1;
                        lse_out[lse_idx + 1usize] = inv_l1;
                    }
                }
                if comptime!(n_tile == 0) {
                    if lane < 16u32 {
                        s_p[(sp_row1 + lane) as usize] = e0 * inv_l1;
                    }
                } else {
                    s_p[(sp_row1 + lane) as usize] = e0 * inv_l1;
                }
            } else {
                let s1_1 = if b1 { acc1_1 + pad1 } else { neg_inf };
                let m1 = plane_max(s1_0.max(s1_1));
                let e0 = if b0 { (s1_0 - m1).exp() } else { zero };
                let e1 = if b1 { (s1_1 - m1).exp() } else { zero };
                let l1 = plane_sum(e0 + e1);
                let inv_l1 = if l1 > zero { f32::new(1.0_f32) / l1 } else { zero };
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

        out[row_g0] = F::cast_from(o0_d);
        if has_i1 {
            out[row_g1] = F::cast_from(o1_d);
        }

        i0 += 16u32;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn policy_cross_attn_scalar_bwd_kernel<Q: Float, F: Float, W: Float>(
    q: &Array<Q>,
    k: &Array<F>,
    v: &Array<F>,
    pad_penalty: &Array<W>,
    out: &Array<F>,
    lse: &Array<f32>,
    d_out: &Array<F>,
    d_q: &mut Array<Q>,
    d_k: &mut Array<F>,
    d_v: &mut Array<F>,
    scale: f32,
    a_u32: u32,
    n_u32: u32,
    n_heads_u32: u32,
    write_qkv_mask: u32,
    #[comptime] a_tile: u32,
    #[comptime] n_tile: u32,
    #[define(Q)] _q_dt: StorageType,
    #[define(F)] _f_dt: StorageType,
    #[define(W)] _w_dt: StorageType,
) {
    let lane = UNIT_POS_X;
    let warp_id = UNIT_POS_Y;
    let head_idx = CUBE_POS_X;
    let batch_idx = CUBE_POS_Y;
    let bh_idx = batch_idx * n_heads_u32 + head_idx;

    let tile_a = comptime!(if a_tile == 0 {
        16usize
    } else if a_tile == 1 {
        32usize
    } else {
        64usize
    });
    let tile_n = comptime!(if n_tile == 0 {
        16usize
    } else if n_tile == 1 {
        32usize
    } else {
        64usize
    });
    let max_tile = comptime!(if tile_a > tile_n { tile_a } else { tile_n });

    let mut s_a = SharedMemory::<f32>::new(comptime!(max_tile * 32usize));
    let mut s_b = SharedMemory::<f32>::new(comptime!(max_tile * 32usize));
    let mut s_p = SharedMemory::<f32>::new(comptime!(tile_a * tile_n));
    let mut s_ds = SharedMemory::<f32>::new(comptime!(tile_a * tile_n));

    let a = a_u32 as usize;
    let n = n_u32 as usize;
    let qkv_row_stride = (n_heads_u32 as usize) * 32usize;
    let q_base = (batch_idx as usize) * a * qkv_row_stride + (head_idx as usize) * 32usize;
    let kv_base = (batch_idx as usize) * n * qkv_row_stride + (head_idx as usize) * 32usize;
    let pad_base = (batch_idx as usize) * n;
    let lse_base = (bh_idx as usize) * a * 2usize;

    let zero = f32::new(0.0_f32);

    // Phase 1 load: K -> s_a, V -> s_b
    let kv_steps = comptime!((tile_n / 8usize) as u32);
    #[unroll]
    for step in 0u32..kv_steps {
        let r = warp_id + step * 8u32;
        let sm_idx = ((r << 5u32) | (lane ^ (r & 31u32))) as usize;
        if r < n_u32 {
            let g_idx = kv_base + (r as usize) * qkv_row_stride + (lane as usize);
            s_a[sm_idx] = f32::cast_from(k[g_idx]);
            s_b[sm_idx] = f32::cast_from(v[g_idx]);
        } else {
            s_a[sm_idx] = zero;
            s_b[sm_idx] = zero;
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

    let write_dq = (write_qkv_mask & 1u32) != 0u32;
    let kv_lane = if comptime!(n_tile == 0) {
        lane & 15u32
    } else {
        lane
    };
    let kv_row0 = kv_lane << 5u32;
    let kv_row1 = (lane + 32u32) << 5u32;

    let mut i = warp_id;
    while i < a_u32 {
        let row_g = q_base + (i as usize) * qkv_row_stride + (lane as usize);
        let q_d = f32::cast_from(q[row_g]) * scale;
        let o_d = f32::cast_from(out[row_g]);
        let do_d = f32::cast_from(d_out[row_g]);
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

        let sp_base = (i as usize) * tile_n;
        let p0 = if b0 {
            (s0 + pad0 - m_i).exp() * inv_l_i
        } else {
            zero
        };
        let ds0 = p0 * (dp0 - d_i);
        if comptime!(n_tile == 0) {
            if lane < 16u32 {
                s_p[sp_base + (lane as usize)] = p0;
                s_ds[sp_base + (lane as usize)] = ds0;
            }
        } else {
            s_p[sp_base + (lane as usize)] = p0;
            s_ds[sp_base + (lane as usize)] = ds0;
        }
        if comptime!(n_tile == 2) {
            let p1 = if b1 {
                (s1 + pad1 - m_i).exp() * inv_l_i
            } else {
                zero
            };
            let ds1 = p1 * (dp1 - d_i);
            s_p[sp_base + (c1 as usize)] = p1;
            s_ds[sp_base + (c1 as usize)] = ds1;
        }

        sync_plane();

        if write_dq {
            let mut dq_d = zero;
            let mut j = 0u32;
            while j + 4u32 <= n_u32 {
                #[unroll]
                for u in 0u32..4u32 {
                    let ju = j + u;
                    let k_jd = s_a[((ju << 5u32) | (lane ^ (ju & 31u32))) as usize];
                    dq_d += s_ds[sp_base + (ju as usize)] * k_jd;
                }
                j += 4u32;
            }
            while j < n_u32 {
                let k_jd = s_a[((j << 5u32) | (lane ^ (j & 31u32))) as usize];
                dq_d += s_ds[sp_base + (j as usize)] * k_jd;
                j += 1u32;
            }
            d_q[row_g] = Q::cast_from(dq_d * scale);
        }

        i += 8u32;
    }

    let write_dk = (write_qkv_mask & 2u32) != 0u32;
    let write_dv = (write_qkv_mask & 4u32) != 0u32;
    if write_dk || write_dv {
        sync_cube();

        let q_steps = comptime!((tile_a / 8usize) as u32);
        #[unroll]
        for step in 0u32..q_steps {
            let r = warp_id + step * 8u32;
            let sm_idx = ((r << 5u32) | (lane ^ (r & 31u32))) as usize;
            if r < a_u32 {
                let g_idx = q_base + (r as usize) * qkv_row_stride + (lane as usize);
                s_a[sm_idx] = f32::cast_from(q[g_idx]);
                s_b[sm_idx] = f32::cast_from(d_out[g_idx]);
            } else {
                s_a[sm_idx] = zero;
                s_b[sm_idx] = zero;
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

            let mut ri = 0u32;
            while ri + 4u32 <= a_u32 {
                #[unroll]
                for u in 0u32..4u32 {
                    let ru = ri + u;
                    let sm_q = ((ru << 5u32) | (lane ^ (ru & 31u32))) as usize;
                    let q_id = s_a[sm_q];
                    let do_id = s_b[sm_q];
                    let row_sp = (ru as usize) * tile_n;
                    if write_dk {
                        dk0_d += s_ds[row_sp + (j0 as usize)] * q_id;
                        if has_j1 {
                            dk1_d += s_ds[row_sp + (j1 as usize)] * q_id;
                        }
                    }
                    if write_dv {
                        dv0_d += s_p[row_sp + (j0 as usize)] * do_id;
                        if has_j1 {
                            dv1_d += s_p[row_sp + (j1 as usize)] * do_id;
                        }
                    }
                }
                ri += 4u32;
            }
            while ri < a_u32 {
                let sm_q = ((ri << 5u32) | (lane ^ (ri & 31u32))) as usize;
                let q_id = s_a[sm_q];
                let do_id = s_b[sm_q];
                let row_sp = (ri as usize) * tile_n;
                if write_dk {
                    dk0_d += s_ds[row_sp + (j0 as usize)] * q_id;
                    if has_j1 {
                        dk1_d += s_ds[row_sp + (j1 as usize)] * q_id;
                    }
                }
                if write_dv {
                    dv0_d += s_p[row_sp + (j0 as usize)] * do_id;
                    if has_j1 {
                        dv1_d += s_p[row_sp + (j1 as usize)] * do_id;
                    }
                }
                ri += 1u32;
            }

            let g0 = kv_base + (j0 as usize) * qkv_row_stride + (lane as usize);
            if write_dk {
                d_k[g0] = F::cast_from(dk0_d * scale);
            }
            if write_dv {
                d_v[g0] = F::cast_from(dv0_d);
            }
            if has_j1 {
                let g1 = kv_base + (j1 as usize) * qkv_row_stride + (lane as usize);
                if write_dk {
                    d_k[g1] = F::cast_from(dk1_d * scale);
                }
                if write_dv {
                    d_v[g1] = F::cast_from(dv1_d);
                }
            }

            j0 += 16u32;
        }
    }
}

#[derive(Debug)]
struct PolicyCrossAttnFwdOp {
    q: TensorIr,
    k: TensorIr,
    v: TensorIr,
    pad_penalty: TensorIr,
    out: TensorIr,
    lse: Option<TensorIr>,
    scale: f32,
    n_heads: usize,
}

impl Operation<CudaRt> for PolicyCrossAttnFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let q = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.q));
        let k = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.k));
        let v = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.v));
        let pad = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.pad_penalty));

        let q_dt = q.dtype;
        let kv_dt = k.dtype;
        let w_dt = pad.dtype;
        let batch = self.q.shape[0];
        let a = self.q.shape[1];
        let n = self.k.shape[1];

        let out = empty_device_contiguous_dtype(
            q.client.clone(),
            q.device.clone(),
            self.out.shape.clone(),
            kv_dt,
        );
        let lse_t = self.lse.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                q.client.clone(),
                q.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });

        if batch > 0 && self.n_heads > 0 && a > 0 && n > 0 {
            let save_lse = lse_t.is_some();
            let lse_arg = match lse_t {
                Some(ref l) => l.clone().into_array_arg(),
                None => empty_device_contiguous_dtype(
                    q.client.clone(),
                    q.device.clone(),
                    Shape::from([1]),
                    DType::F32,
                )
                .into_array_arg(),
            };
            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            if kv_dt == DType::BF16 && client_supports_bf16_mma(&out.client) {
                let num_q_tiles = a.div_ceil(16) as u32;
                let num_k_tiles = n.div_ceil(16) as u32;
                if num_q_tiles == 1 && wave39d_policy_1w_v8_enabled() {
                    let cube_dim = CubeDim::new_2d(32, 1);
                    unsafe {
                        policy_cross_attn_mma_fwd_1w_v8_w39d_kernel::launch_unchecked(
                            &out.client,
                            cube_count,
                            cube_dim,
                            q.into_array_arg(),
                            k.into_array_arg(),
                            v.into_array_arg(),
                            pad.into_array_arg(),
                            out.clone().into_array_arg(),
                            lse_arg,
                            self.scale,
                            a as u32,
                            n as u32,
                            self.n_heads as u32,
                            save_lse,
                            num_k_tiles,
                            q_dt.into(),
                            w_dt.into(),
                        );
                    }
                } else {
                    let num_warps = num_q_tiles.max(num_k_tiles);
                    let cube_dim = CubeDim::new_2d(32, num_warps);
                    unsafe {
                        policy_cross_attn_mma_fwd_kernel::launch_unchecked(
                            &out.client,
                            cube_count,
                            cube_dim,
                            q.into_array_arg(),
                            k.into_array_arg(),
                            v.into_array_arg(),
                            pad.into_array_arg(),
                            out.clone().into_array_arg(),
                            lse_arg,
                            self.scale,
                            a as u32,
                            n as u32,
                            self.n_heads as u32,
                            save_lse,
                            num_q_tiles,
                            num_k_tiles,
                            q_dt.into(),
                            w_dt.into(),
                        );
                    }
                }
            } else {
                let n_tile: u32 = if n <= 16 {
                    0
                } else if n <= 32 {
                    1
                } else {
                    2
                };
                let cube_dim = CubeDim::new_2d(32, 8);
                unsafe {
                    policy_cross_attn_scalar_fwd_kernel::launch_unchecked(
                        &out.client,
                        cube_count,
                        cube_dim,
                        q.into_array_arg(),
                        k.into_array_arg(),
                        v.into_array_arg(),
                        pad.into_array_arg(),
                        out.clone().into_array_arg(),
                        lse_arg,
                        self.scale,
                        a as u32,
                        n as u32,
                        self.n_heads as u32,
                        save_lse,
                        n_tile,
                        q_dt.into(),
                        kv_dt.into(),
                        w_dt.into(),
                    );
                }
            }
        }

        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
        if let (Some(ir), Some(t)) = (&self.lse, lse_t) {
            handles.register_float_tensor::<InnerCuda>(&ir.id, t);
        }
    }
}

#[derive(Debug)]
struct PolicyCrossAttnBwdOp {
    q: TensorIr,
    k: TensorIr,
    v: TensorIr,
    pad_penalty: TensorIr,
    out: TensorIr,
    lse: TensorIr,
    d_out: TensorIr,
    d_q: Option<TensorIr>,
    d_k: Option<TensorIr>,
    d_v: Option<TensorIr>,
    scale: f32,
    n_heads: usize,
}

impl Operation<CudaRt> for PolicyCrossAttnBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let q = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.q));
        let k = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.k));
        let v = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.v));
        let pad = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.pad_penalty));
        let out = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.out));
        let lse = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.lse));
        let d_out = into_contiguous(handles.get_float_tensor::<InnerCuda>(&self.d_out));

        let q_dt = q.dtype;
        let kv_dt = k.dtype;
        let w_dt = pad.dtype;
        let batch = self.q.shape[0];
        let a = self.q.shape[1];
        let n = self.k.shape[1];

        let mk = |ir: &Option<TensorIr>, dt: DType| {
            ir.as_ref().map(|t| {
                empty_device_contiguous_dtype(
                    q.client.clone(),
                    q.device.clone(),
                    t.shape.clone(),
                    dt,
                )
            })
        };
        let dq_t = mk(&self.d_q, q_dt);
        let dk_t = mk(&self.d_k, kv_dt);
        let dv_t = mk(&self.d_v, kv_dt);

        let dummy = |dt: DType| {
            empty_device_contiguous_dtype(q.client.clone(), q.device.clone(), Shape::from([1]), dt)
        };

        if batch > 0 && self.n_heads > 0 && a > 0 && n > 0 {
            let write_qkv_mask = u32::from(dq_t.is_some())
                | (u32::from(dk_t.is_some()) << 1)
                | (u32::from(dv_t.is_some()) << 2);
            let dq_arg = dq_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy(q_dt).into_array_arg());
            let dk_arg = dk_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy(kv_dt).into_array_arg());
            let dv_arg = dv_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy(kv_dt).into_array_arg());

            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            if kv_dt == DType::BF16 && client_supports_bf16_mma(&q.client) {
                let num_q_tiles = a.div_ceil(16) as u32;
                let num_k_tiles = n.div_ceil(16) as u32;
                let num_warps = num_q_tiles.max(num_k_tiles);
                let cube_dim = CubeDim::new_2d(32, num_warps);
                unsafe {
                    policy_cross_attn_mma_bwd_kernel::launch_unchecked(
                        &q.client,
                        cube_count,
                        cube_dim,
                        q.clone().into_array_arg(),
                        k.into_array_arg(),
                        v.into_array_arg(),
                        pad.into_array_arg(),
                        out.into_array_arg(),
                        lse.into_array_arg(),
                        d_out.into_array_arg(),
                        dq_arg,
                        dk_arg,
                        dv_arg,
                        self.scale,
                        a as u32,
                        n as u32,
                        self.n_heads as u32,
                        write_qkv_mask,
                        num_q_tiles,
                        num_k_tiles,
                        num_warps,
                        q_dt.into(),
                        w_dt.into(),
                    );
                }
            } else {
                let a_tile: u32 = if a <= 16 {
                    0
                } else if a <= 32 {
                    1
                } else {
                    2
                };
                let n_tile: u32 = if n <= 16 {
                    0
                } else if n <= 32 {
                    1
                } else {
                    2
                };
                let cube_dim = CubeDim::new_2d(32, 8);
                unsafe {
                    policy_cross_attn_scalar_bwd_kernel::launch_unchecked(
                        &q.client,
                        cube_count,
                        cube_dim,
                        q.clone().into_array_arg(),
                        k.into_array_arg(),
                        v.into_array_arg(),
                        pad.into_array_arg(),
                        out.into_array_arg(),
                        lse.into_array_arg(),
                        d_out.into_array_arg(),
                        dq_arg,
                        dk_arg,
                        dv_arg,
                        self.scale,
                        a as u32,
                        n as u32,
                        self.n_heads as u32,
                        write_qkv_mask,
                        a_tile,
                        n_tile,
                        q_dt.into(),
                        kv_dt.into(),
                        w_dt.into(),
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
    }
}

#[allow(clippy::too_many_arguments)]
fn cuda_policy_cross_attn_fwd(
    q: FusionTensor<CudaRt>,
    k: FusionTensor<CudaRt>,
    v: FusionTensor<CudaRt>,
    pad_penalty: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    save_lse: bool,
) -> (FusionTensor<CudaRt>, Option<FusionTensor<CudaRt>>) {
    let client = q.client.clone();
    let kv_dt = k.dtype;
    let out_shape = q.shape.clone();
    let b = out_shape[0];
    let a = out_shape[1];

    let mut streams = OperationStreams::default();
    streams.tensor(&q);
    streams.tensor(&k);
    streams.tensor(&v);
    streams.tensor(&pad_penalty);

    let q_ir = q.into_ir();
    let k_ir = k.into_ir();
    let v_ir = v.into_ir();
    let pad_ir = pad_penalty.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, kv_dt);
    let lse_ir = save_lse.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([b * n_heads, a, 2]),
            DType::F32,
        )
    });

    let inputs = [q_ir.clone(), k_ir.clone(), v_ir.clone(), pad_ir.clone()];
    let mut outputs = Vec::with_capacity(2);
    outputs.push(out_ir.clone());
    if let Some(ref l) = lse_ir {
        outputs.push(l.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_policy_cross_attn_fwd",
        &inputs,
        &outputs,
    ));
    let op = PolicyCrossAttnFwdOp {
        q: q_ir,
        k: k_ir,
        v: v_ir,
        pad_penalty: pad_ir,
        out: out_ir,
        lse: lse_ir,
        scale,
        n_heads,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let out = outs.next().unwrap();
    let lse = if save_lse { outs.next() } else { None };
    (out, lse)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cuda_policy_cross_attn_bwd(
    q: FusionTensor<CudaRt>,
    k: FusionTensor<CudaRt>,
    v: FusionTensor<CudaRt>,
    pad_penalty: FusionTensor<CudaRt>,
    out: FusionTensor<CudaRt>,
    lse: FusionTensor<CudaRt>,
    d_out: FusionTensor<CudaRt>,
    scale: f32,
    n_heads: usize,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
) -> (
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
    Option<FusionTensor<CudaRt>>,
) {
    let client = q.client.clone();
    let q_dt = q.dtype;
    let kv_dt = k.dtype;
    let q_shape = q.shape.clone();
    let kv_shape = k.shape.clone();

    let mut streams = OperationStreams::default();
    streams.tensor(&q);
    streams.tensor(&k);
    streams.tensor(&v);
    streams.tensor(&pad_penalty);
    streams.tensor(&out);
    streams.tensor(&lse);
    streams.tensor(&d_out);

    let q_ir = q.into_ir();
    let k_ir = k.into_ir();
    let v_ir = v.into_ir();
    let pad_ir = pad_penalty.into_ir();
    let out_ir = out.into_ir();
    let lse_ir = lse.into_ir();
    let do_ir = d_out.into_ir();

    let dq_ir = need_dq.then(|| TensorIr::uninit(client.create_empty_handle(), q_shape, q_dt));
    let dk_ir =
        need_dk.then(|| TensorIr::uninit(client.create_empty_handle(), kv_shape.clone(), kv_dt));
    let dv_ir = need_dv.then(|| TensorIr::uninit(client.create_empty_handle(), kv_shape, kv_dt));

    let inputs = [
        q_ir.clone(),
        k_ir.clone(),
        v_ir.clone(),
        pad_ir.clone(),
        out_ir.clone(),
        lse_ir.clone(),
        do_ir.clone(),
    ];
    let mut outputs = Vec::with_capacity(3);
    if let Some(ref d) = dq_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dk_ir {
        outputs.push(d.clone());
    }
    if let Some(ref d) = dv_ir {
        outputs.push(d.clone());
    }

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_policy_cross_attn_bwd",
        &inputs,
        &outputs,
    ));
    let op = PolicyCrossAttnBwdOp {
        q: q_ir,
        k: k_ir,
        v: v_ir,
        pad_penalty: pad_ir,
        out: out_ir,
        lse: lse_ir,
        d_out: do_ir,
        d_q: dq_ir,
        d_k: dk_ir,
        d_v: dv_ir,
        scale,
        n_heads,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dq = if need_dq { outs.next() } else { None };
    let dk = if need_dk { outs.next() } else { None };
    let dv = if need_dv { outs.next() } else { None };
    (dq, dk, dv)
}

#[derive(Debug)]
struct FusedPolicyCrossAttnBwd;

impl Backward<Cuda, 3> for FusedPolicyCrossAttnBwd {
    type State = (
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
        FusionTensor<CudaRt>,
        f32,
        usize,
    );

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (q, k, v, pad, out, lse, scale, n_heads) = ops.state;
        let d_out = grads.consume::<Cuda>(&ops.node);
        let [p_q, p_k, p_v] = ops.parents;
        let need_dq = p_q.is_some();
        let need_dk = p_k.is_some();
        let need_dv = p_v.is_some();
        if !need_dq && !need_dk && !need_dv {
            return;
        }
        let (dq, dk, dv) = cuda_policy_cross_attn_bwd(
            q, k, v, pad, out, lse, d_out, scale, n_heads, need_dq, need_dk, need_dv,
        );
        if let (Some(n), Some(g)) = (p_q, dq) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_k, dk) {
            grads.register::<Cuda>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_v, dv) {
            grads.register::<Cuda>(n.id, g);
        }
    }
}

/// Fused rectangular CUDA Policy Cross-Attention (`Q [B, A, H*32]`, `K [B, N, H*32]`,
/// `V [B, N, H*32]`, `pad_penalty [B, N]` -> `ctx [B, A, H*32]` with dtype matching `K`/`V`).
/// Supports `1 <= A <= 64`, `1 <= N <= 64`, `head_dim == 32`, dual-dtype `{F32, BF16}`, and
/// mixed `Q = F32, K/V/O = BF16` for AMP-BF16 without extra permutes or casts.
#[inline]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn try_fused_policy_cross_attn<B: Backend>(
    q: Tensor<B, 3>,
    k: Tensor<B, 3>,
    v: Tensor<B, 3>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    n_heads: usize,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 2>)> {
    if !wave35c_xattn_enabled() || !is_cuda_backend::<B>() {
        return Err((q, k, v, pad_penalty));
    }
    let [b, a, dq] = q.dims();
    let [bk, n, dk] = k.dims();
    let [bv, nv, dv] = v.dims();
    let [bp, np] = pad_penalty.dims();
    let q_dt = q.dtype();
    let kv_dt = k.dtype();
    let w_dt = pad_penalty.dtype();

    let valid = (1..=65_535).contains(&b)
        && (1..=65_535).contains(&n_heads)
        && (1..=64).contains(&a)
        && (1..=64).contains(&n)
        && bk == b
        && bv == b
        && bp == b
        && nv == n
        && np == n
        && dq == n_heads * 32
        && dk == dq
        && dv == dq
        && v.dtype() == kv_dt
        && matches!(q_dt, DType::F32 | DType::BF16)
        && matches!(kv_dt, DType::F32 | DType::BF16)
        && matches!(w_dt, DType::F32 | DType::BF16);
    if !valid {
        return Err((q, k, v, pad_penalty));
    }

    if TypeId::of::<B>() == TypeId::of::<AdCuda>() {
        let q_c: Tensor<AdCuda, 3> = try_cast(q).ok().unwrap();
        let k_c: Tensor<AdCuda, 3> = try_cast(k).ok().unwrap();
        let v_c: Tensor<AdCuda, 3> = try_cast(v).ok().unwrap();
        let pad_c: Tensor<AdCuda, 2> = try_cast(pad_penalty).ok().unwrap();
        let q_ad = q_c.into_primitive().tensor();
        let k_ad = k_c.into_primitive().tensor();
        let v_ad = v_c.into_primitive().tensor();
        let pad_p = pad_c.into_primitive().tensor().primitive;

        let out_ad = match FusedPolicyCrossAttnBwd
            .prepare::<NoCheckpointing>([q_ad.node.clone(), k_ad.node.clone(), v_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let q_p = q_ad.primitive;
                let k_p = k_ad.primitive;
                let v_p = v_ad.primitive;
                let (out, lse) = cuda_policy_cross_attn_fwd(
                    q_p.clone(),
                    k_p.clone(),
                    v_p.clone(),
                    pad_p.clone(),
                    scale,
                    n_heads,
                    true,
                );
                prep.finish(
                    (q_p, k_p, v_p, pad_p, out.clone(), lse.unwrap(), scale, n_heads),
                    out,
                )
            }
            OpsKind::UnTracked(prep) => {
                let (out, _) = cuda_policy_cross_attn_fwd(
                    q_ad.primitive,
                    k_ad.primitive,
                    v_ad.primitive,
                    pad_p,
                    scale,
                    n_heads,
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
        let pad_c: Tensor<Cuda, 2> = try_cast(pad_penalty).ok().unwrap();
        let (out, _) = cuda_policy_cross_attn_fwd(
            q_c.into_primitive().tensor(),
            k_c.into_primitive().tensor(),
            v_c.into_primitive().tensor(),
            pad_c.into_primitive().tensor(),
            scale,
            n_heads,
            false,
        );
        let out_t = Tensor::<Cuda, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    } else {
        let q_c: Tensor<CudaBf16, 3> = try_cast(q).ok().unwrap();
        let k_c: Tensor<CudaBf16, 3> = try_cast(k).ok().unwrap();
        let v_c: Tensor<CudaBf16, 3> = try_cast(v).ok().unwrap();
        let pad_c: Tensor<CudaBf16, 2> = try_cast(pad_penalty).ok().unwrap();
        let (out, _) = cuda_policy_cross_attn_fwd(
            q_c.into_primitive().tensor(),
            k_c.into_primitive().tensor(),
            v_c.into_primitive().tensor(),
            pad_c.into_primitive().tensor(),
            scale,
            n_heads,
            false,
        );
        let out_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(out));
        Ok(try_cast(out_t).ok().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use burn_core::tensor::{FloatDType, TensorData};
    use burn_cuda::CudaDevice;

    use crate::v4_burn::{V4Model, masked_t2_kl_loss};
    use crate::v4_config::{PAIR_JOINT_COUNT_TACTICAL, V4Config};
    use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};

    struct ModeGuard {
        prev_mode: u8,
        prev_blend: bool,
        prev_w39d: bool,
    }

    impl ModeGuard {
        fn new() -> Self {
            Self {
                prev_mode: wave35c_mode(),
                prev_blend: WAVE35C_SMOLGEN_BLEND.load(Ordering::Relaxed),
                prev_w39d: wave39d_policy_1w_v8_enabled(),
            }
        }
    }

    impl Drop for ModeGuard {
        fn drop(&mut self) {
            set_wave35c_mode(self.prev_mode);
            set_wave35c_smolgen_blend(self.prev_blend);
            set_wave35c_policy_parts(true, true);
            set_wave39d_policy_1w_v8(self.prev_w39d);
        }
    }

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_f32(&mut self, scale: f32) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
    }

    fn rand_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        (0..len).map(|_| rng.next_f32(scale)).collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut m = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
            m = m.max((x - y).abs());
        }
        m
    }

    /// Exact FP64 CPU reference for rectangular cross-attention (Q [B, A, H*32], K/V [B, N, H*32]).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn cpu_cross_attn_fp64_ref(
        b: usize,
        a: usize,
        n: usize,
        h: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        pad: &[f32],
        dy: &[f32],
        scale: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let hd = 32usize;
        let d_pol = h * hd;
        let mut out = vec![0.0f32; b * a * d_pol];
        let mut dq = vec![0.0f32; b * a * d_pol];
        let mut dk = vec![0.0f32; b * n * d_pol];
        let mut dv = vec![0.0f32; b * n * d_pol];

        for bi in 0..b {
            for hi in 0..h {
                let mut probs = vec![0.0f64; a * n];
                let mut d_s = vec![0.0f64; a * n];
                for i in 0..a {
                    let mut scores = vec![0.0f64; n];
                    let mut max_s = f64::NEG_INFINITY;
                    for j in 0..n {
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            let qi = q[(bi * a + i) * d_pol + hi * hd + d] as f64;
                            let kj = k[(bi * n + j) * d_pol + hi * hd + d] as f64;
                            dot += qi * kj;
                        }
                        // Match IEEE FP32 `-1e9` pad saturation on masked positions (ULP=128 at -1e9f32)
                        // while keeping full 53-bit FP64 precision on all unmasked positions.
                        let p_val = pad[bi * n + j];
                        let s = if p_val == 0.0 {
                            dot * (scale as f64)
                        } else {
                            ((dot * (scale as f64)) as f32 + p_val) as f64
                        };
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for j in 0..n {
                        let e = (scores[j] - max_s).exp();
                        probs[i * n + j] = e;
                        sum_e += e;
                    }
                    let inv_l = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
                    for j in 0..n {
                        probs[i * n + j] *= inv_l;
                    }
                    let mut o_row = [0.0f64; 32];
                    for j in 0..n {
                        let p = probs[i * n + j];
                        for d in 0..hd {
                            o_row[d] += p * (v[(bi * n + j) * d_pol + hi * hd + d] as f64);
                        }
                    }
                    let mut di = 0.0f64;
                    for (d, &o_val) in o_row.iter().enumerate().take(hd) {
                        let o_idx = (bi * a + i) * d_pol + hi * hd + d;
                        out[o_idx] = o_val as f32;
                        di += o_val * (dy[o_idx] as f64);
                    }
                    for j in 0..n {
                        let mut dp = 0.0f64;
                        for d in 0..hd {
                            let doi = dy[(bi * a + i) * d_pol + hi * hd + d] as f64;
                            let vj = v[(bi * n + j) * d_pol + hi * hd + d] as f64;
                            dp += doi * vj;
                        }
                        d_s[i * n + j] = probs[i * n + j] * (dp - di);
                    }
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for j in 0..n {
                            acc += d_s[i * n + j] * (k[(bi * n + j) * d_pol + hi * hd + d] as f64);
                        }
                        dq[(bi * a + i) * d_pol + hi * hd + d] = (acc * (scale as f64)) as f32;
                    }
                }
                for j in 0..n {
                    for d in 0..hd {
                        let mut acc_k = 0.0f64;
                        let mut acc_v = 0.0f64;
                        for i in 0..a {
                            acc_k +=
                                d_s[i * n + j] * (q[(bi * a + i) * d_pol + hi * hd + d] as f64);
                            acc_v += probs[i * n + j]
                                * (dy[(bi * a + i) * d_pol + hi * hd + d] as f64);
                        }
                        let kv_idx = (bi * n + j) * d_pol + hi * hd + d;
                        dk[kv_idx] = (acc_k * (scale as f64)) as f32;
                        dv[kv_idx] = acc_v as f32;
                    }
                }
            }
        }
        (out, dq, dk, dv)
    }

    #[test]
    fn wave35c_isolated_kernels_parity() {
        let _guard = ModeGuard::new();
        set_wave35c_mode(3);
        set_wave35c_smolgen_blend(true);
        let device = CudaDevice::default();

        // 1. extract_row0: both standalone (zero-init bwd) and branched (in-place add bwd),
        //    plus odd/aligned D, F32 & BF16, AdCuda & Cuda & CudaBf16.
        let mut worst_r0_fwd = 0.0f32;
        let mut worst_r0_bwd = 0.0f32;
        for &(b, n, d) in &[(3usize, 1, 13), (4, 7, 64), (5, 16, 192), (2, 64, 195)] {
            let x_d = rand_vec(b * n * d, 35_000 + (n * 17 + d) as u64, 1.0);
            let dy_d = rand_vec(b * d, 35_100 + (n * 17 + d) as u64, 0.8);
            let w_other_d = rand_vec(b * n * d, 35_200 + (n * 17 + d) as u64, 0.5);

            // Standalone (no existing dx)
            let x_ref = Tensor::<AdCuda, 3>::from_data(TensorData::new(x_d.clone(), [b, n, d]), &device).require_grad();
            let dy_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(dy_d.clone(), [b, d]), &device);
            let y_ref = x_ref.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
            let g_ref = (y_ref.clone() * dy_t.clone()).sum().backward();

            let x_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(x_d.clone(), [b, n, d]), &device).require_grad();
            let y_f = try_fused_extract_row0(x_f.clone()).expect("extract_row0 standalone");
            let g_f = (y_f.clone() * dy_t.clone()).sum().backward();

            let ef = max_abs_diff(
                &y_ref.into_data().to_vec::<f32>().unwrap(),
                &y_f.into_data().to_vec::<f32>().unwrap(),
            );
            let eb = max_abs_diff(
                &x_ref.grad(&g_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                &x_f.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap(),
            );
            worst_r0_fwd = worst_r0_fwd.max(ef);
            worst_r0_bwd = worst_r0_bwd.max(eb);
            assert!(ef < 1e-6 && eb < 1e-6, "extract_row0 standalone ({b},{n},{d}) ef={ef:.2e} eb={eb:.2e}");

            // Branched (exercises in-place add into existing d_x!)
            let w_o = Tensor::<AdCuda, 3>::from_data(TensorData::new(w_other_d.clone(), [b, n, d]), &device);
            let x_ref2 = Tensor::<AdCuda, 3>::from_data(TensorData::new(x_d.clone(), [b, n, d]), &device).require_grad();
            let y_ref2 = x_ref2.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
            let deep_ref = (x_ref2.clone() * w_o.clone() + 0.1).sin().sum();
            let g_ref2 = ((y_ref2 * dy_t.clone()).sum() + deep_ref).backward();

            let x_f2 = Tensor::<AdCuda, 3>::from_data(TensorData::new(x_d.clone(), [b, n, d]), &device).require_grad();
            let y_f2 = try_fused_extract_row0(x_f2.clone()).expect("extract_row0 branched");
            let deep_f = (x_f2.clone() * w_o + 0.1).sin().sum();
            let g_f2 = ((y_f2 * dy_t).sum() + deep_f).backward();

            let eb2 = max_abs_diff(
                &x_ref2.grad(&g_ref2).unwrap().into_data().to_vec::<f32>().unwrap(),
                &x_f2.grad(&g_f2).unwrap().into_data().to_vec::<f32>().unwrap(),
            );
            worst_r0_bwd = worst_r0_bwd.max(eb2);
            assert!(eb2 < 1e-5, "extract_row0 branched ({b},{n},{d}) eb2={eb2:.2e}");

            // Pure Cuda<bf16> forward
            let x_bf = Tensor::<CudaBf16, 3>::from_data(TensorData::new(x_d.clone(), [b, n, d]), (&device, DType::BF16));
            let y_bf_ref = x_bf.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
            let y_bf_f = try_fused_extract_row0(x_bf).expect("extract_row0 bf16");
            let e_bf = max_abs_diff(
                &y_bf_ref.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                &y_bf_f.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
            );
            assert_eq!(e_bf, 0.0, "extract_row0 CudaBf16 must be bit-exact");
        }

        // 2. smolgen_blend: F32 & BF16 parity vs Burn reference
        let mut worst_sg_fwd = 0.0f32;
        let mut worst_sg_bwd = 0.0f32;
        for &(b, nh, pb) in &[(4usize, 6, 32), (17, 4, 48), (3, 1, 13)] {
            let ab_d = rand_vec(b * 2 * nh, 35_300 + pb as u64, 1.2);
            let w1_d = rand_vec(nh * pb, 35_310 + pb as u64, 0.5);
            let w2_d = rand_vec(nh * pb, 35_320 + pb as u64, 0.5);
            let dy_d = rand_vec(b * nh * pb, 35_330 + pb as u64, 0.7);

            let ab_r = Tensor::<AdCuda, 2>::from_data(TensorData::new(ab_d.clone(), [b, 2 * nh]), &device).require_grad();
            let w1_r = Tensor::<AdCuda, 3>::from_data(TensorData::new(w1_d.clone(), [1, nh, pb]), &device).require_grad();
            let w2_r = Tensor::<AdCuda, 3>::from_data(TensorData::new(w2_d.clone(), [1, nh, pb]), &device).require_grad();
            let dy_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, nh, pb]), &device);

            let alpha = ab_r.clone().slice([0..b, 0..nh]).reshape([b, nh, 1]);
            let beta = ab_r.clone().slice([0..b, nh..2 * nh]).reshape([b, nh, 1]);
            let y_r = w1_r.clone() * (alpha.tanh() * 0.5 + 1.0) + w2_r.clone() * (beta.tanh() * 0.5);
            let g_r = (y_r.clone() * dy_t.clone()).sum().backward();

            let ab_f = Tensor::<AdCuda, 2>::from_data(TensorData::new(ab_d.clone(), [b, 2 * nh]), &device).require_grad();
            let w1_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(w1_d.clone(), [1, nh, pb]), &device).require_grad();
            let w2_f = Tensor::<AdCuda, 3>::from_data(TensorData::new(w2_d.clone(), [1, nh, pb]), &device).require_grad();
            let y_f = try_fused_smolgen_blend(ab_f.clone(), w1_f.clone(), w2_f.clone()).expect("smolgen_blend");
            let g_f = (y_f.clone() * dy_t).sum().backward();

            let ef = max_abs_diff(&y_r.into_data().to_vec::<f32>().unwrap(), &y_f.into_data().to_vec::<f32>().unwrap());
            let e_ab = max_abs_diff(&ab_r.grad(&g_r).unwrap().into_data().to_vec::<f32>().unwrap(), &ab_f.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap());
            let e_w1 = max_abs_diff(&w1_r.grad(&g_r).unwrap().into_data().to_vec::<f32>().unwrap(), &w1_f.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap());
            let e_w2 = max_abs_diff(&w2_r.grad(&g_r).unwrap().into_data().to_vec::<f32>().unwrap(), &w2_f.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap());
            worst_sg_fwd = worst_sg_fwd.max(ef);
            worst_sg_bwd = worst_sg_bwd.max(e_ab.max(e_w1).max(e_w2));
            assert!(ef < 1e-5 && e_ab < 1e-5 && e_w1 < 1e-5 && e_w2 < 1e-5, "smolgen_blend ({b},{nh},{pb}) ef={ef:.2e} dab={e_ab:.2e} dw1={e_w1:.2e} dw2={e_w2:.2e}");
        }

        // 3. gather_pair_add: exact CPU FP64 parity (negative/OOB/duplicate/all-invalid/A>64/D>256,
        //    FP32, AMP-BF16 mixed, pure CudaBf16)
        let mut worst_gpa_fwd = 0.0f32;
        let mut worst_gpa_bwd = 0.0f32;
        for &(b, n, a, d) in &[
            (3usize, 1, 7, 32),
            (4, 16, 16, 128),
            (2, 64, 32, 128),
            (2, 32, 70, 64),
            (2, 16, 16, 288),
        ] {
            let act_d = rand_vec(b * a * d, 35_710 + (n * 19 + d) as u64, 0.9);
            let ae_d = rand_vec(b * n * d, 35_720 + (n * 19 + d) as u64, 0.9);
            let te_d = rand_vec(b * n * d, 35_730 + (n * 19 + d) as u64, 0.9);
            let dy_d = rand_vec(b * a * d, 35_740 + (n * 19 + d) as u64, 0.7);
            let mut rng = SplitMix64::new(35_750 + (n * 13 + a) as u64);
            let ai_d: Vec<i32> = (0..b * a)
                .map(|k| {
                    if k / a == b - 1 && b >= 3 {
                        -1
                    } else {
                        match k % 8 {
                            0 => -2,
                            1 => n as i32,
                            2 | 3 => 0,
                            _ => (rng.next_u64() % n as u64) as i32,
                        }
                    }
                })
                .collect();
            let ti_d: Vec<i32> = (0..b * a)
                .map(|k| {
                    if k / a == b - 1 && b >= 3 {
                        (n as i32) + 5
                    } else {
                        match k % 9 {
                            0 => -1,
                            1 => (n as i32) + 3,
                            2 => 0,
                            _ => (rng.next_u64() % n as u64) as i32,
                        }
                    }
                })
                .collect();

            let mut y_ref = vec![0.0f32; b * a * d];
            let mut da_ref = vec![0.0f64; b * n * d];
            let mut dt_ref = vec![0.0f64; b * n * d];
            for bi in 0..b {
                for ai in 0..a {
                    let a_i = ai_d[bi * a + ai];
                    let t_i = ti_d[bi * a + ai];
                    for ci in 0..d {
                        let o_idx = (bi * a + ai) * d + ci;
                        let mut v = act_d[o_idx] as f64;
                        if a_i >= 0 && (a_i as usize) < n {
                            let s = (bi * n + a_i as usize) * d + ci;
                            v += ae_d[s] as f64;
                            da_ref[s] += dy_d[o_idx] as f64;
                        }
                        if t_i >= 0 && (t_i as usize) < n {
                            let s = (bi * n + t_i as usize) * d + ci;
                            v += te_d[s] as f64;
                            dt_ref[s] += dy_d[o_idx] as f64;
                        }
                        y_ref[o_idx] = v as f32;
                    }
                }
            }
            let da_ref_f32: Vec<f32> = da_ref.iter().map(|&v| v as f32).collect();
            let dt_ref_f32: Vec<f32> = dt_ref.iter().map(|&v| v as f32).collect();

            let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, d]), &device).require_grad();
            let ae_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(ae_d.clone(), [b, n, d]), &device).require_grad();
            let te_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(te_d.clone(), [b, n, d]), &device).require_grad();
            let ai_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device);
            let ti_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device);
            let dy_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, a, d]), &device);

            let y_f = try_fused_gather_pair_add(act_t.clone(), ae_t.clone(), te_t.clone(), ai_t.clone(), ti_t.clone())
                .expect("gather_pair_add fp32");
            let g_f = (y_f.clone() * dy_t.clone()).sum().backward();
            let ef = max_abs_diff(&y_ref, &y_f.into_data().to_vec::<f32>().unwrap());
            let e_act = max_abs_diff(&dy_d, &act_t.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap());
            let e_ae = max_abs_diff(&da_ref_f32, &ae_t.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap());
            let e_te = max_abs_diff(&dt_ref_f32, &te_t.grad(&g_f).unwrap().into_data().to_vec::<f32>().unwrap());
            worst_gpa_fwd = worst_gpa_fwd.max(ef);
            worst_gpa_bwd = worst_gpa_bwd.max(e_act.max(e_ae).max(e_te));
            assert!(ef < 1e-5 && e_act < 1e-6 && e_ae < 1e-5 && e_te < 1e-5,
                "gather_pair_add FP32 ({b},{n},{a},{d}) ef={ef:.2e} act={e_act:.2e} ae={e_ae:.2e} te={e_te:.2e}");

            // Mixed AMP-BF16 (act=F32, ae/te=BF16 -> out=F32)
            let act_a = Tensor::<AdCuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, d]), &device).require_grad();
            let ae_a = Tensor::<AdCuda, 3>::from_data(TensorData::new(ae_d.clone(), [b, n, d]), &device).require_grad();
            let te_a = Tensor::<AdCuda, 3>::from_data(TensorData::new(te_d.clone(), [b, n, d]), &device).require_grad();
            let y_a = try_fused_gather_pair_add(
                act_a.clone(),
                ae_a.clone().cast(FloatDType::BF16),
                te_a.clone().cast(FloatDType::BF16),
                ai_t,
                ti_t,
            )
            .expect("gather_pair_add amp");
            assert_eq!(y_a.dtype(), DType::F32);
            let g_a = (y_a.clone() * dy_t).sum().backward();
            let ef_a = max_abs_diff(&y_ref, &y_a.into_data().to_vec::<f32>().unwrap());
            let e_ae_a = max_abs_diff(&da_ref_f32, &ae_a.grad(&g_a).unwrap().into_data().to_vec::<f32>().unwrap());
            let e_te_a = max_abs_diff(&dt_ref_f32, &te_a.grad(&g_a).unwrap().into_data().to_vec::<f32>().unwrap());
            assert!(ef_a < 2e-2 && e_ae_a < 5e-2 && e_te_a < 5e-2,
                "gather_pair_add AMP ({b},{n},{a},{d}) ef={ef_a:.2e} ae={e_ae_a:.2e} te={e_te_a:.2e}");

            // Pure Cuda<bf16>
            let act_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(act_d, [b, a, d]), (&device, DType::BF16));
            let ae_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(ae_d, [b, n, d]), (&device, DType::BF16));
            let te_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(te_d, [b, n, d]), (&device, DType::BF16));
            let ai_b = Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new(ai_d, [b, a]), &device);
            let ti_b = Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new(ti_d, [b, a]), &device);
            let y_b = try_fused_gather_pair_add(act_b, ae_b, te_b, ai_b, ti_b).expect("gather_pair_add bf16");
            assert_eq!(y_b.dtype(), DType::BF16);
            let ef_b = max_abs_diff(&y_ref, &y_b.into_data().convert::<f32>().to_vec::<f32>().unwrap());
            assert!(ef_b < 2e-2, "gather_pair_add pure-BF16 ({b},{n},{a},{d}) ef={ef_b:.2e}");
        }
        eprintln!("[Wave35C gather_pair_add FP64 parity] fwd={worst_gpa_fwd:.2e} bwd={worst_gpa_bwd:.2e} PASS");

        // 4. policy_cross_attn: FP32 vs exact FP64 CPU ref, mixed Q=F32/KV=BF16 AMP-BF16,
        //    and pure Cuda<bf16> across N in {1,7,16,32,64} x A in {1,7,16,32,64} + masked/all-masked.
        let h = 4usize;
        let hd = 32usize;
        let d_pol = h * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut worst_ca_fp32_fwd = 0.0f32;
        let mut worst_ca_fp32_grad = 0.0f32;
        let mut worst_ca_amp_fwd = 0.0f32;
        let mut worst_ca_amp_grad = 0.0f32;
        let mut worst_ca_pure_fwd = 0.0f32;

        let shapes: &[(usize, usize)] = &[
            (1, 1),
            (1, 7),
            (7, 1),
            (7, 7),
            (7, 16),
            (16, 7),
            (16, 16),
            (16, 32),
            (16, 64),
            (32, 16),
            (32, 32),
            (32, 64),
            (64, 16),
            (64, 32),
            (64, 64),
        ];
        for &(a, n) in shapes {
            let b = 3usize;
            let seed = 36_000 + (a * 100 + n) as u64;
            let q_d = rand_vec(b * a * d_pol, seed + 1, 0.9);
            let k_d = rand_vec(b * n * d_pol, seed + 2, 0.9);
            let v_d = rand_vec(b * n * d_pol, seed + 3, 0.9);
            let dy_d = rand_vec(b * a * d_pol, seed + 4, 0.7);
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

            let (o_ref, dq_ref, dk_ref, dv_ref) =
                cpu_cross_attn_fp64_ref(b, a, n, h, &q_d, &k_d, &v_d, &pad_d, &dy_d, scale);

            // 4a. FP32 fwd+bwd vs exact FP64 CPU reference
            let q_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, a, d_pol]), &device).require_grad();
            let k_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_pol]), &device).require_grad();
            let v_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_pol]), &device).require_grad();
            let p_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
            let dy_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, a, d_pol]), &device);
            let o_t = try_fused_policy_cross_attn(q_t.clone(), k_t.clone(), v_t.clone(), p_t.clone(), scale, h)
                .expect("policy_cross_attn fp32");
            assert_eq!(o_t.dtype(), DType::F32);
            let g = (o_t.clone() * dy_t.clone()).sum().backward();

            let eo = max_abs_diff(&o_ref, &o_t.into_data().to_vec::<f32>().unwrap());
            let edq = max_abs_diff(&dq_ref, &q_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap());
            let edk = max_abs_diff(&dk_ref, &k_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap());
            let edv = max_abs_diff(&dv_ref, &v_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap());
            worst_ca_fp32_fwd = worst_ca_fp32_fwd.max(eo);
            worst_ca_fp32_grad = worst_ca_fp32_grad.max(edq.max(edk).max(edv));
            assert!(eo < 1e-5 && edq < 2e-5 && edk < 2e-5 && edv < 2e-5,
                "policy_cross_attn FP32 A={a} N={n}: eo={eo:.2e} dq={edq:.2e} dk={edk:.2e} dv={edv:.2e}");

            // 4b. AMP-BF16 (mixed Q=F32, K/V/O=BF16, pad=F32) vs FP64 ref
            let q_a = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, a, d_pol]), &device).require_grad();
            let k_a = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_pol]), &device).require_grad();
            let v_a = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_pol]), &device).require_grad();
            let o_a = try_fused_policy_cross_attn(
                q_a.clone(),
                k_a.clone().cast(FloatDType::BF16),
                v_a.clone().cast(FloatDType::BF16),
                p_t,
                scale,
                h,
            )
            .expect("policy_cross_attn amp");
            assert_eq!(o_a.dtype(), DType::BF16);
            let ga = (o_a.clone().cast(FloatDType::F32) * dy_t).sum().backward();

            let eo_a = max_abs_diff(&o_ref, &o_a.cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap());
            let edq_a = max_abs_diff(&dq_ref, &q_a.grad(&ga).unwrap().into_data().to_vec::<f32>().unwrap());
            let edk_a = max_abs_diff(&dk_ref, &k_a.grad(&ga).unwrap().into_data().to_vec::<f32>().unwrap());
            let edv_a = max_abs_diff(&dv_ref, &v_a.grad(&ga).unwrap().into_data().to_vec::<f32>().unwrap());
            worst_ca_amp_fwd = worst_ca_amp_fwd.max(eo_a);
            worst_ca_amp_grad = worst_ca_amp_grad.max(edq_a.max(edk_a).max(edv_a));
            assert!(eo_a < 2e-2 && edq_a < 4e-2 && edk_a < 4e-2 && edv_a < 4e-2,
                "policy_cross_attn AMP A={a} N={n}: eo={eo_a:.2e} dq={edq_a:.2e} dk={edk_a:.2e} dv={edv_a:.2e}");

            // 4c. Pure Cuda<bf16> forward
            let q_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(q_d, [b, a, d_pol]), (&device, DType::BF16));
            let k_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(k_d, [b, n, d_pol]), (&device, DType::BF16));
            let v_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(v_d, [b, n, d_pol]), (&device, DType::BF16));
            let p_p = Tensor::<CudaBf16, 2>::from_data(TensorData::new(pad_d, [b, n]), (&device, DType::BF16));
            let o_p = try_fused_policy_cross_attn(q_p, k_p, v_p, p_p, scale, h)
                .expect("policy_cross_attn pure bf16");
            assert_eq!(o_p.dtype(), DType::BF16);
            let eo_p = max_abs_diff(&o_ref, &o_p.into_data().convert::<f32>().to_vec::<f32>().unwrap());
            worst_ca_pure_fwd = worst_ca_pure_fwd.max(eo_p);
            assert!(eo_p < 2e-2, "policy_cross_attn pure-BF16 A={a} N={n}: eo={eo_p:.2e}");
        }

        eprintln!(
            "[Wave35C isolated parity] row0(fwd={worst_r0_fwd:.2e} bwd={worst_r0_bwd:.2e}) \
             smolgen_blend(fwd={worst_sg_fwd:.2e} bwd={worst_sg_bwd:.2e}) \
             gather_pair_add(fwd={worst_gpa_fwd:.2e} bwd={worst_gpa_bwd:.2e}) \
             cross_attn(fp32={worst_ca_fp32_fwd:.2e}/{worst_ca_fp32_grad:.2e} amp={worst_ca_amp_fwd:.2e}/{worst_ca_amp_grad:.2e} pure_bf16={worst_ca_pure_fwd:.2e}) PASS"
        );
    }

    #[test]
    fn wave35c_full_v4_model_parity_and_5step_adamw() {
        let _guard = ModeGuard::new();
        let device = CudaDevice::default();

        let mut worst_fp32_out = 0.0f32;
        let mut worst_fp32_grad = 0.0f32;
        let mut worst_amp_out = 0.0f32;
        let mut worst_amp_grad = 0.0f32;
        let mut worst_pure_out = 0.0f32;

        for &has_smolgen in &[false, true] {
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            let cpu = crate::v4_cpu::CpuV4Net::deterministic_init(cfg, 35_777 + u64::from(has_smolgen))
                .expect("deterministic_init");
            let mut flat = cpu.weights().to_vec();
            let layout = cfg.layout();
            let mut wrng = SplitMix64::new(35_779 + u64::from(has_smolgen));
            if let Some(fp) = layout.film_proj {
                for v in &mut flat[fp.w_off..fp.w_off + fp.d_in * fp.d_out] {
                    *v = wrng.next_f32(0.05);
                }
            }
            if let Some(ptd) = layout.pair_table_dyn {
                for v in &mut flat[ptd.off..ptd.off + ptd.len] {
                    *v = wrng.next_f32(0.2);
                }
            }
            for sg in &layout.smolgen_projs {
                for v in &mut flat[sg.w_off..sg.w_off + sg.d_in * sg.d_out] {
                    *v = wrng.next_f32(0.1);
                }
            }
            let model_fp32 = V4Model::<AdCuda>::new(cfg, &device)
                .load_weights_from_flat(&flat, &device)
                .expect("load seeded weights");
            let model_amp = model_fp32.clone().with_amp_bf16(true);
            let model_bf16 = model_fp32.clone().cast_to_bf16_inference(&device);

            for &(n, a) in &[(1usize, 1usize), (7, 16), (16, 16), (32, 16), (64, 32)] {
                let b = 3usize;
                let seed = 35_800 + (n * 50 + a + usize::from(has_smolgen) * 7) as u64;
                let mut rng = SplitMix64::new(seed);
                let ent_d = rand_vec(b * n * cfg.entity_dim, seed + 1, 0.8);
                let mut mask_d = vec![1.0f32; b * n];
                if n >= 2 {
                    mask_d[n - 1] = 0.0;
                }
                let codes_d: Vec<i32> = (0..b * n * n)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let goal_d = rand_vec(b * cfg.goal_dim, seed + 2, 0.7);
                let act_d = rand_vec(b * a * cfg.action_dim, seed + 3, 0.8);
                let ai_d: Vec<i32> = (0..b * a)
                    .map(|k| if k % 7 == 0 { -1 } else if k % 11 == 0 { n as i32 } else { (k % n) as i32 })
                    .collect();
                let ti_d: Vec<i32> = (0..b * a)
                    .map(|k| if k % 9 == 0 { -2 } else { ((k + 2) % n) as i32 })
                    .collect();

                let mk_ad = || {
                    (
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), &device),
                        Tensor::<AdCuda, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), &device),
                        Tensor::<AdCuda, 3, BurnInt>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdCuda, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), &device)),
                        Tensor::<AdCuda, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), &device),
                        Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                        Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                    )
                };

                // FP32 off vs both
                set_wave35c_mode(0);
                let (e, m, c, g, ac, ai, ti) = mk_ad();
                let o0 = model_fp32.forward(e, m, c, g, ac, ai, ti);
                let g0 = (o0.value.hl_logits.clone().mean()
                    + o0.policy_q.policy_logits.clone().mean()
                    + o0.policy_q.sibling_q.clone().mean())
                .backward();

                set_wave35c_mode(3);
                let (e, m, c, g, ac, ai, ti) = mk_ad();
                let o3 = model_fp32.forward(e, m, c, g, ac, ai, ti);
                let g3 = (o3.value.hl_logits.clone().mean()
                    + o3.policy_q.policy_logits.clone().mean()
                    + o3.policy_q.sibling_q.clone().mean())
                .backward();

                let e_hl = max_abs_diff(&o0.value.hl_logits.into_data().to_vec::<f32>().unwrap(), &o3.value.hl_logits.into_data().to_vec::<f32>().unwrap());
                let e_pol = max_abs_diff(&o0.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(), &o3.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap());
                let e_q = max_abs_diff(&o0.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap(), &o3.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap());
                let e_enc = max_abs_diff(&model_fp32.enc_linear.weight.grad(&g0).unwrap().into_data().to_vec::<f32>().unwrap(), &model_fp32.enc_linear.weight.grad(&g3).unwrap().into_data().to_vec::<f32>().unwrap());
                let e_act = max_abs_diff(&model_fp32.actor_proj.weight.grad(&g0).unwrap().into_data().to_vec::<f32>().unwrap(), &model_fp32.actor_proj.weight.grad(&g3).unwrap().into_data().to_vec::<f32>().unwrap());
                let e_pk = max_abs_diff(&model_fp32.pol_k.weight.grad(&g0).unwrap().into_data().to_vec::<f32>().unwrap(), &model_fp32.pol_k.weight.grad(&g3).unwrap().into_data().to_vec::<f32>().unwrap());
                let e_val = max_abs_diff(&model_fp32.val_fc1.weight.grad(&g0).unwrap().into_data().to_vec::<f32>().unwrap(), &model_fp32.val_fc1.weight.grad(&g3).unwrap().into_data().to_vec::<f32>().unwrap());
                let e_out = e_hl.max(e_pol).max(e_q);
                let mut e_gr = e_enc.max(e_act).max(e_pk).max(e_val);
                if has_smolgen {
                    let e_sg = max_abs_diff(
                        &model_fp32.layers[0].smolgen_proj.as_ref().unwrap().weight.grad(&g0).unwrap().into_data().to_vec::<f32>().unwrap(),
                        &model_fp32.layers[0].smolgen_proj.as_ref().unwrap().weight.grad(&g3).unwrap().into_data().to_vec::<f32>().unwrap(),
                    );
                    let e_pt2 = max_abs_diff(
                        &model_fp32.pair_table_dyn.as_ref().unwrap().grad(&g0).unwrap().into_data().to_vec::<f32>().unwrap(),
                        &model_fp32.pair_table_dyn.as_ref().unwrap().grad(&g3).unwrap().into_data().to_vec::<f32>().unwrap(),
                    );
                    e_gr = e_gr.max(e_sg).max(e_pt2);
                }
                worst_fp32_out = worst_fp32_out.max(e_out);
                worst_fp32_grad = worst_fp32_grad.max(e_gr);
                assert!(e_out < 5e-4 && e_gr < 5e-4, "W35C FP32 sg={has_smolgen} N={n} A={a}: out={e_out:.2e} gr={e_gr:.2e}");

                // AMP-BF16 off vs both
                set_wave35c_mode(0);
                let (e, m, c, g, ac, ai, ti) = mk_ad();
                let oa0 = model_amp.forward(e, m, c, g, ac, ai, ti);
                let ga0 = (oa0.value.hl_logits.clone().mean()
                    + oa0.policy_q.policy_logits.clone().mean()
                    + oa0.policy_q.sibling_q.clone().mean())
                .backward();

                set_wave35c_mode(3);
                let (e, m, c, g, ac, ai, ti) = mk_ad();
                let oa3 = model_amp.forward(e, m, c, g, ac, ai, ti);
                assert_eq!(oa3.value.hl_logits.dtype(), DType::F32);
                assert_eq!(oa3.policy_q.policy_logits.dtype(), DType::F32);
                assert_eq!(oa3.policy_q.sibling_q.dtype(), DType::F32);
                let ga3 = (oa3.value.hl_logits.clone().mean()
                    + oa3.policy_q.policy_logits.clone().mean()
                    + oa3.policy_q.sibling_q.clone().mean())
                .backward();

                let ea_out = max_abs_diff(&oa0.value.hl_logits.into_data().to_vec::<f32>().unwrap(), &oa3.value.hl_logits.into_data().to_vec::<f32>().unwrap())
                    .max(max_abs_diff(&oa0.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(), &oa3.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap()))
                    .max(max_abs_diff(&oa0.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap(), &oa3.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap()));
                let ea_gr = max_abs_diff(&model_amp.enc_linear.weight.grad(&ga0).unwrap().into_data().to_vec::<f32>().unwrap(), &model_amp.enc_linear.weight.grad(&ga3).unwrap().into_data().to_vec::<f32>().unwrap())
                    .max(max_abs_diff(&model_amp.actor_proj.weight.grad(&ga0).unwrap().into_data().to_vec::<f32>().unwrap(), &model_amp.actor_proj.weight.grad(&ga3).unwrap().into_data().to_vec::<f32>().unwrap()))
                    .max(max_abs_diff(&model_amp.pol_k.weight.grad(&ga0).unwrap().into_data().to_vec::<f32>().unwrap(), &model_amp.pol_k.weight.grad(&ga3).unwrap().into_data().to_vec::<f32>().unwrap()));
                worst_amp_out = worst_amp_out.max(ea_out);
                worst_amp_grad = worst_amp_grad.max(ea_gr);
                assert!(ea_out < 3e-2 && ea_gr < 3e-2, "W35C AMP sg={has_smolgen} N={n} A={a}: out={ea_out:.2e} gr={ea_gr:.2e}");

                // Pure Cuda<bf16> off vs both
                let mk_bf = || {
                    (
                        Tensor::<CudaBf16, 3>::from_data(TensorData::new(ent_d.clone(), [b, n, cfg.entity_dim]), (&device, DType::BF16)),
                        Tensor::<CudaBf16, 2>::from_data(TensorData::new(mask_d.clone(), [b, n]), (&device, DType::BF16)),
                        Tensor::<CudaBf16, 3, BurnInt>::from_data(TensorData::new(codes_d.clone(), [b, n, n]), &device),
                        Some(Tensor::<CudaBf16, 2>::from_data(TensorData::new(goal_d.clone(), [b, cfg.goal_dim]), (&device, DType::BF16))),
                        Tensor::<CudaBf16, 3>::from_data(TensorData::new(act_d.clone(), [b, a, cfg.action_dim]), (&device, DType::BF16)),
                        Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new(ai_d.clone(), [b, a]), &device),
                        Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new(ti_d.clone(), [b, a]), &device),
                    )
                };
                set_wave35c_mode(0);
                let (e, m, c, g, ac, ai, ti) = mk_bf();
                let ob0 = model_bf16.forward(e, m, c, g, ac, ai, ti);
                set_wave35c_mode(3);
                let (e, m, c, g, ac, ai, ti) = mk_bf();
                let ob3 = model_bf16.forward(e, m, c, g, ac, ai, ti);
                assert_eq!(ob3.policy_q.policy_logits.dtype(), DType::BF16);
                let eb_out = max_abs_diff(
                    &ob0.value.hl_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                    &ob3.value.hl_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                )
                .max(max_abs_diff(
                    &ob0.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                    &ob3.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                ))
                .max(max_abs_diff(
                    &ob0.policy_q.sibling_q.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                    &ob3.policy_q.sibling_q.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                ));
                worst_pure_out = worst_pure_out.max(eb_out);
                assert!(eb_out < 3e-2, "W35C pure-BF16 sg={has_smolgen} N={n} A={a}: out={eb_out:.2e}");
            }

            // 5-step V4FusedAdamW training parity & strict loss decrease (off vs both, AMP-BF16)
            let b = 8usize;
            let n = 16usize;
            let a = 16usize;
            let mut rng = SplitMix64::new(35_900 + u64::from(has_smolgen) * 19);
            let codes_d: Vec<i32> = (0..b * n * n)
                .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                .collect();
            let ent = Tensor::<AdCuda, 3>::from_data(TensorData::new(rand_vec(b * n * cfg.entity_dim, 35_910, 0.5), [b, n, cfg.entity_dim]), &device);
            let mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; b * n], [b, n]), &device);
            let codes = Tensor::<AdCuda, 3, BurnInt>::from_data(TensorData::new(codes_d, [b, n, n]), &device);
            let goal = Tensor::<AdCuda, 2>::from_data(TensorData::new(rand_vec(b * cfg.goal_dim, 35_920, 0.5), [b, cfg.goal_dim]), &device);
            let act = Tensor::<AdCuda, 3>::from_data(TensorData::new(rand_vec(b * a * cfg.action_dim, 35_930, 0.5), [b, a, cfg.action_dim]), &device);
            let ai = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..b * a).map(|k| (k % n) as i32).collect::<Vec<_>>(), [b, a]), &device);
            let ti = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..b * a).map(|k| ((k + 3) % n) as i32).collect::<Vec<_>>(), [b, a]), &device);
            let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(rand_vec(b * a, 35_940, 0.4), [b, a]), &device);
            let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; b * a], [b, a]), &device);

            set_wave35c_mode(3);
            let mut m = model_amp.clone();
            let mut opt = V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995)));
            let mut l_first = 0.0f32;
            let mut l_last = 0.0f32;
            for step in 0..5 {
                let o = m.forward(ent.clone(), mask.clone(), codes.clone(), Some(goal.clone()), act.clone(), ai.clone(), ti.clone());
                let loss = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                    + o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let lv = loss.clone().into_data().to_vec::<f32>().unwrap()[0];
                assert!(lv.is_finite(), "non-finite loss at step {step}");
                if step == 0 {
                    l_first = lv;
                }
                l_last = lv;
                let grads = loss.backward();
                m = opt.step(1e-3, m, grads);
            }
            assert!(l_last < l_first, "5-step AMP-BF16 AdamW sg={has_smolgen} loss did not decrease: {l_first} -> {l_last}");
        }

        eprintln!(
            "[Wave35C full V4Model parity] FP32(out={worst_fp32_out:.2e} grad={worst_fp32_grad:.2e}) \
             AMP-BF16(out={worst_amp_out:.2e} grad={worst_amp_grad:.2e}) \
             pure-BF16(out={worst_pure_out:.2e}) + 5-step V4FusedAdamW PASS"
        );
    }

    #[ignore = "Wave 35C RTX 5070 Ti synced A/B benchmark (off vs row0 vs policy vs both + smolgen_blend check + VRAM)"]
    #[test]
    fn wave35c_rtx5070ti_ab_benchmark() {
        use std::fmt::Write as _;
        use std::time::Instant;

        let _guard = ModeGuard::new();
        let device = CudaDevice::default();
        let bs = 512usize;

        let query_vram_mib = || -> u64 {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };

        // Optional isolated single-process VRAM mode:
        // W35C_VRAM_MODE=<train|infer>:<static|smolgen>:<mode_0_1_2_3>:<n>:<a>
        if let Ok(spec) = std::env::var("W35C_VRAM_MODE") {
            let parts: Vec<&str> = spec.split(':').collect();
            assert_eq!(parts.len(), 5);
            let kind = parts[0];
            let has_smolgen = parts[1] == "smolgen";
            let mode: u8 = parts[2].parse().unwrap();
            let bn: usize = parts[3].parse().unwrap();
            let ba: usize = parts[4].parse().unwrap();
            let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);
            set_wave35c_mode(mode);
            set_wave35c_smolgen_blend(true);

            let v0 = query_vram_mib();
            let ms = if kind == "train" {
                let mut model = V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true);
                let mut optim = V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995)));
                let mut rng = SplitMix64::new(35_950 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn).map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32).collect();
                let pair_t = Tensor::<AdCuda, 3, BurnInt>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), &device);
                let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), &device);
                let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
                let ai_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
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
                let mut rng = SplitMix64::new(35_960 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn).map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32).collect();
                let pair_t = Tensor::<CudaBf16, 3, BurnInt>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), (&device, DType::BF16));
                let mask_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let goal_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), (&device, DType::BF16));
                let act_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), (&device, DType::BF16));
                let ai_t = Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_t = Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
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
                "W35C_VRAM kind={kind} sg={} mode={mode} N={bn} A={ba} ms={ms:.2} sps={:.0} vram_before={v0}MiB vram_after={v1}MiB delta={}MiB",
                parts[1],
                bs as f64 / (ms * 1e-3),
                v1.saturating_sub(v0),
            );
            return;
        }

        // Isolated forward_policy_q sub-part breakdown: off vs gather_only vs xattn_only vs both
        for &(bn, ba) in &[(16usize, 16usize), (32, 16), (64, 16), (64, 32)] {
            let cfg = V4Config::tactical_192x3();
            let model_tr = V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true);
            let tok_t = Tensor::<AdCuda, 3>::from_data(
                TensorData::new(vec![0.1f32; bs * bn * cfg.d_model], [bs, bn, cfg.d_model]),
                &device,
            )
            .require_grad();
            let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
            let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
            let ai_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
            let ti_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);

            let p_modes: &[(&str, u8, bool, bool)] = &[
                ("off", 0, false, false),
                ("gather", 2, true, false),
                ("xattn", 2, false, true),
                ("pol_all", 2, true, true),
            ];
            let mut line = format!("[W35C MICRO-POLICY TR N={bn:2} A={ba:2}]");
            let mut base_med = 1.0f64;
            for (mi, &(name, mf, g_on, x_on)) in p_modes.iter().enumerate() {
                set_wave35c_mode(mf);
                set_wave35c_policy_parts(g_on, x_on);
                for _ in 0..3 {
                    let o = model_tr.forward_policy_q(&tok_t, &mask_t, act_t.clone(), ai_t.clone(), ti_t.clone());
                    let _g = (o.policy_logits.mean() + o.sibling_q.mean()).backward();
                }
                let mut v = Vec::with_capacity(12);
                for _ in 0..12 {
                    AdCuda::sync(&device).expect("pre");
                    let t0 = Instant::now();
                    let o = model_tr.forward_policy_q(&tok_t, &mask_t, act_t.clone(), ai_t.clone(), ti_t.clone());
                    let _g = (o.policy_logits.mean() + o.sibling_q.mean()).backward();
                    AdCuda::sync(&device).expect("post");
                    v.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                v.sort_by(|a, b| a.total_cmp(b));
                let med = v[v.len() / 2];
                if mi == 0 {
                    base_med = med;
                }
                let _ = write!(line, " {name}={:4.2}/{med:4.2}ms({:.2}x)", v[0], base_med / med);
            }
            eprintln!("{line}");
        }
        set_wave35c_policy_parts(true, true);

        // Sub-part check: verify whether smolgen_blend wins on top of row0 (smolgen N=16/64, A=16)
        for &bn in &[16usize, 64] {
            let ba = 16usize;
            let cfg = V4Config::tactical_192x3().with_smolgen(true);
            let mut rng = SplitMix64::new(35_970 + bn as u64);
            let codes: Vec<i32> = (0..bs * bn * bn).map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32).collect();
            let pair_t = Tensor::<AdCuda, 3, BurnInt>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
            let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), &device);
            let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
            let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), &device);
            let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
            let ai_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
            let ti_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
            let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
            let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

            let sub_cfgs: &[(&str, bool)] = &[("r0_only", false), ("r0+sg_blend", true)];
            let mut models: Vec<V4Model<AdCuda>> = sub_cfgs.iter().map(|_| V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true)).collect();
            let mut optims: Vec<V4FusedAdamW<AdCuda>> = sub_cfgs.iter().map(|_| V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995)))).collect();
            let mut per_ms: Vec<Vec<f64>> = (0..2).map(|_| Vec::with_capacity(10)).collect();
            for ci in 0..2 {
                set_wave35c_mode(1);
                set_wave35c_smolgen_blend(sub_cfgs[ci].1);
                for _ in 0..2 {
                    let o = models[ci].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0) + o.value.hl_logits.mean() + o.policy_q.sibling_q.mean();
                    let grads = l.backward();
                    let m = models[ci].clone();
                    models[ci] = optims[ci].step(1e-3, m, grads);
                }
            }
            for _ in 0..10 {
                for ci in 0..2 {
                    set_wave35c_mode(1);
                    set_wave35c_smolgen_blend(sub_cfgs[ci].1);
                    AdCuda::sync(&device).expect("pre");
                    let t0 = Instant::now();
                    let o = models[ci].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0) + o.value.hl_logits.mean() + o.policy_q.sibling_q.mean();
                    let grads = l.backward();
                    let m = models[ci].clone();
                    models[ci] = optims[ci].step(1e-3, m, grads);
                    AdCuda::sync(&device).expect("post");
                    per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            let mut s = format!("[W35C SUB-SG-BLEND N={bn:2}]");
            for ci in 0..2 {
                per_ms[ci].sort_by(|a, b| a.total_cmp(b));
                let med = per_ms[ci][per_ms[ci].len() / 2];
                let _ = write!(s, " {}={:.2}/{med:.2}ms", sub_cfgs[ci].0, per_ms[ci][0]);
            }
            eprintln!("{s}");
        }

        // Main 4-mode interleaved A/B: off (0) vs row0 (1) vs policy (2) vs both (3)
        // V4Model 192x3, B=512, N in {16, 32, 64}, A in {16, 32}, static & smolgen,
        // AMP-BF16 train + pure Cuda<bf16> infer.
        let modes: &[(&str, u8)] = &[("off", 0), ("row0", 1), ("pol", 2), ("both", 3)];
        set_wave35c_smolgen_blend(true);

        for &ba in &[16usize, 32] {
            for &has_smolgen in &[false, true] {
                let tag = if has_smolgen { "smolgen" } else { "static" };
                let cfg = V4Config::tactical_192x3().with_smolgen(has_smolgen);

                for &bn in &[16usize, 32, 64] {
                    let mut rng = SplitMix64::new(35_990 + (bn * 10 + ba) as u64 + u64::from(has_smolgen) * 3);
                    let codes: Vec<i32> = (0..bs * bn * bn)
                        .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                        .collect();

                    let pair_t = Tensor::<AdCuda, 3, BurnInt>::from_data(TensorData::new(codes.clone(), [bs, bn, bn]), &device);
                    let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), &device);
                    let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                    let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), &device);
                    let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
                    let ai_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let ti_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                    let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                    let mut models: Vec<V4Model<AdCuda>> = modes.iter().map(|_| V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true)).collect();
                    let mut optims: Vec<V4FusedAdamW<AdCuda>> = modes.iter().map(|_| V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995)))).collect();
                    let steps = if bn >= 64 { 8usize } else { 10usize };
                    let mut per_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); modes.len()];

                    let mut run_tr = |ci: usize, m_flag: u8| {
                        set_wave35c_mode(m_flag);
                        let o = models[ci].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let grads = l.backward();
                        let m = models[ci].clone();
                        models[ci] = optims[ci].step(1e-3, m, grads);
                    };

                    for (ci, &(_, mf)) in modes.iter().enumerate() {
                        for _ in 0..2 {
                            run_tr(ci, mf);
                        }
                    }
                    for _ in 0..steps {
                        for (ci, &(_, mf)) in modes.iter().enumerate() {
                            AdCuda::sync(&device).expect("pre");
                            let t0 = Instant::now();
                            run_tr(ci, mf);
                            AdCuda::sync(&device).expect("post");
                            per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    let mut line = format!("[W35C TRAIN+ADAMW {tag:7} N={bn:2} A={ba:2}]");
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

                    // Pure Cuda<bf16> inference
                    let bf_model = V4Model::<CudaBf16>::new(cfg, &device);
                    let pair_b = Tensor::<CudaBf16, 3, BurnInt>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                    let ent_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), (&device, DType::BF16));
                    let mask_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                    let goal_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), (&device, DType::BF16));
                    let act_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), (&device, DType::BF16));
                    let ai_b = Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                    let ti_b = Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);

                    let mut inf_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(12); modes.len()];
                    let run_inf = |mf: u8| {
                        set_wave35c_mode(mf);
                        let o = bf_model.forward(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), ai_b.clone(), ti_b.clone());
                        let chk = o.value.hl_logits.sum().into_data().convert::<f32>().to_vec::<f32>().unwrap()[0];
                        assert!(chk.is_finite());
                    };
                    for &(_, mf) in modes {
                        for _ in 0..3 {
                            run_inf(mf);
                        }
                    }
                    for _ in 0..12 {
                        for (ci, &(_, mf)) in modes.iter().enumerate() {
                            CudaBf16::sync(&device).expect("pre");
                            let t0 = Instant::now();
                            run_inf(mf);
                            CudaBf16::sync(&device).expect("post");
                            inf_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    let mut line_i = format!("[W35C PURE-BF16   {tag:7} N={bn:2} A={ba:2}]");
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

    #[test]
    fn wave39d_rectangular_policy_cross_attn_parity() {
        let _guard = ModeGuard::new();
        set_wave35c_mode(3);
        set_wave35c_policy_parts(true, true);
        let device = CudaDevice::default();
        let h = 4usize;
        let hd = 32usize;
        let d_pol = h * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let a_vals: &[usize] = &[1, 7, 15, 16, 17, 32];
        let n_vals: &[usize] = &[15, 16, 31, 32, 63, 64];

        let mut worst_amp_o = 0.0f32;
        let mut worst_amp_g = 0.0f32;
        let mut worst_pure_o = 0.0f32;

        for &a in a_vals {
            for &n in n_vals {
                let b = 3usize;
                let seed = 39_400 + (a * 131 + n * 17) as u64;
                let q_d = rand_vec(b * a * d_pol, seed + 1, 0.9);
                let k_d = rand_vec(b * n * d_pol, seed + 2, 0.9);
                let v_d = rand_vec(b * n * d_pol, seed + 3, 0.9);
                let dy_d = rand_vec(b * a * d_pol, seed + 4, 0.7);
                let mut pad_d = vec![0.0f32; b * n];
                pad_d[n - 1] = -1e9;
                for j in (n / 2)..n {
                    pad_d[n + j] = -1e9;
                }
                for j in 0..n {
                    pad_d[2 * n + j] = -1e9; // all-masked row
                }

                let (o_ref, dq_ref, dk_ref, dv_ref) =
                    cpu_cross_attn_fp64_ref(b, a, n, h, &q_d, &k_d, &v_d, &pad_d, &dy_d, scale);

                let run_amp = |w39d_on: bool| {
                    set_wave39d_policy_1w_v8(w39d_on);
                    let q_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(q_d.clone(), [b, a, d_pol]), &device).require_grad();
                    let k_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_pol]), &device).require_grad();
                    let v_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_pol]), &device).require_grad();
                    let p_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), &device);
                    let dy_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(dy_d.clone(), [b, a, d_pol]), &device);
                    let o = try_fused_policy_cross_attn(
                        q_t.clone(),
                        k_t.clone().cast(FloatDType::BF16),
                        v_t.clone().cast(FloatDType::BF16),
                        p_t,
                        scale,
                        h,
                    )
                    .expect("policy_cross_attn amp");
                    assert_eq!(o.dtype(), DType::BF16);
                    let g = (o.clone().cast(FloatDType::F32) * dy_t).sum().backward();
                    (
                        o.cast(FloatDType::F32).into_data().to_vec::<f32>().unwrap(),
                        q_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap(),
                        k_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap(),
                        v_t.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap(),
                    )
                };

                let run_pure = |w39d_on: bool| {
                    set_wave39d_policy_1w_v8(w39d_on);
                    let q_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(q_d.clone(), [b, a, d_pol]), (&device, DType::BF16));
                    let k_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(k_d.clone(), [b, n, d_pol]), (&device, DType::BF16));
                    let v_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(v_d.clone(), [b, n, d_pol]), (&device, DType::BF16));
                    let p_p = Tensor::<CudaBf16, 2>::from_data(TensorData::new(pad_d.clone(), [b, n]), (&device, DType::BF16));
                    let o_p = try_fused_policy_cross_attn(q_p, k_p, v_p, p_p, scale, h)
                        .expect("policy_cross_attn pure bf16");
                    assert_eq!(o_p.dtype(), DType::BF16);
                    o_p.into_data().convert::<f32>().to_vec::<f32>().unwrap()
                };

                let (o0, dq0, dk0, dv0) = run_amp(false);
                let p0 = run_pure(false);
                let (om, dqm, dkm, dvm) = run_amp(true);
                assert_eq!(o0, om, "W39D 1w_v8 AMP fwd bit mismatch A={a} N={n}");
                assert_eq!(dq0, dqm, "W39D 1w_v8 AMP dQ bit mismatch A={a} N={n}");
                assert_eq!(dk0, dkm, "W39D 1w_v8 AMP dK bit mismatch A={a} N={n}");
                assert_eq!(dv0, dvm, "W39D 1w_v8 AMP dV bit mismatch A={a} N={n}");

                let pm = run_pure(true);
                assert_eq!(p0, pm, "W39D 1w_v8 pure-BF16 fwd bit mismatch A={a} N={n}");

                let eo = max_abs_diff(&o_ref, &om);
                let eg = max_abs_diff(&dq_ref, &dqm)
                    .max(max_abs_diff(&dk_ref, &dkm))
                    .max(max_abs_diff(&dv_ref, &dvm));
                let ep = max_abs_diff(&o_ref, &pm);
                worst_amp_o = worst_amp_o.max(eo);
                worst_amp_g = worst_amp_g.max(eg);
                worst_pure_o = worst_pure_o.max(ep);
                assert!(
                    eo < 2e-2 && eg < 4e-2 && ep < 2e-2,
                    "W39D 1w_v8 FP64 parity A={a} N={n}: eo={eo:.2e} eg={eg:.2e} ep={ep:.2e}"
                );
            }
        }
        eprintln!(
            "[Wave39D rectangular policy_cross_attn parity] 36 shapes BIT-EXACT vs baseline | FP64 amp={worst_amp_o:.2e}/{worst_amp_g:.2e} pure={worst_pure_o:.2e} PASS"
        );
    }

    #[ignore = "Wave 39D RTX 5070 Ti 2-run synced interleaved A/B: isolated policy_cross_attn + full V4Model"]
    #[test]
    fn wave39d_rtx5070ti_policy_ab_benchmark() {
        use std::fmt::Write as _;
        use std::time::Instant;

        let _guard = ModeGuard::new();
        set_wave35c_mode(3);
        set_wave35c_smolgen_blend(true);
        set_wave35c_policy_parts(true, true);

        let device = CudaDevice::default();
        let bs = 512usize;
        let ba = 16usize;
        let h = 4usize;
        let hd = 32usize;
        let d_pol = h * hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let variants: &[(&str, bool)] = &[("base", false), ("1w_v8", true)];

        for run in 1..=2usize {
            eprintln!("=== Wave 39D D1 Policy Cross-Attn A/B Run {run}/2 (B={bs}, A={ba}) ===");

            // 1. Isolated policy_cross_attn: pure BF16 fwd-only & AMP-BF16 fwd+bwd (grads consumed!)
            for &bn in &[16usize, 32, 64] {
                let q_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * d_pol], [bs, ba, d_pol]), (&device, DType::BF16));
                let k_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d_pol], [bs, bn, d_pol]), (&device, DType::BF16));
                let v_p = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d_pol], [bs, bn, d_pol]), (&device, DType::BF16));
                let p_p = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));

                let mut fwd_us: Vec<Vec<f64>> = vec![Vec::with_capacity(20); variants.len()];
                let inner_rep = 8usize;
                for &(_, on) in variants {
                    set_wave39d_policy_1w_v8(on);
                    for _ in 0..3 {
                        let o = try_fused_policy_cross_attn(q_p.clone(), k_p.clone(), v_p.clone(), p_p.clone(), scale, h).unwrap();
                        std::hint::black_box(o);
                    }
                    CudaBf16::sync(&device).expect("warm");
                }
                for _ in 0..20 {
                    for (vi, &(_, on)) in variants.iter().enumerate() {
                        set_wave39d_policy_1w_v8(on);
                        CudaBf16::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        for _ in 0..inner_rep {
                            let o = try_fused_policy_cross_attn(q_p.clone(), k_p.clone(), v_p.clone(), p_p.clone(), scale, h).unwrap();
                            std::hint::black_box(o);
                        }
                        CudaBf16::sync(&device).expect("post");
                        fwd_us[vi].push(t0.elapsed().as_secs_f64() * 1e6 / inner_rep as f64);
                    }
                }
                let mut line = format!("[W39D ISO-XATTN FWD   R{run} A={ba:2} N={bn:2}]");
                let mut bmed = 1.0f64;
                for (vi, &(name, _)) in variants.iter().enumerate() {
                    fwd_us[vi].sort_by(|a, b| a.total_cmp(b));
                    let med = fwd_us[vi][fwd_us[vi].len() / 2];
                    if vi == 0 { bmed = med; }
                    let _ = write!(line, " {name}={:6.1}/{med:6.1}us({:.2}x)", fwd_us[vi][0], bmed / med);
                }
                eprintln!("{line}");

                let q_a = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * d_pol], [bs, ba, d_pol]), &device).require_grad();
                let k_a = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d_pol], [bs, bn, d_pol]), &device).require_grad();
                let v_a = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * d_pol], [bs, bn, d_pol]), &device).require_grad();
                let p_a = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.0f32; bs * bn], [bs, bn]), &device);
                let dy_a = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.05f32; bs * ba * d_pol], [bs, ba, d_pol]), &device);
                let mut fb_us: Vec<Vec<f64>> = vec![Vec::with_capacity(16); variants.len()];
                for &(_, on) in variants {
                    set_wave39d_policy_1w_v8(on);
                    for _ in 0..3 {
                        let o = try_fused_policy_cross_attn(q_a.clone(), k_a.clone().cast(FloatDType::BF16), v_a.clone().cast(FloatDType::BF16), p_a.clone(), scale, h).unwrap();
                        let g = (o.cast(FloatDType::F32) * dy_a.clone()).sum().backward();
                        std::hint::black_box((q_a.grad(&g), k_a.grad(&g), v_a.grad(&g)));
                    }
                    AdCuda::sync(&device).expect("warm");
                }
                for _ in 0..16 {
                    for (vi, &(_, on)) in variants.iter().enumerate() {
                        set_wave39d_policy_1w_v8(on);
                        AdCuda::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        for _ in 0..4 {
                            let o = try_fused_policy_cross_attn(q_a.clone(), k_a.clone().cast(FloatDType::BF16), v_a.clone().cast(FloatDType::BF16), p_a.clone(), scale, h).unwrap();
                            let g = (o.cast(FloatDType::F32) * dy_a.clone()).sum().backward();
                            std::hint::black_box((q_a.grad(&g), k_a.grad(&g), v_a.grad(&g)));
                        }
                        AdCuda::sync(&device).expect("post");
                        fb_us[vi].push(t0.elapsed().as_secs_f64() * 1e6 / 4.0);
                    }
                }
                let mut line_fb = format!("[W39D ISO-XATTN F+B   R{run} A={ba:2} N={bn:2}]");
                let mut bmed_fb = 1.0f64;
                for (vi, &(name, _)) in variants.iter().enumerate() {
                    fb_us[vi].sort_by(|a, b| a.total_cmp(b));
                    let med = fb_us[vi][fb_us[vi].len() / 2];
                    if vi == 0 { bmed_fb = med; }
                    let _ = write!(line_fb, " {name}={:6.1}/{med:6.1}us({:.2}x)", fb_us[vi][0], bmed_fb / med);
                }
                eprintln!("{line_fb}");
            }

            // 2. Full V4Model (static, B=512, A=16, N in {16, 32, 64}): AMP-BF16 train+AdamW & pure-BF16 infer
            let cfg = V4Config::tactical_192x3();
            for &bn in &[16usize, 32, 64] {
                let mut rng = SplitMix64::new(39_490 + bn as u64);
                let codes: Vec<i32> = (0..bs * bn * bn)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();

                let pair_t = Tensor::<AdCuda, 3, BurnInt>::from_data(TensorData::new(codes.clone(), [bs, bn, bn]), &device);
                let ent_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), &device);
                let mask_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
                let goal_t = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), &device);
                let act_t = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), &device);
                let ai_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_t = Tensor::<AdCuda, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; bs * ba], [bs, ba]), &device);
                let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);

                let m0 = V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true);
                let mut models: Vec<V4Model<AdCuda>> = variants.iter().map(|_| m0.clone()).collect();
                let mut optims: Vec<V4FusedAdamW<AdCuda>> = variants.iter().map(|_| V4FusedAdamW::new(V4FusedAdamWConfig::new().with_ema_decay(Some(0.995)))).collect();
                let steps = 10usize;
                let mut tr_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); variants.len()];
                for (vi, &(_, on)) in variants.iter().enumerate() {
                    set_wave39d_policy_1w_v8(on);
                    for _ in 0..2 {
                        let o = models[vi].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0) + o.value.hl_logits.mean() + o.policy_q.sibling_q.mean();
                        let g = l.backward();
                        let m = models[vi].clone();
                        models[vi] = optims[vi].step(1e-3, m, g);
                    }
                }
                for _ in 0..steps {
                    for (vi, &(_, on)) in variants.iter().enumerate() {
                        set_wave39d_policy_1w_v8(on);
                        AdCuda::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        let o = models[vi].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0) + o.value.hl_logits.mean() + o.policy_q.sibling_q.mean();
                        let g = l.backward();
                        let m = models[vi].clone();
                        models[vi] = optims[vi].step(1e-3, m, g);
                        AdCuda::sync(&device).expect("post");
                        tr_ms[vi].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line_tr = format!("[W39D V4Model TRAIN   R{run} A={ba:2} N={bn:2}]");
                let mut bmed_tr = 1.0f64;
                for (vi, &(name, _)) in variants.iter().enumerate() {
                    tr_ms[vi].sort_by(|a, b| a.total_cmp(b));
                    let med = tr_ms[vi][tr_ms[vi].len() / 2];
                    if vi == 0 { bmed_tr = med; }
                    let _ = write!(line_tr, " {name}={:5.2}/{med:5.2}ms({:.3}x)", tr_ms[vi][0], bmed_tr / med);
                }
                eprintln!("{line_tr}");

                let bf_model = V4Model::<CudaBf16>::new(cfg, &device);
                let pair_b = Tensor::<CudaBf16, 3, BurnInt>::from_data(TensorData::new(codes, [bs, bn, bn]), &device);
                let ent_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * bn * cfg.entity_dim], [bs, bn, cfg.entity_dim]), (&device, DType::BF16));
                let mask_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let goal_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.goal_dim], [bs, cfg.goal_dim]), (&device, DType::BF16));
                let act_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * ba * cfg.action_dim], [bs, ba, cfg.action_dim]), (&device, DType::BF16));
                let ai_b = Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| (k % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let ti_b = Tensor::<CudaBf16, 2, BurnInt>::from_data(TensorData::new((0..bs * ba).map(|k| ((k + 3) % bn) as i32).collect::<Vec<_>>(), [bs, ba]), &device);
                let mut inf_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(14); variants.len()];
                for &(_, on) in variants {
                    set_wave39d_policy_1w_v8(on);
                    for _ in 0..3 {
                        let o = bf_model.forward(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), ai_b.clone(), ti_b.clone());
                        std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits));
                    }
                    CudaBf16::sync(&device).expect("warm");
                }
                for _ in 0..14 {
                    for (vi, &(_, on)) in variants.iter().enumerate() {
                        set_wave39d_policy_1w_v8(on);
                        CudaBf16::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        let o = bf_model.forward(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), ai_b.clone(), ti_b.clone());
                        std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits));
                        CudaBf16::sync(&device).expect("post");
                        inf_ms[vi].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line_inf = format!("[W39D V4Model INFER   R{run} A={ba:2} N={bn:2}]");
                let mut bmed_inf = 1.0f64;
                for (vi, &(name, _)) in variants.iter().enumerate() {
                    inf_ms[vi].sort_by(|a, b| a.total_cmp(b));
                    let med = inf_ms[vi][inf_ms[vi].len() / 2];
                    if vi == 0 { bmed_inf = med; }
                    let _ = write!(line_inf, " {name}={:5.2}/{med:5.2}ms({:.3}x)", inf_ms[vi][0], bmed_inf / med);
                }
                eprintln!("{line_inf}");
            }
        }
    }
}
