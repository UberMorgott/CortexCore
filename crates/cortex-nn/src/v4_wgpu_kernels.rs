//! Wave 35A: Portable cross-vendor CubeCL `#[cube]` elementwise & normalization kernels for
//! `gpu-wgpu` (`WgpuRuntime`: Vulkan SPIR-V + WGSL fallback) with asynchronous `burn-fusion`
//! submission and exact analytic `burn-autodiff` `Backward` passes.
//!
//! Covers:
//! - Fused `SwiGLU` (`silu(gate) * up`) fwd + bwd (`Vector<f32, 4/2/1>`).
//! - Fused `[ResidualAdd] + RMSNorm + [FiLM]` fwd + bwd (`D <= 256`, register-resident fwd,
//!   single-pass CTA-per-batch bwd with algebraic `A[b, c]` factorization, preserving Smolgen
//!   pre-`norm1` `h0 = x_sum[:, 0:1, :]`).
//!
//! **100% Wave-Agnostic Portability**: Uses ONLY 1D `SharedMemory<f32>` binary tree reductions
//! (`CubeDim::new_1d(64)` / `CubeDim::new_1d(256)`) with strictly uniform `sync_cube()` barriers
//! and ZERO `plane_sum` / `plane_shuffle` intrinsics — safe across AMD RDNA Wave64, NVIDIA /
//! Apple / AMD Wave32, and Intel Xe16.

use core::any::{Any, TypeId};
use std::sync::atomic::{AtomicBool, Ordering};

use burn_autodiff::Autodiff;
use burn_autodiff::checkpoint::base::Checkpointer;
use burn_autodiff::checkpoint::strategy::NoCheckpointing;
use burn_autodiff::grads::Gradients;
use burn_autodiff::ops::{Backward, Ops, OpsKind};
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Tensor, TensorPrimitive};
use burn_cubecl::fusion::FusionCubeRuntime;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
use burn_cubecl::{BoolElement, CubeBackend};
use burn_fusion::stream::{Operation, OperationStreams};
use burn_fusion::FusionTensor;
use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};
use burn_tensor::{DType, Shape};
use burn_wgpu::{Wgpu, WgpuRuntime};
use cubecl::prelude::*;

type InnerWgpu = CubeBackend<WgpuRuntime, f32, i32, u8>;
type WgpuRt = FusionCubeRuntime<WgpuRuntime>;
type WgpuB<BT> = Wgpu<f32, i32, BT>;
type AdWgpu<BT> = Autodiff<Wgpu<f32, i32, BT>, NoCheckpointing>;

static ENABLE_WGPU_SWIGLU: AtomicBool = AtomicBool::new(true);
static ENABLE_WGPU_RMSNORM: AtomicBool = AtomicBool::new(true);

/// Runtime toggle for Wave 35A WGPU fused kernels (used by parity tests & synced A/B benchmarks).
#[inline]
pub(crate) fn set_switches(swiglu: bool, rmsnorm: bool) {
    ENABLE_WGPU_SWIGLU.store(swiglu, Ordering::Relaxed);
    ENABLE_WGPU_RMSNORM.store(rmsnorm, Ordering::Relaxed);
}

#[inline]
pub(crate) fn switches() -> (bool, bool) {
    (
        ENABLE_WGPU_SWIGLU.load(Ordering::Relaxed),
        ENABLE_WGPU_RMSNORM.load(Ordering::Relaxed),
    )
}

#[inline]
fn swiglu_enabled() -> bool {
    ENABLE_WGPU_SWIGLU.load(Ordering::Relaxed)
}

#[inline]
fn rmsnorm_enabled() -> bool {
    ENABLE_WGPU_RMSNORM.load(Ordering::Relaxed)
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
fn pick_vec_size(len: usize) -> VectorSize {
    if len.is_multiple_of(4) {
        4
    } else if len.is_multiple_of(2) {
        2
    } else {
        1
    }
}

/// Maps `d ∈ 1..=256` to `(d_mode, exact_d)` for 64-wide coalesced tiles (`1..=4` elems/lane).
#[inline]
fn wgpu_d_mode(d: usize) -> (u32, bool) {
    if d <= 64 {
        (0, d == 64)
    } else if d <= 128 {
        (1, d == 128)
    } else if d <= 192 {
        (2, d == 192)
    } else {
        (3, d == 256)
    }
}

// ============================================================================
// Portable 1D Shared-Memory Reduction Helpers (ZERO plane_sum / Wave32 assumptions)
// ============================================================================

/// 64-thread (`CubeDim::new_1d(64)`) portable shared-memory binary tree sum broadcast to all
/// 64 threads. Strictly uniform `sync_cube()` barriers -> safe on Wave64, Wave32, Xe16.
#[cube]
fn block_sum_64_broadcast(val: f32) -> f32 {
    let tid = UNIT_POS_X as usize;
    let mut smem = SharedMemory::<f32>::new(64usize);
    smem[tid] = val;
    sync_cube();
    #[unroll]
    for shift in 0..5u32 {
        let stride = comptime!(32usize >> shift);
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
    }
    if tid == 0usize {
        smem[0] = smem[0] + smem[1];
    }
    sync_cube();
    smem[0]
}

/// 64-thread (`CubeDim::new_1d(64)`) portable shared-memory binary tree sum returned on lane 0
/// (`0.0` on other threads; saves the final broadcast barrier).
#[cube]
fn block_sum_64_to_lane0(val: f32) -> f32 {
    let tid = UNIT_POS_X as usize;
    let mut smem = SharedMemory::<f32>::new(64usize);
    smem[tid] = val;
    sync_cube();
    #[unroll]
    for shift in 0..5u32 {
        let stride = comptime!(32usize >> shift);
        if tid < stride {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        sync_cube();
    }
    if tid == 0usize {
        smem[0] + smem[1]
    } else {
        f32::new(0.0f32)
    }
}

// ============================================================================
// Kernel #1: Portable Fused F32 SwiGLU `silu(gate) * up` (fwd + bwd)
// ============================================================================

#[cube(launch_unchecked)]
fn wgpu_swiglu_fwd_kernel<N: Size>(
    gate: &Array<Vector<f32, N>>,
    up: &Array<Vector<f32, N>>,
    out: &mut Array<Vector<f32, N>>,
    len_vec: usize,
) {
    let stride = (CUBE_COUNT_X as usize) * 256usize;
    let mut idx = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    while idx < len_vec {
        let gv = gate[idx];
        let uv = up[idx];
        let vs = comptime!(gv.size());
        let mut ov = gv;
        #[unroll]
        for k in 0..vs {
            let g = gv[k];
            let u = uv[k];
            let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
            ov[k] = g * s * u;
        }
        out[idx] = ov;
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn wgpu_swiglu_bwd_2_kernel<N: Size>(
    gate: &Array<Vector<f32, N>>,
    up: &Array<Vector<f32, N>>,
    dy: &Array<Vector<f32, N>>,
    d_gate: &mut Array<Vector<f32, N>>,
    d_up: &mut Array<Vector<f32, N>>,
    len_vec: usize,
) {
    let stride = (CUBE_COUNT_X as usize) * 256usize;
    let mut idx = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    while idx < len_vec {
        let gv = gate[idx];
        let uv = up[idx];
        let dv = dy[idx];
        let vs = comptime!(gv.size());
        let mut dgv = gv;
        let mut duv = uv;
        #[unroll]
        for k in 0..vs {
            let g = gv[k];
            let u = uv[k];
            let d = dv[k];
            let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
            dgv[k] = d * u * s * (1.0f32 + g * (1.0f32 - s));
            duv[k] = d * g * s;
        }
        d_gate[idx] = dgv;
        d_up[idx] = duv;
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn wgpu_swiglu_bwd_gate_kernel<N: Size>(
    gate: &Array<Vector<f32, N>>,
    up: &Array<Vector<f32, N>>,
    dy: &Array<Vector<f32, N>>,
    d_gate: &mut Array<Vector<f32, N>>,
    len_vec: usize,
) {
    let stride = (CUBE_COUNT_X as usize) * 256usize;
    let mut idx = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    while idx < len_vec {
        let gv = gate[idx];
        let uv = up[idx];
        let dv = dy[idx];
        let vs = comptime!(gv.size());
        let mut dgv = gv;
        #[unroll]
        for k in 0..vs {
            let g = gv[k];
            let u = uv[k];
            let d = dv[k];
            let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
            dgv[k] = d * u * s * (1.0f32 + g * (1.0f32 - s));
        }
        d_gate[idx] = dgv;
        idx += stride;
    }
}

#[cube(launch_unchecked)]
fn wgpu_swiglu_bwd_up_kernel<N: Size>(
    gate: &Array<Vector<f32, N>>,
    dy: &Array<Vector<f32, N>>,
    d_up: &mut Array<Vector<f32, N>>,
    len_vec: usize,
) {
    let stride = (CUBE_COUNT_X as usize) * 256usize;
    let mut idx = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    while idx < len_vec {
        let gv = gate[idx];
        let dv = dy[idx];
        let vs = comptime!(gv.size());
        let mut duv = gv;
        #[unroll]
        for k in 0..vs {
            let g = gv[k];
            let d = dv[k];
            let s = 1.0f32 / (1.0f32 + (0.0f32 - g).exp());
            duv[k] = d * g * s;
        }
        d_up[idx] = duv;
        idx += stride;
    }
}

#[derive(Debug)]
struct WgpuSwiGluFwdOp {
    gate: TensorIr,
    up: TensorIr,
    out: TensorIr,
}

impl Operation<WgpuRt> for WgpuSwiGluFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let gate = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.gate));
        let up = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.up));
        let shape = self.out.shape.clone();
        let len = shape.num_elements();
        let out = empty_device_contiguous_dtype(
            gate.client.clone(),
            gate.device.clone(),
            shape,
            DType::F32,
        );
        if len > 0 {
            let vec_size = pick_vec_size(len);
            let len_vec = len / vec_size as usize;
            let cube_dim = CubeDim::new_1d(256);
            let grid_x = len_vec.div_ceil(256).min(65_535) as u32;
            let cube_count = CubeCount::Static(grid_x, 1, 1);
            unsafe {
                wgpu_swiglu_fwd_kernel::launch_unchecked(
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
        handles.register_float_tensor::<InnerWgpu>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct WgpuSwiGluBwdOp {
    gate: TensorIr,
    up: TensorIr,
    dy: TensorIr,
    d_gate: Option<TensorIr>,
    d_up: Option<TensorIr>,
}

impl Operation<WgpuRt> for WgpuSwiGluBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let gate = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.gate));
        let up = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.up));
        let dy = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.dy));
        let shape = self.gate.shape.clone();
        let len = shape.num_elements();
        let vec_size = pick_vec_size(len);
        let len_vec = len / vec_size as usize;
        let cube_dim = CubeDim::new_1d(256);
        let grid_x = len_vec.div_ceil(256).min(65_535) as u32;
        let cube_count = CubeCount::Static(grid_x, 1, 1);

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
                        wgpu_swiglu_bwd_2_kernel::launch_unchecked(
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
                handles.register_float_tensor::<InnerWgpu>(&dg_ir.id, d_gate);
                handles.register_float_tensor::<InnerWgpu>(&du_ir.id, d_up);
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
                        wgpu_swiglu_bwd_gate_kernel::launch_unchecked(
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
                handles.register_float_tensor::<InnerWgpu>(&dg_ir.id, d_gate);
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
                        wgpu_swiglu_bwd_up_kernel::launch_unchecked(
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
                handles.register_float_tensor::<InnerWgpu>(&du_ir.id, d_up);
            }
            (None, None) => {}
        }
    }
}

fn wgpu_swiglu_fwd(gate: FusionTensor<WgpuRt>, up: FusionTensor<WgpuRt>) -> FusionTensor<WgpuRt> {
    let client = gate.client.clone();
    let shape = gate.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&gate);
    streams.tensor(&up);
    let g_ir = gate.into_ir();
    let u_ir = up.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_wgpu_swiglu_fwd",
        &[g_ir.clone(), u_ir.clone()],
        core::slice::from_ref(&out_ir),
    ));
    let op = WgpuSwiGluFwdOp {
        gate: g_ir,
        up: u_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

fn wgpu_swiglu_bwd(
    gate: FusionTensor<WgpuRt>,
    up: FusionTensor<WgpuRt>,
    dy: FusionTensor<WgpuRt>,
    need_dg: bool,
    need_du: bool,
) -> (Option<FusionTensor<WgpuRt>>, Option<FusionTensor<WgpuRt>>) {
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
        "v4_wgpu_swiglu_bwd",
        &[g_ir.clone(), u_ir.clone(), dy_ir.clone()],
        &out_irs,
    ));
    let op = WgpuSwiGluBwdOp {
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
struct WgpuFusedSwiGluBwd;

impl<BT: BoolElement> Backward<WgpuB<BT>, 2> for WgpuFusedSwiGluBwd {
    type State = (FusionTensor<WgpuRt>, FusionTensor<WgpuRt>);

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (gate, up) = ops.state;
        let dy = grads.consume::<WgpuB<BT>>(&ops.node);
        let [parent_g, parent_u] = ops.parents;
        let need_dg = parent_g.is_some();
        let need_du = parent_u.is_some();
        if !need_dg && !need_du {
            return;
        }
        let (dg, du) = wgpu_swiglu_bwd(gate, up, dy, need_dg, need_du);
        if let (Some(n_g), Some(gg)) = (parent_g, dg) {
            grads.register::<WgpuB<BT>>(n_g.id, gg);
        }
        if let (Some(n_u), Some(gu)) = (parent_u, du) {
            grads.register::<WgpuB<BT>>(n_u.id, gu);
        }
    }
}

fn dispatch_swiglu_ad<B: Backend, BT: BoolElement>(
    gate: Tensor<B, 3>,
    up: Tensor<B, 3>,
) -> Tensor<B, 3> {
    let g_w: Tensor<AdWgpu<BT>, 3> = try_cast(gate).ok().unwrap();
    let u_w: Tensor<AdWgpu<BT>, 3> = try_cast(up).ok().unwrap();
    let g_ad = g_w.into_primitive().tensor();
    let u_ad = u_w.into_primitive().tensor();

    let out_ad = match WgpuFusedSwiGluBwd
        .prepare::<NoCheckpointing>([g_ad.node.clone(), u_ad.node.clone()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => {
            let g_p = g_ad.primitive;
            let u_p = u_ad.primitive;
            let out = wgpu_swiglu_fwd(g_p.clone(), u_p.clone());
            prep.finish((g_p, u_p), out)
        }
        OpsKind::UnTracked(prep) => {
            let out = wgpu_swiglu_fwd(g_ad.primitive, u_ad.primitive);
            prep.finish(out)
        }
    };
    let out_t = Tensor::<AdWgpu<BT>, 3>::from_primitive(TensorPrimitive::Float(out_ad));
    try_cast(out_t).ok().unwrap()
}

fn dispatch_swiglu_plain<B: Backend, BT: BoolElement>(
    gate: Tensor<B, 3>,
    up: Tensor<B, 3>,
) -> Tensor<B, 3> {
    let g_w: Tensor<WgpuB<BT>, 3> = try_cast(gate).ok().unwrap();
    let u_w: Tensor<WgpuB<BT>, 3> = try_cast(up).ok().unwrap();
    let out = wgpu_swiglu_fwd(
        g_w.into_primitive().tensor(),
        u_w.into_primitive().tensor(),
    );
    let out_t = Tensor::<WgpuB<BT>, 3>::from_primitive(TensorPrimitive::Float(out));
    try_cast(out_t).ok().unwrap()
}

/// Attempts portable fused WGPU `silu(gate) * up` (F32) on `Autodiff<Wgpu>` / `Autodiff<Vulkan>`
/// and plain `Wgpu` / `Vulkan`.
#[inline]
pub(crate) fn try_wgpu_fused_swiglu<B: Backend>(
    gate: Tensor<B, 3>,
    up: Tensor<B, 3>,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 3>)> {
    if !swiglu_enabled() || gate.dtype() != DType::F32 || up.dtype() != DType::F32 {
        return Err((gate, up));
    }
    if TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>() {
        Ok(dispatch_swiglu_ad::<B, u32>(gate, up))
    } else if TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>() {
        Ok(dispatch_swiglu_ad::<B, u8>(gate, up))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_swiglu_plain::<B, u32>(gate, up))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_swiglu_plain::<B, u8>(gate, up))
    } else {
        Err((gate, up))
    }
}

// ============================================================================
// Kernel #2: Portable Fused F32 [ResidualAdd] + RMSNorm + [FiLM] (D <= 256)
//   - Fwd: 1D CubeDim(64), 1 WG per (batch, tok), 1..=4 regs/lane, 64-wide SMEM tree
//   - Bwd: 1D CubeDim(256) = 4x64 groups per batch, uniform tok_base loop, 4 parallel
//          64-wide SMEM dot trees + cross-group SMEM reduction for d_film & d_gamma_partials
//   - Stage-2 d_gamma: 1D CubeDim(64), 1 WG per col, 64-wide SMEM tree (zero atomics)
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_res_rmsnorm_film_fwd_kernel(
    x: &Array<f32>,
    res: &Array<f32>,
    gamma: &Array<f32>,
    film: &Array<f32>,
    x_sum: &mut Array<f32>,
    out: &mut Array<f32>,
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
) {
    let lane = UNIT_POS_X as usize;
    let tok = CUBE_POS_X as usize;
    let batch_idx = CUBE_POS_Y as usize;
    let row = batch_idx * n_len + tok;
    let base = row * d;
    let film_base = batch_idx * (2usize * d);

    let zero = f32::new(0.0f32);
    let one = f32::new(1.0f32);
    let mut sum_sq = zero;

    // Pass 1: Load x (+ res), optionally write x_sum, retain s0..s3 in registers, accumulate sq.
    let c0 = lane;
    let mut s0 = zero;
    if comptime!(exact_d) || c0 < d {
        let mut v = x[base + c0];
        if comptime!(has_res) {
            v += res[base + c0];
            if comptime!(write_x_sum) {
                x_sum[base + c0] = v;
            }
        }
        s0 = v;
        sum_sq += v * v;
    }

    let c1 = lane + 64usize;
    let mut s1 = zero;
    if comptime!(d_mode >= 1) {
        if comptime!(exact_d) || c1 < d {
            let mut v = x[base + c1];
            if comptime!(has_res) {
                v += res[base + c1];
                if comptime!(write_x_sum) {
                    x_sum[base + c1] = v;
                }
            }
            s1 = v;
            sum_sq += v * v;
        }
    }

    let c2 = lane + 128usize;
    let mut s2 = zero;
    if comptime!(d_mode >= 2) {
        if comptime!(exact_d) || c2 < d {
            let mut v = x[base + c2];
            if comptime!(has_res) {
                v += res[base + c2];
                if comptime!(write_x_sum) {
                    x_sum[base + c2] = v;
                }
            }
            s2 = v;
            sum_sq += v * v;
        }
    }

    let c3 = lane + 192usize;
    let mut s3 = zero;
    if comptime!(d_mode == 3) {
        if comptime!(exact_d) || c3 < d {
            let mut v = x[base + c3];
            if comptime!(has_res) {
                v += res[base + c3];
                if comptime!(write_x_sum) {
                    x_sum[base + c3] = v;
                }
            }
            s3 = v;
            sum_sq += v * v;
        }
    }

    let total_sq = block_sum_64_broadcast(sum_sq);
    let inv_r = one / (total_sq / (d as f32) + eps).sqrt();
    if comptime!(save_inv_rms) {
        if lane == 0usize {
            inv_rms_out[row] = inv_r;
        }
    }

    // Pass 2: Normalize + optional FiLM directly from registers (zero global reloads).
    if comptime!(exact_d) || c0 < d {
        let mut h = s0 * inv_r * gamma[c0];
        if comptime!(has_film) {
            h = (one + film[film_base + c0]) * h + film[film_base + d + c0];
        }
        out[base + c0] = h;
    }
    if comptime!(d_mode >= 1) {
        if comptime!(exact_d) || c1 < d {
            let mut h = s1 * inv_r * gamma[c1];
            if comptime!(has_film) {
                h = (one + film[film_base + c1]) * h + film[film_base + d + c1];
            }
            out[base + c1] = h;
        }
    }
    if comptime!(d_mode >= 2) {
        if comptime!(exact_d) || c2 < d {
            let mut h = s2 * inv_r * gamma[c2];
            if comptime!(has_film) {
                h = (one + film[film_base + c2]) * h + film[film_base + d + c2];
            }
            out[base + c2] = h;
        }
    }
    if comptime!(d_mode == 3) {
        if comptime!(exact_d) || c3 < d {
            let mut h = s3 * inv_r * gamma[c3];
            if comptime!(has_film) {
                h = (one + film[film_base + c3]) * h + film[film_base + d + c3];
            }
            out[base + c3] = h;
        }
    }
}

/// Single-pass 1D CTA-per-batch (`CubeDim::new_1d(256)` = 4 groups × 64 lanes) backward kernel
/// for `RMSNorm + [FiLM]`. Reads `x_sum` and `dy` once, computes `dx`, complete `d_film[b, 0..2D]`,
/// and `d_gamma_partials[b, 0..D]` via algebraic factorization `A[b, c] = sum_n(dy * inv_r * x)`.
///
/// Strictly uniform control flow: all 256 threads execute identical `tok_base` loop iterations
/// (`n_len.div_ceil(4)`) and hit every `sync_cube()` unconditionally. Zero `plane_sum` / atomics.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_rmsnorm_film_bwd_kernel(
    x_sum: &Array<f32>,
    gamma: &Array<f32>,
    film: &Array<f32>,
    dy: &Array<f32>,
    inv_rms: &Array<f32>,
    dx: &mut Array<f32>,
    d_film: &mut Array<f32>,
    d_gamma_partials: &mut Array<f32>,
    n_len: usize,
    d: usize,
    #[comptime] has_film: bool,
    #[comptime] need_dx: bool,
    #[comptime] need_dg: bool,
    #[comptime] need_dfilm: bool,
    #[comptime] d_mode: u32,
    #[comptime] exact_d: bool,
) {
    let tid = UNIT_POS_X as usize;
    let group = tid / 64usize;
    let lane = tid % 64usize;
    let batch_idx = CUBE_POS_X as usize;
    let film_base = batch_idx * (2usize * d);

    let smem_stride = comptime!(if d_mode == 0 {
        64usize
    } else if d_mode == 1 {
        128usize
    } else if d_mode == 2 {
        192usize
    } else {
        256usize
    });

    let mut s_dot = SharedMemory::<f32>::new(comptime!(if need_dx { 256usize } else { 1usize }));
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

    let zero = f32::new(0.0f32);
    let one = f32::new(1.0f32);
    let inv_d = one / (d as f32);

    let c0 = lane;
    let c1 = lane + 64usize;
    let c2 = lane + 128usize;
    let c3 = lane + 192usize;

    // Preload eff_g[k] = gamma[c] * (1 + fg[b, c]) once per batch.
    let mut eg0 = zero;
    if comptime!(exact_d) || c0 < d {
        let mut g = gamma[c0];
        if comptime!(has_film) {
            g *= one + film[film_base + c0];
        }
        eg0 = g;
    }
    let mut eg1 = zero;
    if comptime!(d_mode >= 1) {
        if comptime!(exact_d) || c1 < d {
            let mut g = gamma[c1];
            if comptime!(has_film) {
                g *= one + film[film_base + c1];
            }
            eg1 = g;
        }
    }
    let mut eg2 = zero;
    if comptime!(d_mode >= 2) {
        if comptime!(exact_d) || c2 < d {
            let mut g = gamma[c2];
            if comptime!(has_film) {
                g *= one + film[film_base + c2];
            }
            eg2 = g;
        }
    }
    let mut eg3 = zero;
    if comptime!(d_mode == 3) {
        if comptime!(exact_d) || c3 < d {
            let mut g = gamma[c3];
            if comptime!(has_film) {
                g *= one + film[film_base + c3];
            }
            eg3 = g;
        }
    }

    let mut aa0 = zero;
    let mut aa1 = zero;
    let mut aa2 = zero;
    let mut aa3 = zero;

    let mut fb0 = zero;
    let mut fb1 = zero;
    let mut fb2 = zero;
    let mut fb3 = zero;

    let mut tok_base = 0usize;
    while tok_base < n_len {
        let tok = tok_base + group;
        let active = tok < n_len;

        let mut base = 0usize;
        let mut inv_r = zero;
        let mut dot = zero;

        let mut s0 = zero;
        let mut y0 = zero;
        let mut s1 = zero;
        let mut y1 = zero;
        let mut s2 = zero;
        let mut y2 = zero;
        let mut s3 = zero;
        let mut y3 = zero;

        if active {
            let row = batch_idx * n_len + tok;
            base = row * d;
            inv_r = inv_rms[row];

            if comptime!(exact_d) || c0 < d {
                s0 = x_sum[base + c0];
                y0 = dy[base + c0];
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
            if comptime!(d_mode >= 1) {
                if comptime!(exact_d) || c1 < d {
                    s1 = x_sum[base + c1];
                    y1 = dy[base + c1];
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
            }
            if comptime!(d_mode >= 2) {
                if comptime!(exact_d) || c2 < d {
                    s2 = x_sum[base + c2];
                    y2 = dy[base + c2];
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
            }
            if comptime!(d_mode == 3) {
                if comptime!(exact_d) || c3 < d {
                    s3 = x_sum[base + c3];
                    y3 = dy[base + c3];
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
            }
        }

        if comptime!(need_dx) {
            // 4 independent 64-wide shared-memory binary tree sums (strictly uniform barriers).
            s_dot[tid] = dot;
            sync_cube();
            #[unroll]
            for shift in 0..5u32 {
                let stride = comptime!(32usize >> shift);
                if lane < stride {
                    s_dot[tid] = s_dot[tid] + s_dot[tid + stride];
                }
                sync_cube();
            }
            if lane == 0usize {
                s_dot[tid] = s_dot[tid] + s_dot[tid + 1usize];
            }
            sync_cube();
            let dot_sum = s_dot[group * 64usize];
            // Prevent next iteration from overwriting s_dot before all lanes read dot_sum.
            sync_cube();

            if active {
                let coeff = inv_r * inv_r * inv_d * dot_sum;
                if comptime!(exact_d) || c0 < d {
                    dx[base + c0] = inv_r * (eg0 * y0 - s0 * coeff);
                }
                if comptime!(d_mode >= 1) {
                    if comptime!(exact_d) || c1 < d {
                        dx[base + c1] = inv_r * (eg1 * y1 - s1 * coeff);
                    }
                }
                if comptime!(d_mode >= 2) {
                    if comptime!(exact_d) || c2 < d {
                        dx[base + c2] = inv_r * (eg2 * y2 - s2 * coeff);
                    }
                }
                if comptime!(d_mode == 3) {
                    if comptime!(exact_d) || c3 < d {
                        dx[base + c3] = inv_r * (eg3 * y3 - s3 * coeff);
                    }
                }
            }
        }

        tok_base += 4usize;
    }

    // Cross-group reduction of A[b, c] & fb[b, c] via SMEM (zero atomics).
    if comptime!(need_dg || need_dfilm) {
        let g_off = group * smem_stride;
        if comptime!(exact_d) || c0 < d {
            s_a[g_off + c0] = aa0;
            if comptime!(need_dfilm) {
                s_fb[g_off + c0] = fb0;
            }
        }
        if comptime!(d_mode >= 1) {
            if comptime!(exact_d) || c1 < d {
                s_a[g_off + c1] = aa1;
                if comptime!(need_dfilm) {
                    s_fb[g_off + c1] = fb1;
                }
            }
        }
        if comptime!(d_mode >= 2) {
            if comptime!(exact_d) || c2 < d {
                s_a[g_off + c2] = aa2;
                if comptime!(need_dfilm) {
                    s_fb[g_off + c2] = fb2;
                }
            }
        }
        if comptime!(d_mode == 3) {
            if comptime!(exact_d) || c3 < d {
                s_a[g_off + c3] = aa3;
                if comptime!(need_dfilm) {
                    s_fb[g_off + c3] = fb3;
                }
            }
        }

        sync_cube();

        if group == 0usize {
            let s1_off = smem_stride;
            let s2_off = 2usize * smem_stride;
            let s3_off = 3usize * smem_stride;
            let dg_base = batch_idx * d;

            if comptime!(exact_d) || c0 < d {
                let ta = s_a[c0] + s_a[s1_off + c0] + s_a[s2_off + c0] + s_a[s3_off + c0];
                if comptime!(need_dfilm) {
                    let tfb =
                        s_fb[c0] + s_fb[s1_off + c0] + s_fb[s2_off + c0] + s_fb[s3_off + c0];
                    d_film[film_base + c0] = gamma[c0] * ta;
                    d_film[film_base + d + c0] = tfb;
                }
                if comptime!(need_dg) {
                    let sc = if comptime!(has_film) {
                        one + film[film_base + c0]
                    } else {
                        one
                    };
                    d_gamma_partials[dg_base + c0] = sc * ta;
                }
            }
            if comptime!(d_mode >= 1) {
                if comptime!(exact_d) || c1 < d {
                    let ta = s_a[c1] + s_a[s1_off + c1] + s_a[s2_off + c1] + s_a[s3_off + c1];
                    if comptime!(need_dfilm) {
                        let tfb =
                            s_fb[c1] + s_fb[s1_off + c1] + s_fb[s2_off + c1] + s_fb[s3_off + c1];
                        d_film[film_base + c1] = gamma[c1] * ta;
                        d_film[film_base + d + c1] = tfb;
                    }
                    if comptime!(need_dg) {
                        let sc = if comptime!(has_film) {
                            one + film[film_base + c1]
                        } else {
                            one
                        };
                        d_gamma_partials[dg_base + c1] = sc * ta;
                    }
                }
            }
            if comptime!(d_mode >= 2) {
                if comptime!(exact_d) || c2 < d {
                    let ta = s_a[c2] + s_a[s1_off + c2] + s_a[s2_off + c2] + s_a[s3_off + c2];
                    if comptime!(need_dfilm) {
                        let tfb =
                            s_fb[c2] + s_fb[s1_off + c2] + s_fb[s2_off + c2] + s_fb[s3_off + c2];
                        d_film[film_base + c2] = gamma[c2] * ta;
                        d_film[film_base + d + c2] = tfb;
                    }
                    if comptime!(need_dg) {
                        let sc = if comptime!(has_film) {
                            one + film[film_base + c2]
                        } else {
                            one
                        };
                        d_gamma_partials[dg_base + c2] = sc * ta;
                    }
                }
            }
            if comptime!(d_mode == 3) {
                if comptime!(exact_d) || c3 < d {
                    let ta = s_a[c3] + s_a[s1_off + c3] + s_a[s2_off + c3] + s_a[s3_off + c3];
                    if comptime!(need_dfilm) {
                        let tfb =
                            s_fb[c3] + s_fb[s1_off + c3] + s_fb[s2_off + c3] + s_fb[s3_off + c3];
                        d_film[film_base + c3] = gamma[c3] * ta;
                        d_film[film_base + d + c3] = tfb;
                    }
                    if comptime!(need_dg) {
                        let sc = if comptime!(has_film) {
                            one + film[film_base + c3]
                        } else {
                            one
                        };
                        d_gamma_partials[dg_base + c3] = sc * ta;
                    }
                }
            }
        }
    }
}

/// Portable Stage-2 `d_gamma[col] = sum_{b=0..B-1} partials[b, col]`:
/// `CubeDim::new_1d(64)`, 1 WG per column `col`, 64-wide shared-memory binary tree sum.
#[cube(launch_unchecked)]
fn wgpu_rmsnorm_dgamma_stage2_kernel(
    partials: &Array<f32>,
    d_gamma: &mut Array<f32>,
    d: usize,
    b_len: usize,
) {
    let tid = UNIT_POS_X as usize;
    let col = CUBE_POS_X as usize;
    let mut acc = f32::new(0.0f32);
    let mut bi = tid;
    while bi < b_len {
        acc += partials[bi * d + col];
        bi += 64usize;
    }
    let total = block_sum_64_to_lane0(acc);
    if tid == 0usize {
        d_gamma[col] = total;
    }
}

#[derive(Debug)]
struct WgpuResRmsNormFilmFwdOp {
    x: TensorIr,
    res: Option<TensorIr>,
    gamma: TensorIr,
    film: Option<TensorIr>,
    x_sum: Option<TensorIr>,
    out: TensorIr,
    inv_rms: Option<TensorIr>,
    eps: f32,
}

impl Operation<WgpuRt> for WgpuResRmsNormFilmFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.x));
        let res = self
            .res
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerWgpu>(ir)));
        let gamma = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.gamma));
        let film = self
            .film
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerWgpu>(ir)));

        let shape = self.out.shape.clone();
        let b = shape[0];
        let n = shape[1];
        let d = shape[2];

        let x_sum_t = self.x_sum.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                x.client.clone(),
                x.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });
        let out = empty_device_contiguous_dtype(
            x.client.clone(),
            x.device.clone(),
            shape,
            DType::F32,
        );
        let inv_rms_t = self.inv_rms.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                x.client.clone(),
                x.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });

        let dummy = || {
            empty_device_contiguous_dtype(
                x.client.clone(),
                x.device.clone(),
                Shape::from([1]),
                DType::F32,
            )
        };

        if b > 0 && n > 0 && d > 0 {
            let has_res = res.is_some();
            let write_x_sum = x_sum_t.is_some();
            let has_film = film.is_some();
            let save_inv_rms = inv_rms_t.is_some();
            let (d_mode, exact_d) = wgpu_d_mode(d);

            // Read-only dummies may share read-only buffers; each unused &mut gets a distinct 1-elem buffer.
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
                .unwrap_or_else(|| dummy().into_array_arg());
            let inv_arg = inv_rms_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy().into_array_arg());

            let cube_dim = CubeDim::new_1d(64);
            let cube_count = CubeCount::Static(n as u32, b as u32, 1);
            unsafe {
                wgpu_res_rmsnorm_film_fwd_kernel::launch_unchecked(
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
                );
            }
        }

        if let (Some(ir), Some(t)) = (&self.x_sum, x_sum_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        handles.register_float_tensor::<InnerWgpu>(&self.out.id, out);
        if let (Some(ir), Some(t)) = (&self.inv_rms, inv_rms_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
    }
}

#[derive(Debug)]
struct WgpuRmsNormFilmBwdOp {
    x_sum: TensorIr,
    gamma: TensorIr,
    film: Option<TensorIr>,
    dy: TensorIr,
    inv_rms: TensorIr,
    dx: Option<TensorIr>,
    d_gamma: Option<TensorIr>,
    d_film: Option<TensorIr>,
}

impl Operation<WgpuRt> for WgpuRmsNormFilmBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let x_sum = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.x_sum));
        let gamma = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.gamma));
        let film = self
            .film
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerWgpu>(ir)));
        let dy = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.dy));
        let inv_rms = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.inv_rms));

        let shape = self.x_sum.shape.clone();
        let b = shape[0];
        let n = shape[1];
        let d = shape[2];

        let dx_t = self.dx.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                x_sum.client.clone(),
                x_sum.device.clone(),
                ir.shape.clone(),
                DType::F32,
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
                DType::F32,
            )
        });

        let dummy = || {
            empty_device_contiguous_dtype(
                x_sum.client.clone(),
                x_sum.device.clone(),
                Shape::from([1]),
                DType::F32,
            )
        };

        if b > 0 && n > 0 && d > 0 {
            let has_film = film.is_some();
            let need_dx = dx_t.is_some();
            let need_dg = dg_t.is_some();
            let need_dfilm = dfilm_t.is_some();
            let (d_mode, exact_d) = wgpu_d_mode(d);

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
                .unwrap_or_else(|| dummy().into_array_arg());
            let dfilm_arg = dfilm_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy().into_array_arg());
            let dg_part_arg = if let Some(ref p) = partials_t {
                p.clone().into_array_arg()
            } else if let Some(ref dg) = dg_t {
                dg.clone().into_array_arg()
            } else {
                dummy().into_array_arg()
            };

            let cube_dim = CubeDim::new_1d(256);
            let cube_count = CubeCount::Static(b as u32, 1, 1);
            unsafe {
                wgpu_rmsnorm_film_bwd_kernel::launch_unchecked(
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
                );
            }

            if let (Some(partials), Some(dg)) = (partials_t, &dg_t) {
                let cube_dim2 = CubeDim::new_1d(64);
                let cube_count2 = CubeCount::Static(d as u32, 1, 1);
                unsafe {
                    wgpu_rmsnorm_dgamma_stage2_kernel::launch_unchecked(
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
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_gamma, dg_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_film, dfilm_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn wgpu_res_rmsnorm_film_fwd(
    x: FusionTensor<WgpuRt>,
    res: Option<FusionTensor<WgpuRt>>,
    gamma: FusionTensor<WgpuRt>,
    film: Option<FusionTensor<WgpuRt>>,
    eps: f32,
    write_x_sum: bool,
    save_inv_rms: bool,
) -> (
    Option<FusionTensor<WgpuRt>>,
    FusionTensor<WgpuRt>,
    Option<FusionTensor<WgpuRt>>,
) {
    let client = x.client.clone();
    let shape = x.shape.clone();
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
    let res_ir = res.map(FusionTensor::into_ir);
    let g_ir = gamma.into_ir();
    let film_ir = film.map(FusionTensor::into_ir);

    let x_sum_ir = write_x_sum
        .then(|| TensorIr::uninit(client.create_empty_handle(), shape.clone(), DType::F32));
    let out_ir = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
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
        "v4_wgpu_res_rmsnorm_film_fwd",
        &inputs,
        &outputs,
    ));
    let op = WgpuResRmsNormFilmFwdOp {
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
fn wgpu_rmsnorm_film_bwd(
    x_sum: FusionTensor<WgpuRt>,
    gamma: FusionTensor<WgpuRt>,
    film: Option<FusionTensor<WgpuRt>>,
    dy: FusionTensor<WgpuRt>,
    inv_rms: FusionTensor<WgpuRt>,
    need_dx: bool,
    need_dg: bool,
    need_dfilm: bool,
) -> (
    Option<FusionTensor<WgpuRt>>,
    Option<FusionTensor<WgpuRt>>,
    Option<FusionTensor<WgpuRt>>,
) {
    let client = x_sum.client.clone();
    let x_shape = x_sum.shape.clone();
    let g_shape = gamma.shape.clone();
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
    let f_ir = film.map(FusionTensor::into_ir);
    let dy_ir = dy.into_ir();
    let inv_ir = inv_rms.into_ir();

    let dx_ir =
        need_dx.then(|| TensorIr::uninit(client.create_empty_handle(), x_shape, DType::F32));
    let dg_ir =
        need_dg.then(|| TensorIr::uninit(client.create_empty_handle(), g_shape, DType::F32));
    let df_ir = if need_dfilm {
        f_shape.map(|s| TensorIr::uninit(client.create_empty_handle(), s, DType::F32))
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
        "v4_wgpu_rmsnorm_film_bwd",
        &inputs,
        &outputs,
    ));
    let op = WgpuRmsNormFilmBwdOp {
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

#[derive(Debug)]
struct WgpuResAddBwd;

impl<BT: BoolElement> Backward<WgpuB<BT>, 2> for WgpuResAddBwd {
    type State = ();

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let d_sum = grads.consume::<WgpuB<BT>>(&ops.node);
        let [parent_x, parent_r] = ops.parents;
        match (parent_x, parent_r) {
            (Some(nx), Some(nr)) => {
                grads.register::<WgpuB<BT>>(nx.id, d_sum.clone());
                grads.register::<WgpuB<BT>>(nr.id, d_sum);
            }
            (Some(nx), None) => {
                grads.register::<WgpuB<BT>>(nx.id, d_sum);
            }
            (None, Some(nr)) => {
                grads.register::<WgpuB<BT>>(nr.id, d_sum);
            }
            (None, None) => {}
        }
    }
}

#[derive(Debug)]
struct WgpuRmsNormFilm2Bwd;

impl<BT: BoolElement> Backward<WgpuB<BT>, 2> for WgpuRmsNormFilm2Bwd {
    type State = (
        FusionTensor<WgpuRt>,
        FusionTensor<WgpuRt>,
        FusionTensor<WgpuRt>,
    );

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (x_sum, gamma, inv_rms) = ops.state;
        let dy = grads.consume::<WgpuB<BT>>(&ops.node);
        let [parent_x, parent_g] = ops.parents;
        let need_dx = parent_x.is_some();
        let need_dg = parent_g.is_some();
        if !need_dx && !need_dg {
            return;
        }
        let (dx, dg, _) =
            wgpu_rmsnorm_film_bwd(x_sum, gamma, None, dy, inv_rms, need_dx, need_dg, false);
        if let (Some(n), Some(g)) = (parent_x, dx) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_g, dg) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
    }
}

#[derive(Debug)]
struct WgpuRmsNormFilm3Bwd;

impl<BT: BoolElement> Backward<WgpuB<BT>, 3> for WgpuRmsNormFilm3Bwd {
    type State = (
        FusionTensor<WgpuRt>,
        FusionTensor<WgpuRt>,
        FusionTensor<WgpuRt>,
        FusionTensor<WgpuRt>,
    );

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (x_sum, gamma, film, inv_rms) = ops.state;
        let dy = grads.consume::<WgpuB<BT>>(&ops.node);
        let [parent_x, parent_g, parent_f] = ops.parents;
        let need_dx = parent_x.is_some();
        let need_dg = parent_g.is_some();
        let need_df = parent_f.is_some();
        if !need_dx && !need_dg && !need_df {
            return;
        }
        let (dx, dg, df) = wgpu_rmsnorm_film_bwd(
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
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_g, dg) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_f, df) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
    }
}

#[inline]
fn is_wgpu_backend<B: Backend>() -> bool {
    TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>()
        || TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>()
        || TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>()
        || TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>()
}

#[inline]
fn can_wgpu_rmsnorm<B: Backend>(b: usize, n: usize, d: usize) -> bool {
    rmsnorm_enabled()
        && is_wgpu_backend::<B>()
        && b > 0
        && n > 0
        && d > 0
        && d <= 256
        && b <= 65_535
        && n <= 65_535
}

fn dispatch_res_rmsnorm_film_ad<B: Backend, BT: BoolElement>(
    x: Tensor<B, 3>,
    res: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
    film: Option<Tensor<B, 2>>,
) -> (Tensor<B, 3>, Tensor<B, 3>) {
    let any_tracked = x.is_require_grad()
        || res.is_require_grad()
        || gamma.is_require_grad()
        || film.as_ref().is_some_and(|f| f.is_require_grad());
    let x_w: Tensor<AdWgpu<BT>, 3> = try_cast(x).ok().unwrap();
    let r_w: Tensor<AdWgpu<BT>, 3> = try_cast(res).ok().unwrap();
    let g_w: Tensor<AdWgpu<BT>, 1> = try_cast(gamma).ok().unwrap();
    let f_w: Option<Tensor<AdWgpu<BT>, 2>> = film.map(|f| try_cast(f).ok().unwrap());

    let x_ad = x_w.into_primitive().tensor();
    let r_ad = r_w.into_primitive().tensor();
    let g_ad = g_w.into_primitive().tensor();
    let f_ad = f_w.map(|f| f.into_primitive().tensor());

    let (x_sum_opt, y_prim, inv_opt) = wgpu_res_rmsnorm_film_fwd(
        x_ad.primitive,
        Some(r_ad.primitive),
        g_ad.primitive.clone(),
        f_ad.as_ref().map(|f| f.primitive.clone()),
        eps,
        true,
        any_tracked,
    );
    let x_sum_prim = x_sum_opt.unwrap();

    let x_sum_ad = match WgpuResAddBwd
        .prepare::<NoCheckpointing>([x_ad.node.clone(), r_ad.node.clone()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => prep.finish((), x_sum_prim.clone()),
        OpsKind::UnTracked(prep) => prep.finish(x_sum_prim.clone()),
    };

    let y_ad = if let Some(f_tensor) = f_ad {
        match WgpuRmsNormFilm3Bwd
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
        match WgpuRmsNormFilm2Bwd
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

    let xs_t = Tensor::<AdWgpu<BT>, 3>::from_primitive(TensorPrimitive::Float(x_sum_ad));
    let y_t = Tensor::<AdWgpu<BT>, 3>::from_primitive(TensorPrimitive::Float(y_ad));
    (try_cast(xs_t).ok().unwrap(), try_cast(y_t).ok().unwrap())
}

fn dispatch_res_rmsnorm_film_plain<B: Backend, BT: BoolElement>(
    x: Tensor<B, 3>,
    res: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
    film: Option<Tensor<B, 2>>,
) -> (Tensor<B, 3>, Tensor<B, 3>) {
    let x_w: Tensor<WgpuB<BT>, 3> = try_cast(x).ok().unwrap();
    let r_w: Tensor<WgpuB<BT>, 3> = try_cast(res).ok().unwrap();
    let g_w: Tensor<WgpuB<BT>, 1> = try_cast(gamma).ok().unwrap();
    let f_w: Option<Tensor<WgpuB<BT>, 2>> = film.map(|f| try_cast(f).ok().unwrap());

    let (x_sum_opt, y_prim, _) = wgpu_res_rmsnorm_film_fwd(
        x_w.into_primitive().tensor(),
        Some(r_w.into_primitive().tensor()),
        g_w.into_primitive().tensor(),
        f_w.map(|f| f.into_primitive().tensor()),
        eps,
        true,
        false,
    );
    let xs_t = Tensor::<WgpuB<BT>, 3>::from_primitive(TensorPrimitive::Float(x_sum_opt.unwrap()));
    let y_t = Tensor::<WgpuB<BT>, 3>::from_primitive(TensorPrimitive::Float(y_prim));
    (try_cast(xs_t).ok().unwrap(), try_cast(y_t).ok().unwrap())
}

/// Portable fused WGPU `x_sum = x + res; y = [FiLM](RMSNorm(x_sum, gamma, eps))` (F32).
/// Returns `(x_sum, y)` so Smolgen can read pre-`norm1` `h0 = x_sum[:, 0:1, :]`.
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_wgpu_fused_res_rmsnorm_film<B: Backend>(
    x: Tensor<B, 3>,
    res: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
    film: Option<Tensor<B, 2>>,
) -> Result<
    (Tensor<B, 3>, Tensor<B, 3>),
    (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 1>, Option<Tensor<B, 2>>),
> {
    let [b, n, d] = x.dims();
    let film_ok = film
        .as_ref()
        .is_none_or(|f| f.dims() == [b, 2 * d] && f.dtype() == DType::F32);
    let valid = can_wgpu_rmsnorm::<B>(b, n, d)
        && res.dims() == [b, n, d]
        && gamma.dims() == [d]
        && x.dtype() == DType::F32
        && res.dtype() == DType::F32
        && gamma.dtype() == DType::F32
        && film_ok;
    if !valid {
        return Err((x, res, gamma, film));
    }

    if TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>() {
        Ok(dispatch_res_rmsnorm_film_ad::<B, u32>(x, res, gamma, eps, film))
    } else if TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>() {
        Ok(dispatch_res_rmsnorm_film_ad::<B, u8>(x, res, gamma, eps, film))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_res_rmsnorm_film_plain::<B, u32>(x, res, gamma, eps, film))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_res_rmsnorm_film_plain::<B, u8>(x, res, gamma, eps, film))
    } else {
        Err((x, res, gamma, film))
    }
}

fn dispatch_rmsnorm_film_ad<B: Backend, BT: BoolElement>(
    x: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
    film: Option<Tensor<B, 2>>,
) -> Tensor<B, 3> {
    let any_tracked = x.is_require_grad()
        || gamma.is_require_grad()
        || film.as_ref().is_some_and(|f| f.is_require_grad());
    let x_w: Tensor<AdWgpu<BT>, 3> = try_cast(x).ok().unwrap();
    let g_w: Tensor<AdWgpu<BT>, 1> = try_cast(gamma).ok().unwrap();
    let f_w: Option<Tensor<AdWgpu<BT>, 2>> = film.map(|f| try_cast(f).ok().unwrap());

    let x_ad = x_w.into_primitive().tensor();
    let g_ad = g_w.into_primitive().tensor();
    let f_ad = f_w.map(|f| f.into_primitive().tensor());

    let (_, y_prim, inv_opt) = wgpu_res_rmsnorm_film_fwd(
        x_ad.primitive.clone(),
        None,
        g_ad.primitive.clone(),
        f_ad.as_ref().map(|f| f.primitive.clone()),
        eps,
        false,
        any_tracked,
    );

    let y_ad = if let Some(f_tensor) = f_ad {
        match WgpuRmsNormFilm3Bwd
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
        match WgpuRmsNormFilm2Bwd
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

    let y_t = Tensor::<AdWgpu<BT>, 3>::from_primitive(TensorPrimitive::Float(y_ad));
    try_cast(y_t).ok().unwrap()
}

fn dispatch_rmsnorm_film_plain<B: Backend, BT: BoolElement>(
    x: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
    film: Option<Tensor<B, 2>>,
) -> Tensor<B, 3> {
    let x_w: Tensor<WgpuB<BT>, 3> = try_cast(x).ok().unwrap();
    let g_w: Tensor<WgpuB<BT>, 1> = try_cast(gamma).ok().unwrap();
    let f_w: Option<Tensor<WgpuB<BT>, 2>> = film.map(|f| try_cast(f).ok().unwrap());

    let (_, y_prim, _) = wgpu_res_rmsnorm_film_fwd(
        x_w.into_primitive().tensor(),
        None,
        g_w.into_primitive().tensor(),
        f_w.map(|f| f.into_primitive().tensor()),
        eps,
        false,
        false,
    );
    let y_t = Tensor::<WgpuB<BT>, 3>::from_primitive(TensorPrimitive::Float(y_prim));
    try_cast(y_t).ok().unwrap()
}

/// Portable fused WGPU residual-less `y = [FiLM](RMSNorm(x, gamma, eps))` (F32).
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_wgpu_fused_rmsnorm_film<B: Backend>(
    x: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
    film: Option<Tensor<B, 2>>,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 1>, Option<Tensor<B, 2>>)> {
    let [b, n, d] = x.dims();
    let film_ok = film
        .as_ref()
        .is_none_or(|f| f.dims() == [b, 2 * d] && f.dtype() == DType::F32);
    let valid = can_wgpu_rmsnorm::<B>(b, n, d)
        && gamma.dims() == [d]
        && x.dtype() == DType::F32
        && gamma.dtype() == DType::F32
        && film_ok;
    if !valid {
        return Err((x, gamma, film));
    }

    if TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>() {
        Ok(dispatch_rmsnorm_film_ad::<B, u32>(x, gamma, eps, film))
    } else if TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>() {
        Ok(dispatch_rmsnorm_film_ad::<B, u8>(x, gamma, eps, film))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_rmsnorm_film_plain::<B, u32>(x, gamma, eps, film))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_rmsnorm_film_plain::<B, u8>(x, gamma, eps, film))
    } else {
        Err((x, gamma, film))
    }
}

/// Portable fused WGPU standalone `V4RmsNorm(x, gamma, eps)` (F32).
#[inline]
pub(crate) fn try_wgpu_fused_rmsnorm<B: Backend>(
    x: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 1>)> {
    match try_wgpu_fused_rmsnorm_film(x, gamma, eps, None) {
        Ok(out) => Ok(out),
        Err((x, gamma, _)) => Err((x, gamma)),
    }
}

fn dispatch_res_rmsnorm_only_ad<B: Backend, BT: BoolElement>(
    x: Tensor<B, 3>,
    res: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
) -> Tensor<B, 3> {
    let any_tracked = x.is_require_grad() || res.is_require_grad() || gamma.is_require_grad();
    let x_w: Tensor<AdWgpu<BT>, 3> = try_cast(x).ok().unwrap();
    let r_w: Tensor<AdWgpu<BT>, 3> = try_cast(res).ok().unwrap();
    let g_w: Tensor<AdWgpu<BT>, 1> = try_cast(gamma).ok().unwrap();

    let x_ad = x_w.into_primitive().tensor();
    let r_ad = r_w.into_primitive().tensor();
    let g_ad = g_w.into_primitive().tensor();

    let (x_sum_opt, y_prim, inv_opt) = wgpu_res_rmsnorm_film_fwd(
        x_ad.primitive,
        Some(r_ad.primitive),
        g_ad.primitive.clone(),
        None,
        eps,
        any_tracked,
        any_tracked,
    );

    let y_ad = if any_tracked {
        let x_sum_prim = x_sum_opt.unwrap();
        let x_sum_ad = match <WgpuResAddBwd as Backward<WgpuB<BT>, 2>>::prepare::<NoCheckpointing>(
            WgpuResAddBwd,
            [x_ad.node.clone(), r_ad.node.clone()],
        )
        .compute_bound()
        .stateful()
        {
            OpsKind::Tracked(prep) => prep.finish((), x_sum_prim.clone()),
            OpsKind::UnTracked(prep) => prep.finish(x_sum_prim.clone()),
        };
        match WgpuRmsNormFilm2Bwd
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
        match WgpuRmsNormFilm2Bwd
            .prepare::<NoCheckpointing>([x_ad.node.clone(), g_ad.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(_) => unreachable!("!any_tracked cannot produce Tracked ops"),
            OpsKind::UnTracked(prep) => prep.finish(y_prim),
        }
    };

    let y_t = Tensor::<AdWgpu<BT>, 3>::from_primitive(TensorPrimitive::Float(y_ad));
    try_cast(y_t).ok().unwrap()
}

fn dispatch_res_rmsnorm_only_plain<B: Backend, BT: BoolElement>(
    x: Tensor<B, 3>,
    res: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
) -> Tensor<B, 3> {
    let x_w: Tensor<WgpuB<BT>, 3> = try_cast(x).ok().unwrap();
    let r_w: Tensor<WgpuB<BT>, 3> = try_cast(res).ok().unwrap();
    let g_w: Tensor<WgpuB<BT>, 1> = try_cast(gamma).ok().unwrap();

    let (_, y_prim, _) = wgpu_res_rmsnorm_film_fwd(
        x_w.into_primitive().tensor(),
        Some(r_w.into_primitive().tensor()),
        g_w.into_primitive().tensor(),
        None,
        eps,
        false,
        false,
    );
    let y_t = Tensor::<WgpuB<BT>, 3>::from_primitive(TensorPrimitive::Float(y_prim));
    try_cast(y_t).ok().unwrap()
}

/// Portable fused WGPU `final_norm(x + res)` (F32): skips writing `x_sum` in inference.
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_wgpu_fused_res_rmsnorm_only<B: Backend>(
    x: Tensor<B, 3>,
    res: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    eps: f32,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 1>)> {
    let [b, n, d] = x.dims();
    let valid = can_wgpu_rmsnorm::<B>(b, n, d)
        && res.dims() == [b, n, d]
        && gamma.dims() == [d]
        && x.dtype() == DType::F32
        && res.dtype() == DType::F32
        && gamma.dtype() == DType::F32;
    if !valid {
        return Err((x, res, gamma));
    }

    if TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>() {
        Ok(dispatch_res_rmsnorm_only_ad::<B, u32>(x, res, gamma, eps))
    } else if TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>() {
        Ok(dispatch_res_rmsnorm_only_ad::<B, u8>(x, res, gamma, eps))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_res_rmsnorm_only_plain::<B, u32>(x, res, gamma, eps))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_res_rmsnorm_only_plain::<B, u8>(x, res, gamma, eps))
    } else {
        Err((x, res, gamma))
    }
}

// ============================================================================
// Isolated WGPU Wave 35A Fwd + Analytic Bwd + Central-FD Parity Tests
// ============================================================================

#[cfg(all(test, feature = "burn-ndarray"))]
mod tests {
    use super::*;
    use burn_core::tensor::activation::silu;
    use burn_core::tensor::TensorData;
    use burn_ndarray::{NdArray, NdArrayDevice};
    use burn_wgpu::{RuntimeOptions, WgpuDevice, graphics::AutoGraphicsApi, init_setup};
    use cortex_env::SplitMix64;

    type CpuB = Autodiff<NdArray<f32>, NoCheckpointing>;
    type WgpuAd = Autodiff<Wgpu<f32, i32, u32>, NoCheckpointing>;
    type VulkanAd = Autodiff<Wgpu<f32, i32, u8>, NoCheckpointing>;
    type WgpuPlain = Wgpu<f32, i32, u32>;
    type VulkanPlain = Wgpu<f32, i32, u8>;

    struct SwitchGuard;
    impl Drop for SwitchGuard {
        fn drop(&mut self) {
            set_switches(true, true);
        }
    }

    fn rand_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        (0..n).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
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

    fn init_wgpu_device() -> WgpuDevice {
        let dev = WgpuDevice::default();
        let setup = init_setup::<AutoGraphicsApi>(&dev, RuntimeOptions::default());
        let info = setup.adapter.get_info();
        eprintln!(
            "[Wave35A isolated] adapter=\"{}\" backend={:?} driver=\"{}\" driver_info=\"{}\"",
            info.name, info.backend, info.driver, info.driver_info
        );
        dev
    }

    fn rmsnorm_film_ref_cpu(
        x: Tensor<CpuB, 3>,
        res: Option<Tensor<CpuB, 3>>,
        gamma: Tensor<CpuB, 1>,
        film: Option<Tensor<CpuB, 2>>,
        eps: f32,
    ) -> (Tensor<CpuB, 3>, Tensor<CpuB, 3>) {
        let [b, _, d] = x.dims();
        let x_sum = match res {
            Some(r) => x + r,
            None => x,
        };
        let ms = (x_sum.clone() * x_sum.clone()).mean_dim(2);
        // Use exact IEEE `1.0 / sqrt(ms + eps)` instead of `.recip()` because Burn 0.21
        // `burn-ndarray` (`macerator`) lowers `.recip()` to 14-bit `rcp14` (~6e-5 rel err) for len >= 16.
        let inv_rms = ms.ones_like() / (ms + eps).sqrt();
        let mut h = x_sum.clone() * inv_rms * gamma.reshape([1, 1, d]);
        if let Some(fl) = film {
            let fg = fl.clone().slice([0..b, 0..d]).reshape([b, 1, d]);
            let fb = fl.slice([0..b, d..2 * d]).reshape([b, 1, d]);
            h = (fg + 1.0) * h + fb;
        }
        (x_sum, h)
    }

    #[test]
    #[ignore = "Wave 35A: Isolated WGPU Vulkan SPIR-V SwiGLU + [Res]+RMSNorm+[FiLM] fwd/bwd/FD parity; run with --ignored --nocapture --test-threads=1"]
    fn wgpu_wave35a_isolated_swiglu_and_rmsnorm_film_parity() {
        let _guard = SwitchGuard;
        set_switches(true, true);

        let wdev = init_wgpu_device();
        let cdev = NdArrayDevice::default();
        let eps = 1e-5f32;

        // -----------------------------------------------------------------
        // 1. Isolated SwiGLU parity (standard + odd shapes, zero input,
        //    partial grad tracking, Wgpu<u32> + Vulkan<u8> + plain inference, FD)
        // -----------------------------------------------------------------
        let mut max_swiglu_fwd = 0.0f32;
        let mut max_swiglu_dg = 0.0f32;
        let mut max_swiglu_du = 0.0f32;

        for (ci, &(b, n, d)) in [
            (1usize, 1, 1),
            (1, 1, 17),
            (2, 7, 33),
            (2, 16, 64),
            (3, 7, 96),
            (4, 16, 128),
            (2, 32, 192),
            (2, 16, 256),
            (4, 32, 512),
        ]
        .iter()
        .enumerate()
        {
            let len = b * n * d;
            for &all_zero in &[false, true] {
                let gv = if all_zero {
                    vec![0.0f32; len]
                } else {
                    rand_vec(len, 35_000 + ci as u64 * 17, 1.8)
                };
                let uv = if all_zero {
                    vec![0.0f32; len]
                } else {
                    rand_vec(len, 35_100 + ci as u64 * 17, 1.4)
                };
                let wv = rand_vec(len, 35_200 + ci as u64 * 17, 0.7);

                let gc = Tensor::<CpuB, 3>::from_data(TensorData::new(gv.clone(), [b, n, d]), &cdev)
                    .require_grad();
                let uc = Tensor::<CpuB, 3>::from_data(TensorData::new(uv.clone(), [b, n, d]), &cdev)
                    .require_grad();
                let wc = Tensor::<CpuB, 3>::from_data(TensorData::new(wv.clone(), [b, n, d]), &cdev);
                let yc = silu(gc.clone()) * uc.clone();
                let yc_v = yc.clone().inner().into_data().to_vec::<f32>().unwrap();
                let grads_c = (yc * wc).sum().backward();
                let dgc_v = gc.grad(&grads_c).unwrap().into_data().to_vec::<f32>().unwrap();
                let duc_v = uc.grad(&grads_c).unwrap().into_data().to_vec::<f32>().unwrap();

                let gw = Tensor::<WgpuAd, 3>::from_data(TensorData::new(gv.clone(), [b, n, d]), &wdev)
                    .require_grad();
                let uw = Tensor::<WgpuAd, 3>::from_data(TensorData::new(uv.clone(), [b, n, d]), &wdev)
                    .require_grad();
                let ww = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wv.clone(), [b, n, d]), &wdev);
                let yw = try_wgpu_fused_swiglu(gw.clone(), uw.clone())
                    .expect("WgpuAd swiglu must dispatch");
                let yw_v = yw.clone().inner().into_data().to_vec::<f32>().unwrap();
                let grads_w = (yw * ww).sum().backward();
                let dgw_v = gw.grad(&grads_w).unwrap().into_data().to_vec::<f32>().unwrap();
                let duw_v = uw.grad(&grads_w).unwrap().into_data().to_vec::<f32>().unwrap();

                max_swiglu_fwd = max_swiglu_fwd.max(max_abs_diff(&yc_v, &yw_v));
                max_swiglu_dg = max_swiglu_dg.max(max_abs_diff(&dgc_v, &dgw_v));
                max_swiglu_du = max_swiglu_du.max(max_abs_diff(&duc_v, &duw_v));

                // Plain Wgpu inference + Vulkan (u8 bool) autodiff & plain check on first 2 non-zero shapes
                if !all_zero && ci < 2 {
                    let gp = Tensor::<WgpuPlain, 3>::from_data(
                        TensorData::new(gv.clone(), [b, n, d]),
                        &wdev,
                    );
                    let up = Tensor::<WgpuPlain, 3>::from_data(
                        TensorData::new(uv.clone(), [b, n, d]),
                        &wdev,
                    );
                    let yp = try_wgpu_fused_swiglu(gp, up).expect("WgpuPlain swiglu");
                    assert!(max_abs_diff(&yc_v, &yp.into_data().to_vec::<f32>().unwrap()) < 1e-5);

                    let gvk = Tensor::<VulkanAd, 3>::from_data(
                        TensorData::new(gv.clone(), [b, n, d]),
                        &wdev,
                    )
                    .require_grad();
                    let uvk = Tensor::<VulkanAd, 3>::from_data(
                        TensorData::new(uv.clone(), [b, n, d]),
                        &wdev,
                    );
                    let wvk = Tensor::<VulkanAd, 3>::from_data(
                        TensorData::new(wv.clone(), [b, n, d]),
                        &wdev,
                    );
                    let yvk = try_wgpu_fused_swiglu(gvk.clone(), uvk)
                        .expect("VulkanAd swiglu gate-only");
                    let g_vk = (yvk * wvk).sum().backward();
                    let dgvk = gvk.grad(&g_vk).unwrap().into_data().to_vec::<f32>().unwrap();
                    assert!(max_abs_diff(&dgc_v, &dgvk) < 1e-5);

                    let gvk2 = Tensor::<VulkanPlain, 3>::from_data(
                        TensorData::new(gv, [b, n, d]),
                        &wdev,
                    );
                    let uvk2 = Tensor::<VulkanPlain, 3>::from_data(
                        TensorData::new(uv, [b, n, d]),
                        &wdev,
                    );
                    let yvk2 = try_wgpu_fused_swiglu(gvk2, uvk2).expect("VulkanPlain swiglu");
                    assert!(max_abs_diff(&yc_v, &yvk2.into_data().to_vec::<f32>().unwrap()) < 1e-5);
                }
            }
        }
        assert!(max_swiglu_fwd < 1e-5, "swiglu fwd err={max_swiglu_fwd:.2e}");
        assert!(max_swiglu_dg < 1e-5, "swiglu d_gate err={max_swiglu_dg:.2e}");
        assert!(max_swiglu_du < 1e-5, "swiglu d_up err={max_swiglu_du:.2e}");

        // -----------------------------------------------------------------
        // 2. Isolated [Res] + RMSNorm + [FiLM] parity across standard & odd D,
        //    N in {1, 7, 16, 32, 64}, with/without FiLM, with/without Res,
        //    all-zero inputs, Smolgen h0 upstream grad on x_sum, plain/Vulkan.
        // -----------------------------------------------------------------
        let mut max_norm_fwd = 0.0f32;
        let mut max_norm_xsum = 0.0f32;
        let mut max_norm_dx = 0.0f32;
        let mut max_norm_dres = 0.0f32;
        let mut max_norm_dg = 0.0f32;
        let mut max_norm_df = 0.0f32;

        let shape_grid: &[(usize, usize, usize)] = &[
            (1, 1, 32),
            (2, 7, 32),
            (3, 16, 33),
            (2, 7, 64),
            (2, 16, 65),
            (4, 16, 96),
            (3, 32, 128),
            (2, 7, 191),
            (4, 32, 192),
            (2, 64, 192),
            (2, 16, 256),
            (2, 64, 256),
        ];

        for (si, &(b, n, d)) in shape_grid.iter().enumerate() {
            let x_len = b * n * d;
            for &has_res in &[false, true] {
                for &has_film in &[false, true] {
                    let seed = 36_000 + (si as u64) * 100 + (has_res as u64) * 10 + (has_film as u64);
                    let all_zero = si == 0 && has_res && has_film;
                    let xv = if all_zero {
                        vec![0.0f32; x_len]
                    } else {
                        rand_vec(x_len, seed, 1.2)
                    };
                    let rv = if all_zero {
                        vec![0.0f32; x_len]
                    } else {
                        rand_vec(x_len, seed + 1, 0.9)
                    };
                    let gv = rand_vec(d, seed + 2, 0.6)
                        .into_iter()
                        .map(|v| v + 1.0)
                        .collect::<Vec<_>>();
                    let fv = rand_vec(b * 2 * d, seed + 3, 0.3);
                    let wy_v = rand_vec(x_len, seed + 4, 0.5);
                    let wxs_v = rand_vec(x_len, seed + 5, 0.4);

                    // CPU NdArray reference
                    let xc = Tensor::<CpuB, 3>::from_data(TensorData::new(xv.clone(), [b, n, d]), &cdev)
                        .require_grad();
                    let rc = has_res.then(|| {
                        Tensor::<CpuB, 3>::from_data(TensorData::new(rv.clone(), [b, n, d]), &cdev)
                            .require_grad()
                    });
                    let gc = Tensor::<CpuB, 1>::from_data(TensorData::new(gv.clone(), [d]), &cdev)
                        .require_grad();
                    let fc = has_film.then(|| {
                        Tensor::<CpuB, 2>::from_data(
                            TensorData::new(fv.clone(), [b, 2 * d]),
                            &cdev,
                        )
                        .require_grad()
                    });
                    let wyc = Tensor::<CpuB, 3>::from_data(TensorData::new(wy_v.clone(), [b, n, d]), &cdev);
                    let wxsc = Tensor::<CpuB, 3>::from_data(TensorData::new(wxs_v.clone(), [b, n, d]), &cdev);

                    let (xsc, yc) = rmsnorm_film_ref_cpu(
                        xc.clone(),
                        rc.clone(),
                        gc.clone(),
                        fc.clone(),
                        eps,
                    );
                    let yc_v = yc.clone().inner().into_data().to_vec::<f32>().unwrap();
                    let xsc_v = xsc.clone().inner().into_data().to_vec::<f32>().unwrap();
                    let loss_c = if has_res {
                        (yc * wyc + xsc * wxsc).sum()
                    } else {
                        (yc * wyc).sum()
                    };
                    let grads_c = loss_c.backward();
                    let dxc_v = xc.grad(&grads_c).unwrap().into_data().to_vec::<f32>().unwrap();
                    let drc_v = rc
                        .as_ref()
                        .map(|r| r.grad(&grads_c).unwrap().into_data().to_vec::<f32>().unwrap());
                    let dgc_v = gc.grad(&grads_c).unwrap().into_data().to_vec::<f32>().unwrap();
                    let dfc_v = fc
                        .as_ref()
                        .map(|f| f.grad(&grads_c).unwrap().into_data().to_vec::<f32>().unwrap());

                    // WGPU fused path
                    let xw = Tensor::<WgpuAd, 3>::from_data(TensorData::new(xv.clone(), [b, n, d]), &wdev)
                        .require_grad();
                    let rw = has_res.then(|| {
                        Tensor::<WgpuAd, 3>::from_data(TensorData::new(rv.clone(), [b, n, d]), &wdev)
                            .require_grad()
                    });
                    let gw = Tensor::<WgpuAd, 1>::from_data(TensorData::new(gv.clone(), [d]), &wdev)
                        .require_grad();
                    let fw = has_film.then(|| {
                        Tensor::<WgpuAd, 2>::from_data(
                            TensorData::new(fv.clone(), [b, 2 * d]),
                            &wdev,
                        )
                        .require_grad()
                    });
                    let wyw = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wy_v.clone(), [b, n, d]), &wdev);
                    let wxsw = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wxs_v.clone(), [b, n, d]), &wdev);

                    let (xsw_opt, yw) = if has_res {
                        let (xs, y) = try_wgpu_fused_res_rmsnorm_film(
                            xw.clone(),
                            rw.clone().unwrap(),
                            gw.clone(),
                            eps,
                            fw.clone(),
                        )
                        .expect("WgpuAd res_rmsnorm_film");
                        (Some(xs), y)
                    } else if has_film {
                        let y = try_wgpu_fused_rmsnorm_film(
                            xw.clone(),
                            gw.clone(),
                            eps,
                            fw.clone(),
                        )
                        .expect("WgpuAd rmsnorm_film");
                        (None, y)
                    } else {
                        let y = try_wgpu_fused_rmsnorm(xw.clone(), gw.clone(), eps)
                            .expect("WgpuAd rmsnorm");
                        (None, y)
                    };

                    let yw_v = yw.clone().inner().into_data().to_vec::<f32>().unwrap();
                    max_norm_fwd = max_norm_fwd.max(max_abs_diff(&yc_v, &yw_v));
                    let loss_w = if let Some(xsw) = xsw_opt {
                        let xsw_v = xsw.clone().inner().into_data().to_vec::<f32>().unwrap();
                        max_norm_xsum = max_norm_xsum.max(max_abs_diff(&xsc_v, &xsw_v));
                        (yw * wyw + xsw * wxsw).sum()
                    } else {
                        (yw * wyw).sum()
                    };
                    let grads_w = loss_w.backward();
                    let dxw_v = xw.grad(&grads_w).unwrap().into_data().to_vec::<f32>().unwrap();
                    max_norm_dx = max_norm_dx.max(max_abs_diff(&dxc_v, &dxw_v));
                    if let (Some(r), Some(drc)) = (&rw, &drc_v) {
                        let drw_v = r.grad(&grads_w).unwrap().into_data().to_vec::<f32>().unwrap();
                        max_norm_dres = max_norm_dres.max(max_abs_diff(drc, &drw_v));
                    }
                    let dgw_v = gw.grad(&grads_w).unwrap().into_data().to_vec::<f32>().unwrap();
                    max_norm_dg = max_norm_dg.max(max_abs_diff(&dgc_v, &dgw_v));
                    if let (Some(f), Some(dfc)) = (&fw, &dfc_v) {
                        let dfw_v = f.grad(&grads_w).unwrap().into_data().to_vec::<f32>().unwrap();
                        max_norm_df = max_norm_df.max(max_abs_diff(dfc, &dfw_v));
                    }

                    // Also test `try_wgpu_fused_res_rmsnorm_only` (tracked + untracked + plain) when has_res && !has_film
                    if has_res && !has_film && si < 4 {
                        let x2 = Tensor::<WgpuAd, 3>::from_data(TensorData::new(xv.clone(), [b, n, d]), &wdev)
                            .require_grad();
                        let r2 = Tensor::<WgpuAd, 3>::from_data(TensorData::new(rv.clone(), [b, n, d]), &wdev)
                            .require_grad();
                        let g2 = Tensor::<WgpuAd, 1>::from_data(TensorData::new(gv.clone(), [d]), &wdev)
                            .require_grad();
                        let y2 = try_wgpu_fused_res_rmsnorm_only(x2.clone(), r2.clone(), g2.clone(), eps)
                            .expect("res_rmsnorm_only tracked");
                        assert!(max_abs_diff(&yc_v, &y2.clone().inner().into_data().to_vec::<f32>().unwrap()) < 1e-5);
                        let wy2 = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wy_v.clone(), [b, n, d]), &wdev);
                        let g_res = (y2 * wy2).sum().backward();
                        // Compare against CPU res_only (without wxsc term)
                        let xc2 = Tensor::<CpuB, 3>::from_data(TensorData::new(xv.clone(), [b, n, d]), &cdev)
                            .require_grad();
                        let rc2 = Tensor::<CpuB, 3>::from_data(TensorData::new(rv.clone(), [b, n, d]), &cdev)
                            .require_grad();
                        let gc2 = Tensor::<CpuB, 1>::from_data(TensorData::new(gv.clone(), [d]), &cdev)
                            .require_grad();
                        let (_, yc2) = rmsnorm_film_ref_cpu(xc2.clone(), Some(rc2.clone()), gc2.clone(), None, eps);
                        let wyc2 = Tensor::<CpuB, 3>::from_data(TensorData::new(wy_v.clone(), [b, n, d]), &cdev);
                        let gc_res = (yc2 * wyc2).sum().backward();
                        assert!(
                            max_abs_diff(
                                &xc2.grad(&gc_res).unwrap().into_data().to_vec::<f32>().unwrap(),
                                &x2.grad(&g_res).unwrap().into_data().to_vec::<f32>().unwrap()
                            ) < 2e-5
                        );
                        assert!(
                            max_abs_diff(
                                &gc2.grad(&gc_res).unwrap().into_data().to_vec::<f32>().unwrap(),
                                &g2.grad(&g_res).unwrap().into_data().to_vec::<f32>().unwrap()
                            ) < 2e-5
                        );

                        // Untracked inference skip-x_sum path on plain Wgpu & Vulkan
                        let xp = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(xv.clone(), [b, n, d]), &wdev);
                        let rp = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(rv.clone(), [b, n, d]), &wdev);
                        let gp = Tensor::<WgpuPlain, 1>::from_data(TensorData::new(gv.clone(), [d]), &wdev);
                        let yp = try_wgpu_fused_res_rmsnorm_only(xp, rp, gp, eps).expect("plain res_only");
                        assert!(max_abs_diff(&yc_v, &yp.into_data().to_vec::<f32>().unwrap()) < 1e-5);

                        let xvk = Tensor::<VulkanPlain, 3>::from_data(TensorData::new(xv, [b, n, d]), &wdev);
                        let rvk = Tensor::<VulkanPlain, 3>::from_data(TensorData::new(rv, [b, n, d]), &wdev);
                        let gvk = Tensor::<VulkanPlain, 1>::from_data(TensorData::new(gv, [d]), &wdev);
                        let yvk = try_wgpu_fused_res_rmsnorm_only(xvk, rvk, gvk, eps).expect("vulkan res_only");
                        assert!(max_abs_diff(&yc_v, &yvk.into_data().to_vec::<f32>().unwrap()) < 1e-5);
                    }
                }
            }
        }

        // -----------------------------------------------------------------
        // 3. Central Finite-Difference gradient check on WGPU Res+RMSNorm+FiLM
        // -----------------------------------------------------------------
        let (fb, fn_, fd) = (2usize, 5usize, 65usize);
        let fx_v = rand_vec(fb * fn_ * fd, 37_001, 0.8);
        let fr_v = rand_vec(fb * fn_ * fd, 37_002, 0.7);
        let fg_v = rand_vec(fd, 37_003, 0.5).into_iter().map(|v| v + 1.0).collect::<Vec<_>>();
        let ffl_v = rand_vec(fb * 2 * fd, 37_004, 0.3);
        let fwy_v = rand_vec(fb * fn_ * fd, 37_005, 0.5);

        let eval_fd = |xv: &[f32], rv: &[f32], gv: &[f32], flv: &[f32]| -> f64 {
            let xt = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(xv.to_vec(), [fb, fn_, fd]), &wdev);
            let rt = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(rv.to_vec(), [fb, fn_, fd]), &wdev);
            let gt = Tensor::<WgpuPlain, 1>::from_data(TensorData::new(gv.to_vec(), [fd]), &wdev);
            let ft = Tensor::<WgpuPlain, 2>::from_data(TensorData::new(flv.to_vec(), [fb, 2 * fd]), &wdev);
            let (_, yt) = try_wgpu_fused_res_rmsnorm_film(xt, rt, gt, eps, Some(ft)).unwrap();
            let yv = yt.into_data().to_vec::<f32>().unwrap();
            yv.iter()
                .zip(fwy_v.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum()
        };

        let xt = Tensor::<WgpuAd, 3>::from_data(TensorData::new(fx_v.clone(), [fb, fn_, fd]), &wdev)
            .require_grad();
        let rt = Tensor::<WgpuAd, 3>::from_data(TensorData::new(fr_v.clone(), [fb, fn_, fd]), &wdev)
            .require_grad();
        let gt = Tensor::<WgpuAd, 1>::from_data(TensorData::new(fg_v.clone(), [fd]), &wdev)
            .require_grad();
        let ft = Tensor::<WgpuAd, 2>::from_data(TensorData::new(ffl_v.clone(), [fb, 2 * fd]), &wdev)
            .require_grad();
        let wyt = Tensor::<WgpuAd, 3>::from_data(TensorData::new(fwy_v.clone(), [fb, fn_, fd]), &wdev);
        let (_, yt) = try_wgpu_fused_res_rmsnorm_film(
            xt.clone(),
            rt.clone(),
            gt.clone(),
            eps,
            Some(ft.clone()),
        )
        .unwrap();
        let fd_grads = (yt * wyt).sum().backward();
        let ad_dx = xt.grad(&fd_grads).unwrap().into_data().to_vec::<f32>().unwrap();
        let ad_dg = gt.grad(&fd_grads).unwrap().into_data().to_vec::<f32>().unwrap();
        let ad_df = ft.grad(&fd_grads).unwrap().into_data().to_vec::<f32>().unwrap();

        let h_fd = 1e-3f32;
        let mut max_fd_err = 0.0f32;
        for &idx in &[0usize, 13, 64, 129, fx_v.len() - 1] {
            let mut xp = fx_v.clone();
            let mut xm = fx_v.clone();
            xp[idx] += h_fd;
            xm[idx] -= h_fd;
            let num = ((eval_fd(&xp, &fr_v, &fg_v, &ffl_v) - eval_fd(&xm, &fr_v, &fg_v, &ffl_v))
                / (2.0 * h_fd as f64)) as f32;
            max_fd_err = max_fd_err.max((num - ad_dx[idx]).abs());
        }
        for &idx in &[0usize, 31, 64] {
            let mut gp = fg_v.clone();
            let mut gm = fg_v.clone();
            gp[idx] += h_fd;
            gm[idx] -= h_fd;
            let num = ((eval_fd(&fx_v, &fr_v, &gp, &ffl_v) - eval_fd(&fx_v, &fr_v, &gm, &ffl_v))
                / (2.0 * h_fd as f64)) as f32;
            max_fd_err = max_fd_err.max((num - ad_dg[idx]).abs());
        }
        for &idx in &[0usize, 64, 65, ffl_v.len() - 1] {
            let mut fp = ffl_v.clone();
            let mut fm = ffl_v.clone();
            fp[idx] += h_fd;
            fm[idx] -= h_fd;
            let num = ((eval_fd(&fx_v, &fr_v, &fg_v, &fp) - eval_fd(&fx_v, &fr_v, &fg_v, &fm))
                / (2.0 * h_fd as f64)) as f32;
            max_fd_err = max_fd_err.max((num - ad_df[idx]).abs());
        }

        eprintln!(
            "[Wave35A isolated parity] swiglu(fwd={max_swiglu_fwd:.2e} dg={max_swiglu_dg:.2e} du={max_swiglu_du:.2e}) | norm_film(fwd={max_norm_fwd:.2e} xsum={max_norm_xsum:.2e} dx={max_norm_dx:.2e} dres={max_norm_dres:.2e} dg={max_norm_dg:.2e} df={max_norm_df:.2e}) | central_FD={max_fd_err:.2e}"
        );
        assert!(max_norm_fwd < 1e-5, "norm fwd err={max_norm_fwd:.2e}");
        assert!(max_norm_xsum < 1e-6, "norm xsum err={max_norm_xsum:.2e}");
        assert!(max_norm_dx < 5e-5, "norm dx err={max_norm_dx:.2e}");
        assert!(max_norm_dres < 5e-5, "norm dres err={max_norm_dres:.2e}");
        assert!(max_norm_dg < 5e-5, "norm dg err={max_norm_dg:.2e}");
        assert!(max_norm_df < 5e-5, "norm df err={max_norm_df:.2e}");
        assert!(max_fd_err < 5e-3, "central FD err={max_fd_err:.2e}");
    }
}
