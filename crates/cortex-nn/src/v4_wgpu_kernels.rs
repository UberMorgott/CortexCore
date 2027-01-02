//! Wave 35A + Wave 38A + Wave 39A: Portable cross-vendor CubeCL `#[cube]` kernels for `gpu-wgpu`
//! (`WgpuRuntime`: Vulkan SPIR-V + WGSL fallback) with asynchronous `burn-fusion` submission
//! and exact analytic `burn-autodiff` `Backward` passes.
//!
//! Covers:
//! - Fused `SwiGLU` (`silu(gate) * up`) fwd + bwd (`Vector<f32, 4/2/1>`).
//! - Fused `[ResidualAdd] + RMSNorm + [FiLM]` fwd + bwd (`D <= 256`, register-resident fwd,
//!   single-pass CTA-per-batch bwd with algebraic `A[b, c]` factorization, preserving Smolgen
//!   pre-`norm1` `h0 = x_sum[:, 0:1, :]`).
//! - Wave 38A (+ Wave 39A safety fixes): Portable FP32 `hd=32, N<=64` packed-QKV PairBias
//!   FlashAttention fwd + recomputed bwd (bit-aligned `dot * scale` order) + 2D-grid atomic-free
//!   `d_weff` reduction (tactical & generic PB, static broadcast & Smolgen).
//! - Wave 39A Part A1: Portable FP32 Policy Head (`try_wgpu_fused_gather_pair_add` deterministic
//!   atomic-free gather/add + `try_wgpu_fused_policy_cross_attn` rectangular `hd=32, A/N<=64`
//!   separate-QKV FlashAttention).
//! - Wave 39A Part A2: Portable FP32 `try_wgpu_fused_extract_row0` (in-place row-0 grad add)
//!   & `try_wgpu_fused_smolgen_blend` (1D SMEM tree reductions, FP32 gate math).
//!
//! **100% Wave-Agnostic Portability**: Uses ONLY 1D `SharedMemory` binary tree reductions with
//! strictly uniform `sync_cube()` barriers, ZERO `plane_sum` / `plane_shuffle` / fixed subgroup
//! width assumptions (safe on AMD RDNA Wave64, NVIDIA/Apple Wave32, Intel Xe16), and ZERO float
//! atomics.

use core::any::{Any, TypeId};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(test)]
use std::sync::atomic::{AtomicU32, AtomicUsize};

use burn_autodiff::Autodiff;
use burn_autodiff::checkpoint::base::Checkpointer;
use burn_autodiff::checkpoint::strategy::NoCheckpointing;
use burn_autodiff::grads::Gradients;
use burn_autodiff::ops::{Backward, Ops, OpsKind};
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Int as BurnInt, Tensor, TensorPrimitive};
use burn_cubecl::fusion::FusionCubeRuntime;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
use burn_cubecl::tensor::CubeTensor;
use burn_cubecl::{BoolElement, CubeBackend};
use burn_fusion::stream::{Operation, OperationStreams};
use burn_fusion::FusionTensor;
use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};
use burn_tensor::{DType, Shape};
use burn_wgpu::{Wgpu, WgpuDevice, WgpuRuntime};
use cubecl::prelude::*;

use crate::v4_config::PairBiasSpec;

type InnerWgpu = CubeBackend<WgpuRuntime, f32, i32, u8>;
type WgpuRt = FusionCubeRuntime<WgpuRuntime>;
type WgpuB<BT> = Wgpu<f32, i32, BT>;
type AdWgpu<BT> = Autodiff<Wgpu<f32, i32, BT>, NoCheckpointing>;
type AdWgpuFloat<BT> = burn_tensor::ops::FloatTensor<AdWgpu<BT>>;

static ENABLE_WGPU_SWIGLU: AtomicBool = AtomicBool::new(true);
static ENABLE_WGPU_RMSNORM: AtomicBool = AtomicBool::new(true);
static ENABLE_WGPU_FLASH_PAIR_ATTN: AtomicBool = AtomicBool::new(true);
static ENABLE_WGPU_GATHER_PAIR_ADD: AtomicBool = AtomicBool::new(true);
static ENABLE_WGPU_POLICY_XATTN: AtomicBool = AtomicBool::new(true);
static ENABLE_WGPU_ROW0_SMOLGEN: AtomicBool = AtomicBool::new(true);
static ENABLE_WGPU_MOE_SPARSE: AtomicBool = AtomicBool::new(true);
static WGPU_MOE_SPARSE_DISPATCH_COUNT: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
static W38A_MAX_BINDINGS_OVERRIDE: AtomicU32 = AtomicU32::new(0);
#[cfg(test)]
static W38A_MAX_SMEM_OVERRIDE: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static W39A_MAX_CNT_Y_OVERRIDE: AtomicU32 = AtomicU32::new(0);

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

/// Runtime toggle for Wave 38A portable WGPU fused PairBias FlashAttention.
#[inline]
pub(crate) fn set_flash_attn_switch(enabled: bool) {
    ENABLE_WGPU_FLASH_PAIR_ATTN.store(enabled, Ordering::Relaxed);
}

#[inline]
pub(crate) fn flash_attn_switch() -> bool {
    ENABLE_WGPU_FLASH_PAIR_ATTN.load(Ordering::Relaxed)
}

/// Runtime toggles for Wave 39A portable WGPU policy head (`gather`, `xattn`) and outside-trunk
/// (`extract_row0` + `smolgen_blend`) kernels.
#[inline]
pub(crate) fn set_policy_switches(gather: bool, xattn: bool, row0_smolgen: bool) {
    ENABLE_WGPU_GATHER_PAIR_ADD.store(gather, Ordering::Relaxed);
    ENABLE_WGPU_POLICY_XATTN.store(xattn, Ordering::Relaxed);
    ENABLE_WGPU_ROW0_SMOLGEN.store(row0_smolgen, Ordering::Relaxed);
}

#[inline]
pub(crate) fn policy_switches() -> (bool, bool, bool) {
    (
        ENABLE_WGPU_GATHER_PAIR_ADD.load(Ordering::Relaxed),
        ENABLE_WGPU_POLICY_XATTN.load(Ordering::Relaxed),
        ENABLE_WGPU_ROW0_SMOLGEN.load(Ordering::Relaxed),
    )
}

#[inline]
fn gather_pair_add_enabled() -> bool {
    ENABLE_WGPU_GATHER_PAIR_ADD.load(Ordering::Relaxed)
}

#[inline]
fn policy_xattn_enabled() -> bool {
    ENABLE_WGPU_POLICY_XATTN.load(Ordering::Relaxed)
}

#[inline]
fn row0_smolgen_enabled() -> bool {
    ENABLE_WGPU_ROW0_SMOLGEN.load(Ordering::Relaxed)
}

/// Runtime toggle for Wave 43A portable WGPU sparse grouped MoE routed experts.
#[inline]
pub(crate) fn set_moe_sparse_switch(enabled: bool) {
    ENABLE_WGPU_MOE_SPARSE.store(enabled, Ordering::Relaxed);
}

#[inline]
pub(crate) fn moe_sparse_switch() -> bool {
    ENABLE_WGPU_MOE_SPARSE.load(Ordering::Relaxed)
}

#[inline]
pub(crate) fn moe_sparse_dispatch_count() -> u64 {
    WGPU_MOE_SPARSE_DISPATCH_COUNT.load(Ordering::Relaxed)
}

#[cfg(all(test, feature = "burn-ndarray"))]
pub(crate) fn set_w38a_hw_overrides(max_bindings: u32, max_smem_bytes: usize) {
    W38A_MAX_BINDINGS_OVERRIDE.store(max_bindings, Ordering::Relaxed);
    W38A_MAX_SMEM_OVERRIDE.store(max_smem_bytes, Ordering::Relaxed);
}

#[cfg(all(test, feature = "burn-ndarray"))]
pub(crate) fn set_w39a_cnt_y_override(max_cnt_y: u32) {
    W39A_MAX_CNT_Y_OVERRIDE.store(max_cnt_y, Ordering::Relaxed);
}

#[inline]
fn take_owned_contiguous(t: CubeTensor<WgpuRuntime>) -> CubeTensor<WgpuRuntime> {
    if t.can_mut() && t.is_contiguous() {
        t
    } else {
        let c = into_contiguous(t);
        if c.can_mut() { c } else { c.copy() }
    }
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

#[inline]
fn is_wgpu_backend<B: Backend>() -> bool {
    TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>()
        || TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>()
        || TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>()
        || TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>()
}

#[inline]
fn is_wgpu_autodiff<B: Backend>() -> bool {
    TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>()
        || TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>()
}

// ============================================================================
// Wave 46E: Centralized ncnn-Inspired Vulkan/WGPU Device Capability Dispatch Guard
// ============================================================================

// Storage buffers + 1 CubeCL metadata/info binding per kernel family.
const W35A_SWIGLU_FWD_MIN_BINDINGS: u32 = 4;
const W35A_SWIGLU_BWD_MIN_BINDINGS: u32 = 6;
const W35A_RMSNORM_FWD_MIN_BINDINGS: u32 = 8;
const W35A_RMSNORM_BWD_MIN_BINDINGS: u32 = 9;
const W35A_RMSNORM_FWD_SMEM_BYTES: usize = 256;

const W38A_FWD_SMEM_BK16: usize = 7_680;
const W38A_FWD_SMEM_BK32: usize = 12_800;
const W38A_FWD_SMEM_BK64: usize = 23_040;
const W38A_BWD_SMEM_BYTES: usize = 14_080;
const W38A_FWD_MIN_BINDINGS: u32 = 7;
const W38A_BWD_MIN_BINDINGS: u32 = 10;

const W39A_GATHER_MIN_BINDINGS: u32 = 7;
const W39A_GATHER_BWD_SMEM_BYTES: usize = 512;

const W39A_XATTN_FWD_SMEM_BK16: usize = 7_424;
const W39A_XATTN_FWD_SMEM_BK32: usize = 12_544;
const W39A_XATTN_FWD_SMEM_BK64: usize = 22_784;
const W39A_XATTN_BWD_SMEM_BYTES: usize = 12_800;
const W39A_XATTN_FWD_MIN_BINDINGS: u32 = 7;
const W39A_XATTN_BWD_MIN_BINDINGS: u32 = 11;

const W39A_EXTRACT_ROW0_MIN_BINDINGS: u32 = 4;

const W39A_SMOLGEN_FWD_MIN_BINDINGS: u32 = 5;
const W39A_SMOLGEN_BWD_MIN_BINDINGS: u32 = 6;
const W39A_SMOLGEN_BWD_SMEM_BYTES: usize = 2_048;

const W43A_SCAN_THREADS: usize = 64;
const W43A_SCAN_ITERS: usize = 16;
const W43A_SCAN_CHUNK: usize = W43A_SCAN_THREADS * W43A_SCAN_ITERS; // 1024 tokens / WG
const W43A_BM: usize = 64;
const W43A_BN: usize = 64;
const W43A_BK: usize = 16;
const W43A_SA_STRIDE: usize = 66; // 66 % 32 == 2 -> zero bank conflicts on transposed 4-wide write
const W43A_GU_SMEM_BYTES: usize =
    (W43A_BK * W43A_SA_STRIDE + 2 * W43A_BK * W43A_BN + 2 * W43A_BM) * 4;
const W43A_BWD_DW_SMEM_BYTES: usize = (W43A_BK * W43A_BM + W43A_BK * W43A_BN) * 4;
const W43A_MIN_BINDINGS: u32 = 8; // max 7 storage buffers (with save_gu) + 1 CubeCL metadata binding

/// Pure, testable snapshot of WGPU/Vulkan compute device capabilities populated from CubeCL's
/// `ComputeClient::properties()` (`hardware`, `memory`, `features`).
///
/// Every custom fused kernel entry point in `v4_wgpu_kernels` validates workgroup geometry,
/// shared memory, grid dimensions, binding count, F32 storage support, and buffer byte sizes
/// against `WgpuKernelCaps` before dispatching; any violation cleanly falls back to portable
/// Burn/CubeCL stock ops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WgpuKernelCaps {
    pub(crate) max_bindings: u32,
    pub(crate) max_compute_invocations_per_workgroup: u32,
    pub(crate) max_compute_workgroup_size_x: u32,
    pub(crate) max_compute_workgroup_size_y: u32,
    pub(crate) max_compute_workgroup_size_z: u32,
    pub(crate) max_compute_workgroups_per_dimension: u32,
    pub(crate) max_compute_workgroup_storage_size: usize,
    pub(crate) max_storage_buffer_binding_size: u64,
    pub(crate) max_buffer_size: u64,
    pub(crate) supports_f32_storage: bool,
}

impl WgpuKernelCaps {
    #[inline]
    pub(crate) fn from_device(device: &WgpuDevice) -> Self {
        let client = WgpuRuntime::client(device);
        let props = client.properties();
        let hw = &props.hardware;

        #[cfg(test)]
        let max_bindings = {
            let ov = W38A_MAX_BINDINGS_OVERRIDE.load(Ordering::Relaxed);
            if ov > 0 { ov } else { hw.max_bindings }
        };
        #[cfg(not(test))]
        let max_bindings = hw.max_bindings;

        #[cfg(test)]
        let max_smem = {
            let ov = W38A_MAX_SMEM_OVERRIDE.load(Ordering::Relaxed);
            if ov > 0 {
                ov
            } else {
                hw.max_shared_memory_size
            }
        };
        #[cfg(not(test))]
        let max_smem = hw.max_shared_memory_size;

        #[cfg(test)]
        let max_cnt_y = {
            let ov = W39A_MAX_CNT_Y_OVERRIDE.load(Ordering::Relaxed);
            if ov > 0 { ov } else { hw.max_cube_count.1 }
        };
        #[cfg(not(test))]
        let max_cnt_y = hw.max_cube_count.1;

        let max_grid = hw.max_cube_count.0.min(max_cnt_y).min(hw.max_cube_count.2);
        // CubeCL 0.10 exposes `MemoryDeviceProperties::max_page_size` (derived from WebGPU
        // `max_storage_buffer_binding_size` or Vulkan device-local heap cap).
        let max_page_bytes = props.memory.max_page_size;
        let supports_f32_storage = props
            .type_usage(cubecl::ir::StorageType::Scalar(
                cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32),
            ))
            .contains(cubecl::features::TypeUsage::Buffer);

        Self {
            max_bindings,
            max_compute_invocations_per_workgroup: hw.max_units_per_cube,
            max_compute_workgroup_size_x: hw.max_cube_dim.0,
            max_compute_workgroup_size_y: hw.max_cube_dim.1,
            max_compute_workgroup_size_z: hw.max_cube_dim.2,
            max_compute_workgroups_per_dimension: max_grid,
            max_compute_workgroup_storage_size: max_smem,
            max_storage_buffer_binding_size: max_page_bytes,
            max_buffer_size: max_page_bytes,
            supports_f32_storage,
        }
    }

    #[inline]
    pub(crate) const fn effective_storage_limit(&self) -> u64 {
        if self.max_storage_buffer_binding_size < self.max_buffer_size {
            self.max_storage_buffer_binding_size
        } else {
            self.max_buffer_size
        }
    }

    #[inline]
    pub(crate) fn checked_bytes_4(dims: &[usize]) -> Option<u64> {
        let mut elems: u64 = 1;
        for &d in dims {
            elems = elems.checked_mul(u64::try_from(d).ok()?)?;
        }
        elems.checked_mul(4)
    }

    #[inline]
    pub(crate) fn buffer_bytes_ok(&self, bytes: u64) -> bool {
        bytes <= self.effective_storage_limit()
    }

    #[inline]
    pub(crate) fn tensor_bytes_4_ok(&self, dims: &[usize]) -> bool {
        Self::checked_bytes_4(dims).is_some_and(|bytes| self.buffer_bytes_ok(bytes))
    }

    #[inline]
    pub(crate) fn launch_ok(
        &self,
        cube_dim: (u32, u32, u32),
        grid: (usize, usize, usize),
        smem_bytes: usize,
        req_bindings: u32,
    ) -> bool {
        if !self.supports_f32_storage || self.max_bindings < req_bindings {
            return false;
        }
        if cube_dim.0 == 0
            || cube_dim.1 == 0
            || cube_dim.2 == 0
            || cube_dim.0 > self.max_compute_workgroup_size_x
            || cube_dim.1 > self.max_compute_workgroup_size_y
            || cube_dim.2 > self.max_compute_workgroup_size_z
        {
            return false;
        }
        let Some(invocations) = cube_dim
            .0
            .checked_mul(cube_dim.1)
            .and_then(|xy| xy.checked_mul(cube_dim.2))
        else {
            return false;
        };
        if invocations > self.max_compute_invocations_per_workgroup
            || smem_bytes > self.max_compute_workgroup_storage_size
        {
            return false;
        }
        let max_grid = self.max_compute_workgroups_per_dimension as usize;
        grid.0 > 0
            && grid.1 > 0
            && grid.2 > 0
            && grid.0 <= max_grid
            && grid.1 <= max_grid
            && grid.2 <= max_grid
    }

    /// Exact worst-case shared memory bytes allocated by `wgpu_rmsnorm_film_bwd_kernel`.
    #[inline]
    pub(crate) fn rmsnorm_bwd_smem_bytes(d: usize, has_film: bool) -> usize {
        let smem_stride = match wgpu_d_mode(d).0 {
            0 => 64usize,
            1 => 128usize,
            2 => 192usize,
            _ => 256usize,
        };
        let s_dot = 256usize;
        let s_a = 4usize * smem_stride;
        let s_fb = if has_film { 4usize * smem_stride } else { 1usize };
        (s_dot + s_a + s_fb) * 4
    }

    #[inline]
    pub(crate) fn can_swiglu(&self, dims: [usize; 3], is_ad: bool) -> bool {
        let Some(len_bytes) = Self::checked_bytes_4(&dims) else {
            return false;
        };
        if len_bytes == 0 || !self.buffer_bytes_ok(len_bytes) {
            return false;
        }
        let Ok(len) = usize::try_from(len_bytes / 4) else {
            return false;
        };
        let vec_size = pick_vec_size(len) as usize;
        let len_vec = len / vec_size;
        let grid_x = len_vec.div_ceil(256).min(65_535);
        let req_bindings = if is_ad {
            W35A_SWIGLU_BWD_MIN_BINDINGS
        } else {
            W35A_SWIGLU_FWD_MIN_BINDINGS
        };
        self.launch_ok((256, 1, 1), (grid_x, 1, 1), 0, req_bindings)
    }

    #[inline]
    pub(crate) fn can_rmsnorm(
        &self,
        b: usize,
        n: usize,
        d: usize,
        has_film: bool,
        is_ad: bool,
    ) -> bool {
        if b == 0 || n == 0 || d == 0 || d > 256 {
            return false;
        }
        if !self.tensor_bytes_4_ok(&[b, n, d])
            || !self.tensor_bytes_4_ok(&[d])
            || (has_film && !self.tensor_bytes_4_ok(&[b, 2, d]))
        {
            return false;
        }
        if !self.launch_ok(
            (64, 1, 1),
            (n, b, 1),
            W35A_RMSNORM_FWD_SMEM_BYTES,
            W35A_RMSNORM_FWD_MIN_BINDINGS,
        ) {
            return false;
        }
        if is_ad {
            let bwd_smem = Self::rmsnorm_bwd_smem_bytes(d, has_film);
            if !self.tensor_bytes_4_ok(&[b, n])
                || !self.tensor_bytes_4_ok(&[b, d])
                || !self.launch_ok((256, 1, 1), (b, 1, 1), bwd_smem, W35A_RMSNORM_BWD_MIN_BINDINGS)
            {
                return false;
            }
            if b > 1 && !self.launch_ok((64, 1, 1), (d, 1, 1), W35A_RMSNORM_FWD_SMEM_BYTES, 3) {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(crate) fn can_flash_pair_bias(
        &self,
        batch: usize,
        n: usize,
        n_heads: usize,
        head_dim: usize,
        pair_buckets: usize,
        is_ad: bool,
    ) -> bool {
        if head_dim != 32
            || !(1..=64).contains(&n)
            || !(1..=64).contains(&pair_buckets)
            || batch == 0
            || n_heads == 0
            || n_heads.checked_mul(pair_buckets).is_none()
            || batch.checked_mul(n_heads).is_none()
        {
            return false;
        }
        // Check all forward/backward storage bindings (`qkv` is largest at `[B, N, 3*H*32]`).
        if !self.tensor_bytes_4_ok(&[batch, n, 3, n_heads, 32])
            || !self.tensor_bytes_4_ok(&[batch, n, n])
            || !self.tensor_bytes_4_ok(&[batch, n_heads, pair_buckets])
            || !self.tensor_bytes_4_ok(&[batch, n])
        {
            return false;
        }
        let fwd_smem = if n <= 16 {
            W38A_FWD_SMEM_BK16
        } else {
            W38A_FWD_SMEM_BK32
        };
        if !self.launch_ok((256, 1, 1), (n_heads, batch, 1), fwd_smem, W38A_FWD_MIN_BINDINGS) {
            return false;
        }
        if is_ad
            && (!self.tensor_bytes_4_ok(&[batch, n_heads, n, 2])
                || !self.launch_ok(
                    (256, 1, 1),
                    (n_heads, batch, 1),
                    W38A_BWD_SMEM_BYTES,
                    W38A_BWD_MIN_BINDINGS,
                )
                || !self.launch_ok((64, 1, 1), (n_heads, pair_buckets, 1), 256, 3))
        {
            return false;
        }
        true
    }

    #[inline]
    pub(crate) fn can_gather_pair_add(
        &self,
        b: usize,
        a: usize,
        n: usize,
        d: usize,
        is_ad: bool,
    ) -> bool {
        if b == 0
            || a == 0
            || n == 0
            || d == 0
            || n > (i32::MAX as usize)
            || a > (u32::MAX as usize)
            || d > (u32::MAX as usize)
        {
            return false;
        }
        if !self.tensor_bytes_4_ok(&[b, a, d])
            || !self.tensor_bytes_4_ok(&[b, n, d])
            || !self.tensor_bytes_4_ok(&[b, a])
        {
            return false;
        }
        if !self.launch_ok((256, 1, 1), (a.div_ceil(8), b, 1), 0, W39A_GATHER_MIN_BINDINGS) {
            return false;
        }
        if is_ad
            && !self.launch_ok(
                (256, 1, 1),
                (d.div_ceil(32), n.div_ceil(8), b),
                W39A_GATHER_BWD_SMEM_BYTES,
                6,
            )
        {
            return false;
        }
        true
    }

    #[inline]
    pub(crate) fn can_policy_cross_attn(
        &self,
        batch: usize,
        a: usize,
        n: usize,
        n_heads: usize,
        head_dim: usize,
        is_ad: bool,
    ) -> bool {
        if head_dim != 32
            || !(1..=64).contains(&a)
            || !(1..=64).contains(&n)
            || batch == 0
            || n_heads == 0
            || batch.checked_mul(n_heads).is_none()
        {
            return false;
        }
        if !self.tensor_bytes_4_ok(&[batch, a, n_heads, 32])
            || !self.tensor_bytes_4_ok(&[batch, n, n_heads, 32])
            || !self.tensor_bytes_4_ok(&[batch, n])
        {
            return false;
        }
        let fwd_smem = if n <= 16 {
            W39A_XATTN_FWD_SMEM_BK16
        } else {
            W39A_XATTN_FWD_SMEM_BK32
        };
        if !self.launch_ok(
            (256, 1, 1),
            (n_heads, batch, 1),
            fwd_smem,
            W39A_XATTN_FWD_MIN_BINDINGS,
        ) {
            return false;
        }
        if is_ad
            && (!self.tensor_bytes_4_ok(&[batch, n_heads, a, 2])
                || !self.launch_ok(
                    (256, 1, 1),
                    (n_heads, batch, 1),
                    W39A_XATTN_BWD_SMEM_BYTES,
                    W39A_XATTN_BWD_MIN_BINDINGS,
                ))
        {
            return false;
        }
        true
    }

    #[inline]
    pub(crate) fn can_extract_row0(
        &self,
        b: usize,
        n: usize,
        d: usize,
        is_ad: bool,
    ) -> bool {
        if b == 0
            || n == 0
            || d == 0
            || b > (u32::MAX as usize)
            || n > (u32::MAX as usize)
        {
            return false;
        }
        let d_vec = d / (pick_vec_size(d) as usize);
        if d_vec > (u32::MAX as usize)
            || !self.tensor_bytes_4_ok(&[b, n, d])
            || !self.tensor_bytes_4_ok(&[b, d])
        {
            return false;
        }
        if !self.launch_ok(
            (256, 1, 1),
            (d_vec.div_ceil(32), b.div_ceil(8), 1),
            0,
            W39A_EXTRACT_ROW0_MIN_BINDINGS,
        ) {
            return false;
        }
        if is_ad
            && !self.launch_ok(
                (256, 1, 1),
                (d_vec.div_ceil(32), n.div_ceil(8), b),
                0,
                3,
            )
        {
            return false;
        }
        true
    }

    #[inline]
    pub(crate) fn can_smolgen_blend(
        &self,
        b: usize,
        nh: usize,
        pb: usize,
        is_ad: bool,
    ) -> bool {
        if b == 0
            || nh == 0
            || pb == 0
            || b > (u32::MAX as usize)
            || nh > (u32::MAX as usize)
            || pb > (u32::MAX as usize)
        {
            return false;
        }
        if !self.tensor_bytes_4_ok(&[b, nh, pb])
            || !self.tensor_bytes_4_ok(&[b, 2, nh])
            || !self.tensor_bytes_4_ok(&[nh, pb])
        {
            return false;
        }
        if !self.launch_ok(
            (256, 1, 1),
            (nh, b.div_ceil(8), 1),
            0,
            W39A_SMOLGEN_FWD_MIN_BINDINGS,
        ) {
            return false;
        }
        if is_ad
            && (!self.launch_ok(
                (256, 1, 1),
                (nh, b.div_ceil(8), 1),
                W39A_SMOLGEN_BWD_SMEM_BYTES,
                W39A_SMOLGEN_BWD_MIN_BINDINGS,
            ) || !self.launch_ok((256, 1, 1), (pb, nh, 1), W39A_SMOLGEN_BWD_SMEM_BYTES, 5))
        {
            return false;
        }
        true
    }

    /// Computes the maximum safe token chunk size for portable WGPU sparse MoE given this
    /// device's capability limits and an optional caller storage cap (`0` = use device cap).
    /// Returns `0` when hardware limits or static weights cannot fit even a single token.
    #[inline]
    fn cubek_padded_dim(n: usize) -> Option<usize> {
        if n > 0 && (n & 1) == 0 && !n.is_multiple_of(128) {
            n.checked_next_multiple_of(128)
        } else {
            Some(n)
        }
    }

    /// Returns `(max_t_non_shared, max_t_shared_raw)` when static weight & workgroup checks pass.
    #[allow(clippy::too_many_arguments)]
    fn moe_sparse_token_limits(
        &self,
        d: usize,
        k: usize,
        top_k: usize,
        e_ff: usize,
        s_ff: usize,
        is_ad: bool,
        caller_limit_bytes: u64,
    ) -> Option<(usize, usize)> {
        if d == 0
            || e_ff == 0
            || s_ff == 0
            || !d.is_multiple_of(4)
            || !e_ff.is_multiple_of(4)
            || k == 0
            || k > 64
            || top_k == 0
            || top_k > k
        {
            return None;
        }
        let two_e_ff = e_ff.checked_mul(2)?;
        let two_s_ff = s_ff.checked_mul(2)?;
        let d_pad128 = Self::cubek_padded_dim(d)?;
        let s_ff_pad128 = Self::cubek_padded_dim(s_ff)?;

        let n_tiles_max = two_e_ff.div_ceil(W43A_BN).max(d.div_ceil(W43A_BN));
        // Validate every distinct workgroup shape used across the sparse MoE pipeline:
        // 1D 256 (extract/scatter/reduce), 2D 16x16 (grouped GEMMs + 12.9 KiB SMEM), 2D 64x4 (unpermute).
        if !self.launch_ok((256, 1, 1), (1, 1, 1), 0, W43A_MIN_BINDINGS)
            || !self.launch_ok(
                (16, 16, 1),
                (1, n_tiles_max, 1),
                W43A_GU_SMEM_BYTES,
                W43A_MIN_BINDINGS,
            )
            || !self.launch_ok((64, 4, 1), (1, 1, 1), 0, 5)
        {
            return None;
        }
        if is_ad {
            let dw_gu_tiles = d
                .div_ceil(W43A_BM)
                .checked_mul(two_e_ff.div_ceil(W43A_BN))?;
            let dw_dn_tiles = e_ff.div_ceil(W43A_BM).checked_mul(d.div_ceil(W43A_BN))?;
            if !self.launch_ok(
                (16, 16, 1),
                (dw_gu_tiles.max(dw_dn_tiles), k, 1),
                W43A_BWD_DW_SMEM_BYTES,
                6,
            ) {
                return None;
            }
        }

        let dev_limit = self.effective_storage_limit();
        if dev_limit == 0 {
            return None;
        }
        let limit_bytes = if caller_limit_bytes > 0 {
            caller_limit_bytes.min(dev_limit)
        } else {
            dev_limit
        };

        // Static weight & fixed buffer storage checks (overflow-safe `u64`).
        let w_gu_bytes = Self::checked_bytes_4(&[k, d, two_e_ff])?;
        let w_dn_bytes = Self::checked_bytes_4(&[k, e_ff, d])?;
        let w_s_raw = Self::checked_bytes_4(&[d, two_s_ff])?;
        let w_s_padded = Self::checked_bytes_4(&[d_pad128, s_ff_pad128])?;
        if w_gu_bytes > limit_bytes
            || w_dn_bytes > limit_bytes
            || w_s_raw.max(w_s_padded) > limit_bytes
        {
            return None;
        }

        // Largest per-token dynamic buffer (`gu_perm`/`dgu_perm`, `h_perm`/`y_perm`, `weights`, shared).
        let per_slot_cols = if is_ad { two_e_ff.max(d) } else { e_ff.max(d) };
        let sparse_row_bytes = Self::checked_bytes_4(&[top_k, per_slot_cols])?;
        let weights_row_bytes = Self::checked_bytes_4(&[k])?;
        let shared_row_bytes = Self::checked_bytes_4(&[s_ff_pad128.max(d_pad128)])?;
        let dyn_sparse_row = sparse_row_bytes.max(weights_row_bytes);
        if dyn_sparse_row == 0 || shared_row_bytes == 0 {
            return None;
        }

        let max_t_sparse = (limit_bytes / dyn_sparse_row).min(usize::MAX as u64) as usize;
        let max_t_shared_raw = (limit_bytes / shared_row_bytes).min(usize::MAX as u64) as usize;

        // Grid-X caps for `max_tiles`, `num_blocks`, and `unperm_grid_x`.
        let max_grid = self.max_compute_workgroups_per_dimension as usize;
        let max_tiles_cap = max_grid.min(65_535);
        let max_t_grid = max_tiles_cap
            .saturating_mul(W43A_BM)
            .saturating_sub(k * (W43A_BM - 1))
            / top_k;
        let max_t_scan = max_grid.saturating_mul(W43A_SCAN_CHUNK);
        let max_t_unperm = if max_grid < 65_535 {
            max_grid.saturating_mul(4)
        } else {
            usize::MAX
        };

        // `tile_table` (`(1 + max_tiles * 3) * 4`) and `block_counts` (`num_blocks * k * 4`) limits.
        let max_t_tt = if limit_bytes >= 16 {
            let max_tt_tiles =
                (((limit_bytes / 4).saturating_sub(1)) / 3).min(usize::MAX as u64) as usize;
            max_tt_tiles
                .saturating_mul(W43A_BM)
                .saturating_sub(k * (W43A_BM - 1))
                / top_k
        } else {
            0
        };
        let max_t_blocks = ((limit_bytes / weights_row_bytes).min(usize::MAX as u64) as usize)
            .saturating_mul(W43A_SCAN_CHUNK);

        let max_t_non_shared = max_t_sparse
            .min(max_t_grid)
            .min(max_t_scan)
            .min(max_t_unperm)
            .min(max_t_tt)
            .min(max_t_blocks);
        Some((max_t_non_shared, max_t_shared_raw))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_sparse_max_chunk_tokens(
        &self,
        d: usize,
        k: usize,
        top_k: usize,
        e_ff: usize,
        s_ff: usize,
        is_ad: bool,
        caller_limit_bytes: u64,
    ) -> usize {
        let Some((max_t_non_shared, max_t_shared_raw)) =
            self.moe_sparse_token_limits(d, k, top_k, e_ff, s_ff, is_ad, caller_limit_bytes)
        else {
            return 0;
        };
        let max_t_shared = if is_ad {
            if max_t_shared_raw >= 128 {
                max_t_shared_raw & !127
            } else if max_t_shared_raw >= 1 {
                // Under Autodiff, any odd M < 128 is never padded to 128 by `cubek_k_pad_dim`.
                if (max_t_shared_raw & 1) == 1 {
                    max_t_shared_raw
                } else {
                    max_t_shared_raw - 1
                }
            } else {
                0
            }
        } else {
            max_t_shared_raw
        };
        max_t_non_shared.min(max_t_shared)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn can_moe_sparse(
        &self,
        t: usize,
        d: usize,
        k: usize,
        top_k: usize,
        e_ff: usize,
        s_ff: usize,
        is_ad: bool,
        caller_limit_bytes: u64,
    ) -> bool {
        if t == 0 {
            return false;
        }
        let Some((max_t_non_shared, max_t_shared_raw)) =
            self.moe_sparse_token_limits(d, k, top_k, e_ff, s_ff, is_ad, caller_limit_bytes)
        else {
            return false;
        };
        let shared_rows = if is_ad {
            Self::cubek_padded_dim(t).unwrap_or(usize::MAX)
        } else {
            t
        };
        t <= max_t_non_shared && shared_rows <= max_t_shared_raw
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
    if !swiglu_enabled()
        || !is_wgpu_backend::<B>()
        || gate.dtype() != DType::F32
        || up.dtype() != DType::F32
        || gate.dims() != up.dims()
    {
        return Err((gate, up));
    }
    let dev = gate.device();
    let Some(wdev) = (&dev as &dyn Any).downcast_ref::<WgpuDevice>() else {
        return Err((gate, up));
    };
    if !WgpuKernelCaps::from_device(wdev).can_swiglu(gate.dims(), is_wgpu_autodiff::<B>()) {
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
fn can_wgpu_rmsnorm<B: Backend>(
    device: &B::Device,
    b: usize,
    n: usize,
    d: usize,
    has_film: bool,
) -> bool {
    if !rmsnorm_enabled() || !is_wgpu_backend::<B>() {
        return false;
    }
    let Some(wdev) = (device as &dyn Any).downcast_ref::<WgpuDevice>() else {
        return false;
    };
    WgpuKernelCaps::from_device(wdev).can_rmsnorm(b, n, d, has_film, is_wgpu_autodiff::<B>())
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
    let valid = can_wgpu_rmsnorm::<B>(&x.device(), b, n, d, film.is_some())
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
    let valid = can_wgpu_rmsnorm::<B>(&x.device(), b, n, d, film.is_some())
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
    let valid = can_wgpu_rmsnorm::<B>(&x.device(), b, n, d, false)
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
// Kernel #3 (Wave 38A): Portable FP32 hd=32, N<=64 Packed-QKV PairBias FlashAttention
//   - Direct tactical (exact integer unpack) & generic PairBias lookup in SMEM
//   - Stable online softmax (1-tile BK=16/32/64 or 2-tile BK=32 for 16 KiB WebGPU floor)
//   - Recomputed FlashAttention-2 tiled backward (13.75 KiB SMEM, 0 float atomics)
//   - Separate Stage-2 d_weff batch reduction for static broadcast w_eff ([1, H, pb])
//   - 100% wave-agnostic: 1D SharedMemory trees + uniform sync_cube(), ZERO plane_* ops
// ============================================================================

#[cube]
fn clamp_pair_code_w38a(code_i32: i32, max_code_i32: i32) -> u32 {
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
fn eval_pair_bias_w38a(
    code_i32: i32,
    max_code_i32: i32,
    s_weff: &SharedMemory<f32>,
    #[comptime] is_tactical: bool,
) -> f32 {
    let c = clamp_pair_code_w38a(code_i32, max_code_i32);
    if comptime!(is_tactical) {
        let special = c & 1u32;
        let t1 = c >> 1u32;
        // Exact integer division `t1 / 9` for all `t1 in 0..=1151` (`c in 0..=2303`).
        let t2 = (t1 * 58255u32) >> 19u32;
        let elev = t1 - t2 * 9u32;
        let b0 = (t2 >> 3u32) as usize;
        let b1 = (16u32 + ((t2 >> 2u32) & 1u32)) as usize;
        let b2 = (18u32 + ((t2 >> 1u32) & 1u32)) as usize;
        let b3 = (20u32 + (t2 & 1u32)) as usize;
        let b4 = (22u32 + elev) as usize;
        let mut pb = s_weff[b0] + s_weff[b1] + s_weff[b2] + s_weff[b3] + s_weff[b4];
        if special != 0u32 {
            pb += s_weff[31usize];
        }
        pb
    } else {
        s_weff[c as usize]
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn decode_pair_bias_store_code_w38a(
    code_i32: i32,
    max_code_i32: i32,
    s_weff: &SharedMemory<f32>,
    s_codes: &mut SharedMemory<u32>,
    code_slot: usize,
    #[comptime] is_tactical: bool,
    #[comptime] store_code: bool,
) -> f32 {
    let c = clamp_pair_code_w38a(code_i32, max_code_i32);
    if comptime!(is_tactical) {
        let special = c & 1u32;
        let t1 = c >> 1u32;
        let t2 = (t1 * 58255u32) >> 19u32;
        let elev = t1 - t2 * 9u32;
        let b0 = t2 >> 3u32;
        let b1 = 16u32 + ((t2 >> 2u32) & 1u32);
        let b2 = 18u32 + ((t2 >> 1u32) & 1u32);
        let b3 = 20u32 + (t2 & 1u32);
        let b4 = 22u32 + elev;
        let mut pb = s_weff[b0 as usize]
            + s_weff[b1 as usize]
            + s_weff[b2 as usize]
            + s_weff[b3 as usize]
            + s_weff[b4 as usize];
        if special != 0u32 {
            pb += s_weff[31usize];
        }
        if comptime!(store_code) {
            let mask = (1u32 << b0)
                | (1u32 << b1)
                | (1u32 << b2)
                | (1u32 << b3)
                | (1u32 << b4)
                | (special << 31u32);
            s_codes[code_slot] = mask;
        }
        pb
    } else {
        if comptime!(store_code) {
            s_codes[code_slot] = c;
        }
        s_weff[c as usize]
    }
}

/// Wave 38A (+ Wave 39A safety alignment) portable packed-QKV PairBias FlashAttention forward
/// (`hd=32, N<=64, pb<=64`). Scales dot product after accumulation (`acc * scale`) so forward
/// `lse` matches backward recomputation bit-for-bit even on large/cancellation-sensitive logits.
/// `CubeDim::new_1d(256)` (8 row groups × 32 lanes); 2 Q-rows per group (16 Q-rows/tile).
/// Reuses dead `s_q` as 2×256 reduction scratch so SMEM stays <= 12.5 KiB (`bk_mode=1`, 16 KiB
/// WebGPU floor) or <= 22.5 KiB (`bk_mode=2`, 2 blocks/SM on 48 KiB Vulkan SMs).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_flash_pair_attn_fwd_w39a_kernel(
    qkv: &Array<f32>,
    pair_codes: &Array<i32>,
    w_eff: &Array<f32>,
    pad_penalty: &Array<f32>,
    out: &mut Array<f32>,
    lse_out: &mut Array<f32>,
    scale: f32,
    n_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    #[comptime] is_tactical: bool,
    #[comptime] weff_per_batch: bool,
    #[comptime] save_lse: bool,
    #[comptime] bk_mode: u32,
    #[comptime] single_kv_tile: bool,
) {
    let tid = UNIT_POS_X as usize;
    let row_g = tid >> 5usize;
    let lane = tid & 31usize;
    let head_idx = CUBE_POS_X as usize;
    let batch_idx = CUBE_POS_Y as usize;
    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let bh_idx = batch_idx * n_heads + head_idx;

    let bk_size = comptime!(if bk_mode == 0 {
        16usize
    } else if bk_mode == 1 {
        32usize
    } else {
        64usize
    });

    let mut s_k = SharedMemory::<f32>::new(comptime!(bk_size * 32usize));
    let mut s_v = SharedMemory::<f32>::new(comptime!(bk_size * 32usize));
    let mut s_q = SharedMemory::<f32>::new(512usize);
    let mut s_p = SharedMemory::<f32>::new(comptime!(16usize * bk_size));
    let mut s_weff = SharedMemory::<f32>::new(64usize);
    let mut s_pad = SharedMemory::<f32>::new(64usize);

    let d_model = n_heads * 32usize;
    let qkv_stride = d_model * 3usize;
    let q_base_off = batch_idx * n * qkv_stride + head_idx * 32usize;
    let k_base_off = q_base_off + d_model;
    let v_base_off = q_base_off + d_model * 2usize;
    let out_base = batch_idx * n * d_model + head_idx * 32usize;
    let code_base = batch_idx * n * n;
    let weff_base = if comptime!(weff_per_batch) {
        bh_idx * pb
    } else {
        head_idx * pb
    };
    let pad_base = batch_idx * n;
    let lse_base = bh_idx * n * 2usize;
    let max_code_i32 = if comptime!(is_tactical) {
        i32::new(2303i64)
    } else {
        (pb_u32 - 1u32) as i32
    };

    let zero = f32::new(0.0f32);
    let one = f32::new(1.0f32);
    let neg_inf = f32::new(-3.4028234e38f32);

    if tid < pb {
        s_weff[tid] = w_eff[weff_base + tid];
    }
    if tid < n {
        s_pad[tid] = pad_penalty[pad_base + tid];
    }

    if comptime!(single_kv_tile) {
        let steps = comptime!(bk_size / 8usize);
        #[unroll]
        for step in 0..steps {
            let r = row_g + step * 8usize;
            let sm_idx = (r << 5usize) | (lane ^ (r & 31usize));
            if r < n {
                let r_off = r * qkv_stride + lane;
                s_k[sm_idx] = qkv[k_base_off + r_off];
                s_v[sm_idx] = qkv[v_base_off + r_off];
            } else {
                s_k[sm_idx] = zero;
                s_v[sm_idx] = zero;
            }
        }
    }

    sync_cube();

    let k_lane = if comptime!(bk_mode == 0) {
        lane & 15usize
    } else {
        lane
    };
    let k_row0 = k_lane << 5usize;
    let k_row1 = (lane + 32usize) << 5usize;
    let q0_sm = row_g << 5usize;
    let q1_sm = (row_g + 8usize) << 5usize;
    let sp_off0 = row_g * bk_size;
    let sp_off1 = (row_g + 8usize) * bk_size;

    let mut q_start = 0usize;
    while q_start < n {
        let i0 = q_start + row_g;
        let i1 = q_start + row_g + 8usize;
        let active0 = i0 < n;
        let active1 = i1 < n;

        let mut q0_reg = zero;
        if active0 {
            q0_reg = qkv[q_base_off + i0 * qkv_stride + lane];
        }
        let mut q1_reg = zero;
        if active1 {
            q1_reg = qkv[q_base_off + i1 * qkv_stride + lane];
        }

        let mut o0_d = zero;
        let mut o1_d = zero;
        let mut m0 = neg_inf;
        let mut m1 = neg_inf;
        let mut l0 = zero;
        let mut l1 = zero;

        let mut kv_start = 0usize;
        while kv_start < n {
            s_q[q0_sm + lane] = q0_reg;
            s_q[q1_sm + lane] = q1_reg;

            if comptime!(!single_kv_tile) {
                #[unroll]
                for step in 0usize..4usize {
                    let r = row_g + step * 8usize;
                    let r_glob = kv_start + r;
                    let sm_idx = (r << 5usize) | (lane ^ r);
                    if r_glob < n {
                        let r_off = r_glob * qkv_stride + lane;
                        s_k[sm_idx] = qkv[k_base_off + r_off];
                        s_v[sm_idx] = qkv[v_base_off + r_off];
                    } else {
                        s_k[sm_idx] = zero;
                        s_v[sm_idx] = zero;
                    }
                }
            }

            sync_cube();

            let j0 = kv_start + lane;
            let b0 = if comptime!(bk_mode == 0) {
                lane < 16usize && j0 < n
            } else {
                j0 < n
            };
            let j1 = lane + 32usize;
            let b1 = comptime!(bk_mode == 2) && j1 < n;

            let mut acc0_0 = zero;
            let mut acc1_0 = zero;
            let mut acc0_1 = zero;
            let mut acc1_1 = zero;
            #[unroll]
            for d in 0usize..32usize {
                let q0v = s_q[q0_sm + d];
                let q1v = s_q[q1_sm + d];
                let c_swiz = d ^ k_lane;
                let k0 = s_k[k_row0 | c_swiz];
                acc0_0 += q0v * k0;
                acc1_0 += q1v * k0;
                if comptime!(bk_mode == 2) {
                    let k1 = s_k[k_row1 | c_swiz];
                    acc0_1 += q0v * k1;
                    acc1_1 += q1v * k1;
                }
            }

            let mut s0_0 = neg_inf;
            if active0 && b0 {
                let pb0 = eval_pair_bias_w38a(
                    pair_codes[code_base + i0 * n + j0],
                    max_code_i32,
                    &s_weff,
                    is_tactical,
                );
                s0_0 = acc0_0 * scale + s_pad[j0] + pb0;
            }
            let mut s1_0 = neg_inf;
            if active1 && b0 {
                let pb0 = eval_pair_bias_w38a(
                    pair_codes[code_base + i1 * n + j0],
                    max_code_i32,
                    &s_weff,
                    is_tactical,
                );
                s1_0 = acc1_0 * scale + s_pad[j0] + pb0;
            }

            let mut s0_1 = neg_inf;
            let mut s1_1 = neg_inf;
            if comptime!(bk_mode == 2) {
                if active0 && b1 {
                    let pb1 = eval_pair_bias_w38a(
                        pair_codes[code_base + i0 * n + j1],
                        max_code_i32,
                        &s_weff,
                        is_tactical,
                    );
                    s0_1 = acc0_1 * scale + s_pad[j1] + pb1;
                }
                if active1 && b1 {
                    let pb1 = eval_pair_bias_w38a(
                        pair_codes[code_base + i1 * n + j1],
                        max_code_i32,
                        &s_weff,
                        is_tactical,
                    );
                    s1_1 = acc1_1 * scale + s_pad[j1] + pb1;
                }
            }

            // All threads finished reading `s_q`; reuse `s_q[0..512]` for 2-row binary reductions.
            sync_cube();

            let v0 = if comptime!(bk_mode == 2) {
                s0_0.max(s0_1)
            } else {
                s0_0
            };
            let v1 = if comptime!(bk_mode == 2) {
                s1_0.max(s1_1)
            } else {
                s1_0
            };
            s_q[tid] = v0;
            s_q[256usize + tid] = v1;
            sync_cube();

            #[unroll]
            for shift in 0u32..5u32 {
                let stride = comptime!(16usize >> shift);
                if lane < stride {
                    s_q[tid] = s_q[tid].max(s_q[tid + stride]);
                    s_q[256usize + tid] = s_q[256usize + tid].max(s_q[256usize + tid + stride]);
                }
                sync_cube();
            }

            let mt0 = s_q[q0_sm];
            let mt1 = s_q[256usize + q0_sm];
            sync_cube();

            if comptime!(single_kv_tile) {
                m0 = mt0;
                m1 = mt1;
            } else {
                let m0_new = m0.max(mt0);
                let m1_new = m1.max(mt1);
                let alpha0 = if kv_start == 0usize {
                    zero
                } else {
                    (m0 - m0_new).exp()
                };
                let alpha1 = if kv_start == 0usize {
                    zero
                } else {
                    (m1 - m1_new).exp()
                };
                m0 = m0_new;
                m1 = m1_new;
                l0 *= alpha0;
                l1 *= alpha1;
                o0_d *= alpha0;
                o1_d *= alpha1;
            }

            let mut e0_0 = zero;
            if active0 && b0 {
                e0_0 = (s0_0 - m0).exp();
            }
            let mut e1_0 = zero;
            if active1 && b0 {
                e1_0 = (s1_0 - m1).exp();
            }

            let mut e0_1 = zero;
            let mut e1_1 = zero;
            if comptime!(bk_mode == 2) {
                if active0 && b1 {
                    e0_1 = (s0_1 - m0).exp();
                }
                if active1 && b1 {
                    e1_1 = (s1_1 - m1).exp();
                }
            }

            if comptime!(bk_mode == 0) {
                if lane < 16usize {
                    s_p[sp_off0 + lane] = e0_0;
                    s_p[sp_off1 + lane] = e1_0;
                }
            } else if comptime!(bk_mode == 1) {
                s_p[sp_off0 + lane] = e0_0;
                s_p[sp_off1 + lane] = e1_0;
            } else {
                s_p[sp_off0 + lane] = e0_0;
                s_p[sp_off0 + lane + 32usize] = e0_1;
                s_p[sp_off1 + lane] = e1_0;
                s_p[sp_off1 + lane + 32usize] = e1_1;
            }

            s_q[tid] = if comptime!(bk_mode == 2) {
                e0_0 + e0_1
            } else {
                e0_0
            };
            s_q[256usize + tid] = if comptime!(bk_mode == 2) {
                e1_0 + e1_1
            } else {
                e1_0
            };
            sync_cube();

            #[unroll]
            for shift in 0u32..5u32 {
                let stride = comptime!(16usize >> shift);
                if lane < stride {
                    s_q[tid] = s_q[tid] + s_q[tid + stride];
                    s_q[256usize + tid] = s_q[256usize + tid] + s_q[256usize + tid + stride];
                }
                sync_cube();
            }

            l0 += s_q[q0_sm];
            l1 += s_q[256usize + q0_sm];

            let mut kv_len = n - kv_start;
            if kv_len > bk_size {
                kv_len = usize::new(bk_size as i64);
            }
            let mut j = 0usize;
            while j + 4usize <= kv_len {
                #[unroll]
                for u in 0usize..4usize {
                    let ju = j + u;
                    let v_jd = s_v[(ju << 5usize) | (lane ^ (ju & 31usize))];
                    o0_d += s_p[sp_off0 + ju] * v_jd;
                    o1_d += s_p[sp_off1 + ju] * v_jd;
                }
                j += 4usize;
            }
            while j < kv_len {
                let v_jd = s_v[(j << 5usize) | (lane ^ (j & 31usize))];
                o0_d += s_p[sp_off0 + j] * v_jd;
                o1_d += s_p[sp_off1 + j] * v_jd;
                j += 1usize;
            }

            sync_cube();
            kv_start += bk_size;
        }

        let inv_l0 = if l0 > zero { one / l0 } else { zero };
        let inv_l1 = if l1 > zero { one / l1 } else { zero };
        if active0 {
            out[out_base + i0 * d_model + lane] = o0_d * inv_l0;
        }
        if active1 {
            out[out_base + i1 * d_model + lane] = o1_d * inv_l1;
        }
        if comptime!(save_lse) {
            if lane == 0usize {
                if active0 {
                    let idx0 = lse_base + i0 * 2usize;
                    lse_out[idx0] = m0;
                    lse_out[idx0 + 1usize] = inv_l0;
                }
                if active1 {
                    let idx1 = lse_base + i1 * 2usize;
                    lse_out[idx1] = m1;
                    lse_out[idx1 + 1usize] = inv_l1;
                }
            }
        }

        q_start += 16usize;
    }
}

/// Wave 38A (+ Wave 39A safety alignment) portable packed-QKV PairBias FlashAttention-2 recomputed
/// backward (`hd=32, N<=64`). `CubeDim::new_1d(256)` (8 row groups × 32 lanes), strictly <= 14,080 B
/// SMEM (fits 16 KiB WebGPU minimum & 3 blocks/SM on 48 KiB Vulkan SMs), ZERO `plane_*` ops, ZERO
/// float atomics. Keeps 4-row `dK`/`dV` and per-bucket `d_weff` accumulators in registers; writes
/// per-batch `d_weff[b, h, 0..pb]` reduced cleanly across `B` by `wgpu_flash_dweff_reduce_w39a_kernel`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_flash_pair_attn_bwd_w39a_kernel(
    qkv: &Array<f32>,
    pair_codes: &Array<i32>,
    w_eff: &Array<f32>,
    pad_penalty: &Array<f32>,
    out: &Array<f32>,
    lse: &Array<f32>,
    d_out: &Array<f32>,
    d_qkv: &mut Array<f32>,
    d_weff: &mut Array<f32>,
    scale: f32,
    n_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    #[comptime] is_tactical: bool,
    #[comptime] pb_gt_32: bool,
    #[comptime] weff_per_batch: bool,
    #[comptime] write_dqkv: bool,
    #[comptime] write_dweff: bool,
) {
    let tid = UNIT_POS_X as usize;
    let row_g = tid >> 5usize;
    let lane = tid & 31usize;
    let head_idx = CUBE_POS_X as usize;
    let batch_idx = CUBE_POS_Y as usize;
    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let bh_idx = batch_idx * n_heads + head_idx;

    let mut s_k = SharedMemory::<f32>::new(1024usize);
    let mut s_v = SharedMemory::<f32>::new(1024usize);
    let mut s_q = SharedMemory::<f32>::new(256usize);
    let mut s_do = SharedMemory::<f32>::new(256usize);
    let mut s_p = SharedMemory::<f32>::new(256usize);
    let mut s_ds = SharedMemory::<f32>::new(256usize);
    let mut s_codes = SharedMemory::<u32>::new(comptime!(if write_dweff { 256usize } else { 1usize }));
    let mut s_weff = SharedMemory::<f32>::new(64usize);
    let mut s_pad = SharedMemory::<f32>::new(64usize);
    let mut s_di = SharedMemory::<f32>::new(64usize);

    let d_model = n_heads * 32usize;
    let qkv_stride = d_model * 3usize;
    let q_base_off = batch_idx * n * qkv_stride + head_idx * 32usize;
    let k_base_off = q_base_off + d_model;
    let v_base_off = q_base_off + d_model * 2usize;
    let out_base = batch_idx * n * d_model + head_idx * 32usize;
    let code_base = batch_idx * n * n;
    let weff_base = if comptime!(weff_per_batch) {
        bh_idx * pb
    } else {
        head_idx * pb
    };
    let dweff_base = bh_idx * pb;
    let pad_base = batch_idx * n;
    let lse_base = bh_idx * n * 2usize;
    let max_code_i32 = if comptime!(is_tactical) {
        i32::new(2303i64)
    } else {
        (pb_u32 - 1u32) as i32
    };

    let zero = f32::new(0.0f32);
    let q_sm_row = row_g << 5usize;
    let kv_sm_row = lane << 5usize;
    let lane_u32 = lane as u32;

    if tid < pb {
        s_weff[tid] = w_eff[weff_base + tid];
    }
    if tid < n {
        s_pad[tid] = pad_penalty[pad_base + tid];
    }

    // Precompute `D_i = sum_d out[i, d] * d_out[i, d]` once per head so inner tiles need 0 O loads.
    let mut i_base = 0usize;
    while i_base < n {
        let i = i_base + row_g;
        let mut prod = zero;
        if i < n {
            let off = out_base + i * d_model + lane;
            prod = out[off] * d_out[off];
        }
        s_p[tid] = prod;
        sync_cube();
        #[unroll]
        for shift in 0u32..5u32 {
            let stride = comptime!(16usize >> shift);
            if lane < stride {
                s_p[tid] = s_p[tid] + s_p[tid + stride];
            }
            sync_cube();
        }
        if lane == 0usize && i < n {
            s_di[i] = s_p[q_sm_row];
        }
        sync_cube();
        i_base += 8usize;
    }

    let mut r_dweff0 = zero;
    let mut r_dweff1 = zero;

    let mut kv_start = 0usize;
    while kv_start < n {
        #[unroll]
        for step in 0usize..4usize {
            let r = row_g + step * 8usize;
            let r_glob = kv_start + r;
            let sm_idx = (r << 5usize) | (lane ^ r);
            if r_glob < n {
                let r_off = r_glob * qkv_stride + lane;
                s_k[sm_idx] = qkv[k_base_off + r_off];
                s_v[sm_idx] = qkv[v_base_off + r_off];
            } else {
                s_k[sm_idx] = zero;
                s_v[sm_idx] = zero;
            }
        }

        let mut dk0 = zero;
        let mut dk1 = zero;
        let mut dk2 = zero;
        let mut dk3 = zero;
        let mut dv0 = zero;
        let mut dv1 = zero;
        let mut dv2 = zero;
        let mut dv3 = zero;

        let mut kv_len = n - kv_start;
        if kv_len > 32usize {
            kv_len = usize::new(32i64);
        }
        let j = kv_start + lane;
        let active_j = j < n;

        sync_cube();

        let mut q_start = 0usize;
        while q_start < n {
            let i = q_start + row_g;
            let active_i = i < n;
            let slot = q_sm_row + lane;

            if active_i {
                s_q[slot] = qkv[q_base_off + i * qkv_stride + lane];
                s_do[slot] = d_out[out_base + i * d_model + lane];
            } else {
                s_q[slot] = zero;
                s_do[slot] = zero;
            }

            sync_cube();

            let mut s_acc = zero;
            let mut dp_acc = zero;
            #[unroll]
            for d in 0usize..32usize {
                let qv = s_q[q_sm_row + d];
                let dov = s_do[q_sm_row + d];
                let sm = kv_sm_row | (d ^ lane);
                s_acc += qv * s_k[sm];
                dp_acc += dov * s_v[sm];
            }

            let mut p_val = zero;
            let mut ds_val = zero;
            if active_i && active_j {
                let pb_val = decode_pair_bias_store_code_w38a(
                    pair_codes[code_base + i * n + j],
                    max_code_i32,
                    &s_weff,
                    &mut s_codes,
                    slot,
                    is_tactical,
                    write_dweff,
                );
                let sc = s_acc * scale + s_pad[j] + pb_val;
                let lse_idx = lse_base + i * 2usize;
                let m_i = lse[lse_idx];
                let inv_l_i = lse[lse_idx + 1usize];
                p_val = (sc - m_i).exp() * inv_l_i;
                ds_val = p_val * (dp_acc - s_di[i]);
            } else if comptime!(write_dweff) {
                s_codes[slot] = if comptime!(is_tactical) {
                    0u32
                } else {
                    255u32
                };
            }
            s_p[slot] = p_val;
            s_ds[slot] = ds_val;

            sync_cube();

            if comptime!(write_dqkv) {
                let mut q_len = n - q_start;
                if q_len > 8usize {
                    q_len = usize::new(8i64);
                }
                let mut r = 0usize;
                while r < q_len {
                    let base_r = r << 5usize;
                    let q_rd = s_q[base_r + lane];
                    let do_rd = s_do[base_r + lane];
                    dk0 += s_ds[base_r + row_g] * q_rd;
                    dv0 += s_p[base_r + row_g] * do_rd;
                    dk1 += s_ds[base_r + row_g + 8usize] * q_rd;
                    dv1 += s_p[base_r + row_g + 8usize] * do_rd;
                    dk2 += s_ds[base_r + row_g + 16usize] * q_rd;
                    dv2 += s_p[base_r + row_g + 16usize] * do_rd;
                    dk3 += s_ds[base_r + row_g + 24usize] * q_rd;
                    dv3 += s_p[base_r + row_g + 24usize] * do_rd;
                    r += 1usize;
                }

                if active_i {
                    let mut dq_p = zero;
                    let mut jl = 0usize;
                    while jl + 4usize <= kv_len {
                        #[unroll]
                        for u in 0usize..4usize {
                            let ju = jl + u;
                            dq_p += s_ds[q_sm_row + ju] * s_k[(ju << 5usize) | (lane ^ ju)];
                        }
                        jl += 4usize;
                    }
                    while jl < kv_len {
                        dq_p += s_ds[q_sm_row + jl] * s_k[(jl << 5usize) | (lane ^ jl)];
                        jl += 1usize;
                    }
                    let q_off = q_base_off + i * qkv_stride + lane;
                    if kv_start == 0usize {
                        d_qkv[q_off] = dq_p * scale;
                    } else {
                        d_qkv[q_off] = d_qkv[q_off] + dq_p * scale;
                    }
                }
            }

            if comptime!(write_dweff) {
                if active_i {
                    let mut jl = 0usize;
                    while jl < kv_len {
                        let ds_v = s_ds[q_sm_row + jl];
                        let c_m = s_codes[q_sm_row + jl];
                        if comptime!(is_tactical) {
                            let hit = ((c_m >> lane_u32) & 1u32) as f32;
                            r_dweff0 += hit * ds_v;
                        } else {
                            if c_m == lane_u32 {
                                r_dweff0 += ds_v;
                            }
                            if comptime!(pb_gt_32) {
                                if c_m == lane_u32 + 32u32 {
                                    r_dweff1 += ds_v;
                                }
                            }
                        }
                        jl += 1usize;
                    }
                }
            }

            sync_cube();
            q_start += 8usize;
        }

        if comptime!(write_dqkv) {
            let j0 = kv_start + row_g;
            if j0 < n {
                let off0 = j0 * qkv_stride + lane;
                d_qkv[k_base_off + off0] = dk0 * scale;
                d_qkv[v_base_off + off0] = dv0;
            }
            let j1 = kv_start + row_g + 8usize;
            if j1 < n {
                let off1 = j1 * qkv_stride + lane;
                d_qkv[k_base_off + off1] = dk1 * scale;
                d_qkv[v_base_off + off1] = dv1;
            }
            let j2 = kv_start + row_g + 16usize;
            if j2 < n {
                let off2 = j2 * qkv_stride + lane;
                d_qkv[k_base_off + off2] = dk2 * scale;
                d_qkv[v_base_off + off2] = dv2;
            }
            let j3 = kv_start + row_g + 24usize;
            if j3 < n {
                let off3 = j3 * qkv_stride + lane;
                d_qkv[k_base_off + off3] = dk3 * scale;
                d_qkv[v_base_off + off3] = dv3;
            }
        }

        kv_start += 32usize;
    }

    if comptime!(write_dweff) {
        s_q[q_sm_row + lane] = r_dweff0;
        if comptime!(!is_tactical && pb_gt_32) {
            s_do[q_sm_row + lane] = r_dweff1;
        }
        sync_cube();

        if row_g == 0usize {
            if lane < pb {
                let sum0 = s_q[lane]
                    + s_q[32usize + lane]
                    + s_q[64usize + lane]
                    + s_q[96usize + lane]
                    + s_q[128usize + lane]
                    + s_q[160usize + lane]
                    + s_q[192usize + lane]
                    + s_q[224usize + lane];
                d_weff[dweff_base + lane] = sum0;
            }
            if comptime!(!is_tactical && pb_gt_32) {
                let b1 = lane + 32usize;
                if b1 < pb {
                    let sum1 = s_do[lane]
                        + s_do[32usize + lane]
                        + s_do[64usize + lane]
                        + s_do[96usize + lane]
                        + s_do[128usize + lane]
                        + s_do[160usize + lane]
                        + s_do[192usize + lane]
                        + s_do[224usize + lane];
                    d_weff[dweff_base + b1] = sum1;
                }
            }
        }
    }
}

/// Portable Stage-2 `d_weff[0, h, p] = sum_{bi=0..B-1} partials[bi, h, p]` for static broadcast
/// PairBias (`CubeDim::new_1d(64)`, 2D grid `(H, pb, 1)`, zero float atomics).
#[cube(launch_unchecked)]
fn wgpu_flash_dweff_reduce_w39a_kernel(
    partials: &Array<f32>,
    d_weff: &mut Array<f32>,
    hp: usize,
    pb: usize,
    b_len: usize,
) {
    let tid = UNIT_POS_X as usize;
    let h = CUBE_POS_X as usize;
    let p = CUBE_POS_Y as usize;
    let col = h * pb + p;
    let mut acc = f32::new(0.0f32);
    let mut bi = tid;
    while bi < b_len {
        acc += partials[bi * hp + col];
        bi += 64usize;
    }
    let total = block_sum_64_to_lane0(acc);
    if tid == 0usize {
        d_weff[col] = total;
    }
}

#[derive(Debug)]
struct WgpuFlashPairPackedFwdOp {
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

impl Operation<WgpuRt> for WgpuFlashPairPackedFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let qkv = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.qkv));
        let pair_codes = into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.pair_codes));
        let w_eff = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w_eff));
        let pad = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.pad_penalty));

        let out_shape = self.out.shape.clone();
        let batch = out_shape[0];
        let n = out_shape[1];
        let pb = self.w_eff.shape[2];

        let out = empty_device_contiguous_dtype(
            qkv.client.clone(),
            qkv.device.clone(),
            out_shape,
            DType::F32,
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
            let max_smem = WgpuKernelCaps::from_device(&qkv.device).max_compute_workgroup_storage_size;
            let bk_mode: u32 = if n <= 16 {
                0
            } else if n <= 32 || max_smem < W38A_FWD_SMEM_BK64 {
                1
            } else {
                2
            };
            let single_kv_tile = bk_mode != 1 || n <= 32;

            let lse_arg = match lse_tensor {
                Some(ref l) => l.clone().into_array_arg(),
                None => empty_device_contiguous_dtype(
                    qkv.client.clone(),
                    qkv.device.clone(),
                    Shape::from([1]),
                    DType::F32,
                )
                .into_array_arg(),
            };

            let cube_dim = CubeDim::new_1d(256);
            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            unsafe {
                wgpu_flash_pair_attn_fwd_w39a_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    qkv.into_array_arg(),
                    pair_codes.into_array_arg(),
                    w_eff.into_array_arg(),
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
                    bk_mode,
                    single_kv_tile,
                );
            }
        }

        handles.register_float_tensor::<InnerWgpu>(&self.out.id, out);
        if let (Some(ir), Some(t)) = (&self.lse, lse_tensor) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
    }
}

#[derive(Debug)]
struct WgpuFlashPairPackedBwdOp {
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
    weff_reduce_batch: bool,
}

impl Operation<WgpuRt> for WgpuFlashPairPackedBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let qkv = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.qkv));
        let pair_codes = into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.pair_codes));
        let w_eff = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w_eff));
        let pad = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.pad_penalty));
        let out = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.out));
        let lse = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.lse));
        let d_out = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.d_out));

        let batch = self.qkv.shape[0];
        let n = self.qkv.shape[1];
        let pb = self.w_eff.shape[2];

        let dqkv_t = self.d_qkv.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                qkv.client.clone(),
                qkv.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });
        let dweff_t = self.d_weff.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                qkv.client.clone(),
                qkv.device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });

        let dummy = || {
            empty_device_contiguous_dtype(
                qkv.client.clone(),
                qkv.device.clone(),
                Shape::from([1]),
                DType::F32,
            )
        };

        if batch > 0 && self.n_heads > 0 && n > 0 && pb > 0 {
            let write_dqkv = dqkv_t.is_some();
            let write_dweff = dweff_t.is_some();
            let pb_gt_32 = pb > 32;

            let partials_t = if write_dweff && self.weff_reduce_batch {
                Some(empty_device_contiguous_dtype(
                    qkv.client.clone(),
                    qkv.device.clone(),
                    Shape::from([batch, self.n_heads, pb]),
                    DType::F32,
                ))
            } else {
                None
            };

            let dqkv_arg = dqkv_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy().into_array_arg());
            let dweff_stage1_arg = if let Some(ref p) = partials_t {
                p.clone().into_array_arg()
            } else if let Some(ref dw) = dweff_t {
                dw.clone().into_array_arg()
            } else {
                dummy().into_array_arg()
            };

            let cube_dim = CubeDim::new_1d(256);
            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            unsafe {
                wgpu_flash_pair_attn_bwd_w39a_kernel::launch_unchecked(
                    &qkv.client,
                    cube_count,
                    cube_dim,
                    qkv.clone().into_array_arg(),
                    pair_codes.into_array_arg(),
                    w_eff.into_array_arg(),
                    pad.into_array_arg(),
                    out.into_array_arg(),
                    lse.into_array_arg(),
                    d_out.into_array_arg(),
                    dqkv_arg,
                    dweff_stage1_arg,
                    self.scale,
                    n as u32,
                    self.n_heads as u32,
                    pb as u32,
                    self.is_tactical,
                    pb_gt_32,
                    self.weff_per_batch,
                    write_dqkv,
                    write_dweff,
                );
            }

            if let (Some(partials), Some(dw)) = (partials_t, &dweff_t) {
                let hp = self.n_heads * pb;
                let cube_dim2 = CubeDim::new_1d(64);
                let cube_count2 = CubeCount::Static(self.n_heads as u32, pb as u32, 1);
                unsafe {
                    wgpu_flash_dweff_reduce_w39a_kernel::launch_unchecked(
                        &dw.client,
                        cube_count2,
                        cube_dim2,
                        partials.into_array_arg(),
                        dw.clone().into_array_arg(),
                        hp,
                        pb,
                        batch,
                    );
                }
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_qkv, dqkv_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_weff, dweff_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn wgpu_flash_pair_packed_fwd(
    qkv: FusionTensor<WgpuRt>,
    pair_codes: FusionTensor<WgpuRt>,
    w_eff: FusionTensor<WgpuRt>,
    pad_penalty: FusionTensor<WgpuRt>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    save_lse: bool,
) -> (FusionTensor<WgpuRt>, Option<FusionTensor<WgpuRt>>) {
    let client = qkv.client.clone();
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
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, DType::F32);
    let lse_ir = save_lse.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([bh, n, 2]),
            DType::F32,
        )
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
        "v4_wgpu_flash_pair_packed_fwd_w39a",
        &inputs,
        &outputs,
    ));
    let op = WgpuFlashPairPackedFwdOp {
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
fn wgpu_flash_pair_packed_bwd(
    qkv: FusionTensor<WgpuRt>,
    pair_codes: FusionTensor<WgpuRt>,
    w_eff: FusionTensor<WgpuRt>,
    pad_penalty: FusionTensor<WgpuRt>,
    out: FusionTensor<WgpuRt>,
    lse: FusionTensor<WgpuRt>,
    d_out: FusionTensor<WgpuRt>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    weff_reduce_batch: bool,
    need_dqkv: bool,
    need_dweff: bool,
) -> (Option<FusionTensor<WgpuRt>>, Option<FusionTensor<WgpuRt>>) {
    let client = qkv.client.clone();
    let qkv_shape = qkv.shape.clone();
    let weff_shape = w_eff.shape.clone();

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
        need_dqkv.then(|| TensorIr::uninit(client.create_empty_handle(), qkv_shape, DType::F32));
    let dweff_ir =
        need_dweff.then(|| TensorIr::uninit(client.create_empty_handle(), weff_shape, DType::F32));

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
        "v4_wgpu_flash_pair_packed_bwd_w39a",
        &inputs,
        &outputs,
    ));
    let op = WgpuFlashPairPackedBwdOp {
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
        weff_reduce_batch,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let dqkv = if need_dqkv { outs.next() } else { None };
    let dweff = if need_dweff { outs.next() } else { None };
    (dqkv, dweff)
}

#[derive(Clone, Debug)]
struct WgpuFlashPairPackedState {
    qkv: FusionTensor<WgpuRt>,
    pair_codes: FusionTensor<WgpuRt>,
    w_eff: FusionTensor<WgpuRt>,
    pad_penalty: FusionTensor<WgpuRt>,
    out: FusionTensor<WgpuRt>,
    lse: FusionTensor<WgpuRt>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    weff_reduce_batch: bool,
}

#[derive(Debug)]
struct WgpuFlashPairPackedBwd;

impl<BT: BoolElement> Backward<WgpuB<BT>, 2> for WgpuFlashPairPackedBwd {
    type State = WgpuFlashPairPackedState;

    fn backward(
        self,
        ops: Ops<Self::State, 2>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let st = ops.state;
        let d_out = grads.consume::<WgpuB<BT>>(&ops.node);
        let [parent_qkv, parent_weff] = ops.parents;
        let need_dqkv = parent_qkv.is_some();
        let need_dweff = parent_weff.is_some();
        if !need_dqkv && !need_dweff {
            return;
        }
        let (dqkv, dweff) = wgpu_flash_pair_packed_bwd(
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
            st.weff_reduce_batch,
            need_dqkv,
            need_dweff,
        );
        if let (Some(n), Some(g)) = (parent_qkv, dqkv) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (parent_weff, dweff) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
    }
}

/// Returns `true` when Wave 38A portable WGPU packed-QKV PairBias FlashAttention can run on `B`
/// with the reported device limits (`WgpuKernelCaps`).
#[inline]
pub(crate) fn can_wgpu_fused_flash_pair_bias<B: Backend>(
    device: &B::Device,
    batch: usize,
    n: usize,
    n_heads: usize,
    head_dim: usize,
    pair_buckets: usize,
) -> bool {
    if !flash_attn_switch() || !is_wgpu_backend::<B>() {
        return false;
    }
    let Some(wdev) = (device as &dyn Any).downcast_ref::<WgpuDevice>() else {
        return false;
    };
    WgpuKernelCaps::from_device(wdev).can_flash_pair_bias(
        batch,
        n,
        n_heads,
        head_dim,
        pair_buckets,
        is_wgpu_autodiff::<B>(),
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_flash_pair_packed_ad<B: Backend, BT: BoolElement>(
    qkv: Tensor<B, 3>,
    pair_codes: Tensor<B, 3, BurnInt>,
    w_eff: Tensor<B, 3>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
    weff_reduce_batch: bool,
) -> Tensor<B, 3> {
    let qkv_w: Tensor<AdWgpu<BT>, 3> = try_cast(qkv).ok().unwrap();
    let codes_w: Tensor<AdWgpu<BT>, 3, BurnInt> = try_cast(pair_codes).ok().unwrap();
    let weff_w: Tensor<AdWgpu<BT>, 3> = try_cast(w_eff).ok().unwrap();
    let pad_w: Tensor<AdWgpu<BT>, 2> = try_cast(pad_penalty).ok().unwrap();

    let qkv_ad = qkv_w.into_primitive().tensor();
    let weff_ad = weff_w.into_primitive().tensor();
    let codes_prim = codes_w.into_primitive();
    let pad_prim = pad_w.into_primitive().tensor().primitive;

    let out_ad = match WgpuFlashPairPackedBwd
        .prepare::<NoCheckpointing>([qkv_ad.node.clone(), weff_ad.node.clone()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => {
            let qkv_p = qkv_ad.primitive;
            let weff_p = weff_ad.primitive;
            let (out, lse) = wgpu_flash_pair_packed_fwd(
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
            let state = WgpuFlashPairPackedState {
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
            let (out, _) = wgpu_flash_pair_packed_fwd(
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
    let out_t = Tensor::<AdWgpu<BT>, 3>::from_primitive(TensorPrimitive::Float(out_ad));
    try_cast(out_t).ok().unwrap()
}

#[allow(clippy::too_many_arguments)]
fn dispatch_flash_pair_packed_plain<B: Backend, BT: BoolElement>(
    qkv: Tensor<B, 3>,
    pair_codes: Tensor<B, 3, BurnInt>,
    w_eff: Tensor<B, 3>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    n_heads: usize,
    is_tactical: bool,
    weff_per_batch: bool,
) -> Tensor<B, 3> {
    let qkv_w: Tensor<WgpuB<BT>, 3> = try_cast(qkv).ok().unwrap();
    let codes_w: Tensor<WgpuB<BT>, 3, BurnInt> = try_cast(pair_codes).ok().unwrap();
    let weff_w: Tensor<WgpuB<BT>, 3> = try_cast(w_eff).ok().unwrap();
    let pad_w: Tensor<WgpuB<BT>, 2> = try_cast(pad_penalty).ok().unwrap();

    let (out, _) = wgpu_flash_pair_packed_fwd(
        qkv_w.into_primitive().tensor(),
        codes_w.into_primitive(),
        weff_w.into_primitive().tensor(),
        pad_w.into_primitive().tensor(),
        scale,
        n_heads,
        is_tactical,
        weff_per_batch,
        false,
    );
    let out_t = Tensor::<WgpuB<BT>, 3>::from_primitive(TensorPrimitive::Float(out));
    try_cast(out_t).ok().unwrap()
}

/// Wave 38A portable WGPU packed-QKV (`qkv: [B, N, 3*H*32]`) FP32 PairBias FlashAttention.
/// Guards dtype (`F32`/`I32`), shapes (`hd=32, N<=64, pb<=64`), and reported device SMEM/bindings.
#[inline]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn try_wgpu_fused_flash_pair_bias_attn_packed_qkv<B: Backend>(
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
    let [batch, n, dim3] = qkv.dims();
    let [b_eff, h_w, pb] = w_eff.dims();
    let d_model = n_heads.saturating_mul(32);
    let valid = can_wgpu_fused_flash_pair_bias::<B>(&qkv.device(), batch, n, n_heads, 32, pb)
        && dim3 == d_model.saturating_mul(3)
        && pair_codes.dims() == [batch, n, n]
        && pad_penalty.dims() == [batch, n]
        && h_w == n_heads
        && (b_eff == 1 || b_eff == batch)
        && (!is_tactical || pb == PairBiasSpec::BUCKET_COUNT)
        && qkv.dtype() == DType::F32
        && w_eff.dtype() == DType::F32
        && pad_penalty.dtype() == DType::F32
        && pair_codes.dtype() == DType::I32;
    if !valid {
        return Err((qkv, pair_codes, w_eff, pad_penalty));
    }

    let weff_per_batch = b_eff > 1;
    let weff_reduce_batch = b_eff == 1 && batch > 1;

    if TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>() {
        Ok(dispatch_flash_pair_packed_ad::<B, u32>(
            qkv,
            pair_codes,
            w_eff,
            pad_penalty,
            scale,
            n_heads,
            is_tactical,
            weff_per_batch,
            weff_reduce_batch,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>() {
        Ok(dispatch_flash_pair_packed_ad::<B, u8>(
            qkv,
            pair_codes,
            w_eff,
            pad_penalty,
            scale,
            n_heads,
            is_tactical,
            weff_per_batch,
            weff_reduce_batch,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_flash_pair_packed_plain::<B, u32>(
            qkv,
            pair_codes,
            w_eff,
            pad_penalty,
            scale,
            n_heads,
            is_tactical,
            weff_per_batch,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_flash_pair_packed_plain::<B, u8>(
            qkv,
            pair_codes,
            w_eff,
            pad_penalty,
            scale,
            n_heads,
            is_tactical,
            weff_per_batch,
        ))
    } else {
        Err((qkv, pair_codes, w_eff, pad_penalty))
    }
}

// ============================================================================
// Kernel #4 (Wave 39A Part A1): Portable Fused F32 Gather-Pair-Add
//   q_a[b, a, c] = act_e[b, a, c] + gather(actor_e, actor_idx) + gather(target_e, target_idx)
//   - Negative or >= N indices gather 0.0 (matching one-hot matmul semantics).
//   - Deterministic zero-atomic backward: 1 owner thread per (b, n, c) scans tiled A indices
//     in SharedMemory (512 B), cleanly accumulating duplicate indices without float atomics.
//   - Zero-copy d_act_e = d_out.clone().
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn wgpu_gather_pair_add_fwd_w39a_kernel(
    act_e: &Array<f32>,
    actor_e: &Array<f32>,
    target_e: &Array<f32>,
    actor_idx: &Array<i32>,
    target_idx: &Array<i32>,
    out: &mut Array<f32>,
    n_u32: u32,
    a_u32: u32,
    d_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let row = tid >> 5usize;
    let lane = tid & 31usize;
    let a_row = (CUBE_POS_X as usize) * 8usize + row;
    let bi = CUBE_POS_Y as usize;
    let a = a_u32 as usize;
    if a_row >= a {
        terminate!();
    }
    let n = n_u32 as usize;
    let d = d_u32 as usize;
    let n_i32 = n_u32 as i32;
    let idx_pos = bi * a + a_row;
    let ai = actor_idx[idx_pos];
    let ti = target_idx[idx_pos];
    let valid_a = ai >= 0i32 && ai < n_i32;
    let valid_t = ti >= 0i32 && ti < n_i32;

    let out_base = idx_pos * d;
    let ent_batch = bi * n * d;
    let a_base = if valid_a {
        ent_batch + (ai as usize) * d
    } else {
        usize::new(0i64)
    };
    let t_base = if valid_t {
        ent_batch + (ti as usize) * d
    } else {
        usize::new(0i64)
    };

    let mut c = lane;
    while c < d {
        let mut v = act_e[out_base + c];
        if valid_a {
            v += actor_e[a_base + c];
        }
        if valid_t {
            v += target_e[t_base + c];
        }
        out[out_base + c] = v;
        c += 32usize;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_gather_pair_add_bwd_w39a_kernel(
    d_out: &Array<f32>,
    actor_idx: &Array<i32>,
    target_idx: &Array<i32>,
    d_actor: &mut Array<f32>,
    d_target: &mut Array<f32>,
    n_u32: u32,
    a_u32: u32,
    d_u32: u32,
    #[comptime] write_actor: bool,
    #[comptime] write_target: bool,
) {
    let tid = UNIT_POS_X as usize;
    let row = tid >> 5usize;
    let lane = tid & 31usize;
    let c = (CUBE_POS_X as usize) * 32usize + lane;
    let n_row = (CUBE_POS_Y as usize) * 8usize + row;
    let bi = CUBE_POS_Z as usize;
    let n = n_u32 as usize;
    let a = a_u32 as usize;
    let d = d_u32 as usize;
    let active = n_row < n && c < d;
    let n_i32 = n_row as i32;

    let mut s_ai = SharedMemory::<i32>::new(64usize);
    let mut s_ti = SharedMemory::<i32>::new(64usize);
    let idx_base = bi * a;
    let dy_batch_base = idx_base * d;

    let mut acc_a = f32::new(0.0f32);
    let mut acc_t = f32::new(0.0f32);

    let mut a_base = 0usize;
    while a_base < a {
        let rem = a - a_base;
        let chunk = if rem < 64usize { rem } else { usize::new(64i64) };
        if tid < chunk {
            let p = idx_base + a_base + tid;
            if comptime!(write_actor) {
                s_ai[tid] = actor_idx[p];
            }
            if comptime!(write_target) {
                s_ti[tid] = target_idx[p];
            }
        }
        sync_cube();

        if active {
            let mut k = 0usize;
            while k < chunk {
                let hit_a = comptime!(write_actor) && (s_ai[k] == n_i32);
                let hit_t = comptime!(write_target) && (s_ti[k] == n_i32);
                if hit_a || hit_t {
                    let dy_v = d_out[dy_batch_base + (a_base + k) * d + c];
                    if hit_a {
                        acc_a += dy_v;
                    }
                    if hit_t {
                        acc_t += dy_v;
                    }
                }
                k += 1usize;
            }
        }
        sync_cube();
        a_base += 64usize;
    }

    if active {
        let di = (bi * n + n_row) * d + c;
        if comptime!(write_actor) {
            d_actor[di] = acc_a;
        }
        if comptime!(write_target) {
            d_target[di] = acc_t;
        }
    }
}

#[derive(Debug)]
struct WgpuGatherPairAddFwdOp {
    act_e: TensorIr,
    actor_e: TensorIr,
    target_e: TensorIr,
    actor_idx: TensorIr,
    target_idx: TensorIr,
    out: TensorIr,
}

impl Operation<WgpuRt> for WgpuGatherPairAddFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let act_e = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.act_e));
        let actor_e = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.actor_e));
        let target_e = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.target_e));
        let actor_idx = into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.actor_idx));
        let target_idx = into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.target_idx));

        let b = self.actor_e.shape[0];
        let n = self.actor_e.shape[1];
        let d = self.actor_e.shape[2];
        let a = self.act_e.shape[1];

        let out = empty_device_contiguous_dtype(
            act_e.client.clone(),
            act_e.device.clone(),
            self.out.shape.clone(),
            DType::F32,
        );
        if b > 0 && n > 0 && a > 0 && d > 0 {
            let cube_dim = CubeDim::new_1d(256);
            let cube_count = CubeCount::Static(a.div_ceil(8) as u32, b as u32, 1);
            unsafe {
                wgpu_gather_pair_add_fwd_w39a_kernel::launch_unchecked(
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
                );
            }
        }
        handles.register_float_tensor::<InnerWgpu>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct WgpuGatherPairAddBwdOp {
    d_out: TensorIr,
    actor_idx: TensorIr,
    target_idx: TensorIr,
    d_actor: Option<TensorIr>,
    d_target: Option<TensorIr>,
    n: usize,
}

impl Operation<WgpuRt> for WgpuGatherPairAddBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let d_out = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.d_out));
        let actor_idx = into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.actor_idx));
        let target_idx = into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.target_idx));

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
                    DType::F32,
                )
            })
        };
        let da_t = mk(&self.d_actor);
        let dt_t = mk(&self.d_target);

        if b > 0 && n > 0 && a > 0 && d > 0 && (da_t.is_some() || dt_t.is_some()) {
            let dummy = || {
                empty_device_contiguous_dtype(
                    d_out.client.clone(),
                    d_out.device.clone(),
                    Shape::from([1]),
                    DType::F32,
                )
            };
            let da_arg = da_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy().into_array_arg());
            let dt_arg = dt_t
                .as_ref()
                .map(|t| t.clone().into_array_arg())
                .unwrap_or_else(|| dummy().into_array_arg());
            let cube_dim = CubeDim::new_1d(256);
            let cube_count =
                CubeCount::Static(d.div_ceil(32) as u32, n.div_ceil(8) as u32, b as u32);
            let client = d_out.client.clone();
            unsafe {
                wgpu_gather_pair_add_bwd_w39a_kernel::launch_unchecked(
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
                );
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_actor, da_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_target, dt_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
    }
}

fn wgpu_gather_pair_add_fwd(
    act_e: FusionTensor<WgpuRt>,
    actor_e: FusionTensor<WgpuRt>,
    target_e: FusionTensor<WgpuRt>,
    actor_idx: FusionTensor<WgpuRt>,
    target_idx: FusionTensor<WgpuRt>,
) -> FusionTensor<WgpuRt> {
    let client = act_e.client.clone();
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
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, DType::F32);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_wgpu_gather_pair_add_fwd_w39a",
        &[
            act_ir.clone(),
            ae_ir.clone(),
            te_ir.clone(),
            ai_ir.clone(),
            ti_ir.clone(),
        ],
        std::slice::from_ref(&out_ir),
    ));
    let op = WgpuGatherPairAddFwdOp {
        act_e: act_ir,
        actor_e: ae_ir,
        target_e: te_ir,
        actor_idx: ai_ir,
        target_idx: ti_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

fn wgpu_gather_pair_add_bwd(
    d_out: FusionTensor<WgpuRt>,
    actor_idx: FusionTensor<WgpuRt>,
    target_idx: FusionTensor<WgpuRt>,
    n: usize,
    need_actor: bool,
    need_target: bool,
) -> (Option<FusionTensor<WgpuRt>>, Option<FusionTensor<WgpuRt>>) {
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
    let da_ir = need_actor
        .then(|| TensorIr::uninit(client.create_empty_handle(), e_shape.clone(), DType::F32));
    let dt_ir =
        need_target.then(|| TensorIr::uninit(client.create_empty_handle(), e_shape, DType::F32));
    let mut outputs = Vec::with_capacity(2);
    if let Some(ref t) = da_ir {
        outputs.push(t.clone());
    }
    if let Some(ref t) = dt_ir {
        outputs.push(t.clone());
    }
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_wgpu_gather_pair_add_bwd_w39a",
        &[dout_ir.clone(), ai_ir.clone(), ti_ir.clone()],
        &outputs,
    ));
    let op = WgpuGatherPairAddBwdOp {
        d_out: dout_ir,
        actor_idx: ai_ir,
        target_idx: ti_ir,
        d_actor: da_ir,
        d_target: dt_ir,
        n,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let da = if need_actor { outs.next() } else { None };
    let dt = if need_target { outs.next() } else { None };
    (da, dt)
}

#[derive(Debug)]
struct WgpuGatherPairAddBwd;

impl<BT: BoolElement> Backward<WgpuB<BT>, 3> for WgpuGatherPairAddBwd {
    type State = (usize, FusionTensor<WgpuRt>, FusionTensor<WgpuRt>);

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (n, actor_idx, target_idx) = ops.state;
        let d_out = grads.consume::<WgpuB<BT>>(&ops.node);
        let [p_act, p_actor, p_target] = ops.parents;
        if let Some(n_act) = p_act {
            grads.register::<WgpuB<BT>>(n_act.id, d_out.clone());
        }
        let need_actor = p_actor.is_some();
        let need_target = p_target.is_some();
        if !need_actor && !need_target {
            return;
        }
        let (da, dt) =
            wgpu_gather_pair_add_bwd(d_out, actor_idx, target_idx, n, need_actor, need_target);
        if let (Some(n_a), Some(g_a)) = (p_actor, da) {
            grads.register::<WgpuB<BT>>(n_a.id, g_a);
        }
        if let (Some(n_t), Some(g_t)) = (p_target, dt) {
            grads.register::<WgpuB<BT>>(n_t.id, g_t);
        }
    }
}

#[inline]
pub(crate) fn can_wgpu_fused_gather_pair_add<B: Backend>(
    device: &B::Device,
    b: usize,
    a: usize,
    n: usize,
    d: usize,
) -> bool {
    if !gather_pair_add_enabled() || !is_wgpu_backend::<B>() {
        return false;
    }
    let Some(wdev) = (device as &dyn Any).downcast_ref::<WgpuDevice>() else {
        return false;
    };
    WgpuKernelCaps::from_device(wdev).can_gather_pair_add(b, a, n, d, is_wgpu_autodiff::<B>())
}

fn dispatch_gather_pair_add_ad<B: Backend, BT: BoolElement>(
    act_e: Tensor<B, 3>,
    actor_e: Tensor<B, 3>,
    target_e: Tensor<B, 3>,
    actor_idx: Tensor<B, 2, BurnInt>,
    target_idx: Tensor<B, 2, BurnInt>,
    n: usize,
) -> Tensor<B, 3> {
    let act_w: Tensor<AdWgpu<BT>, 3> = try_cast(act_e).ok().unwrap();
    let ae_w: Tensor<AdWgpu<BT>, 3> = try_cast(actor_e).ok().unwrap();
    let te_w: Tensor<AdWgpu<BT>, 3> = try_cast(target_e).ok().unwrap();
    let ai_w: Tensor<AdWgpu<BT>, 2, BurnInt> = try_cast(actor_idx).ok().unwrap();
    let ti_w: Tensor<AdWgpu<BT>, 2, BurnInt> = try_cast(target_idx).ok().unwrap();

    let act_ad = act_w.into_primitive().tensor();
    let ae_ad = ae_w.into_primitive().tensor();
    let te_ad = te_w.into_primitive().tensor();
    let ai_p = ai_w.into_primitive();
    let ti_p = ti_w.into_primitive();

    let out_ad = match WgpuGatherPairAddBwd
        .prepare::<NoCheckpointing>([
            act_ad.node.clone(),
            ae_ad.node.clone(),
            te_ad.node.clone(),
        ])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => {
            let out = wgpu_gather_pair_add_fwd(
                act_ad.primitive,
                ae_ad.primitive,
                te_ad.primitive,
                ai_p.clone(),
                ti_p.clone(),
            );
            prep.finish((n, ai_p, ti_p), out)
        }
        OpsKind::UnTracked(prep) => {
            let out = wgpu_gather_pair_add_fwd(
                act_ad.primitive,
                ae_ad.primitive,
                te_ad.primitive,
                ai_p,
                ti_p,
            );
            prep.finish(out)
        }
    };
    let out_t = Tensor::<AdWgpu<BT>, 3>::from_primitive(TensorPrimitive::Float(out_ad));
    try_cast(out_t).ok().unwrap()
}

fn dispatch_gather_pair_add_plain<B: Backend, BT: BoolElement>(
    act_e: Tensor<B, 3>,
    actor_e: Tensor<B, 3>,
    target_e: Tensor<B, 3>,
    actor_idx: Tensor<B, 2, BurnInt>,
    target_idx: Tensor<B, 2, BurnInt>,
) -> Tensor<B, 3> {
    let act_w: Tensor<WgpuB<BT>, 3> = try_cast(act_e).ok().unwrap();
    let ae_w: Tensor<WgpuB<BT>, 3> = try_cast(actor_e).ok().unwrap();
    let te_w: Tensor<WgpuB<BT>, 3> = try_cast(target_e).ok().unwrap();
    let ai_w: Tensor<WgpuB<BT>, 2, BurnInt> = try_cast(actor_idx).ok().unwrap();
    let ti_w: Tensor<WgpuB<BT>, 2, BurnInt> = try_cast(target_idx).ok().unwrap();

    let out = wgpu_gather_pair_add_fwd(
        act_w.into_primitive().tensor(),
        ae_w.into_primitive().tensor(),
        te_w.into_primitive().tensor(),
        ai_w.into_primitive(),
        ti_w.into_primitive(),
    );
    let out_t = Tensor::<WgpuB<BT>, 3>::from_primitive(TensorPrimitive::Float(out));
    try_cast(out_t).ok().unwrap()
}

/// Wave 39A portable WGPU FP32 `act_e + gather(actor_e, actor_idx) + gather(target_e, target_idx)`.
/// Eliminates the two 128^3-padded one-hot gather GEMMs in WGPU Autodiff policy head.
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_wgpu_fused_gather_pair_add<B: Backend>(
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
    let [b, a, d] = act_e.dims();
    let [ba, n, da] = actor_e.dims();
    let valid = can_wgpu_fused_gather_pair_add::<B>(&act_e.device(), b, a, n, d)
        && ba == b
        && da == d
        && target_e.dims() == [b, n, d]
        && actor_idx.dims() == [b, a]
        && target_idx.dims() == [b, a]
        && act_e.dtype() == DType::F32
        && actor_e.dtype() == DType::F32
        && target_e.dtype() == DType::F32
        && actor_idx.dtype() == DType::I32
        && target_idx.dtype() == DType::I32;
    if !valid {
        return Err((act_e, actor_e, target_e, actor_idx, target_idx));
    }

    if TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>() {
        Ok(dispatch_gather_pair_add_ad::<B, u32>(
            act_e, actor_e, target_e, actor_idx, target_idx, n,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>() {
        Ok(dispatch_gather_pair_add_ad::<B, u8>(
            act_e, actor_e, target_e, actor_idx, target_idx, n,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_gather_pair_add_plain::<B, u32>(
            act_e, actor_e, target_e, actor_idx, target_idx,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_gather_pair_add_plain::<B, u8>(
            act_e, actor_e, target_e, actor_idx, target_idx,
        ))
    } else {
        Err((act_e, actor_e, target_e, actor_idx, target_idx))
    }
}

// ============================================================================
// Kernel #5 (Wave 39A Part A1): Portable FP32 hd=32, A/N<=64 Rectangular Policy Cross-Attention
//   Q: [B, A, H*32], K: [B, N, H*32], V: [B, N, H*32], pad_penalty: [B, N] -> ctx: [B, A, H*32]
//   - Reuses Wave 38A 8x32 workgroup layout & 1D SharedMemory binary tree reductions.
//   - Separate Q/K/V, rectangular A != N, no PairBias/histogram, independent dQ/dK/dV.
//   - Bit-aligned `dot * scale + pad` order between forward LSE and backward recomputation.
//   - 16 KiB WebGPU SMEM floor (BK=32 2-tile online softmax) + 48 KiB Vulkan single-tile BK=64.
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_policy_cross_attn_fwd_w39a_kernel(
    q: &Array<f32>,
    k: &Array<f32>,
    v: &Array<f32>,
    pad_penalty: &Array<f32>,
    out: &mut Array<f32>,
    lse_out: &mut Array<f32>,
    scale: f32,
    a_u32: u32,
    n_u32: u32,
    n_heads_u32: u32,
    #[comptime] save_lse: bool,
    #[comptime] bk_mode: u32,
    #[comptime] single_kv_tile: bool,
) {
    let tid = UNIT_POS_X as usize;
    let row_g = tid >> 5usize;
    let lane = tid & 31usize;
    let head_idx = CUBE_POS_X as usize;
    let batch_idx = CUBE_POS_Y as usize;
    let a = a_u32 as usize;
    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let bh_idx = batch_idx * n_heads + head_idx;

    let bk_size = comptime!(if bk_mode == 0 {
        16usize
    } else if bk_mode == 1 {
        32usize
    } else {
        64usize
    });

    let mut s_k = SharedMemory::<f32>::new(comptime!(bk_size * 32usize));
    let mut s_v = SharedMemory::<f32>::new(comptime!(bk_size * 32usize));
    let mut s_q = SharedMemory::<f32>::new(512usize);
    let mut s_p = SharedMemory::<f32>::new(comptime!(16usize * bk_size));
    let mut s_pad = SharedMemory::<f32>::new(64usize);

    let d_pol = n_heads * 32usize;
    let q_base = batch_idx * a * d_pol + head_idx * 32usize;
    let kv_base = batch_idx * n * d_pol + head_idx * 32usize;
    let pad_base = batch_idx * n;
    let lse_base = bh_idx * a * 2usize;

    let zero = f32::new(0.0f32);
    let one = f32::new(1.0f32);
    let neg_inf = f32::new(-3.4028234e38f32);

    if tid < n {
        s_pad[tid] = pad_penalty[pad_base + tid];
    }

    if comptime!(single_kv_tile) {
        let steps = comptime!(bk_size / 8usize);
        #[unroll]
        for step in 0..steps {
            let r = row_g + step * 8usize;
            let sm_idx = (r << 5usize) | (lane ^ (r & 31usize));
            if r < n {
                let r_off = kv_base + r * d_pol + lane;
                s_k[sm_idx] = k[r_off];
                s_v[sm_idx] = v[r_off];
            } else {
                s_k[sm_idx] = zero;
                s_v[sm_idx] = zero;
            }
        }
    }

    sync_cube();

    let k_lane = if comptime!(bk_mode == 0) {
        lane & 15usize
    } else {
        lane
    };
    let k_row0 = k_lane << 5usize;
    let k_row1 = (lane + 32usize) << 5usize;
    let q0_sm = row_g << 5usize;
    let q1_sm = (row_g + 8usize) << 5usize;
    let sp_off0 = row_g * bk_size;
    let sp_off1 = (row_g + 8usize) * bk_size;

    let mut q_start = 0usize;
    while q_start < a {
        let i0 = q_start + row_g;
        let i1 = q_start + row_g + 8usize;
        let active0 = i0 < a;
        let active1 = i1 < a;

        let mut q0_reg = zero;
        if active0 {
            q0_reg = q[q_base + i0 * d_pol + lane];
        }
        let mut q1_reg = zero;
        if active1 {
            q1_reg = q[q_base + i1 * d_pol + lane];
        }

        let mut o0_d = zero;
        let mut o1_d = zero;
        let mut m0 = neg_inf;
        let mut m1 = neg_inf;
        let mut l0 = zero;
        let mut l1 = zero;

        let mut kv_start = 0usize;
        while kv_start < n {
            s_q[q0_sm + lane] = q0_reg;
            s_q[q1_sm + lane] = q1_reg;

            if comptime!(!single_kv_tile) {
                #[unroll]
                for step in 0usize..4usize {
                    let r = row_g + step * 8usize;
                    let r_glob = kv_start + r;
                    let sm_idx = (r << 5usize) | (lane ^ r);
                    if r_glob < n {
                        let r_off = kv_base + r_glob * d_pol + lane;
                        s_k[sm_idx] = k[r_off];
                        s_v[sm_idx] = v[r_off];
                    } else {
                        s_k[sm_idx] = zero;
                        s_v[sm_idx] = zero;
                    }
                }
            }

            sync_cube();

            let j0 = kv_start + lane;
            let b0 = if comptime!(bk_mode == 0) {
                lane < 16usize && j0 < n
            } else {
                j0 < n
            };
            let j1 = lane + 32usize;
            let b1 = comptime!(bk_mode == 2) && j1 < n;

            let mut acc0_0 = zero;
            let mut acc1_0 = zero;
            let mut acc0_1 = zero;
            let mut acc1_1 = zero;
            #[unroll]
            for d in 0usize..32usize {
                let q0v = s_q[q0_sm + d];
                let q1v = s_q[q1_sm + d];
                let c_swiz = d ^ k_lane;
                let k0 = s_k[k_row0 | c_swiz];
                acc0_0 += q0v * k0;
                acc1_0 += q1v * k0;
                if comptime!(bk_mode == 2) {
                    let k1 = s_k[k_row1 | c_swiz];
                    acc0_1 += q0v * k1;
                    acc1_1 += q1v * k1;
                }
            }

            let mut s0_0 = neg_inf;
            if active0 && b0 {
                s0_0 = acc0_0 * scale + s_pad[j0];
            }
            let mut s1_0 = neg_inf;
            if active1 && b0 {
                s1_0 = acc1_0 * scale + s_pad[j0];
            }

            let mut s0_1 = neg_inf;
            let mut s1_1 = neg_inf;
            if comptime!(bk_mode == 2) {
                if active0 && b1 {
                    s0_1 = acc0_1 * scale + s_pad[j1];
                }
                if active1 && b1 {
                    s1_1 = acc1_1 * scale + s_pad[j1];
                }
            }

            sync_cube();

            let v0 = if comptime!(bk_mode == 2) {
                s0_0.max(s0_1)
            } else {
                s0_0
            };
            let v1 = if comptime!(bk_mode == 2) {
                s1_0.max(s1_1)
            } else {
                s1_0
            };
            s_q[tid] = v0;
            s_q[256usize + tid] = v1;
            sync_cube();

            #[unroll]
            for shift in 0u32..5u32 {
                let stride = comptime!(16usize >> shift);
                if lane < stride {
                    s_q[tid] = s_q[tid].max(s_q[tid + stride]);
                    s_q[256usize + tid] = s_q[256usize + tid].max(s_q[256usize + tid + stride]);
                }
                sync_cube();
            }

            let mt0 = s_q[q0_sm];
            let mt1 = s_q[256usize + q0_sm];
            sync_cube();

            if comptime!(single_kv_tile) {
                m0 = mt0;
                m1 = mt1;
            } else {
                let m0_new = m0.max(mt0);
                let m1_new = m1.max(mt1);
                let alpha0 = if kv_start == 0usize {
                    zero
                } else {
                    (m0 - m0_new).exp()
                };
                let alpha1 = if kv_start == 0usize {
                    zero
                } else {
                    (m1 - m1_new).exp()
                };
                m0 = m0_new;
                m1 = m1_new;
                l0 *= alpha0;
                l1 *= alpha1;
                o0_d *= alpha0;
                o1_d *= alpha1;
            }

            let mut e0_0 = zero;
            if active0 && b0 {
                e0_0 = (s0_0 - m0).exp();
            }
            let mut e1_0 = zero;
            if active1 && b0 {
                e1_0 = (s1_0 - m1).exp();
            }

            let mut e0_1 = zero;
            let mut e1_1 = zero;
            if comptime!(bk_mode == 2) {
                if active0 && b1 {
                    e0_1 = (s0_1 - m0).exp();
                }
                if active1 && b1 {
                    e1_1 = (s1_1 - m1).exp();
                }
            }

            if comptime!(bk_mode == 0) {
                if lane < 16usize {
                    s_p[sp_off0 + lane] = e0_0;
                    s_p[sp_off1 + lane] = e1_0;
                }
            } else if comptime!(bk_mode == 1) {
                s_p[sp_off0 + lane] = e0_0;
                s_p[sp_off1 + lane] = e1_0;
            } else {
                s_p[sp_off0 + lane] = e0_0;
                s_p[sp_off0 + lane + 32usize] = e0_1;
                s_p[sp_off1 + lane] = e1_0;
                s_p[sp_off1 + lane + 32usize] = e1_1;
            }

            s_q[tid] = if comptime!(bk_mode == 2) {
                e0_0 + e0_1
            } else {
                e0_0
            };
            s_q[256usize + tid] = if comptime!(bk_mode == 2) {
                e1_0 + e1_1
            } else {
                e1_0
            };
            sync_cube();

            #[unroll]
            for shift in 0u32..5u32 {
                let stride = comptime!(16usize >> shift);
                if lane < stride {
                    s_q[tid] = s_q[tid] + s_q[tid + stride];
                    s_q[256usize + tid] = s_q[256usize + tid] + s_q[256usize + tid + stride];
                }
                sync_cube();
            }

            l0 += s_q[q0_sm];
            l1 += s_q[256usize + q0_sm];

            let mut kv_len = n - kv_start;
            if kv_len > bk_size {
                kv_len = usize::new(bk_size as i64);
            }
            let mut j = 0usize;
            while j + 4usize <= kv_len {
                #[unroll]
                for u in 0usize..4usize {
                    let ju = j + u;
                    let v_jd = s_v[(ju << 5usize) | (lane ^ (ju & 31usize))];
                    o0_d += s_p[sp_off0 + ju] * v_jd;
                    o1_d += s_p[sp_off1 + ju] * v_jd;
                }
                j += 4usize;
            }
            while j < kv_len {
                let v_jd = s_v[(j << 5usize) | (lane ^ (j & 31usize))];
                o0_d += s_p[sp_off0 + j] * v_jd;
                o1_d += s_p[sp_off1 + j] * v_jd;
                j += 1usize;
            }

            sync_cube();
            kv_start += bk_size;
        }

        let inv_l0 = if l0 > zero { one / l0 } else { zero };
        let inv_l1 = if l1 > zero { one / l1 } else { zero };
        if active0 {
            out[q_base + i0 * d_pol + lane] = o0_d * inv_l0;
        }
        if active1 {
            out[q_base + i1 * d_pol + lane] = o1_d * inv_l1;
        }
        if comptime!(save_lse) {
            if lane == 0usize {
                if active0 {
                    let idx0 = lse_base + i0 * 2usize;
                    lse_out[idx0] = m0;
                    lse_out[idx0 + 1usize] = inv_l0;
                }
                if active1 {
                    let idx1 = lse_base + i1 * 2usize;
                    lse_out[idx1] = m1;
                    lse_out[idx1 + 1usize] = inv_l1;
                }
            }
        }

        q_start += 16usize;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_policy_cross_attn_bwd_w39a_kernel(
    q: &Array<f32>,
    k: &Array<f32>,
    v: &Array<f32>,
    pad_penalty: &Array<f32>,
    out: &Array<f32>,
    lse: &Array<f32>,
    d_out: &Array<f32>,
    d_q: &mut Array<f32>,
    d_k: &mut Array<f32>,
    d_v: &mut Array<f32>,
    scale: f32,
    a_u32: u32,
    n_u32: u32,
    n_heads_u32: u32,
    #[comptime] write_dq: bool,
    #[comptime] write_dk: bool,
    #[comptime] write_dv: bool,
) {
    let tid = UNIT_POS_X as usize;
    let row_g = tid >> 5usize;
    let lane = tid & 31usize;
    let head_idx = CUBE_POS_X as usize;
    let batch_idx = CUBE_POS_Y as usize;
    let a = a_u32 as usize;
    let n = n_u32 as usize;
    let n_heads = n_heads_u32 as usize;
    let bh_idx = batch_idx * n_heads + head_idx;

    let mut s_k = SharedMemory::<f32>::new(1024usize);
    let mut s_v = SharedMemory::<f32>::new(1024usize);
    let mut s_q = SharedMemory::<f32>::new(256usize);
    let mut s_do = SharedMemory::<f32>::new(256usize);
    let mut s_p = SharedMemory::<f32>::new(256usize);
    let mut s_ds = SharedMemory::<f32>::new(256usize);
    let mut s_pad = SharedMemory::<f32>::new(64usize);
    let mut s_di = SharedMemory::<f32>::new(64usize);

    let d_pol = n_heads * 32usize;
    let q_base = batch_idx * a * d_pol + head_idx * 32usize;
    let kv_base = batch_idx * n * d_pol + head_idx * 32usize;
    let pad_base = batch_idx * n;
    let lse_base = bh_idx * a * 2usize;

    let zero = f32::new(0.0f32);
    let q_sm_row = row_g << 5usize;
    let kv_sm_row = lane << 5usize;

    if tid < n {
        s_pad[tid] = pad_penalty[pad_base + tid];
    }

    let mut i_base = 0usize;
    while i_base < a {
        let i = i_base + row_g;
        let mut prod = zero;
        if i < a {
            let off = q_base + i * d_pol + lane;
            prod = out[off] * d_out[off];
        }
        s_p[tid] = prod;
        sync_cube();
        #[unroll]
        for shift in 0u32..5u32 {
            let stride = comptime!(16usize >> shift);
            if lane < stride {
                s_p[tid] = s_p[tid] + s_p[tid + stride];
            }
            sync_cube();
        }
        if lane == 0usize && i < a {
            s_di[i] = s_p[q_sm_row];
        }
        sync_cube();
        i_base += 8usize;
    }

    let mut kv_start = 0usize;
    while kv_start < n {
        #[unroll]
        for step in 0usize..4usize {
            let r = row_g + step * 8usize;
            let r_glob = kv_start + r;
            let sm_idx = (r << 5usize) | (lane ^ r);
            if r_glob < n {
                let r_off = kv_base + r_glob * d_pol + lane;
                s_k[sm_idx] = k[r_off];
                s_v[sm_idx] = v[r_off];
            } else {
                s_k[sm_idx] = zero;
                s_v[sm_idx] = zero;
            }
        }

        let mut dk0 = zero;
        let mut dk1 = zero;
        let mut dk2 = zero;
        let mut dk3 = zero;
        let mut dv0 = zero;
        let mut dv1 = zero;
        let mut dv2 = zero;
        let mut dv3 = zero;

        let mut kv_len = n - kv_start;
        if kv_len > 32usize {
            kv_len = usize::new(32i64);
        }
        let j = kv_start + lane;
        let active_j = j < n;

        sync_cube();

        let mut q_start = 0usize;
        while q_start < a {
            let i = q_start + row_g;
            let active_i = i < a;
            let slot = q_sm_row + lane;

            if active_i {
                let q_off = q_base + i * d_pol + lane;
                s_q[slot] = q[q_off];
                s_do[slot] = d_out[q_off];
            } else {
                s_q[slot] = zero;
                s_do[slot] = zero;
            }

            sync_cube();

            let mut s_acc = zero;
            let mut dp_acc = zero;
            #[unroll]
            for d in 0usize..32usize {
                let qv = s_q[q_sm_row + d];
                let dov = s_do[q_sm_row + d];
                let sm = kv_sm_row | (d ^ lane);
                s_acc += qv * s_k[sm];
                dp_acc += dov * s_v[sm];
            }

            let mut p_val = zero;
            let mut ds_val = zero;
            if active_i && active_j {
                let sc = s_acc * scale + s_pad[j];
                let lse_idx = lse_base + i * 2usize;
                let m_i = lse[lse_idx];
                let inv_l_i = lse[lse_idx + 1usize];
                p_val = (sc - m_i).exp() * inv_l_i;
                ds_val = p_val * (dp_acc - s_di[i]);
            }
            s_p[slot] = p_val;
            s_ds[slot] = ds_val;

            sync_cube();

            if comptime!(write_dk || write_dv) {
                let mut q_len = a - q_start;
                if q_len > 8usize {
                    q_len = usize::new(8i64);
                }
                let mut r = 0usize;
                while r < q_len {
                    let base_r = r << 5usize;
                    if comptime!(write_dk) {
                        let q_rd = s_q[base_r + lane];
                        dk0 += s_ds[base_r + row_g] * q_rd;
                        dk1 += s_ds[base_r + row_g + 8usize] * q_rd;
                        dk2 += s_ds[base_r + row_g + 16usize] * q_rd;
                        dk3 += s_ds[base_r + row_g + 24usize] * q_rd;
                    }
                    if comptime!(write_dv) {
                        let do_rd = s_do[base_r + lane];
                        dv0 += s_p[base_r + row_g] * do_rd;
                        dv1 += s_p[base_r + row_g + 8usize] * do_rd;
                        dv2 += s_p[base_r + row_g + 16usize] * do_rd;
                        dv3 += s_p[base_r + row_g + 24usize] * do_rd;
                    }
                    r += 1usize;
                }
            }

            if comptime!(write_dq) {
                if active_i {
                    let mut dq_p = zero;
                    let mut jl = 0usize;
                    while jl + 4usize <= kv_len {
                        #[unroll]
                        for u in 0usize..4usize {
                            let ju = jl + u;
                            dq_p += s_ds[q_sm_row + ju] * s_k[(ju << 5usize) | (lane ^ ju)];
                        }
                        jl += 4usize;
                    }
                    while jl < kv_len {
                        dq_p += s_ds[q_sm_row + jl] * s_k[(jl << 5usize) | (lane ^ jl)];
                        jl += 1usize;
                    }
                    let q_off = q_base + i * d_pol + lane;
                    if kv_start == 0usize {
                        d_q[q_off] = dq_p * scale;
                    } else {
                        d_q[q_off] = d_q[q_off] + dq_p * scale;
                    }
                }
            }

            sync_cube();
            q_start += 8usize;
        }

        if comptime!(write_dk || write_dv) {
            let j0 = kv_start + row_g;
            if j0 < n {
                let off0 = kv_base + j0 * d_pol + lane;
                if comptime!(write_dk) {
                    d_k[off0] = dk0 * scale;
                }
                if comptime!(write_dv) {
                    d_v[off0] = dv0;
                }
            }
            let j1 = kv_start + row_g + 8usize;
            if j1 < n {
                let off1 = kv_base + j1 * d_pol + lane;
                if comptime!(write_dk) {
                    d_k[off1] = dk1 * scale;
                }
                if comptime!(write_dv) {
                    d_v[off1] = dv1;
                }
            }
            let j2 = kv_start + row_g + 16usize;
            if j2 < n {
                let off2 = kv_base + j2 * d_pol + lane;
                if comptime!(write_dk) {
                    d_k[off2] = dk2 * scale;
                }
                if comptime!(write_dv) {
                    d_v[off2] = dv2;
                }
            }
            let j3 = kv_start + row_g + 24usize;
            if j3 < n {
                let off3 = kv_base + j3 * d_pol + lane;
                if comptime!(write_dk) {
                    d_k[off3] = dk3 * scale;
                }
                if comptime!(write_dv) {
                    d_v[off3] = dv3;
                }
            }
        }

        kv_start += 32usize;
    }
}

#[derive(Debug)]
struct WgpuPolicyCrossAttnFwdOp {
    q: TensorIr,
    k: TensorIr,
    v: TensorIr,
    pad_penalty: TensorIr,
    out: TensorIr,
    lse: Option<TensorIr>,
    scale: f32,
    n_heads: usize,
}

impl Operation<WgpuRt> for WgpuPolicyCrossAttnFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let q = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.q));
        let k = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.k));
        let v = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.v));
        let pad = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.pad_penalty));

        let batch = self.q.shape[0];
        let a = self.q.shape[1];
        let n = self.k.shape[1];

        let out = empty_device_contiguous_dtype(
            q.client.clone(),
            q.device.clone(),
            self.out.shape.clone(),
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

        if batch > 0 && self.n_heads > 0 && a > 0 && n > 0 {
            let save_lse = lse_tensor.is_some();
            let max_smem = WgpuKernelCaps::from_device(&q.device).max_compute_workgroup_storage_size;
            let bk_mode: u32 = if n <= 16 {
                0
            } else if n <= 32 || max_smem < W39A_XATTN_FWD_SMEM_BK64 {
                1
            } else {
                2
            };
            let single_kv_tile = bk_mode != 1 || n <= 32;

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

            let cube_dim = CubeDim::new_1d(256);
            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            unsafe {
                wgpu_policy_cross_attn_fwd_w39a_kernel::launch_unchecked(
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
                    bk_mode,
                    single_kv_tile,
                );
            }
        }

        handles.register_float_tensor::<InnerWgpu>(&self.out.id, out);
        if let (Some(ir), Some(t)) = (&self.lse, lse_tensor) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
    }
}

#[derive(Debug)]
struct WgpuPolicyCrossAttnBwdOp {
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

impl Operation<WgpuRt> for WgpuPolicyCrossAttnBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let q = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.q));
        let k = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.k));
        let v = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.v));
        let pad = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.pad_penalty));
        let out = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.out));
        let lse = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.lse));
        let d_out = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.d_out));

        let batch = self.q.shape[0];
        let a = self.q.shape[1];
        let n = self.k.shape[1];

        let mk = |ir: &Option<TensorIr>| {
            ir.as_ref().map(|t| {
                empty_device_contiguous_dtype(
                    q.client.clone(),
                    q.device.clone(),
                    t.shape.clone(),
                    DType::F32,
                )
            })
        };
        let dq_t = mk(&self.d_q);
        let dk_t = mk(&self.d_k);
        let dv_t = mk(&self.d_v);

        if batch > 0
            && self.n_heads > 0
            && a > 0
            && n > 0
            && (dq_t.is_some() || dk_t.is_some() || dv_t.is_some())
        {
            let dummy = || {
                empty_device_contiguous_dtype(
                    q.client.clone(),
                    q.device.clone(),
                    Shape::from([1]),
                    DType::F32,
                )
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

            let cube_dim = CubeDim::new_1d(256);
            let cube_count = CubeCount::Static(self.n_heads as u32, batch as u32, 1);
            let client = q.client.clone();
            unsafe {
                wgpu_policy_cross_attn_bwd_w39a_kernel::launch_unchecked(
                    &client,
                    cube_count,
                    cube_dim,
                    q.into_array_arg(),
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
                    dq_t.is_some(),
                    dk_t.is_some(),
                    dv_t.is_some(),
                );
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_q, dq_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_k, dk_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_v, dv_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
    }
}

fn wgpu_policy_cross_attn_fwd(
    q: FusionTensor<WgpuRt>,
    k: FusionTensor<WgpuRt>,
    v: FusionTensor<WgpuRt>,
    pad_penalty: FusionTensor<WgpuRt>,
    scale: f32,
    n_heads: usize,
    save_lse: bool,
) -> (FusionTensor<WgpuRt>, Option<FusionTensor<WgpuRt>>) {
    let client = q.client.clone();
    let batch = q.shape[0];
    let a = q.shape[1];
    let d_pol = n_heads * 32;
    let bh = batch * n_heads;

    let mut streams = OperationStreams::default();
    streams.tensor(&q);
    streams.tensor(&k);
    streams.tensor(&v);
    streams.tensor(&pad_penalty);

    let q_ir = q.into_ir();
    let k_ir = k.into_ir();
    let v_ir = v.into_ir();
    let pad_ir = pad_penalty.into_ir();
    let out_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::from([batch, a, d_pol]),
        DType::F32,
    );
    let lse_ir = save_lse.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([bh, a, 2]),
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
        "v4_wgpu_policy_cross_attn_fwd_w39a",
        &inputs,
        &outputs,
    ));
    let op = WgpuPolicyCrossAttnFwdOp {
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
fn wgpu_policy_cross_attn_bwd(
    q: FusionTensor<WgpuRt>,
    k: FusionTensor<WgpuRt>,
    v: FusionTensor<WgpuRt>,
    pad_penalty: FusionTensor<WgpuRt>,
    out: FusionTensor<WgpuRt>,
    lse: FusionTensor<WgpuRt>,
    d_out: FusionTensor<WgpuRt>,
    scale: f32,
    n_heads: usize,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
) -> (
    Option<FusionTensor<WgpuRt>>,
    Option<FusionTensor<WgpuRt>>,
    Option<FusionTensor<WgpuRt>>,
) {
    let client = q.client.clone();
    let q_shape = q.shape.clone();
    let k_shape = k.shape.clone();
    let v_shape = v.shape.clone();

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

    let dq_ir = need_dq.then(|| TensorIr::uninit(client.create_empty_handle(), q_shape, DType::F32));
    let dk_ir = need_dk.then(|| TensorIr::uninit(client.create_empty_handle(), k_shape, DType::F32));
    let dv_ir = need_dv.then(|| TensorIr::uninit(client.create_empty_handle(), v_shape, DType::F32));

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
        "v4_wgpu_policy_cross_attn_bwd_w39a",
        &inputs,
        &outputs,
    ));
    let op = WgpuPolicyCrossAttnBwdOp {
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

#[derive(Clone, Debug)]
struct WgpuPolicyCrossAttnState {
    q: FusionTensor<WgpuRt>,
    k: FusionTensor<WgpuRt>,
    v: FusionTensor<WgpuRt>,
    pad_penalty: FusionTensor<WgpuRt>,
    out: FusionTensor<WgpuRt>,
    lse: FusionTensor<WgpuRt>,
    scale: f32,
    n_heads: usize,
}

#[derive(Debug)]
struct WgpuPolicyCrossAttnBwd;

impl<BT: BoolElement> Backward<WgpuB<BT>, 3> for WgpuPolicyCrossAttnBwd {
    type State = WgpuPolicyCrossAttnState;

    fn backward(
        self,
        ops: Ops<Self::State, 3>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let st = ops.state;
        let d_out = grads.consume::<WgpuB<BT>>(&ops.node);
        let [p_q, p_k, p_v] = ops.parents;
        let need_dq = p_q.is_some();
        let need_dk = p_k.is_some();
        let need_dv = p_v.is_some();
        if !need_dq && !need_dk && !need_dv {
            return;
        }
        let (dq, dk, dv) = wgpu_policy_cross_attn_bwd(
            st.q,
            st.k,
            st.v,
            st.pad_penalty,
            st.out,
            st.lse,
            d_out,
            st.scale,
            st.n_heads,
            need_dq,
            need_dk,
            need_dv,
        );
        if let (Some(n), Some(g)) = (p_q, dq) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_k, dk) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_v, dv) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
    }
}

#[inline]
pub(crate) fn can_wgpu_fused_policy_cross_attn<B: Backend>(
    device: &B::Device,
    batch: usize,
    a: usize,
    n: usize,
    n_heads: usize,
    head_dim: usize,
) -> bool {
    if !policy_xattn_enabled() || !is_wgpu_backend::<B>() {
        return false;
    }
    let Some(wdev) = (device as &dyn Any).downcast_ref::<WgpuDevice>() else {
        return false;
    };
    WgpuKernelCaps::from_device(wdev).can_policy_cross_attn(
        batch,
        a,
        n,
        n_heads,
        head_dim,
        is_wgpu_autodiff::<B>(),
    )
}

fn dispatch_policy_cross_attn_ad<B: Backend, BT: BoolElement>(
    q: Tensor<B, 3>,
    k: Tensor<B, 3>,
    v: Tensor<B, 3>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    n_heads: usize,
) -> Tensor<B, 3> {
    let q_w: Tensor<AdWgpu<BT>, 3> = try_cast(q).ok().unwrap();
    let k_w: Tensor<AdWgpu<BT>, 3> = try_cast(k).ok().unwrap();
    let v_w: Tensor<AdWgpu<BT>, 3> = try_cast(v).ok().unwrap();
    let pad_w: Tensor<AdWgpu<BT>, 2> = try_cast(pad_penalty).ok().unwrap();

    let q_ad = q_w.into_primitive().tensor();
    let k_ad = k_w.into_primitive().tensor();
    let v_ad = v_w.into_primitive().tensor();
    let pad_p = pad_w.into_primitive().tensor().primitive;

    let out_ad = match WgpuPolicyCrossAttnBwd
        .prepare::<NoCheckpointing>([q_ad.node.clone(), k_ad.node.clone(), v_ad.node.clone()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => {
            let q_p = q_ad.primitive;
            let k_p = k_ad.primitive;
            let v_p = v_ad.primitive;
            let (out, lse) = wgpu_policy_cross_attn_fwd(
                q_p.clone(),
                k_p.clone(),
                v_p.clone(),
                pad_p.clone(),
                scale,
                n_heads,
                true,
            );
            let st = WgpuPolicyCrossAttnState {
                q: q_p,
                k: k_p,
                v: v_p,
                pad_penalty: pad_p,
                out: out.clone(),
                lse: lse.unwrap(),
                scale,
                n_heads,
            };
            prep.finish(st, out)
        }
        OpsKind::UnTracked(prep) => {
            let (out, _) = wgpu_policy_cross_attn_fwd(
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
    let out_t = Tensor::<AdWgpu<BT>, 3>::from_primitive(TensorPrimitive::Float(out_ad));
    try_cast(out_t).ok().unwrap()
}

fn dispatch_policy_cross_attn_plain<B: Backend, BT: BoolElement>(
    q: Tensor<B, 3>,
    k: Tensor<B, 3>,
    v: Tensor<B, 3>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    n_heads: usize,
) -> Tensor<B, 3> {
    let q_w: Tensor<WgpuB<BT>, 3> = try_cast(q).ok().unwrap();
    let k_w: Tensor<WgpuB<BT>, 3> = try_cast(k).ok().unwrap();
    let v_w: Tensor<WgpuB<BT>, 3> = try_cast(v).ok().unwrap();
    let pad_w: Tensor<WgpuB<BT>, 2> = try_cast(pad_penalty).ok().unwrap();

    let (out, _) = wgpu_policy_cross_attn_fwd(
        q_w.into_primitive().tensor(),
        k_w.into_primitive().tensor(),
        v_w.into_primitive().tensor(),
        pad_w.into_primitive().tensor(),
        scale,
        n_heads,
        false,
    );
    let out_t = Tensor::<WgpuB<BT>, 3>::from_primitive(TensorPrimitive::Float(out));
    try_cast(out_t).ok().unwrap()
}

/// Wave 39A portable WGPU FP32 rectangular Policy Cross-Attention (`hd=32, A/N<=64`).
/// Eliminates the two 128^3-padded policy cross-attention GEMMs on WGPU Autodiff.
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_wgpu_fused_policy_cross_attn<B: Backend>(
    q: Tensor<B, 3>,
    k: Tensor<B, 3>,
    v: Tensor<B, 3>,
    pad_penalty: Tensor<B, 2>,
    scale: f32,
    n_heads: usize,
) -> Result<Tensor<B, 3>, (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 2>)> {
    let [batch, a, dq] = q.dims();
    let [bk, n, dk] = k.dims();
    let d_pol = n_heads.saturating_mul(32);
    let valid = can_wgpu_fused_policy_cross_attn::<B>(&q.device(), batch, a, n, n_heads, 32)
        && bk == batch
        && dq == d_pol
        && dk == d_pol
        && v.dims() == [batch, n, d_pol]
        && pad_penalty.dims() == [batch, n]
        && q.dtype() == DType::F32
        && k.dtype() == DType::F32
        && v.dtype() == DType::F32
        && pad_penalty.dtype() == DType::F32;
    if !valid {
        return Err((q, k, v, pad_penalty));
    }

    if TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>() {
        Ok(dispatch_policy_cross_attn_ad::<B, u32>(
            q,
            k,
            v,
            pad_penalty,
            scale,
            n_heads,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>() {
        Ok(dispatch_policy_cross_attn_ad::<B, u8>(
            q,
            k,
            v,
            pad_penalty,
            scale,
            n_heads,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_policy_cross_attn_plain::<B, u32>(
            q,
            k,
            v,
            pad_penalty,
            scale,
            n_heads,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_policy_cross_attn_plain::<B, u8>(
            q,
            k,
            v,
            pad_penalty,
            scale,
            n_heads,
        ))
    } else {
        Err((q, k, v, pad_penalty))
    }
}

// ============================================================================
// Kernel #6 (Wave 39A Part A2): Portable Fused F32 `extract_row0` (`[B, N, D] -> [B, D]`)
//   - Backward accumulates directly into row 0 of an existing owned parent gradient (`can_mut()`),
//     or fuses zero-fill + row-0 write into a single pass when no prior parent gradient exists.
// ============================================================================

#[cube(launch_unchecked)]
fn wgpu_extract_row0_fwd_w39a_kernel<N: Size>(
    x: &Array<Vector<f32, N>>,
    out: &mut Array<Vector<f32, N>>,
    batch_u32: u32,
    n_u32: u32,
    d_vec_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let row = tid >> 5usize;
    let lane = tid & 31usize;
    let c = (CUBE_POS_X as usize) * 32usize + lane;
    let bi = (CUBE_POS_Y as usize) * 8usize + row;
    let b = batch_u32 as usize;
    let d_vec = d_vec_u32 as usize;
    if bi >= b || c >= d_vec {
        terminate!();
    }
    let dst = bi * d_vec + c;
    let src = bi * (n_u32 as usize) * d_vec + c;
    out[dst] = x[src];
}

#[cube(launch_unchecked)]
fn wgpu_extract_row0_bwd_add_w39a_kernel<N: Size>(
    dx: &mut Array<Vector<f32, N>>,
    dy: &Array<Vector<f32, N>>,
    batch_u32: u32,
    n_u32: u32,
    d_vec_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let row = tid >> 5usize;
    let lane = tid & 31usize;
    let c = (CUBE_POS_X as usize) * 32usize + lane;
    let bi = (CUBE_POS_Y as usize) * 8usize + row;
    let b = batch_u32 as usize;
    let d_vec = d_vec_u32 as usize;
    if bi >= b || c >= d_vec {
        terminate!();
    }
    let dy_idx = bi * d_vec + c;
    let dx_idx = bi * (n_u32 as usize) * d_vec + c;
    let a = dx[dx_idx];
    let g = dy[dy_idx];
    let vs = comptime!(a.size());
    let mut out = a;
    #[unroll]
    for k in 0..vs {
        out[k] = a[k] + g[k];
    }
    dx[dx_idx] = out;
}

#[cube(launch_unchecked)]
fn wgpu_extract_row0_bwd_zero_w39a_kernel<N: Size>(
    dy: &Array<Vector<f32, N>>,
    dx: &mut Array<Vector<f32, N>>,
    n_u32: u32,
    d_vec_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let row = tid >> 5usize;
    let lane = tid & 31usize;
    let c = (CUBE_POS_X as usize) * 32usize + lane;
    let ni = (CUBE_POS_Y as usize) * 8usize + row;
    let bi = CUBE_POS_Z as usize;
    let n = n_u32 as usize;
    let d_vec = d_vec_u32 as usize;
    if ni >= n || c >= d_vec {
        terminate!();
    }
    let dx_idx = (bi * n + ni) * d_vec + c;
    if ni == 0usize {
        dx[dx_idx] = dy[bi * d_vec + c];
    } else {
        dx[dx_idx] = Vector::<f32, N>::new(f32::new(0.0f32));
    }
}

#[derive(Debug)]
struct WgpuExtractRow0FwdOp {
    x: TensorIr,
    out: TensorIr,
}

impl Operation<WgpuRt> for WgpuExtractRow0FwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.x));
        let b = self.x.shape[0];
        let n = self.x.shape[1];
        let d = self.x.shape[2];

        let out = empty_device_contiguous_dtype(
            x.client.clone(),
            x.device.clone(),
            self.out.shape.clone(),
            DType::F32,
        );
        if b > 0 && n > 0 && d > 0 {
            let vec_size = pick_vec_size(d);
            let d_vec = d / vec_size as usize;
            let cube_dim = CubeDim::new_1d(256);
            let cube_count =
                CubeCount::Static(d_vec.div_ceil(32) as u32, b.div_ceil(8) as u32, 1);
            unsafe {
                wgpu_extract_row0_fwd_w39a_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    x.into_array_arg(),
                    out.clone().into_array_arg(),
                    b as u32,
                    n as u32,
                    d_vec as u32,
                );
            }
        }
        handles.register_float_tensor::<InnerWgpu>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct WgpuExtractRow0BwdAddOp {
    dx_prev: TensorIr,
    dy: TensorIr,
    out: TensorIr,
}

impl Operation<WgpuRt> for WgpuExtractRow0BwdAddOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let dx_raw = handles.get_float_tensor::<InnerWgpu>(&self.dx_prev);
        let dy = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.dy));
        let dx = take_owned_contiguous(dx_raw);

        let b = self.dx_prev.shape[0];
        let n = self.dx_prev.shape[1];
        let d = self.dx_prev.shape[2];

        if b > 0 && n > 0 && d > 0 {
            let vec_size = pick_vec_size(d);
            let d_vec = d / vec_size as usize;
            let cube_dim = CubeDim::new_1d(256);
            let cube_count =
                CubeCount::Static(d_vec.div_ceil(32) as u32, b.div_ceil(8) as u32, 1);
            unsafe {
                wgpu_extract_row0_bwd_add_w39a_kernel::launch_unchecked(
                    &dx.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    dx.clone().into_array_arg(),
                    dy.into_array_arg(),
                    b as u32,
                    n as u32,
                    d_vec as u32,
                );
            }
        }
        handles.register_float_tensor::<InnerWgpu>(&self.out.id, dx);
    }
}

#[derive(Debug)]
struct WgpuExtractRow0BwdZeroOp {
    dy: TensorIr,
    out: TensorIr,
}

impl Operation<WgpuRt> for WgpuExtractRow0BwdZeroOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let dy = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.dy));
        let b = self.out.shape[0];
        let n = self.out.shape[1];
        let d = self.out.shape[2];

        let out = empty_device_contiguous_dtype(
            dy.client.clone(),
            dy.device.clone(),
            self.out.shape.clone(),
            DType::F32,
        );
        if b > 0 && n > 0 && d > 0 {
            let vec_size = pick_vec_size(d);
            let d_vec = d / vec_size as usize;
            let cube_dim = CubeDim::new_1d(256);
            let cube_count =
                CubeCount::Static(d_vec.div_ceil(32) as u32, n.div_ceil(8) as u32, b as u32);
            unsafe {
                wgpu_extract_row0_bwd_zero_w39a_kernel::launch_unchecked(
                    &out.client,
                    cube_count,
                    cube_dim,
                    vec_size,
                    dy.into_array_arg(),
                    out.clone().into_array_arg(),
                    n as u32,
                    d_vec as u32,
                );
            }
        }
        handles.register_float_tensor::<InnerWgpu>(&self.out.id, out);
    }
}

fn wgpu_extract_row0_fwd(x: FusionTensor<WgpuRt>) -> FusionTensor<WgpuRt> {
    let client = x.client.clone();
    let b = x.shape[0];
    let d = x.shape[2];
    let mut streams = OperationStreams::default();
    streams.tensor(&x);
    let x_ir = x.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), Shape::from([b, d]), DType::F32);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_wgpu_extract_row0_fwd_w39a",
        std::slice::from_ref(&x_ir),
        std::slice::from_ref(&out_ir),
    ));
    let op = WgpuExtractRow0FwdOp {
        x: x_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

fn wgpu_extract_row0_bwd_add(
    dx_prev: FusionTensor<WgpuRt>,
    dy: FusionTensor<WgpuRt>,
) -> FusionTensor<WgpuRt> {
    let client = dx_prev.client.clone();
    let shape = dx_prev.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&dx_prev);
    streams.tensor(&dy);
    let dx_ir = dx_prev.into_ir();
    let dy_ir = dy.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_wgpu_extract_row0_bwd_add_w39a",
        &[dx_ir.clone(), dy_ir.clone()],
        std::slice::from_ref(&out_ir),
    ));
    let op = WgpuExtractRow0BwdAddOp {
        dx_prev: dx_ir,
        dy: dy_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

fn wgpu_extract_row0_bwd_zero(dy: FusionTensor<WgpuRt>, n: usize) -> FusionTensor<WgpuRt> {
    let client = dy.client.clone();
    let b = dy.shape[0];
    let d = dy.shape[1];
    let mut streams = OperationStreams::default();
    streams.tensor(&dy);
    let dy_ir = dy.into_ir();
    let out_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::from([b, n, d]),
        DType::F32,
    );
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_wgpu_extract_row0_bwd_zero_w39a",
        std::slice::from_ref(&dy_ir),
        std::slice::from_ref(&out_ir),
    ));
    let op = WgpuExtractRow0BwdZeroOp {
        dy: dy_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

#[derive(Debug)]
struct WgpuExtractRow0Bwd;

impl<BT: BoolElement> Backward<WgpuB<BT>, 1> for WgpuExtractRow0Bwd {
    type State = usize;

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let n = ops.state;
        let dy = grads.consume::<WgpuB<BT>>(&ops.node);
        let [parent] = ops.parents;
        if let Some(node) = parent {
            let existing = {
                let mut probe = AdWgpuFloat::<BT>::new(dy.clone());
                probe.node = node.clone();
                grads.remove::<WgpuB<BT>>(&probe)
            };
            let dx = match existing {
                Some(dx_prev) => wgpu_extract_row0_bwd_add(dx_prev, dy),
                None => wgpu_extract_row0_bwd_zero(dy, n),
            };
            grads.register::<WgpuB<BT>>(node.id, dx);
        }
    }
}

fn dispatch_extract_row0_ad<B: Backend, BT: BoolElement>(x: Tensor<B, 3>, n: usize) -> Tensor<B, 2> {
    let x_w: Tensor<AdWgpu<BT>, 3> = try_cast(x).ok().unwrap();
    let x_ad = x_w.into_primitive().tensor();
    let out_ad = match WgpuExtractRow0Bwd
        .prepare::<NoCheckpointing>([x_ad.node.clone()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => {
            let out = wgpu_extract_row0_fwd(x_ad.primitive);
            prep.finish(n, out)
        }
        OpsKind::UnTracked(prep) => {
            let out = wgpu_extract_row0_fwd(x_ad.primitive);
            prep.finish(out)
        }
    };
    let out_t = Tensor::<AdWgpu<BT>, 2>::from_primitive(TensorPrimitive::Float(out_ad));
    try_cast(out_t).ok().unwrap()
}

fn dispatch_extract_row0_plain<B: Backend, BT: BoolElement>(x: Tensor<B, 3>) -> Tensor<B, 2> {
    let x_w: Tensor<WgpuB<BT>, 3> = try_cast(x).ok().unwrap();
    let out = wgpu_extract_row0_fwd(x_w.into_primitive().tensor());
    let out_t = Tensor::<WgpuB<BT>, 2>::from_primitive(TensorPrimitive::Float(out));
    try_cast(out_t).ok().unwrap()
}

/// Wave 39A Part A2 portable WGPU FP32 row-0 extraction `[B, N, D] -> [B, D]`.
#[inline]
pub(crate) fn try_wgpu_fused_extract_row0<B: Backend>(
    x: Tensor<B, 3>,
) -> Result<Tensor<B, 2>, Tensor<B, 3>> {
    if !row0_smolgen_enabled() || !is_wgpu_backend::<B>() {
        return Err(x);
    }
    let [b, n, d] = x.dims();
    if x.dtype() != DType::F32 {
        return Err(x);
    }
    let dev = x.device();
    let Some(wdev) = (&dev as &dyn Any).downcast_ref::<WgpuDevice>() else {
        return Err(x);
    };
    if !WgpuKernelCaps::from_device(wdev).can_extract_row0(b, n, d, is_wgpu_autodiff::<B>()) {
        return Err(x);
    }

    if TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>() {
        Ok(dispatch_extract_row0_ad::<B, u32>(x, n))
    } else if TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>() {
        Ok(dispatch_extract_row0_ad::<B, u8>(x, n))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_extract_row0_plain::<B, u32>(x))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_extract_row0_plain::<B, u8>(x))
    } else {
        Err(x)
    }
}

// ============================================================================
// Kernel #7 (Wave 39A Part A2): Portable Fused F32 Smolgen Gate + Dual-Basis Blend
//   ab: [B, 2*H], w1: [1, H, pb], w2: [1, H, pb] -> w_eff: [B, H, pb]
//   w_eff[b, h, p] = w1[0, h, p] * (1 + 0.5*tanh(alpha)) + w2[0, h, p] * (0.5*tanh(beta))
//   - 100% wave-agnostic: 1D SharedMemory tree reductions + uniform sync_cube(), ZERO plane_sum.
// ============================================================================

#[cube(launch_unchecked)]
fn wgpu_smolgen_blend_fwd_w39a_kernel(
    ab: &Array<f32>,
    w1: &Array<f32>,
    w2: &Array<f32>,
    out: &mut Array<f32>,
    batch_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let row = tid >> 5usize;
    let lane = tid & 31usize;
    let bi = (CUBE_POS_Y as usize) * 8usize + row;
    let h = CUBE_POS_X as usize;
    let b = batch_u32 as usize;
    if bi >= b {
        terminate!();
    }
    let nh = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let ab_base = bi * 2usize * nh;
    let alpha = ab[ab_base + h];
    let beta = ab[ab_base + nh + h];
    let g1 = alpha.tanh() * f32::new(0.5f32) + f32::new(1.0f32);
    let g2 = beta.tanh() * f32::new(0.5f32);

    let w_base = h * pb;
    let o_base = (bi * nh + h) * pb;
    let mut p = lane;
    while p < pb {
        out[o_base + p] = w1[w_base + p] * g1 + w2[w_base + p] * g2;
        p += 32usize;
    }
}

#[cube(launch_unchecked)]
fn wgpu_smolgen_blend_bwd_ab_w39a_kernel(
    ab: &Array<f32>,
    w1: &Array<f32>,
    w2: &Array<f32>,
    d_weff: &Array<f32>,
    d_ab: &mut Array<f32>,
    batch_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
) {
    let tid = UNIT_POS_X as usize;
    let row = tid >> 5usize;
    let lane = tid & 31usize;
    let bi = (CUBE_POS_Y as usize) * 8usize + row;
    let h = CUBE_POS_X as usize;
    let b = batch_u32 as usize;
    let nh = n_heads_u32 as usize;
    let pb = pb_u32 as usize;
    let active = bi < b;

    let mut s1 = f32::new(0.0f32);
    let mut s2 = f32::new(0.0f32);
    if active {
        let w_base = h * pb;
        let o_base = (bi * nh + h) * pb;
        let mut p = lane;
        while p < pb {
            let dw = d_weff[o_base + p];
            s1 += dw * w1[w_base + p];
            s2 += dw * w2[w_base + p];
            p += 32usize;
        }
    }

    let mut sm1 = SharedMemory::<f32>::new(256usize);
    let mut sm2 = SharedMemory::<f32>::new(256usize);
    sm1[tid] = s1;
    sm2[tid] = s2;
    sync_cube();

    #[unroll]
    for shift in 0u32..5u32 {
        let stride = comptime!(16usize >> shift);
        if lane < stride {
            sm1[tid] = sm1[tid] + sm1[tid + stride];
            sm2[tid] = sm2[tid] + sm2[tid + stride];
        }
        sync_cube();
    }

    if active && lane == 0usize {
        let row_sm = row << 5usize;
        let dg1 = sm1[row_sm];
        let dg2 = sm2[row_sm];
        let ab_base = bi * 2usize * nh;
        let t1 = ab[ab_base + h].tanh();
        let t2 = ab[ab_base + nh + h].tanh();
        let half = f32::new(0.5f32);
        let one = f32::new(1.0f32);
        d_ab[ab_base + h] = dg1 * half * (one - t1 * t1);
        d_ab[ab_base + nh + h] = dg2 * half * (one - t2 * t2);
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_smolgen_blend_bwd_w_w39a_kernel(
    ab: &Array<f32>,
    d_weff: &Array<f32>,
    d_w1: &mut Array<f32>,
    d_w2: &mut Array<f32>,
    batch_u32: u32,
    n_heads_u32: u32,
    pb_u32: u32,
    #[comptime] write_w1: bool,
    #[comptime] write_w2: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let b = batch_u32 as usize;
    let nh = n_heads_u32 as usize;
    let pb = pb_u32 as usize;

    let mut s1 = f32::new(0.0f32);
    let mut s2 = f32::new(0.0f32);
    let half = f32::new(0.5f32);
    let one = f32::new(1.0f32);

    let mut bi = tid;
    while bi < b {
        let dw = d_weff[(bi * nh + h) * pb + p];
        let ab_base = bi * 2usize * nh;
        if comptime!(write_w1) {
            let g1 = ab[ab_base + h].tanh() * half + one;
            s1 += dw * g1;
        }
        if comptime!(write_w2) {
            let g2 = ab[ab_base + nh + h].tanh() * half;
            s2 += dw * g2;
        }
        bi += 256usize;
    }

    let mut buf1 = SharedMemory::<f32>::new(256usize);
    let mut buf2 = SharedMemory::<f32>::new(256usize);
    buf1[tid] = s1;
    buf2[tid] = s2;
    sync_cube();

    #[unroll]
    for shift in 0u32..8u32 {
        let stride = comptime!(128usize >> shift);
        if tid < stride {
            if comptime!(write_w1) {
                buf1[tid] = buf1[tid] + buf1[tid + stride];
            }
            if comptime!(write_w2) {
                buf2[tid] = buf2[tid] + buf2[tid + stride];
            }
        }
        sync_cube();
    }

    if tid == 0usize {
        let w_idx = h * pb + p;
        if comptime!(write_w1) {
            d_w1[w_idx] = buf1[0usize];
        }
        if comptime!(write_w2) {
            d_w2[w_idx] = buf2[0usize];
        }
    }
}

#[derive(Debug)]
struct WgpuSmolgenBlendFwdOp {
    ab: TensorIr,
    w1: TensorIr,
    w2: TensorIr,
    out: TensorIr,
}

impl Operation<WgpuRt> for WgpuSmolgenBlendFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let ab = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.ab));
        let w1 = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w1));
        let w2 = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w2));
        let b = self.ab.shape[0];
        let nh = self.w1.shape[1];
        let pb = self.w1.shape[2];

        let out = empty_device_contiguous_dtype(
            ab.client.clone(),
            ab.device.clone(),
            self.out.shape.clone(),
            DType::F32,
        );
        if b > 0 && nh > 0 && pb > 0 {
            let cube_dim = CubeDim::new_1d(256);
            let cube_count = CubeCount::Static(nh as u32, b.div_ceil(8) as u32, 1);
            unsafe {
                wgpu_smolgen_blend_fwd_w39a_kernel::launch_unchecked(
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
                );
            }
        }
        handles.register_float_tensor::<InnerWgpu>(&self.out.id, out);
    }
}

#[derive(Debug)]
struct WgpuSmolgenBlendBwdOp {
    ab: TensorIr,
    w1: TensorIr,
    w2: TensorIr,
    d_weff: TensorIr,
    d_ab: Option<TensorIr>,
    d_w1: Option<TensorIr>,
    d_w2: Option<TensorIr>,
}

impl Operation<WgpuRt> for WgpuSmolgenBlendBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let ab = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.ab));
        let w1 = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w1));
        let w2 = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w2));
        let d_weff = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.d_weff));
        let b = self.ab.shape[0];
        let nh = self.w1.shape[1];
        let pb = self.w1.shape[2];

        let mk = |ir: &Option<TensorIr>| {
            ir.as_ref().map(|t| {
                empty_device_contiguous_dtype(
                    ab.client.clone(),
                    ab.device.clone(),
                    t.shape.clone(),
                    DType::F32,
                )
            })
        };
        let d_ab_t = mk(&self.d_ab);
        let d_w1_t = mk(&self.d_w1);
        let d_w2_t = mk(&self.d_w2);

        if b > 0 && nh > 0 && pb > 0 {
            if let Some(ref dab) = d_ab_t {
                let cube_dim = CubeDim::new_1d(256);
                let cube_count = CubeCount::Static(nh as u32, b.div_ceil(8) as u32, 1);
                unsafe {
                    wgpu_smolgen_blend_bwd_ab_w39a_kernel::launch_unchecked(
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
                    );
                }
            }
            if d_w1_t.is_some() || d_w2_t.is_some() {
                let dummy = || {
                    empty_device_contiguous_dtype(
                        ab.client.clone(),
                        ab.device.clone(),
                        Shape::from([1]),
                        DType::F32,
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
                let cube_dim = CubeDim::new_1d(256);
                let cube_count = CubeCount::Static(pb as u32, nh as u32, 1);
                let client = ab.client.clone();
                unsafe {
                    wgpu_smolgen_blend_bwd_w_w39a_kernel::launch_unchecked(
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
                    );
                }
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_ab, d_ab_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_w1, d_w1_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_w2, d_w2_t) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
    }
}

fn wgpu_smolgen_blend_fwd(
    ab: FusionTensor<WgpuRt>,
    w1: FusionTensor<WgpuRt>,
    w2: FusionTensor<WgpuRt>,
) -> FusionTensor<WgpuRt> {
    let client = ab.client.clone();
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
    let out_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::from([b, nh, pb]),
        DType::F32,
    );
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_wgpu_smolgen_blend_fwd_w39a",
        &[ab_ir.clone(), w1_ir.clone(), w2_ir.clone()],
        std::slice::from_ref(&out_ir),
    ));
    let op = WgpuSmolgenBlendFwdOp {
        ab: ab_ir,
        w1: w1_ir,
        w2: w2_ir,
        out: out_ir,
    };
    client.register(streams, ir, op).pop().unwrap()
}

#[allow(clippy::type_complexity)]
fn wgpu_smolgen_blend_bwd(
    ab: FusionTensor<WgpuRt>,
    w1: FusionTensor<WgpuRt>,
    w2: FusionTensor<WgpuRt>,
    d_weff: FusionTensor<WgpuRt>,
    need_dab: bool,
    need_dw1: bool,
    need_dw2: bool,
) -> (
    Option<FusionTensor<WgpuRt>>,
    Option<FusionTensor<WgpuRt>>,
    Option<FusionTensor<WgpuRt>>,
) {
    let client = ab.client.clone();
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
    let dab_ir =
        need_dab.then(|| TensorIr::uninit(client.create_empty_handle(), ab_shape, DType::F32));
    let dw1_ir =
        need_dw1.then(|| TensorIr::uninit(client.create_empty_handle(), w1_shape, DType::F32));
    let dw2_ir =
        need_dw2.then(|| TensorIr::uninit(client.create_empty_handle(), w2_shape, DType::F32));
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
        "v4_wgpu_smolgen_blend_bwd_w39a",
        &[ab_ir.clone(), w1_ir.clone(), w2_ir.clone(), dw_ir.clone()],
        &outs_ir,
    ));
    let op = WgpuSmolgenBlendBwdOp {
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
struct WgpuSmolgenBlendBwd;

impl<BT: BoolElement> Backward<WgpuB<BT>, 3> for WgpuSmolgenBlendBwd {
    type State = (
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
        let (ab, w1, w2) = ops.state;
        let d_weff = grads.consume::<WgpuB<BT>>(&ops.node);
        let [p_ab, p_w1, p_w2] = ops.parents;
        let need_dab = p_ab.is_some();
        let need_dw1 = p_w1.is_some();
        let need_dw2 = p_w2.is_some();
        if !need_dab && !need_dw1 && !need_dw2 {
            return;
        }
        let (dab, dw1, dw2) =
            wgpu_smolgen_blend_bwd(ab, w1, w2, d_weff, need_dab, need_dw1, need_dw2);
        if let (Some(n), Some(g)) = (p_ab, dab) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_w1, dw1) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_w2, dw2) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
    }
}

fn dispatch_smolgen_blend_ad<B: Backend, BT: BoolElement>(
    ab: Tensor<B, 2>,
    w1: Tensor<B, 3>,
    w2: Tensor<B, 3>,
) -> Tensor<B, 3> {
    let ab_w: Tensor<AdWgpu<BT>, 2> = try_cast(ab).ok().unwrap();
    let w1_w: Tensor<AdWgpu<BT>, 3> = try_cast(w1).ok().unwrap();
    let w2_w: Tensor<AdWgpu<BT>, 3> = try_cast(w2).ok().unwrap();
    let ab_ad = ab_w.into_primitive().tensor();
    let w1_ad = w1_w.into_primitive().tensor();
    let w2_ad = w2_w.into_primitive().tensor();
    let out_ad = match WgpuSmolgenBlendBwd
        .prepare::<NoCheckpointing>([ab_ad.node.clone(), w1_ad.node.clone(), w2_ad.node.clone()])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => {
            let ab_p = ab_ad.primitive;
            let w1_p = w1_ad.primitive;
            let w2_p = w2_ad.primitive;
            let out = wgpu_smolgen_blend_fwd(ab_p.clone(), w1_p.clone(), w2_p.clone());
            prep.finish((ab_p, w1_p, w2_p), out)
        }
        OpsKind::UnTracked(prep) => {
            let out = wgpu_smolgen_blend_fwd(ab_ad.primitive, w1_ad.primitive, w2_ad.primitive);
            prep.finish(out)
        }
    };
    let out_t = Tensor::<AdWgpu<BT>, 3>::from_primitive(TensorPrimitive::Float(out_ad));
    try_cast(out_t).ok().unwrap()
}

fn dispatch_smolgen_blend_plain<B: Backend, BT: BoolElement>(
    ab: Tensor<B, 2>,
    w1: Tensor<B, 3>,
    w2: Tensor<B, 3>,
) -> Tensor<B, 3> {
    let ab_w: Tensor<WgpuB<BT>, 2> = try_cast(ab).ok().unwrap();
    let w1_w: Tensor<WgpuB<BT>, 3> = try_cast(w1).ok().unwrap();
    let w2_w: Tensor<WgpuB<BT>, 3> = try_cast(w2).ok().unwrap();
    let out = wgpu_smolgen_blend_fwd(
        ab_w.into_primitive().tensor(),
        w1_w.into_primitive().tensor(),
        w2_w.into_primitive().tensor(),
    );
    let out_t = Tensor::<WgpuB<BT>, 3>::from_primitive(TensorPrimitive::Float(out));
    try_cast(out_t).ok().unwrap()
}

/// Wave 39A Part A2 portable WGPU FP32 Smolgen gate + dual-basis blend.
#[inline]
#[allow(clippy::type_complexity)]
pub(crate) fn try_wgpu_fused_smolgen_blend<B: Backend>(
    ab: Tensor<B, 2>,
    w1: Tensor<B, 3>,
    w2: Tensor<B, 3>,
) -> Result<Tensor<B, 3>, (Tensor<B, 2>, Tensor<B, 3>, Tensor<B, 3>)> {
    if !row0_smolgen_enabled() || !is_wgpu_backend::<B>() {
        return Err((ab, w1, w2));
    }
    let [b, ab_dim] = ab.dims();
    let [b1, nh, pb] = w1.dims();
    if b == 0
        || nh == 0
        || pb == 0
        || b1 != 1
        || ab_dim != nh.saturating_mul(2)
        || w2.dims() != [1, nh, pb]
        || ab.dtype() != DType::F32
        || w1.dtype() != DType::F32
        || w2.dtype() != DType::F32
    {
        return Err((ab, w1, w2));
    }
    let dev = ab.device();
    let Some(wdev) = (&dev as &dyn Any).downcast_ref::<WgpuDevice>() else {
        return Err((ab, w1, w2));
    };
    if !WgpuKernelCaps::from_device(wdev).can_smolgen_blend(b, nh, pb, is_wgpu_autodiff::<B>()) {
        return Err((ab, w1, w2));
    }

    if TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>() {
        Ok(dispatch_smolgen_blend_ad::<B, u32>(ab, w1, w2))
    } else if TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>() {
        Ok(dispatch_smolgen_blend_ad::<B, u8>(ab, w1, w2))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_smolgen_blend_plain::<B, u32>(ab, w1, w2))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_smolgen_blend_plain::<B, u8>(ab, w1, w2))
    } else {
        Err((ab, w1, w2))
    }
}

// ============================================================================
// Wave 43A (Stage A0): Portable WGPU Sparse Grouped Expert GEMM + Fused Weighted SwiGLU
//   - 100% SPIR-V / WGSL safe: ZERO `plane_*` / subgroup assumptions, <= 16 KiB SMEM floor,
//     strictly uniform `sync_cube()` barriers, ZERO float atomics, ZERO host readbacks.
//   - Deterministic device permutation + compact tile schedule `(exp_k, global_m_base, rows)`.
//   - Grouped Gate+Up GEMM (`BM=64, BN_eff=64, BK=16`, `16x16` WG, `12.6 KiB` SMEM) with fused
//     `silu(gate) * up * perm_w` epilogue (eliminates `[T*top_k, 2*F]` & `[T, K, F]` buffers).
//   - Grouped Down GEMM (`BM=64, BN=64, BK=16`, `16x16` WG, `8.1 KiB` SMEM) + deterministic
//     ascending-slot unpermute+add (+ optional shared expert output).
// ============================================================================

#[cube(launch_unchecked)]
#[allow(clippy::eq_op)]
fn wgpu_moe_extract_topk_from_weights_w45b_kernel(
    weights: &Array<f32>,
    top_k_idx: &mut Array<i32>,
    top_k_weights: &mut Array<f32>,
    t_len: usize,
    k: usize,
    top_k: usize,
) {
    let stride = (CUBE_COUNT_X as usize) * 256usize;
    let mut t_idx = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    while t_idx < t_len {
        let row_base = t_idx * k;
        let out_base = t_idx * top_k;
        let mut slot = 0usize;
        let mut nan_val = f32::new(0.0f32);
        let mut j = 0usize;
        while j < k {
            let w = weights[row_base + j];
            let is_nan = w != w;
            if is_nan {
                nan_val = w;
            }
            if slot < top_k && (!(w == 0.0f32) || is_nan) {
                top_k_idx[out_base + slot] = j as i32;
                top_k_weights[out_base + slot] = w;
                slot += 1usize;
            }
            j += 1usize;
        }
        // Propagate any NaN routing weight (even if encountered after `top_k` positive slots)
        // identically to dense evaluation, while keeping legitimate zero/masked weights skipped.
        if nan_val != nan_val {
            if slot == 0usize {
                top_k_idx[out_base] = 0i32;
                top_k_weights[out_base] = nan_val;
                slot = 1usize;
            } else {
                top_k_weights[out_base] = nan_val;
            }
        }
        while slot < top_k {
            top_k_idx[out_base + slot] = -1i32;
            top_k_weights[out_base + slot] = 0.0f32;
            slot += 1usize;
        }
        t_idx += stride;
    }
}

/// Pass 1 of deterministic device permutation: counts per-expert active slots per 1024-token block.
/// `CubeDim::new_1d(64)`, SMEM = `8.25 KiB`, 0 `plane_*`, 0 atomics, strictly uniform barriers.
#[cube(launch_unchecked)]
#[allow(clippy::collapsible_if)]
fn wgpu_moe_sparse_count_blocks_w43a_kernel(
    top_k_idx: &Array<i32>,
    block_counts: &mut Array<u32>,
    t_len: usize,
    k: usize,
    top_k: usize,
) {
    let tid = UNIT_POS_X as usize;
    let block_id = CUBE_POS_X as usize;
    let mut s_cnt = SharedMemory::<u32>::new(comptime!(W43A_SCAN_THREADS * 32usize));
    let mut s_red = SharedMemory::<u32>::new(64usize);

    let mut k_base = 0usize;
    while k_base < k {
        let mut k_lim = k - k_base;
        if k_lim > 32usize {
            k_lim = 32usize;
        }

        let mut e = 0usize;
        while e < k_lim {
            s_cnt[tid * 32usize + e] = 0u32;
            e += 1usize;
        }

        let mut iter = 0usize;
        while iter < W43A_SCAN_ITERS {
            let t_idx = block_id * W43A_SCAN_CHUNK + iter * W43A_SCAN_THREADS + tid;
            if t_idx < t_len {
                let row_base = t_idx * top_k;
                let mut s = 0usize;
                while s < top_k {
                    let e_u = top_k_idx[row_base + s] as u32;
                    if e_u >= (k_base as u32) && e_u < ((k_base + k_lim) as u32) {
                        let e_loc = (e_u as usize) - k_base;
                        s_cnt[tid * 32usize + e_loc] += 1u32;
                    }
                    s += 1usize;
                }
            }
            iter += 1usize;
        }
        sync_cube();

        // Parallel 2-half reduction across the 64 thread rows for all `k_lim <= 32` experts.
        let e_loc = tid & 31usize;
        let half = tid >> 5usize;
        if e_loc < k_lim {
            let mut sum = 0u32;
            let row_start = half * 32usize;
            let mut r = 0usize;
            while r < 32usize {
                sum += s_cnt[(row_start + r) * 32usize + e_loc];
                r += 1usize;
            }
            s_red[half * 32usize + e_loc] = sum;
        }
        sync_cube();

        if tid < k_lim {
            block_counts[block_id * k + k_base + tid] = s_red[tid] + s_red[32usize + tid];
        }
        sync_cube();
        k_base += 32usize;
    }
}

/// Pass 2: computes global `block_offsets`, `expert_offsets [K+1]`, and compact `tile_table`
/// (`tile_table[0] = total_tiles`; entry `t` at `1 + 3*t` = `(exp_k, global_m_base, rows)`).
/// Single workgroup `CubeDim::new_1d(64)`, supports `K <= 64`, SMEM = `1 KiB`.
#[cube(launch_unchecked)]
fn wgpu_moe_sparse_prefix_tile_table_w43a_kernel(
    block_counts: &Array<u32>,
    block_offsets: &mut Array<u32>,
    expert_offsets: &mut Array<u32>,
    tile_table: &mut Array<u32>,
    num_blocks: usize,
    k: usize,
) {
    let tid = UNIT_POS_X as usize;
    let mut s_exp_cnt = SharedMemory::<u32>::new(64usize);
    let mut s_exp_off = SharedMemory::<u32>::new(64usize);
    let mut s_tile_cnt = SharedMemory::<u32>::new(64usize);
    let mut s_tile_off = SharedMemory::<u32>::new(64usize);

    if tid < k {
        let mut running = 0u32;
        let mut b = 0usize;
        while b < num_blocks {
            let idx = b * k + tid;
            let c = block_counts[idx];
            block_offsets[idx] = running;
            running += c;
            b += 1usize;
        }
        s_exp_cnt[tid] = running;
        s_tile_cnt[tid] = (running + 63u32) >> 6u32;
    }
    sync_cube();

    if tid == 0usize {
        let mut acc_e = 0u32;
        let mut acc_t = 0u32;
        let mut j = 0usize;
        while j < k {
            s_exp_off[j] = acc_e;
            s_tile_off[j] = acc_t;
            acc_e += s_exp_cnt[j];
            acc_t += s_tile_cnt[j];
            j += 1usize;
        }
        expert_offsets[k] = acc_e;
        tile_table[0] = acc_t;
    }
    sync_cube();

    if tid < k {
        let base_e = s_exp_off[tid];
        expert_offsets[tid] = base_e;
        let mut b = 0usize;
        while b < num_blocks {
            let idx = b * k + tid;
            block_offsets[idx] += base_e;
            b += 1usize;
        }
        let t_start = s_tile_off[tid];
        let t_cnt = s_tile_cnt[tid];
        let e_cnt = s_exp_cnt[tid];
        let mut lt = 0u32;
        while lt < t_cnt {
            let gtile = (t_start + lt) as usize;
            let local_m = lt * 64u32;
            let mut rows = e_cnt - local_m;
            if rows > 64u32 {
                rows = 64u32;
            }
            let moff = 1usize + gtile * 3usize;
            tile_table[moff] = tid as u32;
            tile_table[moff + 1usize] = base_e + local_m;
            tile_table[moff + 2usize] = rows;
            lt += 1u32;
        }
    }
}

/// Pass 3: deterministic stable scatter into `perm_tok`, `perm_w`, and `tok_pos` (sentinel
/// `0xFFFF_FFFF` for masked/invalid slots). `CubeDim::new_1d(64)`, SMEM = `8.125 KiB`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_moe_sparse_scatter_index_w43a_kernel(
    top_k_idx: &Array<i32>,
    top_k_weights: &Array<f32>,
    block_offsets: &Array<u32>,
    perm_tok: &mut Array<u32>,
    perm_w: &mut Array<f32>,
    tok_pos: &mut Array<u32>,
    t_len: usize,
    k: usize,
    top_k: usize,
) {
    let tid = UNIT_POS_X as usize;
    let block_id = CUBE_POS_X as usize;
    let mut s_base = SharedMemory::<u32>::new(32usize);
    let mut s_scan = SharedMemory::<u32>::new(comptime!(W43A_SCAN_THREADS * 32usize));

    let mut k_base = 0usize;
    while k_base < k {
        let mut k_lim = k - k_base;
        if k_lim > 32usize {
            k_lim = 32usize;
        }
        if tid < k_lim {
            s_base[tid] = block_offsets[block_id * k + k_base + tid];
        }
        sync_cube();

        let mut iter = 0usize;
        while iter < W43A_SCAN_ITERS {
            let t_idx = block_id * W43A_SCAN_CHUNK + iter * W43A_SCAN_THREADS + tid;
            let mut e = 0usize;
            while e < k_lim {
                s_scan[tid * 32usize + e] = 0u32;
                e += 1usize;
            }
            if t_idx < t_len {
                let row_base = t_idx * top_k;
                let mut s = 0usize;
                while s < top_k {
                    let e_u = top_k_idx[row_base + s] as u32;
                    if e_u >= (k_base as u32) && e_u < ((k_base + k_lim) as u32) {
                        let e_loc = (e_u as usize) - k_base;
                        s_scan[tid * 32usize + e_loc] += 1u32;
                    } else if k_base == 0usize && e_u >= (k as u32) {
                        tok_pos[row_base + s] = 0xFFFF_FFFFu32;
                    }
                    s += 1usize;
                }
            }
            sync_cube();

            // Exclusive prefix scan across 64 threads for each active expert in parallel
            // (stride-32 column access -> bank `tid` per expert thread -> zero bank conflicts).
            if tid < k_lim {
                let mut cur = s_base[tid];
                let mut r = 0usize;
                while r < W43A_SCAN_THREADS {
                    let c = s_scan[r * 32usize + tid];
                    s_scan[r * 32usize + tid] = cur;
                    cur += c;
                    r += 1usize;
                }
                s_base[tid] = cur;
            }
            sync_cube();

            if t_idx < t_len {
                let row_base = t_idx * top_k;
                let mut s = 0usize;
                while s < top_k {
                    let e_u = top_k_idx[row_base + s] as u32;
                    if e_u >= (k_base as u32) && e_u < ((k_base + k_lim) as u32) {
                        let e_loc = (e_u as usize) - k_base;
                        let pos = s_scan[tid * 32usize + e_loc];
                        s_scan[tid * 32usize + e_loc] = pos + 1u32;
                        perm_tok[pos as usize] = t_idx as u32;
                        perm_w[pos as usize] = top_k_weights[row_base + s];
                        tok_pos[row_base + s] = pos;
                    }
                    s += 1usize;
                }
            }
            sync_cube();
            iter += 1usize;
        }
        k_base += 32usize;
    }
}

#[cube]
fn w43a_weighted_swiglu(g: f32, u: f32, w: f32) -> f32 {
    let s = f32::new(1.0f32) / (f32::new(1.0f32) + (f32::new(0.0f32) - g).exp());
    g * s * u * w
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn w43a_store_swiglu_row(
    h_perm: &mut Array<f32>,
    gu_perm: &mut Array<f32>,
    m_base: usize,
    rm: usize,
    rows_in_tile: usize,
    w: f32,
    c0: usize,
    f_dim: usize,
    g0: f32,
    g1: f32,
    g2: f32,
    g3: f32,
    u0: f32,
    u1: f32,
    u2: f32,
    u3: f32,
    #[comptime] save_gu: bool,
) {
    if rm < rows_in_tile {
        let row = m_base + rm;
        let out_base = row * f_dim;
        let gu_base = row * (2usize * f_dim);
        if c0 < f_dim {
            h_perm[out_base + c0] = w43a_weighted_swiglu(g0, u0, w);
            if comptime!(save_gu) {
                gu_perm[gu_base + c0] = g0;
                gu_perm[gu_base + f_dim + c0] = u0;
            }
        }
        let c1 = c0 + 16usize;
        if c1 < f_dim {
            h_perm[out_base + c1] = w43a_weighted_swiglu(g1, u1, w);
            if comptime!(save_gu) {
                gu_perm[gu_base + c1] = g1;
                gu_perm[gu_base + f_dim + c1] = u1;
            }
        }
        let c2 = c0 + 32usize;
        if c2 < f_dim {
            h_perm[out_base + c2] = w43a_weighted_swiglu(g2, u2, w);
            if comptime!(save_gu) {
                gu_perm[gu_base + c2] = g2;
                gu_perm[gu_base + f_dim + c2] = u2;
            }
        }
        let c3 = c0 + 48usize;
        if c3 < f_dim {
            h_perm[out_base + c3] = w43a_weighted_swiglu(g3, u3, w);
            if comptime!(save_gu) {
                gu_perm[gu_base + c3] = g3;
                gu_perm[gu_base + f_dim + c3] = u3;
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn w43a_store_down_row(
    y_perm: &mut Array<f32>,
    m_base: usize,
    rm: usize,
    rows_in_tile: usize,
    c0: usize,
    d_dim: usize,
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
) {
    if rm < rows_in_tile {
        let out_base = (m_base + rm) * d_dim;
        if c0 < d_dim {
            y_perm[out_base + c0] = v0;
        }
        let c1 = c0 + 16usize;
        if c1 < d_dim {
            y_perm[out_base + c1] = v1;
        }
        let c2 = c0 + 32usize;
        if c2 < d_dim {
            y_perm[out_base + c2] = v2;
        }
        let c3 = c0 + 48usize;
        if c3 < d_dim {
            y_perm[out_base + c3] = v3;
        }
    }
}

/// Portable Grouped Sparse Expert Gate+Up GEMM + Fused Weighted SwiGLU (`silu(gate) * up * perm_w`).
/// - `CubeDim::new_2d(16, 16)` (256 threads), `BM=64, BN_eff=64, BK=16`, `4x4` Gate + `4x4` Up.
/// - `12.6 KiB` SMEM (`<= 16 KiB` WebGPU floor), 6 storage bindings, 128-bit `vec4` global loads,
///   strictly uniform K-loop & `sync_cube()` (inactive tiles execute zero global I/O and zero FMAs).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_moe_sparse_gu_swiglu_w43a_kernel(
    x: &Array<Vector<f32, Const<4>>>,
    w_gu: &Array<Vector<f32, Const<4>>>,
    perm_tok: &Array<u32>,
    perm_w: &Array<f32>,
    tile_table: &Array<u32>,
    h_perm: &mut Array<f32>,
    gu_perm: &mut Array<f32>,
    d_dim: usize,
    f_dim: usize,
    #[comptime] save_gu: bool,
) {
    let m_tile_id = CUBE_POS_X as usize;
    let n_base = (CUBE_POS_Y as usize) * W43A_BN;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;

    let total_tiles = tile_table[0] as usize;
    let active = m_tile_id < total_tiles;
    let mut exp_k = 0usize;
    let mut m_base = 0usize;
    let mut rows_in_tile = 0usize;
    if active {
        let meta_base = 1usize + m_tile_id * 3usize;
        exp_k = tile_table[meta_base] as usize;
        m_base = tile_table[meta_base + 1usize] as usize;
        rows_in_tile = tile_table[meta_base + 2usize] as usize;
    }

    let mut s_a = SharedMemory::<f32>::new(comptime!(W43A_BK * W43A_SA_STRIDE));
    let mut s_bg = SharedMemory::<f32>::new(comptime!(W43A_BK * W43A_BN));
    let mut s_bu = SharedMemory::<f32>::new(comptime!(W43A_BK * W43A_BN));
    let mut s_tok = SharedMemory::<u32>::new(comptime!(W43A_BM));
    let mut s_w = SharedMemory::<f32>::new(comptime!(W43A_BM));

    if tid < W43A_BM {
        if active && tid < rows_in_tile {
            s_tok[tid] = perm_tok[m_base + tid];
            s_w[tid] = perm_w[m_base + tid];
        } else {
            s_tok[tid] = 0u32;
            s_w[tid] = 0.0f32;
        }
    }
    sync_cube();

    let d_vec4 = d_dim >> 2usize;
    let f_vec4 = f_dim >> 2usize;

    let a_m = tid >> 2usize;
    let a_k4 = tid & 3usize;
    let a_k_base = a_k4 << 2usize;
    let a_in_m = a_m < rows_in_tile;
    let mut a_src_row_v4 = 0usize;
    if active && a_in_m {
        a_src_row_v4 = (s_tok[a_m] as usize) * d_vec4;
    }

    let b_k = tid >> 4usize;
    let b_n4 = tid & 15usize;
    let b_n_col = n_base + (b_n4 << 2usize);
    let b_in_n = b_n_col < f_dim;
    let b_n_v4 = b_n_col >> 2usize;
    let b_sm_off = b_k * W43A_BN + (b_n4 << 2usize);
    let exp_gu_base_v4 = exp_k * d_dim * (2usize * f_vec4);

    let zero = f32::new(0.0f32);
    let mut g00 = zero;
    let mut g01 = zero;
    let mut g02 = zero;
    let mut g03 = zero;
    let mut g10 = zero;
    let mut g11 = zero;
    let mut g12 = zero;
    let mut g13 = zero;
    let mut g20 = zero;
    let mut g21 = zero;
    let mut g22 = zero;
    let mut g23 = zero;
    let mut g30 = zero;
    let mut g31 = zero;
    let mut g32 = zero;
    let mut g33 = zero;

    let mut u00 = zero;
    let mut u01 = zero;
    let mut u02 = zero;
    let mut u03 = zero;
    let mut u10 = zero;
    let mut u11 = zero;
    let mut u12 = zero;
    let mut u13 = zero;
    let mut u20 = zero;
    let mut u21 = zero;
    let mut u22 = zero;
    let mut u23 = zero;
    let mut u30 = zero;
    let mut u31 = zero;
    let mut u32 = zero;
    let mut u33 = zero;

    let r0 = ty * 4usize;
    let mut k_off = 0usize;
    while k_off < d_dim {
        if active {
            let k_col = k_off + a_k_base;
            if a_in_m && k_col < d_dim {
                let va = x[a_src_row_v4 + (k_col >> 2usize)];
                s_a[a_k_base * W43A_SA_STRIDE + a_m] = va[0];
                s_a[(a_k_base + 1usize) * W43A_SA_STRIDE + a_m] = va[1];
                s_a[(a_k_base + 2usize) * W43A_SA_STRIDE + a_m] = va[2];
                s_a[(a_k_base + 3usize) * W43A_SA_STRIDE + a_m] = va[3];
            } else {
                s_a[a_k_base * W43A_SA_STRIDE + a_m] = zero;
                s_a[(a_k_base + 1usize) * W43A_SA_STRIDE + a_m] = zero;
                s_a[(a_k_base + 2usize) * W43A_SA_STRIDE + a_m] = zero;
                s_a[(a_k_base + 3usize) * W43A_SA_STRIDE + a_m] = zero;
            }

            let k_row = k_off + b_k;
            if b_in_n && k_row < d_dim {
                let row_v4 = exp_gu_base_v4 + k_row * (2usize * f_vec4);
                let vg = w_gu[row_v4 + b_n_v4];
                let vu = w_gu[row_v4 + f_vec4 + b_n_v4];
                s_bg[b_sm_off] = vg[0];
                s_bg[b_sm_off + 1usize] = vg[1];
                s_bg[b_sm_off + 2usize] = vg[2];
                s_bg[b_sm_off + 3usize] = vg[3];
                s_bu[b_sm_off] = vu[0];
                s_bu[b_sm_off + 1usize] = vu[1];
                s_bu[b_sm_off + 2usize] = vu[2];
                s_bu[b_sm_off + 3usize] = vu[3];
            } else {
                s_bg[b_sm_off] = zero;
                s_bg[b_sm_off + 1usize] = zero;
                s_bg[b_sm_off + 2usize] = zero;
                s_bg[b_sm_off + 3usize] = zero;
                s_bu[b_sm_off] = zero;
                s_bu[b_sm_off + 1usize] = zero;
                s_bu[b_sm_off + 2usize] = zero;
                s_bu[b_sm_off + 3usize] = zero;
            }
        }
        sync_cube();

        if active {
            #[unroll]
            for kk in 0usize..16usize {
                let a_off = kk * W43A_SA_STRIDE + r0;
                let a0 = s_a[a_off];
                let a1 = s_a[a_off + 1usize];
                let a2 = s_a[a_off + 2usize];
                let a3 = s_a[a_off + 3usize];

                let b_off = kk * W43A_BN + tx;
                let bg0 = s_bg[b_off];
                let bg1 = s_bg[b_off + 16usize];
                let bg2 = s_bg[b_off + 32usize];
                let bg3 = s_bg[b_off + 48usize];

                g00 += a0 * bg0;
                g01 += a0 * bg1;
                g02 += a0 * bg2;
                g03 += a0 * bg3;
                g10 += a1 * bg0;
                g11 += a1 * bg1;
                g12 += a1 * bg2;
                g13 += a1 * bg3;
                g20 += a2 * bg0;
                g21 += a2 * bg1;
                g22 += a2 * bg2;
                g23 += a2 * bg3;
                g30 += a3 * bg0;
                g31 += a3 * bg1;
                g32 += a3 * bg2;
                g33 += a3 * bg3;

                let bu0 = s_bu[b_off];
                let bu1 = s_bu[b_off + 16usize];
                let bu2 = s_bu[b_off + 32usize];
                let bu3 = s_bu[b_off + 48usize];

                u00 += a0 * bu0;
                u01 += a0 * bu1;
                u02 += a0 * bu2;
                u03 += a0 * bu3;
                u10 += a1 * bu0;
                u11 += a1 * bu1;
                u12 += a1 * bu2;
                u13 += a1 * bu3;
                u20 += a2 * bu0;
                u21 += a2 * bu1;
                u22 += a2 * bu2;
                u23 += a2 * bu3;
                u30 += a3 * bu0;
                u31 += a3 * bu1;
                u32 += a3 * bu2;
                u33 += a3 * bu3;
            }
        }
        sync_cube();
        k_off += W43A_BK;
    }

    if active {
        let c0 = n_base + tx;
        w43a_store_swiglu_row(
            h_perm,
            gu_perm,
            m_base,
            r0,
            rows_in_tile,
            s_w[r0],
            c0,
            f_dim,
            g00,
            g01,
            g02,
            g03,
            u00,
            u01,
            u02,
            u03,
            save_gu,
        );
        w43a_store_swiglu_row(
            h_perm,
            gu_perm,
            m_base,
            r0 + 1usize,
            rows_in_tile,
            s_w[r0 + 1usize],
            c0,
            f_dim,
            g10,
            g11,
            g12,
            g13,
            u10,
            u11,
            u12,
            u13,
            save_gu,
        );
        w43a_store_swiglu_row(
            h_perm,
            gu_perm,
            m_base,
            r0 + 2usize,
            rows_in_tile,
            s_w[r0 + 2usize],
            c0,
            f_dim,
            g20,
            g21,
            g22,
            g23,
            u20,
            u21,
            u22,
            u23,
            save_gu,
        );
        w43a_store_swiglu_row(
            h_perm,
            gu_perm,
            m_base,
            r0 + 3usize,
            rows_in_tile,
            s_w[r0 + 3usize],
            c0,
            f_dim,
            g30,
            g31,
            g32,
            g33,
            u30,
            u31,
            u32,
            u33,
            save_gu,
        );
    }
}

/// Portable Grouped Sparse Expert Down GEMM (`[P, F] @ [K, F, D] -> [P, D]`).
/// - `CubeDim::new_2d(16, 16)` (256 threads), `BM=64, BN=64, BK=16`, `4x4` accumulators.
/// - `8.125 KiB` SMEM (`<= 16 KiB` WebGPU floor), 4 storage bindings, 128-bit `vec4` global loads.
#[cube(launch_unchecked)]
#[allow(clippy::collapsible_if)]
fn wgpu_moe_sparse_down_w43a_kernel(
    h_perm: &Array<Vector<f32, Const<4>>>,
    w_dn: &Array<Vector<f32, Const<4>>>,
    tile_table: &Array<u32>,
    y_perm: &mut Array<f32>,
    f_dim: usize,
    d_dim: usize,
) {
    let m_tile_id = CUBE_POS_X as usize;
    let n_base = (CUBE_POS_Y as usize) * W43A_BN;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;

    let total_tiles = tile_table[0] as usize;
    let active = m_tile_id < total_tiles;
    let mut exp_k = 0usize;
    let mut m_base = 0usize;
    let mut rows_in_tile = 0usize;
    if active {
        let meta_base = 1usize + m_tile_id * 3usize;
        exp_k = tile_table[meta_base] as usize;
        m_base = tile_table[meta_base + 1usize] as usize;
        rows_in_tile = tile_table[meta_base + 2usize] as usize;
    }

    let mut s_a = SharedMemory::<f32>::new(comptime!(W43A_BK * W43A_SA_STRIDE));
    let mut s_b = SharedMemory::<f32>::new(comptime!(W43A_BK * W43A_BN));

    let f_vec4 = f_dim >> 2usize;
    let d_vec4 = d_dim >> 2usize;

    let a_m = tid >> 2usize;
    let a_k4 = tid & 3usize;
    let a_k_base = a_k4 << 2usize;
    let a_in_m = a_m < rows_in_tile;
    let a_row_v4 = (m_base + a_m) * f_vec4;

    let b_k = tid >> 4usize;
    let b_n4 = tid & 15usize;
    let b_n_col = n_base + (b_n4 << 2usize);
    let b_in_n = b_n_col < d_dim;
    let b_n_v4 = b_n_col >> 2usize;
    let b_sm_off = b_k * W43A_BN + (b_n4 << 2usize);
    let exp_dn_base_v4 = exp_k * f_dim * d_vec4;

    let zero = f32::new(0.0f32);
    let mut c00 = zero;
    let mut c01 = zero;
    let mut c02 = zero;
    let mut c03 = zero;
    let mut c10 = zero;
    let mut c11 = zero;
    let mut c12 = zero;
    let mut c13 = zero;
    let mut c20 = zero;
    let mut c21 = zero;
    let mut c22 = zero;
    let mut c23 = zero;
    let mut c30 = zero;
    let mut c31 = zero;
    let mut c32 = zero;
    let mut c33 = zero;

    let r0 = ty * 4usize;
    let mut k_off = 0usize;
    while k_off < f_dim {
        if active {
            let k_col = k_off + a_k_base;
            if a_in_m && k_col < f_dim {
                let va = h_perm[a_row_v4 + (k_col >> 2usize)];
                s_a[a_k_base * W43A_SA_STRIDE + a_m] = va[0];
                s_a[(a_k_base + 1usize) * W43A_SA_STRIDE + a_m] = va[1];
                s_a[(a_k_base + 2usize) * W43A_SA_STRIDE + a_m] = va[2];
                s_a[(a_k_base + 3usize) * W43A_SA_STRIDE + a_m] = va[3];
            } else {
                s_a[a_k_base * W43A_SA_STRIDE + a_m] = zero;
                s_a[(a_k_base + 1usize) * W43A_SA_STRIDE + a_m] = zero;
                s_a[(a_k_base + 2usize) * W43A_SA_STRIDE + a_m] = zero;
                s_a[(a_k_base + 3usize) * W43A_SA_STRIDE + a_m] = zero;
            }

            let k_row = k_off + b_k;
            if b_in_n && k_row < f_dim {
                let vb = w_dn[exp_dn_base_v4 + k_row * d_vec4 + b_n_v4];
                s_b[b_sm_off] = vb[0];
                s_b[b_sm_off + 1usize] = vb[1];
                s_b[b_sm_off + 2usize] = vb[2];
                s_b[b_sm_off + 3usize] = vb[3];
            } else {
                s_b[b_sm_off] = zero;
                s_b[b_sm_off + 1usize] = zero;
                s_b[b_sm_off + 2usize] = zero;
                s_b[b_sm_off + 3usize] = zero;
            }
        }
        sync_cube();

        if active {
            #[unroll]
            for kk in 0usize..16usize {
                let a_off = kk * W43A_SA_STRIDE + r0;
                let a0 = s_a[a_off];
                let a1 = s_a[a_off + 1usize];
                let a2 = s_a[a_off + 2usize];
                let a3 = s_a[a_off + 3usize];

                let b_off = kk * W43A_BN + tx;
                let b0 = s_b[b_off];
                let b1 = s_b[b_off + 16usize];
                let b2 = s_b[b_off + 32usize];
                let b3 = s_b[b_off + 48usize];

                c00 += a0 * b0;
                c01 += a0 * b1;
                c02 += a0 * b2;
                c03 += a0 * b3;
                c10 += a1 * b0;
                c11 += a1 * b1;
                c12 += a1 * b2;
                c13 += a1 * b3;
                c20 += a2 * b0;
                c21 += a2 * b1;
                c22 += a2 * b2;
                c23 += a2 * b3;
                c30 += a3 * b0;
                c31 += a3 * b1;
                c32 += a3 * b2;
                c33 += a3 * b3;
            }
        }
        sync_cube();
        k_off += W43A_BK;
    }

    if active {
        let c0 = n_base + tx;
        w43a_store_down_row(y_perm, m_base, r0, rows_in_tile, c0, d_dim, c00, c01, c02, c03);
        w43a_store_down_row(
            y_perm,
            m_base,
            r0 + 1usize,
            rows_in_tile,
            c0,
            d_dim,
            c10,
            c11,
            c12,
            c13,
        );
        w43a_store_down_row(
            y_perm,
            m_base,
            r0 + 2usize,
            rows_in_tile,
            c0,
            d_dim,
            c20,
            c21,
            c22,
            c23,
        );
        w43a_store_down_row(
            y_perm,
            m_base,
            r0 + 3usize,
            rows_in_tile,
            c0,
            d_dim,
            c30,
            c31,
            c32,
            c33,
        );
    }
}

/// Deterministic ascending-slot unpermute + add (+ optional shared expert output).
/// `CubeDim::new_2d(64, 4)` (4 tokens / WG, 64 vec4 lanes across `D`), zero `sync_cube()`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn wgpu_moe_sparse_unpermute_add_w43a_kernel<V: Size>(
    y_perm: &Array<Vector<f32, V>>,
    y_shared: &Array<Vector<f32, V>>,
    tok_pos: &Array<u32>,
    out: &mut Array<Vector<f32, V>>,
    t_len: usize,
    d_vec: usize,
    top_k: usize,
    #[comptime] add_shared: bool,
) {
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let stride_t = (CUBE_COUNT_X as usize) * 4usize;
    let mut t_idx = (CUBE_POS_X as usize) * 4usize + ty;
    let zero_v = Vector::<f32, V>::new(f32::new(0.0f32));

    while t_idx < t_len {
        let slot_base = t_idx * top_k;
        let row_base = t_idx * d_vec;
        let mut c = tx;
        while c < d_vec {
            let mut acc = if comptime!(add_shared) {
                y_shared[row_base + c]
            } else {
                zero_v
            };
            let mut s = 0usize;
            while s < top_k {
                let pos = tok_pos[slot_base + s];
                if pos != 0xFFFF_FFFFu32 {
                    acc += y_perm[(pos as usize) * d_vec + c];
                }
                s += 1usize;
            }
            out[row_base + c] = acc;
            c += 64usize;
        }
        t_idx += stride_t;
    }
}

#[derive(Debug)]
#[allow(dead_code)]
struct WgpuSparseMoeStage0FwdOp {
    x: TensorIr,
    /// When `from_weights == false`: `[T, top_k]` `i32` (`-1` / `0xFFFF_FFFF` sentinel).
    /// When `from_weights == true`: unused dummy `i32`.
    top_k_idx: TensorIr,
    /// When `from_weights == false`: `[T, top_k]` `f32`.
    /// When `from_weights == true`: dense router weights `[T, K]` `f32`.
    top_k_weights: TensorIr,
    w_gu: TensorIr,
    w_dn: TensorIr,
    y_shared: Option<TensorIr>,
    out: TensorIr,
    top_k: usize,
    from_weights: bool,
}

impl Operation<WgpuRt> for WgpuSparseMoeStage0FwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.x));
        let w_gu = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w_gu));
        let w_dn = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w_dn));
        let y_shared_t = self
            .y_shared
            .as_ref()
            .map(|ir| into_contiguous(handles.get_float_tensor::<InnerWgpu>(ir)));

        let t_len = self.x.shape[0];
        let d_dim = self.x.shape[1];
        let k = self.w_gu.shape[0];
        let f_dim = self.w_dn.shape[1];
        let top_k = self.top_k;
        let client = x.client.clone();
        let device = x.device.clone();

        let out = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            self.out.shape.clone(),
            DType::F32,
        );

        let (top_k_idx, top_k_weights) = if self.from_weights {
            let weights = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.top_k_weights));
            let _unused = handles.get_int_tensor::<InnerWgpu>(&self.top_k_idx);
            let idx_buf = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([t_len.max(1), top_k]),
                DType::I32,
            );
            let w_buf = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([t_len.max(1), top_k]),
                DType::F32,
            );
            if t_len > 0 {
                let grid_x = t_len.div_ceil(256).min(65_535) as u32;
                unsafe {
                    wgpu_moe_extract_topk_from_weights_w45b_kernel::launch_unchecked(
                        &client,
                        CubeCount::Static(grid_x, 1, 1),
                        CubeDim::new_1d(256),
                        weights.into_array_arg(),
                        idx_buf.clone().into_array_arg(),
                        w_buf.clone().into_array_arg(),
                        t_len,
                        k,
                        top_k,
                    );
                }
            }
            (idx_buf, w_buf)
        } else {
            (
                into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.top_k_idx)),
                into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.top_k_weights)),
            )
        };

        if t_len > 0 {
            let m_cap = (t_len * top_k).max(1);
            let num_blocks = t_len.div_ceil(W43A_SCAN_CHUNK).max(1);
            let max_tiles = (t_len * top_k + k * (W43A_BM - 1)).div_ceil(W43A_BM).max(1);

            let block_counts = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([num_blocks * k]),
                DType::U32,
            );
            let block_offsets = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([num_blocks * k]),
                DType::U32,
            );
            let expert_offsets = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([k + 1]),
                DType::U32,
            );
            let tile_table = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([1 + max_tiles * 3]),
                DType::U32,
            );
            let perm_tok = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([m_cap]),
                DType::U32,
            );
            let perm_w = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([m_cap]),
                DType::F32,
            );
            let tok_pos = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([m_cap]),
                DType::U32,
            );
            let h_perm = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([m_cap, f_dim]),
                DType::F32,
            );
            let y_perm = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([m_cap, d_dim]),
                DType::F32,
            );

            // 1. Device permutation + compact tile schedule (zero host readback).
            unsafe {
                wgpu_moe_sparse_count_blocks_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(num_blocks as u32, 1, 1),
                    CubeDim::new_1d(W43A_SCAN_THREADS as u32),
                    top_k_idx.clone().into_array_arg(),
                    block_counts.clone().into_array_arg(),
                    t_len,
                    k,
                    top_k,
                );
                wgpu_moe_sparse_prefix_tile_table_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(64),
                    block_counts.into_array_arg(),
                    block_offsets.clone().into_array_arg(),
                    expert_offsets.into_array_arg(),
                    tile_table.clone().into_array_arg(),
                    num_blocks,
                    k,
                );
                wgpu_moe_sparse_scatter_index_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(num_blocks as u32, 1, 1),
                    CubeDim::new_1d(W43A_SCAN_THREADS as u32),
                    top_k_idx.into_array_arg(),
                    top_k_weights.into_array_arg(),
                    block_offsets.into_array_arg(),
                    perm_tok.clone().into_array_arg(),
                    perm_w.clone().into_array_arg(),
                    tok_pos.clone().into_array_arg(),
                    t_len,
                    k,
                    top_k,
                );
            }

            // 2. Grouped Gate+Up GEMM + Fused Weighted SwiGLU (`[P, D] @ [K, D, 2*F] -> [P, F]`).
            let n_tiles_gu = f_dim.div_ceil(W43A_BN) as u32;
            let dummy_gu = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([1]),
                DType::F32,
            );
            unsafe {
                wgpu_moe_sparse_gu_swiglu_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(max_tiles as u32, n_tiles_gu, 1),
                    CubeDim::new_2d(16, 16),
                    x.into_array_arg(),
                    w_gu.into_array_arg(),
                    perm_tok.into_array_arg(),
                    perm_w.into_array_arg(),
                    tile_table.clone().into_array_arg(),
                    h_perm.clone().into_array_arg(),
                    dummy_gu.into_array_arg(),
                    d_dim,
                    f_dim,
                    false,
                );
            }

            // 3. Grouped Down GEMM (`[P, F] @ [K, F, D] -> [P, D]`).
            let n_tiles_dn = d_dim.div_ceil(W43A_BN) as u32;
            unsafe {
                wgpu_moe_sparse_down_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(max_tiles as u32, n_tiles_dn, 1),
                    CubeDim::new_2d(16, 16),
                    h_perm.into_array_arg(),
                    w_dn.into_array_arg(),
                    tile_table.into_array_arg(),
                    y_perm.clone().into_array_arg(),
                    f_dim,
                    d_dim,
                );
            }

            // 4. Deterministic ascending-slot unpermute + add (+ optional shared expert).
            let add_shared = y_shared_t.is_some();
            let y_shared_arg = match y_shared_t {
                Some(t) => t.into_array_arg(),
                None => empty_device_contiguous_dtype(
                    client.clone(),
                    device.clone(),
                    Shape::from([4]),
                    DType::F32,
                )
                .into_array_arg(),
            };
            let vec_size = pick_vec_size(d_dim);
            let d_vec = d_dim / (vec_size as usize);
            let unperm_grid_x = t_len.div_ceil(4).min(65_535) as u32;
            unsafe {
                wgpu_moe_sparse_unpermute_add_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(unperm_grid_x, 1, 1),
                    CubeDim::new_2d(64, 4),
                    vec_size,
                    y_perm.into_array_arg(),
                    y_shared_arg,
                    tok_pos.into_array_arg(),
                    out.clone().into_array_arg(),
                    t_len,
                    d_vec,
                    top_k,
                    add_shared,
                );
            }
        }

        handles.register_float_tensor::<InnerWgpu>(&self.out.id, out);
    }
}

#[cfg(all(test, feature = "burn-ndarray"))]
fn can_wgpu_sparse_moe_stage0(
    device: &WgpuDevice,
    t_len: usize,
    d_dim: usize,
    f_dim: usize,
    k: usize,
    top_k: usize,
) -> bool {
    let caps = WgpuKernelCaps::from_device(device);
    if t_len == 0 {
        caps.moe_sparse_max_chunk_tokens(d_dim, k, top_k, f_dim, 1, false, 0) > 0
    } else {
        caps.can_moe_sparse(t_len, d_dim, k, top_k, f_dim, 1, false, 0)
    }
}

#[cfg(all(test, feature = "burn-ndarray"))]
#[allow(clippy::too_many_arguments)]
fn wgpu_sparse_moe_stage0_fwd_prim(
    x: FusionTensor<WgpuRt>,
    top_k_idx: FusionTensor<WgpuRt>,
    top_k_weights: FusionTensor<WgpuRt>,
    w_gu: FusionTensor<WgpuRt>,
    w_dn: FusionTensor<WgpuRt>,
    y_shared: Option<FusionTensor<WgpuRt>>,
    top_k: usize,
    from_weights: bool,
) -> FusionTensor<WgpuRt> {
    let client = x.client.clone();
    let out_shape = x.shape.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&x);
    streams.tensor(&top_k_idx);
    streams.tensor(&top_k_weights);
    streams.tensor(&w_gu);
    streams.tensor(&w_dn);
    if let Some(ref ys) = y_shared {
        streams.tensor(ys);
    }

    let x_ir = x.into_ir();
    let idx_ir = top_k_idx.into_ir();
    let w_ir = top_k_weights.into_ir();
    let w_gu_ir = w_gu.into_ir();
    let w_dn_ir = w_dn.into_ir();
    let ys_ir = y_shared.map(|t| t.into_ir());
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, DType::F32);

    let mut inputs = Vec::with_capacity(6);
    inputs.push(x_ir.clone());
    inputs.push(idx_ir.clone());
    inputs.push(w_ir.clone());
    inputs.push(w_gu_ir.clone());
    inputs.push(w_dn_ir.clone());
    if let Some(ref ys) = ys_ir {
        inputs.push(ys.clone());
    }
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_wgpu_sparse_moe_stage0_fwd",
        &inputs,
        core::slice::from_ref(&out_ir),
    ));
    let op = WgpuSparseMoeStage0FwdOp {
        x: x_ir,
        top_k_idx: idx_ir,
        top_k_weights: w_ir,
        w_gu: w_gu_ir,
        w_dn: w_dn_ir,
        y_shared: ys_ir,
        out: out_ir,
        top_k,
        from_weights,
    };
    client.register(streams, ir, op).pop().unwrap()
}

#[cfg(all(test, feature = "burn-ndarray"))]
#[allow(clippy::too_many_arguments)]
fn dispatch_sparse_moe_stage0_plain<B: Backend, BT: BoolElement>(
    x: Tensor<B, 2>,
    top_k_idx: Tensor<B, 2, BurnInt>,
    top_k_weights: Tensor<B, 2>,
    w_gu: Tensor<B, 3>,
    w_dn: Tensor<B, 3>,
    y_shared: Option<Tensor<B, 2>>,
    top_k: usize,
    from_weights: bool,
) -> Tensor<B, 2> {
    let x_w: Tensor<WgpuB<BT>, 2> = try_cast(x).ok().unwrap();
    let idx_w: Tensor<WgpuB<BT>, 2, BurnInt> = try_cast(top_k_idx).ok().unwrap();
    let kw_w: Tensor<WgpuB<BT>, 2> = try_cast(top_k_weights).ok().unwrap();
    let gu_w: Tensor<WgpuB<BT>, 3> = try_cast(w_gu).ok().unwrap();
    let dn_w: Tensor<WgpuB<BT>, 3> = try_cast(w_dn).ok().unwrap();
    let ys_w = y_shared.map(|t| {
        let tw: Tensor<WgpuB<BT>, 2> = try_cast(t).ok().unwrap();
        tw.into_primitive().tensor()
    });
    let out = wgpu_sparse_moe_stage0_fwd_prim(
        x_w.into_primitive().tensor(),
        idx_w.into_primitive(),
        kw_w.into_primitive().tensor(),
        gu_w.into_primitive().tensor(),
        dn_w.into_primitive().tensor(),
        ys_w,
        top_k,
        from_weights,
    );
    let out_t = Tensor::<WgpuB<BT>, 2>::from_primitive(TensorPrimitive::Float(out));
    try_cast(out_t).ok().unwrap()
}

/// Stage A0 portable WGPU sparse routed expert FFN forward from explicit `(top_k_idx, top_k_weights)`.
/// Works on plain `Wgpu<f32, i32, u32>` and `Vulkan<f32, i32>` (`Wgpu<f32, i32, u8>`).
#[cfg(all(test, feature = "burn-ndarray"))]
pub(crate) fn try_wgpu_sparse_moe_routed_stage0_fwd<B: Backend>(
    x: Tensor<B, 2>,
    top_k_idx: Tensor<B, 2, BurnInt>,
    top_k_weights: Tensor<B, 2>,
    w_gu: Tensor<B, 3>,
    w_dn: Tensor<B, 3>,
    y_shared: Option<Tensor<B, 2>>,
) -> Result<Tensor<B, 2>, ()> {
    let [t, d] = x.dims();
    let [t_i, top_k] = top_k_idx.dims();
    let [k, d_gu, f2] = w_gu.dims();
    let [k_dn, f, d_dn] = w_dn.dims();
    if t_i != t
        || top_k_weights.dims() != [t, top_k]
        || d_gu != d
        || f2 != 2 * f
        || k_dn != k
        || d_dn != d
        || x.dtype() != DType::F32
        || top_k_weights.dtype() != DType::F32
        || w_gu.dtype() != DType::F32
        || w_dn.dtype() != DType::F32
        || y_shared
            .as_ref()
            .is_some_and(|ys| ys.dims() != [t, d] || ys.dtype() != DType::F32)
    {
        return Err(());
    }
    let dev = x.device();
    let Some(wdev) = (&dev as &dyn Any).downcast_ref::<WgpuDevice>() else {
        return Err(());
    };
    if !can_wgpu_sparse_moe_stage0(wdev, t, d, f, k, top_k) {
        return Err(());
    }
    if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_sparse_moe_stage0_plain::<B, u32>(
            x,
            top_k_idx,
            top_k_weights,
            w_gu,
            w_dn,
            y_shared,
            top_k,
            false,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_sparse_moe_stage0_plain::<B, u8>(
            x,
            top_k_idx,
            top_k_weights,
            w_gu,
            w_dn,
            y_shared,
            top_k,
            false,
        ))
    } else {
        Err(())
    }
}

/// Stage A0 portable WGPU sparse routed expert FFN forward from dense router `weights: [T, K]`.
#[cfg(all(test, feature = "burn-ndarray"))]
pub(crate) fn try_wgpu_sparse_moe_routed_from_weights_stage0_fwd<B: Backend>(
    x: Tensor<B, 2>,
    weights: Tensor<B, 2>,
    w_gu: Tensor<B, 3>,
    w_dn: Tensor<B, 3>,
    y_shared: Option<Tensor<B, 2>>,
    top_k: usize,
) -> Result<Tensor<B, 2>, ()> {
    let [t, d] = x.dims();
    let [t_w, k] = weights.dims();
    let [k_gu, d_gu, f2] = w_gu.dims();
    let [k_dn, f, d_dn] = w_dn.dims();
    if t_w != t
        || k_gu != k
        || d_gu != d
        || f2 != 2 * f
        || k_dn != k
        || d_dn != d
        || x.dtype() != DType::F32
        || weights.dtype() != DType::F32
        || w_gu.dtype() != DType::F32
        || w_dn.dtype() != DType::F32
        || y_shared
            .as_ref()
            .is_some_and(|ys| ys.dims() != [t, d] || ys.dtype() != DType::F32)
    {
        return Err(());
    }
    let dev = x.device();
    let Some(wdev) = (&dev as &dyn Any).downcast_ref::<WgpuDevice>() else {
        return Err(());
    };
    if !can_wgpu_sparse_moe_stage0(wdev, t, d, f, k, top_k) {
        return Err(());
    }
    let dummy_idx = Tensor::<B, 2, BurnInt>::zeros([1, 1], &dev);
    if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_sparse_moe_stage0_plain::<B, u32>(
            x, dummy_idx, weights, w_gu, w_dn, y_shared, top_k, true,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_sparse_moe_stage0_plain::<B, u8>(
            x, dummy_idx, weights, w_gu, w_dn, y_shared, top_k, true,
        ))
    } else {
        Err(())
    }
}

// ============================================================================
// Wave 43A (Stage A1 + Autodiff Backward): Portable WGPU Differentiable Sparse MoE
//   - Unique `*_w43a_bwd_kernel` names, 0 `plane_*`, 0 float atomics, <= 16 KiB SMEM.
//   - Deterministic Split-K `dW_dn` & `dW_gu` with ascending split reduction.
//   - Grouped B-transposed `d_h_perm` & `d_x_perm` + ascending-slot `d_x` unpermute.
//   - Selective grad computation (preserves frozen leaves & exact 0 grads for empty experts).
// ============================================================================

#[cube]
#[allow(clippy::too_many_arguments)]
fn w43a_store_dw_row(
    out: &mut Array<f32>,
    out_base_exp: usize,
    row: usize,
    m_dim: usize,
    c0: usize,
    n_dim: usize,
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
) {
    if row < m_dim {
        let row_off = out_base_exp + row * n_dim;
        if c0 < n_dim {
            out[row_off + c0] = v0;
        }
        let c1 = c0 + 16usize;
        if c1 < n_dim {
            out[row_off + c1] = v1;
        }
        let c2 = c0 + 32usize;
        if c2 < n_dim {
            out[row_off + c2] = v2;
        }
        let c3 = c0 + 48usize;
        if c3 < n_dim {
            out[row_off + c3] = v3;
        }
    }
}

/// Portable Grouped Sparse Weight-Gradient GEMM with bounded Split-K:
/// Computes `out[split_idx, exp_k, M, N] = sum_{p in split(exp_k)} A_eff[p, M]^T @ B_eff[p, N]`.
/// - `CubeDim::new_2d(16, 16)` (256 threads), `BM=64, BN=64, BK=16`, `8.0 KiB` SMEM, 5 bindings.
/// - Empty experts (`exp_start == exp_end`) execute 0 K-iters and write exact `0.0f32`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if, clippy::manual_div_ceil)]
fn wgpu_moe_sparse_dw_w43a_bwd_kernel(
    a: &Array<Vector<f32, Const<4>>>,
    b: &Array<Vector<f32, Const<4>>>,
    expert_offsets: &Array<u32>,
    perm_tok: &Array<u32>,
    out: &mut Array<f32>,
    num_experts: usize,
    m_dim: usize,
    n_dim: usize,
    n_tiles: usize,
    split_k: usize,
    #[comptime] gather_a: bool,
    #[comptime] gather_b: bool,
) {
    let mn = CUBE_POS_X as usize;
    let m_tile = mn / n_tiles;
    let n_tile = mn % n_tiles;
    let exp_k = CUBE_POS_Y as usize;
    let split_idx = CUBE_POS_Z as usize;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;

    let exp_start = expert_offsets[exp_k] as usize;
    let exp_end = expert_offsets[exp_k + 1usize] as usize;
    let exp_len = exp_end - exp_start;
    let chunk = (exp_len + split_k - 1usize) / split_k;
    let my_start = exp_start + split_idx * chunk;
    let mut my_end = my_start + chunk;
    if my_end > exp_end {
        my_end = exp_end;
    }

    let m_base = m_tile * W43A_BM;
    let n_base = n_tile * W43A_BN;
    let m_vec4 = m_dim >> 2usize;
    let n_vec4 = n_dim >> 2usize;

    let mut s_a = SharedMemory::<f32>::new(comptime!(W43A_BK * W43A_BM));
    let mut s_b = SharedMemory::<f32>::new(comptime!(W43A_BK * W43A_BN));

    let kr = tid >> 4usize;
    let col4 = tid & 15usize;
    let sm_off = kr * W43A_BM + (col4 << 2usize);
    let a_col = m_base + (col4 << 2usize);
    let b_col = n_base + (col4 << 2usize);
    let a_in_m = a_col < m_dim;
    let b_in_n = b_col < n_dim;
    let a_col_v4 = a_col >> 2usize;
    let b_col_v4 = b_col >> 2usize;

    let zero = f32::new(0.0f32);
    let mut c00 = zero;
    let mut c01 = zero;
    let mut c02 = zero;
    let mut c03 = zero;
    let mut c10 = zero;
    let mut c11 = zero;
    let mut c12 = zero;
    let mut c13 = zero;
    let mut c20 = zero;
    let mut c21 = zero;
    let mut c22 = zero;
    let mut c23 = zero;
    let mut c30 = zero;
    let mut c31 = zero;
    let mut c32 = zero;
    let mut c33 = zero;

    let r0 = ty * 4usize;
    let mut p_off = my_start;
    while p_off < my_end {
        let p = p_off + kr;
        if p < my_end {
            let src_a = if comptime!(gather_a) {
                perm_tok[p] as usize
            } else {
                p
            };
            let src_b = if comptime!(gather_b) {
                perm_tok[p] as usize
            } else {
                p
            };
            if a_in_m {
                let va = a[src_a * m_vec4 + a_col_v4];
                s_a[sm_off] = va[0];
                s_a[sm_off + 1usize] = va[1];
                s_a[sm_off + 2usize] = va[2];
                s_a[sm_off + 3usize] = va[3];
            } else {
                s_a[sm_off] = zero;
                s_a[sm_off + 1usize] = zero;
                s_a[sm_off + 2usize] = zero;
                s_a[sm_off + 3usize] = zero;
            }
            if b_in_n {
                let vb = b[src_b * n_vec4 + b_col_v4];
                s_b[sm_off] = vb[0];
                s_b[sm_off + 1usize] = vb[1];
                s_b[sm_off + 2usize] = vb[2];
                s_b[sm_off + 3usize] = vb[3];
            } else {
                s_b[sm_off] = zero;
                s_b[sm_off + 1usize] = zero;
                s_b[sm_off + 2usize] = zero;
                s_b[sm_off + 3usize] = zero;
            }
        } else {
            s_a[sm_off] = zero;
            s_a[sm_off + 1usize] = zero;
            s_a[sm_off + 2usize] = zero;
            s_a[sm_off + 3usize] = zero;
            s_b[sm_off] = zero;
            s_b[sm_off + 1usize] = zero;
            s_b[sm_off + 2usize] = zero;
            s_b[sm_off + 3usize] = zero;
        }
        sync_cube();

        #[unroll]
        for kk in 0usize..16usize {
            let a_off = kk * W43A_BM + r0;
            let a0 = s_a[a_off];
            let a1 = s_a[a_off + 1usize];
            let a2 = s_a[a_off + 2usize];
            let a3 = s_a[a_off + 3usize];

            let b_off = kk * W43A_BN + tx;
            let b0 = s_b[b_off];
            let b1 = s_b[b_off + 16usize];
            let b2 = s_b[b_off + 32usize];
            let b3 = s_b[b_off + 48usize];

            c00 += a0 * b0;
            c01 += a0 * b1;
            c02 += a0 * b2;
            c03 += a0 * b3;
            c10 += a1 * b0;
            c11 += a1 * b1;
            c12 += a1 * b2;
            c13 += a1 * b3;
            c20 += a2 * b0;
            c21 += a2 * b1;
            c22 += a2 * b2;
            c23 += a2 * b3;
            c30 += a3 * b0;
            c31 += a3 * b1;
            c32 += a3 * b2;
            c33 += a3 * b3;
        }
        sync_cube();
        p_off += W43A_BK;
    }

    let out_base_exp = (split_idx * num_experts + exp_k) * m_dim * n_dim;
    let c0 = n_base + tx;
    w43a_store_dw_row(out, out_base_exp, m_base + r0, m_dim, c0, n_dim, c00, c01, c02, c03);
    w43a_store_dw_row(
        out,
        out_base_exp,
        m_base + r0 + 1usize,
        m_dim,
        c0,
        n_dim,
        c10,
        c11,
        c12,
        c13,
    );
    w43a_store_dw_row(
        out,
        out_base_exp,
        m_base + r0 + 2usize,
        m_dim,
        c0,
        n_dim,
        c20,
        c21,
        c22,
        c23,
    );
    w43a_store_dw_row(
        out,
        out_base_exp,
        m_base + r0 + 3usize,
        m_dim,
        c0,
        n_dim,
        c30,
        c31,
        c32,
        c33,
    );
}

/// Deterministic ascending Split-K reduction (`out[idx] = sum_{s=0..split_k} partials[s, idx]`).
#[cube(launch_unchecked)]
fn wgpu_moe_splitk_reduce_f32_w43a_bwd_kernel(
    partials: &Array<f32>,
    out: &mut Array<f32>,
    total_elems: usize,
    split_k: usize,
) {
    let stride = (CUBE_COUNT_X as usize) * 256usize;
    let mut idx = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    while idx < total_elems {
        let mut acc = f32::new(0.0f32);
        let mut s = 0usize;
        while s < split_k {
            acc += partials[s * total_elems + idx];
            s += 1usize;
        }
        out[idx] = acc;
        idx += stride;
    }
}

/// Portable Grouped B-Transposed GEMM for backward (`C_k[M_k, N] = A_eff[M_k, K] @ B[k, N, K]^T`):
/// Used for `d_h_perm = dy[perm_tok] @ W_dn^T` (`gather_a = true`) and
/// `d_x_perm = dgu_perm @ W_gu^T` (`gather_a = false`).
/// - `CubeDim::new_2d(16, 16)` (256 threads), `BM=64, BN=64, BK=16`, `8.5 KiB` SMEM, 5 bindings.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_moe_sparse_btrans_gemm_w43a_bwd_kernel(
    a: &Array<Vector<f32, Const<4>>>,
    b: &Array<Vector<f32, Const<4>>>,
    perm_tok: &Array<u32>,
    tile_table: &Array<u32>,
    c: &mut Array<f32>,
    k_dim: usize,
    n_dim: usize,
    #[comptime] gather_a: bool,
) {
    let m_tile_id = CUBE_POS_X as usize;
    let n_base = (CUBE_POS_Y as usize) * W43A_BN;
    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let tid = ty * 16usize + tx;

    let total_tiles = tile_table[0] as usize;
    let active = m_tile_id < total_tiles;
    let mut exp_k = 0usize;
    let mut m_base = 0usize;
    let mut rows_in_tile = 0usize;
    if active {
        let meta_base = 1usize + m_tile_id * 3usize;
        exp_k = tile_table[meta_base] as usize;
        m_base = tile_table[meta_base + 1usize] as usize;
        rows_in_tile = tile_table[meta_base + 2usize] as usize;
    }

    let mut s_a = SharedMemory::<f32>::new(comptime!(W43A_BK * W43A_SA_STRIDE));
    let mut s_b = SharedMemory::<f32>::new(comptime!(W43A_BK * W43A_SA_STRIDE));
    let mut s_tok = SharedMemory::<u32>::new(comptime!(W43A_BM));

    if comptime!(gather_a) {
        if tid < W43A_BM {
            if active && tid < rows_in_tile {
                s_tok[tid] = perm_tok[m_base + tid];
            } else {
                s_tok[tid] = 0u32;
            }
        }
        sync_cube();
    }

    let k_vec4 = k_dim >> 2usize;

    let a_m = tid >> 2usize;
    let a_k4 = tid & 3usize;
    let a_k_base = a_k4 << 2usize;
    let a_in_m = a_m < rows_in_tile;
    let mut a_src_row_v4 = 0usize;
    if active && a_in_m {
        if comptime!(gather_a) {
            a_src_row_v4 = (s_tok[a_m] as usize) * k_vec4;
        } else {
            a_src_row_v4 = (m_base + a_m) * k_vec4;
        }
    }

    let b_n = tid >> 2usize;
    let b_k4 = tid & 3usize;
    let b_k_base = b_k4 << 2usize;
    let b_n_col = n_base + b_n;
    let b_in_n = b_n_col < n_dim;
    let b_row_v4 = (exp_k * n_dim + b_n_col) * k_vec4;

    let zero = f32::new(0.0f32);
    let mut c00 = zero;
    let mut c01 = zero;
    let mut c02 = zero;
    let mut c03 = zero;
    let mut c10 = zero;
    let mut c11 = zero;
    let mut c12 = zero;
    let mut c13 = zero;
    let mut c20 = zero;
    let mut c21 = zero;
    let mut c22 = zero;
    let mut c23 = zero;
    let mut c30 = zero;
    let mut c31 = zero;
    let mut c32 = zero;
    let mut c33 = zero;

    let r0 = ty * 4usize;
    let mut k_off = 0usize;
    while k_off < k_dim {
        if active {
            let a_k_col = k_off + a_k_base;
            if a_in_m && a_k_col < k_dim {
                let va = a[a_src_row_v4 + (a_k_col >> 2usize)];
                s_a[a_k_base * W43A_SA_STRIDE + a_m] = va[0];
                s_a[(a_k_base + 1usize) * W43A_SA_STRIDE + a_m] = va[1];
                s_a[(a_k_base + 2usize) * W43A_SA_STRIDE + a_m] = va[2];
                s_a[(a_k_base + 3usize) * W43A_SA_STRIDE + a_m] = va[3];
            } else {
                s_a[a_k_base * W43A_SA_STRIDE + a_m] = zero;
                s_a[(a_k_base + 1usize) * W43A_SA_STRIDE + a_m] = zero;
                s_a[(a_k_base + 2usize) * W43A_SA_STRIDE + a_m] = zero;
                s_a[(a_k_base + 3usize) * W43A_SA_STRIDE + a_m] = zero;
            }

            let b_k_col = k_off + b_k_base;
            if b_in_n && b_k_col < k_dim {
                let vb = b[b_row_v4 + (b_k_col >> 2usize)];
                s_b[b_k_base * W43A_SA_STRIDE + b_n] = vb[0];
                s_b[(b_k_base + 1usize) * W43A_SA_STRIDE + b_n] = vb[1];
                s_b[(b_k_base + 2usize) * W43A_SA_STRIDE + b_n] = vb[2];
                s_b[(b_k_base + 3usize) * W43A_SA_STRIDE + b_n] = vb[3];
            } else {
                s_b[b_k_base * W43A_SA_STRIDE + b_n] = zero;
                s_b[(b_k_base + 1usize) * W43A_SA_STRIDE + b_n] = zero;
                s_b[(b_k_base + 2usize) * W43A_SA_STRIDE + b_n] = zero;
                s_b[(b_k_base + 3usize) * W43A_SA_STRIDE + b_n] = zero;
            }
        }
        sync_cube();

        if active {
            #[unroll]
            for kk in 0usize..16usize {
                let a_off = kk * W43A_SA_STRIDE + r0;
                let a0 = s_a[a_off];
                let a1 = s_a[a_off + 1usize];
                let a2 = s_a[a_off + 2usize];
                let a3 = s_a[a_off + 3usize];

                let b_off = kk * W43A_SA_STRIDE + tx;
                let b0 = s_b[b_off];
                let b1 = s_b[b_off + 16usize];
                let b2 = s_b[b_off + 32usize];
                let b3 = s_b[b_off + 48usize];

                c00 += a0 * b0;
                c01 += a0 * b1;
                c02 += a0 * b2;
                c03 += a0 * b3;
                c10 += a1 * b0;
                c11 += a1 * b1;
                c12 += a1 * b2;
                c13 += a1 * b3;
                c20 += a2 * b0;
                c21 += a2 * b1;
                c22 += a2 * b2;
                c23 += a2 * b3;
                c30 += a3 * b0;
                c31 += a3 * b1;
                c32 += a3 * b2;
                c33 += a3 * b3;
            }
        }
        sync_cube();
        k_off += W43A_BK;
    }

    if active {
        let c0 = n_base + tx;
        w43a_store_down_row(c, m_base, r0, rows_in_tile, c0, n_dim, c00, c01, c02, c03);
        w43a_store_down_row(
            c,
            m_base,
            r0 + 1usize,
            rows_in_tile,
            c0,
            n_dim,
            c10,
            c11,
            c12,
            c13,
        );
        w43a_store_down_row(
            c,
            m_base,
            r0 + 2usize,
            rows_in_tile,
            c0,
            n_dim,
            c20,
            c21,
            c22,
            c23,
        );
        w43a_store_down_row(
            c,
            m_base,
            r0 + 3usize,
            rows_in_tile,
            c0,
            n_dim,
            c30,
            c31,
            c32,
            c33,
        );
    }
}

/// Portable Wave-Agnostic Weighted-SwiGLU Backward (`CubeDim::new_1d(64)`, `256 B` SMEM,
/// 0 `plane_*`, 0 atomics, strictly barrier-uniform).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
fn wgpu_moe_sparse_weighted_swiglu_w45b_bwd_kernel(
    gu_perm: &Array<Vector<f32, Const<4>>>,
    perm_w: &Array<f32>,
    dh_perm: &Array<Vector<f32, Const<4>>>,
    expert_offsets: &Array<u32>,
    dgu_perm: &mut Array<Vector<f32, Const<4>>>,
    d_perm_w: &mut Array<f32>,
    m_cap: usize,
    k: usize,
    f_vec4: usize,
    #[comptime] need_dgu: bool,
    #[comptime] need_dw: bool,
) {
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_COUNT_X as usize;
    let active_tot = expert_offsets[k] as usize;
    let zero = f32::new(0.0f32);
    let one = f32::new(1.0f32);

    let mut p_idx = CUBE_POS_X as usize;
    while p_idx < m_cap {
        let mut dw_acc = zero;
        if p_idx < active_tot {
            let w = perm_w[p_idx];
            let out_base = p_idx * f_vec4;
            let gate_base = p_idx * (2usize * f_vec4);
            let up_base = gate_base + f_vec4;
            let mut c = tid;
            while c < f_vec4 {
                let gv = gu_perm[gate_base + c];
                let uv = gu_perm[up_base + c];
                let dv = dh_perm[out_base + c];
                let mut dgv = gv;
                let mut duv = uv;
                #[unroll]
                for j in 0usize..4usize {
                    let g = gv[j];
                    let u = uv[j];
                    let d = dv[j];
                    let s = one / (one + (zero - g).exp());
                    let gs = g * s;
                    if comptime!(need_dw) {
                        dw_acc += d * gs * u;
                    }
                    if comptime!(need_dgu) {
                        dgv[j] = d * w * u * s * (one + g * (one - s));
                        duv[j] = d * w * gs;
                    }
                }
                if comptime!(need_dgu) {
                    dgu_perm[gate_base + c] = dgv;
                    dgu_perm[up_base + c] = duv;
                }
                c += 64usize;
            }
        }
        if comptime!(need_dw) {
            let total = block_sum_64_to_lane0(dw_acc);
            if p_idx < active_tot && tid == 0usize {
                d_perm_w[p_idx] = total;
            }
            // Prevent WAR race on `block_sum_64_to_lane0`'s shared memory (`smem[1]`) before
            // lanes 1..63 advance into the next grid-stride iteration.
            sync_cube();
        }
        p_idx += stride;
    }
}

/// Scatters `d_perm_w` back into `d_weights[t, k]` (zero-initialized for unselected/masked slots).
#[cube(launch_unchecked)]
fn wgpu_moe_sparse_scatter_dw_w43a_bwd_kernel(
    tok_pos: &Array<u32>,
    top_k_idx: &Array<i32>,
    d_perm_w: &Array<f32>,
    d_weights: &mut Array<f32>,
    t_len: usize,
    k: usize,
    top_k: usize,
) {
    let stride = (CUBE_COUNT_X as usize) * 256usize;
    let mut t_idx = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    while t_idx < t_len {
        let row_base = t_idx * k;
        let mut j = 0usize;
        while j < k {
            d_weights[row_base + j] = 0.0f32;
            j += 1usize;
        }
        let slot_base = t_idx * top_k;
        let mut s = 0usize;
        while s < top_k {
            let pos = tok_pos[slot_base + s];
            if pos != 0xFFFF_FFFFu32 {
                let ek = top_k_idx[slot_base + s] as usize;
                d_weights[row_base + ek] = d_perm_w[pos as usize];
            }
            s += 1usize;
        }
        t_idx += stride;
    }
}

#[inline]
fn choose_w43a_dw_split_k(
    m_cap: usize,
    num_experts: usize,
    m_dim: usize,
    n_dim: usize,
    mn_tiles: usize,
    max_cnt_z: u32,
    max_storage_bytes: u64,
) -> usize {
    if m_cap < 1024 || num_experts == 0 || mn_tiles == 0 {
        return 1;
    }
    let total_tiles = num_experts.saturating_mul(mn_tiles).max(1);
    let target = (384 / total_tiles).clamp(1, 16);
    let row_cap = (m_cap / 256).max(1);
    let base_bytes = (num_experts as u64)
        .saturating_mul(m_dim as u64)
        .saturating_mul(n_dim as u64)
        .saturating_mul(4);
    let storage_cap = if max_storage_bytes > 0 && base_bytes > 0 {
        (max_storage_bytes / base_bytes) as usize
    } else {
        16
    };
    target
        .min(row_cap)
        .min(max_cnt_z as usize)
        .min(storage_cap)
        .max(1)
}

#[derive(Debug)]
struct WgpuMoeSparseRoutedFwdOp {
    x: TensorIr,
    weights: TensorIr,
    w_gu: TensorIr,
    w_dn: TensorIr,
    y_shared: TensorIr,
    out: TensorIr,
    // Optional saved backward state (`None` on inference / untracked):
    expert_offsets: Option<TensorIr>,
    tile_table: Option<TensorIr>,
    perm_tok: Option<TensorIr>,
    perm_w: Option<TensorIr>,
    tok_pos: Option<TensorIr>,
    top_k_idx: Option<TensorIr>,
    gu_perm: Option<TensorIr>,
    h_perm: Option<TensorIr>,
    top_k: usize,
}

impl Operation<WgpuRt> for WgpuMoeSparseRoutedFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.x));
        let weights = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.weights));
        let w_gu = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w_gu));
        let w_dn = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w_dn));
        let y_shared = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.y_shared));

        let t_len = self.x.shape[0];
        let d_dim = self.x.shape[1];
        let k = self.weights.shape[1];
        let f_dim = self.w_dn.shape[1];
        let top_k = self.top_k;
        let m_cap = (t_len * top_k).max(1);
        let save_bwd = self.gu_perm.is_some();

        let client = x.client.clone();
        let device = x.device.clone();
        WGPU_MOE_SPARSE_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);

        let out = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            self.out.shape.clone(),
            DType::F32,
        );
        let max_tiles = (t_len * top_k + k * (W43A_BM - 1)).div_ceil(W43A_BM).max(1);
        let num_blocks = t_len.div_ceil(W43A_SCAN_CHUNK).max(1);

        let top_k_idx = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([t_len.max(1), top_k]),
            DType::I32,
        );
        let top_k_weights = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([t_len.max(1), top_k]),
            DType::F32,
        );
        let expert_offsets = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([k + 1]),
            DType::U32,
        );
        let tile_table = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([1 + max_tiles * 3]),
            DType::U32,
        );
        let perm_tok = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([m_cap]),
            DType::U32,
        );
        let perm_w = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([m_cap]),
            DType::F32,
        );
        let tok_pos = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([m_cap]),
            DType::U32,
        );
        let h_perm = empty_device_contiguous_dtype(
            client.clone(),
            device.clone(),
            Shape::from([m_cap, f_dim]),
            DType::F32,
        );
        let gu_perm_opt = save_bwd.then(|| {
            empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([m_cap, 2 * f_dim]),
                DType::F32,
            )
        });

        if t_len > 0 {
            let block_counts = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([num_blocks * k]),
                DType::U32,
            );
            let block_offsets = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([num_blocks * k]),
                DType::U32,
            );
            let y_perm = empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                Shape::from([m_cap, d_dim]),
                DType::F32,
            );

            // 1. Extract positive-weight top-k slots + deterministic permutation + compact tile table.
            let extract_grid_x = t_len.div_ceil(256).min(65_535) as u32;
            unsafe {
                wgpu_moe_extract_topk_from_weights_w45b_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(extract_grid_x, 1, 1),
                    CubeDim::new_1d(256),
                    weights.into_array_arg(),
                    top_k_idx.clone().into_array_arg(),
                    top_k_weights.clone().into_array_arg(),
                    t_len,
                    k,
                    top_k,
                );
                wgpu_moe_sparse_count_blocks_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(num_blocks as u32, 1, 1),
                    CubeDim::new_1d(W43A_SCAN_THREADS as u32),
                    top_k_idx.clone().into_array_arg(),
                    block_counts.clone().into_array_arg(),
                    t_len,
                    k,
                    top_k,
                );
                wgpu_moe_sparse_prefix_tile_table_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(64),
                    block_counts.into_array_arg(),
                    block_offsets.clone().into_array_arg(),
                    expert_offsets.clone().into_array_arg(),
                    tile_table.clone().into_array_arg(),
                    num_blocks,
                    k,
                );
                wgpu_moe_sparse_scatter_index_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(num_blocks as u32, 1, 1),
                    CubeDim::new_1d(W43A_SCAN_THREADS as u32),
                    top_k_idx.clone().into_array_arg(),
                    top_k_weights.into_array_arg(),
                    block_offsets.into_array_arg(),
                    perm_tok.clone().into_array_arg(),
                    perm_w.clone().into_array_arg(),
                    tok_pos.clone().into_array_arg(),
                    t_len,
                    k,
                    top_k,
                );
            }

            // 2. Grouped Gate+Up GEMM + Fused Weighted SwiGLU (optionally saving `gu_perm` for bwd).
            let n_tiles_gu = f_dim.div_ceil(W43A_BN) as u32;
            let gu_arg = match gu_perm_opt {
                Some(ref g) => g.clone().into_array_arg(),
                None => empty_device_contiguous_dtype(
                    client.clone(),
                    device.clone(),
                    Shape::from([1]),
                    DType::F32,
                )
                .into_array_arg(),
            };
            unsafe {
                wgpu_moe_sparse_gu_swiglu_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(max_tiles as u32, n_tiles_gu, 1),
                    CubeDim::new_2d(16, 16),
                    x.into_array_arg(),
                    w_gu.into_array_arg(),
                    perm_tok.clone().into_array_arg(),
                    perm_w.clone().into_array_arg(),
                    tile_table.clone().into_array_arg(),
                    h_perm.clone().into_array_arg(),
                    gu_arg,
                    d_dim,
                    f_dim,
                    save_bwd,
                );
            }

            // 3. Grouped Down GEMM (`[P, F] @ [K, F, D] -> [P, D]`).
            let n_tiles_dn = d_dim.div_ceil(W43A_BN) as u32;
            unsafe {
                wgpu_moe_sparse_down_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(max_tiles as u32, n_tiles_dn, 1),
                    CubeDim::new_2d(16, 16),
                    h_perm.clone().into_array_arg(),
                    w_dn.into_array_arg(),
                    tile_table.clone().into_array_arg(),
                    y_perm.clone().into_array_arg(),
                    f_dim,
                    d_dim,
                );
            }

            // 4. Deterministic ascending-slot unpermute + add shared expert output.
            let vec_size = pick_vec_size(d_dim);
            let d_vec = d_dim / (vec_size as usize);
            let unperm_grid_x = t_len.div_ceil(4).min(65_535) as u32;
            unsafe {
                wgpu_moe_sparse_unpermute_add_w43a_kernel::launch_unchecked(
                    &client,
                    CubeCount::Static(unperm_grid_x, 1, 1),
                    CubeDim::new_2d(64, 4),
                    vec_size,
                    y_perm.into_array_arg(),
                    y_shared.into_array_arg(),
                    tok_pos.clone().into_array_arg(),
                    out.clone().into_array_arg(),
                    t_len,
                    d_vec,
                    top_k,
                    true,
                );
            }
        }

        handles.register_float_tensor::<InnerWgpu>(&self.out.id, out);
        if let Some(ref ir) = self.expert_offsets {
            handles.register_int_tensor::<InnerWgpu>(&ir.id, expert_offsets);
        }
        if let Some(ref ir) = self.tile_table {
            handles.register_int_tensor::<InnerWgpu>(&ir.id, tile_table);
        }
        if let Some(ref ir) = self.perm_tok {
            handles.register_int_tensor::<InnerWgpu>(&ir.id, perm_tok);
        }
        if let Some(ref ir) = self.perm_w {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, perm_w);
        }
        if let Some(ref ir) = self.tok_pos {
            handles.register_int_tensor::<InnerWgpu>(&ir.id, tok_pos);
        }
        if let Some(ref ir) = self.top_k_idx {
            handles.register_int_tensor::<InnerWgpu>(&ir.id, top_k_idx);
        }
        if let (Some(ir), Some(gu)) = (&self.gu_perm, gu_perm_opt) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, gu);
        }
        if let Some(ref ir) = self.h_perm {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, h_perm);
        }
    }
}

#[derive(Debug)]
struct WgpuMoeSparseRoutedBwdOp {
    x: TensorIr,
    w_gu: TensorIr,
    w_dn: TensorIr,
    expert_offsets: TensorIr,
    tile_table: TensorIr,
    perm_tok: TensorIr,
    perm_w: TensorIr,
    tok_pos: TensorIr,
    top_k_idx: TensorIr,
    gu_perm: TensorIr,
    h_perm: TensorIr,
    dy: TensorIr,
    d_x: Option<TensorIr>,
    d_weights: Option<TensorIr>,
    d_w_gu: Option<TensorIr>,
    d_w_dn: Option<TensorIr>,
    d_y_shared: Option<TensorIr>,
    top_k: usize,
    max_storage_bytes: u64,
}

impl Operation<WgpuRt> for WgpuMoeSparseRoutedBwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerWgpu as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.x));
        let w_gu = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w_gu));
        let w_dn = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.w_dn));
        let expert_offsets =
            into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.expert_offsets));
        let tile_table = into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.tile_table));
        let perm_tok = into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.perm_tok));
        let perm_w = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.perm_w));
        let tok_pos = into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.tok_pos));
        let top_k_idx = into_contiguous(handles.get_int_tensor::<InnerWgpu>(&self.top_k_idx));
        let gu_perm = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.gu_perm));
        let h_perm = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.h_perm));
        let dy = into_contiguous(handles.get_float_tensor::<InnerWgpu>(&self.dy));

        let t_len = self.x.shape[0];
        let d_dim = self.x.shape[1];
        let num_experts = self.w_gu.shape[0];
        let f_dim = self.w_dn.shape[1];
        let top_k = self.top_k;
        let m_cap = (t_len * top_k).max(1);
        let client = x.client.clone();
        let device = x.device.clone();
        let caps = WgpuKernelCaps::from_device(&device);
        let max_grid_x = caps.max_compute_workgroups_per_dimension as usize;
        let effective_storage_bytes = if self.max_storage_bytes > 0 {
            self.max_storage_bytes.min(caps.effective_storage_limit())
        } else {
            caps.effective_storage_limit()
        };

        let d_x = self.d_x.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                ir.shape.clone(),
                DType::F32,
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
                DType::F32,
            )
        });
        let d_w_dn = self.d_w_dn.as_ref().map(|ir| {
            empty_device_contiguous_dtype(
                client.clone(),
                device.clone(),
                ir.shape.clone(),
                DType::F32,
            )
        });

        let need_dgu = d_x.is_some() || d_w_gu.is_some();
        let need_dw = d_weights.is_some();
        let need_dh = need_dgu || need_dw;

        if t_len > 0 && num_experts > 0 && f_dim > 0 && d_dim > 0 {
            let max_tiles = (t_len * top_k + num_experts * (W43A_BM - 1))
                .div_ceil(W43A_BM)
                .max(1) as u32;

            // 1. dW_dn = h_perm^T @ dy[perm_tok] (with deterministic Split-K)
            if let Some(ref dw_dn_t) = d_w_dn {
                let m_tiles = f_dim.div_ceil(W43A_BM);
                let n_tiles = d_dim.div_ceil(W43A_BN);
                let split_k = choose_w43a_dw_split_k(
                    m_cap,
                    num_experts,
                    f_dim,
                    d_dim,
                    m_tiles * n_tiles,
                    caps.max_compute_workgroups_per_dimension,
                    effective_storage_bytes,
                );
                if split_k == 1 {
                    unsafe {
                        wgpu_moe_sparse_dw_w43a_bwd_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static((m_tiles * n_tiles) as u32, num_experts as u32, 1),
                            CubeDim::new_2d(16, 16),
                            h_perm.into_array_arg(),
                            dy.clone().into_array_arg(),
                            expert_offsets.clone().into_array_arg(),
                            perm_tok.clone().into_array_arg(),
                            dw_dn_t.clone().into_array_arg(),
                            num_experts,
                            f_dim,
                            d_dim,
                            n_tiles,
                            1usize,
                            false,
                            true,
                        );
                    }
                } else {
                    let total_elems = num_experts * f_dim * d_dim;
                    let partials = empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([split_k, num_experts, f_dim, d_dim]),
                        DType::F32,
                    );
                    let red_grid_x = total_elems.div_ceil(256).min(max_grid_x).min(65_535) as u32;
                    unsafe {
                        wgpu_moe_sparse_dw_w43a_bwd_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static(
                                (m_tiles * n_tiles) as u32,
                                num_experts as u32,
                                split_k as u32,
                            ),
                            CubeDim::new_2d(16, 16),
                            h_perm.into_array_arg(),
                            dy.clone().into_array_arg(),
                            expert_offsets.clone().into_array_arg(),
                            perm_tok.clone().into_array_arg(),
                            partials.clone().into_array_arg(),
                            num_experts,
                            f_dim,
                            d_dim,
                            n_tiles,
                            split_k,
                            false,
                            true,
                        );
                        wgpu_moe_splitk_reduce_f32_w43a_bwd_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static(red_grid_x, 1, 1),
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
                // 2. d_h_perm = dy[perm_tok] @ W_dn^T
                let dh_perm = empty_device_contiguous_dtype(
                    client.clone(),
                    device.clone(),
                    Shape::from([m_cap, f_dim]),
                    DType::F32,
                );
                let dh_n_tiles = f_dim.div_ceil(W43A_BN) as u32;
                unsafe {
                    wgpu_moe_sparse_btrans_gemm_w43a_bwd_kernel::launch_unchecked(
                        &client,
                        CubeCount::Static(max_tiles, dh_n_tiles, 1),
                        CubeDim::new_2d(16, 16),
                        dy.clone().into_array_arg(),
                        w_dn.into_array_arg(),
                        perm_tok.clone().into_array_arg(),
                        tile_table.clone().into_array_arg(),
                        dh_perm.clone().into_array_arg(),
                        d_dim,
                        f_dim,
                        true,
                    );
                }

                // 3. Portable Wave-Agnostic Weighted-SwiGLU backward -> dgu_perm + d_perm_w
                let dgu_perm = if need_dgu {
                    empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([m_cap, 2 * f_dim]),
                        DType::F32,
                    )
                } else {
                    empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([4]),
                        DType::F32,
                    )
                };
                let d_perm_w = if need_dw {
                    empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([m_cap]),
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
                let sw_grid_x = m_cap.min(max_grid_x).min(65_535) as u32;
                unsafe {
                    wgpu_moe_sparse_weighted_swiglu_w45b_bwd_kernel::launch_unchecked(
                        &client,
                        CubeCount::Static(sw_grid_x, 1, 1),
                        CubeDim::new_1d(64),
                        gu_perm.into_array_arg(),
                        perm_w.into_array_arg(),
                        dh_perm.into_array_arg(),
                        expert_offsets.clone().into_array_arg(),
                        dgu_perm.clone().into_array_arg(),
                        d_perm_w.clone().into_array_arg(),
                        m_cap,
                        num_experts,
                        f_dim >> 2usize,
                        need_dgu,
                        need_dw,
                    );
                }

                if let Some(ref dw_t) = d_weights {
                    let sc_grid_x = t_len.div_ceil(256).min(max_grid_x).min(65_535) as u32;
                    unsafe {
                        wgpu_moe_sparse_scatter_dw_w43a_bwd_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static(sc_grid_x, 1, 1),
                            CubeDim::new_1d(256),
                            tok_pos.clone().into_array_arg(),
                            top_k_idx.into_array_arg(),
                            d_perm_w.into_array_arg(),
                            dw_t.clone().into_array_arg(),
                            t_len,
                            num_experts,
                            top_k,
                        );
                    }
                }

                // 4. dW_gu = x[perm_tok]^T @ dgu_perm (with deterministic Split-K)
                if let Some(ref dw_gu_t) = d_w_gu {
                    let m_tiles = d_dim.div_ceil(W43A_BM);
                    let n_tiles = (2 * f_dim).div_ceil(W43A_BN);
                    let split_k = choose_w43a_dw_split_k(
                        m_cap,
                        num_experts,
                        d_dim,
                        2 * f_dim,
                        m_tiles * n_tiles,
                        caps.max_compute_workgroups_per_dimension,
                        effective_storage_bytes,
                    );
                    if split_k == 1 {
                        unsafe {
                            wgpu_moe_sparse_dw_w43a_bwd_kernel::launch_unchecked(
                                &client,
                                CubeCount::Static((m_tiles * n_tiles) as u32, num_experts as u32, 1),
                                CubeDim::new_2d(16, 16),
                                x.into_array_arg(),
                                dgu_perm.clone().into_array_arg(),
                                expert_offsets.into_array_arg(),
                                perm_tok.clone().into_array_arg(),
                                dw_gu_t.clone().into_array_arg(),
                                num_experts,
                                d_dim,
                                2 * f_dim,
                                n_tiles,
                                1usize,
                                true,
                                false,
                            );
                        }
                    } else {
                        let total_elems = num_experts * d_dim * (2 * f_dim);
                        let partials = empty_device_contiguous_dtype(
                            client.clone(),
                            device.clone(),
                            Shape::from([split_k, num_experts, d_dim, 2 * f_dim]),
                            DType::F32,
                        );
                        let red_grid_x =
                            total_elems.div_ceil(256).min(max_grid_x).min(65_535) as u32;
                        unsafe {
                            wgpu_moe_sparse_dw_w43a_bwd_kernel::launch_unchecked(
                                &client,
                                CubeCount::Static(
                                    (m_tiles * n_tiles) as u32,
                                    num_experts as u32,
                                    split_k as u32,
                                ),
                                CubeDim::new_2d(16, 16),
                                x.into_array_arg(),
                                dgu_perm.clone().into_array_arg(),
                                expert_offsets.into_array_arg(),
                                perm_tok.clone().into_array_arg(),
                                partials.clone().into_array_arg(),
                                num_experts,
                                d_dim,
                                2 * f_dim,
                                n_tiles,
                                split_k,
                                true,
                                false,
                            );
                            wgpu_moe_splitk_reduce_f32_w43a_bwd_kernel::launch_unchecked(
                                &client,
                                CubeCount::Static(red_grid_x, 1, 1),
                                CubeDim::new_1d(256),
                                partials.into_array_arg(),
                                dw_gu_t.clone().into_array_arg(),
                                total_elems,
                                split_k,
                            );
                        }
                    }
                }

                // 5. d_x_perm = dgu_perm @ W_gu^T -> deterministic ascending-slot unpermute into d_x
                if let Some(ref dx_t) = d_x {
                    let dx_perm = empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([m_cap, d_dim]),
                        DType::F32,
                    );
                    let dx_n_tiles = d_dim.div_ceil(W43A_BN) as u32;
                    let dummy_shared = empty_device_contiguous_dtype(
                        client.clone(),
                        device.clone(),
                        Shape::from([4]),
                        DType::F32,
                    );
                    let vec_size = pick_vec_size(d_dim);
                    let d_vec = d_dim / (vec_size as usize);
                    let unperm_grid_x =
                        t_len.div_ceil(4).min(max_grid_x).min(65_535) as u32;
                    unsafe {
                        wgpu_moe_sparse_btrans_gemm_w43a_bwd_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static(max_tiles, dx_n_tiles, 1),
                            CubeDim::new_2d(16, 16),
                            dgu_perm.into_array_arg(),
                            w_gu.into_array_arg(),
                            perm_tok.into_array_arg(),
                            tile_table.into_array_arg(),
                            dx_perm.clone().into_array_arg(),
                            2 * f_dim,
                            d_dim,
                            false,
                        );
                        wgpu_moe_sparse_unpermute_add_w43a_kernel::launch_unchecked(
                            &client,
                            CubeCount::Static(unperm_grid_x, 1, 1),
                            CubeDim::new_2d(64, 4),
                            vec_size,
                            dx_perm.into_array_arg(),
                            dummy_shared.into_array_arg(),
                            tok_pos.into_array_arg(),
                            dx_t.clone().into_array_arg(),
                            t_len,
                            d_vec,
                            top_k,
                            false,
                        );
                    }
                }
            }
        }

        if let (Some(ir), Some(t)) = (&self.d_x, d_x) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_weights, d_weights) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_w_gu, d_w_gu) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let (Some(ir), Some(t)) = (&self.d_w_dn, d_w_dn) {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, t);
        }
        if let Some(ir) = &self.d_y_shared {
            handles.register_float_tensor::<InnerWgpu>(&ir.id, dy);
        }
    }
}

#[derive(Clone, Debug)]
struct WgpuSparseRoutedSavedState {
    x: FusionTensor<WgpuRt>,
    w_gu: FusionTensor<WgpuRt>,
    w_dn: FusionTensor<WgpuRt>,
    expert_offsets: FusionTensor<WgpuRt>,
    tile_table: FusionTensor<WgpuRt>,
    perm_tok: FusionTensor<WgpuRt>,
    perm_w: FusionTensor<WgpuRt>,
    tok_pos: FusionTensor<WgpuRt>,
    top_k_idx: FusionTensor<WgpuRt>,
    gu_perm: FusionTensor<WgpuRt>,
    h_perm: FusionTensor<WgpuRt>,
    top_k: usize,
    max_storage_bytes: u64,
}

#[allow(clippy::too_many_arguments)]
fn wgpu_moe_sparse_routed_fwd_prim(
    x: FusionTensor<WgpuRt>,
    weights: FusionTensor<WgpuRt>,
    w_gu: FusionTensor<WgpuRt>,
    w_dn: FusionTensor<WgpuRt>,
    y_shared: FusionTensor<WgpuRt>,
    top_k: usize,
    save_for_bwd: bool,
    max_storage_bytes: u64,
) -> (FusionTensor<WgpuRt>, Option<WgpuSparseRoutedSavedState>) {
    let client = x.client.clone();
    let t_len = x.shape[0];
    let d_dim = x.shape[1];
    let k = weights.shape[1];
    let f_dim = w_dn.shape[1];
    let m_cap = (t_len * top_k).max(1);
    let max_tiles = (t_len * top_k + k * (W43A_BM - 1)).div_ceil(W43A_BM).max(1);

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

    let out_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::from([t_len, d_dim]),
        DType::F32,
    );
    let eo_ir = save_for_bwd.then(|| {
        TensorIr::uninit(client.create_empty_handle(), Shape::from([k + 1]), DType::U32)
    });
    let tt_ir = save_for_bwd.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([1 + max_tiles * 3]),
            DType::U32,
        )
    });
    let pt_ir = save_for_bwd
        .then(|| TensorIr::uninit(client.create_empty_handle(), Shape::from([m_cap]), DType::U32));
    let pw_ir = save_for_bwd
        .then(|| TensorIr::uninit(client.create_empty_handle(), Shape::from([m_cap]), DType::F32));
    let tp_ir = save_for_bwd
        .then(|| TensorIr::uninit(client.create_empty_handle(), Shape::from([m_cap]), DType::U32));
    let tk_ir = save_for_bwd.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([t_len.max(1), top_k]),
            DType::I32,
        )
    });
    let gu_ir = save_for_bwd.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([m_cap, 2 * f_dim]),
            DType::F32,
        )
    });
    let hp_ir = save_for_bwd.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([m_cap, f_dim]),
            DType::F32,
        )
    });

    let inputs = [
        x_ir.clone(),
        w_ir.clone(),
        w_gu_ir.clone(),
        w_dn_ir.clone(),
        ys_ir.clone(),
    ];
    let mut outputs = Vec::with_capacity(9);
    outputs.push(out_ir.clone());
    if save_for_bwd {
        outputs.push(eo_ir.clone().unwrap());
        outputs.push(tt_ir.clone().unwrap());
        outputs.push(pt_ir.clone().unwrap());
        outputs.push(pw_ir.clone().unwrap());
        outputs.push(tp_ir.clone().unwrap());
        outputs.push(tk_ir.clone().unwrap());
        outputs.push(gu_ir.clone().unwrap());
        outputs.push(hp_ir.clone().unwrap());
    }

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_wgpu_moe_sparse_routed_fwd",
        &inputs,
        &outputs,
    ));
    let op = WgpuMoeSparseRoutedFwdOp {
        x: x_ir,
        weights: w_ir,
        w_gu: w_gu_ir,
        w_dn: w_dn_ir,
        y_shared: ys_ir,
        out: out_ir,
        expert_offsets: eo_ir,
        tile_table: tt_ir,
        perm_tok: pt_ir,
        perm_w: pw_ir,
        tok_pos: tp_ir,
        top_k_idx: tk_ir,
        gu_perm: gu_ir,
        h_perm: hp_ir,
        top_k,
    };
    let mut outs = client.register(streams, ir, op).into_iter();
    let out = outs.next().unwrap();
    let state = if save_for_bwd {
        Some(WgpuSparseRoutedSavedState {
            x: x_save.unwrap(),
            w_gu: w_gu_save.unwrap(),
            w_dn: w_dn_save.unwrap(),
            expert_offsets: outs.next().unwrap(),
            tile_table: outs.next().unwrap(),
            perm_tok: outs.next().unwrap(),
            perm_w: outs.next().unwrap(),
            tok_pos: outs.next().unwrap(),
            top_k_idx: outs.next().unwrap(),
            gu_perm: outs.next().unwrap(),
            h_perm: outs.next().unwrap(),
            top_k,
            max_storage_bytes,
        })
    } else {
        None
    };
    (out, state)
}

#[allow(clippy::type_complexity)]
fn wgpu_moe_sparse_routed_bwd_prim(
    st: WgpuSparseRoutedSavedState,
    dy: FusionTensor<WgpuRt>,
    need_dx: bool,
    need_dw: bool,
    need_dwgu: bool,
    need_dwdn: bool,
    need_dys: bool,
) -> (
    Option<FusionTensor<WgpuRt>>,
    Option<FusionTensor<WgpuRt>>,
    Option<FusionTensor<WgpuRt>>,
    Option<FusionTensor<WgpuRt>>,
    Option<FusionTensor<WgpuRt>>,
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
    streams.tensor(&st.tile_table);
    streams.tensor(&st.perm_tok);
    streams.tensor(&st.perm_w);
    streams.tensor(&st.tok_pos);
    streams.tensor(&st.top_k_idx);
    streams.tensor(&st.gu_perm);
    streams.tensor(&st.h_perm);
    streams.tensor(&dy);

    let x_ir = st.x.into_ir();
    let w_gu_ir = st.w_gu.into_ir();
    let w_dn_ir = st.w_dn.into_ir();
    let eo_ir = st.expert_offsets.into_ir();
    let tt_ir = st.tile_table.into_ir();
    let pt_ir = st.perm_tok.into_ir();
    let pw_ir = st.perm_w.into_ir();
    let tp_ir = st.tok_pos.into_ir();
    let tk_ir = st.top_k_idx.into_ir();
    let gu_ir = st.gu_perm.into_ir();
    let hp_ir = st.h_perm.into_ir();
    let dy_ir = dy.into_ir();

    let dx_ir =
        need_dx.then(|| TensorIr::uninit(client.create_empty_handle(), x_shape.clone(), DType::F32));
    let dw_ir = need_dw.then(|| {
        TensorIr::uninit(
            client.create_empty_handle(),
            Shape::from([t_len, num_experts]),
            DType::F32,
        )
    });
    let dwgu_ir =
        need_dwgu.then(|| TensorIr::uninit(client.create_empty_handle(), w_gu_shape, DType::F32));
    let dwdn_ir =
        need_dwdn.then(|| TensorIr::uninit(client.create_empty_handle(), w_dn_shape, DType::F32));
    let dys_ir =
        need_dys.then(|| TensorIr::uninit(client.create_empty_handle(), x_shape, DType::F32));

    let inputs = [
        x_ir.clone(),
        w_gu_ir.clone(),
        w_dn_ir.clone(),
        eo_ir.clone(),
        tt_ir.clone(),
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

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_wgpu_moe_sparse_routed_bwd",
        &inputs,
        &outputs,
    ));
    let op = WgpuMoeSparseRoutedBwdOp {
        x: x_ir,
        w_gu: w_gu_ir,
        w_dn: w_dn_ir,
        expert_offsets: eo_ir,
        tile_table: tt_ir,
        perm_tok: pt_ir,
        perm_w: pw_ir,
        tok_pos: tp_ir,
        top_k_idx: tk_ir,
        gu_perm: gu_ir,
        h_perm: hp_ir,
        dy: dy_ir,
        d_x: dx_ir,
        d_weights: dw_ir,
        d_w_gu: dwgu_ir,
        d_w_dn: dwdn_ir,
        d_y_shared: dys_ir,
        top_k: st.top_k,
        max_storage_bytes: st.max_storage_bytes,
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
struct WgpuMoeSparseRoutedBwd;

impl<BT: BoolElement> Backward<WgpuB<BT>, 5> for WgpuMoeSparseRoutedBwd {
    type State = WgpuSparseRoutedSavedState;

    fn backward(
        self,
        ops: Ops<Self::State, 5>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let dy = grads.consume::<WgpuB<BT>>(&ops.node);
        let [p_x, p_w, p_wgu, p_wdn, p_ys] = ops.parents;
        let need_dx = p_x.is_some();
        let need_dw = p_w.is_some();
        let need_dwgu = p_wgu.is_some();
        let need_dwdn = p_wdn.is_some();
        let need_dys = p_ys.is_some();
        if !need_dx && !need_dw && !need_dwgu && !need_dwdn && !need_dys {
            return;
        }
        let (dx, dw, dwgu, dwdn, dys) = wgpu_moe_sparse_routed_bwd_prim(
            ops.state,
            dy,
            need_dx,
            need_dw,
            need_dwgu,
            need_dwdn,
            need_dys,
        );
        if let (Some(n), Some(g)) = (p_x, dx) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_w, dw) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_wgu, dwgu) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_wdn, dwdn) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
        if let (Some(n), Some(g)) = (p_ys, dys) {
            grads.register::<WgpuB<BT>>(n.id, g);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_moe_sparse_routed_ad<B: Backend, BT: BoolElement>(
    x: Tensor<B, 2>,
    weights: Tensor<B, 2>,
    w_gu: Tensor<B, 3>,
    w_dn: Tensor<B, 3>,
    y_shared: Tensor<B, 2>,
    top_k: usize,
    max_storage_bytes: u64,
) -> Tensor<B, 2> {
    let x_w: Tensor<AdWgpu<BT>, 2> = try_cast(x).ok().unwrap();
    let w_w: Tensor<AdWgpu<BT>, 2> = try_cast(weights).ok().unwrap();
    let gu_w: Tensor<AdWgpu<BT>, 3> = try_cast(w_gu).ok().unwrap();
    let dn_w: Tensor<AdWgpu<BT>, 3> = try_cast(w_dn).ok().unwrap();
    let ys_w: Tensor<AdWgpu<BT>, 2> = try_cast(y_shared).ok().unwrap();

    let x_ad = x_w.into_primitive().tensor();
    let w_ad = w_w.into_primitive().tensor();
    let gu_ad = gu_w.into_primitive().tensor();
    let dn_ad = dn_w.into_primitive().tensor();
    let ys_ad = ys_w.into_primitive().tensor();

    let out_ad = match WgpuMoeSparseRoutedBwd
        .prepare::<NoCheckpointing>([
            x_ad.node.clone(),
            w_ad.node.clone(),
            gu_ad.node.clone(),
            dn_ad.node.clone(),
            ys_ad.node.clone(),
        ])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => {
            let (out, state) = wgpu_moe_sparse_routed_fwd_prim(
                x_ad.primitive,
                w_ad.primitive,
                gu_ad.primitive,
                dn_ad.primitive,
                ys_ad.primitive,
                top_k,
                true,
                max_storage_bytes,
            );
            prep.finish(state.expect("saved state"), out)
        }
        OpsKind::UnTracked(prep) => {
            let (out, _) = wgpu_moe_sparse_routed_fwd_prim(
                x_ad.primitive,
                w_ad.primitive,
                gu_ad.primitive,
                dn_ad.primitive,
                ys_ad.primitive,
                top_k,
                false,
                max_storage_bytes,
            );
            prep.finish(out)
        }
    };
    let out_t = Tensor::<AdWgpu<BT>, 2>::from_primitive(TensorPrimitive::Float(out_ad));
    try_cast(out_t).ok().unwrap()
}

fn dispatch_moe_sparse_routed_plain<B: Backend, BT: BoolElement>(
    x: Tensor<B, 2>,
    weights: Tensor<B, 2>,
    w_gu: Tensor<B, 3>,
    w_dn: Tensor<B, 3>,
    y_shared: Tensor<B, 2>,
    top_k: usize,
    max_storage_bytes: u64,
) -> Tensor<B, 2> {
    let x_w: Tensor<WgpuB<BT>, 2> = try_cast(x).ok().unwrap();
    let w_w: Tensor<WgpuB<BT>, 2> = try_cast(weights).ok().unwrap();
    let gu_w: Tensor<WgpuB<BT>, 3> = try_cast(w_gu).ok().unwrap();
    let dn_w: Tensor<WgpuB<BT>, 3> = try_cast(w_dn).ok().unwrap();
    let ys_w: Tensor<WgpuB<BT>, 2> = try_cast(y_shared).ok().unwrap();
    let (out, _) = wgpu_moe_sparse_routed_fwd_prim(
        x_w.into_primitive().tensor(),
        w_w.into_primitive().tensor(),
        gu_w.into_primitive().tensor(),
        dn_w.into_primitive().tensor(),
        ys_w.into_primitive().tensor(),
        top_k,
        false,
        max_storage_bytes,
    );
    let out_t = Tensor::<WgpuB<BT>, 2>::from_primitive(TensorPrimitive::Float(out));
    try_cast(out_t).ok().unwrap()
}

#[inline]
fn w43a_wgpu_backend_kind<B: Backend>() -> (bool, bool) {
    let is_ad = TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>()
        || TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>();
    let is_plain = TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>()
        || TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>();
    (is_ad || is_plain, is_ad)
}

/// Computes the maximum safe token chunk size `chunk_t` for portable WGPU sparse MoE so EVERY
/// intermediate (`gu_perm`, `dgu_perm`, `h_perm`, `y_perm`, `dx_perm`, `tile_table`, shared FFN
/// buffers, and `dW` weights) fits within `limit_bytes` and hardware limits (`WgpuKernelCaps`).
/// Returns `0` when the static weights or a single token exceed limits (caller falls back).
#[allow(clippy::too_many_arguments)]
pub(crate) fn wgpu_moe_sparse_max_chunk_tokens<B: Backend>(
    device: &B::Device,
    d: usize,
    k: usize,
    top_k: usize,
    e_ff: usize,
    s_ff: usize,
    x_dt: DType,
    limit_bytes: u64,
) -> usize {
    let (is_wgpu, is_ad) = w43a_wgpu_backend_kind::<B>();
    if !is_wgpu || !moe_sparse_switch() || x_dt != DType::F32 {
        return 0;
    }
    let Some(wdev) = (device as &dyn Any).downcast_ref::<WgpuDevice>() else {
        return 0;
    };
    WgpuKernelCaps::from_device(wdev).moe_sparse_max_chunk_tokens(
        d,
        k,
        top_k,
        e_ff,
        s_ff,
        is_ad,
        limit_bytes,
    )
}

/// Differentiable portable WGPU sparse grouped routed expert FFN (`Autodiff<Wgpu/Vulkan>` + plain
/// `Wgpu/Vulkan`). Mirrors `v4_moe_cuda::try_fused_moe_sparse_routed_bf16` semantics in FP32.
#[allow(clippy::type_complexity)]
pub(crate) fn try_wgpu_fused_moe_sparse_routed<B: Backend>(
    x: Tensor<B, 2>,
    weights: Tensor<B, 2>,
    w_gu: Tensor<B, 3>,
    w_dn: Tensor<B, 3>,
    y_shared: Tensor<B, 2>,
    top_k: usize,
    max_storage_bytes: u64,
) -> Result<
    Tensor<B, 2>,
    (
        Tensor<B, 2>,
        Tensor<B, 2>,
        Tensor<B, 3>,
        Tensor<B, 3>,
        Tensor<B, 2>,
    ),
> {
    let [t, d] = x.dims();
    let [t_w, k] = weights.dims();
    let [k_gu, d_gu, f2] = w_gu.dims();
    let [k_dn, f, d_dn] = w_dn.dims();
    let (is_wgpu, is_ad) = w43a_wgpu_backend_kind::<B>();
    let dev = x.device();
    let caps_ok = is_wgpu
        && moe_sparse_switch()
        && (&dev as &dyn Any)
            .downcast_ref::<WgpuDevice>()
            .is_some_and(|wdev| {
                WgpuKernelCaps::from_device(wdev).can_moe_sparse(
                    t,
                    d,
                    k,
                    top_k,
                    f,
                    1,
                    is_ad,
                    max_storage_bytes,
                )
            });
    let valid = caps_ok
        && t_w == t
        && k_gu == k
        && d_gu == d
        && f2 == 2 * f
        && k_dn == k
        && d_dn == d
        && y_shared.dims() == [t, d]
        && x.dtype() == DType::F32
        && weights.dtype() == DType::F32
        && w_gu.dtype() == DType::F32
        && w_dn.dtype() == DType::F32
        && y_shared.dtype() == DType::F32;
    if !valid {
        return Err((x, weights, w_gu, w_dn, y_shared));
    }

    if TypeId::of::<B>() == TypeId::of::<AdWgpu<u32>>() {
        Ok(dispatch_moe_sparse_routed_ad::<B, u32>(
            x,
            weights,
            w_gu,
            w_dn,
            y_shared,
            top_k,
            max_storage_bytes,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<AdWgpu<u8>>() {
        Ok(dispatch_moe_sparse_routed_ad::<B, u8>(
            x,
            weights,
            w_gu,
            w_dn,
            y_shared,
            top_k,
            max_storage_bytes,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u32>>() {
        Ok(dispatch_moe_sparse_routed_plain::<B, u32>(
            x,
            weights,
            w_gu,
            w_dn,
            y_shared,
            top_k,
            max_storage_bytes,
        ))
    } else if TypeId::of::<B>() == TypeId::of::<WgpuB<u8>>() {
        Ok(dispatch_moe_sparse_routed_plain::<B, u8>(
            x,
            weights,
            w_gu,
            w_dn,
            y_shared,
            top_k,
            max_storage_bytes,
        ))
    } else {
        Err((x, weights, w_gu, w_dn, y_shared))
    }
}

// ============================================================================
// Isolated WGPU Wave 35A / 38A / 39A / 43A Fwd + Analytic Bwd + Central-FD Parity Tests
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
            set_flash_attn_switch(true);
            set_policy_switches(true, true, true);
            set_moe_sparse_switch(true);
            set_w38a_hw_overrides(0, 0);
            set_w39a_cnt_y_override(0);
        }
    }

    #[test]
    fn wgpu_wave38a_tactical_magic_div9_exact() {
        for c in 0u32..(PairBiasSpec::JOINT_COUNT as u32) {
            let special = c & 1u32;
            let t1 = c >> 1u32;
            let t2 = (t1 * 58255u32) >> 19u32;
            assert_eq!(t2, t1 / 9u32, "magic div9 mismatch at c={c} t1={t1}");
            let elev = t1 - t2 * 9u32;
            let b0 = (t2 >> 3u32) as usize;
            let b1 = (16u32 + ((t2 >> 2u32) & 1u32)) as usize;
            let b2 = (18u32 + ((t2 >> 1u32) & 1u32)) as usize;
            let b3 = (20u32 + (t2 & 1u32)) as usize;
            let b4 = (22u32 + elev) as usize;
            let ([r0, r1, r2, r3, r4], rsp) = PairBiasSpec::bucket_indices(c);
            assert_eq!([b0, b1, b2, b3, b4], [r0, r1, r2, r3, r4], "buckets at c={c}");
            assert_eq!(special != 0, rsp == Some(31), "special bit at c={c}");

            let mask = (1u32 << b0)
                | (1u32 << b1)
                | (1u32 << b2)
                | (1u32 << b3)
                | (1u32 << b4)
                | (special << 31u32);
            for bucket in 0usize..32usize {
                let expected = [r0, r1, r2, r3, r4].contains(&bucket) || rsp == Some(bucket);
                assert_eq!(((mask >> bucket) & 1u32) != 0, expected, "mask bit {bucket} at c={c}");
            }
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
        static DEV: std::sync::OnceLock<WgpuDevice> = std::sync::OnceLock::new();
        DEV.get_or_init(|| {
            let dev = WgpuDevice::default();
            let setup = init_setup::<AutoGraphicsApi>(&dev, RuntimeOptions::default());
            let info = setup.adapter.get_info();
            eprintln!(
                "[Wave35A isolated] adapter=\"{}\" backend={:?} driver=\"{}\" driver_info=\"{}\"",
                info.name, info.backend, info.driver, info.driver_info
            );
            dev
        })
        .clone()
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

    #[allow(clippy::too_many_arguments)]
    fn flash_pair_ref_cpu(
        qkv: Tensor<CpuB, 3>,
        pair_codes: &[i32],
        w_eff: Tensor<CpuB, 3>,
        pad_penalty: Tensor<CpuB, 2>,
        scale: f32,
        n_heads: usize,
        is_tactical: bool,
        cdev: &NdArrayDevice,
    ) -> Tensor<CpuB, 3> {
        let [b, n, dim3] = qkv.dims();
        let d = dim3 / 3;
        let hd = d / n_heads;
        let [b_eff, _, pb] = w_eff.dims();
        let bh = b * n_heads;

        let q = qkv
            .clone()
            .slice([0..b, 0..n, 0..d])
            .reshape([b, n, n_heads, hd])
            .swap_dims(1, 2)
            .reshape([bh, n, hd]);
        let k_t = qkv
            .clone()
            .slice([0..b, 0..n, d..2 * d])
            .reshape([b, n, n_heads, hd])
            .swap_dims(1, 2)
            .reshape([bh, n, hd])
            .swap_dims(1, 2);
        let v = qkv
            .slice([0..b, 0..n, 2 * d..3 * d])
            .reshape([b, n, n_heads, hd])
            .swap_dims(1, 2)
            .reshape([bh, n, hd]);

        // Untracked indicator [B, N*N, pb] matching exact clamping & tactical factorized buckets.
        let mut ind = vec![0.0f32; b * n * n * pb];
        for (idx, &raw_code) in pair_codes.iter().enumerate() {
            let base = idx * pb;
            if is_tactical {
                let c = raw_code.clamp(0, (PairBiasSpec::JOINT_COUNT - 1) as i32) as u32;
                let ([b0, b1, b2, b3, b4], sp) = PairBiasSpec::bucket_indices(c);
                ind[base + b0] = 1.0;
                ind[base + b1] = 1.0;
                ind[base + b2] = 1.0;
                ind[base + b3] = 1.0;
                ind[base + b4] = 1.0;
                if let Some(s) = sp {
                    ind[base + s] = 1.0;
                }
            } else {
                let c = raw_code.clamp(0, (pb - 1) as i32) as usize;
                ind[base + c] = 1.0;
            }
        }
        let ind_t = Tensor::<CpuB, 3>::from_data(TensorData::new(ind, [b, n * n, pb]), cdev);
        let w_b = if b_eff == 1 && b > 1 {
            w_eff.expand([b, n_heads, pb])
        } else {
            w_eff
        };
        let bias = ind_t
            .matmul(w_b.swap_dims(1, 2))
            .swap_dims(1, 2)
            .reshape([b, n_heads, n, n]);
        let scores = q.matmul(k_t).reshape([b, n_heads, n, n]) * scale
            + bias
            + pad_penalty.reshape([b, 1, 1, n]);
        let attn = burn_core::tensor::activation::softmax(scores, 3).reshape([bh, n, n]);
        attn.matmul(v)
            .reshape([b, n_heads, n, hd])
            .swap_dims(1, 2)
            .reshape([b, n, d])
    }

    #[test]
    #[ignore = "Wave 38A: Isolated WGPU Vulkan SPIR-V packed-QKV PairBias FlashAttention fwd/bwd/16KiB-tiled/guard/FD parity across N={1,15,16,31,32,63,64}; run with --ignored --nocapture --test-threads=1"]
    fn wgpu_wave38a_isolated_flash_pair_attn_parity() {
        let _guard = SwitchGuard;
        set_flash_attn_switch(true);
        set_w38a_hw_overrides(0, 0);

        let wdev = init_wgpu_device();
        let cdev = NdArrayDevice::default();

        // 0. Guard verification: hardware max_bindings & SMEM overrides + unsupported shapes.
        let hw = WgpuKernelCaps::from_device(&wdev);
        eprintln!(
            "[Wave38A isolated] hw limits: max_bindings={} max_smem={} max_units={} max_dim=({}, {}, {}) max_grid={} max_storage={} f32_storage={}",
            hw.max_bindings,
            hw.max_compute_workgroup_storage_size,
            hw.max_compute_invocations_per_workgroup,
            hw.max_compute_workgroup_size_x,
            hw.max_compute_workgroup_size_y,
            hw.max_compute_workgroup_size_z,
            hw.max_compute_workgroups_per_dimension,
            hw.max_storage_buffer_binding_size,
            hw.supports_f32_storage
        );
        assert!(can_wgpu_fused_flash_pair_bias::<WgpuAd>(&wdev, 4, 64, 6, 32, 32));
        assert!(!can_wgpu_fused_flash_pair_bias::<WgpuAd>(&wdev, 4, 65, 6, 32, 32));
        assert!(!can_wgpu_fused_flash_pair_bias::<WgpuAd>(&wdev, 4, 32, 6, 16, 32));
        assert!(!can_wgpu_fused_flash_pair_bias::<WgpuAd>(&wdev, 4, 32, 6, 32, 65));
        set_w38a_hw_overrides(7, 0);
        assert!(!can_wgpu_fused_flash_pair_bias::<WgpuAd>(&wdev, 4, 64, 6, 32, 32));
        assert!(can_wgpu_fused_flash_pair_bias::<WgpuPlain>(&wdev, 4, 64, 6, 32, 32));
        set_w38a_hw_overrides(0, 8_192);
        assert!(!can_wgpu_fused_flash_pair_bias::<WgpuAd>(&wdev, 4, 64, 6, 32, 32));
        assert!(can_wgpu_fused_flash_pair_bias::<WgpuPlain>(&wdev, 4, 16, 6, 32, 32));
        assert!(!can_wgpu_fused_flash_pair_bias::<WgpuPlain>(&wdev, 4, 32, 6, 32, 32));
        set_w38a_hw_overrides(0, 0);

        let mut max_fwd = 0.0f32;
        let mut max_dqkv = 0.0f32;
        let mut max_dweff = 0.0f32;

        // 1. Exhaustive N={1, 15, 16, 31, 32, 63, 64}, tactical & generic (pb<=32 and pb=48>32),
        //    static broadcast & Smolgen per-batch, partial-masked & all-masked rows,
        //    and simulated 16 KiB WebGPU SMEM (2-tile online softmax on N=63, 64).
        #[allow(clippy::type_complexity)]
        let configs: &[(usize, usize, usize, usize, bool, bool, bool, usize)] = &[
            // (B, N, H, pb, is_tactical, per_batch_weff, all_masked_b0, smem_override)
            (2, 1, 2, 32, true, false, false, 0),
            (3, 1, 2, 32, true, true, true, 0),
            (2, 15, 3, 32, true, false, false, 0),
            (2, 15, 2, 12, false, true, true, 0),
            (3, 16, 4, 32, true, false, false, 0),
            (2, 16, 2, 48, false, false, false, 0),
            (2, 31, 3, 32, true, true, false, 0),
            (2, 31, 2, 48, false, true, true, 0),
            (3, 32, 4, 32, true, false, true, 0),
            (2, 63, 3, 32, true, false, false, 0),
            (2, 63, 2, 48, false, true, true, 16_384),
            (2, 64, 6, 32, true, false, true, 0),
            (2, 64, 6, 32, true, true, false, 0),
            (2, 64, 3, 32, true, false, true, 16_384),
            (2, 64, 2, 48, false, false, false, 16_384),
        ];

        for (ci, &(b, n, h, pb, is_tactical, per_batch, all_masked_b0, smem_ov)) in
            configs.iter().enumerate()
        {
            set_w38a_hw_overrides(0, smem_ov);
            let d = h * 32;
            let scale = 1.0f32 / (32.0f32).sqrt();
            let b_eff = if per_batch { b } else { 1 };
            let seed = 38_000 + (ci as u64) * 131;

            let qkv_v = rand_vec(b * n * 3 * d, seed, 0.7);
            let weff_v = rand_vec(b_eff * h * pb, seed + 1, 0.4);
            let wout_v = rand_vec(b * n * d, seed + 2, 0.6);

            let mut rng = SplitMix64::new(seed + 3);
            let code_mod = if is_tactical {
                PairBiasSpec::JOINT_COUNT as u64
            } else {
                pb as u64
            };
            let mut codes_v: Vec<i32> = (0..b * n * n)
                .map(|_| (rng.next_u64() % code_mod) as i32)
                .collect();
            // Exercise negative & >max clamping on every case.
            codes_v[0] = -7;
            if let Some(last) = codes_v.last_mut() {
                *last = (code_mod as i32) + 99;
            }

            let mut pad_v = vec![0.0f32; b * n];
            for bi in 0..b {
                if all_masked_b0 && bi == 0 {
                    for j in 0..n {
                        pad_v[bi * n + j] = -1e9f32;
                    }
                } else if n >= 3 {
                    pad_v[bi * n + (n - 1)] = -1e9f32;
                }
            }

            // CPU NdArray reference
            let qkv_c = Tensor::<CpuB, 3>::from_data(TensorData::new(qkv_v.clone(), [b, n, 3 * d]), &cdev)
                .require_grad();
            let weff_c = Tensor::<CpuB, 3>::from_data(TensorData::new(weff_v.clone(), [b_eff, h, pb]), &cdev)
                .require_grad();
            let pad_c = Tensor::<CpuB, 2>::from_data(TensorData::new(pad_v.clone(), [b, n]), &cdev);
            let wout_c = Tensor::<CpuB, 3>::from_data(TensorData::new(wout_v.clone(), [b, n, d]), &cdev);
            let out_c = flash_pair_ref_cpu(
                qkv_c.clone(),
                &codes_v,
                weff_c.clone(),
                pad_c,
                scale,
                h,
                is_tactical,
                &cdev,
            );
            let out_c_v = out_c.clone().inner().into_data().to_vec::<f32>().unwrap();
            let gc = (out_c * wout_c).sum().backward();
            let dqkv_c_v = qkv_c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();
            let dweff_c_v = weff_c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();

            // WGPU Autodiff fused path
            let qkv_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(qkv_v.clone(), [b, n, 3 * d]), &wdev)
                .require_grad();
            let codes_w = Tensor::<WgpuAd, 3, BurnInt>::from_data(
                TensorData::new(codes_v.clone(), [b, n, n]),
                &wdev,
            );
            let weff_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(weff_v.clone(), [b_eff, h, pb]), &wdev)
                .require_grad();
            let pad_w = Tensor::<WgpuAd, 2>::from_data(TensorData::new(pad_v.clone(), [b, n]), &wdev);
            let wout_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wout_v.clone(), [b, n, d]), &wdev);

            let out_w = try_wgpu_fused_flash_pair_bias_attn_packed_qkv(
                qkv_w.clone(),
                codes_w.clone(),
                weff_w.clone(),
                pad_w.clone(),
                scale,
                h,
                is_tactical,
            )
            .expect("WgpuAd flash pair attn must dispatch");
            let out_w_v = out_w.clone().inner().into_data().to_vec::<f32>().unwrap();
            let gw = (out_w * wout_w).sum().backward();
            let dqkv_w_v = qkv_w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();
            let dweff_w_v = weff_w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();

            let e_fwd = max_abs_diff(&out_c_v, &out_w_v);
            let e_dqkv = max_abs_diff(&dqkv_c_v, &dqkv_w_v);
            let e_dweff = max_abs_diff(&dweff_c_v, &dweff_w_v);
            max_fwd = max_fwd.max(e_fwd);
            max_dqkv = max_dqkv.max(e_dqkv);
            max_dweff = max_dweff.max(e_dweff);

            assert!(
                e_fwd < 2e-5,
                "[case {ci} B={b} N={n} H={h} pb={pb} tact={is_tactical} per_b={per_batch} allmask={all_masked_b0} smem={smem_ov}] fwd err={e_fwd:.2e}"
            );
            assert!(
                e_dqkv < 1e-4,
                "[case {ci} B={b} N={n} H={h} pb={pb} tact={is_tactical} per_b={per_batch} allmask={all_masked_b0} smem={smem_ov}] dqkv err={e_dqkv:.2e}"
            );
            assert!(
                e_dweff < 2e-4,
                "[case {ci} B={b} N={n} H={h} pb={pb} tact={is_tactical} per_b={per_batch} allmask={all_masked_b0} smem={smem_ov}] dweff err={e_dweff:.2e}"
            );

            // Also verify plain Wgpu, Vulkan<u8> Autodiff (partial grad tracking: qkv-only & weff-only),
            // and Vulkan<u8> plain on representative cases.
            if ci == 0 || ci == 8 || ci == 11 || ci == 13 {
                let out_p = try_wgpu_fused_flash_pair_bias_attn_packed_qkv(
                    Tensor::<WgpuPlain, 3>::from_data(TensorData::new(qkv_v.clone(), [b, n, 3 * d]), &wdev),
                    Tensor::<WgpuPlain, 3, BurnInt>::from_data(TensorData::new(codes_v.clone(), [b, n, n]), &wdev),
                    Tensor::<WgpuPlain, 3>::from_data(TensorData::new(weff_v.clone(), [b_eff, h, pb]), &wdev),
                    Tensor::<WgpuPlain, 2>::from_data(TensorData::new(pad_v.clone(), [b, n]), &wdev),
                    scale,
                    h,
                    is_tactical,
                )
                .expect("WgpuPlain flash");
                assert!(max_abs_diff(&out_c_v, &out_p.into_data().to_vec::<f32>().unwrap()) < 2e-5);

                // Vulkan<u8> qkv-only tracked
                let qvk = Tensor::<VulkanAd, 3>::from_data(TensorData::new(qkv_v.clone(), [b, n, 3 * d]), &wdev)
                    .require_grad();
                let cvk = Tensor::<VulkanAd, 3, BurnInt>::from_data(TensorData::new(codes_v.clone(), [b, n, n]), &wdev);
                let wvk = Tensor::<VulkanAd, 3>::from_data(TensorData::new(weff_v.clone(), [b_eff, h, pb]), &wdev);
                let pvk = Tensor::<VulkanAd, 2>::from_data(TensorData::new(pad_v.clone(), [b, n]), &wdev);
                let wovk = Tensor::<VulkanAd, 3>::from_data(TensorData::new(wout_v.clone(), [b, n, d]), &wdev);
                let ovk = try_wgpu_fused_flash_pair_bias_attn_packed_qkv(
                    qvk.clone(),
                    cvk.clone(),
                    wvk,
                    pvk.clone(),
                    scale,
                    h,
                    is_tactical,
                )
                .expect("VulkanAd qkv-only");
                let gvk = (ovk * wovk.clone()).sum().backward();
                assert!(
                    max_abs_diff(&dqkv_c_v, &qvk.grad(&gvk).unwrap().into_data().to_vec::<f32>().unwrap())
                        < 1e-4
                );

                // Vulkan<u8> weff-only tracked
                let qvk2 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(qkv_v.clone(), [b, n, 3 * d]), &wdev);
                let wvk2 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(weff_v.clone(), [b_eff, h, pb]), &wdev)
                    .require_grad();
                let ovk2 = try_wgpu_fused_flash_pair_bias_attn_packed_qkv(
                    qvk2,
                    cvk,
                    wvk2.clone(),
                    pvk,
                    scale,
                    h,
                    is_tactical,
                )
                .expect("VulkanAd weff-only");
                let gvk2 = (ovk2 * wovk).sum().backward();
                assert!(
                    max_abs_diff(&dweff_c_v, &wvk2.grad(&gvk2).unwrap().into_data().to_vec::<f32>().unwrap())
                        < 2e-4
                );

                let out_vp = try_wgpu_fused_flash_pair_bias_attn_packed_qkv(
                    Tensor::<VulkanPlain, 3>::from_data(TensorData::new(qkv_v, [b, n, 3 * d]), &wdev),
                    Tensor::<VulkanPlain, 3, BurnInt>::from_data(TensorData::new(codes_v, [b, n, n]), &wdev),
                    Tensor::<VulkanPlain, 3>::from_data(TensorData::new(weff_v, [b_eff, h, pb]), &wdev),
                    Tensor::<VulkanPlain, 2>::from_data(TensorData::new(pad_v, [b, n]), &wdev),
                    scale,
                    h,
                    is_tactical,
                )
                .expect("VulkanPlain flash");
                assert!(max_abs_diff(&out_c_v, &out_vp.into_data().to_vec::<f32>().unwrap()) < 2e-5);
            }
        }
        set_w38a_hw_overrides(0, 0);

        // 2. Central Finite-Difference gradient check on WGPU packed-QKV FlashAttention
        let (fb, fn_, fh, fpb) = (2usize, 35usize, 2usize, 32usize);
        let fd = fh * 32;
        let fscale = 1.0f32 / (32.0f32).sqrt();
        let fqkv = rand_vec(fb * fn_ * 3 * fd, 38_901, 0.5);
        let fweff = rand_vec(fh * fpb, 38_902, 0.35);
        let fwout = rand_vec(fb * fn_ * fd, 38_903, 0.5);
        let mut frng = SplitMix64::new(38_904);
        let fcodes: Vec<i32> = (0..fb * fn_ * fn_)
            .map(|_| (frng.next_u64() % PairBiasSpec::JOINT_COUNT as u64) as i32)
            .collect();
        let mut fpad = vec![0.0f32; fb * fn_];
        fpad[fn_ - 1] = -1e9f32;

        let eval_fd = |qv: &[f32], wv: &[f32]| -> f64 {
            let qt = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(qv.to_vec(), [fb, fn_, 3 * fd]), &wdev);
            let ct = Tensor::<WgpuPlain, 3, BurnInt>::from_data(TensorData::new(fcodes.clone(), [fb, fn_, fn_]), &wdev);
            let wt = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(wv.to_vec(), [1, fh, fpb]), &wdev);
            let pt = Tensor::<WgpuPlain, 2>::from_data(TensorData::new(fpad.clone(), [fb, fn_]), &wdev);
            let ot = try_wgpu_fused_flash_pair_bias_attn_packed_qkv(qt, ct, wt, pt, fscale, fh, true)
                .unwrap();
            let ov = ot.into_data().to_vec::<f32>().unwrap();
            ov.iter()
                .zip(fwout.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum()
        };

        let qt = Tensor::<WgpuAd, 3>::from_data(TensorData::new(fqkv.clone(), [fb, fn_, 3 * fd]), &wdev)
            .require_grad();
        let ct = Tensor::<WgpuAd, 3, BurnInt>::from_data(TensorData::new(fcodes.clone(), [fb, fn_, fn_]), &wdev);
        let wt = Tensor::<WgpuAd, 3>::from_data(TensorData::new(fweff.clone(), [1, fh, fpb]), &wdev)
            .require_grad();
        let pt = Tensor::<WgpuAd, 2>::from_data(TensorData::new(fpad.clone(), [fb, fn_]), &wdev);
        let wot = Tensor::<WgpuAd, 3>::from_data(TensorData::new(fwout.clone(), [fb, fn_, fd]), &wdev);
        let ot = try_wgpu_fused_flash_pair_bias_attn_packed_qkv(
            qt.clone(),
            ct,
            wt.clone(),
            pt,
            fscale,
            fh,
            true,
        )
        .unwrap();
        let fg = (ot * wot).sum().backward();
        let ad_dqkv = qt.grad(&fg).unwrap().into_data().to_vec::<f32>().unwrap();
        let ad_dweff = wt.grad(&fg).unwrap().into_data().to_vec::<f32>().unwrap();

        let h_fd = 1e-3f32;
        let mut max_fd_err = 0.0f32;
        for &idx in &[0usize, fd + 7, 2 * fd + 31, fqkv.len() - 1] {
            let mut qp = fqkv.clone();
            let mut qm = fqkv.clone();
            qp[idx] += h_fd;
            qm[idx] -= h_fd;
            let num = ((eval_fd(&qp, &fweff) - eval_fd(&qm, &fweff)) / (2.0 * h_fd as f64)) as f32;
            max_fd_err = max_fd_err.max((num - ad_dqkv[idx]).abs());
        }
        for &idx in &[0usize, 17, 31, fweff.len() - 1] {
            let mut wp = fweff.clone();
            let mut wm = fweff.clone();
            wp[idx] += h_fd;
            wm[idx] -= h_fd;
            let num = ((eval_fd(&fqkv, &wp) - eval_fd(&fqkv, &wm)) / (2.0 * h_fd as f64)) as f32;
            max_fd_err = max_fd_err.max((num - ad_dweff[idx]).abs());
        }

        eprintln!(
            "[Wave38A isolated parity] 15 configs (N=1..64, tactical+generic pb<=48, static+smolgen, all-masked, 16KiB-tiled): fwd={max_fwd:.2e} dqkv={max_dqkv:.2e} dweff={max_dweff:.2e} | central_FD={max_fd_err:.2e}"
        );
        assert!(max_fd_err < 5e-3, "Wave38A central FD err={max_fd_err:.2e}");
    }

    fn gather_pair_add_ref_cpu(
        act_e: Tensor<CpuB, 3>,
        actor_e: Tensor<CpuB, 3>,
        target_e: Tensor<CpuB, 3>,
        actor_idx: &[i32],
        target_idx: &[i32],
        cdev: &NdArrayDevice,
    ) -> Tensor<CpuB, 3> {
        let [b, a, _] = act_e.dims();
        let [_, n, _] = actor_e.dims();
        let ai_t = Tensor::<CpuB, 2, BurnInt>::from_data(TensorData::new(actor_idx.to_vec(), [b, a]), cdev);
        let ti_t = Tensor::<CpuB, 2, BurnInt>::from_data(TensorData::new(target_idx.to_vec(), [b, a]), cdev);
        let n_range = Tensor::<CpuB, 1, BurnInt>::arange(0..n as i64, cdev).reshape([1, 1, n]);
        let a_oh = ai_t.reshape([b, a, 1]).equal(n_range.clone()).float();
        let t_oh = ti_t.reshape([b, a, 1]).equal(n_range).float();
        act_e + a_oh.matmul(actor_e) + t_oh.matmul(target_e)
    }

    fn policy_cross_attn_ref_cpu(
        q: Tensor<CpuB, 3>,
        k: Tensor<CpuB, 3>,
        v: Tensor<CpuB, 3>,
        pad_penalty: Tensor<CpuB, 2>,
        scale: f32,
        n_heads: usize,
    ) -> Tensor<CpuB, 3> {
        let [b, a, d] = q.dims();
        let [_, n, _] = k.dims();
        let hd = d / n_heads;
        let bh = b * n_heads;
        let q_h = q
            .reshape([b, a, n_heads, hd])
            .swap_dims(1, 2)
            .reshape([bh, a, hd]);
        let k_t = k
            .reshape([b, n, n_heads, hd])
            .swap_dims(1, 2)
            .reshape([bh, n, hd])
            .swap_dims(1, 2);
        let v_h = v
            .reshape([b, n, n_heads, hd])
            .swap_dims(1, 2)
            .reshape([bh, n, hd]);
        let scores = q_h.matmul(k_t).reshape([b, n_heads, a, n]) * scale
            + pad_penalty.reshape([b, 1, 1, n]);
        let attn = burn_core::tensor::activation::softmax(scores, 3).reshape([bh, a, n]);
        attn.matmul(v_h)
            .reshape([b, n_heads, a, hd])
            .swap_dims(1, 2)
            .reshape([b, a, d])
    }

    fn smolgen_blend_ref_cpu(
        ab: Tensor<CpuB, 2>,
        w1: Tensor<CpuB, 3>,
        w2: Tensor<CpuB, 3>,
    ) -> Tensor<CpuB, 3> {
        let [b, ab_dim] = ab.dims();
        let nh = ab_dim / 2;
        let alpha = ab.clone().slice([0..b, 0..nh]).reshape([b, nh, 1]);
        let beta = ab.slice([0..b, nh..2 * nh]).reshape([b, nh, 1]);
        let g1 = alpha.tanh() * 0.5 + 1.0;
        let g2 = beta.tanh() * 0.5;
        w1 * g1 + w2 * g2
    }

    #[test]
    #[ignore = "Wave 39A: Isolated WGPU Vulkan SPIR-V Wave 38A safety + gather_pair_add + policy_cross_attn + extract_row0 + smolgen_blend fwd/bwd/partial-grad/guard/FD parity; run with --ignored --nocapture --test-threads=1"]
    fn wgpu_wave39a_isolated_parity() {
        let _guard = SwitchGuard;
        set_flash_attn_switch(true);
        set_policy_switches(true, true, true);
        set_w38a_hw_overrides(0, 0);
        set_w39a_cnt_y_override(0);

        let wdev = init_wgpu_device();
        let cdev = NdArrayDevice::default();

        // 0. Wave 38A safety checks:
        //    (a) Stage-2 2D grid `(H, pb, 1)` guards `pb <= max_cnt_y` for Autodiff.
        set_w39a_cnt_y_override(31);
        assert!(!can_wgpu_fused_flash_pair_bias::<WgpuAd>(&wdev, 4, 32, 6, 32, 32));
        assert!(can_wgpu_fused_flash_pair_bias::<WgpuAd>(&wdev, 4, 32, 6, 32, 16));
        assert!(can_wgpu_fused_flash_pair_bias::<WgpuPlain>(&wdev, 4, 32, 6, 32, 32));
        set_w39a_cnt_y_override(0);

        //    (b) Large / cancellation-sensitive logits stress on aligned `dot * scale` FlashAttn.
        {
            let (b, n, h, pb) = (2usize, 32usize, 2usize, 32usize);
            let d = h * 32;
            let scale = 1.0f32 / (32.0f32).sqrt();
            let mut qkv_v = rand_vec(b * n * 3 * d, 39_001, 0.5);
            // Inject huge opposite-sign cancellation pairs in Q & K so `(q*scale)*k` vs `(q*k)*scale`
            // would otherwise diverge in ULP and blow up `exp(sc - m_i)` in backward recomputation.
            for bi in 0..b {
                for i in 0..n {
                    for hi in 0..h {
                        let q_off = (bi * n + i) * 3 * d + hi * 32;
                        let k_off = q_off + d;
                        qkv_v[q_off] = 64.0 + (i as f32) * 0.13;
                        qkv_v[q_off + 1] = -64.0;
                        qkv_v[k_off] = 64.0;
                        qkv_v[k_off + 1] = 64.0 + (hi as f32) * 0.07;
                    }
                }
            }
            let weff_v = rand_vec(h * pb, 39_002, 2.0);
            let wout_v = rand_vec(b * n * d, 39_003, 0.5);
            let mut rng = SplitMix64::new(39_004);
            let codes_v: Vec<i32> = (0..b * n * n)
                .map(|_| (rng.next_u64() % PairBiasSpec::JOINT_COUNT as u64) as i32)
                .collect();
            let pad_v = vec![0.0f32; b * n];

            let qkv_c = Tensor::<CpuB, 3>::from_data(TensorData::new(qkv_v.clone(), [b, n, 3 * d]), &cdev)
                .require_grad();
            let weff_c = Tensor::<CpuB, 3>::from_data(TensorData::new(weff_v.clone(), [1, h, pb]), &cdev)
                .require_grad();
            let pad_c = Tensor::<CpuB, 2>::from_data(TensorData::new(pad_v.clone(), [b, n]), &cdev);
            let wout_c = Tensor::<CpuB, 3>::from_data(TensorData::new(wout_v.clone(), [b, n, d]), &cdev);
            let oc = flash_pair_ref_cpu(qkv_c.clone(), &codes_v, weff_c.clone(), pad_c, scale, h, true, &cdev);
            let oc_v = oc.clone().inner().into_data().to_vec::<f32>().unwrap();
            let gc = (oc * wout_c).sum().backward();
            let dqkv_c = qkv_c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();
            let dweff_c = weff_c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();

            let qkv_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(qkv_v, [b, n, 3 * d]), &wdev)
                .require_grad();
            let codes_w = Tensor::<WgpuAd, 3, BurnInt>::from_data(TensorData::new(codes_v, [b, n, n]), &wdev);
            let weff_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(weff_v, [1, h, pb]), &wdev)
                .require_grad();
            let pad_w = Tensor::<WgpuAd, 2>::from_data(TensorData::new(pad_v, [b, n]), &wdev);
            let wout_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wout_v, [b, n, d]), &wdev);
            let ow = try_wgpu_fused_flash_pair_bias_attn_packed_qkv(
                qkv_w.clone(),
                codes_w,
                weff_w.clone(),
                pad_w,
                scale,
                h,
                true,
            )
            .expect("W39A aligned flash");
            let ow_v = ow.clone().inner().into_data().to_vec::<f32>().unwrap();
            let gw = (ow * wout_w).sum().backward();
            let dqkv_w = qkv_w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();
            let dweff_w = weff_w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();

            let ef = max_abs_diff(&oc_v, &ow_v);
            let eq = max_abs_diff(&dqkv_c, &dqkv_w);
            let ew = max_abs_diff(&dweff_c, &dweff_w);
            eprintln!("[Wave39A W38A-safety large/cancel logits] fwd={ef:.2e} dqkv={eq:.2e} dweff={ew:.2e}");
            assert!(ef < 2e-4 && eq < 2e-3 && ew < 2e-3);
        }

        // 1. Part A1-1: `try_wgpu_fused_gather_pair_add` across A/N in {1, 15, 16, 31, 32, 63, 64, 70},
        //    duplicate indices, negative/OOB indices, partial grads, and central FD.
        let mut max_g_fwd = 0.0f32;
        let mut max_g_dact = 0.0f32;
        let mut max_g_dactor = 0.0f32;
        let mut max_g_dtarget = 0.0f32;

        let gather_cases: &[(usize, usize, usize, usize)] = &[
            (2, 1, 1, 32),
            (2, 15, 16, 64),
            (3, 16, 64, 128),
            (2, 31, 31, 128),
            (2, 32, 15, 128),
            (2, 63, 63, 128),
            (2, 64, 64, 128),
            (2, 70, 70, 128),
            (2, 70, 1, 37), // all duplicate / OOB stress + non-multiple-of-32 D
        ];

        for (ci, &(b, a, n, d)) in gather_cases.iter().enumerate() {
            let seed = 39_100 + (ci as u64) * 71;
            let act_v = rand_vec(b * a * d, seed, 0.7);
            let ae_v = rand_vec(b * n * d, seed + 1, 0.7);
            let te_v = rand_vec(b * n * d, seed + 2, 0.7);
            let wout_v = rand_vec(b * a * d, seed + 3, 0.6);
            let mut rng = SplitMix64::new(seed + 4);
            let mut ai_v: Vec<i32> = (0..b * a)
                .map(|k| {
                    if k % 7 == 0 {
                        -1
                    } else if k % 11 == 0 {
                        (n as i32) + 5
                    } else if k % 5 == 0 {
                        0 // heavy duplicate index 0
                    } else {
                        (rng.next_u64() % n as u64) as i32
                    }
                })
                .collect();
            let mut ti_v: Vec<i32> = (0..b * a)
                .map(|k| {
                    if k % 6 == 0 {
                        -99
                    } else if k % 13 == 0 {
                        n as i32
                    } else if k % 4 == 0 {
                        (n - 1) as i32 // heavy duplicate index n-1
                    } else {
                        (rng.next_u64() % n as u64) as i32
                    }
                })
                .collect();
            // Guarantee at least one negative, one OOB, and duplicate in every case.
            ai_v[0] = -3;
            ti_v[0] = (n as i32) + 2;

            let act_c = Tensor::<CpuB, 3>::from_data(TensorData::new(act_v.clone(), [b, a, d]), &cdev).require_grad();
            let ae_c = Tensor::<CpuB, 3>::from_data(TensorData::new(ae_v.clone(), [b, n, d]), &cdev).require_grad();
            let te_c = Tensor::<CpuB, 3>::from_data(TensorData::new(te_v.clone(), [b, n, d]), &cdev).require_grad();
            let wout_c = Tensor::<CpuB, 3>::from_data(TensorData::new(wout_v.clone(), [b, a, d]), &cdev);
            let oc = gather_pair_add_ref_cpu(act_c.clone(), ae_c.clone(), te_c.clone(), &ai_v, &ti_v, &cdev);
            let oc_v = oc.clone().inner().into_data().to_vec::<f32>().unwrap();
            let gc = (oc * wout_c).sum().backward();
            let dact_c = act_c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();
            let dae_c = ae_c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();
            let dte_c = te_c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();

            let act_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(act_v.clone(), [b, a, d]), &wdev).require_grad();
            let ae_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(ae_v.clone(), [b, n, d]), &wdev).require_grad();
            let te_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(te_v.clone(), [b, n, d]), &wdev).require_grad();
            let ai_w = Tensor::<WgpuAd, 2, BurnInt>::from_data(TensorData::new(ai_v.clone(), [b, a]), &wdev);
            let ti_w = Tensor::<WgpuAd, 2, BurnInt>::from_data(TensorData::new(ti_v.clone(), [b, a]), &wdev);
            let wout_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wout_v.clone(), [b, a, d]), &wdev);
            let ow = try_wgpu_fused_gather_pair_add(
                act_w.clone(),
                ae_w.clone(),
                te_w.clone(),
                ai_w,
                ti_w,
            )
            .expect("WgpuAd gather_pair_add must dispatch");
            let ow_v = ow.clone().inner().into_data().to_vec::<f32>().unwrap();
            let gw = (ow * wout_w).sum().backward();
            let dact_w = act_w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();
            let dae_w = ae_w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();
            let dte_w = te_w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();

            max_g_fwd = max_g_fwd.max(max_abs_diff(&oc_v, &ow_v));
            max_g_dact = max_g_dact.max(max_abs_diff(&dact_c, &dact_w));
            max_g_dactor = max_g_dactor.max(max_abs_diff(&dae_c, &dae_w));
            max_g_dtarget = max_g_dtarget.max(max_abs_diff(&dte_c, &dte_w));

            // Partial grad tracking (actor-only & target-only) + plain Vulkan<u8> on representative cases.
            if ci == 2 || ci == 7 {
                let act_p = Tensor::<VulkanAd, 3>::from_data(TensorData::new(act_v.clone(), [b, a, d]), &wdev);
                let ae_p = Tensor::<VulkanAd, 3>::from_data(TensorData::new(ae_v.clone(), [b, n, d]), &wdev).require_grad();
                let te_p = Tensor::<VulkanAd, 3>::from_data(TensorData::new(te_v.clone(), [b, n, d]), &wdev);
                let ai_p = Tensor::<VulkanAd, 2, BurnInt>::from_data(TensorData::new(ai_v.clone(), [b, a]), &wdev);
                let ti_p = Tensor::<VulkanAd, 2, BurnInt>::from_data(TensorData::new(ti_v.clone(), [b, a]), &wdev);
                let wo_p = Tensor::<VulkanAd, 3>::from_data(TensorData::new(wout_v.clone(), [b, a, d]), &wdev);
                let op = try_wgpu_fused_gather_pair_add(act_p, ae_p.clone(), te_p, ai_p.clone(), ti_p.clone()).unwrap();
                let gp = (op * wo_p.clone()).sum().backward();
                assert!(max_abs_diff(&dae_c, &ae_p.grad(&gp).unwrap().into_data().to_vec::<f32>().unwrap()) < 1e-5);

                let act_p2 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(act_v.clone(), [b, a, d]), &wdev);
                let ae_p2 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(ae_v.clone(), [b, n, d]), &wdev);
                let te_p2 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(te_v.clone(), [b, n, d]), &wdev).require_grad();
                let op2 = try_wgpu_fused_gather_pair_add(act_p2, ae_p2, te_p2.clone(), ai_p, ti_p).unwrap();
                let gp2 = (op2 * wo_p).sum().backward();
                assert!(max_abs_diff(&dte_c, &te_p2.grad(&gp2).unwrap().into_data().to_vec::<f32>().unwrap()) < 1e-5);

                let out_vp = try_wgpu_fused_gather_pair_add(
                    Tensor::<VulkanPlain, 3>::from_data(TensorData::new(act_v, [b, a, d]), &wdev),
                    Tensor::<VulkanPlain, 3>::from_data(TensorData::new(ae_v, [b, n, d]), &wdev),
                    Tensor::<VulkanPlain, 3>::from_data(TensorData::new(te_v, [b, n, d]), &wdev),
                    Tensor::<VulkanPlain, 2, BurnInt>::from_data(TensorData::new(ai_v, [b, a]), &wdev),
                    Tensor::<VulkanPlain, 2, BurnInt>::from_data(TensorData::new(ti_v, [b, a]), &wdev),
                )
                .unwrap();
                assert!(max_abs_diff(&oc_v, &out_vp.into_data().to_vec::<f32>().unwrap()) < 1e-5);
            }
        }
        assert!(max_g_fwd < 1e-5 && max_g_dact < 1e-5 && max_g_dactor < 2e-5 && max_g_dtarget < 2e-5);

        // 2. Part A1-2: `try_wgpu_fused_policy_cross_attn` guards, rectangular A/N sweep
        //    {1, 15, 16, 31, 32, 63, 64} + A=70/N=70 fallback, all-masked, large/cancel logits,
        //    16 KiB SMEM override, partial grads (dQ-only, dK-only, dV-only), and central FD.
        assert!(can_wgpu_fused_policy_cross_attn::<WgpuAd>(&wdev, 4, 16, 64, 4, 32));
        assert!(!can_wgpu_fused_policy_cross_attn::<WgpuAd>(&wdev, 4, 70, 64, 4, 32));
        assert!(!can_wgpu_fused_policy_cross_attn::<WgpuAd>(&wdev, 4, 16, 70, 4, 32));
        assert!(!can_wgpu_fused_policy_cross_attn::<WgpuAd>(&wdev, 4, 16, 32, 4, 16));
        set_w38a_hw_overrides(10, 0);
        assert!(!can_wgpu_fused_policy_cross_attn::<WgpuAd>(&wdev, 4, 16, 64, 4, 32));
        assert!(can_wgpu_fused_policy_cross_attn::<WgpuPlain>(&wdev, 4, 16, 64, 4, 32));
        set_w38a_hw_overrides(0, 0);

        // Verify A=70 / N=70 cleanly returns Err without panicking.
        {
            let q70 = Tensor::<WgpuAd, 3>::zeros([1, 70, 64], &wdev);
            let k70 = Tensor::<WgpuAd, 3>::zeros([1, 16, 64], &wdev);
            let v70 = Tensor::<WgpuAd, 3>::zeros([1, 16, 64], &wdev);
            let p70 = Tensor::<WgpuAd, 2>::zeros([1, 16], &wdev);
            assert!(try_wgpu_fused_policy_cross_attn(q70, k70, v70, p70, 0.1767767, 2).is_err());
        }

        let mut max_x_fwd = 0.0f32;
        let mut max_x_dq = 0.0f32;
        let mut max_x_dk = 0.0f32;
        let mut max_x_dv = 0.0f32;

        #[allow(clippy::type_complexity)]
        let xattn_cases: &[(usize, usize, usize, usize, bool, bool, usize)] = &[
            // (B, A, N, H, all_masked_b0, cancel_logits, smem_override)
            (2, 1, 1, 2, false, false, 0),
            (2, 1, 64, 4, true, false, 0),
            (2, 64, 1, 4, false, false, 0),
            (2, 15, 16, 4, false, false, 0),
            (3, 16, 15, 4, true, false, 0),
            (2, 16, 31, 4, false, false, 0),
            (2, 31, 32, 4, true, true, 0),
            (2, 32, 63, 4, false, false, 0),
            (2, 16, 64, 4, true, false, 0),
            (2, 16, 64, 4, true, false, 16_384),
            (2, 63, 64, 4, false, false, 16_384),
            (2, 64, 64, 4, true, true, 0),
        ];

        for (ci, &(b, a, n, h, all_masked_b0, cancel_logits, smem_ov)) in
            xattn_cases.iter().enumerate()
        {
            set_w38a_hw_overrides(0, smem_ov);
            let d = h * 32;
            let scale = 1.0f32 / (32.0f32).sqrt();
            let seed = 39_300 + (ci as u64) * 97;
            let mut q_v = rand_vec(b * a * d, seed, 0.7);
            let mut k_v = rand_vec(b * n * d, seed + 1, 0.7);
            let v_v = rand_vec(b * n * d, seed + 2, 0.7);
            let wout_v = rand_vec(b * a * d, seed + 3, 0.6);
            if cancel_logits {
                for bi in 0..b {
                    for i in 0..a {
                        let q_off = (bi * a + i) * d;
                        q_v[q_off] = 48.0 + (i as f32) * 0.11;
                        q_v[q_off + 1] = -48.0;
                    }
                    for j in 0..n {
                        let k_off = (bi * n + j) * d;
                        k_v[k_off] = 48.0;
                        k_v[k_off + 1] = 48.0 + (j as f32) * 0.05;
                    }
                }
            }
            let mut pad_v = vec![0.0f32; b * n];
            for bi in 0..b {
                if all_masked_b0 && bi == 0 {
                    for j in 0..n {
                        pad_v[bi * n + j] = -1e9f32;
                    }
                } else if n >= 3 {
                    pad_v[bi * n + (n - 1)] = -1e9f32;
                }
            }

            let q_c = Tensor::<CpuB, 3>::from_data(TensorData::new(q_v.clone(), [b, a, d]), &cdev).require_grad();
            let k_c = Tensor::<CpuB, 3>::from_data(TensorData::new(k_v.clone(), [b, n, d]), &cdev).require_grad();
            let v_c = Tensor::<CpuB, 3>::from_data(TensorData::new(v_v.clone(), [b, n, d]), &cdev).require_grad();
            let pad_c = Tensor::<CpuB, 2>::from_data(TensorData::new(pad_v.clone(), [b, n]), &cdev);
            let wout_c = Tensor::<CpuB, 3>::from_data(TensorData::new(wout_v.clone(), [b, a, d]), &cdev);
            let oc = policy_cross_attn_ref_cpu(q_c.clone(), k_c.clone(), v_c.clone(), pad_c, scale, h);
            let oc_v = oc.clone().inner().into_data().to_vec::<f32>().unwrap();
            let gc = (oc * wout_c).sum().backward();
            let dq_c = q_c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();
            let dk_c = k_c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();
            let dv_c = v_c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();

            let q_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(q_v.clone(), [b, a, d]), &wdev).require_grad();
            let k_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(k_v.clone(), [b, n, d]), &wdev).require_grad();
            let v_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(v_v.clone(), [b, n, d]), &wdev).require_grad();
            let pad_w = Tensor::<WgpuAd, 2>::from_data(TensorData::new(pad_v.clone(), [b, n]), &wdev);
            let wout_w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wout_v.clone(), [b, a, d]), &wdev);
            let ow = try_wgpu_fused_policy_cross_attn(q_w.clone(), k_w.clone(), v_w.clone(), pad_w, scale, h)
                .expect("WgpuAd policy_cross_attn must dispatch");
            let ow_v = ow.clone().inner().into_data().to_vec::<f32>().unwrap();
            let gw = (ow * wout_w).sum().backward();
            let dq_w = q_w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();
            let dk_w = k_w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();
            let dv_w = v_w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();

            let ef = max_abs_diff(&oc_v, &ow_v);
            let eq = max_abs_diff(&dq_c, &dq_w);
            let ek = max_abs_diff(&dk_c, &dk_w);
            let ev = max_abs_diff(&dv_c, &dv_w);
            let tol = if cancel_logits { 2e-3 } else { 2e-4 };
            assert!(ef < tol && eq < tol && ek < tol && ev < tol,
                "[xattn case {ci} B={b} A={a} N={n} smem={smem_ov} cancel={cancel_logits}] fwd={ef:.2e} dq={eq:.2e} dk={ek:.2e} dv={ev:.2e}");
            if !cancel_logits {
                max_x_fwd = max_x_fwd.max(ef);
                max_x_dq = max_x_dq.max(eq);
                max_x_dk = max_x_dk.max(ek);
                max_x_dv = max_x_dv.max(ev);
            }

            // Independent partial grads (dQ-only, dK-only, dV-only) + plain Vulkan<u8>.
            if ci == 8 || ci == 9 {
                let p_vk = Tensor::<VulkanAd, 2>::from_data(TensorData::new(pad_v.clone(), [b, n]), &wdev);
                let wo_vk = Tensor::<VulkanAd, 3>::from_data(TensorData::new(wout_v.clone(), [b, a, d]), &wdev);

                let q1 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(q_v.clone(), [b, a, d]), &wdev).require_grad();
                let k1 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(k_v.clone(), [b, n, d]), &wdev);
                let v1 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(v_v.clone(), [b, n, d]), &wdev);
                let o1 = try_wgpu_fused_policy_cross_attn(q1.clone(), k1, v1, p_vk.clone(), scale, h).unwrap();
                let g1 = (o1 * wo_vk.clone()).sum().backward();
                assert!(max_abs_diff(&dq_c, &q1.grad(&g1).unwrap().into_data().to_vec::<f32>().unwrap()) < 2e-4);

                let q2 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(q_v.clone(), [b, a, d]), &wdev);
                let k2 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(k_v.clone(), [b, n, d]), &wdev).require_grad();
                let v2 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(v_v.clone(), [b, n, d]), &wdev);
                let o2 = try_wgpu_fused_policy_cross_attn(q2, k2.clone(), v2, p_vk.clone(), scale, h).unwrap();
                let g2 = (o2 * wo_vk.clone()).sum().backward();
                assert!(max_abs_diff(&dk_c, &k2.grad(&g2).unwrap().into_data().to_vec::<f32>().unwrap()) < 2e-4);

                let q3 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(q_v.clone(), [b, a, d]), &wdev);
                let k3 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(k_v.clone(), [b, n, d]), &wdev);
                let v3 = Tensor::<VulkanAd, 3>::from_data(TensorData::new(v_v.clone(), [b, n, d]), &wdev).require_grad();
                let o3 = try_wgpu_fused_policy_cross_attn(q3, k3, v3.clone(), p_vk, scale, h).unwrap();
                let g3 = (o3 * wo_vk).sum().backward();
                assert!(max_abs_diff(&dv_c, &v3.grad(&g3).unwrap().into_data().to_vec::<f32>().unwrap()) < 2e-4);

                let ovp = try_wgpu_fused_policy_cross_attn(
                    Tensor::<VulkanPlain, 3>::from_data(TensorData::new(q_v, [b, a, d]), &wdev),
                    Tensor::<VulkanPlain, 3>::from_data(TensorData::new(k_v, [b, n, d]), &wdev),
                    Tensor::<VulkanPlain, 3>::from_data(TensorData::new(v_v, [b, n, d]), &wdev),
                    Tensor::<VulkanPlain, 2>::from_data(TensorData::new(pad_v, [b, n]), &wdev),
                    scale,
                    h,
                )
                .unwrap();
                assert!(max_abs_diff(&oc_v, &ovp.into_data().to_vec::<f32>().unwrap()) < 2e-4);
            }
        }
        set_w38a_hw_overrides(0, 0);

        // 3. Part A2: `try_wgpu_fused_extract_row0` (standalone + in-place grad add) &
        //    `try_wgpu_fused_smolgen_blend` (B=1..260, pb=12..64, partial grads).
        let mut max_r0_err = 0.0f32;
        for &(b, n, d) in &[(2usize, 1usize, 17usize), (4, 16, 66), (5, 32, 192)] {
            let x_v = rand_vec(b * n * d, 39_600 + d as u64, 0.7);
            let wf_v = rand_vec(b * n * d, 39_601 + d as u64, 0.5);
            let wr_v = rand_vec(b * d, 39_602 + d as u64, 0.6);

            // Standalone (`bwd_zero`)
            let xc0 = Tensor::<CpuB, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), &cdev).require_grad();
            let wrc = Tensor::<CpuB, 2>::from_data(TensorData::new(wr_v.clone(), [b, d]), &cdev);
            let h0c = xc0.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
            let h0c_v = h0c.clone().inner().into_data().to_vec::<f32>().unwrap();
            let dx_c0 = xc0.grad(&(h0c * wrc.clone()).sum().backward()).unwrap().into_data().to_vec::<f32>().unwrap();

            let xw0 = Tensor::<WgpuAd, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), &wdev).require_grad();
            let wrw = Tensor::<WgpuAd, 2>::from_data(TensorData::new(wr_v.clone(), [b, d]), &wdev);
            let h0w = try_wgpu_fused_extract_row0(xw0.clone()).expect("extract_row0");
            let h0w_v = h0w.clone().inner().into_data().to_vec::<f32>().unwrap();
            let dx_w0 = xw0.grad(&(h0w * wrw.clone()).sum().backward()).unwrap().into_data().to_vec::<f32>().unwrap();
            max_r0_err = max_r0_err
                .max(max_abs_diff(&h0c_v, &h0w_v))
                .max(max_abs_diff(&dx_c0, &dx_w0));

            // Combined consumer (`bwd_add` in-place accumulation with full-tensor consumer)
            let xc1 = Tensor::<CpuB, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), &cdev).require_grad();
            let wfc = Tensor::<CpuB, 3>::from_data(TensorData::new(wf_v.clone(), [b, n, d]), &cdev);
            let lc = (xc1.clone() * wfc).sum()
                + (xc1.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]) * wrc).sum();
            let dx_c1 = xc1.grad(&lc.backward()).unwrap().into_data().to_vec::<f32>().unwrap();

            let xw1 = Tensor::<WgpuAd, 3>::from_data(TensorData::new(x_v, [b, n, d]), &wdev).require_grad();
            let wfw = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wf_v, [b, n, d]), &wdev);
            let lw = (xw1.clone() * wfw).sum()
                + (try_wgpu_fused_extract_row0(xw1.clone()).unwrap() * wrw).sum();
            let dx_w1 = xw1.grad(&lw.backward()).unwrap().into_data().to_vec::<f32>().unwrap();
            max_r0_err = max_r0_err.max(max_abs_diff(&dx_c1, &dx_w1));
        }
        assert!(max_r0_err < 1e-5, "extract_row0 err={max_r0_err:.2e}");

        let mut max_sg_err = 0.0f32;
        for &(b, nh, pb) in &[(1usize, 2usize, 12usize), (13, 6, 32), (260, 4, 48)] {
            let ab_v = rand_vec(b * 2 * nh, 39_700 + b as u64, 1.5);
            let w1_v = rand_vec(nh * pb, 39_701 + b as u64, 0.5);
            let w2_v = rand_vec(nh * pb, 39_702 + b as u64, 0.5);
            let wo_v = rand_vec(b * nh * pb, 39_703 + b as u64, 0.4);

            let abc = Tensor::<CpuB, 2>::from_data(TensorData::new(ab_v.clone(), [b, 2 * nh]), &cdev).require_grad();
            let w1c = Tensor::<CpuB, 3>::from_data(TensorData::new(w1_v.clone(), [1, nh, pb]), &cdev).require_grad();
            let w2c = Tensor::<CpuB, 3>::from_data(TensorData::new(w2_v.clone(), [1, nh, pb]), &cdev).require_grad();
            let woc = Tensor::<CpuB, 3>::from_data(TensorData::new(wo_v.clone(), [b, nh, pb]), &cdev);
            let oc = smolgen_blend_ref_cpu(abc.clone(), w1c.clone(), w2c.clone());
            let oc_v = oc.clone().inner().into_data().to_vec::<f32>().unwrap();
            let gc = (oc * woc).sum().backward();
            let dab_c = abc.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();
            let dw1_c = w1c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();
            let dw2_c = w2c.grad(&gc).unwrap().into_data().to_vec::<f32>().unwrap();

            let abw = Tensor::<WgpuAd, 2>::from_data(TensorData::new(ab_v.clone(), [b, 2 * nh]), &wdev).require_grad();
            let w1w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(w1_v.clone(), [1, nh, pb]), &wdev).require_grad();
            let w2w = Tensor::<WgpuAd, 3>::from_data(TensorData::new(w2_v.clone(), [1, nh, pb]), &wdev).require_grad();
            let wow = Tensor::<WgpuAd, 3>::from_data(TensorData::new(wo_v.clone(), [b, nh, pb]), &wdev);
            let ow = try_wgpu_fused_smolgen_blend(abw.clone(), w1w.clone(), w2w.clone()).expect("smolgen_blend");
            let ow_v = ow.clone().inner().into_data().to_vec::<f32>().unwrap();
            let gw = (ow * wow).sum().backward();
            let dab_w = abw.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();
            let dw1_w = w1w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();
            let dw2_w = w2w.grad(&gw).unwrap().into_data().to_vec::<f32>().unwrap();

            max_sg_err = max_sg_err
                .max(max_abs_diff(&oc_v, &ow_v))
                .max(max_abs_diff(&dab_c, &dab_w))
                .max(max_abs_diff(&dw1_c, &dw1_w))
                .max(max_abs_diff(&dw2_c, &dw2_w));
        }
        assert!(max_sg_err < 1e-4, "smolgen_blend err={max_sg_err:.2e}");

        // 4. Central Finite-Difference gradient check on `policy_cross_attn` (N=35 > 32, A=17 > 16).
        {
            let (fb, fa, fn_, fh) = (2usize, 17usize, 35usize, 2usize);
            let fd = fh * 32;
            let fscale = 1.0f32 / (32.0f32).sqrt();
            let fq = rand_vec(fb * fa * fd, 39_901, 0.5);
            let fk = rand_vec(fb * fn_ * fd, 39_902, 0.5);
            let fv = rand_vec(fb * fn_ * fd, 39_903, 0.5);
            let fwo = rand_vec(fb * fa * fd, 39_904, 0.5);
            let mut fpad = vec![0.0f32; fb * fn_];
            fpad[fn_ - 1] = -1e9f32;

            let eval_fd = |qv: &[f32], kv: &[f32], vv: &[f32]| -> f64 {
                let qt = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(qv.to_vec(), [fb, fa, fd]), &wdev);
                let kt = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(kv.to_vec(), [fb, fn_, fd]), &wdev);
                let vt = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(vv.to_vec(), [fb, fn_, fd]), &wdev);
                let pt = Tensor::<WgpuPlain, 2>::from_data(TensorData::new(fpad.clone(), [fb, fn_]), &wdev);
                let ot = try_wgpu_fused_policy_cross_attn(qt, kt, vt, pt, fscale, fh).unwrap();
                ot.into_data()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .zip(fwo.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum()
            };

            let qt = Tensor::<WgpuAd, 3>::from_data(TensorData::new(fq.clone(), [fb, fa, fd]), &wdev).require_grad();
            let kt = Tensor::<WgpuAd, 3>::from_data(TensorData::new(fk.clone(), [fb, fn_, fd]), &wdev).require_grad();
            let vt = Tensor::<WgpuAd, 3>::from_data(TensorData::new(fv.clone(), [fb, fn_, fd]), &wdev).require_grad();
            let pt = Tensor::<WgpuAd, 2>::from_data(TensorData::new(fpad.clone(), [fb, fn_]), &wdev);
            let wot = Tensor::<WgpuAd, 3>::from_data(TensorData::new(fwo.clone(), [fb, fa, fd]), &wdev);
            let ot = try_wgpu_fused_policy_cross_attn(qt.clone(), kt.clone(), vt.clone(), pt, fscale, fh).unwrap();
            let fg = (ot * wot).sum().backward();
            let ad_dq = qt.grad(&fg).unwrap().into_data().to_vec::<f32>().unwrap();
            let ad_dk = kt.grad(&fg).unwrap().into_data().to_vec::<f32>().unwrap();
            let ad_dv = vt.grad(&fg).unwrap().into_data().to_vec::<f32>().unwrap();

            let h_fd = 1e-3f32;
            let mut max_fd = 0.0f32;
            for &idx in &[0usize, 37, fq.len() - 1] {
                let (mut p, mut m) = (fq.clone(), fq.clone());
                p[idx] += h_fd;
                m[idx] -= h_fd;
                let num = ((eval_fd(&p, &fk, &fv) - eval_fd(&m, &fk, &fv)) / (2.0 * h_fd as f64)) as f32;
                max_fd = max_fd.max((num - ad_dq[idx]).abs());
            }
            for &idx in &[0usize, 33 * fd + 5, fk.len() - 1] {
                let (mut p, mut m) = (fk.clone(), fk.clone());
                p[idx] += h_fd;
                m[idx] -= h_fd;
                let num = ((eval_fd(&fq, &p, &fv) - eval_fd(&fq, &m, &fv)) / (2.0 * h_fd as f64)) as f32;
                max_fd = max_fd.max((num - ad_dk[idx]).abs());
            }
            for &idx in &[0usize, 33 * fd + 19, fv.len() - 1] {
                let (mut p, mut m) = (fv.clone(), fv.clone());
                p[idx] += h_fd;
                m[idx] -= h_fd;
                let num = ((eval_fd(&fq, &fk, &p) - eval_fd(&fq, &fk, &m)) / (2.0 * h_fd as f64)) as f32;
                max_fd = max_fd.max((num - ad_dv[idx]).abs());
            }
            assert!(max_fd < 5e-3, "Wave39A xattn central FD err={max_fd:.2e}");
            eprintln!(
                "[Wave39A isolated parity] gather(fwd={max_g_fwd:.2e} dact={max_g_dact:.2e} dactor={max_g_dactor:.2e} dtarget={max_g_dtarget:.2e}) | xattn(fwd={max_x_fwd:.2e} dq={max_x_dq:.2e} dk={max_x_dk:.2e} dv={max_x_dv:.2e} fd={max_fd:.2e}) | row0={max_r0_err:.2e} | smolgen_blend={max_sg_err:.2e}"
            );
        }
    }

    // ========================================================================
    // Wave 43A (Stage A0): Portable WGPU Sparse Grouped Expert GEMM Parity,
    // Solo RTX 5070 Ti Vulkan A/B Benchmark, and Separate-Process VRAM Probe
    // ========================================================================

    #[allow(clippy::too_many_arguments)]
    fn cpu_sparse_moe_ref_f32(
        x: &[f32],
        top_k_idx: &[i32],
        top_k_w: &[f32],
        w_gu: &[f32],
        w_dn: &[f32],
        y_shared: Option<&[f32]>,
        t_len: usize,
        d_dim: usize,
        f_dim: usize,
        k: usize,
        top_k: usize,
    ) -> Vec<f32> {
        let mut out = match y_shared {
            Some(ys) => ys.to_vec(),
            None => vec![0.0f32; t_len * d_dim],
        };
        let mut h = vec![0.0f32; f_dim];
        for t in 0..t_len {
            let x_row = &x[t * d_dim..(t + 1) * d_dim];
            let out_row = &mut out[t * d_dim..(t + 1) * d_dim];
            for s in 0..top_k {
                let e_raw = top_k_idx[t * top_k + s];
                let e_u = e_raw as u32;
                if e_u >= (k as u32) {
                    continue;
                }
                let e = e_u as usize;
                let w = top_k_w[t * top_k + s];
                let gu_base = e * d_dim * (2 * f_dim);
                for j in 0..f_dim {
                    let mut g_acc = 0.0f32;
                    let mut u_acc = 0.0f32;
                    for (kk, &xv) in x_row.iter().enumerate() {
                        let row = gu_base + kk * (2 * f_dim);
                        g_acc += xv * w_gu[row + j];
                        u_acc += xv * w_gu[row + f_dim + j];
                    }
                    let sig = 1.0f32 / (1.0f32 + (-g_acc).exp());
                    h[j] = g_acc * sig * u_acc * w;
                }
                let dn_base = e * f_dim * d_dim;
                for c in 0..d_dim {
                    let mut acc = 0.0f32;
                    for j in 0..f_dim {
                        acc += h[j] * w_dn[dn_base + j * d_dim + c];
                    }
                    out_row[c] += acc;
                }
            }
        }
        out
    }

    fn gen_routing_dist(
        t_len: usize,
        k: usize,
        top_k: usize,
        dist: &str,
        seed: u64,
    ) -> (Vec<i32>, Vec<f32>) {
        let mut rng = SplitMix64::new(seed);
        let mut idx = vec![-1i32; t_len * top_k];
        let mut w = vec![0.0f32; t_len * top_k];
        for t in 0..t_len {
            let masked = match dist {
                "all_masked" => true,
                "balanced_masked" => t % 7 == 0,
                "skewed_empty" => t % 11 == 0,
                _ => false,
            };
            if masked {
                continue;
            }
            let mut chosen = Vec::with_capacity(top_k);
            match dist {
                "balanced" | "balanced_masked" => {
                    for s in 0..top_k {
                        chosen.push(((t + s * 3) % k) as i32);
                    }
                }
                "skewed" | "skewed_empty" => {
                    // 80/20 Zipf-like skew, leaving tail experts empty when `skewed_empty`.
                    let active_k = if dist == "skewed_empty" && k >= 4 {
                        k - 2
                    } else {
                        k
                    };
                    let mut s = 0usize;
                    while s < top_k {
                        let r = rng.next_f32();
                        let cand = if r < 0.80 && active_k >= top_k {
                            (s % top_k.min(2)) as i32
                        } else {
                            (rng.next_u64() % active_k as u64) as i32
                        };
                        let mut c = cand;
                        while chosen.contains(&c) {
                            c = ((c as usize + 1) % active_k) as i32;
                        }
                        chosen.push(c);
                        s += 1;
                    }
                }
                "single_hot" => {
                    // Expert 0 gets 100% of slot-0 (and when top_k==1, 100% of all routed load);
                    // for top_k > 1, put all slots on expert 0 to stress max single-expert tile fanout!
                    chosen.resize(top_k, 0i32);
                }
                "single_hot_distinct" => {
                    for s in 0..top_k {
                        chosen.push((s % k) as i32);
                    }
                }
                _ => panic!("unknown dist={dist}"),
            }
            // Generate deterministic positive normalized weights.
            let mut ws = Vec::with_capacity(top_k);
            let mut sum = 0.0f32;
            for _ in 0..top_k {
                let v = 0.2 + rng.next_f32() * 0.8;
                ws.push(v);
                sum += v;
            }
            for s in 0..top_k {
                idx[t * top_k + s] = chosen[s];
                w[t * top_k + s] = ws[s] / sum;
            }
        }
        (idx, w)
    }

    fn init_wgpu_adapter_desc() -> (WgpuDevice, String) {
        static INFO: std::sync::OnceLock<(WgpuDevice, String)> = std::sync::OnceLock::new();
        INFO.get_or_init(|| {
            let dev = WgpuDevice::default();
            let setup = init_setup::<AutoGraphicsApi>(&dev, RuntimeOptions::default());
            let info = setup.adapter.get_info();
            let desc = format!(
                "adapter=\"{}\" vendor=0x{:04x} device=0x{:04x} type={:?} backend={:?} driver=\"{}\" driver_info=\"{}\"",
                info.name, info.vendor, info.device, info.device_type, info.backend, info.driver, info.driver_info
            );
            let dt = format!("{:?}", info.device_type);
            assert!(
                dt == "DiscreteGpu" || dt == "IntegratedGpu",
                "WGPU must be a hardware GPU: {desc}"
            );
            (dev, desc)
        })
        .clone()
    }

    #[test]
    #[ignore = "Wave 43A Stage A0: Portable WGPU Sparse Grouped Expert GEMM + Fused SwiGLU parity (Wgpu<u32> + Vulkan<u8>); run with --ignored --nocapture --test-threads=1"]
    fn wgpu_wave43a_stage0_sparse_moe_gemm_parity() {
        let _guard = SwitchGuard;
        let (wdev, desc) = init_wgpu_adapter_desc();
        eprintln!(
            "[Wave43A Stage A0 Parity] {desc} | note=RTX 5070 Ti Vulkan SPIR-V only, never implies AMD ROCm/CUDA"
        );

        // Verify hardware guard rejects 16 KiB-violating SMEM override cleanly.
        assert!(can_wgpu_sparse_moe_stage0(&wdev, 256, 192, 128, 8, 2));
        set_w38a_hw_overrides(0, 8192);
        assert!(!can_wgpu_sparse_moe_stage0(&wdev, 256, 192, 128, 8, 2));
        set_w38a_hw_overrides(0, 16_384);
        assert!(can_wgpu_sparse_moe_stage0(&wdev, 256, 192, 128, 8, 2));
        set_w38a_hw_overrides(6, 0);
        assert!(!can_wgpu_sparse_moe_stage0(&wdev, 256, 192, 128, 8, 2));
        set_w38a_hw_overrides(0, 0);

        #[allow(clippy::type_complexity)]
        let cases: &[(&str, usize, usize, usize, usize, usize, &str, bool, u64)] = &[
            // (label, T, D, F, K, top_k, dist, add_shared, seed)
            ("t17_d64_f64_k2_tk1_bal", 17, 64, 64, 2, 1, "balanced_masked", true, 43_001),
            ("t17_d68_f72_k8_tk2_skew", 17, 68, 72, 8, 2, "skewed_empty", false, 43_002),
            ("t17_d192_f128_k8_tk2_allmask", 17, 192, 128, 8, 2, "all_masked", true, 43_003),
            ("t256_d64_f64_k8_tk2_bal", 256, 64, 64, 8, 2, "balanced", true, 43_004),
            ("t256_d192_f128_k8_tk2_skew", 256, 192, 128, 8, 2, "skewed_empty", true, 43_005),
            ("t256_d192_f128_k8_tk2_hot", 256, 192, 128, 8, 2, "single_hot", false, 43_006),
            ("t256_d192_f128_k8_tk4_hotd", 256, 192, 128, 8, 4, "single_hot_distinct", true, 43_007),
            ("t256_d64_f128_k32_tk2_bal", 256, 64, 128, 32, 2, "balanced_masked", true, 43_008),
            ("t256_d192_f64_k32_tk4_skew", 256, 192, 64, 32, 4, "skewed_empty", false, 43_009),
            ("t2048_d192_f128_k8_tk2_bal", 2048, 192, 128, 8, 2, "balanced", true, 43_010),
            ("t2048_d192_f128_k8_tk2_skew", 2048, 192, 128, 8, 2, "skewed_empty", true, 43_011),
            ("t2048_d192_f128_k8_tk1_hot", 2048, 192, 128, 8, 1, "single_hot", false, 43_012),
            ("t2048_d64_f64_k32_tk4_bal", 2048, 64, 64, 32, 4, "balanced_masked", true, 43_013),
        ];

        let mut worst_wgpu = 0.0f32;
        let mut worst_vk = 0.0f32;

        for &(label, t, d, f, k, top_k, dist, add_shared, seed) in cases {
            let x_v = rand_vec(t * d, seed, 0.5);
            let w_gu_v = rand_vec(k * d * 2 * f, seed + 1, 0.2);
            let w_dn_v = rand_vec(k * f * d, seed + 2, 0.2);
            let ys_v = add_shared.then(|| rand_vec(t * d, seed + 3, 0.4));
            let (idx_v, kw_v) = gen_routing_dist(t, k, top_k, dist, seed + 4);

            let ref_out = cpu_sparse_moe_ref_f32(
                &x_v,
                &idx_v,
                &kw_v,
                &w_gu_v,
                &w_dn_v,
                ys_v.as_deref(),
                t,
                d,
                f,
                k,
                top_k,
            );

            // Wgpu<u32>
            let x_w = Tensor::<WgpuPlain, 2>::from_data(TensorData::new(x_v.clone(), [t, d]), &wdev);
            let idx_w = Tensor::<WgpuPlain, 2, BurnInt>::from_data(
                TensorData::new(idx_v.clone(), [t, top_k]),
                &wdev,
            );
            let kw_w =
                Tensor::<WgpuPlain, 2>::from_data(TensorData::new(kw_v.clone(), [t, top_k]), &wdev);
            let gu_w = Tensor::<WgpuPlain, 3>::from_data(
                TensorData::new(w_gu_v.clone(), [k, d, 2 * f]),
                &wdev,
            );
            let dn_w = Tensor::<WgpuPlain, 3>::from_data(
                TensorData::new(w_dn_v.clone(), [k, f, d]),
                &wdev,
            );
            let ys_w = ys_v
                .as_ref()
                .map(|v| Tensor::<WgpuPlain, 2>::from_data(TensorData::new(v.clone(), [t, d]), &wdev));

            let out_w = try_wgpu_sparse_moe_routed_stage0_fwd(x_w, idx_w, kw_w, gu_w, dn_w, ys_w)
                .expect("WgpuPlain Stage A0 dispatch");
            let out_w_v = out_w.into_data().to_vec::<f32>().unwrap();
            let err_w = max_abs_diff(&ref_out, &out_w_v);
            worst_wgpu = worst_wgpu.max(err_w);

            // Vulkan<u8>
            let x_vk = Tensor::<VulkanPlain, 2>::from_data(TensorData::new(x_v.clone(), [t, d]), &wdev);
            let idx_vk = Tensor::<VulkanPlain, 2, BurnInt>::from_data(
                TensorData::new(idx_v.clone(), [t, top_k]),
                &wdev,
            );
            let kw_vk = Tensor::<VulkanPlain, 2>::from_data(
                TensorData::new(kw_v.clone(), [t, top_k]),
                &wdev,
            );
            let gu_vk = Tensor::<VulkanPlain, 3>::from_data(
                TensorData::new(w_gu_v.clone(), [k, d, 2 * f]),
                &wdev,
            );
            let dn_vk = Tensor::<VulkanPlain, 3>::from_data(
                TensorData::new(w_dn_v.clone(), [k, f, d]),
                &wdev,
            );
            let ys_vk = ys_v.as_ref().map(|v| {
                Tensor::<VulkanPlain, 2>::from_data(TensorData::new(v.clone(), [t, d]), &wdev)
            });

            let out_vk =
                try_wgpu_sparse_moe_routed_stage0_fwd(x_vk, idx_vk, kw_vk, gu_vk, dn_vk, ys_vk)
                    .expect("VulkanPlain Stage A0 dispatch");
            let out_vk_v = out_vk.into_data().to_vec::<f32>().unwrap();
            let err_vk = max_abs_diff(&ref_out, &out_vk_v);
            worst_vk = worst_vk.max(err_vk);

            // Deterministic ascending unpermute check: Wgpu<u32> vs Vulkan<u8> bit-identical.
            let err_wv = max_abs_diff(&out_w_v, &out_vk_v);
            eprintln!(
                "[W43A Parity {label:28}] T={t:4} D={d:3} F={f:3} K={k:2} tk={top_k} {dist:19} | Wgpu={err_w:.2e} Vulkan={err_vk:.2e} Wgpu-Vk={err_wv:.2e}"
            );
            assert!(err_w <= 1e-4, "[{label}] Wgpu err={err_w:.2e} > 1e-4");
            assert!(err_vk <= 1e-4, "[{label}] Vulkan err={err_vk:.2e} > 1e-4");
            assert_eq!(err_wv, 0.0, "[{label}] Wgpu vs Vulkan must be bit-exact deterministic");
        }

        // Also verify `from_weights` path against `V4MoeFfn::forward_device` on K=8, top_k=2, D=192, F=128.
        {
            let cfg = crate::v4_config::V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
            let ffn = crate::v4_moe_burn::V4MoeFfn::<WgpuPlain>::new(&cfg, &wdev).unwrap();
            let (b, n, d, f, k, top_k) = (4usize, 32usize, 192usize, 128usize, 8usize, 2usize);
            let t = b * n;
            let x_v = rand_vec(t * d, 43_500, 0.6);
            let x_3d = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(x_v, [b, n, d]), &wdev);
            set_moe_sparse_switch(false);
            let (y_dense_3d, _) = ffn.forward_device(x_3d.clone(), None);
            set_moe_sparse_switch(true);
            let y_dense = y_dense_3d.reshape([t, d]).into_data().to_vec::<f32>().unwrap();

            // Compute identical router weights & shared expert + Stage A0 sparse routed.
            let x_flat = x_3d.reshape([t, d]);
            let logits = ffn.router.forward(x_flat.clone());
            let scores = burn_core::tensor::activation::sigmoid(logits);
            let b_i = scores.clone().unsqueeze_dim::<3>(2);
            let b_j = scores.clone().unsqueeze_dim::<3>(1);
            let idx_r = Tensor::<WgpuPlain, 1, BurnInt>::arange(0..k as i64, &wdev);
            let j_lt_i = idx_r.clone().reshape([1, 1, k]).lower(idx_r.reshape([1, k, 1]));
            let beats = b_j.clone().greater(b_i.clone()).bool_or(b_j.equal(b_i).bool_and(j_lt_i));
            let sel_mask = beats.float().sum_dim(2).reshape([t, k]).lower_elem(top_k as f32).float();
            let sel_scores = scores * sel_mask;
            let weights = sel_scores.clone() / sel_scores.sum_dim(1).clamp_min(1e-20f32);

            let y_shared = ffn.shared.forward(x_flat.clone(), f);
            let w_gu = Tensor::stack::<3>(
                ffn.routed.iter().map(|e| e.gate_up.weight.val()).collect(),
                0,
            );
            let w_dn = Tensor::stack::<3>(
                ffn.routed.iter().map(|e| e.down.weight.val()).collect(),
                0,
            );
            let y_sparse = try_wgpu_sparse_moe_routed_from_weights_stage0_fwd(
                x_flat,
                weights,
                w_gu,
                w_dn,
                Some(y_shared),
                top_k,
            )
            .expect("from_weights Stage A0 dispatch")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
            let err_ffn = max_abs_diff(&y_dense, &y_sparse);
            eprintln!("[W43A Parity vs V4MoeFfn dense] T={t} D={d} F={f} K={k} tk={top_k} max_abs={err_ffn:.2e}");
            assert!(err_ffn <= 1e-4, "V4MoeFfn parity err={err_ffn:.2e}");
        }

        eprintln!(
            "[Wave43A Stage A0 Parity PASS] 13 configs + V4MoeFfn | worst_Wgpu={worst_wgpu:.2e} worst_Vulkan={worst_vk:.2e}"
        );
    }

    fn run_dense_routed_only(
        x: Tensor<WgpuPlain, 2>,
        weights: Tensor<WgpuPlain, 2>,
        w_g_cat: Tensor<WgpuPlain, 2>,
        w_u_cat: Tensor<WgpuPlain, 2>,
        w_d_cat: Tensor<WgpuPlain, 2>,
        k: usize,
        f: usize,
    ) -> Tensor<WgpuPlain, 2> {
        let [t, _] = x.dims();
        let gate = x.clone().matmul(w_g_cat).reshape([t, k, f]);
        let up = x.matmul(w_u_cat).reshape([t, k, f]);
        let h = (silu(gate) * up) * weights.unsqueeze_dim::<3>(2);
        h.reshape([t, k * f]).matmul(w_d_cat)
    }

    fn build_ffn_for_dist(
        cfg: &crate::v4_moe::V4MoeConfig,
        dist: &str,
        wdev: &WgpuDevice,
    ) -> crate::v4_moe_burn::V4MoeFfn<WgpuPlain> {
        let mut ffn = crate::v4_moe_burn::V4MoeFfn::<WgpuPlain>::new(cfg, wdev).unwrap();
        let k = cfg.num_routed_experts;
        let d = cfg.base.d_model;
        match dist {
            "balanced" => {
                // Keep small random router weights -> near-uniform balanced distribution across all 8 experts.
            }
            "skewed" => {
                // Strongly favor experts 0..2 (~80%+ load) while keeping others active (~20%).
                let mut rb = vec![-0.45f32; k];
                rb[0] = 0.55;
                rb[1] = 0.45;
                ffn.routing_bias_mut().copy_from_slice(&rb);
            }
            "single_hot" => {
                // Zero router weights + steep bias -> 100% of tokens hit top-k hot experts (experts 0,1), 6 experts empty.
                ffn.router.weight = burn_core::module::Param::from_tensor(
                    Tensor::<WgpuPlain, 2>::zeros([d, k], wdev),
                );
                let mut bias = vec![-10.0f32; k];
                bias[0] = 10.0;
                bias[1] = 8.0;
                ffn.router.bias = Some(burn_core::module::Param::from_tensor(
                    Tensor::<WgpuPlain, 1>::from_data(TensorData::new(bias, [k]), wdev),
                ));
            }
            _ => panic!("unknown dist={dist}"),
        }
        ffn
    }

    #[test]
    #[ignore = "Wave 43A Stage A0: Solo RTX 5070 Ti Vulkan A/B Benchmark (Sparse vs Dense V4MoeFfn + Effective FLOP/s); run with --ignored --nocapture --test-threads=1"]
    fn wgpu_wave43a_stage0_sparse_moe_ab_bench() {
        let _guard = SwitchGuard;
        let (wdev, desc) = init_wgpu_adapter_desc();
        let max_storage = crate::v4_moe_burn::wgpu_moe_max_storage_buffer_bytes::<WgpuPlain>(&wdev)
            .unwrap_or(0);
        eprintln!(
            "[Wave43A Stage A0 A/B Bench] {desc} | max_storage={:.1} MiB | note=RTX 5070 Ti Vulkan SPIR-V only, never implies AMD ROCm/CUDA",
            max_storage as f64 / (1024.0 * 1024.0),
        );

        let (d, f, k, top_k) = (192usize, 128usize, 8usize, 2usize);
        let cfg = crate::v4_config::V4Config::tactical_192x3().with_moe(k, top_k, f, f);

        for &t in &[8192usize, 16384usize, 32768usize] {
            let n = 64usize;
            let b = t / n;
            let x_v = rand_vec(t * d, 43_800 + t as u64, 0.5);
            let x_3d = Tensor::<WgpuPlain, 3>::from_data(TensorData::new(x_v, [b, n, d]), &wdev);
            let x_2d = x_3d.clone().reshape([t, d]);

            for &dist in &["balanced", "skewed", "single_hot"] {
                let ffn = build_ffn_for_dist(&cfg, dist, &wdev);

                // Pre-stack weights for isolated routed-only FLOP/s comparison.
                let w_gu_stack = Tensor::stack::<3>(
                    ffn.routed.iter().map(|e| e.gate_up.weight.val()).collect(),
                    0,
                );
                let w_dn_stack = Tensor::stack::<3>(
                    ffn.routed.iter().map(|e| e.down.weight.val()).collect(),
                    0,
                );
                let w_g_cat = Tensor::cat(
                    ffn.routed
                        .iter()
                        .map(|e| e.gate_up.weight.val().slice([0..d, 0..f]))
                        .collect(),
                    1,
                );
                let w_u_cat = Tensor::cat(
                    ffn.routed
                        .iter()
                        .map(|e| e.gate_up.weight.val().slice([0..d, f..2 * f]))
                        .collect(),
                    1,
                );
                let w_d_cat = Tensor::cat(
                    ffn.routed.iter().map(|e| e.down.weight.val()).collect(),
                    0,
                );

                // Build routing `(top_k_idx, top_k_weights, dense_weights)` for isolated routed bench.
                // Note: for `single_hot` in isolated routed bench, 100% of active rows go to expert 0!
                let (idx_v, kw_v) = gen_routing_dist(t, k, top_k, dist, 43_900 + t as u64);
                let mut dense_w_v = vec![0.0f32; t * k];
                for ti in 0..t {
                    for s in 0..top_k {
                        let e = idx_v[ti * top_k + s] as usize;
                        dense_w_v[ti * k + e] += kw_v[ti * top_k + s];
                    }
                }
                let idx_t = Tensor::<WgpuPlain, 2, BurnInt>::from_data(
                    TensorData::new(idx_v, [t, top_k]),
                    &wdev,
                );
                let kw_t =
                    Tensor::<WgpuPlain, 2>::from_data(TensorData::new(kw_v, [t, top_k]), &wdev);
                let dw_t =
                    Tensor::<WgpuPlain, 2>::from_data(TensorData::new(dense_w_v, [t, k]), &wdev);

                // -----------------------------------------------------------------
                // Part 1: Isolated Routed Expert FFN (Dense cubek vs W43A Sparse)
                // -----------------------------------------------------------------
                for _ in 0..2 {
                    let yd = run_dense_routed_only(
                        x_2d.clone(),
                        dw_t.clone(),
                        w_g_cat.clone(),
                        w_u_cat.clone(),
                        w_d_cat.clone(),
                        k,
                        f,
                    );
                    let ys = try_wgpu_sparse_moe_routed_stage0_fwd(
                        x_2d.clone(),
                        idx_t.clone(),
                        kw_t.clone(),
                        w_gu_stack.clone(),
                        w_dn_stack.clone(),
                        None,
                    )
                    .unwrap();
                    std::hint::black_box((yd, ys));
                }
                WgpuPlain::sync(&wdev).unwrap();

                let dense_routed_gflops_total = 6.0 * (t as f64) * (d as f64) * ((k * f) as f64) * 1e-9;
                let sparse_routed_gflops_total =
                    6.0 * ((t * top_k) as f64) * (d as f64) * (f as f64) * 1e-9;

                for run in 1..=2usize {
                    let rounds = 6usize;
                    let mut ms_d = Vec::with_capacity(rounds);
                    let mut ms_s = Vec::with_capacity(rounds);
                    for r in 0..rounds {
                        let sparse_first = (r + run) % 2 == 1;
                        for step in 0..2 {
                            let is_sparse = (step == 0) == sparse_first;
                            WgpuPlain::sync(&wdev).unwrap();
                            let t0 = std::time::Instant::now();
                            if is_sparse {
                                let ys = try_wgpu_sparse_moe_routed_stage0_fwd(
                                    x_2d.clone(),
                                    idx_t.clone(),
                                    kw_t.clone(),
                                    w_gu_stack.clone(),
                                    w_dn_stack.clone(),
                                    None,
                                )
                                .unwrap();
                                std::hint::black_box(ys);
                            } else {
                                let yd = run_dense_routed_only(
                                    x_2d.clone(),
                                    dw_t.clone(),
                                    w_g_cat.clone(),
                                    w_u_cat.clone(),
                                    w_d_cat.clone(),
                                    k,
                                    f,
                                );
                                std::hint::black_box(yd);
                            }
                            WgpuPlain::sync(&wdev).unwrap();
                            let dt = t0.elapsed().as_secs_f64() * 1e3;
                            if is_sparse {
                                ms_s.push(dt);
                            } else {
                                ms_d.push(dt);
                            }
                        }
                    }
                    ms_d.sort_by(|a, b| a.total_cmp(b));
                    ms_s.sort_by(|a, b| a.total_cmp(b));
                    let med_d = (ms_d[rounds / 2 - 1] + ms_d[rounds / 2]) * 0.5;
                    let med_s = (ms_s[rounds / 2 - 1] + ms_s[rounds / 2]) * 0.5;
                    let gflops_d = dense_routed_gflops_total / (med_d * 1e-3);
                    let gflops_s = sparse_routed_gflops_total / (med_s * 1e-3);
                    let eff_pct = 100.0 * gflops_s / gflops_d;
                    eprintln!(
                        "[W43A Routed R{run} T={t:5} {dist:10}] dense={:.2}ms ({:.0} GF/s) | sparse={:.2}ms ({:.0} GF/s, {:.1}% of dense GF/s) | speedup={:.2}x",
                        med_d,
                        gflops_d,
                        med_s,
                        gflops_s,
                        eff_pct,
                        med_d / med_s,
                    );
                }

                // -----------------------------------------------------------------
                // Part 2: Full `V4MoeFfn` Forward (Router + Shared + Routed)
                // -----------------------------------------------------------------
                let run_sparse_ffn_full = || -> Tensor<WgpuPlain, 3> {
                    let xf = x_3d.clone().reshape([t, d]);
                    let logits = ffn.router.forward(xf.clone());
                    let scores = burn_core::tensor::activation::sigmoid(logits);
                    let biased = if ffn.routing_bias.iter().all(|&v| v == 0.0) {
                        scores.clone()
                    } else {
                        let bt = Tensor::<WgpuPlain, 2>::from_data(
                            TensorData::new(ffn.routing_bias.clone(), [1, k]),
                            &wdev,
                        );
                        scores.clone() + bt
                    };
                    let b_i = biased.clone().unsqueeze_dim::<3>(2);
                    let b_j = biased.unsqueeze_dim::<3>(1);
                    let idx_r = Tensor::<WgpuPlain, 1, BurnInt>::arange(0..k as i64, &wdev);
                    let j_lt_i = idx_r
                        .clone()
                        .reshape([1, 1, k])
                        .lower(idx_r.reshape([1, k, 1]));
                    let beats = b_j
                        .clone()
                        .greater(b_i.clone())
                        .bool_or(b_j.equal(b_i).bool_and(j_lt_i));
                    let sel_mask = beats
                        .float()
                        .sum_dim(2)
                        .reshape([t, k])
                        .lower_elem(top_k as f32)
                        .float();
                    let sel_scores = scores * sel_mask;
                    let weights = sel_scores.clone() / sel_scores.sum_dim(1).clamp_min(1e-20f32);

                    let y_shared = ffn.shared.forward(xf.clone(), f);
                    let w_gu = Tensor::stack::<3>(
                        ffn.routed.iter().map(|e| e.gate_up.weight.val()).collect(),
                        0,
                    );
                    let w_dn = Tensor::stack::<3>(
                        ffn.routed.iter().map(|e| e.down.weight.val()).collect(),
                        0,
                    );
                    try_wgpu_sparse_moe_routed_from_weights_stage0_fwd(
                        xf,
                        weights,
                        w_gu,
                        w_dn,
                        Some(y_shared),
                        top_k,
                    )
                    .unwrap()
                    .reshape([b, n, d])
                };

                for _ in 0..2 {
                    set_moe_sparse_switch(false);
                    let (yd, _) = ffn.forward_device(x_3d.clone(), None);
                    set_moe_sparse_switch(true);
                    let ys = run_sparse_ffn_full();
                    std::hint::black_box((yd, ys));
                }
                WgpuPlain::sync(&wdev).unwrap();

                for run in 1..=2usize {
                    let rounds = 6usize;
                    let mut ms_d = Vec::with_capacity(rounds);
                    let mut ms_s = Vec::with_capacity(rounds);
                    for r in 0..rounds {
                        let sparse_first = (r + run) % 2 == 1;
                        for step in 0..2 {
                            let is_sparse = (step == 0) == sparse_first;
                            WgpuPlain::sync(&wdev).unwrap();
                            let t0 = std::time::Instant::now();
                            if is_sparse {
                                let ys = run_sparse_ffn_full();
                                std::hint::black_box(ys);
                            } else {
                                set_moe_sparse_switch(false);
                                let (yd, _) = ffn.forward_device(x_3d.clone(), None);
                                set_moe_sparse_switch(true);
                                std::hint::black_box(yd);
                            }
                            WgpuPlain::sync(&wdev).unwrap();
                            let dt = t0.elapsed().as_secs_f64() * 1e3;
                            if is_sparse {
                                ms_s.push(dt);
                            } else {
                                ms_d.push(dt);
                            }
                        }
                    }
                    ms_d.sort_by(|a, b| a.total_cmp(b));
                    ms_s.sort_by(|a, b| a.total_cmp(b));
                    let med_d = (ms_d[rounds / 2 - 1] + ms_d[rounds / 2]) * 0.5;
                    let med_s = (ms_s[rounds / 2 - 1] + ms_s[rounds / 2]) * 0.5;
                    eprintln!(
                        "[W43A FullFFN R{run} T={t:5} {dist:10}] dense={:.2}ms | sparse={:.2}ms | speedup={:.2}x",
                        med_d,
                        med_s,
                        med_d / med_s,
                    );
                }
            }
            let _ = WgpuPlain::sync(&wdev);
            <WgpuRuntime as cubecl::prelude::Runtime>::client(&wdev).memory_cleanup();
        }
    }

    /// Separate-process CubeCL reserved VRAM probe at `T=32768 (B=512, N=64), D=192, F=128, K=8, top_k=2`.
    /// Configure via `W43A_MODE=dense|sparse`.
    #[test]
    #[ignore = "Wave 43A Stage A0: Separate-process CubeCL reserved VRAM probe (dense vs sparse at T=32768); run with --ignored --nocapture --test-threads=1"]
    fn wgpu_wave43a_stage0_sparse_moe_vram_probe() {
        let _guard = SwitchGuard;
        let mode = std::env::var("W43A_MODE").unwrap_or_else(|_| "sparse".to_string());
        let (wdev, desc) = init_wgpu_adapter_desc();
        let (b, n, d, f, k, top_k) = (512usize, 64usize, 192usize, 128usize, 8usize, 2usize);
        let t = b * n;
        let cfg = crate::v4_config::V4Config::tactical_192x3().with_moe(k, top_k, f, f);
        let ffn = crate::v4_moe_burn::V4MoeFfn::<WgpuPlain>::new(&cfg, &wdev).unwrap();
        let x_3d = Tensor::<WgpuPlain, 3>::from_data(
            TensorData::new(rand_vec(t * d, 43_999, 0.5), [b, n, d]),
            &wdev,
        );

        for _ in 0..3 {
            match mode.as_str() {
                "dense" => {
                    set_moe_sparse_switch(false);
                    let (yd, _) = ffn.forward_device(x_3d.clone(), None);
                    std::hint::black_box(yd);
                }
                "sparse" => {
                    let xf = x_3d.clone().reshape([t, d]);
                    let logits = ffn.router.forward(xf.clone());
                    let scores = burn_core::tensor::activation::sigmoid(logits);
                    let b_i = scores.clone().unsqueeze_dim::<3>(2);
                    let b_j = scores.clone().unsqueeze_dim::<3>(1);
                    let idx_r = Tensor::<WgpuPlain, 1, BurnInt>::arange(0..k as i64, &wdev);
                    let j_lt_i = idx_r
                        .clone()
                        .reshape([1, 1, k])
                        .lower(idx_r.reshape([1, k, 1]));
                    let beats = b_j
                        .clone()
                        .greater(b_i.clone())
                        .bool_or(b_j.equal(b_i).bool_and(j_lt_i));
                    let sel_mask = beats
                        .float()
                        .sum_dim(2)
                        .reshape([t, k])
                        .lower_elem(top_k as f32)
                        .float();
                    let sel_scores = scores * sel_mask;
                    let weights = sel_scores.clone() / sel_scores.sum_dim(1).clamp_min(1e-20f32);
                    let y_shared = ffn.shared.forward(xf.clone(), f);
                    let w_gu = Tensor::stack::<3>(
                        ffn.routed.iter().map(|e| e.gate_up.weight.val()).collect(),
                        0,
                    );
                    let w_dn = Tensor::stack::<3>(
                        ffn.routed.iter().map(|e| e.down.weight.val()).collect(),
                        0,
                    );
                    let ys = try_wgpu_sparse_moe_routed_from_weights_stage0_fwd(
                        xf,
                        weights,
                        w_gu,
                        w_dn,
                        Some(y_shared),
                        top_k,
                    )
                    .unwrap();
                    std::hint::black_box(ys);
                }
                other => panic!("unknown W43A_MODE={other} (expected dense|sparse)"),
            }
            WgpuPlain::sync(&wdev).unwrap();
        }

        let client = <WgpuRuntime as cubecl::prelude::Runtime>::client(&wdev);
        let mem = client.memory_usage().expect("wgpu memory_usage");
        let reserved_mib = mem.bytes_reserved as f64 / (1024.0 * 1024.0);
        let in_use_mib = mem.bytes_in_use as f64 / (1024.0 * 1024.0);
        eprintln!(
            "[W43A VRAM Probe] mode={mode:6} T={t} D={d} F={f} K={k} tk={top_k} cubecl_reserved={reserved_mib:.1} MiB cubecl_in_use={in_use_mib:.1} MiB allocs={} | {desc}",
            mem.number_allocs
        );
    }
}

// ============================================================================
// Wave 46E: CPU-Only Synthetic Device Capability Dispatch Unit Tests
//   Runs under `cargo test -p cortex-nn --features gpu-wgpu --lib wave46_caps`
//   with ZERO live GPU initialization.
// ============================================================================

#[cfg(test)]
mod wave46_caps {
    use super::*;

    const KIB: usize = 1024;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    /// Strict WebGPU minimum specification (`maxStorageBuffersPerShaderStage = 8` -> `7` after
    /// CubeCL's reserved metadata slot, `256` invocations, `16 KiB` SMEM, `128 MiB` binding,
    /// `256 MiB` buffer, `65535` grid dim).
    fn profile_webgpu_min_strict() -> WgpuKernelCaps {
        WgpuKernelCaps {
            max_bindings: 7,
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroup_size_x: 256,
            max_compute_workgroup_size_y: 256,
            max_compute_workgroup_size_z: 64,
            max_compute_workgroups_per_dimension: 65_535,
            max_compute_workgroup_storage_size: 16 * KIB,
            max_storage_buffer_binding_size: 128 * MIB,
            max_buffer_size: 256 * MIB,
            supports_f32_storage: true,
        }
    }

    /// WebGPU minimum compute/SMEM/binding limits (`256` invocations, `16 KiB` SMEM, `128 MiB`
    /// storage binding, `65535` grid dim) with desktop storage-binding slots (`12`).
    fn profile_webgpu_min_desktop_bindings() -> WgpuKernelCaps {
        WgpuKernelCaps {
            max_bindings: 12,
            ..profile_webgpu_min_strict()
        }
    }

    /// Restricted weak iGPU (`128` invocations, `8 KiB` SMEM, `64 MiB` binding, `8` bindings).
    fn profile_weak_igpu() -> WgpuKernelCaps {
        WgpuKernelCaps {
            max_bindings: 8,
            max_compute_invocations_per_workgroup: 128,
            max_compute_workgroup_size_x: 128,
            max_compute_workgroup_size_y: 128,
            max_compute_workgroup_size_z: 64,
            max_compute_workgroups_per_dimension: 65_535,
            max_compute_workgroup_storage_size: 8 * KIB,
            max_storage_buffer_binding_size: 64 * MIB,
            max_buffer_size: 128 * MIB,
            supports_f32_storage: true,
        }
    }

    /// Modern high-limit Vulkan GPU (AMD RDNA4 / NVIDIA Blackwell class).
    fn profile_modern_vulkan() -> WgpuKernelCaps {
        WgpuKernelCaps {
            max_bindings: 64,
            max_compute_invocations_per_workgroup: 1024,
            max_compute_workgroup_size_x: 1024,
            max_compute_workgroup_size_y: 1024,
            max_compute_workgroup_size_z: 64,
            max_compute_workgroups_per_dimension: 65_535,
            max_compute_workgroup_storage_size: 48 * KIB,
            max_storage_buffer_binding_size: 4 * GIB,
            max_buffer_size: 16 * GIB,
            supports_f32_storage: true,
        }
    }

    #[test]
    fn modern_and_webgpu_profiles_accept_valid_shapes_and_strict_bindings_gate() {
        let modern = profile_modern_vulkan();
        let webgpu = profile_webgpu_min_desktop_bindings();
        let strict = profile_webgpu_min_strict();

        // Modern & desktop-bindings WebGPU accept every fused kernel family (fwd + bwd) for
        // canonical tactical shapes (`B=16, N=32, A=32, D=192, H=6, pb=32, K=8, top_k=2`).
        for caps in [modern, webgpu] {
            for is_ad in [false, true] {
                assert!(caps.can_swiglu([16, 32, 384], is_ad));
                assert!(caps.can_rmsnorm(16, 32, 192, true, is_ad));
                assert!(caps.can_rmsnorm(16, 32, 256, true, is_ad));
                assert!(caps.can_flash_pair_bias(16, 32, 6, 32, 32, is_ad));
                assert!(caps.can_gather_pair_add(16, 32, 32, 192, is_ad));
                assert!(caps.can_policy_cross_attn(16, 32, 32, 4, 32, is_ad));
                assert!(caps.can_extract_row0(16, 32, 192, is_ad));
                assert!(caps.can_smolgen_blend(16, 6, 32, is_ad));
                assert!(caps.can_moe_sparse(512, 192, 8, 2, 128, 128, is_ad, 0));
            }
        }

        // Strict 7-binding WebGPU floor allows <=7-binding kernels and cleanly rejects >=8-binding ones.
        assert!(strict.can_swiglu([16, 32, 384], false));
        assert!(strict.can_swiglu([16, 32, 384], true));
        assert!(!strict.can_rmsnorm(16, 32, 192, false, false)); // 8 bindings
        assert!(!strict.can_rmsnorm(16, 32, 192, true, true)); // 9 bindings
        assert!(strict.can_flash_pair_bias(16, 32, 6, 32, 32, false)); // 7 bindings
        assert!(!strict.can_flash_pair_bias(16, 32, 6, 32, 32, true)); // 10 bindings
        assert!(strict.can_gather_pair_add(16, 32, 32, 192, false)); // 7 bindings
        assert!(strict.can_gather_pair_add(16, 32, 32, 192, true)); // 7 fwd / 6 bwd
        assert!(strict.can_policy_cross_attn(16, 32, 32, 4, 32, false)); // 7 bindings
        assert!(!strict.can_policy_cross_attn(16, 32, 32, 4, 32, true)); // 11 bindings
        assert!(strict.can_extract_row0(16, 32, 192, true)); // 4 bindings
        assert!(strict.can_smolgen_blend(16, 6, 32, true)); // 6 bindings
        assert!(!strict.can_moe_sparse(512, 192, 8, 2, 128, 128, false, 0)); // 8 bindings
    }

    #[test]
    fn weak_igpu_128_invocations_and_8kib_smem_rejection() {
        let igpu = profile_weak_igpu();
        // Plain RMSNorm forward uses 64 threads & 256 B SMEM & 8 bindings -> fits weak iGPU.
        assert!(igpu.can_rmsnorm(16, 32, 192, true, false));
        // Autodiff RMSNorm uses 256 threads (and 9 bindings) -> cleanly rejected on 128-unit iGPU.
        assert!(!igpu.can_rmsnorm(16, 32, 192, true, true));

        // All 256-thread kernel families cleanly reject on 128-invocation iGPU.
        assert!(!igpu.can_swiglu([16, 32, 384], false));
        assert!(!igpu.can_flash_pair_bias(4, 16, 4, 32, 32, false));
        assert!(!igpu.can_gather_pair_add(4, 16, 16, 128, false));
        assert!(!igpu.can_policy_cross_attn(4, 16, 16, 4, 32, false));
        assert!(!igpu.can_extract_row0(4, 16, 128, false));
        assert!(!igpu.can_smolgen_blend(4, 4, 32, false));
        assert!(!igpu.can_moe_sparse(64, 128, 4, 2, 64, 64, false, 0));

        // Raise invocations/dim_x to 256 + bindings to 12 while keeping 8 KiB SMEM to isolate SMEM gates.
        let smem_8k = WgpuKernelCaps {
            max_bindings: 12,
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroup_size_x: 256,
            ..igpu
        };
        // RMSNorm bwd SMEM: d=192+FiLM = 7,168 B (fits), d=256 no-FiLM = 5,124 B (fits), d=256+FiLM = 9,216 B (rejects).
        assert!(smem_8k.can_rmsnorm(8, 32, 192, true, true));
        assert!(smem_8k.can_rmsnorm(8, 32, 256, false, true));
        assert!(!smem_8k.can_rmsnorm(8, 32, 256, true, true));
        // FlashPairBias: BK16 fwd = 7,680 B (fits), BK32 fwd = 12,800 B (rejects), bwd = 14,080 B (rejects).
        assert!(smem_8k.can_flash_pair_bias(4, 16, 4, 32, 32, false));
        assert!(!smem_8k.can_flash_pair_bias(4, 17, 4, 32, 32, false));
        assert!(!smem_8k.can_flash_pair_bias(4, 16, 4, 32, 32, true));
        // PolicyCrossAttn: BK16 fwd = 7,424 B (fits), BK32 fwd = 12,544 B (rejects), bwd = 12,800 B (rejects).
        assert!(smem_8k.can_policy_cross_attn(4, 16, 16, 4, 32, false));
        assert!(!smem_8k.can_policy_cross_attn(4, 16, 17, 4, 32, false));
        assert!(!smem_8k.can_policy_cross_attn(4, 16, 16, 4, 32, true));
        // Sparse MoE: GU kernel = 12,928 B (rejects on 8 KiB).
        assert!(!smem_8k.can_moe_sparse(64, 128, 4, 2, 64, 64, false, 0));
    }

    #[test]
    fn f32_storage_disabled_rejects_every_kernel_family() {
        let no_f32 = WgpuKernelCaps {
            supports_f32_storage: false,
            ..profile_modern_vulkan()
        };
        for is_ad in [false, true] {
            assert!(!no_f32.can_swiglu([4, 8, 64], is_ad));
            assert!(!no_f32.can_rmsnorm(4, 8, 64, false, is_ad));
            assert!(!no_f32.can_flash_pair_bias(2, 8, 2, 32, 32, is_ad));
            assert!(!no_f32.can_gather_pair_add(2, 8, 8, 64, is_ad));
            assert!(!no_f32.can_policy_cross_attn(2, 8, 8, 2, 32, is_ad));
            assert!(!no_f32.can_extract_row0(2, 8, 64, is_ad));
            assert!(!no_f32.can_smolgen_blend(2, 2, 32, is_ad));
            assert_eq!(no_f32.moe_sparse_max_chunk_tokens(64, 4, 2, 64, 64, is_ad, 0), 0);
        }
    }

    #[test]
    fn exact_workgroup_and_smem_boundaries_across_all_families() {
        let base = profile_modern_vulkan();

        // Workgroup invocations & per-axis X/Y/Z exact boundaries.
        let mut c = base;
        c.max_compute_invocations_per_workgroup = 256;
        assert!(c.can_swiglu([2, 4, 64], false));
        c.max_compute_invocations_per_workgroup = 255;
        assert!(!c.can_swiglu([2, 4, 64], false));
        assert!(!c.can_flash_pair_bias(2, 16, 2, 32, 32, false));
        assert!(!c.can_gather_pair_add(2, 8, 8, 64, false));
        assert!(!c.can_policy_cross_attn(2, 8, 8, 2, 32, false));
        assert!(!c.can_extract_row0(2, 8, 64, false));
        assert!(!c.can_smolgen_blend(2, 2, 32, false));
        assert!(!c.can_moe_sparse(32, 64, 4, 2, 64, 64, false, 0));

        // 2D workgroup Y boundary (`16x16` in MoE GEMM, `64x4` in MoE unpermute).
        let mut y_cap = base;
        y_cap.max_compute_workgroup_size_y = 16;
        assert!(y_cap.can_moe_sparse(32, 64, 4, 2, 64, 64, false, 0));
        y_cap.max_compute_workgroup_size_y = 15;
        assert!(!y_cap.can_moe_sparse(32, 64, 4, 2, 64, 64, false, 0));

        // Workgroup Z == 0 rejects via launch_ok.
        let mut z_zero = base;
        z_zero.max_compute_workgroup_size_z = 0;
        assert!(!z_zero.can_swiglu([2, 4, 64], false));

        // RMSNorm & all SMEM-using kernels exact boundaries.
        let check_smem = |req: usize, f: &dyn Fn(WgpuKernelCaps) -> bool| {
            let mut ok = base;
            ok.max_compute_workgroup_storage_size = req;
            assert!(f(ok), "expected accept at exact smem={req}");
            let mut fail = base;
            fail.max_compute_workgroup_storage_size = req - 1;
            assert!(!f(fail), "expected reject at smem={}", req - 1);
        };
        check_smem(W35A_RMSNORM_FWD_SMEM_BYTES, &|k| {
            k.can_rmsnorm(2, 8, 64, false, false)
        });
        check_smem(WgpuKernelCaps::rmsnorm_bwd_smem_bytes(256, true), &|k| {
            k.can_rmsnorm(2, 8, 256, true, true)
        });
        check_smem(WgpuKernelCaps::rmsnorm_bwd_smem_bytes(256, false), &|k| {
            k.can_rmsnorm(2, 8, 256, false, true)
        });
        check_smem(W38A_FWD_SMEM_BK16, &|k| {
            k.can_flash_pair_bias(2, 16, 2, 32, 32, false)
        });
        check_smem(W38A_FWD_SMEM_BK32, &|k| {
            k.can_flash_pair_bias(2, 32, 2, 32, 32, false)
        });
        check_smem(W38A_BWD_SMEM_BYTES, &|k| {
            k.can_flash_pair_bias(2, 16, 2, 32, 32, true)
        });
        check_smem(W39A_GATHER_BWD_SMEM_BYTES, &|k| {
            k.can_gather_pair_add(2, 8, 8, 64, true)
        });
        check_smem(W39A_XATTN_FWD_SMEM_BK16, &|k| {
            k.can_policy_cross_attn(2, 8, 16, 2, 32, false)
        });
        check_smem(W39A_XATTN_FWD_SMEM_BK32, &|k| {
            k.can_policy_cross_attn(2, 8, 32, 2, 32, false)
        });
        check_smem(W39A_XATTN_BWD_SMEM_BYTES, &|k| {
            k.can_policy_cross_attn(2, 8, 16, 2, 32, true)
        });
        check_smem(W39A_SMOLGEN_BWD_SMEM_BYTES, &|k| {
            k.can_smolgen_blend(2, 4, 32, true)
        });
        check_smem(W43A_GU_SMEM_BYTES, &|k| {
            k.can_moe_sparse(32, 64, 4, 2, 64, 64, false, 0)
        });
    }

    #[test]
    fn exact_grid_and_storage_binding_boundaries_across_all_families() {
        let base = profile_modern_vulkan();

        let check_grid = |req: u32, f: &dyn Fn(WgpuKernelCaps) -> bool| {
            let mut ok = base;
            ok.max_compute_workgroups_per_dimension = req;
            assert!(f(ok), "expected accept at exact grid={req}");
            let mut fail = base;
            fail.max_compute_workgroups_per_dimension = req - 1;
            assert!(!f(fail), "expected reject at grid={}", req - 1);
        };

        // SwiGLU: len = 1024 * 4 = 4096, vec4 -> len_vec = 1024 -> grid_x = 4.
        check_grid(4, &|k| k.can_swiglu([1, 16, 256], false));
        // RMSNorm: fwd grid (n=20, b=12), bwd stage-2 grid_x = d=64.
        check_grid(20, &|k| k.can_rmsnorm(12, 20, 64, false, false));
        check_grid(64, &|k| k.can_rmsnorm(12, 20, 64, false, true));
        // FlashPairBias: fwd (H=6, B=10), bwd stage-2 (H=6, pb=32).
        check_grid(10, &|k| k.can_flash_pair_bias(10, 16, 6, 32, 32, false));
        check_grid(32, &|k| k.can_flash_pair_bias(10, 16, 6, 32, 32, true));
        // GatherPairAdd: fwd (ceil(a/8)=5, b=4), bwd (ceil(d/32)=6, ceil(n/8)=4, b=4).
        check_grid(5, &|k| k.can_gather_pair_add(4, 40, 32, 192, false));
        check_grid(6, &|k| k.can_gather_pair_add(4, 40, 32, 192, true));
        // PolicyCrossAttn: (H=8, B=12).
        check_grid(12, &|k| k.can_policy_cross_attn(12, 16, 16, 8, 32, true));
        // ExtractRow0: d=256 vec4 -> d_vec=64 -> ceil(64/32)=2; b=24 -> fwd ceil(24/8)=3, bwd grid_z=24.
        check_grid(3, &|k| k.can_extract_row0(24, 16, 256, false));
        check_grid(24, &|k| k.can_extract_row0(24, 16, 256, true));
        // SmolgenBlend: fwd (nh=6, ceil(b/8)=5), bwd_w (pb=32, nh=6).
        check_grid(6, &|k| k.can_smolgen_blend(40, 6, 32, false));
        check_grid(32, &|k| k.can_smolgen_blend(40, 6, 32, true));
        // Sparse MoE: d=192, e_ff=128 -> two_e_ff=256 -> dw_gu_tiles = ceil(192/64)*ceil(256/64) = 3*4 = 12.
        check_grid(12, &|k| k.can_moe_sparse(16, 192, 8, 2, 128, 128, true, 0));

        // Exact storage buffer binding size AND max_buffer_size boundaries (testing both fields!).
        let check_bytes = |req: u64, f: &dyn Fn(WgpuKernelCaps) -> bool| {
            let mut ok_bind = base;
            ok_bind.max_storage_buffer_binding_size = req;
            assert!(f(ok_bind), "expected accept at exact binding_size={req}");
            let mut fail_bind = base;
            fail_bind.max_storage_buffer_binding_size = req - 1;
            assert!(!f(fail_bind), "expected reject at binding_size={}", req - 1);

            let mut ok_buf = base;
            ok_buf.max_buffer_size = req;
            assert!(f(ok_buf), "expected accept at exact max_buffer_size={req}");
            let mut fail_buf = base;
            fail_buf.max_buffer_size = req - 1;
            assert!(!f(fail_buf), "expected reject at max_buffer_size={}", req - 1);
        };

        // SwiGLU: [4, 8, 64] -> 2048 * 4 = 8,192 B.
        check_bytes(4 * 8 * 64 * 4, &|k| k.can_swiglu([4, 8, 64], true));
        // RMSNorm with n=1 & FiLM: film [4, 2*64] = 2,048 B is 2x larger than x [4, 1, 64] = 1,024 B!
        check_bytes(4 * 2 * 64 * 4, &|k| k.can_rmsnorm(4, 1, 64, true, false));
        // FlashPairBias: qkv [4, 16, 3*4*32] = 98,304 B.
        check_bytes(4 * 16 * 3 * 4 * 32 * 4, &|k| {
            k.can_flash_pair_bias(4, 16, 4, 32, 32, true)
        });
        // GatherPairAdd: actor_e [4, 32, 64] = 32,768 B (> act_e [4, 8, 64]).
        check_bytes(4 * 32 * 64 * 4, &|k| {
            k.can_gather_pair_add(4, 8, 32, 64, true)
        });
        // PolicyCrossAttn: k [4, 32, 4*32] = 65,536 B (> q [4, 8, 4*32]).
        check_bytes(4 * 32 * 4 * 32 * 4, &|k| {
            k.can_policy_cross_attn(4, 8, 32, 4, 32, true)
        });
        // ExtractRow0: x [4, 16, 64] = 16,384 B.
        check_bytes(4 * 16 * 64 * 4, &|k| k.can_extract_row0(4, 16, 64, true));
        // SmolgenBlend: out [8, 6, 32] = 6,144 B.
        check_bytes(8 * 6 * 32 * 4, &|k| k.can_smolgen_blend(8, 6, 32, true));

        // WebGPU 128 MiB storage binding rejects oversized SwiGLU tensor (128 MiB + 4 B).
        let webgpu = profile_webgpu_min_desktop_bindings();
        assert!(webgpu.can_swiglu([1024, 128, 256], false)); // exactly 128 MiB
        assert!(!webgpu.can_swiglu([1025, 128, 256], false)); // 128.125 MiB -> fallback!

        // Sparse MoE static weight boundary (`w_gu` = [K=8, D=192, 2*128] * 4 = 1,572,864 B).
        let w_gu_bytes = 8u64 * 192 * 256 * 4;
        let mut moe_ok = base;
        moe_ok.max_storage_buffer_binding_size = w_gu_bytes;
        assert!(moe_ok.moe_sparse_max_chunk_tokens(192, 8, 2, 128, 128, false, 0) > 0);
        let mut moe_small = base;
        moe_small.max_storage_buffer_binding_size = w_gu_bytes - 1;
        assert_eq!(
            moe_small.moe_sparse_max_chunk_tokens(192, 8, 2, 128, 128, false, 0),
            0
        );
        // Caller cap smaller than device cap further restricts chunking; caller cap larger than
        // device cap is clamped to device cap (never exceeds device limit).
        let capped = base.moe_sparse_max_chunk_tokens(192, 8, 2, 128, 128, false, w_gu_bytes);
        let clamped = moe_ok.moe_sparse_max_chunk_tokens(192, 8, 2, 128, 128, false, 16 * GIB);
        assert_eq!(capped, clamped);
    }

    #[test]
    fn overflow_safety_and_zero_dim_rejection() {
        let modern = profile_modern_vulkan();
        let big = usize::MAX;
        let huge = 1usize << 60;

        assert_eq!(WgpuKernelCaps::checked_bytes_4(&[big, 2]), None);
        assert_eq!(WgpuKernelCaps::checked_bytes_4(&[huge, 16]), None);
        assert_eq!(WgpuKernelCaps::checked_bytes_4(&[huge, 4]), None);

        // Zero dims & arithmetic overflow must return `false` / `0` with ZERO panics.
        for is_ad in [false, true] {
            assert!(!modern.can_swiglu([0, 4, 64], is_ad));
            assert!(!modern.can_swiglu([big, 2, 4], is_ad));
            assert!(!modern.can_swiglu([huge, 16, 1], is_ad));

            assert!(!modern.can_rmsnorm(0, 8, 64, false, is_ad));
            assert!(!modern.can_rmsnorm(big, 8, 64, true, is_ad));
            assert!(!modern.can_rmsnorm(4, 8, 257, false, is_ad));

            assert!(!modern.can_flash_pair_bias(0, 16, 4, 32, 32, is_ad));
            assert!(!modern.can_flash_pair_bias(big, 16, 4, 32, 32, is_ad));
            assert!(!modern.can_flash_pair_bias(4, 65, 4, 32, 32, is_ad));
            assert!(!modern.can_flash_pair_bias(4, 16, big, 32, 32, is_ad));

            assert!(!modern.can_gather_pair_add(0, 8, 8, 64, is_ad));
            assert!(!modern.can_gather_pair_add(big, 8, 8, 64, is_ad));
            assert!(!modern.can_gather_pair_add(4, big, 8, 64, is_ad));
            assert!(!modern.can_gather_pair_add(4, 8, (i32::MAX as usize) + 1, 64, is_ad));

            assert!(!modern.can_policy_cross_attn(0, 8, 8, 4, 32, is_ad));
            assert!(!modern.can_policy_cross_attn(big, 8, 8, 4, 32, is_ad));
            assert!(!modern.can_policy_cross_attn(4, 65, 8, 4, 32, is_ad));

            assert!(!modern.can_extract_row0(0, 8, 64, is_ad));
            assert!(!modern.can_extract_row0(big, 8, 64, is_ad));
            assert!(!modern.can_extract_row0(4, 8, big, is_ad));

            assert!(!modern.can_smolgen_blend(0, 4, 32, is_ad));
            assert!(!modern.can_smolgen_blend(big, 4, 32, is_ad));
            assert!(!modern.can_smolgen_blend(4, big, 32, is_ad));

            assert_eq!(modern.moe_sparse_max_chunk_tokens(big, 8, 2, 128, 128, is_ad, 0), 0);
            assert_eq!(modern.moe_sparse_max_chunk_tokens(192, 8, 2, big, 128, is_ad, 0), 0);
            assert_eq!(modern.moe_sparse_max_chunk_tokens(192, 8, 2, 128, big, is_ad, 0), 0);
            assert_eq!(
                modern.moe_sparse_max_chunk_tokens(usize::MAX - 3, 8, 2, 128, 128, is_ad, 0),
                0
            );
            assert!(!modern.can_moe_sparse(0, 192, 8, 2, 128, 128, is_ad, 0));
            assert!(!modern.can_moe_sparse(big, 192, 8, 2, 128, 128, is_ad, 0));
        }

        // Huge u64 storage limits must never truncate or panic in MoE chunking.
        let max_u64_caps = WgpuKernelCaps {
            max_storage_buffer_binding_size: u64::MAX,
            max_buffer_size: u64::MAX,
            ..modern
        };
        assert!(max_u64_caps.moe_sparse_max_chunk_tokens(192, 8, 2, 128, 128, true, 0) > 0);
    }

    #[test]
    fn wave47a_moe_sparse_odd_chunking_and_ad_padding_caps() {
        let base = profile_modern_vulkan();
        // d=64 (d_pad128=128), s_ff=1 (odd -> unpadded by cubek_k_pad_dim), k=1, top_k=1, e_ff=16:
        // shared_row_bytes = 128 * 4 = 512 B, sparse_row_bytes = 64 * 4 = 256 B.
        // At limit = 64 * 512 = 32,768 B -> max_t_shared_raw = 64, max_t_sparse = 128.
        let lim_64 = 64u64 * 512;
        // (a) is_ad=true, max_t_shared_raw=64 -> max_odd = 63 (NOT 1!)
        assert_eq!(
            base.moe_sparse_max_chunk_tokens(64, 1, 1, 16, 1, true, lim_64),
            63
        );
        // Odd max_t_shared_raw=63 -> exact 63.
        assert_eq!(
            base.moe_sparse_max_chunk_tokens(64, 1, 1, 16, 1, true, 63u64 * 512),
            63
        );
        // (b) is_ad=true: even t=64 and t=62 pad to 128 > 64 (rejected -> forces odd chunking),
        // while odd t=63 is unpadded <= 64 (accepted).
        assert!(!base.can_moe_sparse(64, 64, 1, 1, 16, 1, true, lim_64));
        assert!(!base.can_moe_sparse(62, 64, 1, 1, 16, 1, true, lim_64));
        assert!(base.can_moe_sparse(63, 64, 1, 1, 16, 1, true, lim_64));
        // (c) is_ad=false: no AD row padding, so even t=64 is accepted and max chunk is 64.
        assert_eq!(
            base.moe_sparse_max_chunk_tokens(64, 1, 1, 16, 1, false, lim_64),
            64
        );
        assert!(base.can_moe_sparse(64, 64, 1, 1, 16, 1, false, lim_64));

        // Even s_ff=64 with max_t_shared_raw=192 (limit = 192 * 512 = 98,304 B):
        // is_ad=true rejects even t=192 (pads to 256 > 192), accepts odd t=191 and t=128;
        // is_ad=false accepts t=192.
        let lim_192 = 192u64 * 512;
        assert_eq!(
            base.moe_sparse_max_chunk_tokens(64, 1, 1, 16, 64, true, lim_192),
            128
        );
        assert!(!base.can_moe_sparse(192, 64, 1, 1, 16, 64, true, lim_192));
        assert!(base.can_moe_sparse(191, 64, 1, 1, 16, 64, true, lim_192));
        assert!(base.can_moe_sparse(128, 64, 1, 1, 16, 64, true, lim_192));
        assert!(base.can_moe_sparse(192, 64, 1, 1, 16, 64, false, lim_192));
    }
}
