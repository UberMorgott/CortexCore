//! Wave 45A: Production Blackwell `sm_120a` Immutable FP8 (`e4m3`) & MXFP8 (`e4m3` + `ue8m0`)
//! Prepared Inference (`V4Fp8PreparedInfer`) for `V4Model<Cuda<bf16, i32>>`.
//!
//! Packs only the 4 trunk linear matrices per Transformer block (`qkv`, `o_proj`, `gate_up`, `down`)
//! once on GPU (`[K, O] -> [O, K]` + FP8/MXFP8 quantization), while keeping stems, Goal-FiLM,
//! RMSNorm, residuals, PairBias FlashAttention, SwiGLU, Smolgen, and policy/value heads untouched
//! in BF16/FP32.
//!
//! Capability & safety contract:
//! - Queries actual CUDA compute capability via `cudarc` and requires **CC 12.0 (`sm_120`)**
//!   plus CubeCL `MmaConfig` / `ScaledMmaConfig` (`e4m3 x e4m3 -> f32, 16x8x32`), Warp-32, and
//!   sufficient shared memory BEFORE compiling or launching any FP8 kernel.
//! - Requires `PreparedTrunk::CudaFused` model-config eligibility (`head_dim == 32`,
//!   `1 <= pair_buckets <= 64`, `1 <= n_heads <= 65_535`) BEFORE allocating any FP8 weight packs,
//!   returning a clean BF16 fallback (`active_mode() == None`, zero VRAM allocated) otherwise.
//! - Rejects non-finite weights cleanly during preparation, falling back to BF16 (`active_mode() == None`).
//! - Propagates non-finite activations (`NaN` / `±Inf`) via bit-level IEEE-754 exponent checks so
//!   `clamp` / `plane_max` can never mask NaN.
//! - Enforces strict unchecked-launch whitelists (`M % 128 == 0`, `K % 64 == 0`, `O % 64 == 0`,
//!   same device, `DType::BF16`, contiguous aligned buffers, checked grid/byte products),
//!   transparently falling back to Burn's BF16 path for any unsupported shape (including runtime
//!   sequence lengths `N > 64` or `B > 65_535`, which take the non-fused BF16 trunk).

#![cfg(feature = "gpu-cuda")]

use core::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use burn_core::tensor::backend::Backend;
use burn_core::tensor::{DType, Int, Tensor, TensorPrimitive, bf16};
use burn_cubecl::CubeBackend;
use burn_cubecl::fusion::FusionCubeRuntime;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
use burn_cubecl::tensor::CubeTensor;
use burn_cuda::{Cuda, CudaDevice};
use burn_fusion::FusionTensor;
use burn_fusion::stream::{Operation, OperationStreams};
use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};
use burn_nn::Linear;
use burn_tensor::Shape;
use cubecl::cuda::CudaRuntime;
use cubecl::features::{MmaConfig, ScaledMmaConfig};
use cubecl::frontend::cmma;
use cubecl::prelude::*;
use cubecl::{e4m3, ue8m0};

use crate::v4_burn::{V4Model, V4Output};
use crate::v4_config::V4Config;

type InnerCuda = CubeBackend<CudaRuntime, f32, i32, u8>;
type CudaRt = FusionCubeRuntime<CudaRuntime>;
type CudaBf16 = Cuda<bf16, i32>;
type CudaF32 = Cuda<f32, i32>;

const GEMM_WM_TILES: usize = 4;
const GEMM_BM: usize = GEMM_WM_TILES * 32; // 128
const GEMM_BN: usize = 64;
const GEMM_BK: usize = 64;
const ROWWISE_SMEM_BYTES: usize = (GEMM_BM * GEMM_BK + GEMM_BN * GEMM_BK) * 2; // 24,576 B
const MXFP8_SMEM_BYTES: usize = ROWWISE_SMEM_BYTES + (GEMM_BM * 2 + GEMM_BN * 2) * 2; // 25,344 B

/// Quantization mode for Blackwell `sm_120a` FP8 trunk inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum V4Fp8Mode {
    /// Per-row dynamic `e4m3` with FP32 row/column epilogue scales.
    Rowwise,
    /// OCP MXFP8 block-32 `e4m3` with hardware-scaled `ue8m0` block exponents (`16x8x32, 1X`).
    MxBlock32,
}

/// Per-projection enable mask for trunk linear layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct V4Fp8ProjMask {
    pub qkv: bool,
    pub o_proj: bool,
    pub gate_up: bool,
    pub down: bool,
}

impl V4Fp8ProjMask {
    #[inline]
    pub(crate) const fn for_mode(mode: V4Fp8Mode) -> Self {
        match mode {
            V4Fp8Mode::Rowwise | V4Fp8Mode::MxBlock32 => Self {
                qkv: true,
                o_proj: true,
                gate_up: true,
                down: true,
            },
        }
    }

    #[inline]
    pub(crate) const fn any_enabled(self) -> bool {
        self.qkv || self.o_proj || self.gate_up || self.down
    }
}

#[derive(Debug)]
pub(crate) struct V4Fp8PreparedMatrix {
    pub(crate) mode: V4Fp8Mode,
    pub(crate) device: CudaDevice,
    pub(crate) k: usize,
    pub(crate) o: usize,
    pub(crate) max_grid_x: u32,
    pub(crate) max_grid_y: u32,
    pub(crate) w_fp8: cubecl::server::Handle,
    pub(crate) w_scales: cubecl::server::Handle,
}

#[derive(Debug)]
pub(crate) struct V4Fp8PreparedLayer {
    pub(crate) qkv: Option<Arc<V4Fp8PreparedMatrix>>,
    pub(crate) o_proj: Option<Arc<V4Fp8PreparedMatrix>>,
    pub(crate) gate_up: Option<Arc<V4Fp8PreparedMatrix>>,
    pub(crate) down: Option<Arc<V4Fp8PreparedMatrix>>,
}

#[derive(Debug)]
pub(crate) struct V4Fp8PreparedTrunk {
    pub(crate) layers: Arc<[V4Fp8PreparedLayer]>,
    pub(crate) dispatch_count: Arc<AtomicU64>,
}

/// Immutable Blackwell `sm_120a` FP8/MXFP8 prepared inference snapshot of `V4Model<Cuda<bf16, i32>>`.
///
/// If the target GPU is not exact `sm_120` (CC 12.0), lacks the required FP8/MXFP8 MMA feature,
/// the model config is ineligible for `PreparedTrunk::CudaFused` (`head_dim != 32` or
/// `pair_buckets` outside `1..=64`), QAT is enabled, or any trunk weight is non-finite or
/// incompatible, `active_mode()` returns `None` (with zero FP8 weight packs allocated) and
/// `forward(...)` transparently executes the existing pure-BF16 CUDA path.
///
/// At runtime, inputs with `N > 64` (or `B > 65_535`, or `B * N` not a positive multiple of `128`)
/// transparently fall back to the pure-BF16 trunk.
#[derive(Debug, Clone)]
pub struct V4Fp8PreparedInfer {
    model: V4Model<CudaBf16>,
    active_mode: Option<V4Fp8Mode>,
    trunk: Option<Arc<V4Fp8PreparedTrunk>>,
    dispatch_count: Arc<AtomicU64>,
}

impl V4Fp8PreparedInfer {
    /// Returns the active FP8 mode, or `None` if preparation fell back to pure BF16.
    #[inline]
    pub fn active_mode(&self) -> Option<V4Fp8Mode> {
        self.active_mode
    }

    /// Total number of FP8/MXFP8 trunk linear GEMM dispatches executed by this handle.
    #[inline]
    pub fn fp8_dispatch_count(&self) -> u64 {
        self.dispatch_count.load(Ordering::Relaxed)
    }

    /// Resets the diagnostic FP8 dispatch counter to zero.
    #[inline]
    pub fn reset_fp8_dispatch_count(&self) {
        self.dispatch_count.store(0, Ordering::Relaxed);
    }

    /// Borrows the underlying immutable `V4Model<Cuda<bf16, i32>>` snapshot.
    #[inline]
    pub fn model(&self) -> &V4Model<CudaBf16> {
        &self.model
    }

    /// Returns the model's `V4Config`.
    #[inline]
    pub fn config(&self) -> V4Config {
        self.model.config
    }

    /// Identical forward contract to `V4Model<Cuda<bf16, i32>>::forward`, accelerating eligible
    /// trunk linear projections via Blackwell `sm_120a` FP8/MXFP8 Tensor Core MMA.
    ///
    /// Runtime calls with `N > 64` (outside `PreparedTrunk::CudaFused`), `B > 65_535`, or
    /// `(B * N) % 128 != 0` transparently fall back to the pure-BF16 trunk.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        entities: Tensor<CudaBf16, 3>,
        entity_mask: Tensor<CudaBf16, 2>,
        pair_codes: Tensor<CudaBf16, 3, Int>,
        goal: Option<Tensor<CudaBf16, 2>>,
        actions: Tensor<CudaBf16, 3>,
        actor_idx: Tensor<CudaBf16, 2, Int>,
        target_idx: Tensor<CudaBf16, 2, Int>,
    ) -> V4Output<CudaBf16> {
        self.model.forward_with_fp8_trunk(
            entities,
            entity_mask,
            pair_codes,
            goal,
            actions,
            actor_idx,
            target_idx,
            self.trunk.as_deref(),
        )
    }
}

impl V4Model<CudaBf16> {
    /// Creates an immutable FP8/MXFP8 inference snapshot of this pure-BF16 CUDA model.
    ///
    /// Queries exact CUDA compute capability (`sm_120` = CC 12.0) and CubeCL MMA support once
    /// before compiling or launching any FP8 kernel. Requires `PreparedTrunk::CudaFused`
    /// eligibility (`head_dim == 32`, `1 <= pair_buckets <= 64`) before allocating FP8 weight
    /// packs; falls back cleanly to BF16 (`active_mode() == None`) on unsupported GPUs,
    /// incompatible configs/shapes, QAT models, or non-finite weights. Runtime calls with `N > 64`
    /// fall back to the BF16 trunk.
    pub fn prepare_fp8_inference(&self, mode: V4Fp8Mode) -> V4Fp8PreparedInfer {
        prepare_fp8_inference_with_mask(self, mode, V4Fp8ProjMask::for_mode(mode))
    }
}

impl V4Model<CudaF32> {
    /// Convenience helper: casts this FP32 CUDA model to pure `Cuda<bf16, i32>` via
    /// [`V4Model::cast_to_bf16_inference`] and packs its trunk linear layers for FP8/MXFP8 inference.
    ///
    /// Obeys the exact same BF16 fallback contract as [`V4Model<CudaBf16>::prepare_fp8_inference`]:
    /// QAT models (`self.qat == true`) and ineligible configs return `active_mode() == None` with
    /// zero FP8 weight packs allocated, and runtime calls with `N > 64` fall back to the BF16 trunk.
    pub fn prepare_fp8_inference(
        &self,
        mode: V4Fp8Mode,
        device: &CudaDevice,
    ) -> V4Fp8PreparedInfer {
        if self.qat {
            let mut model_bf16 = self.cast_to_bf16_inference(device);
            model_bf16.set_qat(true);
            return V4Fp8PreparedInfer {
                model: model_bf16,
                active_mode: None,
                trunk: None,
                dispatch_count: Arc::new(AtomicU64::new(0)),
            };
        }
        self.cast_to_bf16_inference(device)
            .prepare_fp8_inference(mode)
    }
}

// ---------------------------------------------------------------------------
// Exact sm_120 Capability Guard
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct DeviceFp8Caps {
    max_grid_x: u32,
    max_grid_y: u32,
}

type CcCacheMap = HashMap<usize, Option<(i32, i32)>>;

fn query_cuda_compute_capability(device: &CudaDevice) -> Option<(i32, i32)> {
    static CC_CACHE: OnceLock<Mutex<CcCacheMap>> = OnceLock::new();
    let cache = CC_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(&cached) = guard.get(&device.index)
    {
        return cached;
    }

    let queried = (|| -> Option<(i32, i32)> {
        cudarc::driver::result::init().ok()?;
        let dev = cudarc::driver::result::device::get(device.index as i32).ok()?;
        // SAFETY: `dev` is a valid CUDA device handle returned by `device::get`,
        // and both attributes are read-only integer properties.
        let (major, minor) = unsafe {
            let maj = cudarc::driver::result::device::get_attribute(
                dev,
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            )
            .ok()?;
            let min = cudarc::driver::result::device::get_attribute(
                dev,
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            )
            .ok()?;
            (maj, min)
        };
        Some((major, minor))
    })();

    if let Ok(mut guard) = cache.lock() {
        guard.insert(device.index, queried);
    }
    queried
}

fn check_sm120_fp8_caps(device: &CudaDevice, mode: V4Fp8Mode) -> Option<DeviceFp8Caps> {
    // Require exact Blackwell consumer/workstation CC 12.0 (`sm_120`) before compiling any kernel.
    if query_cuda_compute_capability(device) != Some((12, 0)) {
        return None;
    }

    let client = CudaRuntime::client(device);
    let props = client.properties();
    let hw = &props.hardware;
    if hw.plane_size_min != 32 || hw.plane_size_max != 32 || hw.max_units_per_cube < 128 {
        return None;
    }

    let required_smem = match mode {
        V4Fp8Mode::Rowwise => ROWWISE_SMEM_BYTES,
        V4Fp8Mode::MxBlock32 => MXFP8_SMEM_BYTES,
    };
    if hw.max_shared_memory_size < required_smem {
        return None;
    }

    let features = client.features();
    let supported = match mode {
        V4Fp8Mode::Rowwise => features.matmul.mma.contains(&MmaConfig {
            a_type: e4m3::cube_type(),
            b_type: e4m3::cube_type(),
            cd_type: f32::cube_type(),
            m: 16,
            n: 8,
            k: 32,
        }),
        V4Fp8Mode::MxBlock32 => features.matmul.scaled_mma.contains(&ScaledMmaConfig {
            a_type: e4m3::cube_type(),
            b_type: e4m3::cube_type(),
            cd_type: f32::cube_type(),
            scales_type: ue8m0::cube_type(),
            m: 16,
            n: 8,
            k: 32,
            scales_factor: 1,
        }),
    };
    if !supported {
        return None;
    }

    Some(DeviceFp8Caps {
        max_grid_x: hw.max_cube_count.0,
        max_grid_y: hw.max_cube_count.1,
    })
}

// ---------------------------------------------------------------------------
// CubeCL Kernels (`*_w45a_kernel`, versioned for compile-cache isolation)
// ---------------------------------------------------------------------------

#[cube]
fn f32_max_w45a(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Bit-level IEEE-754 non-finite check (`NaN` or `±Inf`), immune to CUDA `--use_fast_math`.
#[cube]
fn f32_nonfinite_u32_w45a(v: f32) -> u32 {
    let bits = u32::reinterpret(v);
    let mut out = 0u32;
    if (bits & 0x7f80_0000u32) == 0x7f80_0000u32 {
        out = 1u32;
    }
    out
}

/// Single-pass row-wise dynamic quantization: `BF16[rows, K] -> (e4m3[rows, K], f32[rows])`.
/// 1 warp (32 lanes) per row, 4 warps per CTA. Propagates any non-finite element in the row
/// to `scale = NaN` and `dst = e4m3::NaN` so `clamp`/`plane_max` can never hide NaN.
#[cube(launch_unchecked)]
fn quant_bf16_to_fp8_rowwise_w45a_kernel(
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
        let mut local_nf = 0u32;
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

                local_nf = local_nf
                    | f32_nonfinite_u32_w45a(v0)
                    | f32_nonfinite_u32_w45a(v1)
                    | f32_nonfinite_u32_w45a(v2)
                    | f32_nonfinite_u32_w45a(v3);

                let m01 = f32_max_w45a(v0.abs(), v1.abs());
                let m23 = f32_max_w45a(v2.abs(), v3.abs());
                local_max = f32_max_w45a(local_max, f32_max_w45a(m01, m23));
            }
        }

        let any_nf = plane_max(local_nf);
        if any_nf != 0u32 {
            // Runtime lvalue `nan_bits` ensures valid CUDA `reinterpret_cast<float const&>(...)`.
            let nan_bits = any_nf | 0x7fc0_0000u32;
            let nan_f32 = f32::reinterpret(nan_bits);
            let q_nan = e4m3::cast_from(nan_f32);
            let mut qv_nan = Vector::<e4m3, Const<4>>::empty();
            qv_nan[0] = q_nan;
            qv_nan[1] = q_nan;
            qv_nan[2] = q_nan;
            qv_nan[3] = q_nan;
            if lane == 0usize {
                scales[row] = nan_f32;
            }
            #[unroll]
            for it in 0..iters {
                let col_v4 = it * 32usize + lane;
                if col_v4 < k_v4 {
                    dst[row_base + col_v4] = qv_nan;
                }
            }
        } else {
            let row_max = plane_max(local_max);
            let scale = f32_max_w45a(row_max * (1.0_f32 / 448.0_f32), 1e-12_f32);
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
}

/// Vectorized single-pass block-32 MXFP8 dynamic quantization:
/// `BF16[num_blocks * 32] -> (e4m3[num_blocks * 32], ue8m0[num_blocks])`.
/// 1 warp (32 lanes) processes 4 blocks of 32 elements (8 lanes/block x `Vector<bf16, 4>`),
/// 4 warps/CTA = 16 blocks/CTA, using uniform 8-lane XOR-shuffle reductions and bit-level NaN/Inf
/// propagation.
#[cube(launch_unchecked)]
fn quant_bf16_to_mxfp8_block32_w45a_kernel(
    src: &Array<Vector<bf16, Const<4>>>,
    dst: &mut Array<Vector<e4m3, Const<4>>>,
    scales: &mut Array<ue8m0>,
    num_blocks: usize,
) {
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let sub_blk = lane / 8usize;
    let sub_lane = lane % 8usize;
    let blk = ((CUBE_POS_X as usize) * 4usize + warp) * 4usize + sub_blk;
    let active = blk < num_blocks;

    let mut v0 = 0.0_f32;
    let mut v1 = 0.0_f32;
    let mut v2 = 0.0_f32;
    let mut v3 = 0.0_f32;
    let mut local_max = 0.0_f32;
    let mut local_nf = 0u32;

    if active {
        let raw = src[blk * 8usize + sub_lane];
        v0 = f32::cast_from(raw[0]);
        v1 = f32::cast_from(raw[1]);
        v2 = f32::cast_from(raw[2]);
        v3 = f32::cast_from(raw[3]);
        local_nf = f32_nonfinite_u32_w45a(v0)
            | f32_nonfinite_u32_w45a(v1)
            | f32_nonfinite_u32_w45a(v2)
            | f32_nonfinite_u32_w45a(v3);
        let m01 = f32_max_w45a(v0.abs(), v1.abs());
        let m23 = f32_max_w45a(v2.abs(), v3.abs());
        local_max = f32_max_w45a(m01, m23);
    }

    // Uniform 8-lane sub-warp reductions (all 32 lanes participate).
    let mut blk_max = local_max;
    blk_max = f32_max_w45a(blk_max, plane_shuffle_xor(blk_max, 4u32));
    blk_max = f32_max_w45a(blk_max, plane_shuffle_xor(blk_max, 2u32));
    blk_max = f32_max_w45a(blk_max, plane_shuffle_xor(blk_max, 1u32));

    let mut any_nf = local_nf;
    any_nf |= plane_shuffle_xor(any_nf, 4u32);
    any_nf |= plane_shuffle_xor(any_nf, 2u32);
    any_nf |= plane_shuffle_xor(any_nf, 1u32);

    if active {
        if any_nf != 0u32 {
            // Runtime lvalue `nan_bits` ensures valid CUDA `reinterpret_cast<float const&>(...)`.
            let nan_bits = any_nf | 0x7fc0_0000u32;
            let nan_f32 = f32::reinterpret(nan_bits);
            let q_nan = e4m3::cast_from(nan_f32);
            let mut qv = Vector::<e4m3, Const<4>>::empty();
            qv[0] = q_nan;
            qv[1] = q_nan;
            qv[2] = q_nan;
            qv[3] = q_nan;
            dst[blk * 8usize + sub_lane] = qv;
            if sub_lane == 0usize {
                scales[blk] = ue8m0::cast_from(nan_f32);
            }
        } else {
            let scale_in = f32_max_w45a(blk_max * (1.0_f32 / 448.0_f32), 1e-12_f32);
            let s_ue8m0 = ue8m0::cast_from(scale_in);
            let inv_scale = 1.0_f32 / f32::cast_from(s_ue8m0);
            let mut qv = Vector::<e4m3, Const<4>>::empty();
            qv[0] = e4m3::cast_from(clamp(v0 * inv_scale, -448.0_f32, 448.0_f32));
            qv[1] = e4m3::cast_from(clamp(v1 * inv_scale, -448.0_f32, 448.0_f32));
            qv[2] = e4m3::cast_from(clamp(v2 * inv_scale, -448.0_f32, 448.0_f32));
            qv[3] = e4m3::cast_from(clamp(v3 * inv_scale, -448.0_f32, 448.0_f32));
            dst[blk * 8usize + sub_lane] = qv;
            if sub_lane == 0usize {
                scales[blk] = s_ue8m0;
            }
        }
    }
}

#[cube]
fn smem_swizzle_v4_w45a(row: usize, col_v4: usize) -> usize {
    row * 16usize + (col_v4 ^ (((row >> 1usize) & 3usize) << 2usize))
}

#[cube]
fn mma_e4m3_acc_inplace_w45a(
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
fn mma_e4m3_scaled_acc_inplace_w45a(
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

/// High-throughput 2-stage XOR-swizzled Blackwell `sm_120a` Row-wise FP8 GEMM (`16x8x32` MMA).
/// `A[M, K] (e4m3) @ B_t[O, K]^T (e4m3) * scales_a[M] * scales_b[O] -> Out[M, O] (O: bf16/f32)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn fp8_tiled_gemm_w45a_kernel<O: Float>(
    a: &Array<Vector<e4m3, Const<4>>>,
    b_t: &Array<Vector<e4m3, Const<4>>>,
    scales_a: &Array<f32>,
    scales_b: &Array<f32>,
    out: &mut Array<Vector<O, Const<2>>>,
    #[comptime] n_dim: usize,
    #[comptime] k_dim: usize,
    #[comptime] wm_tiles: usize,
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

    let mut smem_a = SharedMemory::<Vector<e4m3, Const<4>>>::new(comptime!(a_stage_elems * 2usize));
    let mut smem_b = SharedMemory::<Vector<e4m3, Const<4>>>::new(comptime!(b_stage_elems * 2usize));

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
        smem_a[smem_swizzle_v4_w45a(row, load_col_v4)] = a[g_idx];
    }
    #[unroll]
    for r_step in 0..8usize {
        let row = r_step * 8usize + load_row_off;
        let g_idx = (block_n + row) * k_v4 + load_col_v4;
        smem_b[smem_swizzle_v4_w45a(row, load_col_v4)] = b_t[g_idx];
    }
    sync_cube();

    for k_tile in 0..k_tiles {
        let cur_stage = k_tile & 1usize;
        let next_stage = cur_stage ^ 1usize;
        let cur_a_off = cur_stage * a_stage_elems;
        let cur_b_off = cur_stage * b_stage_elems;

        if k_tile + 1usize < k_tiles {
            let next_k_v4 = (k_tile + 1usize) * 16usize;
            let next_a_off = next_stage * a_stage_elems;
            let next_b_off = next_stage * b_stage_elems;
            #[unroll]
            for r_step in 0..a_load_steps {
                let row = r_step * 8usize + load_row_off;
                let g_idx = (block_m + row) * k_v4 + next_k_v4 + load_col_v4;
                smem_a[next_a_off + smem_swizzle_v4_w45a(row, load_col_v4)] = a[g_idx];
            }
            #[unroll]
            for r_step in 0..8usize {
                let row = r_step * 8usize + load_row_off;
                let g_idx = (block_n + row) * k_v4 + next_k_v4 + load_col_v4;
                smem_b[next_b_off + smem_swizzle_v4_w45a(row, load_col_v4)] = b_t[g_idx];
            }
        }

        #[unroll]
        for ks in 0..2usize {
            let c0 = ks * 8usize + tid;
            let c1 = c0 + 4usize;

            let mut b_frags = Sequence::<Array<Vector<e4m3, Const<4>>>>::new();
            #[unroll]
            for ni in 0..4usize {
                let bn = warp_n_off + ni * 8usize + group;
                let mut fb = Array::<Vector<e4m3, Const<4>>>::new(2usize);
                fb[0] = smem_b[cur_b_off + smem_swizzle_v4_w45a(bn, c0)];
                fb[1] = smem_b[cur_b_off + smem_swizzle_v4_w45a(bn, c1)];
                b_frags.push(fb);
            }

            #[unroll]
            for mi in 0..wm_tiles {
                let r0 = warp_m_off + mi * 16usize + group;
                let r1 = r0 + 8usize;
                let mut fa = Array::<Vector<e4m3, Const<4>>>::new(4usize);
                fa[0] = smem_a[cur_a_off + smem_swizzle_v4_w45a(r0, c0)];
                fa[1] = smem_a[cur_a_off + smem_swizzle_v4_w45a(r1, c0)];
                fa[2] = smem_a[cur_a_off + smem_swizzle_v4_w45a(r0, c1)];
                fa[3] = smem_a[cur_a_off + smem_swizzle_v4_w45a(r1, c1)];

                #[unroll]
                for ni in 0..4usize {
                    mma_e4m3_acc_inplace_w45a(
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

    // Hoisted epilogue: load column scales once (4x fewer GMEM scale reads).
    let mut sb0 = Array::<f32>::new(4usize);
    let mut sb1 = Array::<f32>::new(4usize);
    #[unroll]
    for ni in 0..4usize {
        let col0 = block_n + warp_n_off + ni * 8usize + tid * 2usize;
        sb0[ni] = scales_b[col0];
        sb1[ni] = scales_b[col0 + 1usize];
    }

    #[unroll]
    for mi in 0..wm_tiles {
        let r0 = block_m + warp_m_off + mi * 16usize + group;
        let r1 = r0 + 8usize;
        let sa0 = scales_a[r0];
        let sa1 = scales_a[r1];

        #[unroll]
        for ni in 0..4usize {
            let col0 = block_n + warp_n_off + ni * 8usize + tid * 2usize;
            let c_v2 = col0 / 2usize;
            let acc = accs.index(mi * 4usize + ni);
            let a0 = acc[0];
            let a1 = acc[1];
            let c_sb0 = sb0[ni];
            let c_sb1 = sb1[ni];

            let mut out0 = Vector::<O, Const<2>>::empty();
            let mut out1 = Vector::<O, Const<2>>::empty();
            out0[0] = O::cast_from(a0[0] * sa0 * c_sb0);
            out0[1] = O::cast_from(a0[1] * sa0 * c_sb1);
            out1[0] = O::cast_from(a1[0] * sa1 * c_sb0);
            out1[1] = O::cast_from(a1[1] * sa1 * c_sb1);
            out[r0 * n_v2 + c_v2] = out0;
            out[r1 * n_v2 + c_v2] = out1;
        }
    }
}

/// High-throughput 2-stage XOR-swizzled Blackwell `sm_120a` MXFP8 block-32 scaled GEMM
/// (`16x8x32, 1X`, `e4m3 + ue8m0 -> f32 -> O`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn mxfp8_tiled_gemm_w45a2_kernel<O: Float>(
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
        smem_a[smem_swizzle_v4_w45a(row, load_col_v4)] = a[g_idx];
    }
    #[unroll]
    for r_step in 0..8usize {
        let row = r_step * 8usize + load_row_off;
        let g_idx = (block_n + row) * k_v4 + load_col_v4;
        smem_b[smem_swizzle_v4_w45a(row, load_col_v4)] = b_t[g_idx];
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

    // Zero-initialize all 4 scale lanes so bytes 1..3 are deterministic when passed to scaled MMA.
    let mut sa_reg = Vector::<ue8m0, Const<4>>::new(comptime!(ue8m0::from_bits(0)));
    let mut sb_reg = Vector::<ue8m0, Const<4>>::new(comptime!(ue8m0::from_bits(0)));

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
                smem_a[next_a_off + smem_swizzle_v4_w45a(row, load_col_v4)] = a[g_idx];
            }
            #[unroll]
            for r_step in 0..8usize {
                let row = r_step * 8usize + load_row_off;
                let g_idx = (block_n + row) * k_v4 + next_k_v4 + load_col_v4;
                smem_b[next_b_off + smem_swizzle_v4_w45a(row, load_col_v4)] = b_t[g_idx];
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
                fb[0] = smem_b[cur_b_off + smem_swizzle_v4_w45a(bn, c0)];
                fb[1] = smem_b[cur_b_off + smem_swizzle_v4_w45a(bn, c1)];
                b_frags.push(fb);
                sb_vals[ni] = smem_sb[cur_sb_off + bn * 2usize + ks];
            }

            #[unroll]
            for mi in 0..wm_tiles {
                let r0 = warp_m_off + mi * 16usize + group;
                let r1 = r0 + 8usize;
                let mut fa = Array::<Vector<e4m3, Const<4>>>::new(4usize);
                fa[0] = smem_a[cur_a_off + smem_swizzle_v4_w45a(r0, c0)];
                fa[1] = smem_a[cur_a_off + smem_swizzle_v4_w45a(r1, c0)];
                fa[2] = smem_a[cur_a_off + smem_swizzle_v4_w45a(r0, c1)];
                fa[3] = smem_a[cur_a_off + smem_swizzle_v4_w45a(r1, c1)];

                let sa_row = warp_m_off + mi * 16usize + sa_lane_off;
                sa_reg[0] = smem_sa[cur_sa_off + sa_row * 2usize + ks];

                #[unroll]
                for ni in 0..4usize {
                    sb_reg[0] = sb_vals[ni];
                    mma_e4m3_scaled_acc_inplace_w45a(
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
// Internal Helpers: Contiguous Alignment, Packing & Burn Fusion Custom Ops
// ---------------------------------------------------------------------------

#[inline]
fn try_cast<Src: 'static, Dst: 'static>(x: Src) -> Result<Dst, Src> {
    let mut opt = Some(x);
    match (&mut opt as &mut dyn Any).downcast_mut::<Option<Dst>>() {
        Some(dst) => Ok(dst.take().unwrap()),
        None => Err(opt.unwrap()),
    }
}

/// Ensures `tensor` is contiguous and its start byte offset is aligned to `align_bytes`
/// (required before casting a raw buffer view into `Vector<bf16, 4>`).
fn into_contiguous_aligned_bf16(
    tensor: CubeTensor<CudaRuntime>,
    align_bytes: u64,
) -> CubeTensor<CudaRuntime> {
    let t = into_contiguous(tensor);
    let misaligned = t
        .handle
        .offset_start
        .is_some_and(|off| !off.is_multiple_of(align_bytes));
    if !misaligned {
        return t;
    }
    let (client, device, dtype) = (t.client.clone(), t.device.clone(), t.dtype);
    let output = cubecl::std::tensor::into_contiguous(&client, t.binding(), dtype.into());
    CubeTensor::new(client, output.handle, *output.metadata, device, dtype)
}

fn launch_quant_rowwise_raw(
    client: &ComputeClient<CudaRuntime>,
    src_bf16: ArrayArg<CudaRuntime>,
    dst_fp8: cubecl::server::Handle,
    scales: cubecl::server::Handle,
    rows: usize,
    k: usize,
) {
    debug_assert_eq!(k % 4, 0);
    let cube_count = CubeCount::Static(rows.div_ceil(4) as u32, 1, 1);
    let cube_dim = CubeDim::new_2d(32, 4);
    unsafe {
        quant_bf16_to_fp8_rowwise_w45a_kernel::launch_unchecked::<CudaRuntime>(
            client,
            cube_count,
            cube_dim,
            src_bf16,
            ArrayArg::from_raw_parts(dst_fp8, rows * k),
            ArrayArg::from_raw_parts(scales, rows),
            rows,
            k / 4,
        );
    }
}

fn launch_quant_mxfp8_raw(
    client: &ComputeClient<CudaRuntime>,
    src_bf16: ArrayArg<CudaRuntime>,
    dst_fp8: cubecl::server::Handle,
    scales: cubecl::server::Handle,
    rows: usize,
    k: usize,
) {
    debug_assert_eq!(k % 32, 0);
    let num_blocks = rows * (k / 32);
    let cube_count = CubeCount::Static(num_blocks.div_ceil(16) as u32, 1, 1);
    let cube_dim = CubeDim::new_2d(32, 4);
    unsafe {
        quant_bf16_to_mxfp8_block32_w45a_kernel::launch_unchecked::<CudaRuntime>(
            client,
            cube_count,
            cube_dim,
            src_bf16,
            ArrayArg::from_raw_parts(dst_fp8, rows * k),
            ArrayArg::from_raw_parts(scales, num_blocks),
            num_blocks,
        );
    }
}

#[derive(Debug)]
struct PackWeightSlot {
    w_fp8: cubecl::server::Handle,
    w_scales: cubecl::server::Handle,
    scale_len: usize,
}

#[derive(Debug)]
struct PackWeightOp {
    w_t: TensorIr,
    done: TensorIr,
    mode: V4Fp8Mode,
    o: usize,
    k: usize,
    slot: Arc<Mutex<Option<PackWeightSlot>>>,
}

impl Operation<CudaRt> for PackWeightOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let w_t = into_contiguous_aligned_bf16(
            handles.get_float_tensor::<InnerCuda>(&self.w_t),
            8,
        );
        let client = w_t.client.clone();
        let device = w_t.device.clone();

        let (w_fp8, w_scales, scale_len) = match self.mode {
            V4Fp8Mode::Rowwise => {
                let fp8_h = client.empty(self.o * self.k);
                let scales_h = client.empty(self.o * core::mem::size_of::<f32>());
                launch_quant_rowwise_raw(
                    &client,
                    w_t.into_array_arg(),
                    fp8_h.clone(),
                    scales_h.clone(),
                    self.o,
                    self.k,
                );
                (fp8_h, scales_h, self.o)
            }
            V4Fp8Mode::MxBlock32 => {
                let n_blocks = self.o * (self.k / 32);
                let fp8_h = client.empty(self.o * self.k);
                let scales_h = client.empty(n_blocks);
                launch_quant_mxfp8_raw(
                    &client,
                    w_t.into_array_arg(),
                    fp8_h.clone(),
                    scales_h.clone(),
                    self.o,
                    self.k,
                );
                (fp8_h, scales_h, n_blocks)
            }
        };

        if let Ok(mut guard) = self.slot.lock() {
            *guard = Some(PackWeightSlot {
                w_fp8,
                w_scales,
                scale_len,
            });
        }

        let done = empty_device_contiguous_dtype(client, device, Shape::new([1]), DType::BF16);
        handles.register_float_tensor::<InnerCuda>(&self.done.id, done);
    }
}

struct PendingPackedMatrix {
    o: usize,
    k: usize,
    slot: Arc<Mutex<Option<PackWeightSlot>>>,
    done: Tensor<CudaBf16, 1>,
}

fn enqueue_pack_linear(
    lin: &Linear<CudaBf16>,
    mode: V4Fp8Mode,
    caps: DeviceFp8Caps,
) -> Option<PendingPackedMatrix> {
    if lin.bias.is_some() {
        return None;
    }
    let w = lin.weight.val();
    if w.dtype() != DType::BF16 {
        return None;
    }
    let [k, o] = w.dims();
    if k == 0 || o == 0 || !k.is_multiple_of(GEMM_BK) || !o.is_multiple_of(GEMM_BN) {
        return None;
    }
    let elem_bytes = o.checked_mul(k)?;
    let _scale_bytes = match mode {
        V4Fp8Mode::Rowwise => o.checked_mul(core::mem::size_of::<f32>())?,
        V4Fp8Mode::MxBlock32 => o.checked_mul(k / 32)?,
    };
    let quant_blocks_x = match mode {
        V4Fp8Mode::Rowwise => u32::try_from(o.div_ceil(4)).ok()?,
        V4Fp8Mode::MxBlock32 => u32::try_from((o * (k / 32)).div_ceil(16)).ok()?,
    };
    if elem_bytes == 0 || quant_blocks_x > caps.max_grid_x || (o / GEMM_BN) as u32 > caps.max_grid_x
    {
        return None;
    }

    // Transpose [K, O] -> [O, K] on GPU; PackWeightOp materializes contiguously inside Burn fusion.
    let w_t = w.swap_dims(0, 1);
    let w_ft: FusionTensor<CudaRt> = w_t.into_primitive().tensor();
    let client = w_ft.client.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&w_ft);
    let w_t_ir = w_ft.into_ir();
    let done_ir = TensorIr::uninit(client.create_empty_handle(), Shape::new([1]), DType::BF16);

    let slot = Arc::new(Mutex::new(None));
    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_fp8_pack_weight_w45a",
        core::slice::from_ref(&w_t_ir),
        core::slice::from_ref(&done_ir),
    ));
    let op = PackWeightOp {
        w_t: w_t_ir,
        done: done_ir,
        mode,
        o,
        k,
        slot: slot.clone(),
    };
    let done_ft = client.register(streams, ir, op).pop().unwrap();
    let done = Tensor::<CudaBf16, 1>::from_primitive(TensorPrimitive::Float(done_ft));
    Some(PendingPackedMatrix { o, k, slot, done })
}

fn finalize_packed_matrix(
    pending: PendingPackedMatrix,
    mode: V4Fp8Mode,
    device: &CudaDevice,
    caps: DeviceFp8Caps,
    client: &ComputeClient<CudaRuntime>,
) -> Option<Arc<V4Fp8PreparedMatrix>> {
    let slot = pending.slot.lock().ok()?.take()?;
    // Exact weight finiteness check via packed scales: our quantizer guarantees `scales[i]` is
    // `f32::NaN` (Rowwise) or `ue8m0(0xFF)` (MxBlock32) iff any element in that row/block is
    // `NaN` or `±Inf`. Reading tiny scales (~23-41 KB total for V4 192x3) avoids CPU weight copies.
    let scale_bytes = client.read_one_unchecked(slot.w_scales.clone());
    let all_finite = match mode {
        V4Fp8Mode::Rowwise => {
            let scales = f32::from_bytes(&scale_bytes);
            scales.len() == slot.scale_len && scales.iter().all(|s| s.is_finite() && *s > 0.0)
        }
        V4Fp8Mode::MxBlock32 => {
            let scales = ue8m0::from_bytes(&scale_bytes);
            scales.len() == slot.scale_len && scales.iter().all(|s| s.to_bits() != 0xff)
        }
    };
    if !all_finite {
        return None;
    }

    Some(Arc::new(V4Fp8PreparedMatrix {
        mode,
        device: device.clone(),
        k: pending.k,
        o: pending.o,
        max_grid_x: caps.max_grid_x,
        max_grid_y: caps.max_grid_y,
        w_fp8: slot.w_fp8,
        w_scales: slot.w_scales,
    }))
}

pub(crate) fn prepare_fp8_inference_with_mask(
    model: &V4Model<CudaBf16>,
    mode: V4Fp8Mode,
    mask: V4Fp8ProjMask,
) -> V4Fp8PreparedInfer {
    let snapshot = model.clone();
    let dispatch_count = Arc::new(AtomicU64::new(0));
    let fallback = |snapshot: V4Model<CudaBf16>, dispatch_count: Arc<AtomicU64>| V4Fp8PreparedInfer {
        model: snapshot,
        active_mode: None,
        trunk: None,
        dispatch_count,
    };

    let n_heads = snapshot.config.n_heads;
    let cuda_fused_eligible = n_heads > 0
        && snapshot.config.d_model.is_multiple_of(n_heads)
        && crate::v4_cuda_kernels::can_fused_flash_pair_bias::<CudaBf16>(
            1,
            1,
            n_heads,
            snapshot.config.d_model / n_heads,
            snapshot.config.pair_buckets,
            true,
        );
    if snapshot.qat || snapshot.layers.is_empty() || !mask.any_enabled() || !cuda_fused_eligible {
        return fallback(snapshot, dispatch_count);
    }

    let device = snapshot.layers[0].qkv.weight.val().device();
    let Some(caps) = check_sm120_fp8_caps(&device, mode) else {
        return fallback(snapshot, dispatch_count);
    };

    // Verify all trunk layers live on the same device.
    for layer in &snapshot.layers {
        if layer.qkv.weight.val().device() != device
            || layer.o_proj.weight.val().device() != device
            || layer.gate_up.weight.val().device() != device
            || layer.down.weight.val().device() != device
        {
            return fallback(snapshot, dispatch_count);
        }
    }

    // Queue all enabled weight packs across all layers inside Burn fusion (zero per-matrix sync).
    let mut pending_layers = Vec::with_capacity(snapshot.layers.len());
    let mut barriers = Vec::with_capacity(snapshot.layers.len() * 4);
    for layer in &snapshot.layers {
        let qkv = if mask.qkv {
            let p = enqueue_pack_linear(&layer.qkv, mode, caps);
            let Some(p) = p else {
                return fallback(snapshot, dispatch_count);
            };
            barriers.push(p.done.clone());
            Some(p)
        } else {
            None
        };
        let o_proj = if mask.o_proj {
            let p = enqueue_pack_linear(&layer.o_proj, mode, caps);
            let Some(p) = p else {
                return fallback(snapshot, dispatch_count);
            };
            barriers.push(p.done.clone());
            Some(p)
        } else {
            None
        };
        let gate_up = if mask.gate_up {
            let p = enqueue_pack_linear(&layer.gate_up, mode, caps);
            let Some(p) = p else {
                return fallback(snapshot, dispatch_count);
            };
            barriers.push(p.done.clone());
            Some(p)
        } else {
            None
        };
        let down = if mask.down {
            let p = enqueue_pack_linear(&layer.down, mode, caps);
            let Some(p) = p else {
                return fallback(snapshot, dispatch_count);
            };
            barriers.push(p.done.clone());
            Some(p)
        } else {
            None
        };
        pending_layers.push((qkv, o_proj, gate_up, down));
    }

    // Single fusion-flush + device sync for all queued weight pack ops.
    if !barriers.is_empty() {
        let _ = Tensor::cat(barriers, 0).into_data();
    }
    let client = CudaRuntime::client(&device);
    if cubecl::future::block_on(client.sync()).is_err() {
        return fallback(snapshot, dispatch_count);
    }

    let mut layers = Vec::with_capacity(pending_layers.len());
    for (qkv, o_proj, gate_up, down) in pending_layers {
        let qkv = match qkv {
            Some(p) => match finalize_packed_matrix(p, mode, &device, caps, &client) {
                Some(m) => Some(m),
                None => return fallback(snapshot, dispatch_count),
            },
            None => None,
        };
        let o_proj = match o_proj {
            Some(p) => match finalize_packed_matrix(p, mode, &device, caps, &client) {
                Some(m) => Some(m),
                None => return fallback(snapshot, dispatch_count),
            },
            None => None,
        };
        let gate_up = match gate_up {
            Some(p) => match finalize_packed_matrix(p, mode, &device, caps, &client) {
                Some(m) => Some(m),
                None => return fallback(snapshot, dispatch_count),
            },
            None => None,
        };
        let down = match down {
            Some(p) => match finalize_packed_matrix(p, mode, &device, caps, &client) {
                Some(m) => Some(m),
                None => return fallback(snapshot, dispatch_count),
            },
            None => None,
        };
        layers.push(V4Fp8PreparedLayer {
            qkv,
            o_proj,
            gate_up,
            down,
        });
    }

    let trunk = Arc::new(V4Fp8PreparedTrunk {
        layers: layers.into(),
        dispatch_count: dispatch_count.clone(),
    });

    V4Fp8PreparedInfer {
        model: snapshot,
        active_mode: Some(mode),
        trunk: Some(trunk),
        dispatch_count,
    }
}

// ---------------------------------------------------------------------------
// Burn Fusion Custom Op for Runtime FP8 / MXFP8 Linear Forward
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Fp8LinearFwdOp {
    x: TensorIr,
    out: TensorIr,
    packed: Arc<V4Fp8PreparedMatrix>,
    dispatch_count: Arc<AtomicU64>,
    m: usize,
}

impl Operation<CudaRt> for Fp8LinearFwdOp {
    fn execute(&self, handles: &mut HandleContainer<<InnerCuda as burn_ir::BackendIr>::Handle>) {
        let x = into_contiguous_aligned_bf16(
            handles.get_float_tensor::<InnerCuda>(&self.x),
            8,
        );
        debug_assert_eq!(x.dtype, DType::BF16);
        debug_assert_eq!(x.device, self.packed.device);

        let client = x.client.clone();
        let out = empty_device_contiguous_dtype(
            client.clone(),
            x.device.clone(),
            self.out.shape.clone(),
            DType::BF16,
        );

        let m = self.m;
        let k = self.packed.k;
        let o = self.packed.o;
        let a_fp8 = client.empty(m * k);
        let cube_count = CubeCount::Static((o / GEMM_BN) as u32, (m / GEMM_BM) as u32, 1);
        let cube_dim = CubeDim::new_2d(32, 4);

        match self.packed.mode {
            V4Fp8Mode::Rowwise => {
                let sa = client.empty(m * core::mem::size_of::<f32>());
                launch_quant_rowwise_raw(&client, x.into_array_arg(), a_fp8.clone(), sa.clone(), m, k);
                unsafe {
                    fp8_tiled_gemm_w45a_kernel::launch_unchecked::<bf16, CudaRuntime>(
                        &client,
                        cube_count,
                        cube_dim,
                        ArrayArg::from_raw_parts(a_fp8, m * k),
                        ArrayArg::from_raw_parts(self.packed.w_fp8.clone(), o * k),
                        ArrayArg::from_raw_parts(sa, m),
                        ArrayArg::from_raw_parts(self.packed.w_scales.clone(), o),
                        out.clone().into_array_arg(),
                        o,
                        k,
                        GEMM_WM_TILES,
                    );
                }
            }
            V4Fp8Mode::MxBlock32 => {
                let sa_blocks = m * (k / 32);
                let sb_blocks = o * (k / 32);
                let sa = client.empty(sa_blocks);
                launch_quant_mxfp8_raw(&client, x.into_array_arg(), a_fp8.clone(), sa.clone(), m, k);
                unsafe {
                    mxfp8_tiled_gemm_w45a2_kernel::launch_unchecked::<bf16, CudaRuntime>(
                        &client,
                        cube_count,
                        cube_dim,
                        ArrayArg::from_raw_parts(a_fp8, m * k),
                        ArrayArg::from_raw_parts(self.packed.w_fp8.clone(), o * k),
                        ArrayArg::from_raw_parts(sa, sa_blocks),
                        ArrayArg::from_raw_parts(self.packed.w_scales.clone(), sb_blocks),
                        out.clone().into_array_arg(),
                        o,
                        k,
                        GEMM_WM_TILES,
                    );
                }
            }
        }

        self.dispatch_count.fetch_add(1, Ordering::Relaxed);
        handles.register_float_tensor::<InnerCuda>(&self.out.id, out);
    }
}

fn validate_fp8_linear_launch(
    x: &Tensor<CudaBf16, 3>,
    packed: &V4Fp8PreparedMatrix,
) -> Option<(usize, usize, usize)> {
    if x.dtype() != DType::BF16 || x.device() != packed.device {
        return None;
    }
    let [b, n, k] = x.dims();
    if k != packed.k || !k.is_multiple_of(GEMM_BK) || !packed.o.is_multiple_of(GEMM_BN) {
        return None;
    }
    let m = b.checked_mul(n)?;
    if m == 0 || !m.is_multiple_of(GEMM_BM) {
        return None;
    }
    // Checked byte sizes for all allocations before crossing unchecked launch boundary.
    let _a_bytes = m.checked_mul(k)?;
    let _out_bytes = m
        .checked_mul(packed.o)?
        .checked_mul(core::mem::size_of::<bf16>())?;
    let quant_grid_x = match packed.mode {
        V4Fp8Mode::Rowwise => {
            let _sa_bytes = m.checked_mul(core::mem::size_of::<f32>())?;
            u32::try_from(m.div_ceil(4)).ok()?
        }
        V4Fp8Mode::MxBlock32 => {
            let n_blocks = m.checked_mul(k / 32)?;
            u32::try_from(n_blocks.div_ceil(16)).ok()?
        }
    };
    let gemm_grid_x = u32::try_from(packed.o / GEMM_BN).ok()?;
    let gemm_grid_y = u32::try_from(m / GEMM_BM).ok()?;
    if quant_grid_x > packed.max_grid_x
        || gemm_grid_x > packed.max_grid_x
        || gemm_grid_y > packed.max_grid_y
    {
        return None;
    }
    Some((b, n, m))
}

#[inline]
pub(crate) fn try_fp8_linear_3d<B: Backend>(
    x: Tensor<B, 3>,
    packed: &Arc<V4Fp8PreparedMatrix>,
    dispatch_count: &Arc<AtomicU64>,
) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
    if TypeId::of::<B>() != TypeId::of::<CudaBf16>() {
        return Err(x);
    }
    let x_c: Tensor<CudaBf16, 3> = try_cast(x).ok().unwrap();
    let Some((b, n, m)) = validate_fp8_linear_launch(&x_c, packed) else {
        return Err(try_cast(x_c).ok().unwrap());
    };

    let x_ft: FusionTensor<CudaRt> = x_c.into_primitive().tensor();
    let client = x_ft.client.clone();
    let mut streams = OperationStreams::default();
    streams.tensor(&x_ft);
    let x_ir = x_ft.into_ir();
    let out_ir = TensorIr::uninit(
        client.create_empty_handle(),
        Shape::new([b, n, packed.o]),
        DType::BF16,
    );

    let ir = OperationIr::Custom(CustomOpIr::new(
        "v4_fp8_linear_fwd_w45a",
        core::slice::from_ref(&x_ir),
        core::slice::from_ref(&out_ir),
    ));
    let op = Fp8LinearFwdOp {
        x: x_ir,
        out: out_ir,
        packed: packed.clone(),
        dispatch_count: dispatch_count.clone(),
        m,
    };
    let out_ft = client.register(streams, ir, op).pop().unwrap();
    let out_t = Tensor::<CudaBf16, 3>::from_primitive(TensorPrimitive::Float(out_ft));
    Ok(try_cast(out_t).ok().unwrap())
}

// ---------------------------------------------------------------------------
// Hidden Benchmark & Hardware Verification Hooks (used by tests/v4_fp8_cuda.rs)
// ---------------------------------------------------------------------------

#[doc(hidden)]
pub mod _bench_hooks {
    use super::*;
    use crate::v4_burn::linear_forward_3d_impl;

    /// Returns the queried CUDA `(major, minor)` compute capability for `device`.
    pub fn compute_capability(device: &CudaDevice) -> Option<(i32, i32)> {
        query_cuda_compute_capability(device)
    }

    /// Returns whether exact `sm_120` + CubeCL MMA capability guard passes for `mode`.
    pub fn supports_mode(device: &CudaDevice, mode: V4Fp8Mode) -> bool {
        check_sm120_fp8_caps(device, mode).is_some()
    }

    /// Runs the production GPU row-wise quantizer on a host `BF16` slice `[rows, k]`
    /// and returns `(e4m3_bytes, f32_scales)`.
    pub fn gpu_quant_rowwise(
        device: &CudaDevice,
        src_bf16: &[bf16],
        rows: usize,
        k: usize,
    ) -> (Vec<u8>, Vec<f32>) {
        assert_eq!(src_bf16.len(), rows * k);
        assert_eq!(k % 4, 0);
        let client = CudaRuntime::client(device);
        let src_h = client.create_from_slice(bf16::as_bytes(src_bf16));
        let dst_h = client.empty(rows * k);
        let scales_h = client.empty(rows * core::mem::size_of::<f32>());
        launch_quant_rowwise_raw(
            &client,
            unsafe { ArrayArg::from_raw_parts(src_h, rows * k) },
            dst_h.clone(),
            scales_h.clone(),
            rows,
            k,
        );
        cubecl::future::block_on(client.sync()).expect("sync");
        let q_bytes = client.read_one_unchecked(dst_h);
        let s_bytes = client.read_one_unchecked(scales_h);
        (q_bytes.to_vec(), f32::from_bytes(&s_bytes).to_vec())
    }

    /// Runs the production GPU MXFP8 block-32 quantizer on a host `BF16` slice `[rows, k]`
    /// and returns `(e4m3_bytes, ue8m0_bytes)`.
    pub fn gpu_quant_mxfp8(
        device: &CudaDevice,
        src_bf16: &[bf16],
        rows: usize,
        k: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        assert_eq!(src_bf16.len(), rows * k);
        assert_eq!(k % 32, 0);
        let client = CudaRuntime::client(device);
        let src_h = client.create_from_slice(bf16::as_bytes(src_bf16));
        let dst_h = client.empty(rows * k);
        let scales_h = client.empty(rows * (k / 32));
        launch_quant_mxfp8_raw(
            &client,
            unsafe { ArrayArg::from_raw_parts(src_h, rows * k) },
            dst_h.clone(),
            scales_h.clone(),
            rows,
            k,
        );
        cubecl::future::block_on(client.sync()).expect("sync");
        let q_bytes = client.read_one_unchecked(dst_h);
        let s_bytes = client.read_one_unchecked(scales_h);
        (q_bytes.to_vec(), s_bytes.to_vec())
    }

    /// Production `linear_forward_3d_impl` (including `choose_linear_groups`) on `Cuda<bf16, i32>`.
    pub fn prod_bf16_linear_3d(lin: &Linear<CudaBf16>, x: Tensor<CudaBf16, 3>) -> Tensor<CudaBf16, 3> {
        linear_forward_3d_impl(lin, x, false, false, false)
    }

    /// Isolated packed single-linear handle for 4-projection A/B benchmarking and parity checks.
    pub struct IsolatedFp8Linear {
        packed: Arc<V4Fp8PreparedMatrix>,
        counter: Arc<AtomicU64>,
    }

    impl IsolatedFp8Linear {
        pub fn prepare(lin: &Linear<CudaBf16>, mode: V4Fp8Mode) -> Option<Self> {
            let device = lin.weight.val().device();
            let caps = check_sm120_fp8_caps(&device, mode)?;
            let pending = enqueue_pack_linear(lin, mode, caps)?;
            let _ = pending.done.clone().into_data();
            let client = CudaRuntime::client(&device);
            cubecl::future::block_on(client.sync()).ok()?;
            let packed = finalize_packed_matrix(pending, mode, &device, caps, &client)?;
            Some(Self {
                packed,
                counter: Arc::new(AtomicU64::new(0)),
            })
        }

        #[allow(clippy::result_large_err)]
        pub fn forward(&self, x: Tensor<CudaBf16, 3>) -> Result<Tensor<CudaBf16, 3>, Tensor<CudaBf16, 3>> {
            try_fp8_linear_3d(x, &self.packed, &self.counter)
        }

        pub fn dispatch_count(&self) -> u64 {
            self.counter.load(Ordering::Relaxed)
        }
    }

    /// Prepares a `V4Fp8PreparedInfer` with an explicit per-projection enable mask (for A/B ablation).
    pub fn prepare_with_proj_mask(
        model: &V4Model<CudaBf16>,
        mode: V4Fp8Mode,
        qkv: bool,
        o_proj: bool,
        gate_up: bool,
        down: bool,
    ) -> V4Fp8PreparedInfer {
        prepare_fp8_inference_with_mask(
            model,
            mode,
            V4Fp8ProjMask {
                qkv,
                o_proj,
                gate_up,
                down,
            },
        )
    }

    /// Returns the total number of GPU-resident packed FP8 matrices owned by `prep` (`0` on fallback).
    pub fn packed_matrix_count(prep: &V4Fp8PreparedInfer) -> usize {
        prep.trunk.as_ref().map_or(0, |trunk| {
            trunk
                .layers
                .iter()
                .map(|l| {
                    usize::from(l.qkv.is_some())
                        + usize::from(l.o_proj.is_some())
                        + usize::from(l.gate_up.is_some())
                        + usize::from(l.down.is_some())
                })
                .sum()
        })
    }

    /// Returns `(bytes_in_use, bytes_reserved)` from CubeCL's CUDA allocator for `device`.
    pub fn cuda_memory_usage(device: &CudaDevice) -> (u64, u64) {
        let client = CudaRuntime::client(device);
        let usage = client.memory_usage().expect("cuda memory_usage");
        (usage.bytes_in_use, usage.bytes_reserved)
    }
}
