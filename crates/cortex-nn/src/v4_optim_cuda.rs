//! Wave 27B / Wave 34A: Fused CubeCL `#[cube]` Optimizer (`Per-Param GradNorm Clip + AdamW +
//! Optional EMA`) generic over `R: CubeRuntime` (`CudaRuntime` under `gpu-cuda` and `WgpuRuntime`
//! Vulkan SPIR-V / WGSL under `gpu-wgpu`), with generic Burn fallback for `NdArray` / other
//! backends.
//!
//! Dispatched via zero-overhead `TypeId::of::<B::InnerBackend>()` for `Cuda` and `Wgpu`
//! (`Wgpu<f32, i32, u32>` and `Vulkan<f32, i32>` = `Wgpu<f32, i32, u8>`), submitting asynchronous
//! `burn-fusion` `OperationIr::Custom` ops with zero host-syncs per step (including device-side
//! gradient clipping scale computation). All block/partial reductions use portable shared-memory
//! binary trees with zero `plane_sum` intrinsics so results are exact on AMD Wave64, NVIDIA/AMD/
//! Apple Wave32, and Intel Xe16.

use std::collections::HashMap;

use burn_core::module::{AutodiffModule, Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn_core::tensor::backend::{AutodiffBackend, Backend};
use burn_core::tensor::{Tensor, TensorData, Transaction};

use crate::v4_burn::V4Model;
use crate::v4_cpu::CpuV4Net;

#[cfg(feature = "gpu-cubecl")]
use core::any::{Any, TypeId};

#[cfg(feature = "gpu-cubecl")]
use burn_core::tensor::TensorPrimitive;
#[cfg(feature = "gpu-cubecl")]
use burn_cubecl::fusion::FusionCubeRuntime;
#[cfg(feature = "gpu-cubecl")]
use burn_cubecl::kernel::into_contiguous;
#[cfg(feature = "gpu-cubecl")]
use burn_cubecl::ops::numeric::empty_device_contiguous_dtype;
#[cfg(feature = "gpu-cubecl")]
use burn_cubecl::{BoolElement, CubeBackend, CubeRuntime, IntElement};
#[cfg(feature = "gpu-cuda")]
use burn_cuda::Cuda;
#[cfg(feature = "gpu-cubecl")]
use burn_fusion::{Fusion, FusionTensor};
#[cfg(feature = "gpu-cubecl")]
use burn_fusion::stream::{Operation, OperationStreams};
#[cfg(feature = "gpu-cubecl")]
use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};
#[cfg(feature = "gpu-cubecl")]
use burn_tensor::{DType, Shape};
#[cfg(feature = "gpu-wgpu")]
use burn_wgpu::{Wgpu, WgpuRuntime};
#[cfg(feature = "gpu-cuda")]
use cubecl::cuda::CudaRuntime;
#[cfg(feature = "gpu-cubecl")]
use cubecl::prelude::*;
#[cfg(all(test, feature = "gpu-cubecl"))]
use std::sync::atomic::{AtomicU32, Ordering};
#[cfg(all(test, feature = "gpu-cuda"))]
use std::sync::atomic::AtomicUsize;

/// Numerical floor inside `sqrt(grad_norm_sq + CLIP_NORM_SQ_EPS)` for device-side L2 clipping.
/// Prevents division by zero / NaN on all-zero gradients while staying identical to exact L2 norm
/// (`< 1e-9` relative difference for any norm `>= 1e-3`).
const CLIP_NORM_SQ_EPS: f32 = 1e-12;

/// Minimum agreement fraction floor for Cautious AdamW (`C-AdamW`, arXiv:2411.16085) renormalization
/// `1.0 / agree_frac.max(CAUTIOUS_AGREE_FLOOR)`. Prevents `NaN`/`Inf` when all lanes disagree or
/// gradients are identically zero.
pub const CAUTIOUS_AGREE_FLOOR: f32 = 1e-3;

/// Threshold (in scalar elements) below which per-param L2 clipping + AdamW + EMA executes in a
/// single 256-thread workgroup (`1` kernel launch, `0` intermediate buffers, L1-resident gradient
/// reuse).
#[cfg(feature = "gpu-cubecl")]
const SMALL_SINGLE_CTA_MAX_ELEMS: usize = 4096;

/// Default CUDA grouped small-tensor arity (`G` tensors per launch, 1 CTA of 256 threads per
/// tensor). Tuned & verified via Wave 36B RTX 5070 Ti A/B benchmarks.
#[cfg(feature = "gpu-cuda")]
const DEFAULT_CUDA_GROUPED_SMALL_ARITY: usize = 8;

/// Default max scalar element count for CUDA grouped small-tensor launches.
#[cfg(feature = "gpu-cuda")]
const DEFAULT_CUDA_GROUPED_SMALL_MAX_ELEMS: usize = 65536;

#[cfg(all(test, feature = "gpu-cuda"))]
static WAVE36B_CUDA_GROUP_ARITY: AtomicUsize =
    AtomicUsize::new(DEFAULT_CUDA_GROUPED_SMALL_ARITY);

#[cfg(all(test, feature = "gpu-cuda"))]
static WAVE36B_CUDA_GROUP_MAX_ELEMS: AtomicUsize =
    AtomicUsize::new(DEFAULT_CUDA_GROUPED_SMALL_MAX_ELEMS);

/// Test-only override for `client.properties().hardware.max_bindings` (`0` = use real hardware).
#[cfg(all(test, feature = "gpu-cubecl"))]
static WAVE36B_MAX_BINDINGS_OVERRIDE: AtomicU32 = AtomicU32::new(0);

#[cfg(all(test, feature = "gpu-cuda"))]
#[inline]
pub(crate) fn set_wave36b_adamw_group_size(group_size: usize) {
    WAVE36B_CUDA_GROUP_ARITY.store(group_size, Ordering::Relaxed);
}

#[cfg(all(test, feature = "gpu-cuda"))]
#[inline]
pub(crate) fn set_wave36b_adamw_max_elems(max_elems: usize) {
    WAVE36B_CUDA_GROUP_MAX_ELEMS.store(max_elems, Ordering::Relaxed);
}

#[cfg(all(test, feature = "gpu-cubecl"))]
#[allow(dead_code)]
#[inline]
pub(crate) fn set_wave36b_max_bindings_override(max_bindings: u32) {
    WAVE36B_MAX_BINDINGS_OVERRIDE.store(max_bindings, Ordering::Relaxed);
}

#[cfg(feature = "gpu-cuda")]
#[inline]
fn cuda_grouped_small_arity() -> usize {
    #[cfg(test)]
    {
        WAVE36B_CUDA_GROUP_ARITY.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        DEFAULT_CUDA_GROUPED_SMALL_ARITY
    }
}

#[cfg(feature = "gpu-cuda")]
#[inline]
fn cuda_grouped_small_max_elems() -> usize {
    #[cfg(test)]
    {
        WAVE36B_CUDA_GROUP_MAX_ELEMS.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        DEFAULT_CUDA_GROUPED_SMALL_MAX_ELEMS
    }
}

/// Max workgroups used in Stage-1 squared-norm reduction for large tensors (`<= 32` so Stage-2
/// finishes in a portable 32-element shared-memory tree at the top of the fused AdamW kernel with
/// no extra kernel launch).
#[cfg(feature = "gpu-cubecl")]
const MAX_NORM_PARTIAL_BLOCKS: usize = 32;

/// Configuration for [`V4FusedAdamW`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V4FusedAdamWConfig {
    /// Exponential decay rate for the first moment estimate (default `0.9`).
    pub beta1: f32,
    /// Exponential decay rate for the second moment estimate (default `0.999`).
    pub beta2: f32,
    /// Numerical stability epsilon added to `sqrt(v_hat)` (default `1e-8`).
    pub eps: f32,
    /// Decoupled AdamW weight decay coefficient (default `1e-4`).
    pub weight_decay: f32,
    /// Optional per-parameter L2 gradient norm clip threshold (default `Some(1.0)`).
    pub max_grad_norm: Option<f32>,
    /// Optional Polyak EMA decay fused into the optimizer pass (warmup-clamped identically to
    /// [`crate::V4GpuEma::update`]: `eff_decay = decay.min((1 + step) / (10 + step))`).
    pub ema_decay: Option<f32>,
    /// Enables Cautious AdamW (`C-AdamW`, arXiv:2411.16085): masks the momentum update `u` where
    /// `u * g > 0.0` and rescales active coordinates by `1.0 / agree_frac.max(CAUTIOUS_AGREE_FLOOR)`
    /// (default `false`).
    pub cautious: bool,
    /// Enables Cautious Weight Decay (`CWD`, arXiv:2510.12402): applies decoupled weight decay
    /// only where `u * param >= 0.0` (0 extra buffers, 0 extra reductions; default `false`).
    pub cautious_wd: bool,
}

impl Default for V4FusedAdamWConfig {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-4,
            max_grad_norm: Some(1.0),
            ema_decay: None,
            cautious: false,
            cautious_wd: false,
        }
    }
}

impl V4FusedAdamWConfig {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn with_beta1(mut self, beta1: f32) -> Self {
        self.beta1 = beta1;
        self
    }

    #[inline]
    pub fn with_beta2(mut self, beta2: f32) -> Self {
        self.beta2 = beta2;
        self
    }

    #[inline]
    pub fn with_eps(mut self, eps: f32) -> Self {
        self.eps = eps;
        self
    }

    #[inline]
    pub fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    #[inline]
    pub fn with_max_grad_norm(mut self, max_grad_norm: Option<f32>) -> Self {
        self.max_grad_norm = max_grad_norm;
        self
    }

    #[inline]
    pub fn with_ema_decay(mut self, ema_decay: Option<f32>) -> Self {
        self.ema_decay = ema_decay;
        self
    }

    #[inline]
    pub fn with_cautious(mut self, cautious: bool) -> Self {
        self.cautious = cautious;
        self
    }

    #[inline]
    pub fn with_cautious_wd(mut self, cautious_wd: bool) -> Self {
        self.cautious_wd = cautious_wd;
        self
    }

    #[inline]
    pub fn init<B: AutodiffBackend>(&self) -> V4FusedAdamW<B> {
        V4FusedAdamW::new(*self)
    }
}

/// Host-side snapshot of a single parameter's optimizer state (`step`, `m`, `v`, optional `ema`).
#[derive(Debug, Clone, PartialEq)]
pub struct FusedParamStateSnapshot {
    pub step: u64,
    pub dims: Vec<usize>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub ema: Option<Vec<f32>>,
}

/// Portable checkpoint of [`V4FusedAdamW`] state stored in deterministic `ModuleVisitor` float
/// parameter order so it can be restored onto a freshly initialized model with new [`ParamId`]s.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedAdamWCheckpoint {
    pub ema_steps: u64,
    pub params: Vec<Option<FusedParamStateSnapshot>>,
}

/// Abstraction over gradient containers so callers can pass external accumulators (e.g.
/// `burn_optim::GradientsParams`) into [`V4FusedAdamW::step_with`] without adding `burn-optim` as
/// a dependency of `cortex-nn`. For `loss.backward()` (`B::Gradients`), use [`V4FusedAdamW::step`].
pub trait GradProvider<B: AutodiffBackend> {
    fn take_grad<const D: usize>(
        &mut self,
        id: ParamId,
        tensor: &Tensor<B, D>,
    ) -> Option<Tensor<B::InnerBackend, D>>;
}

struct AutodiffGradsProvider<'a, B: AutodiffBackend>(&'a mut B::Gradients);

impl<B: AutodiffBackend> GradProvider<B> for AutodiffGradsProvider<'_, B> {
    #[inline]
    fn take_grad<const D: usize>(
        &mut self,
        _id: ParamId,
        tensor: &Tensor<B, D>,
    ) -> Option<Tensor<B::InnerBackend, D>> {
        tensor.grad_remove(self.0)
    }
}

#[derive(Debug, Clone)]
struct ParamMomentState<B: Backend> {
    step: u64,
    dims: Vec<usize>,
    /// Flat 1D first-moment buffer `[num_elements]` (allocated on first non-None gradient).
    m: Option<Tensor<B, 1>>,
    /// Flat 1D second-moment buffer `[num_elements]` (allocated on first non-None gradient).
    v: Option<Tensor<B, 1>>,
    /// Optional flat 1D Polyak EMA shadow buffer `[num_elements]`.
    ema: Option<Tensor<B, 1>>,
}

/// Precomputed per-parameter host scalars for one AdamW + optional EMA step.
#[derive(Debug, Clone, Copy)]
struct StepScalars {
    beta1: f32,
    one_minus_b1: f32,
    beta2: f32,
    one_minus_b2: f32,
    step_size: f32,
    inv_bc2: f32,
    eps: f32,
    wd_scale: f32,
    max_grad_norm: Option<f32>,
    ema_eff_decay: Option<f32>,
    cautious: bool,
    cautious_wd: bool,
}

impl StepScalars {
    #[inline]
    fn new(
        cfg: &V4FusedAdamWConfig,
        lr: f64,
        next_step: u64,
        ema_eff_decay: Option<f32>,
    ) -> Self {
        let t = next_step as f64;
        let bc1 = 1.0f64 - (cfg.beta1 as f64).powf(t);
        let bc2 = 1.0f64 - (cfg.beta2 as f64).powf(t);
        Self {
            beta1: cfg.beta1,
            one_minus_b1: 1.0f32 - cfg.beta1,
            beta2: cfg.beta2,
            one_minus_b2: 1.0f32 - cfg.beta2,
            step_size: (lr / bc1) as f32,
            inv_bc2: (1.0f64 / bc2) as f32,
            eps: cfg.eps,
            wd_scale: (1.0f64 - lr * (cfg.weight_decay as f64)) as f32,
            max_grad_norm: cfg.max_grad_norm,
            ema_eff_decay,
            cautious: cfg.cautious,
            cautious_wd: cfg.cautious_wd,
        }
    }
}

/// Fused Per-Param L2 GradNorm Clip + Decoupled AdamW + Optional Polyak EMA optimizer.
///
/// On `Autodiff<Cuda, _>` (`--features gpu-cuda`) and `Autodiff<Wgpu, _>` / `Autodiff<Vulkan, _>`
/// (`--features gpu-wgpu`), dispatches custom 128-bit `Vector<f32, 4>` CubeCL `#[cube]` kernels
/// via `burn-fusion` `OperationIr::Custom` with zero GPU->CPU syncs and portable Wave32/Wave64-safe
/// shared-memory reductions. On all other backends (`NdArray`, etc.), executes the exact same
/// mathematical update using generic Burn tensor operations.
#[derive(Debug, Clone)]
pub struct V4FusedAdamW<B: AutodiffBackend> {
    config: V4FusedAdamWConfig,
    states: HashMap<ParamId, ParamMomentState<B::InnerBackend>>,
    ema_steps: u64,
    use_cubecl_fused: bool,
}

impl<B: AutodiffBackend> V4FusedAdamW<B> {
    pub fn new(config: V4FusedAdamWConfig) -> Self {
        Self {
            config,
            states: HashMap::new(),
            ema_steps: 0,
            use_cubecl_fused: true,
        }
    }

    /// Enables or disables custom CubeCL fused optimizer kernels on this instance (defaults to
    /// `true`). Setting `false` forces the generic Burn fallback for parity checks and A/B benches.
    #[inline]
    pub fn with_cubecl_fused(mut self, enabled: bool) -> Self {
        self.use_cubecl_fused = enabled;
        self
    }

    /// Toggles custom CubeCL fused optimizer kernels at runtime (defaults to `true`).
    #[inline]
    pub fn set_cubecl_fused(&mut self, enabled: bool) {
        self.use_cubecl_fused = enabled;
    }

    /// Returns whether custom CubeCL fused optimizer kernels are enabled on this instance.
    #[inline]
    pub fn is_cubecl_fused(&self) -> bool {
        self.use_cubecl_fused
    }

    #[inline]
    pub fn config(&self) -> V4FusedAdamWConfig {
        self.config
    }

    #[inline]
    pub fn set_config(&mut self, config: V4FusedAdamWConfig) {
        self.config = config;
    }

    /// Returns the number of optimizer steps applied to parameter `id` (`0` if never updated).
    #[inline]
    pub fn param_step(&self, id: ParamId) -> u64 {
        self.states.get(&id).map_or(0, |s| s.step)
    }

    /// Returns the global EMA warmup step counter.
    #[inline]
    pub fn ema_steps(&self) -> u64 {
        self.ema_steps
    }

    /// Overrides the global EMA warmup step counter (e.g., on `--resume`).
    #[inline]
    pub fn set_ema_steps(&mut self, steps: u64) {
        self.ema_steps = steps;
    }

    /// Number of parameter entries currently tracked in optimizer state.
    #[inline]
    pub fn tracked_param_count(&self) -> usize {
        self.states.len()
    }

    /// Performs one optimizer step using `loss.backward()` gradients directly (zero `GradientsParams`
    /// conversion overhead).
    pub fn step<M: AutodiffModule<B>>(&mut self, lr: f64, model: M, mut grads: B::Gradients) -> M {
        let mut provider = AutodiffGradsProvider::<B>(&mut grads);
        self.step_with(lr, model, &mut provider)
    }

    /// Performs one optimizer step using any [`GradProvider`].
    ///
    /// Note on zero-host-sync non-finite grad guards: host-side `ema_steps` and per-param `step`
    /// counters advance without GPU->CPU sync even if a tensor's gradient contains `NaN`/`Inf`
    /// (or overflows `g*g`), while the device kernel skips mutating `p`, `m`, `v`, and `ema` so
    /// weights and EMA stay finite and uncorrupted.
    pub fn step_with<M: AutodiffModule<B>, G: GradProvider<B>>(
        &mut self,
        lr: f64,
        model: M,
        grads: &mut G,
    ) -> M {
        let ema_eff_decay = self.config.ema_decay.map(|decay| {
            self.ema_steps = self.ema_steps.saturating_add(1);
            decay.min((1.0 + self.ema_steps as f32) / (10.0 + self.ema_steps as f32))
        });

        #[cfg(feature = "gpu-cuda")]
        if self.use_cubecl_fused
            && TypeId::of::<B::InnerBackend>() == TypeId::of::<Cuda>()
            && cuda_grouped_small_arity() > 1
        {
            return self.step_with_cuda_grouped(lr, model, grads, ema_eff_decay);
        }

        let mut mapper = FusedStepMapper {
            config: self.config,
            lr,
            ema_eff_decay,
            use_cubecl_fused: self.use_cubecl_fused,
            states: &mut self.states,
            grads,
        };
        model.map(&mut mapper)
    }

    /// Wave 36B: CUDA grouped small-tensor multi-CTA launch (`1` CTA of 256 threads per param,
    /// `G` params per launch) using rank-erased `FusionTensor`s (zero `.reshape()` fusion ops)
    /// while preserving exact missing-grad EMA-only behavior, per-param clipping, independent
    /// `bc1`/`bc2` step counts, P0 non-finite/overflow guards, and `max_bindings` fallback safety.
    #[cfg(feature = "gpu-cuda")]
    fn step_with_cuda_grouped<M: AutodiffModule<B>, G: GradProvider<B>>(
        &mut self,
        lr: f64,
        model: M,
        grads: &mut G,
        ema_eff_decay: Option<f32>,
    ) -> M {
        struct CollectedParam {
            slot_idx: usize,
            id: ParamId,
            p_f: FusionTensor<FusionCubeRuntime<CudaRuntime>>,
            g_f: FusionTensor<FusionCubeRuntime<CudaRuntime>>,
            dims: Vec<usize>,
        }

        struct CollectGradsVisitor<'a, B: AutodiffBackend, G: GradProvider<B>> {
            grads: &'a mut G,
            total_params: usize,
            collected: Vec<CollectedParam>,
            _backend: core::marker::PhantomData<B>,
        }

        impl<B: AutodiffBackend, G: GradProvider<B>> ModuleVisitor<B>
            for CollectGradsVisitor<'_, B, G>
        {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
                let slot_idx = self.total_params;
                self.total_params += 1;
                let tensor = param.val();
                if let Some(grad) = self.grads.take_grad(param.id, &tensor) {
                    let inner_p = tensor.inner();
                    assert_eq!(
                        grad.dims(),
                        inner_p.dims(),
                        "V4FusedAdamW: gradient shape {:?} != parameter shape {:?} for param {:?}",
                        grad.dims(),
                        inner_p.dims(),
                        param.id
                    );
                    assert_eq!(
                        grad.device(),
                        inner_p.device(),
                        "V4FusedAdamW: gradient device {:?} != parameter device {:?} for param {:?}",
                        grad.device(),
                        inner_p.device(),
                        param.id
                    );
                    let p_c: Tensor<Cuda, D> = cubecl_impl::cast_exact(inner_p);
                    let g_c: Tensor<Cuda, D> = cubecl_impl::cast_exact(grad);
                    let dims = p_c.dims().to_vec();
                    let p_f = p_c.into_primitive().tensor();
                    let g_f = g_c.into_primitive().tensor();
                    self.collected.push(CollectedParam {
                        slot_idx,
                        id: param.id,
                        p_f,
                        g_f,
                        dims,
                    });
                }
            }
        }

        let mut collector = CollectGradsVisitor {
            grads,
            total_params: 0,
            collected: Vec::with_capacity(self.states.len().max(16)),
            _backend: core::marker::PhantomData::<B>,
        };
        model.visit(&mut collector);

        let group_arity = cuda_grouped_small_arity();
        let max_grouped_elems = cuda_grouped_small_max_elems();
        let has_ema = ema_eff_decay.is_some();

        // Direct traversal-order table (zero HashMap alloc/hashing for updated params).
        enum SlotAction {
            Updated(ParamId, FusionTensor<FusionCubeRuntime<CudaRuntime>>),
            BurnFallback(ParamId, FusionTensor<FusionCubeRuntime<CudaRuntime>>),
        }
        let mut slot_actions: Vec<Option<SlotAction>> =
            (0..collector.total_params).map(|_| None).collect();

        // Buckets keyed by `(device, vec_size, init_mv)` — at most 6 tiny entries per device.
        let mut buckets: Vec<(
            burn_cuda::CudaDevice,
            VectorSize,
            bool,
            Vec<cubecl_impl::GroupedParamEntry>,
        )> = Vec::new();

        for entry in collector.collected {
            let len: usize = entry.dims.iter().product();
            let prev_state = self.states.remove(&entry.id);
            let prev_step = prev_state.as_ref().map_or(0, |s| s.step);
            let next_step = prev_step.saturating_add(1);
            let (m_in, v_in, ema_in) = match prev_state {
                Some(s) => (s.m, s.v, s.ema),
                None => (None, None, None),
            };
            let scalars = StepScalars::new(&self.config, lr, next_step, ema_eff_decay);

            let p_device = entry.p_f.client.device();
            let can_group = len > 0
                && len <= max_grouped_elems
                && entry.p_f.shape == entry.g_f.shape
                && entry.g_f.client.device() == p_device
                && entry.p_f.dtype == DType::F32
                && entry.g_f.dtype == DType::F32
                && m_in.as_ref().is_none_or(|t| {
                    t.dtype() == DType::F32
                        && t.dims() == [len]
                        && cubecl_impl::inner_tensor_on_cuda_device(t, p_device)
                })
                && v_in.as_ref().is_none_or(|t| {
                    t.dtype() == DType::F32
                        && t.dims() == [len]
                        && cubecl_impl::inner_tensor_on_cuda_device(t, p_device)
                })
                && ema_in.as_ref().is_none_or(|t| {
                    t.dtype() == DType::F32
                        && t.dims() == [len]
                        && cubecl_impl::inner_tensor_on_cuda_device(t, p_device)
                });

            if can_group {
                let device = entry.p_f.client.device().clone();
                let vec_size = cubecl_impl::pick_vec_size_pub(len);
                let init_mv = m_in.is_none() || v_in.is_none();
                let m_f = m_in.map(|t| {
                    let tc: Tensor<Cuda, 1> = cubecl_impl::cast_exact(t);
                    tc.into_primitive().tensor()
                });
                let v_f = v_in.map(|t| {
                    let tc: Tensor<Cuda, 1> = cubecl_impl::cast_exact(t);
                    tc.into_primitive().tensor()
                });
                let ema_f = ema_in.map(|t| {
                    let tc: Tensor<Cuda, 1> = cubecl_impl::cast_exact(t);
                    tc.into_primitive().tensor()
                });

                let item = cubecl_impl::GroupedParamEntry {
                    slot_idx: entry.slot_idx,
                    id: entry.id,
                    dims: entry.dims,
                    next_step,
                    p_f: entry.p_f,
                    g_f: entry.g_f,
                    m_f,
                    v_f,
                    ema_f,
                    scalars,
                };
                if let Some(bucket) = buckets
                    .iter_mut()
                    .find(|(d, vs, imv, _)| *d == device && *vs == vec_size && *imv == init_mv)
                {
                    bucket.3.push(item);
                } else {
                    buckets.push((device, vec_size, init_mv, vec![item]));
                }
            } else {
                match cubecl_impl::try_step_single_cuda_fusion(
                    entry.p_f,
                    entry.g_f,
                    m_in,
                    v_in,
                    ema_in,
                    scalars,
                ) {
                    Ok((p_out_f, m_out, v_out, ema_out)) => {
                        self.states.insert(
                            entry.id,
                            ParamMomentState {
                                step: next_step,
                                dims: entry.dims,
                                m: Some(m_out),
                                v: Some(v_out),
                                ema: ema_out,
                            },
                        );
                        slot_actions[entry.slot_idx] = Some(SlotAction::Updated(entry.id, p_out_f));
                    }
                    Err((g_f, m_in, v_in, ema_in)) => {
                        // Restore pre-step state so ApplyGroupedMapper executes rank-D Burn fallback.
                        if prev_step > 0 || m_in.is_some() || v_in.is_some() || ema_in.is_some() {
                            self.states.insert(
                                entry.id,
                                ParamMomentState {
                                    step: prev_step,
                                    dims: entry.dims,
                                    m: m_in,
                                    v: v_in,
                                    ema: ema_in,
                                },
                            );
                        }
                        slot_actions[entry.slot_idx] = Some(SlotAction::BurnFallback(entry.id, g_f));
                    }
                }
            }
        }

        let per_slot_bindings = if has_ema { 9u32 } else { 7u32 };
        for (device, vec_size, init_mv, items) in buckets {
            let max_bindings = cubecl_impl::effective_max_bindings::<CudaRuntime>(&device);
            let max_group_by_bindings = (max_bindings / per_slot_bindings) as usize;
            let eff_group = group_arity.min(max_group_by_bindings);

            let mut iter = items.into_iter();
            while iter.len() > 0 {
                let rem = iter.len();
                if eff_group >= 2 && rem >= 2 {
                    let take = rem.min(eff_group);
                    let mut chunk = Vec::with_capacity(take);
                    for _ in 0..take {
                        chunk.push(iter.next().unwrap());
                    }
                    let results = cubecl_impl::step_grouped_cuda(chunk, vec_size, init_mv);
                    for res in results {
                        self.states.insert(
                            res.id,
                            ParamMomentState {
                                step: res.next_step,
                                dims: res.dims,
                                m: Some(cubecl_impl::cast_exact(res.m_out)),
                                v: Some(cubecl_impl::cast_exact(res.v_out)),
                                ema: res.ema_out.map(cubecl_impl::cast_exact),
                            },
                        );
                        slot_actions[res.slot_idx] = Some(SlotAction::Updated(res.id, res.p_out_f));
                    }
                } else {
                    let item = iter.next().unwrap();
                    let m_in: Option<Tensor<B::InnerBackend, 1>> = item.m_f.map(|f| {
                        cubecl_impl::cast_exact(Tensor::<Cuda, 1>::from_primitive(
                            TensorPrimitive::Float(f),
                        ))
                    });
                    let v_in: Option<Tensor<B::InnerBackend, 1>> = item.v_f.map(|f| {
                        cubecl_impl::cast_exact(Tensor::<Cuda, 1>::from_primitive(
                            TensorPrimitive::Float(f),
                        ))
                    });
                    let ema_in: Option<Tensor<B::InnerBackend, 1>> = item.ema_f.map(|f| {
                        cubecl_impl::cast_exact(Tensor::<Cuda, 1>::from_primitive(
                            TensorPrimitive::Float(f),
                        ))
                    });
                    let prev_step = item.next_step - 1;
                    match cubecl_impl::try_step_single_cuda_fusion(
                        item.p_f,
                        item.g_f,
                        m_in,
                        v_in,
                        ema_in,
                        item.scalars,
                    ) {
                        Ok((p_out_f, m_out, v_out, ema_out)) => {
                            self.states.insert(
                                item.id,
                                ParamMomentState {
                                    step: item.next_step,
                                    dims: item.dims,
                                    m: Some(m_out),
                                    v: Some(v_out),
                                    ema: ema_out,
                                },
                            );
                            slot_actions[item.slot_idx] =
                                Some(SlotAction::Updated(item.id, p_out_f));
                        }
                        Err((g_f, m_in, v_in, ema_in)) => {
                            if prev_step > 0 || m_in.is_some() || v_in.is_some() || ema_in.is_some()
                            {
                                self.states.insert(
                                    item.id,
                                    ParamMomentState {
                                        step: prev_step,
                                        dims: item.dims,
                                        m: m_in,
                                        v: v_in,
                                        ema: ema_in,
                                    },
                                );
                            }
                            slot_actions[item.slot_idx] =
                                Some(SlotAction::BurnFallback(item.id, g_f));
                        }
                    }
                }
            }
        }

        struct ApplyGroupedMapper<'a, B: AutodiffBackend> {
            config: V4FusedAdamWConfig,
            lr: f64,
            ema_eff_decay: Option<f32>,
            use_cubecl_fused: bool,
            states: &'a mut HashMap<ParamId, ParamMomentState<B::InnerBackend>>,
            slot_actions: &'a mut [Option<SlotAction>],
            cursor: usize,
        }

        impl<B: AutodiffBackend> ModuleMapper<B> for ApplyGroupedMapper<'_, B> {
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<B, D>>,
            ) -> Param<Tensor<B, D>> {
                let slot_idx = self.cursor;
                self.cursor += 1;
                let (id, tensor, mapper) = param.consume();
                let updated = match self.slot_actions[slot_idx].take() {
                    Some(SlotAction::Updated(rec_id, p_out_f)) => {
                        debug_assert_eq!(rec_id, id);
                        let is_require_grad = tensor.is_require_grad();
                        let p_out_c =
                            Tensor::<Cuda, D>::from_primitive(TensorPrimitive::Float(p_out_f));
                        let mut out_t = Tensor::<B, D>::from_inner(cubecl_impl::cast_exact(p_out_c));
                        if is_require_grad {
                            out_t = out_t.require_grad();
                        }
                        out_t
                    }
                    Some(SlotAction::BurnFallback(rec_id, g_f)) => {
                        debug_assert_eq!(rec_id, id);
                        let is_require_grad = tensor.is_require_grad();
                        let inner_p = tensor.inner();
                        let dims = inner_p.dims().to_vec();
                        let g_c = Tensor::<Cuda, D>::from_primitive(TensorPrimitive::Float(g_f));
                        let grad: Tensor<B::InnerBackend, D> = cubecl_impl::cast_exact(g_c);
                        let prev_state = self.states.remove(&id);
                        let prev_step = prev_state.as_ref().map_or(0, |s| s.step);
                        let next_step = prev_step.saturating_add(1);
                        let (m_in, v_in, ema_in) = match prev_state {
                            Some(s) => (s.m, s.v, s.ema),
                            None => (None, None, None),
                        };
                        let scalars = StepScalars::new(
                            &self.config,
                            self.lr,
                            next_step,
                            self.ema_eff_decay,
                        );
                        let (p_out, m_out, v_out, ema_out) =
                            burn_fallback_step_param(inner_p, grad, m_in, v_in, ema_in, scalars);
                        self.states.insert(
                            id,
                            ParamMomentState {
                                step: next_step,
                                dims,
                                m: Some(m_out),
                                v: Some(v_out),
                                ema: ema_out,
                            },
                        );
                        let mut out_t = Tensor::<B, D>::from_inner(p_out);
                        if is_require_grad {
                            out_t = out_t.require_grad();
                        }
                        out_t
                    }
                    None => {
                        // Missing gradient: preserve `p`, `m`, `v`, `step`; still blend EMA toward `p`.
                        if let Some(eff_decay) = self.ema_eff_decay {
                            let inner_p = tensor.clone().inner();
                            let dims = inner_p.dims().to_vec();
                            let len: usize = dims.iter().product();
                            if let Some(state) = self.states.get_mut(&id) {
                                if let Some(ema_prev) = state.ema.take() {
                                    state.ema = Some(dispatch_ema_only::<B::InnerBackend, D>(
                                        ema_prev,
                                        inner_p,
                                        eff_decay,
                                        self.use_cubecl_fused,
                                    ));
                                } else {
                                    state.ema = Some(inner_p.reshape([len]));
                                }
                            } else {
                                self.states.insert(
                                    id,
                                    ParamMomentState {
                                        step: 0,
                                        dims,
                                        m: None,
                                        v: None,
                                        ema: Some(inner_p.reshape([len])),
                                    },
                                );
                            }
                        }
                        tensor
                    }
                };
                Param::from_mapped_value(id, updated, mapper)
            }
        }

        let mut apply_mapper = ApplyGroupedMapper {
            config: self.config,
            lr,
            ema_eff_decay,
            use_cubecl_fused: self.use_cubecl_fused,
            states: &mut self.states,
            slot_actions: &mut slot_actions,
            cursor: 0,
        };
        let mapped = model.map(&mut apply_mapper);
        debug_assert_eq!(apply_mapper.cursor, slot_actions.len());
        mapped
    }

    /// Hard-copies `model`'s current weights into the internal EMA shadow buffers while preserving
    /// `m`, `v`, per-param `step`, and `ema_steps`.
    pub fn sync_ema_from<M: AutodiffModule<B>>(&mut self, model: &M) {
        struct SyncEmaVisitor<'a, B: AutodiffBackend> {
            states: &'a mut HashMap<ParamId, ParamMomentState<B::InnerBackend>>,
        }
        impl<B: AutodiffBackend> ModuleVisitor<B> for SyncEmaVisitor<'_, B> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
                let inner = param.val().inner();
                let dims = inner.dims().to_vec();
                let len: usize = dims.iter().product();
                let flat = inner.reshape([len]);
                self.states
                    .entry(param.id)
                    .and_modify(|s| {
                        s.dims.clone_from(&dims);
                        s.ema = Some(flat.clone());
                    })
                    .or_insert(ParamMomentState {
                        step: 0,
                        dims,
                        m: None,
                        v: None,
                        ema: Some(flat),
                    });
            }
        }
        let mut visitor = SyncEmaVisitor::<B> {
            states: &mut self.states,
        };
        model.visit(&mut visitor);
    }

    /// Copies stored EMA tensors into `target` (preserving [`ParamId`]s and shapes). Parameters
    /// without an EMA buffer yet are kept unchanged.
    pub fn update_ema_into<M: Module<B::InnerBackend>>(&self, target: M) -> M {
        struct CopyEmaMapper<'a, Inner: Backend> {
            states: &'a HashMap<ParamId, ParamMomentState<Inner>>,
        }
        impl<Inner: Backend> ModuleMapper<Inner> for CopyEmaMapper<'_, Inner> {
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<Inner, D>>,
            ) -> Param<Tensor<Inner, D>> {
                let (id, tensor, mapper) = param.consume();
                let next = if let Some(ema_flat) = self.states.get(&id).and_then(|s| s.ema.as_ref())
                {
                    let dims = tensor.dims();
                    ema_flat.clone().reshape(dims)
                } else {
                    tensor
                };
                Param::from_mapped_value(id, next, mapper)
            }
        }
        let mut mapper = CopyEmaMapper {
            states: &self.states,
        };
        target.map(&mut mapper)
    }

    /// Builds an inner-backend [`V4Model`] populated with the current EMA weights (falling back to
    /// `model`'s online weights for any parameter not yet initialized in EMA).
    pub fn ema_v4_model(&self, model: &V4Model<B>) -> V4Model<B::InnerBackend> {
        self.update_ema_into(model.valid())
    }

    /// Extracts canonical `V4WeightLayout` EMA weights using a single batched `Transaction`.
    pub fn ema_weights_flat(&self, model: &V4Model<B>) -> Vec<f32> {
        let mut out = Vec::with_capacity(model.config.param_count());
        self.ema_weights_flat_into(model, &mut out);
        out
    }

    /// Extracts canonical `V4WeightLayout` EMA weights into a reusable buffer using a single
    /// batched `Transaction`.
    pub fn ema_weights_flat_into(&self, model: &V4Model<B>, out: &mut Vec<f32>) {
        let ema_model = self.ema_v4_model(model);
        ema_model.flatten_weights_into(out);
    }

    /// Exports the current EMA weights directly into a SIMD [`CpuV4Net`].
    pub fn to_cpu_v4_ema(&self, model: &V4Model<B>) -> CpuV4Net {
        self.ema_v4_model(model).to_cpu_v4()
    }

    /// Inspects a single parameter's `(step, dims, m, v, ema)` state on the host.
    pub fn state_snapshot(&self, id: ParamId) -> Option<FusedParamStateSnapshot> {
        let s = self.states.get(&id)?;
        let mut tx = Transaction::<B::InnerBackend>::default();
        let has_mv = s.m.is_some() && s.v.is_some();
        let has_ema = s.ema.is_some();
        if let (Some(m), Some(v)) = (s.m.as_ref(), s.v.as_ref()) {
            tx = tx.register(m.clone()).register(v.clone());
        }
        if let Some(ema) = s.ema.as_ref() {
            tx = tx.register(ema.clone());
        }
        let mut datas = tx.execute().into_iter();
        let (m, v) = if has_mv {
            let md = datas
                .next()
                .unwrap()
                .convert::<f32>()
                .to_vec::<f32>()
                .expect("f32 m");
            let vd = datas
                .next()
                .unwrap()
                .convert::<f32>()
                .to_vec::<f32>()
                .expect("f32 v");
            (md, vd)
        } else {
            (Vec::new(), Vec::new())
        };
        let ema = if has_ema {
            Some(
                datas
                    .next()
                    .unwrap()
                    .convert::<f32>()
                    .to_vec::<f32>()
                    .expect("f32 ema"),
            )
        } else {
            None
        };
        Some(FusedParamStateSnapshot {
            step: s.step,
            dims: s.dims.clone(),
            m,
            v,
            ema,
        })
    }

    /// Exports all optimizer state for `model` in deterministic module traversal order using a
    /// single batched `Transaction`.
    pub fn export_checkpoint<M: AutodiffModule<B>>(&self, model: &M) -> FusedAdamWCheckpoint {
        struct CollectIds {
            ids: Vec<(ParamId, Vec<usize>)>,
        }
        impl<B: AutodiffBackend> ModuleVisitor<B> for CollectIds {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
                self.ids.push((param.id, param.val().dims().to_vec()));
            }
        }
        let mut collector = CollectIds { ids: Vec::new() };
        model.visit(&mut collector);

        let mut tx = Transaction::<B::InnerBackend>::default();
        let mut meta: Vec<(bool, u64, Vec<usize>, bool, bool)> =
            Vec::with_capacity(collector.ids.len());
        for (id, dims) in collector.ids {
            if let Some(s) = self.states.get(&id) {
                let has_mv = s.m.is_some() && s.v.is_some();
                let has_ema = s.ema.is_some();
                if let (Some(m), Some(v)) = (s.m.as_ref(), s.v.as_ref()) {
                    tx = tx.register(m.clone()).register(v.clone());
                }
                if let Some(ema) = s.ema.as_ref() {
                    tx = tx.register(ema.clone());
                }
                meta.push((true, s.step, dims, has_mv, has_ema));
            } else {
                meta.push((false, 0, dims, false, false));
            }
        }
        let mut datas = tx.execute().into_iter();
        let mut params = Vec::with_capacity(meta.len());
        for (present, step, dims, has_mv, has_ema) in meta {
            if !present {
                params.push(None);
                continue;
            }
            let (m, v) = if has_mv {
                let md = datas
                    .next()
                    .unwrap()
                    .convert::<f32>()
                    .to_vec::<f32>()
                    .expect("f32 m");
                let vd = datas
                    .next()
                    .unwrap()
                    .convert::<f32>()
                    .to_vec::<f32>()
                    .expect("f32 v");
                (md, vd)
            } else {
                (Vec::new(), Vec::new())
            };
            let ema = if has_ema {
                Some(
                    datas
                        .next()
                        .unwrap()
                        .convert::<f32>()
                        .to_vec::<f32>()
                        .expect("f32 ema"),
                )
            } else {
                None
            };
            params.push(Some(FusedParamStateSnapshot {
                step,
                dims,
                m,
                v,
                ema,
            }));
        }
        FusedAdamWCheckpoint {
            ema_steps: self.ema_steps,
            params,
        }
    }

    /// Loads a [`FusedAdamWCheckpoint`] onto `model`'s current [`ParamId`]s (validating parameter
    /// count, shapes, and device equality with `device`).
    pub fn load_checkpoint<M: AutodiffModule<B>>(
        &mut self,
        model: &M,
        ckpt: &FusedAdamWCheckpoint,
        device: &B::Device,
    ) -> Result<(), String> {
        struct CollectIds<Dev> {
            ids: Vec<(ParamId, Vec<usize>, Dev)>,
        }
        impl<B: AutodiffBackend> ModuleVisitor<B> for CollectIds<B::Device> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
                let val = param.val();
                self.ids.push((param.id, val.dims().to_vec(), val.device()));
            }
        }
        let mut collector = CollectIds { ids: Vec::new() };
        model.visit(&mut collector);

        if collector.ids.len() != ckpt.params.len() {
            return Err(format!(
                "optimizer checkpoint param count mismatch: expected {}, got {}",
                collector.ids.len(),
                ckpt.params.len()
            ));
        }

        let mut new_states = HashMap::with_capacity(collector.ids.len());
        for (idx, ((id, dims, param_device), snap_opt)) in
            collector.ids.into_iter().zip(ckpt.params.iter()).enumerate()
        {
            if &param_device != device {
                return Err(format!(
                    "optimizer checkpoint param #{idx} device mismatch: model param on {param_device:?}, checkpoint target device {device:?}"
                ));
            }
            let Some(snap) = snap_opt else {
                continue;
            };
            if snap.dims != dims {
                return Err(format!(
                    "optimizer checkpoint param #{idx} dims mismatch: expected {dims:?}, got {:?}",
                    snap.dims
                ));
            }
            let len: usize = dims.iter().product();
            let (m, v) = if snap.m.is_empty() && snap.v.is_empty() {
                (None, None)
            } else {
                if snap.m.len() != len || snap.v.len() != len {
                    return Err(format!(
                        "optimizer checkpoint param #{idx} m/v length mismatch: expected {len}, got {}/{}",
                        snap.m.len(),
                        snap.v.len()
                    ));
                }
                let mt = Tensor::<B::InnerBackend, 1>::from_data(
                    TensorData::new(snap.m.clone(), [len]),
                    device,
                );
                let vt = Tensor::<B::InnerBackend, 1>::from_data(
                    TensorData::new(snap.v.clone(), [len]),
                    device,
                );
                (Some(mt), Some(vt))
            };
            let ema = if let Some(ref ev) = snap.ema {
                if ev.len() != len {
                    return Err(format!(
                        "optimizer checkpoint param #{idx} ema length mismatch: expected {len}, got {}",
                        ev.len()
                    ));
                }
                Some(Tensor::<B::InnerBackend, 1>::from_data(
                    TensorData::new(ev.clone(), [len]),
                    device,
                ))
            } else {
                None
            };
            new_states.insert(
                id,
                ParamMomentState {
                    step: snap.step,
                    dims,
                    m,
                    v,
                    ema,
                },
            );
        }

        self.states = new_states;
        self.ema_steps = ckpt.ema_steps;
        Ok(())
    }
}

struct FusedStepMapper<'a, B: AutodiffBackend, G: GradProvider<B>> {
    config: V4FusedAdamWConfig,
    lr: f64,
    ema_eff_decay: Option<f32>,
    use_cubecl_fused: bool,
    states: &'a mut HashMap<ParamId, ParamMomentState<B::InnerBackend>>,
    grads: &'a mut G,
}

impl<B: AutodiffBackend, G: GradProvider<B>> ModuleMapper<B> for FusedStepMapper<'_, B, G> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let (id, tensor, mapper) = param.consume();
        let grad_opt = self.grads.take_grad(id, &tensor);

        let updated = match grad_opt {
            Some(grad) => {
                let is_require_grad = tensor.is_require_grad();
                let inner_p = tensor.inner();
                assert_eq!(
                    grad.dims(),
                    inner_p.dims(),
                    "V4FusedAdamW: gradient shape {:?} != parameter shape {:?} for param {:?}",
                    grad.dims(),
                    inner_p.dims(),
                    id
                );
                assert_eq!(
                    grad.device(),
                    inner_p.device(),
                    "V4FusedAdamW: gradient device {:?} != parameter device {:?} for param {:?}",
                    grad.device(),
                    inner_p.device(),
                    id
                );
                let dims = inner_p.dims().to_vec();

                let prev_state = self.states.remove(&id);
                let prev_step = prev_state.as_ref().map_or(0, |s| s.step);
                let next_step = prev_step.saturating_add(1);
                let (m_in, v_in, ema_in) = match prev_state {
                    Some(s) => (s.m, s.v, s.ema),
                    None => (None, None, None),
                };

                let scalars = StepScalars::new(&self.config, self.lr, next_step, self.ema_eff_decay);
                let (p_out, m_out, v_out, ema_out) = dispatch_adamw_step::<B::InnerBackend, D>(
                    inner_p,
                    grad,
                    m_in,
                    v_in,
                    ema_in,
                    scalars,
                    self.use_cubecl_fused,
                );

                self.states.insert(
                    id,
                    ParamMomentState {
                        step: next_step,
                        dims,
                        m: Some(m_out),
                        v: Some(v_out),
                        ema: ema_out,
                    },
                );

                let mut out_t = Tensor::<B, D>::from_inner(p_out);
                if is_require_grad {
                    out_t = out_t.require_grad();
                }
                out_t
            }
            None => {
                // Preserve `p`, `m`, `v`, and `step` untouched; if EMA is enabled, still blend
                // `ema` toward unchanged `p` to match `V4GpuEma::update` identically.
                if let Some(eff_decay) = self.ema_eff_decay {
                    let inner_p = tensor.clone().inner();
                    let dims = inner_p.dims().to_vec();
                    let len: usize = dims.iter().product();
                    if let Some(state) = self.states.get_mut(&id) {
                        if let Some(ema_prev) = state.ema.take() {
                            state.ema = Some(dispatch_ema_only::<B::InnerBackend, D>(
                                ema_prev,
                                inner_p,
                                eff_decay,
                                self.use_cubecl_fused,
                            ));
                        } else {
                            state.ema = Some(inner_p.reshape([len]));
                        }
                    } else {
                        self.states.insert(
                            id,
                            ParamMomentState {
                                step: 0,
                                dims,
                                m: None,
                                v: None,
                                ema: Some(inner_p.reshape([len])),
                            },
                        );
                    }
                }
                tensor
            }
        };

        Param::from_mapped_value(id, updated, mapper)
    }
}

#[allow(clippy::type_complexity)]
#[inline]
fn dispatch_adamw_step<Inner: Backend, const D: usize>(
    p: Tensor<Inner, D>,
    grad: Tensor<Inner, D>,
    m_in: Option<Tensor<Inner, 1>>,
    v_in: Option<Tensor<Inner, 1>>,
    ema_in: Option<Tensor<Inner, 1>>,
    scalars: StepScalars,
    use_cubecl_fused: bool,
) -> (
    Tensor<Inner, D>,
    Tensor<Inner, 1>,
    Tensor<Inner, 1>,
    Option<Tensor<Inner, 1>>,
) {
    #[cfg(feature = "gpu-cubecl")]
    if use_cubecl_fused {
        let p_dims = p.dims();
        let len: usize = p_dims.iter().product();
        let p_dev = p.device();
        let valid_fused = grad.dims() == p_dims
            && grad.device() == p_dev
            && p.dtype() == DType::F32
            && grad.dtype() == DType::F32
            && m_in
                .as_ref()
                .is_none_or(|t| t.dtype() == DType::F32 && t.dims() == [len] && t.device() == p_dev)
            && v_in
                .as_ref()
                .is_none_or(|t| t.dtype() == DType::F32 && t.dims() == [len] && t.device() == p_dev)
            && ema_in
                .as_ref()
                .is_none_or(|t| t.dtype() == DType::F32 && t.dims() == [len] && t.device() == p_dev);
        let has_ema = scalars.ema_eff_decay.is_some();
        let required_bindings = cubecl_impl::single_required_bindings(len, has_ema);
        if valid_fused {
            #[cfg(feature = "gpu-cuda")]
            if TypeId::of::<Inner>() == TypeId::of::<Cuda>()
                && cubecl_impl::has_bindings_for_tensor::<Inner, CudaRuntime, i32, u8, D>(
                    &p,
                    required_bindings,
                )
            {
                return cubecl_impl::step_param_cube::<Inner, CudaRuntime, i32, u8, D>(
                    p, grad, m_in, v_in, ema_in, scalars,
                );
            }
            #[cfg(feature = "gpu-wgpu")]
            {
                if TypeId::of::<Inner>() == TypeId::of::<Wgpu<f32, i32, u32>>()
                    && cubecl_impl::has_bindings_for_tensor::<Inner, WgpuRuntime, i32, u32, D>(
                        &p,
                        required_bindings,
                    )
                {
                    return cubecl_impl::step_param_cube::<Inner, WgpuRuntime, i32, u32, D>(
                        p, grad, m_in, v_in, ema_in, scalars,
                    );
                }
                if TypeId::of::<Inner>() == TypeId::of::<Wgpu<f32, i32, u8>>()
                    && cubecl_impl::has_bindings_for_tensor::<Inner, WgpuRuntime, i32, u8, D>(
                        &p,
                        required_bindings,
                    )
                {
                    return cubecl_impl::step_param_cube::<Inner, WgpuRuntime, i32, u8, D>(
                        p, grad, m_in, v_in, ema_in, scalars,
                    );
                }
            }
        }
    }
    #[cfg(not(feature = "gpu-cubecl"))]
    let _ = use_cubecl_fused;
    burn_fallback_step_param(p, grad, m_in, v_in, ema_in, scalars)
}

#[inline]
fn dispatch_ema_only<Inner: Backend, const D: usize>(
    ema_in: Tensor<Inner, 1>,
    p: Tensor<Inner, D>,
    eff_decay: f32,
    use_cubecl_fused: bool,
) -> Tensor<Inner, 1> {
    #[cfg(feature = "gpu-cubecl")]
    if use_cubecl_fused {
        const EMA_ONLY_BINDINGS: u32 = 3;
        let len: usize = p.dims().iter().product();
        let valid_fused = ema_in.dtype() == DType::F32
            && p.dtype() == DType::F32
            && ema_in.device() == p.device()
            && ema_in.dims() == [len];
        if valid_fused {
            #[cfg(feature = "gpu-cuda")]
            if TypeId::of::<Inner>() == TypeId::of::<Cuda>()
                && cubecl_impl::has_bindings_for_tensor::<Inner, CudaRuntime, i32, u8, D>(
                    &p,
                    EMA_ONLY_BINDINGS,
                )
            {
                return cubecl_impl::ema_only_cube::<Inner, CudaRuntime, i32, u8, D>(
                    ema_in, p, eff_decay,
                );
            }
            #[cfg(feature = "gpu-wgpu")]
            {
                if TypeId::of::<Inner>() == TypeId::of::<Wgpu<f32, i32, u32>>()
                    && cubecl_impl::has_bindings_for_tensor::<Inner, WgpuRuntime, i32, u32, D>(
                        &p,
                        EMA_ONLY_BINDINGS,
                    )
                {
                    return cubecl_impl::ema_only_cube::<Inner, WgpuRuntime, i32, u32, D>(
                        ema_in, p, eff_decay,
                    );
                }
                if TypeId::of::<Inner>() == TypeId::of::<Wgpu<f32, i32, u8>>()
                    && cubecl_impl::has_bindings_for_tensor::<Inner, WgpuRuntime, i32, u8, D>(
                        &p,
                        EMA_ONLY_BINDINGS,
                    )
                {
                    return cubecl_impl::ema_only_cube::<Inner, WgpuRuntime, i32, u8, D>(
                        ema_in, p, eff_decay,
                    );
                }
            }
        }
    }
    #[cfg(not(feature = "gpu-cubecl"))]
    let _ = use_cubecl_fused;
    let len: usize = p.dims().iter().product();
    let one_minus = 1.0f32 - eff_decay;
    ema_in * eff_decay + p.reshape([len]) * one_minus
}

/// Max per-element `|g|` whose square (`~1e36`) stays safely below `f32::MAX` (`~3.4e38`)
/// so `g * g` in AdamW's second moment `v` cannot overflow to `+Inf` / `NaN`.
/// Shared bit-for-bit (`<=`) by both Burn fallback and CubeCL kernels.
const MAX_SAFE_GRAD_FOR_SQ: f32 = 1e18f32;
#[cfg(feature = "gpu-cubecl")]
const MAX_SAFE_GRAD_FOR_SQ_BITS: u32 = MAX_SAFE_GRAD_FOR_SQ.to_bits();
const MAX_SAFE_GRAD_SQ: f32 = MAX_SAFE_GRAD_FOR_SQ * MAX_SAFE_GRAD_FOR_SQ;
#[cfg(feature = "gpu-cubecl")]
const MAX_SAFE_GRAD_SQ_BITS: u32 = MAX_SAFE_GRAD_SQ.to_bits();

/// Generic Burn tensor fallback (exact mathematical reference matching `V4FusedAdamW` CUDA).
#[allow(clippy::type_complexity)]
fn burn_fallback_step_param<Inner: Backend, const D: usize>(
    p: Tensor<Inner, D>,
    grad: Tensor<Inner, D>,
    m_in: Option<Tensor<Inner, 1>>,
    v_in: Option<Tensor<Inner, 1>>,
    ema_in: Option<Tensor<Inner, 1>>,
    s: StepScalars,
) -> (
    Tensor<Inner, D>,
    Tensor<Inner, 1>,
    Tensor<Inner, 1>,
    Option<Tensor<Inner, 1>>,
) {
    let dims = p.dims();
    let len: usize = dims.iter().product();
    let p_flat = p.reshape([len]);
    let g_flat = grad.reshape([len]);

    let (g_clipped, valid_mask) = if let Some(max_norm) = s.max_grad_norm {
        let norm_sq = g_flat.clone().square().sum();
        let is_finite = norm_sq
            .clone()
            .greater_equal_elem(0.0f32)
            .bool_and(norm_sq.clone().lower_equal_elem(f32::MAX));
        let safe_norm_sq = norm_sq.mask_fill(is_finite.clone().bool_not(), 0.0f32);
        let norm = (safe_norm_sq.clone() + CLIP_NORM_SQ_EPS).sqrt();
        let scale = (norm.recip() * max_norm.max(0.0)).clamp_max(1.0);
        // Also ensure post-clip `g_scaled^2` cannot overflow `f32` when `max_norm` is huge.
        let post_clip_sq_ok = (safe_norm_sq * scale.clone().square())
            .lower_equal_elem(MAX_SAFE_GRAD_SQ);
        let valid_mask = is_finite.bool_and(post_clip_sq_ok).expand([len]);
        // Zero non-finite grads BEFORE multiplying by scale so `0.0 * Inf` never yields `NaN`.
        let g_safe = g_flat.mask_fill(valid_mask.clone().bool_not(), 0.0f32);
        (g_safe * scale, valid_mask)
    } else {
        // Reject `NaN`, `±Inf`, and finite `|g| > 1e18` whose `g * g` would overflow `v` to `+Inf`.
        let valid_mask = g_flat
            .clone()
            .greater_equal_elem(-MAX_SAFE_GRAD_FOR_SQ)
            .bool_and(g_flat.clone().lower_equal_elem(MAX_SAFE_GRAD_FOR_SQ));
        let g_safe = g_flat.mask_fill(valid_mask.clone().bool_not(), 0.0f32);
        (g_safe, valid_mask)
    };

    let (m_prev, v_prev, m_cand, v_cand) = match (m_in, v_in) {
        (Some(m), Some(v)) => {
            let mn = m.clone() * s.beta1 + g_clipped.clone() * s.one_minus_b1;
            let vn = v.clone() * s.beta2 + g_clipped.clone().square() * s.one_minus_b2;
            (m, v, mn, vn)
        }
        _ => {
            let z = p_flat.zeros_like();
            let mn = g_clipped.clone() * s.one_minus_b1;
            let vn = g_clipped.clone().square() * s.one_minus_b2;
            (z.clone(), z, mn, vn)
        }
    };

    let denom = (v_cand.clone() * s.inv_bc2).sqrt() + s.eps;
    let p_cand = if !s.cautious && !s.cautious_wd {
        p_flat.clone() * s.wd_scale - (m_cand.clone() * s.step_size) / denom
    } else {
        let u_raw = (m_cand.clone() * s.step_size) / denom;
        let p_dec = if s.cautious_wd {
            let wd_mask = (u_raw.clone() * p_flat.clone()).greater_equal_elem(0.0f32);
            p_flat.clone().mask_where(wd_mask, p_flat.clone() * s.wd_scale)
        } else {
            p_flat.clone() * s.wd_scale
        };
        let u_eff = if s.cautious {
            let agree_mask = (u_raw.clone() * g_clipped)
                .greater_elem(0.0f32)
                .bool_and(valid_mask.clone());
            let agree_frac = agree_mask.clone().float().mean();
            let cautious_scale = agree_frac.clamp_min(CAUTIOUS_AGREE_FLOOR).recip();
            u_raw.mask_fill(agree_mask.bool_not(), 0.0f32) * cautious_scale
        } else {
            u_raw
        };
        p_dec - u_eff
    };

    let m_new = m_prev.mask_where(valid_mask.clone(), m_cand);
    let v_new = v_prev.mask_where(valid_mask.clone(), v_cand);
    let p_new_flat = p_flat.clone().mask_where(valid_mask.clone(), p_cand);

    let ema_out = s.ema_eff_decay.map(|eff_decay| {
        let one_minus = 1.0f32 - eff_decay;
        let prev_ema = ema_in.unwrap_or(p_flat);
        let ema_cand = prev_ema.clone() * eff_decay + p_new_flat.clone() * one_minus;
        prev_ema.mask_where(valid_mask, ema_cand)
    });

    (p_new_flat.reshape(dims), m_new, v_new, ema_out)
}

// ============================================================================
// Portable CubeCL #[cube] Kernels + burn-fusion Operation<FusionCubeRuntime<R>>
// ============================================================================

#[cfg(feature = "gpu-cubecl")]
mod cubecl_impl {
    use super::*;

    type InnerCube<R> = CubeBackend<R, f32, i32, u8>;
    type FusionCube<R, I, BT> = Fusion<CubeBackend<R, f32, I, BT>>;

    #[inline]
    fn try_cast<Src: 'static, Dst: 'static>(v: Src) -> Result<Dst, Src> {
        let mut slot = Some(v);
        if let Some(dst) = (&mut slot as &mut dyn Any).downcast_mut::<Option<Dst>>() {
            Ok(dst.take().unwrap())
        } else {
            Err(slot.unwrap())
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[inline]
    pub(super) fn cast_exact<Src: 'static, Dst: 'static>(v: Src) -> Dst {
        try_cast(v).ok().unwrap()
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

    #[cfg(feature = "gpu-cuda")]
    #[inline]
    pub(super) fn pick_vec_size_pub(len: usize) -> VectorSize {
        pick_vec_size(len)
    }

    /// Required storage-buffer binding count for a single-parameter CubeCL AdamW kernel.
    #[inline]
    pub(super) fn single_required_bindings(len: usize, has_ema: bool) -> u32 {
        if len <= SMALL_SINGLE_CTA_MAX_ELEMS {
            if has_ema { 9 } else { 7 }
        } else if has_ema {
            10
        } else {
            8
        }
    }

    /// Queries the CubeCL runtime's hardware `max_bindings` (with test override support).
    #[inline]
    pub(super) fn effective_max_bindings<R: CubeRuntime>(device: &R::Device) -> u32 {
        #[cfg(test)]
        {
            let ov = WAVE36B_MAX_BINDINGS_OVERRIDE.load(Ordering::Relaxed);
            if ov > 0 {
                return ov;
            }
        }
        R::client(device).properties().hardware.max_bindings
    }

    /// Returns `true` iff the tensor's CubeCL adapter supports at least `required` storage
    /// bindings (guarding tight WGPU/Vulkan adapters so they cleanly fall back to Burn).
    #[inline]
    pub(super) fn has_bindings_for_tensor<
        Inner: Backend,
        R: CubeRuntime,
        I: IntElement,
        BT: BoolElement,
        const D: usize,
    >(
        p: &Tensor<Inner, D>,
        required: u32,
    ) -> bool {
        let Some(p_c) = (p as &dyn Any).downcast_ref::<Tensor<FusionCube<R, I, BT>, D>>() else {
            return false;
        };
        if p_c.dtype() != DType::F32 {
            return false;
        }
        let device = p_c.device();
        effective_max_bindings::<R>(&device) >= required
    }

    /// Returns `true` iff `x` is finite (`exp != 0xFF`, i.e., neither `NaN` nor `±Inf`).
    /// Uses IEEE-754 integer bit inspection (`u32::reinterpret`) so it is 100% immune to
    /// fast-math / NaN comparison quirks across CUDA, Vulkan/SPIR-V, DX12, and Metal.
    #[cube]
    fn is_finite_bits_f32(x: f32) -> bool {
        let exp_bits = u32::reinterpret(x) & 0x7F80_0000u32;
        exp_bits < 0x7F80_0000u32
    }

    /// Returns `true` iff `x` is finite and `|x| <= MAX_SAFE_GRAD_FOR_SQ` (`1e18f32`),
    /// matching `burn_fallback_step_param` bit-for-bit (`NaN` / `±Inf` have `abs_bits >= 0x7F80_0000`).
    #[cube]
    fn is_safe_grad_f32(x: f32) -> bool {
        let abs_bits = u32::reinterpret(x) & 0x7FFF_FFFFu32;
        abs_bits <= comptime!(MAX_SAFE_GRAD_FOR_SQ_BITS)
    }

    /// Returns `true` iff every lane in `v` is finite and safe to square (`|x| <= MAX_SAFE_GRAD_FOR_SQ`).
    #[cube]
    fn vec_all_safe_grad<N: Size>(v: Vector<f32, N>) -> bool {
        let mut ok = true;
        let vs = comptime!(v.size());
        #[unroll]
        for k in 0..vs {
            if !is_safe_grad_f32(v[k]) {
                ok = false;
            }
        }
        ok
    }

    /// Returns `1u32` if any lane in `v` is `NaN` or `±Inf`, else `0u32`.
    #[cube]
    fn vec_any_non_finite_u32<N: Size>(v: Vector<f32, N>) -> u32 {
        let mut bad = 0u32;
        let vs = comptime!(v.size());
        #[unroll]
        for k in 0..vs {
            if !is_finite_bits_f32(v[k]) {
                bad = 1u32;
            }
        }
        bad
    }

    /// Computes clip scale in `[0.0, 1.0]` from `norm_sq >= 0.0`, or `-1.0` sentinel when
    /// `norm_sq` is `NaN`/`Inf`/negative or post-clip `g_scaled^2` exceeds `MAX_SAFE_GRAD_SQ` (`1e36`).
    /// Uses pure integer bit inspection + imperative `let mut` (portable across CUDA & WGSL/SPIR-V).
    #[cube]
    #[allow(clippy::collapsible_if)]
    fn safe_clip_scale(norm_sq: f32, max_norm: f32) -> f32 {
        let mut out = f32::new(-1.0f32);
        let bits = u32::reinterpret(norm_sq);
        let exp_bits = bits & 0x7F80_0000u32;
        let sign_bit = bits & 0x8000_0000u32;
        if exp_bits < 0x7F80_0000u32 {
            if sign_bit == 0u32 {
                let s = max_norm / (norm_sq + 1e-12f32).sqrt();
                let mut s_clamped = f32::new(1.0f32);
                if s < 1.0f32 {
                    s_clamped = s;
                }
                let scaled_sq = s_clamped * s_clamped * norm_sq;
                let scaled_bits = u32::reinterpret(scaled_sq);
                if scaled_bits <= comptime!(MAX_SAFE_GRAD_SQ_BITS) {
                    out = s_clamped;
                }
            }
        }
        out
    }

    /// 256-thread portable shared-memory bitwise-OR reduction broadcast to all 256 threads.
    #[cube]
    fn block_or_256_broadcast(val: u32) -> u32 {
        let tid = UNIT_POS_X as usize;
        let mut smem = SharedMemory::<u32>::new(256usize);
        smem[tid] = val;
        sync_cube();
        #[unroll]
        for shift in 0..7u32 {
            let stride = comptime!(128usize >> shift);
            if tid < stride {
                smem[tid] = smem[tid] | smem[tid + stride];
            }
            sync_cube();
        }
        if tid == 0usize {
            smem[0] = smem[0] | smem[1];
        }
        sync_cube();
        smem[0]
    }

    /// 256-thread portable shared-memory bitwise-OR reduction returned on thread 0.
    #[cube]
    fn block_or_256_to_lane0(val: u32) -> u32 {
        let tid = UNIT_POS_X as usize;
        let mut smem = SharedMemory::<u32>::new(256usize);
        smem[tid] = val;
        sync_cube();
        #[unroll]
        for shift in 0..7u32 {
            let stride = comptime!(128usize >> shift);
            if tid < stride {
                smem[tid] = smem[tid] | smem[tid + stride];
            }
            sync_cube();
        }
        if tid == 0usize {
            smem[0] | smem[1]
        } else {
            u32::new(0i64)
        }
    }

    /// Horizontal sum of all lanes in a `Vector<f32, N>` (compile-time unrolled).
    #[cube]
    fn vec_sum_lanes<N: Size>(v: Vector<f32, N>) -> f32 {
        let mut acc = 0.0f32;
        let vs = comptime!(v.size());
        #[unroll]
        for k in 0..vs {
            acc += v[k];
        }
        acc
    }

    /// Counts lanes in `u` and `g` where `u[k] * g[k] > 0.0` (Cautious AdamW agreement).
    #[cube]
    fn vec_count_agree<N: Size>(u: Vector<f32, N>, g: Vector<f32, N>) -> f32 {
        let mut acc = 0.0f32;
        let vs = comptime!(u.size());
        #[unroll]
        for k in 0..vs {
            if u[k] * g[k] > 0.0f32 {
                acc += 1.0f32;
            }
        }
        acc
    }

    /// Computes Cautious AdamW rescaling factor `1.0 / max(agree_count / len_scalars, CAUTIOUS_AGREE_FLOOR)`.
    #[cube]
    fn safe_cautious_scale(agree_count: f32, len_scalars: f32) -> f32 {
        let mut frac = agree_count / len_scalars;
        let floor = comptime!(CAUTIOUS_AGREE_FLOOR);
        if frac < floor {
            frac = floor;
        }
        1.0f32 / frac
    }

    /// Applies optional Cautious Weight Decay (`u * p >= 0.0`) and Cautious AdamW (`u * g > 0.0`)
    /// to a vector lane. When both are `false`, compiles to the exact Wave 38C expression.
    #[cube]
    #[allow(clippy::collapsible_else_if)]
    fn apply_param_update_vec<N: Size>(
        p_in: Vector<f32, N>,
        u_raw: Vector<f32, N>,
        g: Vector<f32, N>,
        wd_scale: f32,
        cautious_scale: f32,
        #[comptime] cautious: bool,
        #[comptime] cautious_wd: bool,
    ) -> Vector<f32, N> {
        if comptime!(!cautious && !cautious_wd) {
            p_in * Vector::<f32, N>::new(wd_scale) - u_raw
        } else {
            let mut out = p_in;
            let vs = comptime!(p_in.size());
            #[unroll]
            for k in 0..vs {
                let pk = p_in[k];
                let uk = u_raw[k];
                let p_dec = if comptime!(cautious_wd) {
                    if uk * pk >= 0.0f32 {
                        pk * wd_scale
                    } else {
                        pk
                    }
                } else {
                    pk * wd_scale
                };
                let u_eff = if comptime!(cautious) {
                    if uk * g[k] > 0.0f32 {
                        uk * cautious_scale
                    } else {
                        f32::new(0.0f32)
                    }
                } else {
                    uk
                };
                out[k] = p_dec - u_eff;
            }
            out
        }
    }

    /// Scalar counterpart of [`apply_param_update_vec`] for partial-bad-lane unclipped fallback.
    #[cube]
    #[allow(clippy::collapsible_else_if)]
    fn apply_param_update_scalar(
        pk: f32,
        uk: f32,
        gk: f32,
        wd_scale: f32,
        cautious_scale: f32,
        #[comptime] cautious: bool,
        #[comptime] cautious_wd: bool,
    ) -> f32 {
        if comptime!(!cautious && !cautious_wd) {
            pk * wd_scale - uk
        } else {
            let p_dec = if comptime!(cautious_wd) {
                if uk * pk >= 0.0f32 {
                    pk * wd_scale
                } else {
                    pk
                }
            } else {
                pk * wd_scale
            };
            let u_eff = if comptime!(cautious) {
                if uk * gk > 0.0f32 {
                    uk * cautious_scale
                } else {
                    f32::new(0.0f32)
                }
            } else {
                uk
            };
            p_dec - u_eff
        }
    }

    /// 256-thread (`CubeDim::new_1d(256)`) portable shared-memory binary tree sum broadcast to
    /// all 256 threads. Uses zero `plane_sum` intrinsics so it is 100% exact across Wave32,
    /// AMD Wave64, Intel Xe16, Apple SIMD32, and NVIDIA.
    #[cube]
    fn block_sum_256_broadcast(val: f32) -> f32 {
        let tid = UNIT_POS_X as usize;
        let mut smem = SharedMemory::<f32>::new(256usize);
        smem[tid] = val;
        sync_cube();
        #[unroll]
        for shift in 0..7u32 {
            let stride = comptime!(128usize >> shift);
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

    /// 256-thread (`CubeDim::new_1d(256)`) portable shared-memory binary tree sum returned on
    /// thread 0 (`0.0` on other threads; saves the final broadcast barrier).
    #[cube]
    fn block_sum_256_to_lane0(val: f32) -> f32 {
        let tid = UNIT_POS_X as usize;
        let mut smem = SharedMemory::<f32>::new(256usize);
        smem[tid] = val;
        sync_cube();
        #[unroll]
        for shift in 0..7u32 {
            let stride = comptime!(128usize >> shift);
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

    // ------------------------------------------------------------------------
    // Kernel 1A / 1B: Single-Workgroup (`len <= 4096`) Fused NormSq + Clip + AdamW [+ EMA]
    // ------------------------------------------------------------------------

    // Kernel names carry a `_w44d` suffix to invalidate CubeCL 0.10's on-disk PTX cache
    // (keyed by kernel struct name + comptime args, without hashing kernel body IR).
    #[cube(launch_unchecked)]
    #[allow(clippy::assign_op_pattern, clippy::too_many_arguments)]
    fn fused_adamw_small_w44d_kernel<N: Size>(
        p_in: &Array<Vector<f32, N>>,
        grad: &Array<Vector<f32, N>>,
        m_in: &Array<Vector<f32, N>>,
        v_in: &Array<Vector<f32, N>>,
        p_out: &mut Array<Vector<f32, N>>,
        m_out: &mut Array<Vector<f32, N>>,
        v_out: &mut Array<Vector<f32, N>>,
        beta1: f32,
        one_minus_b1: f32,
        beta2: f32,
        one_minus_b2: f32,
        step_size: f32,
        inv_bc2: f32,
        eps: f32,
        wd_scale: f32,
        max_norm: f32,
        len_vec: usize,
        #[comptime] has_clip: bool,
        #[comptime] init_mv: bool,
        #[comptime] cautious: bool,
        #[comptime] cautious_wd: bool,
    ) {
        let tid = UNIT_POS_X as usize;

        let clip_scale = if comptime!(has_clip) {
            let mut sq_vec = Vector::<f32, N>::new(0.0f32);
            let mut local_bad = 0u32;
            let mut i = tid;
            while i < len_vec {
                let g = grad[i];
                local_bad = local_bad | vec_any_non_finite_u32(g);
                sq_vec += g * g;
                i += 256;
            }
            let any_bad = block_or_256_broadcast(local_bad);
            let norm_sq = block_sum_256_broadcast(vec_sum_lanes(sq_vec));
            let mut sc = f32::new(-1.0f32);
            if any_bad == 0u32 {
                sc = safe_clip_scale(norm_sq, max_norm);
            }
            sc
        } else {
            f32::new(1.0f32)
        };

        let zero_v = Vector::<f32, N>::new(0.0f32);
        let clip_v = Vector::<f32, N>::new(clip_scale);
        let b1_v = Vector::<f32, N>::new(beta1);
        let omb1_v = Vector::<f32, N>::new(one_minus_b1);
        let b2_v = Vector::<f32, N>::new(beta2);
        let omb2_v = Vector::<f32, N>::new(one_minus_b2);
        let step_v = Vector::<f32, N>::new(step_size);
        let ibc2_v = Vector::<f32, N>::new(inv_bc2);
        let eps_v = Vector::<f32, N>::new(eps);

        let cautious_scale = if comptime!(cautious) {
            let mut local_agree = 0.0f32;
            if comptime!(has_clip) {
                if clip_scale >= 0.0f32 {
                    let mut i = tid;
                    while i < len_vec {
                        let g = grad[i] * clip_v;
                        let m_new = if comptime!(init_mv) {
                            g * omb1_v
                        } else {
                            m_in[i] * b1_v + g * omb1_v
                        };
                        let v_new = if comptime!(init_mv) {
                            g * g * omb2_v
                        } else {
                            v_in[i] * b2_v + g * g * omb2_v
                        };
                        let denom = (v_new * ibc2_v).sqrt() + eps_v;
                        let u_raw = (m_new * step_v) / denom;
                        local_agree += vec_count_agree(u_raw, g);
                        i += 256;
                    }
                }
            } else {
                let mut i = tid;
                while i < len_vec {
                    let g_raw = grad[i];
                    if vec_all_safe_grad(g_raw) {
                        let m_new = if comptime!(init_mv) {
                            g_raw * omb1_v
                        } else {
                            m_in[i] * b1_v + g_raw * omb1_v
                        };
                        let v_new = if comptime!(init_mv) {
                            g_raw * g_raw * omb2_v
                        } else {
                            v_in[i] * b2_v + g_raw * g_raw * omb2_v
                        };
                        let denom = (v_new * ibc2_v).sqrt() + eps_v;
                        let u_raw = (m_new * step_v) / denom;
                        local_agree += vec_count_agree(u_raw, g_raw);
                    } else {
                        let m_v = if comptime!(init_mv) { zero_v } else { m_in[i] };
                        let v_v = if comptime!(init_mv) { zero_v } else { v_in[i] };
                        let vs = comptime!(g_raw.size());
                        #[unroll]
                        for k in 0..vs {
                            let gk = g_raw[k];
                            if is_safe_grad_f32(gk) {
                                let mk = if comptime!(init_mv) {
                                    gk * one_minus_b1
                                } else {
                                    m_v[k] * beta1 + gk * one_minus_b1
                                };
                                let vk = if comptime!(init_mv) {
                                    gk * gk * one_minus_b2
                                } else {
                                    v_v[k] * beta2 + gk * gk * one_minus_b2
                                };
                                let dk = (vk * inv_bc2).sqrt() + eps;
                                let uk = (mk * step_size) / dk;
                                if uk * gk > 0.0f32 {
                                    local_agree += 1.0f32;
                                }
                            }
                        }
                    }
                    i += 256;
                }
            }
            let total_agree = block_sum_256_broadcast(local_agree);
            let len_scalars = (len_vec * comptime!(zero_v.size())) as f32;
            safe_cautious_scale(total_agree, len_scalars)
        } else {
            f32::new(1.0f32)
        };

        if comptime!(has_clip) {
            if clip_scale < 0.0f32 {
                let mut i = tid;
                while i < len_vec {
                    p_out[i] = p_in[i];
                    m_out[i] = if comptime!(init_mv) { zero_v } else { m_in[i] };
                    v_out[i] = if comptime!(init_mv) { zero_v } else { v_in[i] };
                    i += 256;
                }
            } else {
                let mut i = tid;
                while i < len_vec {
                    let g = grad[i] * clip_v;
                    let m_new = if comptime!(init_mv) {
                        g * omb1_v
                    } else {
                        m_in[i] * b1_v + g * omb1_v
                    };
                    let v_new = if comptime!(init_mv) {
                        g * g * omb2_v
                    } else {
                        v_in[i] * b2_v + g * g * omb2_v
                    };
                    let denom = (v_new * ibc2_v).sqrt() + eps_v;
                    let u_raw = (m_new * step_v) / denom;
                    let p_new = apply_param_update_vec(
                        p_in[i],
                        u_raw,
                        g,
                        wd_scale,
                        cautious_scale,
                        cautious,
                        cautious_wd,
                    );
                    m_out[i] = m_new;
                    v_out[i] = v_new;
                    p_out[i] = p_new;
                    i += 256;
                }
            }
        } else {
            let mut i = tid;
            while i < len_vec {
                let g_raw = grad[i];
                if vec_all_safe_grad(g_raw) {
                    let m_new = if comptime!(init_mv) {
                        g_raw * omb1_v
                    } else {
                        m_in[i] * b1_v + g_raw * omb1_v
                    };
                    let v_new = if comptime!(init_mv) {
                        g_raw * g_raw * omb2_v
                    } else {
                        v_in[i] * b2_v + g_raw * g_raw * omb2_v
                    };
                    let denom = (v_new * ibc2_v).sqrt() + eps_v;
                    let u_raw = (m_new * step_v) / denom;
                    let p_new = apply_param_update_vec(
                        p_in[i],
                        u_raw,
                        g_raw,
                        wd_scale,
                        cautious_scale,
                        cautious,
                        cautious_wd,
                    );
                    m_out[i] = m_new;
                    v_out[i] = v_new;
                    p_out[i] = p_new;
                } else {
                    let mut p_v = p_in[i];
                    let mut m_v = if comptime!(init_mv) { zero_v } else { m_in[i] };
                    let mut v_v = if comptime!(init_mv) { zero_v } else { v_in[i] };
                    let vs = comptime!(g_raw.size());
                    #[unroll]
                    for k in 0..vs {
                        let gk = g_raw[k];
                        if is_safe_grad_f32(gk) {
                            let mk = if comptime!(init_mv) {
                                gk * one_minus_b1
                            } else {
                                m_v[k] * beta1 + gk * one_minus_b1
                            };
                            let vk = if comptime!(init_mv) {
                                gk * gk * one_minus_b2
                            } else {
                                v_v[k] * beta2 + gk * gk * one_minus_b2
                            };
                            let dk = (vk * inv_bc2).sqrt() + eps;
                            let uk = (mk * step_size) / dk;
                            p_v[k] = apply_param_update_scalar(
                                p_v[k],
                                uk,
                                gk,
                                wd_scale,
                                cautious_scale,
                                cautious,
                                cautious_wd,
                            );
                            m_v[k] = mk;
                            v_v[k] = vk;
                        }
                    }
                    m_out[i] = m_v;
                    v_out[i] = v_v;
                    p_out[i] = p_v;
                }
                i += 256;
            }
        }
    }

    #[cube(launch_unchecked)]
    #[allow(clippy::assign_op_pattern, clippy::too_many_arguments)]
    fn fused_adamw_small_ema_w44d_kernel<N: Size>(
        p_in: &Array<Vector<f32, N>>,
        grad: &Array<Vector<f32, N>>,
        m_in: &Array<Vector<f32, N>>,
        v_in: &Array<Vector<f32, N>>,
        ema_in: &Array<Vector<f32, N>>,
        p_out: &mut Array<Vector<f32, N>>,
        m_out: &mut Array<Vector<f32, N>>,
        v_out: &mut Array<Vector<f32, N>>,
        ema_out: &mut Array<Vector<f32, N>>,
        beta1: f32,
        one_minus_b1: f32,
        beta2: f32,
        one_minus_b2: f32,
        step_size: f32,
        inv_bc2: f32,
        eps: f32,
        wd_scale: f32,
        max_norm: f32,
        ema_decay: f32,
        ema_one_minus: f32,
        len_vec: usize,
        #[comptime] has_clip: bool,
        #[comptime] init_mv: bool,
        #[comptime] cautious: bool,
        #[comptime] cautious_wd: bool,
    ) {
        let tid = UNIT_POS_X as usize;

        let clip_scale = if comptime!(has_clip) {
            let mut sq_vec = Vector::<f32, N>::new(0.0f32);
            let mut local_bad = 0u32;
            let mut i = tid;
            while i < len_vec {
                let g = grad[i];
                local_bad = local_bad | vec_any_non_finite_u32(g);
                sq_vec += g * g;
                i += 256;
            }
            let any_bad = block_or_256_broadcast(local_bad);
            let norm_sq = block_sum_256_broadcast(vec_sum_lanes(sq_vec));
            let mut sc = f32::new(-1.0f32);
            if any_bad == 0u32 {
                sc = safe_clip_scale(norm_sq, max_norm);
            }
            sc
        } else {
            f32::new(1.0f32)
        };

        let zero_v = Vector::<f32, N>::new(0.0f32);
        let clip_v = Vector::<f32, N>::new(clip_scale);
        let b1_v = Vector::<f32, N>::new(beta1);
        let omb1_v = Vector::<f32, N>::new(one_minus_b1);
        let b2_v = Vector::<f32, N>::new(beta2);
        let omb2_v = Vector::<f32, N>::new(one_minus_b2);
        let step_v = Vector::<f32, N>::new(step_size);
        let ibc2_v = Vector::<f32, N>::new(inv_bc2);
        let eps_v = Vector::<f32, N>::new(eps);
        let ed_v = Vector::<f32, N>::new(ema_decay);
        let eom_v = Vector::<f32, N>::new(ema_one_minus);

        let cautious_scale = if comptime!(cautious) {
            let mut local_agree = 0.0f32;
            if comptime!(has_clip) {
                if clip_scale >= 0.0f32 {
                    let mut i = tid;
                    while i < len_vec {
                        let g = grad[i] * clip_v;
                        let m_new = if comptime!(init_mv) {
                            g * omb1_v
                        } else {
                            m_in[i] * b1_v + g * omb1_v
                        };
                        let v_new = if comptime!(init_mv) {
                            g * g * omb2_v
                        } else {
                            v_in[i] * b2_v + g * g * omb2_v
                        };
                        let denom = (v_new * ibc2_v).sqrt() + eps_v;
                        let u_raw = (m_new * step_v) / denom;
                        local_agree += vec_count_agree(u_raw, g);
                        i += 256;
                    }
                }
            } else {
                let mut i = tid;
                while i < len_vec {
                    let g_raw = grad[i];
                    if vec_all_safe_grad(g_raw) {
                        let m_new = if comptime!(init_mv) {
                            g_raw * omb1_v
                        } else {
                            m_in[i] * b1_v + g_raw * omb1_v
                        };
                        let v_new = if comptime!(init_mv) {
                            g_raw * g_raw * omb2_v
                        } else {
                            v_in[i] * b2_v + g_raw * g_raw * omb2_v
                        };
                        let denom = (v_new * ibc2_v).sqrt() + eps_v;
                        let u_raw = (m_new * step_v) / denom;
                        local_agree += vec_count_agree(u_raw, g_raw);
                    } else {
                        let m_v = if comptime!(init_mv) { zero_v } else { m_in[i] };
                        let v_v = if comptime!(init_mv) { zero_v } else { v_in[i] };
                        let vs = comptime!(g_raw.size());
                        #[unroll]
                        for k in 0..vs {
                            let gk = g_raw[k];
                            if is_safe_grad_f32(gk) {
                                let mk = if comptime!(init_mv) {
                                    gk * one_minus_b1
                                } else {
                                    m_v[k] * beta1 + gk * one_minus_b1
                                };
                                let vk = if comptime!(init_mv) {
                                    gk * gk * one_minus_b2
                                } else {
                                    v_v[k] * beta2 + gk * gk * one_minus_b2
                                };
                                let dk = (vk * inv_bc2).sqrt() + eps;
                                let uk = (mk * step_size) / dk;
                                if uk * gk > 0.0f32 {
                                    local_agree += 1.0f32;
                                }
                            }
                        }
                    }
                    i += 256;
                }
            }
            let total_agree = block_sum_256_broadcast(local_agree);
            let len_scalars = (len_vec * comptime!(zero_v.size())) as f32;
            safe_cautious_scale(total_agree, len_scalars)
        } else {
            f32::new(1.0f32)
        };

        if comptime!(has_clip) {
            if clip_scale < 0.0f32 {
                let mut i = tid;
                while i < len_vec {
                    p_out[i] = p_in[i];
                    m_out[i] = if comptime!(init_mv) { zero_v } else { m_in[i] };
                    v_out[i] = if comptime!(init_mv) { zero_v } else { v_in[i] };
                    ema_out[i] = ema_in[i];
                    i += 256;
                }
            } else {
                let mut i = tid;
                while i < len_vec {
                    let g = grad[i] * clip_v;
                    let m_new = if comptime!(init_mv) {
                        g * omb1_v
                    } else {
                        m_in[i] * b1_v + g * omb1_v
                    };
                    let v_new = if comptime!(init_mv) {
                        g * g * omb2_v
                    } else {
                        v_in[i] * b2_v + g * g * omb2_v
                    };
                    let denom = (v_new * ibc2_v).sqrt() + eps_v;
                    let u_raw = (m_new * step_v) / denom;
                    let p_new = apply_param_update_vec(
                        p_in[i],
                        u_raw,
                        g,
                        wd_scale,
                        cautious_scale,
                        cautious,
                        cautious_wd,
                    );
                    let e_new = ema_in[i] * ed_v + p_new * eom_v;
                    m_out[i] = m_new;
                    v_out[i] = v_new;
                    p_out[i] = p_new;
                    ema_out[i] = e_new;
                    i += 256;
                }
            }
        } else {
            let mut i = tid;
            while i < len_vec {
                let g_raw = grad[i];
                if vec_all_safe_grad(g_raw) {
                    let m_new = if comptime!(init_mv) {
                        g_raw * omb1_v
                    } else {
                        m_in[i] * b1_v + g_raw * omb1_v
                    };
                    let v_new = if comptime!(init_mv) {
                        g_raw * g_raw * omb2_v
                    } else {
                        v_in[i] * b2_v + g_raw * g_raw * omb2_v
                    };
                    let denom = (v_new * ibc2_v).sqrt() + eps_v;
                    let u_raw = (m_new * step_v) / denom;
                    let p_new = apply_param_update_vec(
                        p_in[i],
                        u_raw,
                        g_raw,
                        wd_scale,
                        cautious_scale,
                        cautious,
                        cautious_wd,
                    );
                    let e_new = ema_in[i] * ed_v + p_new * eom_v;
                    m_out[i] = m_new;
                    v_out[i] = v_new;
                    p_out[i] = p_new;
                    ema_out[i] = e_new;
                } else {
                    let mut p_v = p_in[i];
                    let mut m_v = if comptime!(init_mv) { zero_v } else { m_in[i] };
                    let mut v_v = if comptime!(init_mv) { zero_v } else { v_in[i] };
                    let mut e_v = ema_in[i];
                    let vs = comptime!(g_raw.size());
                    #[unroll]
                    for k in 0..vs {
                        let gk = g_raw[k];
                        if is_safe_grad_f32(gk) {
                            let mk = if comptime!(init_mv) {
                                gk * one_minus_b1
                            } else {
                                m_v[k] * beta1 + gk * one_minus_b1
                            };
                            let vk = if comptime!(init_mv) {
                                gk * gk * one_minus_b2
                            } else {
                                v_v[k] * beta2 + gk * gk * one_minus_b2
                            };
                            let dk = (vk * inv_bc2).sqrt() + eps;
                            let uk = (mk * step_size) / dk;
                            let pk = apply_param_update_scalar(
                                p_v[k],
                                uk,
                                gk,
                                wd_scale,
                                cautious_scale,
                                cautious,
                                cautious_wd,
                            );
                            p_v[k] = pk;
                            m_v[k] = mk;
                            v_v[k] = vk;
                            e_v[k] = e_v[k] * ema_decay + pk * ema_one_minus;
                        }
                    }
                    m_out[i] = m_v;
                    v_out[i] = v_v;
                    p_out[i] = p_v;
                    ema_out[i] = e_v;
                }
                i += 256;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 2A: Coalesced Stage-1 Grad Norm-Sq Partials (`<= 32` blocks)
    // ------------------------------------------------------------------------

    #[cube(launch_unchecked)]
    #[allow(clippy::assign_op_pattern, clippy::collapsible_if)]
    fn grad_norm_sq_partials_v2_kernel<N: Size>(
        grad: &Array<Vector<f32, N>>,
        partials: &mut Array<f32>,
        len_vec: usize,
        num_blocks: usize,
    ) {
        let tid = UNIT_POS_X as usize;
        let block = CUBE_POS_X as usize;
        let stride = num_blocks * 256;

        let mut sq_vec = Vector::<f32, N>::new(0.0f32);
        let mut local_bad = 0u32;
        let mut i = block * 256 + tid;
        while i < len_vec {
            let g = grad[i];
            local_bad = local_bad | vec_any_non_finite_u32(g);
            sq_vec += g * g;
            i += stride;
        }
        let any_bad = block_or_256_to_lane0(local_bad);
        let bsum = block_sum_256_to_lane0(vec_sum_lanes(sq_vec));
        if tid == 0usize {
            let mut out = f32::new(-1.0f32);
            if any_bad == 0u32 {
                if is_finite_bits_f32(bsum) {
                    out = bsum;
                }
            }
            partials[block] = out;
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 2B / 2C: Large-Tensor Fused Clip-Reduce + AdamW [+ EMA]
    // ------------------------------------------------------------------------

    /// Portable 32-element shared-memory binary tree reduction over Stage-1 norm partials
    /// (`num_partials <= 32`), broadcasting the clip scale to all 256 threads with zero
    /// `plane_sum` assumptions (Wave32 / AMD Wave64 / Intel Xe16 safe).
    #[cube]
    #[allow(clippy::if_same_then_else)]
    fn load_clip_scale_from_partials(
        partials: &Array<f32>,
        num_partials: usize,
        max_norm: f32,
    ) -> f32 {
        let tid = UNIT_POS_X as usize;
        let mut smem = SharedMemory::<f32>::new(32usize);
        let mut sbad = SharedMemory::<u32>::new(32usize);
        if tid < 32usize {
            let mut pv = f32::new(0.0f32);
            let mut pb = 0u32;
            if tid < num_partials {
                let raw = partials[tid];
                if !is_finite_bits_f32(raw) {
                    pb = 1u32;
                } else if raw < 0.0f32 {
                    pb = 1u32;
                } else {
                    pv = raw;
                }
            }
            smem[tid] = pv;
            sbad[tid] = pb;
        }
        sync_cube();
        #[unroll]
        for shift in 0..4u32 {
            let stride = comptime!(16usize >> shift);
            if tid < stride {
                smem[tid] = smem[tid] + smem[tid + stride];
                sbad[tid] = sbad[tid] | sbad[tid + stride];
            }
            sync_cube();
        }
        if tid == 0usize {
            let total_bad = sbad[0] | sbad[1];
            let total_sq = smem[0] + smem[1];
            let mut sc = f32::new(-1.0f32);
            if total_bad == 0u32 {
                sc = safe_clip_scale(total_sq, max_norm);
            }
            smem[0] = sc;
        }
        sync_cube();
        smem[0]
    }

    /// Portable 32-element shared-memory binary tree reduction over Stage-1 norm partials
    /// (`num_partials <= 32`) on a mutable buffer (used by `cautious_agree_partials_w44d_kernel`
    /// where `partials[0..num_partials]` holds norm_sq and `partials[num_partials..]` receives
    /// agree-count partials).
    #[cube]
    #[allow(clippy::if_same_then_else)]
    fn load_clip_scale_from_partials_mut(
        partials: &mut Array<f32>,
        num_partials: usize,
        max_norm: f32,
    ) -> f32 {
        let tid = UNIT_POS_X as usize;
        let mut smem = SharedMemory::<f32>::new(32usize);
        let mut sbad = SharedMemory::<u32>::new(32usize);
        if tid < 32usize {
            let mut pv = f32::new(0.0f32);
            let mut pb = 0u32;
            if tid < num_partials {
                let raw = partials[tid];
                if !is_finite_bits_f32(raw) {
                    pb = 1u32;
                } else if raw < 0.0f32 {
                    pb = 1u32;
                } else {
                    pv = raw;
                }
            }
            smem[tid] = pv;
            sbad[tid] = pb;
        }
        sync_cube();
        #[unroll]
        for shift in 0..4u32 {
            let stride = comptime!(16usize >> shift);
            if tid < stride {
                smem[tid] = smem[tid] + smem[tid + stride];
                sbad[tid] = sbad[tid] | sbad[tid + stride];
            }
            sync_cube();
        }
        if tid == 0usize {
            let total_bad = sbad[0] | sbad[1];
            let total_sq = smem[0] + smem[1];
            let mut sc = f32::new(-1.0f32);
            if total_bad == 0u32 {
                sc = safe_clip_scale(total_sq, max_norm);
            }
            smem[0] = sc;
        }
        sync_cube();
        smem[0]
    }

    /// Portable 32-element shared-memory reduction over Cautious AdamW agree-count partials stored
    /// at `partials[num_partials .. 2 * num_partials]`, returning `1.0 / max(agree_frac, floor)`.
    #[cube]
    fn load_agree_scale_from_partials(
        partials: &Array<f32>,
        num_partials: usize,
        len_scalars: f32,
    ) -> f32 {
        let tid = UNIT_POS_X as usize;
        let mut smem = SharedMemory::<f32>::new(32usize);
        if tid < 32usize {
            let mut pv = f32::new(0.0f32);
            if tid < num_partials {
                pv = partials[num_partials + tid];
            }
            smem[tid] = pv;
        }
        sync_cube();
        #[unroll]
        for shift in 0..4u32 {
            let stride = comptime!(16usize >> shift);
            if tid < stride {
                smem[tid] = smem[tid] + smem[tid + stride];
            }
            sync_cube();
        }
        if tid == 0usize {
            let total_agree = smem[0] + smem[1];
            smem[0] = safe_cautious_scale(total_agree, len_scalars);
        }
        sync_cube();
        smem[0]
    }

    /// Stage-1B for large tensors (`len > 4096`) when `cautious == true`: reduces per-block
    /// agreement counts `u * g > 0.0` into `partials[num_partials .. 2 * num_partials]` (0 extra
    /// storage-buffer bindings on the downstream fused AdamW kernel).
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn cautious_agree_partials_w44d_kernel<N: Size>(
        grad: &Array<Vector<f32, N>>,
        m_in: &Array<Vector<f32, N>>,
        v_in: &Array<Vector<f32, N>>,
        partials: &mut Array<f32>,
        beta1: f32,
        one_minus_b1: f32,
        beta2: f32,
        one_minus_b2: f32,
        step_size: f32,
        inv_bc2: f32,
        eps: f32,
        max_norm: f32,
        len_vec: usize,
        num_blocks: usize,
        #[comptime] has_clip: bool,
        #[comptime] init_mv: bool,
    ) {
        let tid = UNIT_POS_X as usize;
        let block = CUBE_POS_X as usize;
        let stride = num_blocks * 256;

        let clip_scale = if comptime!(has_clip) {
            load_clip_scale_from_partials_mut(partials, num_blocks, max_norm)
        } else {
            f32::new(1.0f32)
        };

        let zero_v = Vector::<f32, N>::new(0.0f32);
        let clip_v = Vector::<f32, N>::new(clip_scale);
        let b1_v = Vector::<f32, N>::new(beta1);
        let omb1_v = Vector::<f32, N>::new(one_minus_b1);
        let b2_v = Vector::<f32, N>::new(beta2);
        let omb2_v = Vector::<f32, N>::new(one_minus_b2);
        let step_v = Vector::<f32, N>::new(step_size);
        let ibc2_v = Vector::<f32, N>::new(inv_bc2);
        let eps_v = Vector::<f32, N>::new(eps);

        let mut local_agree = 0.0f32;
        if comptime!(has_clip) {
            if clip_scale >= 0.0f32 {
                let mut i = block * 256 + tid;
                while i < len_vec {
                    let g = grad[i] * clip_v;
                    let m_new = if comptime!(init_mv) {
                        g * omb1_v
                    } else {
                        m_in[i] * b1_v + g * omb1_v
                    };
                    let v_new = if comptime!(init_mv) {
                        g * g * omb2_v
                    } else {
                        v_in[i] * b2_v + g * g * omb2_v
                    };
                    let denom = (v_new * ibc2_v).sqrt() + eps_v;
                    let u_raw = (m_new * step_v) / denom;
                    local_agree += vec_count_agree(u_raw, g);
                    i += stride;
                }
            }
        } else {
            let mut i = block * 256 + tid;
            while i < len_vec {
                let g_raw = grad[i];
                if vec_all_safe_grad(g_raw) {
                    let m_new = if comptime!(init_mv) {
                        g_raw * omb1_v
                    } else {
                        m_in[i] * b1_v + g_raw * omb1_v
                    };
                    let v_new = if comptime!(init_mv) {
                        g_raw * g_raw * omb2_v
                    } else {
                        v_in[i] * b2_v + g_raw * g_raw * omb2_v
                    };
                    let denom = (v_new * ibc2_v).sqrt() + eps_v;
                    let u_raw = (m_new * step_v) / denom;
                    local_agree += vec_count_agree(u_raw, g_raw);
                } else {
                    let m_v = if comptime!(init_mv) { zero_v } else { m_in[i] };
                    let v_v = if comptime!(init_mv) { zero_v } else { v_in[i] };
                    let vs = comptime!(g_raw.size());
                    #[unroll]
                    for k in 0..vs {
                        let gk = g_raw[k];
                        if is_safe_grad_f32(gk) {
                            let mk = if comptime!(init_mv) {
                                gk * one_minus_b1
                            } else {
                                m_v[k] * beta1 + gk * one_minus_b1
                            };
                            let vk = if comptime!(init_mv) {
                                gk * gk * one_minus_b2
                            } else {
                                v_v[k] * beta2 + gk * gk * one_minus_b2
                            };
                            let dk = (vk * inv_bc2).sqrt() + eps;
                            let uk = (mk * step_size) / dk;
                            if uk * gk > 0.0f32 {
                                local_agree += 1.0f32;
                            }
                        }
                    }
                }
                i += stride;
            }
        }
        let bsum = block_sum_256_to_lane0(local_agree);
        if tid == 0usize {
            partials[num_blocks + block] = bsum;
        }
    }

    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn fused_adamw_large_w44d_kernel<N: Size>(
        p_in: &Array<Vector<f32, N>>,
        grad: &Array<Vector<f32, N>>,
        m_in: &Array<Vector<f32, N>>,
        v_in: &Array<Vector<f32, N>>,
        partials: &Array<f32>,
        p_out: &mut Array<Vector<f32, N>>,
        m_out: &mut Array<Vector<f32, N>>,
        v_out: &mut Array<Vector<f32, N>>,
        beta1: f32,
        one_minus_b1: f32,
        beta2: f32,
        one_minus_b2: f32,
        step_size: f32,
        inv_bc2: f32,
        eps: f32,
        wd_scale: f32,
        max_norm: f32,
        num_partials: usize,
        len_vec: usize,
        #[comptime] has_clip: bool,
        #[comptime] init_mv: bool,
        #[comptime] cautious: bool,
        #[comptime] cautious_wd: bool,
    ) {
        let tid = UNIT_POS_X as usize;
        let idx = (CUBE_POS_X as usize) * 256 + tid;

        let clip_scale = if comptime!(has_clip) {
            load_clip_scale_from_partials(partials, num_partials, max_norm)
        } else {
            f32::new(1.0f32)
        };

        let zero_v = Vector::<f32, N>::new(0.0f32);
        let cautious_scale = if comptime!(cautious) {
            let len_scalars = (len_vec * comptime!(zero_v.size())) as f32;
            load_agree_scale_from_partials(partials, num_partials, len_scalars)
        } else {
            f32::new(1.0f32)
        };

        if idx >= len_vec {
            terminate!();
        }

        if comptime!(has_clip) {
            if clip_scale < 0.0f32 {
                p_out[idx] = p_in[idx];
                m_out[idx] = if comptime!(init_mv) { zero_v } else { m_in[idx] };
                v_out[idx] = if comptime!(init_mv) { zero_v } else { v_in[idx] };
                terminate!();
            }
            let g = grad[idx] * Vector::<f32, N>::new(clip_scale);
            let omb1_v = Vector::<f32, N>::new(one_minus_b1);
            let omb2_v = Vector::<f32, N>::new(one_minus_b2);
            let m_new = if comptime!(init_mv) {
                g * omb1_v
            } else {
                m_in[idx] * Vector::<f32, N>::new(beta1) + g * omb1_v
            };
            let v_new = if comptime!(init_mv) {
                g * g * omb2_v
            } else {
                v_in[idx] * Vector::<f32, N>::new(beta2) + g * g * omb2_v
            };
            let denom = (v_new * Vector::<f32, N>::new(inv_bc2)).sqrt() + Vector::<f32, N>::new(eps);
            let u_raw = (m_new * Vector::<f32, N>::new(step_size)) / denom;
            let p_new = apply_param_update_vec(
                p_in[idx],
                u_raw,
                g,
                wd_scale,
                cautious_scale,
                cautious,
                cautious_wd,
            );

            m_out[idx] = m_new;
            v_out[idx] = v_new;
            p_out[idx] = p_new;
        } else {
            let g_raw = grad[idx];
            if vec_all_safe_grad(g_raw) {
                let omb1_v = Vector::<f32, N>::new(one_minus_b1);
                let omb2_v = Vector::<f32, N>::new(one_minus_b2);
                let m_new = if comptime!(init_mv) {
                    g_raw * omb1_v
                } else {
                    m_in[idx] * Vector::<f32, N>::new(beta1) + g_raw * omb1_v
                };
                let v_new = if comptime!(init_mv) {
                    g_raw * g_raw * omb2_v
                } else {
                    v_in[idx] * Vector::<f32, N>::new(beta2) + g_raw * g_raw * omb2_v
                };
                let denom =
                    (v_new * Vector::<f32, N>::new(inv_bc2)).sqrt() + Vector::<f32, N>::new(eps);
                let u_raw = (m_new * Vector::<f32, N>::new(step_size)) / denom;
                let p_new = apply_param_update_vec(
                    p_in[idx],
                    u_raw,
                    g_raw,
                    wd_scale,
                    cautious_scale,
                    cautious,
                    cautious_wd,
                );

                m_out[idx] = m_new;
                v_out[idx] = v_new;
                p_out[idx] = p_new;
            } else {
                let mut p_v = p_in[idx];
                let mut m_v = if comptime!(init_mv) { zero_v } else { m_in[idx] };
                let mut v_v = if comptime!(init_mv) { zero_v } else { v_in[idx] };
                let vs = comptime!(g_raw.size());
                #[unroll]
                for k in 0..vs {
                    let gk = g_raw[k];
                    if is_safe_grad_f32(gk) {
                        let mk = if comptime!(init_mv) {
                            gk * one_minus_b1
                        } else {
                            m_v[k] * beta1 + gk * one_minus_b1
                        };
                        let vk = if comptime!(init_mv) {
                            gk * gk * one_minus_b2
                        } else {
                            v_v[k] * beta2 + gk * gk * one_minus_b2
                        };
                        let dk = (vk * inv_bc2).sqrt() + eps;
                        let uk = (mk * step_size) / dk;
                        p_v[k] = apply_param_update_scalar(
                            p_v[k],
                            uk,
                            gk,
                            wd_scale,
                            cautious_scale,
                            cautious,
                            cautious_wd,
                        );
                        m_v[k] = mk;
                        v_v[k] = vk;
                    }
                }
                m_out[idx] = m_v;
                v_out[idx] = v_v;
                p_out[idx] = p_v;
            }
        }
    }

    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn fused_adamw_large_ema_w44d_kernel<N: Size>(
        p_in: &Array<Vector<f32, N>>,
        grad: &Array<Vector<f32, N>>,
        m_in: &Array<Vector<f32, N>>,
        v_in: &Array<Vector<f32, N>>,
        ema_in: &Array<Vector<f32, N>>,
        partials: &Array<f32>,
        p_out: &mut Array<Vector<f32, N>>,
        m_out: &mut Array<Vector<f32, N>>,
        v_out: &mut Array<Vector<f32, N>>,
        ema_out: &mut Array<Vector<f32, N>>,
        beta1: f32,
        one_minus_b1: f32,
        beta2: f32,
        one_minus_b2: f32,
        step_size: f32,
        inv_bc2: f32,
        eps: f32,
        wd_scale: f32,
        max_norm: f32,
        ema_decay: f32,
        ema_one_minus: f32,
        num_partials: usize,
        len_vec: usize,
        #[comptime] has_clip: bool,
        #[comptime] init_mv: bool,
        #[comptime] cautious: bool,
        #[comptime] cautious_wd: bool,
    ) {
        let tid = UNIT_POS_X as usize;
        let idx = (CUBE_POS_X as usize) * 256 + tid;

        let clip_scale = if comptime!(has_clip) {
            load_clip_scale_from_partials(partials, num_partials, max_norm)
        } else {
            f32::new(1.0f32)
        };

        let zero_v = Vector::<f32, N>::new(0.0f32);
        let cautious_scale = if comptime!(cautious) {
            let len_scalars = (len_vec * comptime!(zero_v.size())) as f32;
            load_agree_scale_from_partials(partials, num_partials, len_scalars)
        } else {
            f32::new(1.0f32)
        };

        if idx >= len_vec {
            terminate!();
        }

        if comptime!(has_clip) {
            if clip_scale < 0.0f32 {
                p_out[idx] = p_in[idx];
                m_out[idx] = if comptime!(init_mv) { zero_v } else { m_in[idx] };
                v_out[idx] = if comptime!(init_mv) { zero_v } else { v_in[idx] };
                ema_out[idx] = ema_in[idx];
                terminate!();
            }
            let g = grad[idx] * Vector::<f32, N>::new(clip_scale);
            let omb1_v = Vector::<f32, N>::new(one_minus_b1);
            let omb2_v = Vector::<f32, N>::new(one_minus_b2);
            let m_new = if comptime!(init_mv) {
                g * omb1_v
            } else {
                m_in[idx] * Vector::<f32, N>::new(beta1) + g * omb1_v
            };
            let v_new = if comptime!(init_mv) {
                g * g * omb2_v
            } else {
                v_in[idx] * Vector::<f32, N>::new(beta2) + g * g * omb2_v
            };
            let denom = (v_new * Vector::<f32, N>::new(inv_bc2)).sqrt() + Vector::<f32, N>::new(eps);
            let u_raw = (m_new * Vector::<f32, N>::new(step_size)) / denom;
            let p_new = apply_param_update_vec(
                p_in[idx],
                u_raw,
                g,
                wd_scale,
                cautious_scale,
                cautious,
                cautious_wd,
            );
            let e_new = ema_in[idx] * Vector::<f32, N>::new(ema_decay)
                + p_new * Vector::<f32, N>::new(ema_one_minus);

            m_out[idx] = m_new;
            v_out[idx] = v_new;
            p_out[idx] = p_new;
            ema_out[idx] = e_new;
        } else {
            let g_raw = grad[idx];
            if vec_all_safe_grad(g_raw) {
                let omb1_v = Vector::<f32, N>::new(one_minus_b1);
                let omb2_v = Vector::<f32, N>::new(one_minus_b2);
                let m_new = if comptime!(init_mv) {
                    g_raw * omb1_v
                } else {
                    m_in[idx] * Vector::<f32, N>::new(beta1) + g_raw * omb1_v
                };
                let v_new = if comptime!(init_mv) {
                    g_raw * g_raw * omb2_v
                } else {
                    v_in[idx] * Vector::<f32, N>::new(beta2) + g_raw * g_raw * omb2_v
                };
                let denom =
                    (v_new * Vector::<f32, N>::new(inv_bc2)).sqrt() + Vector::<f32, N>::new(eps);
                let u_raw = (m_new * Vector::<f32, N>::new(step_size)) / denom;
                let p_new = apply_param_update_vec(
                    p_in[idx],
                    u_raw,
                    g_raw,
                    wd_scale,
                    cautious_scale,
                    cautious,
                    cautious_wd,
                );
                let e_new = ema_in[idx] * Vector::<f32, N>::new(ema_decay)
                    + p_new * Vector::<f32, N>::new(ema_one_minus);

                m_out[idx] = m_new;
                v_out[idx] = v_new;
                p_out[idx] = p_new;
                ema_out[idx] = e_new;
            } else {
                let mut p_v = p_in[idx];
                let mut m_v = if comptime!(init_mv) { zero_v } else { m_in[idx] };
                let mut v_v = if comptime!(init_mv) { zero_v } else { v_in[idx] };
                let mut e_v = ema_in[idx];
                let vs = comptime!(g_raw.size());
                #[unroll]
                for k in 0..vs {
                    let gk = g_raw[k];
                    if is_safe_grad_f32(gk) {
                        let mk = if comptime!(init_mv) {
                            gk * one_minus_b1
                        } else {
                            m_v[k] * beta1 + gk * one_minus_b1
                        };
                        let vk = if comptime!(init_mv) {
                            gk * gk * one_minus_b2
                        } else {
                            v_v[k] * beta2 + gk * gk * one_minus_b2
                        };
                        let dk = (vk * inv_bc2).sqrt() + eps;
                        let uk = (mk * step_size) / dk;
                        let pk = apply_param_update_scalar(
                            p_v[k],
                            uk,
                            gk,
                            wd_scale,
                            cautious_scale,
                            cautious,
                            cautious_wd,
                        );
                        p_v[k] = pk;
                        m_v[k] = mk;
                        v_v[k] = vk;
                        e_v[k] = e_v[k] * ema_decay + pk * ema_one_minus;
                    }
                }
                m_out[idx] = m_v;
                v_out[idx] = v_v;
                p_out[idx] = p_v;
                ema_out[idx] = e_v;
            }
        }
    }

    /// 256-thread portable shared-memory bitwise-OR reduction using caller-owned SMEM.
    #[cfg(feature = "gpu-cuda")]
    #[cube]
    fn block_or_256_broadcast_smem(smem: &mut SharedMemory<u32>, val: u32) -> u32 {
        let tid = UNIT_POS_X as usize;
        smem[tid] = val;
        sync_cube();
        #[unroll]
        for shift in 0..7u32 {
            let stride = comptime!(128usize >> shift);
            if tid < stride {
                smem[tid] = smem[tid] | smem[tid + stride];
            }
            sync_cube();
        }
        if tid == 0usize {
            smem[0] = smem[0] | smem[1];
        }
        sync_cube();
        let res = smem[0];
        sync_cube();
        res
    }

    /// 256-thread portable shared-memory binary tree sum using caller-owned SMEM.
    #[cfg(feature = "gpu-cuda")]
    #[cube]
    fn block_sum_256_broadcast_smem(smem: &mut SharedMemory<f32>, val: f32) -> f32 {
        let tid = UNIT_POS_X as usize;
        smem[tid] = val;
        sync_cube();
        #[unroll]
        for shift in 0..7u32 {
            let stride = comptime!(128usize >> shift);
            if tid < stride {
                smem[tid] = smem[tid] + smem[tid + stride];
            }
            sync_cube();
        }
        if tid == 0usize {
            smem[0] = smem[0] + smem[1];
        }
        sync_cube();
        let res = smem[0];
        sync_cube();
        res
    }

    /// Wave 36B / Wave 44D: Single-CTA AdamW slot body (no EMA) reusing caller-owned SMEM across grouped slots.
    #[cfg(feature = "gpu-cuda")]
    #[cube]
    #[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
    fn adamw_small_slot_body<N: Size>(
        p_in: &Array<Vector<f32, N>>,
        grad: &Array<Vector<f32, N>>,
        m_in: &Array<Vector<f32, N>>,
        v_in: &Array<Vector<f32, N>>,
        p_out: &mut Array<Vector<f32, N>>,
        m_out: &mut Array<Vector<f32, N>>,
        v_out: &mut Array<Vector<f32, N>>,
        smem_f32: &mut SharedMemory<f32>,
        smem_u32: &mut SharedMemory<u32>,
        beta1: f32,
        one_minus_b1: f32,
        beta2: f32,
        one_minus_b2: f32,
        step_size: f32,
        inv_bc2: f32,
        eps: f32,
        wd_scale: f32,
        max_norm: f32,
        len_vec: usize,
        #[comptime] has_clip: bool,
        #[comptime] init_mv: bool,
        #[comptime] cautious: bool,
        #[comptime] cautious_wd: bool,
    ) {
        let tid = UNIT_POS_X as usize;

        let clip_scale = if comptime!(has_clip) {
            let mut sq_vec = Vector::<f32, N>::new(0.0f32);
            let mut local_bad = 0u32;
            let mut i = tid;
            while i < len_vec {
                let g = grad[i];
                local_bad = local_bad | vec_any_non_finite_u32(g);
                sq_vec += g * g;
                i += 256;
            }
            let any_bad = block_or_256_broadcast_smem(smem_u32, local_bad);
            let norm_sq = block_sum_256_broadcast_smem(smem_f32, vec_sum_lanes(sq_vec));
            let mut sc = f32::new(-1.0f32);
            if any_bad == 0u32 {
                sc = safe_clip_scale(norm_sq, max_norm);
            }
            sc
        } else {
            f32::new(1.0f32)
        };

        let zero_v = Vector::<f32, N>::new(0.0f32);
        let clip_v = Vector::<f32, N>::new(clip_scale);
        let b1_v = Vector::<f32, N>::new(beta1);
        let omb1_v = Vector::<f32, N>::new(one_minus_b1);
        let b2_v = Vector::<f32, N>::new(beta2);
        let omb2_v = Vector::<f32, N>::new(one_minus_b2);
        let step_v = Vector::<f32, N>::new(step_size);
        let ibc2_v = Vector::<f32, N>::new(inv_bc2);
        let eps_v = Vector::<f32, N>::new(eps);

        let cautious_scale = if comptime!(cautious) {
            let mut local_agree = 0.0f32;
            if comptime!(has_clip) {
                if clip_scale >= 0.0f32 {
                    let mut i = tid;
                    while i < len_vec {
                        let g = grad[i] * clip_v;
                        let m_new = if comptime!(init_mv) {
                            g * omb1_v
                        } else {
                            m_in[i] * b1_v + g * omb1_v
                        };
                        let v_new = if comptime!(init_mv) {
                            g * g * omb2_v
                        } else {
                            v_in[i] * b2_v + g * g * omb2_v
                        };
                        let denom = (v_new * ibc2_v).sqrt() + eps_v;
                        let u_raw = (m_new * step_v) / denom;
                        local_agree += vec_count_agree(u_raw, g);
                        i += 256;
                    }
                }
            } else {
                let mut i = tid;
                while i < len_vec {
                    let g_raw = grad[i];
                    if vec_all_safe_grad(g_raw) {
                        let m_new = if comptime!(init_mv) {
                            g_raw * omb1_v
                        } else {
                            m_in[i] * b1_v + g_raw * omb1_v
                        };
                        let v_new = if comptime!(init_mv) {
                            g_raw * g_raw * omb2_v
                        } else {
                            v_in[i] * b2_v + g_raw * g_raw * omb2_v
                        };
                        let denom = (v_new * ibc2_v).sqrt() + eps_v;
                        let u_raw = (m_new * step_v) / denom;
                        local_agree += vec_count_agree(u_raw, g_raw);
                    } else {
                        let m_v = if comptime!(init_mv) { zero_v } else { m_in[i] };
                        let v_v = if comptime!(init_mv) { zero_v } else { v_in[i] };
                        let vs = comptime!(g_raw.size());
                        #[unroll]
                        for k in 0..vs {
                            let gk = g_raw[k];
                            if is_safe_grad_f32(gk) {
                                let mk = if comptime!(init_mv) {
                                    gk * one_minus_b1
                                } else {
                                    m_v[k] * beta1 + gk * one_minus_b1
                                };
                                let vk = if comptime!(init_mv) {
                                    gk * gk * one_minus_b2
                                } else {
                                    v_v[k] * beta2 + gk * gk * one_minus_b2
                                };
                                let dk = (vk * inv_bc2).sqrt() + eps;
                                let uk = (mk * step_size) / dk;
                                if uk * gk > 0.0f32 {
                                    local_agree += 1.0f32;
                                }
                            }
                        }
                    }
                    i += 256;
                }
            }
            let total_agree = block_sum_256_broadcast_smem(smem_f32, local_agree);
            let len_scalars = (len_vec * comptime!(zero_v.size())) as f32;
            safe_cautious_scale(total_agree, len_scalars)
        } else {
            f32::new(1.0f32)
        };

        if comptime!(has_clip) {
            if clip_scale < 0.0f32 {
                let mut i = tid;
                while i < len_vec {
                    p_out[i] = p_in[i];
                    m_out[i] = if comptime!(init_mv) { zero_v } else { m_in[i] };
                    v_out[i] = if comptime!(init_mv) { zero_v } else { v_in[i] };
                    i += 256;
                }
            } else {
                let mut i = tid;
                while i < len_vec {
                    let g = grad[i] * clip_v;
                    let m_new = if comptime!(init_mv) {
                        g * omb1_v
                    } else {
                        m_in[i] * b1_v + g * omb1_v
                    };
                    let v_new = if comptime!(init_mv) {
                        g * g * omb2_v
                    } else {
                        v_in[i] * b2_v + g * g * omb2_v
                    };
                    let denom = (v_new * ibc2_v).sqrt() + eps_v;
                    let u_raw = (m_new * step_v) / denom;
                    let p_new = apply_param_update_vec(
                        p_in[i],
                        u_raw,
                        g,
                        wd_scale,
                        cautious_scale,
                        cautious,
                        cautious_wd,
                    );
                    m_out[i] = m_new;
                    v_out[i] = v_new;
                    p_out[i] = p_new;
                    i += 256;
                }
            }
        } else {
            let mut i = tid;
            while i < len_vec {
                let g_raw = grad[i];
                if vec_all_safe_grad(g_raw) {
                    let m_new = if comptime!(init_mv) {
                        g_raw * omb1_v
                    } else {
                        m_in[i] * b1_v + g_raw * omb1_v
                    };
                    let v_new = if comptime!(init_mv) {
                        g_raw * g_raw * omb2_v
                    } else {
                        v_in[i] * b2_v + g_raw * g_raw * omb2_v
                    };
                    let denom = (v_new * ibc2_v).sqrt() + eps_v;
                    let u_raw = (m_new * step_v) / denom;
                    let p_new = apply_param_update_vec(
                        p_in[i],
                        u_raw,
                        g_raw,
                        wd_scale,
                        cautious_scale,
                        cautious,
                        cautious_wd,
                    );
                    m_out[i] = m_new;
                    v_out[i] = v_new;
                    p_out[i] = p_new;
                } else {
                    let mut p_v = p_in[i];
                    let mut m_v = if comptime!(init_mv) { zero_v } else { m_in[i] };
                    let mut v_v = if comptime!(init_mv) { zero_v } else { v_in[i] };
                    let vs = comptime!(g_raw.size());
                    #[unroll]
                    for k in 0..vs {
                        let gk = g_raw[k];
                        if is_safe_grad_f32(gk) {
                            let mk = if comptime!(init_mv) {
                                gk * one_minus_b1
                            } else {
                                m_v[k] * beta1 + gk * one_minus_b1
                            };
                            let vk = if comptime!(init_mv) {
                                gk * gk * one_minus_b2
                            } else {
                                v_v[k] * beta2 + gk * gk * one_minus_b2
                            };
                            let dk = (vk * inv_bc2).sqrt() + eps;
                            let uk = (mk * step_size) / dk;
                            p_v[k] = apply_param_update_scalar(
                                p_v[k],
                                uk,
                                gk,
                                wd_scale,
                                cautious_scale,
                                cautious,
                                cautious_wd,
                            );
                            m_v[k] = mk;
                            v_v[k] = vk;
                        }
                    }
                    m_out[i] = m_v;
                    v_out[i] = v_v;
                    p_out[i] = p_v;
                }
                i += 256;
            }
        }
    }

    /// Wave 36B / Wave 44D: Single-CTA AdamW+EMA slot body reusing caller-owned SMEM across grouped slots.
    #[cfg(feature = "gpu-cuda")]
    #[cube]
    #[allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
    fn adamw_small_ema_slot_body<N: Size>(
        p_in: &Array<Vector<f32, N>>,
        grad: &Array<Vector<f32, N>>,
        m_in: &Array<Vector<f32, N>>,
        v_in: &Array<Vector<f32, N>>,
        ema_in: &Array<Vector<f32, N>>,
        p_out: &mut Array<Vector<f32, N>>,
        m_out: &mut Array<Vector<f32, N>>,
        v_out: &mut Array<Vector<f32, N>>,
        ema_out: &mut Array<Vector<f32, N>>,
        smem_f32: &mut SharedMemory<f32>,
        smem_u32: &mut SharedMemory<u32>,
        beta1: f32,
        one_minus_b1: f32,
        beta2: f32,
        one_minus_b2: f32,
        step_size: f32,
        inv_bc2: f32,
        eps: f32,
        wd_scale: f32,
        max_norm: f32,
        ema_decay: f32,
        ema_one_minus: f32,
        len_vec: usize,
        #[comptime] has_clip: bool,
        #[comptime] init_mv: bool,
        #[comptime] cautious: bool,
        #[comptime] cautious_wd: bool,
    ) {
        let tid = UNIT_POS_X as usize;

        let clip_scale = if comptime!(has_clip) {
            let mut sq_vec = Vector::<f32, N>::new(0.0f32);
            let mut local_bad = 0u32;
            let mut i = tid;
            while i < len_vec {
                let g = grad[i];
                local_bad = local_bad | vec_any_non_finite_u32(g);
                sq_vec += g * g;
                i += 256;
            }
            let any_bad = block_or_256_broadcast_smem(smem_u32, local_bad);
            let norm_sq = block_sum_256_broadcast_smem(smem_f32, vec_sum_lanes(sq_vec));
            let mut sc = f32::new(-1.0f32);
            if any_bad == 0u32 {
                sc = safe_clip_scale(norm_sq, max_norm);
            }
            sc
        } else {
            f32::new(1.0f32)
        };

        let zero_v = Vector::<f32, N>::new(0.0f32);
        let clip_v = Vector::<f32, N>::new(clip_scale);
        let b1_v = Vector::<f32, N>::new(beta1);
        let omb1_v = Vector::<f32, N>::new(one_minus_b1);
        let b2_v = Vector::<f32, N>::new(beta2);
        let omb2_v = Vector::<f32, N>::new(one_minus_b2);
        let step_v = Vector::<f32, N>::new(step_size);
        let ibc2_v = Vector::<f32, N>::new(inv_bc2);
        let eps_v = Vector::<f32, N>::new(eps);
        let ed_v = Vector::<f32, N>::new(ema_decay);
        let eom_v = Vector::<f32, N>::new(ema_one_minus);

        let cautious_scale = if comptime!(cautious) {
            let mut local_agree = 0.0f32;
            if comptime!(has_clip) {
                if clip_scale >= 0.0f32 {
                    let mut i = tid;
                    while i < len_vec {
                        let g = grad[i] * clip_v;
                        let m_new = if comptime!(init_mv) {
                            g * omb1_v
                        } else {
                            m_in[i] * b1_v + g * omb1_v
                        };
                        let v_new = if comptime!(init_mv) {
                            g * g * omb2_v
                        } else {
                            v_in[i] * b2_v + g * g * omb2_v
                        };
                        let denom = (v_new * ibc2_v).sqrt() + eps_v;
                        let u_raw = (m_new * step_v) / denom;
                        local_agree += vec_count_agree(u_raw, g);
                        i += 256;
                    }
                }
            } else {
                let mut i = tid;
                while i < len_vec {
                    let g_raw = grad[i];
                    if vec_all_safe_grad(g_raw) {
                        let m_new = if comptime!(init_mv) {
                            g_raw * omb1_v
                        } else {
                            m_in[i] * b1_v + g_raw * omb1_v
                        };
                        let v_new = if comptime!(init_mv) {
                            g_raw * g_raw * omb2_v
                        } else {
                            v_in[i] * b2_v + g_raw * g_raw * omb2_v
                        };
                        let denom = (v_new * ibc2_v).sqrt() + eps_v;
                        let u_raw = (m_new * step_v) / denom;
                        local_agree += vec_count_agree(u_raw, g_raw);
                    } else {
                        let m_v = if comptime!(init_mv) { zero_v } else { m_in[i] };
                        let v_v = if comptime!(init_mv) { zero_v } else { v_in[i] };
                        let vs = comptime!(g_raw.size());
                        #[unroll]
                        for k in 0..vs {
                            let gk = g_raw[k];
                            if is_safe_grad_f32(gk) {
                                let mk = if comptime!(init_mv) {
                                    gk * one_minus_b1
                                } else {
                                    m_v[k] * beta1 + gk * one_minus_b1
                                };
                                let vk = if comptime!(init_mv) {
                                    gk * gk * one_minus_b2
                                } else {
                                    v_v[k] * beta2 + gk * gk * one_minus_b2
                                };
                                let dk = (vk * inv_bc2).sqrt() + eps;
                                let uk = (mk * step_size) / dk;
                                if uk * gk > 0.0f32 {
                                    local_agree += 1.0f32;
                                }
                            }
                        }
                    }
                    i += 256;
                }
            }
            let total_agree = block_sum_256_broadcast_smem(smem_f32, local_agree);
            let len_scalars = (len_vec * comptime!(zero_v.size())) as f32;
            safe_cautious_scale(total_agree, len_scalars)
        } else {
            f32::new(1.0f32)
        };

        if comptime!(has_clip) {
            if clip_scale < 0.0f32 {
                let mut i = tid;
                while i < len_vec {
                    p_out[i] = p_in[i];
                    m_out[i] = if comptime!(init_mv) { zero_v } else { m_in[i] };
                    v_out[i] = if comptime!(init_mv) { zero_v } else { v_in[i] };
                    ema_out[i] = ema_in[i];
                    i += 256;
                }
            } else {
                let mut i = tid;
                while i < len_vec {
                    let g = grad[i] * clip_v;
                    let m_new = if comptime!(init_mv) {
                        g * omb1_v
                    } else {
                        m_in[i] * b1_v + g * omb1_v
                    };
                    let v_new = if comptime!(init_mv) {
                        g * g * omb2_v
                    } else {
                        v_in[i] * b2_v + g * g * omb2_v
                    };
                    let denom = (v_new * ibc2_v).sqrt() + eps_v;
                    let u_raw = (m_new * step_v) / denom;
                    let p_new = apply_param_update_vec(
                        p_in[i],
                        u_raw,
                        g,
                        wd_scale,
                        cautious_scale,
                        cautious,
                        cautious_wd,
                    );
                    let e_new = ema_in[i] * ed_v + p_new * eom_v;
                    m_out[i] = m_new;
                    v_out[i] = v_new;
                    p_out[i] = p_new;
                    ema_out[i] = e_new;
                    i += 256;
                }
            }
        } else {
            let mut i = tid;
            while i < len_vec {
                let g_raw = grad[i];
                if vec_all_safe_grad(g_raw) {
                    let m_new = if comptime!(init_mv) {
                        g_raw * omb1_v
                    } else {
                        m_in[i] * b1_v + g_raw * omb1_v
                    };
                    let v_new = if comptime!(init_mv) {
                        g_raw * g_raw * omb2_v
                    } else {
                        v_in[i] * b2_v + g_raw * g_raw * omb2_v
                    };
                    let denom = (v_new * ibc2_v).sqrt() + eps_v;
                    let u_raw = (m_new * step_v) / denom;
                    let p_new = apply_param_update_vec(
                        p_in[i],
                        u_raw,
                        g_raw,
                        wd_scale,
                        cautious_scale,
                        cautious,
                        cautious_wd,
                    );
                    let e_new = ema_in[i] * ed_v + p_new * eom_v;
                    m_out[i] = m_new;
                    v_out[i] = v_new;
                    p_out[i] = p_new;
                    ema_out[i] = e_new;
                } else {
                    let mut p_v = p_in[i];
                    let mut m_v = if comptime!(init_mv) { zero_v } else { m_in[i] };
                    let mut v_v = if comptime!(init_mv) { zero_v } else { v_in[i] };
                    let mut e_v = ema_in[i];
                    let vs = comptime!(g_raw.size());
                    #[unroll]
                    for k in 0..vs {
                        let gk = g_raw[k];
                        if is_safe_grad_f32(gk) {
                            let mk = if comptime!(init_mv) {
                                gk * one_minus_b1
                            } else {
                                m_v[k] * beta1 + gk * one_minus_b1
                            };
                            let vk = if comptime!(init_mv) {
                                gk * gk * one_minus_b2
                            } else {
                                v_v[k] * beta2 + gk * gk * one_minus_b2
                            };
                            let dk = (vk * inv_bc2).sqrt() + eps;
                            let uk = (mk * step_size) / dk;
                            let pk = apply_param_update_scalar(
                                p_v[k],
                                uk,
                                gk,
                                wd_scale,
                                cautious_scale,
                                cautious,
                                cautious_wd,
                            );
                            p_v[k] = pk;
                            m_v[k] = mk;
                            v_v[k] = vk;
                            e_v[k] = e_v[k] * ema_decay + pk * ema_one_minus;
                        }
                    }
                    m_out[i] = m_v;
                    v_out[i] = v_v;
                    p_out[i] = p_v;
                    ema_out[i] = e_v;
                }
                i += 256;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 1C / 1D (Wave 36B / Wave 44D): Multi-Tensor Grouped Small-Tensor CUDA AdamW [+ EMA]
    // Launches `G` CTAs (`CubeCount::Static(G, 1, 1)`), 1 CTA (256 threads) per parameter.
    // Distinct `*_w44d_kernel` names avoid CubeCL 0.10.0 on-disk PTX cache collisions.
    // ------------------------------------------------------------------------

    #[cfg(feature = "gpu-cuda")]
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn fused_adamw_grouped_w44d_kernel<N: Size>(
        p_ins: &Sequence<Array<Vector<f32, N>>>,
        grads: &Sequence<Array<Vector<f32, N>>>,
        m_ins: &Sequence<Array<Vector<f32, N>>>,
        v_ins: &Sequence<Array<Vector<f32, N>>>,
        p_outs: &mut Sequence<Array<Vector<f32, N>>>,
        m_outs: &mut Sequence<Array<Vector<f32, N>>>,
        v_outs: &mut Sequence<Array<Vector<f32, N>>>,
        step_sizes: &Sequence<f32>,
        inv_bc2s: &Sequence<f32>,
        len_vecs: &Sequence<usize>,
        beta1: f32,
        one_minus_b1: f32,
        beta2: f32,
        one_minus_b2: f32,
        eps: f32,
        wd_scale: f32,
        max_norm: f32,
        #[comptime] num_slots: usize,
        #[comptime] has_clip: bool,
        #[comptime] init_mv: bool,
        #[comptime] cautious: bool,
        #[comptime] cautious_wd: bool,
    ) {
        let cta = CUBE_POS_X as usize;
        let mut smem_f32 = SharedMemory::<f32>::new(256usize);
        let mut smem_u32 = SharedMemory::<u32>::new(256usize);
        #[unroll]
        for slot in 0usize..num_slots {
            if cta == slot {
                adamw_small_slot_body(
                    p_ins.index(slot),
                    grads.index(slot),
                    m_ins.index(slot),
                    v_ins.index(slot),
                    p_outs.index_mut(slot),
                    m_outs.index_mut(slot),
                    v_outs.index_mut(slot),
                    &mut smem_f32,
                    &mut smem_u32,
                    beta1,
                    one_minus_b1,
                    beta2,
                    one_minus_b2,
                    *step_sizes.index(slot),
                    *inv_bc2s.index(slot),
                    eps,
                    wd_scale,
                    max_norm,
                    *len_vecs.index(slot),
                    has_clip,
                    init_mv,
                    cautious,
                    cautious_wd,
                );
                terminate!();
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[cube(launch_unchecked)]
    #[allow(clippy::too_many_arguments)]
    fn fused_adamw_grouped_ema_w44d_kernel<N: Size>(
        p_ins: &Sequence<Array<Vector<f32, N>>>,
        grads: &Sequence<Array<Vector<f32, N>>>,
        m_ins: &Sequence<Array<Vector<f32, N>>>,
        v_ins: &Sequence<Array<Vector<f32, N>>>,
        ema_ins: &Sequence<Array<Vector<f32, N>>>,
        p_outs: &mut Sequence<Array<Vector<f32, N>>>,
        m_outs: &mut Sequence<Array<Vector<f32, N>>>,
        v_outs: &mut Sequence<Array<Vector<f32, N>>>,
        ema_outs: &mut Sequence<Array<Vector<f32, N>>>,
        step_sizes: &Sequence<f32>,
        inv_bc2s: &Sequence<f32>,
        len_vecs: &Sequence<usize>,
        beta1: f32,
        one_minus_b1: f32,
        beta2: f32,
        one_minus_b2: f32,
        eps: f32,
        wd_scale: f32,
        max_norm: f32,
        ema_decay: f32,
        ema_one_minus: f32,
        #[comptime] num_slots: usize,
        #[comptime] has_clip: bool,
        #[comptime] init_mv: bool,
        #[comptime] cautious: bool,
        #[comptime] cautious_wd: bool,
    ) {
        let cta = CUBE_POS_X as usize;
        let mut smem_f32 = SharedMemory::<f32>::new(256usize);
        let mut smem_u32 = SharedMemory::<u32>::new(256usize);
        #[unroll]
        for slot in 0usize..num_slots {
            if cta == slot {
                adamw_small_ema_slot_body(
                    p_ins.index(slot),
                    grads.index(slot),
                    m_ins.index(slot),
                    v_ins.index(slot),
                    ema_ins.index(slot),
                    p_outs.index_mut(slot),
                    m_outs.index_mut(slot),
                    v_outs.index_mut(slot),
                    ema_outs.index_mut(slot),
                    &mut smem_f32,
                    &mut smem_u32,
                    beta1,
                    one_minus_b1,
                    beta2,
                    one_minus_b2,
                    *step_sizes.index(slot),
                    *inv_bc2s.index(slot),
                    eps,
                    wd_scale,
                    max_norm,
                    ema_decay,
                    ema_one_minus,
                    *len_vecs.index(slot),
                    has_clip,
                    init_mv,
                    cautious,
                    cautious_wd,
                );
                terminate!();
            }
        }
    }

    // ------------------------------------------------------------------------
    // Kernel 3: Standalone Fused EMA Update (used only when grad is None)
    // ------------------------------------------------------------------------

    #[cube(launch_unchecked)]
    fn fused_ema_only_kernel<N: Size>(
        ema_in: &Array<Vector<f32, N>>,
        p_in: &Array<Vector<f32, N>>,
        ema_out: &mut Array<Vector<f32, N>>,
        decay: f32,
        one_minus: f32,
        len_vec: usize,
    ) {
        let idx = ABSOLUTE_POS;
        if idx >= len_vec {
            terminate!();
        }
        ema_out[idx] =
            ema_in[idx] * Vector::<f32, N>::new(decay) + p_in[idx] * Vector::<f32, N>::new(one_minus);
    }

    // ------------------------------------------------------------------------
    // burn-fusion Operation<FusionCubeRuntime<R>> Wrappers
    // ------------------------------------------------------------------------

    #[derive(Debug)]
    struct FusedAdamWOp {
        p_in: TensorIr,
        grad: TensorIr,
        m_in: Option<TensorIr>,
        v_in: Option<TensorIr>,
        ema_in: Option<TensorIr>,
        p_out: TensorIr,
        m_out: TensorIr,
        v_out: TensorIr,
        ema_out: Option<TensorIr>,
        scalars: StepScalars,
    }

    impl<R: CubeRuntime> Operation<FusionCubeRuntime<R>> for FusedAdamWOp {
        fn execute(
            &self,
            handles: &mut HandleContainer<<InnerCube<R> as burn_ir::BackendIr>::Handle>,
        ) {
            let p_in = into_contiguous(handles.get_float_tensor::<InnerCube<R>>(&self.p_in));
            let grad = into_contiguous(handles.get_float_tensor::<InnerCube<R>>(&self.grad));
            let m_in = self
                .m_in
                .as_ref()
                .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCube<R>>(ir)));
            let v_in = self
                .v_in
                .as_ref()
                .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCube<R>>(ir)));
            let ema_in = self
                .ema_in
                .as_ref()
                .map(|ir| into_contiguous(handles.get_float_tensor::<InnerCube<R>>(ir)));

            let p_shape = self.p_out.shape.clone();
            let flat_shape = self.m_out.shape.clone();
            let len = p_shape.num_elements();

            assert_eq!(
                grad.meta.shape, p_in.meta.shape,
                "FusedAdamWOp: grad shape {:?} != param shape {:?}",
                grad.meta.shape, p_in.meta.shape
            );
            assert_eq!(
                grad.device, p_in.device,
                "FusedAdamWOp: grad device != param device"
            );
            assert_eq!(p_in.dtype, DType::F32, "FusedAdamWOp: param dtype must be F32");
            assert_eq!(grad.dtype, DType::F32, "FusedAdamWOp: grad dtype must be F32");
            for (name, st) in [("m_in", m_in.as_ref()), ("v_in", v_in.as_ref()), ("ema_in", ema_in.as_ref())] {
                if let Some(t) = st {
                    assert_eq!(
                        t.meta.shape.num_elements(),
                        len,
                        "FusedAdamWOp: {name} len {} != param len {len}",
                        t.meta.shape.num_elements()
                    );
                    assert_eq!(t.device, p_in.device, "FusedAdamWOp: {name} device mismatch");
                    assert_eq!(t.dtype, DType::F32, "FusedAdamWOp: {name} dtype must be F32");
                }
            }

            let p_out = empty_device_contiguous_dtype(
                p_in.client.clone(),
                p_in.device.clone(),
                p_shape,
                DType::F32,
            );
            let m_out = empty_device_contiguous_dtype(
                p_in.client.clone(),
                p_in.device.clone(),
                flat_shape.clone(),
                DType::F32,
            );
            let v_out = empty_device_contiguous_dtype(
                p_in.client.clone(),
                p_in.device.clone(),
                flat_shape.clone(),
                DType::F32,
            );
            let ema_out = self.ema_out.as_ref().map(|_| {
                empty_device_contiguous_dtype(
                    p_in.client.clone(),
                    p_in.device.clone(),
                    flat_shape,
                    DType::F32,
                )
            });

            if len > 0 {
                let vec_size = pick_vec_size(len);
                let len_vec = len / vec_size as usize;
                let init_mv = m_in.is_none() || v_in.is_none();
                let has_clip = self.scalars.max_grad_norm.is_some();
                let max_norm = self.scalars.max_grad_norm.unwrap_or(0.0).max(0.0);

                // Read-only dummy bindings are dead-code eliminated by `comptime!(init_mv)`.
                let m_ref = m_in.as_ref().unwrap_or(&grad);
                let v_ref = v_in.as_ref().unwrap_or(&grad);
                // When EMA is enabled on step 1 without prior EMA state, `ema_in` defaults to
                // `p_in` (pre-step weight), matching `V4GpuEma::new(init)` + `update`.
                let ema_ref = ema_in.as_ref().unwrap_or(&p_in);

                let s = self.scalars;
                let cube_dim = CubeDim::new_1d(256);

                if len <= SMALL_SINGLE_CTA_MAX_ELEMS {
                    let cube_count = CubeCount::Static(1, 1, 1);
                    if let (Some(ema_o), Some(eff_decay)) = (ema_out.as_ref(), s.ema_eff_decay) {
                        unsafe {
                            fused_adamw_small_ema_w44d_kernel::launch_unchecked(
                                &p_out.client,
                                cube_count,
                                cube_dim,
                                vec_size,
                                p_in.clone().into_array_arg(),
                                grad.clone().into_array_arg(),
                                m_ref.clone().into_array_arg(),
                                v_ref.clone().into_array_arg(),
                                ema_ref.clone().into_array_arg(),
                                p_out.clone().into_array_arg(),
                                m_out.clone().into_array_arg(),
                                v_out.clone().into_array_arg(),
                                ema_o.clone().into_array_arg(),
                                s.beta1,
                                s.one_minus_b1,
                                s.beta2,
                                s.one_minus_b2,
                                s.step_size,
                                s.inv_bc2,
                                s.eps,
                                s.wd_scale,
                                max_norm,
                                eff_decay,
                                1.0f32 - eff_decay,
                                len_vec,
                                has_clip,
                                init_mv,
                                s.cautious,
                                s.cautious_wd,
                            );
                        }
                    } else {
                        unsafe {
                            fused_adamw_small_w44d_kernel::launch_unchecked(
                                &p_out.client,
                                cube_count,
                                cube_dim,
                                vec_size,
                                p_in.clone().into_array_arg(),
                                grad.clone().into_array_arg(),
                                m_ref.clone().into_array_arg(),
                                v_ref.clone().into_array_arg(),
                                p_out.clone().into_array_arg(),
                                m_out.clone().into_array_arg(),
                                v_out.clone().into_array_arg(),
                                s.beta1,
                                s.one_minus_b1,
                                s.beta2,
                                s.one_minus_b2,
                                s.step_size,
                                s.inv_bc2,
                                s.eps,
                                s.wd_scale,
                                max_norm,
                                len_vec,
                                has_clip,
                                init_mv,
                                s.cautious,
                                s.cautious_wd,
                            );
                        }
                    }
                } else {
                    let (partials_buf, num_partials) = if has_clip || s.cautious {
                        let k = len_vec.div_ceil(256).clamp(1, MAX_NORM_PARTIAL_BLOCKS);
                        let partials_len = if s.cautious { k * 2 } else { k };
                        let partials = empty_device_contiguous_dtype(
                            p_in.client.clone(),
                            p_in.device.clone(),
                            Shape::from([partials_len]),
                            DType::F32,
                        );
                        if has_clip {
                            unsafe {
                                grad_norm_sq_partials_v2_kernel::launch_unchecked(
                                    &p_out.client,
                                    CubeCount::Static(k as u32, 1, 1),
                                    cube_dim,
                                    vec_size,
                                    grad.clone().into_array_arg(),
                                    partials.clone().into_array_arg(),
                                    len_vec,
                                    k,
                                );
                            }
                        }
                        if s.cautious {
                            unsafe {
                                cautious_agree_partials_w44d_kernel::launch_unchecked(
                                    &p_out.client,
                                    CubeCount::Static(k as u32, 1, 1),
                                    cube_dim,
                                    vec_size,
                                    grad.clone().into_array_arg(),
                                    m_ref.clone().into_array_arg(),
                                    v_ref.clone().into_array_arg(),
                                    partials.clone().into_array_arg(),
                                    s.beta1,
                                    s.one_minus_b1,
                                    s.beta2,
                                    s.one_minus_b2,
                                    s.step_size,
                                    s.inv_bc2,
                                    s.eps,
                                    max_norm,
                                    len_vec,
                                    k,
                                    has_clip,
                                    init_mv,
                                );
                            }
                        }
                        (partials, k)
                    } else {
                        // Dead-code eliminated by `comptime!(has_clip)` / `comptime!(cautious)`.
                        (p_in.clone(), 0usize)
                    };

                    let grid = CubeCount::Static(len_vec.div_ceil(256) as u32, 1, 1);
                    if let (Some(ema_o), Some(eff_decay)) = (ema_out.as_ref(), s.ema_eff_decay) {
                        unsafe {
                            fused_adamw_large_ema_w44d_kernel::launch_unchecked(
                                &p_out.client,
                                grid,
                                cube_dim,
                                vec_size,
                                p_in.clone().into_array_arg(),
                                grad.clone().into_array_arg(),
                                m_ref.clone().into_array_arg(),
                                v_ref.clone().into_array_arg(),
                                ema_ref.clone().into_array_arg(),
                                partials_buf.into_array_arg(),
                                p_out.clone().into_array_arg(),
                                m_out.clone().into_array_arg(),
                                v_out.clone().into_array_arg(),
                                ema_o.clone().into_array_arg(),
                                s.beta1,
                                s.one_minus_b1,
                                s.beta2,
                                s.one_minus_b2,
                                s.step_size,
                                s.inv_bc2,
                                s.eps,
                                s.wd_scale,
                                max_norm,
                                eff_decay,
                                1.0f32 - eff_decay,
                                num_partials,
                                len_vec,
                                has_clip,
                                init_mv,
                                s.cautious,
                                s.cautious_wd,
                            );
                        }
                    } else {
                        unsafe {
                            fused_adamw_large_w44d_kernel::launch_unchecked(
                                &p_out.client,
                                grid,
                                cube_dim,
                                vec_size,
                                p_in.clone().into_array_arg(),
                                grad.clone().into_array_arg(),
                                m_ref.clone().into_array_arg(),
                                v_ref.clone().into_array_arg(),
                                partials_buf.into_array_arg(),
                                p_out.clone().into_array_arg(),
                                m_out.clone().into_array_arg(),
                                v_out.clone().into_array_arg(),
                                s.beta1,
                                s.one_minus_b1,
                                s.beta2,
                                s.one_minus_b2,
                                s.step_size,
                                s.inv_bc2,
                                s.eps,
                                s.wd_scale,
                                max_norm,
                                num_partials,
                                len_vec,
                                has_clip,
                                init_mv,
                                s.cautious,
                                s.cautious_wd,
                            );
                        }
                    }
                }
            }

            handles.register_float_tensor::<InnerCube<R>>(&self.p_out.id, p_out);
            handles.register_float_tensor::<InnerCube<R>>(&self.m_out.id, m_out);
            handles.register_float_tensor::<InnerCube<R>>(&self.v_out.id, v_out);
            if let (Some(ema_ir), Some(ema_t)) = (self.ema_out.as_ref(), ema_out) {
                handles.register_float_tensor::<InnerCube<R>>(&ema_ir.id, ema_t);
            }
        }
    }

    #[derive(Debug)]
    struct FusedEmaOnlyOp {
        ema_in: TensorIr,
        p_in: TensorIr,
        ema_out: TensorIr,
        decay: f32,
    }

    impl<R: CubeRuntime> Operation<FusionCubeRuntime<R>> for FusedEmaOnlyOp {
        fn execute(
            &self,
            handles: &mut HandleContainer<<InnerCube<R> as burn_ir::BackendIr>::Handle>,
        ) {
            let ema_in = into_contiguous(handles.get_float_tensor::<InnerCube<R>>(&self.ema_in));
            let p_in = into_contiguous(handles.get_float_tensor::<InnerCube<R>>(&self.p_in));
            let shape = self.ema_out.shape.clone();
            let len = shape.num_elements();
            let ema_out = empty_device_contiguous_dtype(
                ema_in.client.clone(),
                ema_in.device.clone(),
                shape,
                DType::F32,
            );
            if len > 0 {
                let vec_size = pick_vec_size(len);
                let len_vec = len / vec_size as usize;
                let cube_dim = CubeDim::new_1d(256);
                let cube_count = CubeCount::Static(len_vec.div_ceil(256) as u32, 1, 1);
                unsafe {
                    fused_ema_only_kernel::launch_unchecked(
                        &ema_out.client,
                        cube_count,
                        cube_dim,
                        vec_size,
                        ema_in.into_array_arg(),
                        p_in.into_array_arg(),
                        ema_out.clone().into_array_arg(),
                        self.decay,
                        1.0f32 - self.decay,
                        len_vec,
                    );
                }
            }
            handles.register_float_tensor::<InnerCube<R>>(&self.ema_out.id, ema_out);
        }
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn step_param_cube<
        Inner: Backend,
        R: CubeRuntime,
        I: IntElement,
        BT: BoolElement,
        const D: usize,
    >(
        p: Tensor<Inner, D>,
        grad: Tensor<Inner, D>,
        m_in: Option<Tensor<Inner, 1>>,
        v_in: Option<Tensor<Inner, 1>>,
        ema_in: Option<Tensor<Inner, 1>>,
        scalars: StepScalars,
    ) -> (
        Tensor<Inner, D>,
        Tensor<Inner, 1>,
        Tensor<Inner, 1>,
        Option<Tensor<Inner, 1>>,
    ) {
        let p_c: Tensor<FusionCube<R, I, BT>, D> = try_cast(p).ok().unwrap();
        let g_c: Tensor<FusionCube<R, I, BT>, D> = try_cast(grad).ok().unwrap();
        let m_c: Option<Tensor<FusionCube<R, I, BT>, 1>> =
            m_in.map(|t| try_cast(t).ok().unwrap());
        let v_c: Option<Tensor<FusionCube<R, I, BT>, 1>> =
            v_in.map(|t| try_cast(t).ok().unwrap());
        let ema_c: Option<Tensor<FusionCube<R, I, BT>, 1>> =
            ema_in.map(|t| try_cast(t).ok().unwrap());

        let p_f: FusionTensor<FusionCubeRuntime<R>> = p_c.into_primitive().tensor();
        let g_f: FusionTensor<FusionCubeRuntime<R>> = g_c.into_primitive().tensor();
        let m_f: Option<FusionTensor<FusionCubeRuntime<R>>> =
            m_c.map(|t| t.into_primitive().tensor());
        let v_f: Option<FusionTensor<FusionCubeRuntime<R>>> =
            v_c.map(|t| t.into_primitive().tensor());
        let ema_f: Option<FusionTensor<FusionCubeRuntime<R>>> =
            ema_c.map(|t| t.into_primitive().tensor());

        let client = p_f.client.clone();
        let p_shape = p_f.shape.clone();
        let len = p_shape.num_elements();
        let flat_shape = Shape::from([len]);

        let mut streams = OperationStreams::default();
        streams.tensor(&p_f);
        streams.tensor(&g_f);
        if let Some(ref mf) = m_f {
            streams.tensor(mf);
        }
        if let Some(ref vf) = v_f {
            streams.tensor(vf);
        }
        if let Some(ref ef) = ema_f {
            streams.tensor(ef);
        }

        let p_ir = p_f.into_ir();
        let g_ir = g_f.into_ir();
        let m_ir = m_f.map(FusionTensor::into_ir);
        let v_ir = v_f.map(FusionTensor::into_ir);
        let ema_ir = ema_f.map(FusionTensor::into_ir);

        let mut in_irs = Vec::with_capacity(5);
        in_irs.push(p_ir.clone());
        in_irs.push(g_ir.clone());
        if let Some(ref ir) = m_ir {
            in_irs.push(ir.clone());
        }
        if let Some(ref ir) = v_ir {
            in_irs.push(ir.clone());
        }
        if let Some(ref ir) = ema_ir {
            in_irs.push(ir.clone());
        }

        let p_out_ir = TensorIr::uninit(client.create_empty_handle(), p_shape, DType::F32);
        let m_out_ir = TensorIr::uninit(client.create_empty_handle(), flat_shape.clone(), DType::F32);
        let v_out_ir = TensorIr::uninit(client.create_empty_handle(), flat_shape.clone(), DType::F32);
        let ema_out_ir = scalars
            .ema_eff_decay
            .map(|_| TensorIr::uninit(client.create_empty_handle(), flat_shape, DType::F32));

        let mut out_irs = Vec::with_capacity(4);
        out_irs.push(p_out_ir.clone());
        out_irs.push(m_out_ir.clone());
        out_irs.push(v_out_ir.clone());
        if let Some(ref ir) = ema_out_ir {
            out_irs.push(ir.clone());
        }

        let ir = OperationIr::Custom(CustomOpIr::new("v4_fused_adamw", &in_irs, &out_irs));
        let op = FusedAdamWOp {
            p_in: p_ir,
            grad: g_ir,
            m_in: m_ir,
            v_in: v_ir,
            ema_in: ema_ir,
            p_out: p_out_ir,
            m_out: m_out_ir,
            v_out: v_out_ir,
            ema_out: ema_out_ir,
            scalars,
        };

        let mut outs = client.register(streams, ir, op).into_iter();
        let p_out = Tensor::<FusionCube<R, I, BT>, D>::from_primitive(TensorPrimitive::Float(
            outs.next().unwrap(),
        ));
        let m_out = Tensor::<FusionCube<R, I, BT>, 1>::from_primitive(TensorPrimitive::Float(
            outs.next().unwrap(),
        ));
        let v_out = Tensor::<FusionCube<R, I, BT>, 1>::from_primitive(TensorPrimitive::Float(
            outs.next().unwrap(),
        ));
        let ema_out = scalars.ema_eff_decay.map(|_| {
            Tensor::<FusionCube<R, I, BT>, 1>::from_primitive(TensorPrimitive::Float(
                outs.next().unwrap(),
            ))
        });

        (
            try_cast(p_out).ok().unwrap(),
            try_cast(m_out).ok().unwrap(),
            try_cast(v_out).ok().unwrap(),
            ema_out.map(|t| try_cast(t).ok().unwrap()),
        )
    }

    pub(super) fn ema_only_cube<
        Inner: Backend,
        R: CubeRuntime,
        I: IntElement,
        BT: BoolElement,
        const D: usize,
    >(
        ema_in: Tensor<Inner, 1>,
        p: Tensor<Inner, D>,
        eff_decay: f32,
    ) -> Tensor<Inner, 1> {
        let ema_c: Tensor<FusionCube<R, I, BT>, 1> = try_cast(ema_in).ok().unwrap();
        let p_c: Tensor<FusionCube<R, I, BT>, D> = try_cast(p).ok().unwrap();
        let ema_f = ema_c.into_primitive().tensor();
        let p_f = p_c.into_primitive().tensor();

        let client = ema_f.client.clone();
        let shape = ema_f.shape.clone();
        let mut streams = OperationStreams::default();
        streams.tensor(&ema_f);
        streams.tensor(&p_f);

        let ema_ir = ema_f.into_ir();
        let p_ir = p_f.into_ir();
        let ema_out_ir = TensorIr::uninit(client.create_empty_handle(), shape, DType::F32);
        let ir = OperationIr::Custom(CustomOpIr::new(
            "v4_fused_ema_only",
            &[ema_ir.clone(), p_ir.clone()],
            core::slice::from_ref(&ema_out_ir),
        ));
        let op = FusedEmaOnlyOp {
            ema_in: ema_ir,
            p_in: p_ir,
            ema_out: ema_out_ir,
            decay: eff_decay,
        };
        let out = client.register(streams, ir, op).pop().unwrap();
        let out_t = Tensor::<FusionCube<R, I, BT>, 1>::from_primitive(TensorPrimitive::Float(out));
        try_cast(out_t).ok().unwrap()
    }

    #[cfg(feature = "gpu-cuda")]
    pub(super) struct GroupedParamEntry {
        pub slot_idx: usize,
        pub id: ParamId,
        pub dims: Vec<usize>,
        pub next_step: u64,
        pub p_f: FusionTensor<FusionCubeRuntime<CudaRuntime>>,
        pub g_f: FusionTensor<FusionCubeRuntime<CudaRuntime>>,
        pub m_f: Option<FusionTensor<FusionCubeRuntime<CudaRuntime>>>,
        pub v_f: Option<FusionTensor<FusionCubeRuntime<CudaRuntime>>>,
        pub ema_f: Option<FusionTensor<FusionCubeRuntime<CudaRuntime>>>,
        pub scalars: StepScalars,
    }

    #[cfg(feature = "gpu-cuda")]
    pub(super) struct GroupedParamResult {
        pub slot_idx: usize,
        pub id: ParamId,
        pub dims: Vec<usize>,
        pub next_step: u64,
        pub p_out_f: FusionTensor<FusionCubeRuntime<CudaRuntime>>,
        pub m_out: Tensor<Cuda, 1>,
        pub v_out: Tensor<Cuda, 1>,
        pub ema_out: Option<Tensor<Cuda, 1>>,
    }

    /// Single-parameter CUDA step directly on rank-erased `FusionTensor`s (zero `.reshape()` ops),
    /// returning `Err` if bindings or dtype require the generic Burn fallback.
    #[cfg(feature = "gpu-cuda")]
    #[inline]
    pub(super) fn inner_tensor_on_cuda_device<Inner: Backend>(
        t: &Tensor<Inner, 1>,
        expected: &burn_cuda::CudaDevice,
    ) -> bool {
        let dev = t.device();
        (&dev as &dyn Any)
            .downcast_ref::<burn_cuda::CudaDevice>()
            .is_some_and(|d| d == expected)
    }

    #[cfg(feature = "gpu-cuda")]
    #[allow(clippy::type_complexity, clippy::result_large_err)]
    pub(super) fn try_step_single_cuda_fusion<Inner: Backend>(
        p_f: FusionTensor<FusionCubeRuntime<CudaRuntime>>,
        g_f: FusionTensor<FusionCubeRuntime<CudaRuntime>>,
        m_in: Option<Tensor<Inner, 1>>,
        v_in: Option<Tensor<Inner, 1>>,
        ema_in: Option<Tensor<Inner, 1>>,
        scalars: StepScalars,
    ) -> Result<
        (
            FusionTensor<FusionCubeRuntime<CudaRuntime>>,
            Tensor<Inner, 1>,
            Tensor<Inner, 1>,
            Option<Tensor<Inner, 1>>,
        ),
        (
            FusionTensor<FusionCubeRuntime<CudaRuntime>>,
            Option<Tensor<Inner, 1>>,
            Option<Tensor<Inner, 1>>,
            Option<Tensor<Inner, 1>>,
        ),
    > {
        let p_shape = p_f.shape.clone();
        let len = p_shape.num_elements();
        let required = single_required_bindings(len, scalars.ema_eff_decay.is_some());
        let device = p_f.client.device().clone();
        if p_f.shape != g_f.shape
            || g_f.client.device() != &device
            || p_f.dtype != DType::F32
            || g_f.dtype != DType::F32
            || m_in.as_ref().is_some_and(|t| {
                t.dtype() != DType::F32
                    || t.dims() != [len]
                    || !inner_tensor_on_cuda_device(t, &device)
            })
            || v_in.as_ref().is_some_and(|t| {
                t.dtype() != DType::F32
                    || t.dims() != [len]
                    || !inner_tensor_on_cuda_device(t, &device)
            })
            || ema_in.as_ref().is_some_and(|t| {
                t.dtype() != DType::F32
                    || t.dims() != [len]
                    || !inner_tensor_on_cuda_device(t, &device)
            })
            || effective_max_bindings::<CudaRuntime>(&device) < required
        {
            return Err((g_f, m_in, v_in, ema_in));
        }

        let m_f = m_in.map(|t| {
            let tc: Tensor<Cuda, 1> = cast_exact(t);
            tc.into_primitive().tensor()
        });
        let v_f = v_in.map(|t| {
            let tc: Tensor<Cuda, 1> = cast_exact(t);
            tc.into_primitive().tensor()
        });
        let ema_f = ema_in.map(|t| {
            let tc: Tensor<Cuda, 1> = cast_exact(t);
            tc.into_primitive().tensor()
        });

        let client = p_f.client.clone();
        let flat_shape = Shape::from([len]);
        let mut streams = OperationStreams::default();
        streams.tensor(&p_f);
        streams.tensor(&g_f);
        if let Some(ref mf) = m_f {
            assert_eq!(
                mf.client.device(),
                &device,
                "single CUDA fusion moment m device mismatch"
            );
            streams.tensor(mf);
        }
        if let Some(ref vf) = v_f {
            assert_eq!(
                vf.client.device(),
                &device,
                "single CUDA fusion moment v device mismatch"
            );
            streams.tensor(vf);
        }
        if let Some(ref ef) = ema_f {
            assert_eq!(
                ef.client.device(),
                &device,
                "single CUDA fusion ema device mismatch"
            );
            streams.tensor(ef);
        }

        let p_ir = p_f.into_ir();
        let g_ir = g_f.into_ir();
        let m_ir = m_f.map(FusionTensor::into_ir);
        let v_ir = v_f.map(FusionTensor::into_ir);
        let ema_ir = ema_f.map(FusionTensor::into_ir);

        let mut in_irs = Vec::with_capacity(5);
        in_irs.push(p_ir.clone());
        in_irs.push(g_ir.clone());
        if let Some(ref ir) = m_ir {
            in_irs.push(ir.clone());
        }
        if let Some(ref ir) = v_ir {
            in_irs.push(ir.clone());
        }
        if let Some(ref ir) = ema_ir {
            in_irs.push(ir.clone());
        }

        let p_out_ir = TensorIr::uninit(client.create_empty_handle(), p_shape, DType::F32);
        let m_out_ir =
            TensorIr::uninit(client.create_empty_handle(), flat_shape.clone(), DType::F32);
        let v_out_ir =
            TensorIr::uninit(client.create_empty_handle(), flat_shape.clone(), DType::F32);
        let ema_out_ir = scalars
            .ema_eff_decay
            .map(|_| TensorIr::uninit(client.create_empty_handle(), flat_shape, DType::F32));

        let mut out_irs = Vec::with_capacity(4);
        out_irs.push(p_out_ir.clone());
        out_irs.push(m_out_ir.clone());
        out_irs.push(v_out_ir.clone());
        if let Some(ref ir) = ema_out_ir {
            out_irs.push(ir.clone());
        }

        let ir = OperationIr::Custom(CustomOpIr::new("v4_fused_adamw", &in_irs, &out_irs));
        let op = FusedAdamWOp {
            p_in: p_ir,
            grad: g_ir,
            m_in: m_ir,
            v_in: v_ir,
            ema_in: ema_ir,
            p_out: p_out_ir,
            m_out: m_out_ir,
            v_out: v_out_ir,
            ema_out: ema_out_ir,
            scalars,
        };

        let mut outs = client.register(streams, ir, op).into_iter();
        let p_out_f = outs.next().unwrap();
        let m_out = Tensor::<Cuda, 1>::from_primitive(TensorPrimitive::Float(outs.next().unwrap()));
        let v_out = Tensor::<Cuda, 1>::from_primitive(TensorPrimitive::Float(outs.next().unwrap()));
        let ema_out = scalars.ema_eff_decay.map(|_| {
            Tensor::<Cuda, 1>::from_primitive(TensorPrimitive::Float(outs.next().unwrap()))
        });
        Ok((
            p_out_f,
            cast_exact(m_out),
            cast_exact(v_out),
            ema_out.map(cast_exact),
        ))
    }

    #[cfg(feature = "gpu-cuda")]
    #[derive(Debug)]
    struct GroupedSlotIr {
        p_in: TensorIr,
        grad: TensorIr,
        m_in: Option<TensorIr>,
        v_in: Option<TensorIr>,
        ema_in: Option<TensorIr>,
        p_out: TensorIr,
        m_out: TensorIr,
        v_out: TensorIr,
        ema_out: Option<TensorIr>,
        step_size: f32,
        inv_bc2: f32,
    }

    #[cfg(feature = "gpu-cuda")]
    #[derive(Debug)]
    struct FusedAdamWGroupedOp {
        slots: Vec<GroupedSlotIr>,
        vec_size: VectorSize,
        init_mv: bool,
        beta1: f32,
        one_minus_b1: f32,
        beta2: f32,
        one_minus_b2: f32,
        eps: f32,
        wd_scale: f32,
        max_grad_norm: Option<f32>,
        ema_eff_decay: Option<f32>,
        cautious: bool,
        cautious_wd: bool,
    }

    #[cfg(all(test, feature = "gpu-cuda"))]
    pub(super) static CUDA_GROUPED_DISPATCH_COUNT: AtomicUsize = AtomicUsize::new(0);

    #[cfg(feature = "gpu-cuda")]
    impl Operation<FusionCubeRuntime<CudaRuntime>> for FusedAdamWGroupedOp {
        fn execute(
            &self,
            handles: &mut HandleContainer<<InnerCube<CudaRuntime> as burn_ir::BackendIr>::Handle>,
        ) {
            #[cfg(test)]
            CUDA_GROUPED_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
            let num_slots = self.slots.len();
            let mut p_ins_args = Vec::with_capacity(num_slots);
            let mut grads_args = Vec::with_capacity(num_slots);
            let mut m_ins_args = Vec::with_capacity(num_slots);
            let mut v_ins_args = Vec::with_capacity(num_slots);
            let mut ema_ins_args = Vec::with_capacity(num_slots);
            let mut p_outs_args = Vec::with_capacity(num_slots);
            let mut m_outs_args = Vec::with_capacity(num_slots);
            let mut v_outs_args = Vec::with_capacity(num_slots);
            let mut ema_outs_args = Vec::with_capacity(num_slots);
            let mut step_sizes_seq = SequenceArg::<CudaRuntime, f32>::new();
            let mut inv_bc2s_seq = SequenceArg::<CudaRuntime, f32>::new();
            let mut len_vecs_seq = SequenceArg::<CudaRuntime, usize>::new();

            let mut out_tensors = Vec::with_capacity(num_slots);
            let mut launch_client = None;

            for slot in &self.slots {
                let p_in =
                    into_contiguous(handles.get_float_tensor::<InnerCube<CudaRuntime>>(&slot.p_in));
                let grad =
                    into_contiguous(handles.get_float_tensor::<InnerCube<CudaRuntime>>(&slot.grad));
                let m_in = slot.m_in.as_ref().map(|ir| {
                    into_contiguous(handles.get_float_tensor::<InnerCube<CudaRuntime>>(ir))
                });
                let v_in = slot.v_in.as_ref().map(|ir| {
                    into_contiguous(handles.get_float_tensor::<InnerCube<CudaRuntime>>(ir))
                });
                let ema_in = slot.ema_in.as_ref().map(|ir| {
                    into_contiguous(handles.get_float_tensor::<InnerCube<CudaRuntime>>(ir))
                });

                if launch_client.is_none() {
                    launch_client = Some(p_in.client.clone());
                }
                let p_shape = slot.p_out.shape.clone();
                let flat_shape = slot.m_out.shape.clone();
                let len = p_shape.num_elements();
                assert_eq!(
                    grad.meta.shape, p_in.meta.shape,
                    "FusedAdamWGroupedOp: grad shape {:?} != param shape {:?}",
                    grad.meta.shape, p_in.meta.shape
                );
                assert_eq!(
                    grad.device, p_in.device,
                    "FusedAdamWGroupedOp: grad device != param device"
                );
                assert_eq!(p_in.dtype, DType::F32, "FusedAdamWGroupedOp: param dtype must be F32");
                assert_eq!(grad.dtype, DType::F32, "FusedAdamWGroupedOp: grad dtype must be F32");
                for (name, st) in [("m_in", m_in.as_ref()), ("v_in", v_in.as_ref()), ("ema_in", ema_in.as_ref())] {
                    if let Some(t) = st {
                        assert_eq!(
                            t.meta.shape.num_elements(),
                            len,
                            "FusedAdamWGroupedOp: {name} len {} != param len {len}",
                            t.meta.shape.num_elements()
                        );
                        assert_eq!(t.device, p_in.device, "FusedAdamWGroupedOp: {name} device mismatch");
                        assert_eq!(t.dtype, DType::F32, "FusedAdamWGroupedOp: {name} dtype must be F32");
                    }
                }
                let len_vec = len / self.vec_size;

                let p_out = empty_device_contiguous_dtype(
                    p_in.client.clone(),
                    p_in.device.clone(),
                    p_shape,
                    DType::F32,
                );
                let m_out = empty_device_contiguous_dtype(
                    p_in.client.clone(),
                    p_in.device.clone(),
                    flat_shape.clone(),
                    DType::F32,
                );
                let v_out = empty_device_contiguous_dtype(
                    p_in.client.clone(),
                    p_in.device.clone(),
                    flat_shape.clone(),
                    DType::F32,
                );
                let ema_out = slot.ema_out.as_ref().map(|_| {
                    empty_device_contiguous_dtype(
                        p_in.client.clone(),
                        p_in.device.clone(),
                        flat_shape,
                        DType::F32,
                    )
                });

                let m_ref = m_in.as_ref().unwrap_or(&grad);
                let v_ref = v_in.as_ref().unwrap_or(&grad);
                let ema_ref = ema_in.as_ref().unwrap_or(&p_in);

                p_ins_args.push(p_in.clone().into_array_arg());
                grads_args.push(grad.clone().into_array_arg());
                m_ins_args.push(m_ref.clone().into_array_arg());
                v_ins_args.push(v_ref.clone().into_array_arg());
                if self.ema_eff_decay.is_some() {
                    ema_ins_args.push(ema_ref.clone().into_array_arg());
                }

                p_outs_args.push(p_out.clone().into_array_arg());
                m_outs_args.push(m_out.clone().into_array_arg());
                v_outs_args.push(v_out.clone().into_array_arg());
                if let Some(ref eo) = ema_out {
                    ema_outs_args.push(eo.clone().into_array_arg());
                }

                step_sizes_seq.push(slot.step_size);
                inv_bc2s_seq.push(slot.inv_bc2);
                len_vecs_seq.push(len_vec);

                out_tensors.push((p_out, m_out, v_out, ema_out));
            }

            if let Some(client) = launch_client {
                let has_clip = self.max_grad_norm.is_some();
                let max_norm = self.max_grad_norm.unwrap_or(0.0).max(0.0);
                let cube_count = CubeCount::Static(num_slots as u32, 1, 1);
                let cube_dim = CubeDim::new_1d(256);

                if let Some(eff_decay) = self.ema_eff_decay {
                    unsafe {
                        fused_adamw_grouped_ema_w44d_kernel::launch_unchecked(
                            &client,
                            cube_count,
                            cube_dim,
                            self.vec_size,
                            p_ins_args.into_iter().collect(),
                            grads_args.into_iter().collect(),
                            m_ins_args.into_iter().collect(),
                            v_ins_args.into_iter().collect(),
                            ema_ins_args.into_iter().collect(),
                            p_outs_args.into_iter().collect(),
                            m_outs_args.into_iter().collect(),
                            v_outs_args.into_iter().collect(),
                            ema_outs_args.into_iter().collect(),
                            step_sizes_seq,
                            inv_bc2s_seq,
                            len_vecs_seq,
                            self.beta1,
                            self.one_minus_b1,
                            self.beta2,
                            self.one_minus_b2,
                            self.eps,
                            self.wd_scale,
                            max_norm,
                            eff_decay,
                            1.0f32 - eff_decay,
                            num_slots,
                            has_clip,
                            self.init_mv,
                            self.cautious,
                            self.cautious_wd,
                        );
                    }
                } else {
                    unsafe {
                        fused_adamw_grouped_w44d_kernel::launch_unchecked(
                            &client,
                            cube_count,
                            cube_dim,
                            self.vec_size,
                            p_ins_args.into_iter().collect(),
                            grads_args.into_iter().collect(),
                            m_ins_args.into_iter().collect(),
                            v_ins_args.into_iter().collect(),
                            p_outs_args.into_iter().collect(),
                            m_outs_args.into_iter().collect(),
                            v_outs_args.into_iter().collect(),
                            step_sizes_seq,
                            inv_bc2s_seq,
                            len_vecs_seq,
                            self.beta1,
                            self.one_minus_b1,
                            self.beta2,
                            self.one_minus_b2,
                            self.eps,
                            self.wd_scale,
                            max_norm,
                            num_slots,
                            has_clip,
                            self.init_mv,
                            self.cautious,
                            self.cautious_wd,
                        );
                    }
                }
            }

            for (slot, (p_out, m_out, v_out, ema_out)) in self.slots.iter().zip(out_tensors) {
                handles.register_float_tensor::<InnerCube<CudaRuntime>>(&slot.p_out.id, p_out);
                handles.register_float_tensor::<InnerCube<CudaRuntime>>(&slot.m_out.id, m_out);
                handles.register_float_tensor::<InnerCube<CudaRuntime>>(&slot.v_out.id, v_out);
                if let (Some(ema_ir), Some(ema_t)) = (slot.ema_out.as_ref(), ema_out) {
                    handles.register_float_tensor::<InnerCube<CudaRuntime>>(&ema_ir.id, ema_t);
                }
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    pub(super) fn step_grouped_cuda(
        chunk: Vec<GroupedParamEntry>,
        vec_size: VectorSize,
        init_mv: bool,
    ) -> Vec<GroupedParamResult> {
        let num_slots = chunk.len();
        debug_assert!(num_slots >= 2);
        let first_s = chunk[0].scalars;
        let has_ema = first_s.ema_eff_decay.is_some();

        let mut streams = OperationStreams::default();
        let mut in_irs = Vec::with_capacity(num_slots * if has_ema { 5 } else { 4 });
        let mut out_irs = Vec::with_capacity(num_slots * if has_ema { 4 } else { 3 });
        let mut slots = Vec::with_capacity(num_slots);
        let mut meta = Vec::with_capacity(num_slots);
        let mut client_opt = None;

        let group_device = chunk[0].p_f.client.device().clone();
        for item in chunk {
            let p_f = item.p_f;
            let g_f = item.g_f;
            let m_f = item.m_f;
            let v_f = item.v_f;
            let ema_f = item.ema_f;

            assert_eq!(
                p_f.client.device(),
                &group_device,
                "grouped CUDA fusion param device mismatch"
            );
            assert_eq!(
                g_f.client.device(),
                &group_device,
                "grouped CUDA fusion grad device mismatch"
            );
            let client = client_opt
                .get_or_insert_with(|| p_f.client.clone())
                .clone();
            let p_shape = p_f.shape.clone();
            let flat_shape = Shape::from([p_shape.num_elements()]);

            streams.tensor(&p_f);
            streams.tensor(&g_f);
            if let Some(ref mf) = m_f {
                assert_eq!(
                    mf.client.device(),
                    &group_device,
                    "grouped CUDA fusion moment m device mismatch"
                );
                streams.tensor(mf);
            }
            if let Some(ref vf) = v_f {
                assert_eq!(
                    vf.client.device(),
                    &group_device,
                    "grouped CUDA fusion moment v device mismatch"
                );
                streams.tensor(vf);
            }
            if let Some(ref ef) = ema_f {
                assert_eq!(
                    ef.client.device(),
                    &group_device,
                    "grouped CUDA fusion ema device mismatch"
                );
                streams.tensor(ef);
            }

            let p_ir = p_f.into_ir();
            let g_ir = g_f.into_ir();
            let m_ir = m_f.map(FusionTensor::into_ir);
            let v_ir = v_f.map(FusionTensor::into_ir);
            let ema_ir = ema_f.map(FusionTensor::into_ir);

            in_irs.push(p_ir.clone());
            in_irs.push(g_ir.clone());
            if let Some(ref ir) = m_ir {
                in_irs.push(ir.clone());
            }
            if let Some(ref ir) = v_ir {
                in_irs.push(ir.clone());
            }
            if let Some(ref ir) = ema_ir {
                in_irs.push(ir.clone());
            }

            let p_out_ir = TensorIr::uninit(client.create_empty_handle(), p_shape, DType::F32);
            let m_out_ir =
                TensorIr::uninit(client.create_empty_handle(), flat_shape.clone(), DType::F32);
            let v_out_ir =
                TensorIr::uninit(client.create_empty_handle(), flat_shape.clone(), DType::F32);
            let ema_out_ir = has_ema
                .then(|| TensorIr::uninit(client.create_empty_handle(), flat_shape, DType::F32));

            out_irs.push(p_out_ir.clone());
            out_irs.push(m_out_ir.clone());
            out_irs.push(v_out_ir.clone());
            if let Some(ref ir) = ema_out_ir {
                out_irs.push(ir.clone());
            }

            slots.push(GroupedSlotIr {
                p_in: p_ir,
                grad: g_ir,
                m_in: m_ir,
                v_in: v_ir,
                ema_in: ema_ir,
                p_out: p_out_ir,
                m_out: m_out_ir,
                v_out: v_out_ir,
                ema_out: ema_out_ir,
                step_size: item.scalars.step_size,
                inv_bc2: item.scalars.inv_bc2,
            });
            meta.push((item.slot_idx, item.id, item.dims, item.next_step));
        }

        let client = client_opt.expect("non-empty grouped chunk");
        let ir = OperationIr::Custom(CustomOpIr::new(
            "v4_fused_adamw_grouped_w36b",
            &in_irs,
            &out_irs,
        ));
        let op = FusedAdamWGroupedOp {
            slots,
            vec_size,
            init_mv,
            beta1: first_s.beta1,
            one_minus_b1: first_s.one_minus_b1,
            beta2: first_s.beta2,
            one_minus_b2: first_s.one_minus_b2,
            eps: first_s.eps,
            wd_scale: first_s.wd_scale,
            max_grad_norm: first_s.max_grad_norm,
            ema_eff_decay: first_s.ema_eff_decay,
            cautious: first_s.cautious,
            cautious_wd: first_s.cautious_wd,
        };

        let mut outs = client.register(streams, ir, op).into_iter();
        let mut results = Vec::with_capacity(num_slots);
        for (slot_idx, id, dims, next_step) in meta {
            let p_out_f = outs.next().unwrap();
            let m_out =
                Tensor::<Cuda, 1>::from_primitive(TensorPrimitive::Float(outs.next().unwrap()));
            let v_out =
                Tensor::<Cuda, 1>::from_primitive(TensorPrimitive::Float(outs.next().unwrap()));
            let ema_out = has_ema.then(|| {
                Tensor::<Cuda, 1>::from_primitive(TensorPrimitive::Float(outs.next().unwrap()))
            });
            results.push(GroupedParamResult {
                slot_idx,
                id,
                dims,
                next_step,
                p_out_f,
                m_out,
                v_out,
                ema_out,
            });
        }
        results
    }
}

// ============================================================================
// Tests & Synchronized RTX 5070 Ti A/B/C Benchmarks
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use burn_autodiff::Autodiff;
    use burn_core as burn;
    use burn_core::module::Param;
    #[cfg(any(feature = "burn-ndarray", feature = "gpu-cuda"))]
    use burn_core::tensor::Int;
    use burn_core::tensor::TensorData;
    use cortex_env::SplitMix64;

    #[cfg(any(feature = "burn-ndarray", feature = "gpu-cuda"))]
    use crate::v4_burn::{V4GpuEma, V4Model, masked_t2_kl_loss};
    #[cfg(any(feature = "burn-ndarray", feature = "gpu-cuda"))]
    use crate::v4_config::{PAIR_JOINT_COUNT_TACTICAL, V4Config};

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

    /// Exact CPU FP64/FP32 scalar reference for one parameter step (clip + AdamW + optional C-AdamW/CWD + optional EMA).
    #[allow(clippy::too_many_arguments)]
    fn cpu_ref_adamw_step(
        p: &mut [f32],
        g: &[f32],
        m: &mut [f32],
        v: &mut [f32],
        ema: Option<&mut [f32]>,
        cfg: &V4FusedAdamWConfig,
        lr: f64,
        next_step: u64,
        ema_eff_decay: Option<f32>,
    ) {
        let s = StepScalars::new(cfg, lr, next_step, ema_eff_decay);
        let clip_scale = if let Some(max_norm) = s.max_grad_norm {
            let norm_sq: f64 = g.iter().map(|&x| (x as f64) * (x as f64)).sum();
            ((max_norm.max(0.0) as f64) / (norm_sq + CLIP_NORM_SQ_EPS as f64).sqrt()).min(1.0)
                as f32
        } else {
            1.0f32
        };

        let mut u_buf = vec![0.0f32; p.len()];
        let mut g_buf = vec![0.0f32; p.len()];
        let mut agree_count = 0usize;
        for i in 0..p.len() {
            let gi = g[i] * clip_scale;
            m[i] = m[i] * s.beta1 + gi * s.one_minus_b1;
            v[i] = v[i] * s.beta2 + gi * gi * s.one_minus_b2;
            let denom = (v[i] * s.inv_bc2).sqrt() + s.eps;
            let u = (m[i] * s.step_size) / denom;
            u_buf[i] = u;
            g_buf[i] = gi;
            if s.cautious && u * gi > 0.0f32 {
                agree_count += 1;
            }
        }
        let cautious_scale = if s.cautious {
            let frac = (agree_count as f32 / (p.len().max(1) as f32)).max(CAUTIOUS_AGREE_FLOOR);
            1.0f32 / frac
        } else {
            1.0f32
        };

        let mut ema_opt = ema;
        for i in 0..p.len() {
            let u = u_buf[i];
            let gi = g_buf[i];
            let p_dec = if s.cautious_wd {
                if u * p[i] >= 0.0f32 {
                    p[i] * s.wd_scale
                } else {
                    p[i]
                }
            } else {
                p[i] * s.wd_scale
            };
            let u_eff = if s.cautious {
                if u * gi > 0.0f32 {
                    u * cautious_scale
                } else {
                    0.0f32
                }
            } else {
                u
            };
            p[i] = p_dec - u_eff;
            if let (Some(e), Some(ed)) = (ema_opt.as_deref_mut(), ema_eff_decay) {
                e[i] = e[i] * ed + p[i] * (1.0 - ed);
            }
        }
    }

    #[derive(burn_core::module::Module, Debug)]
    struct DummyParamModule<B: Backend> {
        w: Param<Tensor<B, 1>>,
        frozen: Param<Tensor<B, 1>>,
    }

    struct MapGradProvider<Inner: Backend> {
        map: HashMap<ParamId, Tensor<Inner, 1>>,
    }

    impl<B: AutodiffBackend> GradProvider<B> for MapGradProvider<B::InnerBackend> {
        fn take_grad<const D: usize>(
            &mut self,
            id: ParamId,
            tensor: &Tensor<B, D>,
        ) -> Option<Tensor<B::InnerBackend, D>> {
            let dims = tensor.dims();
            self.map.remove(&id).map(|g| g.reshape(dims))
        }
    }

    fn verify_scalar_lengths_and_edge_cases<B: AutodiffBackend>(device: &B::Device, tol: f32) {
        // Test small (<= 4096) & large (> 4096), multiples of 4, 2, and odd tails, active/inactive
        // clipping, zero gradient, missing gradient preservation, weight decay, and checkpointing.
        let lengths = [1usize, 2, 3, 63, 256, 4096, 4097, 5003, 16384];
        for (li, &len) in lengths.iter().enumerate() {
            for &clip_opt in &[Some(0.5f32), Some(1000.0f32), None] {
                let cfg = V4FusedAdamWConfig::new()
                    .with_beta1(0.9)
                    .with_beta2(0.999)
                    .with_eps(1e-8)
                    .with_weight_decay(1e-2)
                    .with_max_grad_norm(clip_opt)
                    .with_ema_decay(Some(0.95));

                let init_w = rand_vec(len, 100 + li as u64, 0.5);
                let init_f = rand_vec(7, 200 + li as u64, 0.5);

                let mut model = DummyParamModule::<B> {
                    w: Param::from_tensor(
                        Tensor::<B, 1>::from_data(TensorData::new(init_w.clone(), [len]), device)
                            .require_grad(),
                    ),
                    frozen: Param::from_tensor(
                        Tensor::<B, 1>::from_data(TensorData::new(init_f.clone(), [7]), device)
                            .require_grad(),
                    ),
                };
                let mut optim = cfg.init::<B>();

                let mut ref_p = init_w.clone();
                let mut ref_m = vec![0.0f32; len];
                let mut ref_v = vec![0.0f32; len];
                let mut ref_ema = init_w.clone();
                let mut ema_steps = 0u64;

                let lr = 3e-3f64;
                for step in 1..=5u64 {
                    // Step 3 uses all-zero gradient to verify zero NaN under L2 clipping.
                    let g_vec = if step == 3 {
                        vec![0.0f32; len]
                    } else {
                        rand_vec(len, 1000 * step + li as u64, if step == 2 { 5.0 } else { 0.2 })
                    };
                    let mut gp = MapGradProvider::<B::InnerBackend> {
                        map: HashMap::new(),
                    };
                    gp.map.insert(
                        model.w.id,
                        Tensor::<B::InnerBackend, 1>::from_data(
                            TensorData::new(g_vec.clone(), [len]),
                            device,
                        ),
                    );
                    // Intentionally omit `model.frozen.id` on every step.
                    model = optim.step_with(lr, model, &mut gp);

                    ema_steps += 1;
                    let eff_decay = 0.95f32.min((1.0 + ema_steps as f32) / (10.0 + ema_steps as f32));
                    cpu_ref_adamw_step(
                        &mut ref_p,
                        &g_vec,
                        &mut ref_m,
                        &mut ref_v,
                        Some(&mut ref_ema),
                        &cfg,
                        lr,
                        step,
                        Some(eff_decay),
                    );

                    assert_eq!(optim.param_step(model.w.id), step);
                    assert_eq!(optim.param_step(model.frozen.id), 0);
                    assert_eq!(optim.ema_steps(), step);
                }

                let got_p = model.w.val().inner().into_data().to_vec::<f32>().unwrap();
                let got_f = model
                    .frozen
                    .val()
                    .inner()
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                let snap = optim.state_snapshot(model.w.id).expect("state snapshot");
                let p_err = max_abs_diff(&got_p, &ref_p);
                let m_err = max_abs_diff(&snap.m, &ref_m);
                let v_err = max_abs_diff(&snap.v, &ref_v);
                let e_err = max_abs_diff(snap.ema.as_ref().unwrap(), &ref_ema);
                let f_err = max_abs_diff(&got_f, &init_f);
                assert!(
                    p_err < tol && m_err < tol && v_err < tol && e_err < tol && f_err == 0.0,
                    "len={len} clip={clip_opt:?} errs: p={p_err:.2e} m={m_err:.2e} v={v_err:.2e} ema={e_err:.2e} frozen={f_err:.2e}"
                );

                // Checkpoint roundtrip onto a brand-new module with fresh ParamIds.
                let ckpt = optim.export_checkpoint(&model);
                let model2 = DummyParamModule::<B> {
                    w: Param::from_tensor(
                        Tensor::<B, 1>::from_data(TensorData::new(got_p.clone(), [len]), device)
                            .require_grad(),
                    ),
                    frozen: Param::from_tensor(
                        Tensor::<B, 1>::from_data(TensorData::new(init_f.clone(), [7]), device)
                            .require_grad(),
                    ),
                };
                let mut optim2 = cfg.init::<B>();
                optim2.load_checkpoint(&model2, &ckpt, device).expect("load ckpt");
                assert_eq!(optim2.param_step(model2.w.id), 5);
                assert_eq!(optim2.param_step(model2.frozen.id), 0);
                assert_eq!(optim2.ema_steps(), 5);
                let ema_applied = optim2.update_ema_into(model2.valid());
                let ema_got = ema_applied.w.val().into_data().to_vec::<f32>().unwrap();
                assert!(max_abs_diff(&ema_got, &ref_ema) < tol);
            }
        }
    }

    fn verify_non_finite_grad_guards<B: AutodiffBackend>(device: &B::Device, tol: f32) {
        // Covers both small (single-workgroup, len <= 4096) and large (2-stage partials, len > 4096)
        // kernels, with and without EMA, with and without L2 grad clipping, across NaN, +Inf, -Inf,
        // overflow-to-Inf (1e30^2), and normal/zero finite gradients.
        for &len in &[32usize, 63, 16384] {
            for &clip_opt in &[Some(1.0f32), None] {
                for &ema_opt in &[Some(0.95f32), None] {
                    let cfg = V4FusedAdamWConfig::new()
                        .with_beta1(0.9)
                        .with_beta2(0.999)
                        .with_eps(1e-8)
                        .with_weight_decay(1e-2)
                        .with_max_grad_norm(clip_opt)
                        .with_ema_decay(ema_opt);

                    let init_w = rand_vec(len, 500 + len as u64, 0.5);
                    let mut model = DummyParamModule::<B> {
                        w: Param::from_tensor(
                            Tensor::<B, 1>::from_data(TensorData::new(init_w.clone(), [len]), device)
                                .require_grad(),
                        ),
                        frozen: Param::from_tensor(
                            Tensor::<B, 1>::from_data(TensorData::new(vec![1.0f32; 4], [4]), device)
                                .require_grad(),
                        ),
                    };
                    let mut optim = cfg.init::<B>();

                    // Step 1: normal finite step so m, v, and EMA are non-trivial.
                    let g_ok = rand_vec(len, 701 + len as u64, 0.25);
                    let mut gp = MapGradProvider::<B::InnerBackend> {
                        map: HashMap::new(),
                    };
                    gp.map.insert(
                        model.w.id,
                        Tensor::<B::InnerBackend, 1>::from_data(
                            TensorData::new(g_ok.clone(), [len]),
                            device,
                        ),
                    );
                    model = optim.step_with(3e-3, model, &mut gp);

                    let mut ref_p = init_w.clone();
                    let mut ref_m = vec![0.0f32; len];
                    let mut ref_v = vec![0.0f32; len];
                    let mut ref_ema = init_w.clone();
                    cpu_ref_adamw_step(
                        &mut ref_p,
                        &g_ok,
                        &mut ref_m,
                        &mut ref_v,
                        ema_opt.map(|_| ref_ema.as_mut_slice()),
                        &cfg,
                        3e-3,
                        1,
                        ema_opt.map(|d| d.min((1.0 + 1.0) / (10.0 + 1.0))),
                    );
                    let p_step1: Vec<f32> = model
                        .w
                        .val()
                        .into_data()
                        .convert::<f32>()
                        .to_vec()
                        .unwrap();
                    assert!(
                        max_abs_diff(&p_step1, &ref_p) < tol,
                        "step 1 parity failed len={len} clip={clip_opt:?} ema={ema_opt:?}"
                    );

                    let snapshot_p = p_step1;
                    let snapshot_ema: Option<Vec<f32>> = ema_opt.map(|_| {
                        optim.states[&model.w.id]
                            .ema
                            .as_ref()
                            .expect("ema state")
                            .clone()
                            .into_data()
                            .convert::<f32>()
                            .to_vec()
                            .unwrap()
                    });

                    // Inject NaN (single + all), +Inf, -Inf, and huge finite (1e20 -> g*g = +Inf).
                    let mut g_single_nan = vec![0.1f32; len];
                    g_single_nan[len / 2] = f32::NAN;
                    let g_all_nan = vec![f32::NAN; len];
                    let mut g_pos_inf = vec![0.1f32; len];
                    g_pos_inf[0] = f32::INFINITY;
                    let mut g_neg_inf = vec![0.1f32; len];
                    g_neg_inf[len - 1] = f32::NEG_INFINITY;
                    let mut g_overflow = vec![0.1f32; len];
                    g_overflow[1] = 1e20f32;

                    let bad_grads: [(&str, Vec<f32>, Option<usize>); 5] = [
                        ("single_nan", g_single_nan, Some(len / 2)),
                        ("all_nan", g_all_nan, None),
                        ("pos_inf", g_pos_inf, Some(0)),
                        ("neg_inf", g_neg_inf, Some(len - 1)),
                        ("overflow_inf", g_overflow, Some(1)),
                    ];

                    for (tag, g_bad, bad_idx) in bad_grads {
                        let before_p: Vec<f32> = model
                            .w
                            .val()
                            .into_data()
                            .convert::<f32>()
                            .to_vec()
                            .unwrap();
                        let before_ema: Option<Vec<f32>> = ema_opt.map(|_| {
                            optim.states[&model.w.id]
                                .ema
                                .as_ref()
                                .expect("ema state")
                                .clone()
                                .into_data()
                                .convert::<f32>()
                                .to_vec()
                                .unwrap()
                        });

                        let mut gp = MapGradProvider::<B::InnerBackend> {
                            map: HashMap::new(),
                        };
                        gp.map.insert(
                            model.w.id,
                            Tensor::<B::InnerBackend, 1>::from_data(
                                TensorData::new(g_bad, [len]),
                                device,
                            ),
                        );
                        model = optim.step_with(3e-3, model, &mut gp);

                        let after_p: Vec<f32> = model
                            .w
                            .val()
                            .into_data()
                            .convert::<f32>()
                            .to_vec()
                            .unwrap();
                        assert!(
                            after_p.iter().all(|v| v.is_finite()),
                            "non-finite weight after {tag} (len={len}, clip={clip_opt:?}, ema={ema_opt:?})"
                        );
                        if clip_opt.is_some() {
                            assert_eq!(
                                after_p, snapshot_p,
                                "clipped {tag} must leave all weights unchanged (len={len})"
                            );
                        } else if let Some(bi) = bad_idx {
                            assert_eq!(
                                after_p[bi], before_p[bi],
                                "unclipped {tag} must leave bad lane unchanged (len={len})"
                            );
                        } else {
                            assert_eq!(
                                after_p, before_p,
                                "unclipped all_nan must leave all weights unchanged (len={len})"
                            );
                        }

                        if let Some(ref snap_e) = snapshot_ema {
                            let after_e: Vec<f32> = optim.states[&model.w.id]
                                .ema
                                .as_ref()
                                .expect("ema state")
                                .clone()
                                .into_data()
                                .convert::<f32>()
                                .to_vec()
                                .unwrap();
                            assert!(
                                after_e.iter().all(|v| v.is_finite()),
                                "non-finite EMA after {tag} (len={len}, clip={clip_opt:?})"
                            );
                            if clip_opt.is_some() {
                                assert_eq!(
                                    after_e, *snap_e,
                                    "clipped {tag} must leave EMA unchanged (len={len})"
                                );
                            } else if let Some(bi) = bad_idx {
                                let prev_e = before_ema.as_ref().unwrap();
                                assert_eq!(
                                    after_e[bi], prev_e[bi],
                                    "unclipped {tag} must leave bad EMA lane unchanged (len={len})"
                                );
                            }
                        }
                    }

                    // Final all-zero gradient step must still succeed cleanly with finite outputs.
                    let mut gp = MapGradProvider::<B::InnerBackend> {
                        map: HashMap::new(),
                    };
                    gp.map.insert(
                        model.w.id,
                        Tensor::<B::InnerBackend, 1>::from_data(
                            TensorData::new(vec![0.0f32; len], [len]),
                            device,
                        ),
                    );
                    model = optim.step_with(3e-3, model, &mut gp);
                    let final_p: Vec<f32> = model
                        .w
                        .val()
                        .into_data()
                        .convert::<f32>()
                        .to_vec()
                        .unwrap();
                    assert!(
                        final_p.iter().all(|v| v.is_finite()),
                        "all-zero grad after non-finite steps must remain finite (len={len})"
                    );
                }
            }
        }
    }

    /// Verifies Cautious AdamW (`cautious`) and Cautious Weight Decay (`cautious_wd`) across all
    /// 4 `(cautious, cautious_wd)` combinations, small (`<= 4096`) and large (`> 4096`) tensors,
    /// odd/even/4-aligned lengths, clip on/off, EMA on/off, all-disagreeing gradients, zero grads,
    /// and non-finite/overflow guards, checking exact parity against both the CPU scalar reference
    /// AND the portable Burn fallback (`use_cubecl_fused(false)`).
    fn verify_cautious_and_cwd_parity<B: AutodiffBackend>(device: &B::Device, tol: f32) {
        let combos = [(false, false), (true, false), (false, true), (true, true)];
        let lengths = [3usize, 16, 63, 4096, 4097, 4098, 4100, 5003, 32768];

        for &(cautious, cautious_wd) in &combos {
            for (li, &len) in lengths.iter().enumerate() {
                for &clip_opt in &[Some(0.75f32), None] {
                    for &ema_opt in &[Some(0.95f32), None] {
                        let cfg = V4FusedAdamWConfig::new()
                            .with_beta1(0.9)
                            .with_beta2(0.999)
                            .with_eps(1e-8)
                            .with_weight_decay(0.05)
                            .with_max_grad_norm(clip_opt)
                            .with_ema_decay(ema_opt)
                            .with_cautious(cautious)
                            .with_cautious_wd(cautious_wd);

                        let init_w = rand_vec(len, 44_000 + li as u64, 0.8);
                        let make_mod = || DummyParamModule::<B> {
                            w: Param::from_tensor(
                                Tensor::<B, 1>::from_data(TensorData::new(init_w.clone(), [len]), device)
                                    .require_grad(),
                            ),
                            frozen: Param::from_tensor(
                                Tensor::<B, 1>::from_data(TensorData::new(vec![0.25f32; 4], [4]), device)
                                    .require_grad(),
                            ),
                        };

                        let mut m_fused = make_mod();
                        let mut m_burn = make_mod();
                        let mut o_fused = cfg.init::<B>().with_cubecl_fused(true);
                        let mut o_burn = cfg.init::<B>().with_cubecl_fused(false);

                        let mut ref_p = init_w.clone();
                        let mut ref_m = vec![0.0f32; len];
                        let mut ref_v = vec![0.0f32; len];
                        let mut ref_ema = init_w.clone();
                        let mut ema_steps = 0u64;

                        // Step 1: positive push establishes strong momentum `m > 0`.
                        // Step 2: reversed tiny negative grad (`-0.01`) so `m_new > 0` while `g < 0`
                        //         -> 100% DISAGREEMENT (`agree_frac == 0.0` -> exercises floor!).
                        // Step 3: mixed signs (~50% agree, ~50% disagree; exercises partial CWD too).
                        // Step 4: all-zero gradient (no NaN/Inf).
                        // Step 5: mixed random large gradient (triggers L2 clip when enabled).
                        let lr = 5e-3f64;
                        for step in 1..=5u64 {
                            let g_vec = match step {
                                1 => vec![1.0f32; len],
                                2 => vec![-0.01f32; len],
                                3 => (0..len)
                                    .map(|i| if i % 2 == 0 { 0.4f32 } else { -0.02f32 })
                                    .collect(),
                                4 => vec![0.0f32; len],
                                _ => rand_vec(len, 44_500 + li as u64, 3.0),
                            };
                            let gt = Tensor::<B::InnerBackend, 1>::from_data(
                                TensorData::new(g_vec.clone(), [len]),
                                device,
                            );
                            let mut gp_f = MapGradProvider::<B::InnerBackend> { map: HashMap::new() };
                            gp_f.map.insert(m_fused.w.id, gt.clone());
                            let mut gp_b = MapGradProvider::<B::InnerBackend> { map: HashMap::new() };
                            gp_b.map.insert(m_burn.w.id, gt);

                            m_fused = o_fused.step_with(lr, m_fused, &mut gp_f);
                            m_burn = o_burn.step_with(lr, m_burn, &mut gp_b);

                            let ema_eff = ema_opt.map(|d| {
                                ema_steps += 1;
                                d.min((1.0 + ema_steps as f32) / (10.0 + ema_steps as f32))
                            });
                            cpu_ref_adamw_step(
                                &mut ref_p,
                                &g_vec,
                                &mut ref_m,
                                &mut ref_v,
                                ema_opt.map(|_| ref_ema.as_mut_slice()),
                                &cfg,
                                lr,
                                step,
                                ema_eff,
                            );
                        }

                        let p_fused = m_fused.w.val().inner().into_data().to_vec::<f32>().unwrap();
                        let p_burn = m_burn.w.val().inner().into_data().to_vec::<f32>().unwrap();
                        assert!(p_fused.iter().all(|v| v.is_finite()));
                        assert!(p_burn.iter().all(|v| v.is_finite()));

                        let fb_err = max_abs_diff(&p_fused, &p_burn);
                        let ref_err = max_abs_diff(&p_fused, &ref_p);
                        assert!(
                            fb_err < tol && ref_err < tol,
                            "cautious={cautious} cwd={cautious_wd} len={len} clip={clip_opt:?} ema={ema_opt:?} fb_err={fb_err:.2e} ref_err={ref_err:.2e}"
                        );

                        let snap_f = o_fused.state_snapshot(m_fused.w.id).unwrap();
                        let snap_b = o_burn.state_snapshot(m_burn.w.id).unwrap();
                        assert!(max_abs_diff(&snap_f.m, &snap_b.m) < tol);
                        assert!(max_abs_diff(&snap_f.v, &snap_b.v) < tol);
                        assert!(max_abs_diff(&snap_f.m, &ref_m) < tol);
                        assert!(max_abs_diff(&snap_f.v, &ref_v) < tol);
                        if ema_opt.is_some() {
                            let ef = snap_f.ema.as_ref().unwrap();
                            let eb = snap_b.ema.as_ref().unwrap();
                            assert!(max_abs_diff(ef, eb) < tol);
                            assert!(max_abs_diff(ef, &ref_ema) < tol);
                        }

                        // Edge case: inject NaN, +Inf, and overflow (1e20) -> fused == burn fallback
                        // across `p`, `m`, `v`, AND `ema`, all strictly finite!
                        let mut g_bad = rand_vec(len, 44_999 + li as u64, 0.3);
                        g_bad[0] = f32::NAN;
                        if len > 1 {
                            g_bad[1] = f32::INFINITY;
                        }
                        if len > 2 {
                            g_bad[2] = 1e20f32;
                        }
                        let gt_bad = Tensor::<B::InnerBackend, 1>::from_data(
                            TensorData::new(g_bad, [len]),
                            device,
                        );
                        let mut gp_f = MapGradProvider::<B::InnerBackend> { map: HashMap::new() };
                        gp_f.map.insert(m_fused.w.id, gt_bad.clone());
                        let mut gp_b = MapGradProvider::<B::InnerBackend> { map: HashMap::new() };
                        gp_b.map.insert(m_burn.w.id, gt_bad);
                        m_fused = o_fused.step_with(lr, m_fused, &mut gp_f);
                        m_burn = o_burn.step_with(lr, m_burn, &mut gp_b);

                        let p_f_bad = m_fused.w.val().inner().into_data().to_vec::<f32>().unwrap();
                        let p_b_bad = m_burn.w.val().inner().into_data().to_vec::<f32>().unwrap();
                        assert!(p_f_bad.iter().all(|v| v.is_finite()));
                        assert!(p_b_bad.iter().all(|v| v.is_finite()));
                        let bad_err = max_abs_diff(&p_f_bad, &p_b_bad);
                        assert!(
                            bad_err < tol,
                            "bad-grad p parity cautious={cautious} cwd={cautious_wd} len={len} clip={clip_opt:?} err={bad_err:.2e}"
                        );
                        let bad_sf = o_fused.state_snapshot(m_fused.w.id).unwrap();
                        let bad_sb = o_burn.state_snapshot(m_burn.w.id).unwrap();
                        assert!(
                            max_abs_diff(&bad_sf.m, &bad_sb.m) < tol
                                && max_abs_diff(&bad_sf.v, &bad_sb.v) < tol,
                            "bad-grad m/v parity failed cautious={cautious} cwd={cautious_wd} len={len} clip={clip_opt:?}"
                        );
                        if ema_opt.is_some() {
                            let ef = bad_sf.ema.as_ref().unwrap();
                            let eb = bad_sb.ema.as_ref().unwrap();
                            assert!(
                                max_abs_diff(ef, eb) < tol,
                                "bad-grad ema parity failed cautious={cautious} cwd={cautious_wd} len={len} clip={clip_opt:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[derive(burn_core::module::Module, Debug)]
    struct EightParamModule<B: Backend> {
        p0: Param<Tensor<B, 1>>,
        p1: Param<Tensor<B, 1>>,
        p2: Param<Tensor<B, 1>>,
        p3: Param<Tensor<B, 1>>,
        p4: Param<Tensor<B, 1>>,
        p5: Param<Tensor<B, 1>>,
        p6: Param<Tensor<B, 1>>,
        p7: Param<Tensor<B, 1>>,
    }

    impl<B: Backend> EightParamModule<B> {
        fn params(&self) -> [&Param<Tensor<B, 1>>; 8] {
            [
                &self.p0, &self.p1, &self.p2, &self.p3, &self.p4, &self.p5, &self.p6, &self.p7,
            ]
        }
    }

    /// Exercises 8 active same-bucket parameters simultaneously so grouped `G=8` CUDA dispatch
    /// genuinely executes across `vec_size ∈ {4, 2, 1}`, all 4 `(cautious, cautious_wd)` combos,
    /// clip/EMA toggles, and poisoned gradients (`p`, `m`, `v`, `ema` parity).
    fn verify_grouped_g8_cautious_and_cwd_parity<B: AutodiffBackend>(
        device: &B::Device,
        tol: f32,
    ) {
        let buckets: &[(&str, [usize; 8])] = &[
            ("vec4", [4, 8, 16, 32, 64, 128, 256, 512]),
            ("vec2", [2, 6, 10, 14, 18, 22, 26, 30]),
            ("vec1", [1, 3, 5, 7, 9, 11, 13, 15]),
        ];
        let combos = [(false, false), (true, false), (false, true), (true, true)];

        for &(btag, lens) in buckets {
            for &(cautious, cautious_wd) in &combos {
                for &clip_opt in &[Some(0.75f32), None] {
                    for &ema_opt in &[Some(0.95f32), None] {
                        let cfg = V4FusedAdamWConfig::new()
                            .with_beta1(0.9)
                            .with_beta2(0.999)
                            .with_eps(1e-8)
                            .with_weight_decay(0.05)
                            .with_max_grad_norm(clip_opt)
                            .with_ema_decay(ema_opt)
                            .with_cautious(cautious)
                            .with_cautious_wd(cautious_wd);

                        let inits: Vec<Vec<f32>> = lens
                            .iter()
                            .enumerate()
                            .map(|(i, &l)| rand_vec(l, 45_100 + i as u64, 0.8))
                            .collect();
                        let make_mod = || {
                            let mk = |i: usize| {
                                Param::from_tensor(
                                    Tensor::<B, 1>::from_data(
                                        TensorData::new(inits[i].clone(), [lens[i]]),
                                        device,
                                    )
                                    .require_grad(),
                                )
                            };
                            EightParamModule::<B> {
                                p0: mk(0),
                                p1: mk(1),
                                p2: mk(2),
                                p3: mk(3),
                                p4: mk(4),
                                p5: mk(5),
                                p6: mk(6),
                                p7: mk(7),
                            }
                        };

                        let mut m_fused = make_mod();
                        let mut m_burn = make_mod();
                        let mut o_fused = cfg.init::<B>().with_cubecl_fused(true);
                        let mut o_burn = cfg.init::<B>().with_cubecl_fused(false);

                        let lr = 5e-3f64;
                        for step in 1..=4u64 {
                            let mut gp_f = MapGradProvider::<B::InnerBackend> { map: HashMap::new() };
                            let mut gp_b = MapGradProvider::<B::InnerBackend> { map: HashMap::new() };
                            let pf = m_fused.params();
                            let pb = m_burn.params();
                            for i in 0..8 {
                                let len = lens[i];
                                let mut g_vec = match step {
                                    1 => vec![0.8f32; len],
                                    2 => vec![-0.01f32; len],
                                    3 => rand_vec(len, 45_200 + i as u64, 2.5),
                                    _ => {
                                        let mut g = rand_vec(len, 45_300 + i as u64, 0.3);
                                        if i % 2 == 0 {
                                            g[0] = f32::NAN;
                                            if len > 1 {
                                                g[1] = f32::INFINITY;
                                            }
                                            if len > 2 {
                                                g[2] = 1e20f32;
                                            }
                                        }
                                        g
                                    }
                                };
                                if step == 2 && i == 7 {
                                    g_vec.fill(0.0);
                                }
                                let gt = Tensor::<B::InnerBackend, 1>::from_data(
                                    TensorData::new(g_vec, [len]),
                                    device,
                                );
                                gp_f.map.insert(pf[i].id, gt.clone());
                                gp_b.map.insert(pb[i].id, gt);
                            }
                            m_fused = o_fused.step_with(lr, m_fused, &mut gp_f);
                            m_burn = o_burn.step_with(lr, m_burn, &mut gp_b);
                        }

                        let pf = m_fused.params();
                        let pb = m_burn.params();
                        for i in 0..8 {
                            let vf = pf[i].val().inner().into_data().to_vec::<f32>().unwrap();
                            let vb = pb[i].val().inner().into_data().to_vec::<f32>().unwrap();
                            assert!(
                                max_abs_diff(&vf, &vb) < tol,
                                "G=8 {btag} slot={i} cautious={cautious} cwd={cautious_wd} clip={clip_opt:?} ema={ema_opt:?} p mismatch"
                            );
                            let sf = o_fused.state_snapshot(pf[i].id).unwrap();
                            let sb = o_burn.state_snapshot(pb[i].id).unwrap();
                            assert!(
                                max_abs_diff(&sf.m, &sb.m) < tol
                                    && max_abs_diff(&sf.v, &sb.v) < tol,
                                "G=8 {btag} slot={i} m/v mismatch"
                            );
                            if ema_opt.is_some() {
                                assert!(
                                    max_abs_diff(sf.ema.as_ref().unwrap(), sb.ema.as_ref().unwrap())
                                        < tol,
                                    "G=8 {btag} slot={i} ema mismatch"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn verify_mismatched_grad_shape_panics<B: AutodiffBackend>(device: &B::Device) {
        struct BadShapeGradProvider<Inner: Backend> {
            id: ParamId,
            grad: Option<Tensor<Inner, 1>>,
        }
        impl<B: AutodiffBackend> GradProvider<B> for BadShapeGradProvider<B::InnerBackend> {
            fn take_grad<const D: usize>(
                &mut self,
                id: ParamId,
                _tensor: &Tensor<B, D>,
            ) -> Option<Tensor<B::InnerBackend, D>> {
                if id != self.id {
                    return None;
                }
                let g = self.grad.take()?;
                let mut dims = [1usize; D];
                dims[0] = g.dims()[0];
                Some(g.reshape(dims))
            }
        }

        let model = DummyParamModule::<B> {
            w: Param::from_tensor(
                Tensor::<B, 1>::from_data(TensorData::new(vec![0.5f32; 8], [8]), device)
                    .require_grad(),
            ),
            frozen: Param::from_tensor(
                Tensor::<B, 1>::from_data(TensorData::new(vec![0.25f32; 4], [4]), device)
                    .require_grad(),
            ),
        };
        let mut optim = V4FusedAdamWConfig::new().init::<B>().with_cubecl_fused(true);
        let mut gp = BadShapeGradProvider {
            id: model.w.id,
            grad: Some(Tensor::<B::InnerBackend, 1>::from_data(
                TensorData::new(vec![0.1f32; 2], [2]),
                device,
            )),
        };
        let _ = optim.step_with(1e-3, model, &mut gp);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn v4_optim_ndarray_cautious_and_cwd_parity() {
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        verify_cautious_and_cwd_parity::<B>(&device, 1e-5);
        verify_grouped_g8_cautious_and_cwd_parity::<B>(&device, 1e-5);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    #[should_panic(expected = "gradient shape")]
    fn v4_optim_ndarray_rejects_mismatched_grad_shape() {
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        verify_mismatched_grad_shape_panics::<B>(&device);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn v4_optim_ndarray_non_finite_grad_guards() {
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        verify_non_finite_grad_guards::<B>(&device, 1e-6);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn v4_optim_ndarray_parity_and_checkpoint_roundtrip() {
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        verify_scalar_lengths_and_edge_cases::<B>(&device, 1e-6);

        // Full tiny V4Model 5-step test on NdArray verifying fused EMA == V4GpuEma::update.
        let cfg = V4Config::tactical_192x3().with_smolgen(true);
        let mut small_cfg = cfg;
        small_cfg.d_model = 32;
        small_cfg.n_heads = 2;
        small_cfg.n_layers = 1;
        small_cfg.d_ff = 64;
        small_cfg.d_pol = 32;
        small_cfg.n_pol_heads = 2;

        let mut model = V4Model::<B>::new(small_cfg, &device);
        let mut gpu_ema = V4GpuEma::new(model.valid());
        let mut optim = V4FusedAdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_max_grad_norm(Some(1.0))
            .with_ema_decay(Some(0.99))
            .init::<B>();

        let b = 2usize;
        let n = 6usize;
        let a = 4usize;
        let ent = Tensor::<B, 3>::from_data(
            TensorData::new(rand_vec(b * n * small_cfg.entity_dim, 77, 0.5), [b, n, small_cfg.entity_dim]),
            &device,
        );
        let mask = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; b * n], [b, n]), &device);
        let pairs = Tensor::<B, 3, Int>::from_data(
            TensorData::new((0..b * n * n).map(|k| (k % PAIR_JOINT_COUNT_TACTICAL) as i32).collect::<Vec<_>>(), [b, n, n]),
            &device,
        );
        let goal = Tensor::<B, 2>::from_data(
            TensorData::new(rand_vec(b * small_cfg.goal_dim, 88, 0.5), [b, small_cfg.goal_dim]),
            &device,
        );
        let acts = Tensor::<B, 3>::from_data(
            TensorData::new(rand_vec(b * a * small_cfg.action_dim, 99, 0.5), [b, a, small_cfg.action_dim]),
            &device,
        );
        let ai = Tensor::<B, 2, Int>::from_data(
            TensorData::new((0..b * a).map(|k| (k % n) as i32).collect::<Vec<_>>(), [b, a]),
            &device,
        );
        let ti = Tensor::<B, 2, Int>::from_data(
            TensorData::new((0..b * a).map(|k| ((k + 1) % n) as i32).collect::<Vec<_>>(), [b, a]),
            &device,
        );
        let t_pol = Tensor::<B, 2>::from_data(TensorData::new(vec![0.1f32; b * a], [b, a]), &device);
        let a_mask = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; b * a], [b, a]), &device);

        for _ in 0..5 {
            let out = model.forward(
                ent.clone(),
                mask.clone(),
                pairs.clone(),
                Some(goal.clone()),
                acts.clone(),
                ai.clone(),
                ti.clone(),
            );
            let loss = masked_t2_kl_loss(out.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                + out.value.hl_logits.powf_scalar(2.0).mean()
                + out.policy_q.sibling_q.powf_scalar(2.0).mean();
            let grads = loss.backward();
            model = optim.step(1e-3, model, grads);
            gpu_ema.update(&model.valid(), 0.99);
        }

        // `survival_head` was never called -> its grad was None on all 5 steps!
        assert_eq!(optim.param_step(model.survival_head.weight.id), 0);
        assert_eq!(optim.param_step(model.enc_linear.weight.id), 5);
        assert_eq!(optim.ema_steps(), 5);

        let ema_fused = optim.ema_weights_flat(&model);
        let ema_ref = gpu_ema.inner().flatten_weights();
        let ema_err = max_abs_diff(&ema_fused, &ema_ref);
        assert!(ema_err < 1e-6, "NdArray fused EMA vs V4GpuEma diff={ema_err:.2e}");
    }

    #[cfg(feature = "gpu-wgpu")]
    #[ignore = "Requires real hardware WGPU adapter (Vulkan/DX12/Metal); run with --ignored --nocapture --test-threads=1"]
    #[test]
    fn v4_optim_wgpu_scalar_tails_and_edge_cases() {
        use burn_autodiff::checkpoint::strategy::NoCheckpointing;
        use burn_wgpu::{Wgpu, WgpuDevice};
        type AdWgpu = Autodiff<Wgpu<f32, i32>, NoCheckpointing>;
        let device = WgpuDevice::default();
        verify_scalar_lengths_and_edge_cases::<AdWgpu>(&device, 1e-6);
    }

    #[cfg(feature = "gpu-wgpu")]
    #[ignore = "Requires real hardware WGPU adapter (Vulkan/DX12/Metal); run with --ignored --nocapture --test-threads=1"]
    #[test]
    fn v4_optim_wgpu_cautious_and_cwd_parity() {
        use burn_autodiff::checkpoint::strategy::NoCheckpointing;
        use burn_wgpu::{Wgpu, WgpuDevice};
        type AdWgpu = Autodiff<Wgpu<f32, i32>, NoCheckpointing>;
        let device = WgpuDevice::default();
        verify_cautious_and_cwd_parity::<AdWgpu>(&device, 1e-5);
        verify_grouped_g8_cautious_and_cwd_parity::<AdWgpu>(&device, 1e-5);
        let mismatch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            verify_mismatched_grad_shape_panics::<AdWgpu>(&device);
        }));
        assert!(mismatch.is_err(), "WGPU fused step must reject mismatched grad shape");
    }

    #[cfg(feature = "gpu-wgpu")]
    #[ignore = "Requires real hardware WGPU adapter (Vulkan/DX12/Metal); run with --ignored --nocapture --test-threads=1"]
    #[test]
    fn v4_optim_wgpu_non_finite_grad_guards() {
        use burn_autodiff::checkpoint::strategy::NoCheckpointing;
        use burn_wgpu::{Wgpu, WgpuDevice};
        type AdWgpu = Autodiff<Wgpu<f32, i32>, NoCheckpointing>;
        let device = WgpuDevice::default();
        verify_non_finite_grad_guards::<AdWgpu>(&device, 1e-6);
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn v4_optim_ndarray_threshold_straddle_guards() {
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();

        #[derive(burn_core::module::Module, Debug)]
        struct OneParamMod<B: Backend> {
            w: Param<Tensor<B, 1>>,
        }

        let g_at = MAX_SAFE_GRAD_FOR_SQ;
        let g_over = f32::from_bits(MAX_SAFE_GRAD_FOR_SQ.to_bits() + 1);
        assert!(g_over > g_at && g_over.is_finite());

        // Unclipped: lanes at ±MAX_SAFE_GRAD_FOR_SQ update; lanes at ±(1 ULP above) and ±1.1e18 skip.
        for &ema_opt in &[None, Some(0.95f32)] {
            let cfg = V4FusedAdamWConfig::new()
                .with_weight_decay(1e-2)
                .with_max_grad_norm(None)
                .with_ema_decay(ema_opt);
            let init_w = vec![0.5f32; 8];
            let mut model = OneParamMod::<B> {
                w: Param::from_tensor(
                    Tensor::<B, 1>::from_data(TensorData::new(init_w.clone(), [8]), &device)
                        .require_grad(),
                ),
            };
            let mut optim = cfg.init::<B>();
            let grads_v = vec![g_at, -g_at, g_over, -g_over, 1.1e18f32, -1.1e18f32, 0.25f32, 0.0f32];
            let mut gp = MapGradProvider::<NdArray<f32>> { map: HashMap::new() };
            gp.map.insert(
                model.w.id,
                Tensor::<NdArray<f32>, 1>::from_data(TensorData::new(grads_v, [8]), &device),
            );
            model = optim.step_with(1e-2, model, &mut gp);
            let after: Vec<f32> = model.w.val().into_data().to_vec().unwrap();
            assert!(after.iter().all(|v| v.is_finite()));
            // Accepted lanes change; rejected lanes remain bit-exact equal to init_w.
            assert_ne!(after[0].to_bits(), init_w[0].to_bits());
            assert_ne!(after[1].to_bits(), init_w[1].to_bits());
            assert_eq!(after[2].to_bits(), init_w[2].to_bits());
            assert_eq!(after[3].to_bits(), init_w[3].to_bits());
            assert_eq!(after[4].to_bits(), init_w[4].to_bits());
            assert_eq!(after[5].to_bits(), init_w[5].to_bits());
            assert_ne!(after[6].to_bits(), init_w[6].to_bits());
        }

        // Clipped with huge max_norm (s_clamped == 1.0): g_at^2 <= MAX_SAFE_GRAD_SQ accepts,
        // g_over^2 > MAX_SAFE_GRAD_SQ rejects entire tensor.
        for &(g_val, should_update) in &[(g_at, true), (g_over, false), (1.1e18f32, false)] {
            let cfg = V4FusedAdamWConfig::new()
                .with_weight_decay(1e-2)
                .with_max_grad_norm(Some(1e20))
                .with_ema_decay(Some(0.95));
            let init_w = vec![0.5f32; 8];
            let mut model = OneParamMod::<B> {
                w: Param::from_tensor(
                    Tensor::<B, 1>::from_data(TensorData::new(init_w.clone(), [8]), &device)
                        .require_grad(),
                ),
            };
            let mut optim = cfg.init::<B>();
            let mut grads_v = vec![0.0f32; 8];
            grads_v[0] = g_val;
            let mut gp = MapGradProvider::<NdArray<f32>> { map: HashMap::new() };
            gp.map.insert(
                model.w.id,
                Tensor::<NdArray<f32>, 1>::from_data(TensorData::new(grads_v, [8]), &device),
            );
            model = optim.step_with(1e-2, model, &mut gp);
            let after: Vec<f32> = model.w.val().into_data().to_vec().unwrap();
            assert!(after.iter().all(|v| v.is_finite()));
            if should_update {
                assert_ne!(after[0].to_bits(), init_w[0].to_bits());
            } else {
                assert_eq!(after, init_w);
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    mod cuda_tests {
        use super::*;
        use burn_autodiff::checkpoint::strategy::NoCheckpointing;
        use burn_cuda::{Cuda, CudaDevice};
        use std::fmt::Write as _;
        use std::time::Instant;

        type AdCuda = Autodiff<Cuda, NoCheckpointing>;

        fn query_gpu_vram_mib() -> Option<u64> {
            let out = std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                .output()
                .ok()?;
            let s = String::from_utf8(out.stdout).ok()?;
            s.lines().next()?.trim().parse::<u64>().ok()
        }

        /// Standard unfused Burn tensor AdamW + per-param L2 grad clip (`Norm(1.0)`) mirroring
        /// `burn_optim::AdamW` + `GradientClipping::Norm(1.0)` (without fused EMA).
        struct UnfusedBurnAdamW {
            beta1: f32,
            beta2: f32,
            eps: f32,
            weight_decay: f32,
            max_grad_norm: Option<f32>,
            states: HashMap<ParamId, (u64, Tensor<Cuda, 1>, Tensor<Cuda, 1>)>,
        }

        impl UnfusedBurnAdamW {
            fn new(cfg: V4FusedAdamWConfig) -> Self {
                Self {
                    beta1: cfg.beta1,
                    beta2: cfg.beta2,
                    eps: cfg.eps,
                    weight_decay: cfg.weight_decay,
                    max_grad_norm: cfg.max_grad_norm,
                    states: HashMap::new(),
                }
            }

            fn step<M: AutodiffModule<AdCuda>>(
                &mut self,
                lr: f64,
                model: M,
                mut grads: <AdCuda as AutodiffBackend>::Gradients,
            ) -> M {
                struct UnfusedMapper<'a> {
                    opt: &'a mut UnfusedBurnAdamW,
                    lr: f64,
                    grads: &'a mut <AdCuda as AutodiffBackend>::Gradients,
                }
                impl ModuleMapper<AdCuda> for UnfusedMapper<'_> {
                    fn map_float<const D: usize>(
                        &mut self,
                        param: Param<Tensor<AdCuda, D>>,
                    ) -> Param<Tensor<AdCuda, D>> {
                        let (id, tensor, mapper) = param.consume();
                        let Some(grad) = tensor.grad_remove(self.grads) else {
                            return Param::from_mapped_value(id, tensor, mapper);
                        };
                        let req = tensor.is_require_grad();
                        let p_in = tensor.inner();
                        let dims = p_in.dims();
                        let len: usize = dims.iter().product();
                        let p_flat = p_in.reshape([len]);
                        let g_flat = grad.reshape([len]);

                        // Exact Burn `GradientClipping::Norm` ops:
                        let g_clipped = if let Some(max_norm) = self.opt.max_grad_norm {
                            let norm = g_flat.clone().square().sum().sqrt();
                            let clip_coef = (norm + f32::MIN_POSITIVE).recip() * max_norm;
                            let clip_clamped = clip_coef.clamp_max(1.0);
                            g_flat * clip_clamped
                        } else {
                            g_flat
                        };

                        let f1 = 1.0 - self.opt.beta1;
                        let f2 = 1.0 - self.opt.beta2;
                        let (time, m_new, v_new) = if let Some((t, m, v)) = self.opt.states.remove(&id)
                        {
                            let mn = m * self.opt.beta1 + g_clipped.clone() * f1;
                            let vn = v * self.opt.beta2 + g_clipped.square() * f2;
                            (t + 1, mn, vn)
                        } else {
                            let mn = g_clipped.clone() * f1;
                            let vn = g_clipped.square() * f2;
                            (1, mn, vn)
                        };

                        let bc1 = (1.0 - (self.opt.beta1 as f64).powf(time as f64)) as f32;
                        let bc2 = (1.0 - (self.opt.beta2 as f64).powf(time as f64)) as f32;
                        let m_hat = m_new.clone() / bc1;
                        let v_hat = v_new.clone() / bc2;
                        let delta = m_hat / (v_hat.sqrt() + self.opt.eps);

                        let decay = (1.0 - self.lr * (self.opt.weight_decay as f64)) as f32;
                        let p_new = p_flat * decay - delta * (self.lr as f32);

                        self.opt.states.insert(id, (time, m_new, v_new));

                        let mut out = Tensor::<AdCuda, D>::from_inner(p_new.reshape(dims));
                        if req {
                            out = out.require_grad();
                        }
                        Param::from_mapped_value(id, out, mapper)
                    }
                }
                let mut m = UnfusedMapper {
                    opt: self,
                    lr,
                    grads: &mut grads,
                };
                model.map(&mut m)
            }
        }

        #[test]
        fn v4_optim_cuda_scalar_tails_and_edge_cases() {
            let device = CudaDevice::default();
            verify_scalar_lengths_and_edge_cases::<AdCuda>(&device, 1e-6);
        }

        #[test]
        fn v4_optim_cuda_cautious_and_cwd_parity() {
            let _guard = Wave36bOptimGuard::new();
            let device = CudaDevice::default();

            // 1. Single-CTA (`<= 4096`) and Large 2-stage (`> 4096`, incl. even 4098/4100/32768)
            //    parity vs Burn fallback & CPU ref.
            set_wave36b_adamw_group_size(1);
            verify_cautious_and_cwd_parity::<AdCuda>(&device, 1e-5);

            // 2. Real Grouped G=8 (8 active same-bucket params) parity across all 4
            //    `(cautious, cautious_wd)` combos, asserting grouped CUDA dispatch actually runs!
            set_wave36b_adamw_group_size(8);
            let before = cubecl_impl::CUDA_GROUPED_DISPATCH_COUNT.load(Ordering::Relaxed);
            verify_grouped_g8_cautious_and_cwd_parity::<AdCuda>(&device, 1e-5);
            let after = cubecl_impl::CUDA_GROUPED_DISPATCH_COUNT.load(Ordering::Relaxed);
            assert!(
                after > before,
                "expected CUDA grouped G=8 kernel to actually execute (before={before}, after={after})"
            );
            let mismatch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                verify_mismatched_grad_shape_panics::<AdCuda>(&device);
            }));
            assert!(mismatch.is_err(), "CUDA fused step must reject mismatched grad shape");
            set_wave36b_adamw_group_size(DEFAULT_CUDA_GROUPED_SMALL_ARITY);
        }

        #[test]
        fn v4_optim_cuda_non_finite_grad_guards() {
            let device = CudaDevice::default();
            verify_non_finite_grad_guards::<AdCuda>(&device, 1e-6);
        }

        #[test]
        fn v4_optim_cuda_full_v4_model_10step_parity_and_convergence() {
            let device = CudaDevice::default();

            for &smolgen in &[false, true] {
                let cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
                let mut model_fused = V4Model::<AdCuda>::new(cfg, &device);
                let init_flat = model_fused.flatten_weights();

                // Build identical clone with independent ParamIds (same initial weights).
                let mut model_ref = V4Model::<AdCuda>::new(cfg, &device)
                    .load_weights_from_flat(&init_flat, &device)
                    .unwrap();
                let mut gpu_ema_ref = V4GpuEma::new(model_ref.valid());

                let opt_cfg = V4FusedAdamWConfig::new()
                    .with_beta1(0.9)
                    .with_beta2(0.999)
                    .with_eps(1e-8)
                    .with_weight_decay(1e-4)
                    .with_max_grad_norm(Some(1.0))
                    .with_ema_decay(Some(0.99));

                let mut opt_fused = opt_cfg.init::<AdCuda>();
                let mut opt_ref = opt_cfg.init::<AdCuda>().with_cubecl_fused(false);

                let b = 4usize;
                let n = 8usize;
                let a = 8usize;
                let ent = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(rand_vec(b * n * cfg.entity_dim, 27_001, 0.4), [b, n, cfg.entity_dim]),
                    &device,
                );
                let mask = Tensor::<AdCuda, 2>::from_data(
                    TensorData::new(vec![1.0f32; b * n], [b, n]),
                    &device,
                );
                let mut rng = SplitMix64::new(27_002);
                let codes: Vec<i32> = (0..b * n * n)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pairs = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [b, n, n]), &device);
                let goal = Tensor::<AdCuda, 2>::from_data(
                    TensorData::new(rand_vec(b * cfg.goal_dim, 27_003, 0.4), [b, cfg.goal_dim]),
                    &device,
                );
                let acts = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(rand_vec(b * a * cfg.action_dim, 27_004, 0.4), [b, a, cfg.action_dim]),
                    &device,
                );
                let ai = Tensor::<AdCuda, 2, Int>::from_data(
                    TensorData::new((0..b * a).map(|k| (k % n) as i32).collect::<Vec<_>>(), [b, a]),
                    &device,
                );
                let ti = Tensor::<AdCuda, 2, Int>::from_data(
                    TensorData::new((0..b * a).map(|k| ((k + 2) % n) as i32).collect::<Vec<_>>(), [b, a]),
                    &device,
                );
                let t_pol = Tensor::<AdCuda, 2>::from_data(
                    TensorData::new(rand_vec(b * a, 27_005, 1.0), [b, a]),
                    &device,
                );
                let a_mask = Tensor::<AdCuda, 2>::from_data(
                    TensorData::new(vec![1.0f32; b * a], [b, a]),
                    &device,
                );

                let lr = 5e-4f64;
                let mut losses = Vec::with_capacity(10);

                // Collect paired ParamIds in deterministic traversal order so we can feed the
                // exact same backward gradients to both `opt_fused` and `opt_ref` (eliminating
                // cuBLAS backward reduction jitter that AdamW's `1/(sqrt(v)+1e-8)` amplifies on
                // near-zero gradients) while also testing full 10-step live training convergence.
                struct CollectIds(Vec<ParamId>);
                impl ModuleVisitor<AdCuda> for CollectIds {
                    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<AdCuda, D>>) {
                        self.0.push(param.id);
                    }
                }
                let mut f_ids = CollectIds(Vec::new());
                let mut r_ids = CollectIds(Vec::new());
                model_fused.visit(&mut f_ids);
                model_ref.visit(&mut r_ids);
                assert_eq!(f_ids.0.len(), r_ids.0.len());
                let f_to_r: HashMap<ParamId, ParamId> =
                    f_ids.0.into_iter().zip(r_ids.0).collect();

                for step in 0..10 {
                    // 1. Live forward + backward on `model_fused`
                    let o_f = model_fused.forward(
                        ent.clone(),
                        mask.clone(),
                        pairs.clone(),
                        Some(goal.clone()),
                        acts.clone(),
                        ai.clone(),
                        ti.clone(),
                    );
                    let l_f = masked_t2_kl_loss(o_f.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o_f.value.hl_logits.powf_scalar(2.0).mean()
                        + o_f.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let lv = l_f.clone().into_data().to_vec::<f32>().unwrap()[0];
                    assert!(lv.is_finite(), "non-finite loss at step {step}: {lv}");
                    losses.push(lv);
                    let mut g_f = l_f.backward();

                    // Extract identical gradient tensors for both fused and reference optimizers.
                    struct SplitGrads<'a> {
                        grads: &'a mut <AdCuda as AutodiffBackend>::Gradients,
                        f_to_r: &'a HashMap<ParamId, ParamId>,
                        map_f: HashMap<ParamId, Tensor<Cuda, 1>>,
                        map_r: HashMap<ParamId, Tensor<Cuda, 1>>,
                    }
                    impl ModuleVisitor<AdCuda> for SplitGrads<'_> {
                        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<AdCuda, D>>) {
                            if let Some(gt) = param.val().grad_remove(self.grads) {
                                let len: usize = gt.dims().iter().product();
                                let flat = gt.reshape([len]);
                                let r_id = self.f_to_r[&param.id];
                                self.map_r.insert(r_id, flat.clone());
                                self.map_f.insert(param.id, flat);
                            }
                        }
                    }
                    let mut split = SplitGrads {
                        grads: &mut g_f,
                        f_to_r: &f_to_r,
                        map_f: HashMap::new(),
                        map_r: HashMap::new(),
                    };
                    model_fused.visit(&mut split);

                    // 2. Fused CUDA step
                    let mut gp_f = MapGradProvider::<Cuda> { map: split.map_f };
                    model_fused = opt_fused.step_with(lr, model_fused, &mut gp_f);

                    // 3. Unfused Burn fallback reference step + V4GpuEma::update on identical grads
                    let mut gp_r = MapGradProvider::<Cuda> { map: split.map_r };
                    model_ref = opt_ref.step_with(lr, model_ref, &mut gp_r);
                    gpu_ema_ref.update(&model_ref.valid(), 0.99);
                }

                // Verify strict loss decrease over 10 steps.
                assert!(
                    losses[9] < losses[0] * 0.5,
                    "smolgen={smolgen} loss did not converge: step0={:.4} -> step9={:.4}",
                    losses[0],
                    losses[9]
                );

                // Missing-gradient param (`survival_head`) must stay at step 0.
                assert_eq!(opt_fused.param_step(model_fused.survival_head.weight.id), 0);
                assert_eq!(opt_fused.param_step(model_fused.enc_linear.weight.id), 10);
                assert_eq!(opt_fused.ema_steps(), 10);

                // Verify < 1e-6 max abs diff across ALL 1.57M online weights AND EMA weights!
                let w_f = model_fused.flatten_weights();
                let w_r = model_ref.flatten_weights();
                let w_err = max_abs_diff(&w_f, &w_r);

                let e_f = opt_fused.ema_weights_flat(&model_fused);
                let e_r = gpu_ema_ref.inner().flatten_weights();
                let e_err = max_abs_diff(&e_f, &e_r);

                eprintln!(
                    "[Wave27B parity smolgen={smolgen}] 10-step loss {:.4}->{:.4} | w_max_err={w_err:.2e} | ema_max_err={e_err:.2e}",
                    losses[0], losses[9]
                );
                assert!(w_err < 1e-6, "smolgen={smolgen} weight max_err={w_err:.2e} >= 1e-6");
                assert!(e_err < 1e-6, "smolgen={smolgen} ema max_err={e_err:.2e} >= 1e-6");
            }
        }

        #[ignore = "Wave 27B RTX 5070 Ti synchronized A/B/C & isolated optimizer+EMA benchmark"]
        #[test]
        fn v4_wave27b_cuda_optim_ab_bench() {
            let device = CudaDevice::default();

            let vram = || {
                query_gpu_vram_mib()
                    .map(|m| format!("{m} MiB"))
                    .unwrap_or_else(|| "N/A".to_string())
            };
            eprintln!("[Wave27B start] vram={}", vram());

            // -----------------------------------------------------------------
            // Part 1: Isolated Optimizer + EMA Microbenchmark (192x3 static & smolgen)
            // -----------------------------------------------------------------
            for &(tag, smolgen) in &[("static_192x3", false), ("smolgen_192x3", true)] {
                let cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
                let mut model_u = V4Model::<AdCuda>::new(cfg, &device);
                let mut ema_u = V4GpuEma::new(model_u.valid());
                let mut model_f = V4Model::<AdCuda>::new(cfg, &device);

                let opt_cfg_u = V4FusedAdamWConfig::new()
                    .with_weight_decay(1e-4)
                    .with_max_grad_norm(Some(1.0))
                    .with_ema_decay(None);
                let opt_cfg_f = opt_cfg_u.with_ema_decay(Some(0.995));

                let mut opt_u = UnfusedBurnAdamW::new(opt_cfg_u);
                let mut opt_f = opt_cfg_f.init::<AdCuda>();

                // Precompute one realistic backward gradient map to clone into isolated steps?
                // `B::Gradients` isn't Clone, so extract a reusable `HashMap<ParamId, Tensor<Cuda, 1>>`
                // from one real backward pass (zero fwd/bwd cost inside timed loop!).
                let b_s = 16usize;
                let n_s = 16usize;
                let a_s = 16usize;
                let ent = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(vec![0.1f32; b_s * n_s * cfg.entity_dim], [b_s, n_s, cfg.entity_dim]),
                    &device,
                );
                let mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; b_s * n_s], [b_s, n_s]), &device);
                let pairs = Tensor::<AdCuda, 3, Int>::from_data(
                    TensorData::new(vec![0i32; b_s * n_s * n_s], [b_s, n_s, n_s]),
                    &device,
                );
                let goal = Tensor::<AdCuda, 2>::from_data(
                    TensorData::new(vec![0.25f32; b_s * cfg.goal_dim], [b_s, cfg.goal_dim]),
                    &device,
                );
                let acts = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(vec![0.1f32; b_s * a_s * cfg.action_dim], [b_s, a_s, cfg.action_dim]),
                    &device,
                );
                let ai = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(vec![0i32; b_s * a_s], [b_s, a_s]), &device);
                let ti = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(vec![1i32; b_s * a_s], [b_s, a_s]), &device);
                let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; b_s * a_s], [b_s, a_s]), &device);
                let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; b_s * a_s], [b_s, a_s]), &device);

                let extract_grads = |m: &V4Model<AdCuda>| -> HashMap<ParamId, Tensor<Cuda, 1>> {
                    let o = m.forward(
                        ent.clone(),
                        mask.clone(),
                        pairs.clone(),
                        Some(goal.clone()),
                        acts.clone(),
                        ai.clone(),
                        ti.clone(),
                    );
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.mean()
                        + o.policy_q.sibling_q.mean()
                        + m.forward_survival(o.tokens).mean();
                    let mut g = l.backward();
                    struct Pull<'a> {
                        grads: &'a mut <AdCuda as AutodiffBackend>::Gradients,
                        out: HashMap<ParamId, Tensor<Cuda, 1>>,
                    }
                    impl ModuleVisitor<AdCuda> for Pull<'_> {
                        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<AdCuda, D>>) {
                            if let Some(gt) = param.val().grad_remove(self.grads) {
                                let len: usize = gt.dims().iter().product();
                                self.out.insert(param.id, gt.reshape([len]));
                            }
                        }
                    }
                    let mut pull = Pull {
                        grads: &mut g,
                        out: HashMap::new(),
                    };
                    m.visit(&mut pull);
                    pull.out
                };

                let grads_u_tpl = extract_grads(&model_u);
                let grads_f_tpl = extract_grads(&model_f);
                let n_params = grads_f_tpl.len();

                // Helper to run unfused Burn AdamW (Norm 1.0) + V4GpuEma::update using `grads_u_tpl`.
                let mut step_unfused = |m: V4Model<AdCuda>, ema: &mut V4GpuEma<Cuda>| -> V4Model<AdCuda> {
                    struct UnfusedFromMap<'a> {
                        opt: &'a mut UnfusedBurnAdamW,
                        lr: f64,
                        map: &'a HashMap<ParamId, Tensor<Cuda, 1>>,
                    }
                    impl ModuleMapper<AdCuda> for UnfusedFromMap<'_> {
                        fn map_float<const D: usize>(
                            &mut self,
                            param: Param<Tensor<AdCuda, D>>,
                        ) -> Param<Tensor<AdCuda, D>> {
                            let (id, tensor, mapper) = param.consume();
                            let Some(g_flat) = self.map.get(&id).cloned() else {
                                return Param::from_mapped_value(id, tensor, mapper);
                            };
                            let req = tensor.is_require_grad();
                            let p_in = tensor.inner();
                            let dims = p_in.dims();
                            let len: usize = dims.iter().product();
                            let p_flat = p_in.reshape([len]);

                            let g_clipped = if let Some(max_norm) = self.opt.max_grad_norm {
                                let norm = g_flat.clone().square().sum().sqrt();
                                let clip_coef = (norm + f32::MIN_POSITIVE).recip() * max_norm;
                                g_flat * clip_coef.clamp_max(1.0)
                            } else {
                                g_flat
                            };

                            let f1 = 1.0 - self.opt.beta1;
                            let f2 = 1.0 - self.opt.beta2;
                            let (time, m_new, v_new) =
                                if let Some((t, mv, vv)) = self.opt.states.remove(&id) {
                                    let mn = mv * self.opt.beta1 + g_clipped.clone() * f1;
                                    let vn = vv * self.opt.beta2 + g_clipped.square() * f2;
                                    (t + 1, mn, vn)
                                } else {
                                    (1, g_clipped.clone() * f1, g_clipped.square() * f2)
                                };
                            let bc1 = (1.0 - (self.opt.beta1 as f64).powf(time as f64)) as f32;
                            let bc2 = (1.0 - (self.opt.beta2 as f64).powf(time as f64)) as f32;
                            let delta = (m_new.clone() / bc1)
                                / ((v_new.clone() / bc2).sqrt() + self.opt.eps);
                            let decay = (1.0 - self.lr * (self.opt.weight_decay as f64)) as f32;
                            let p_new = p_flat * decay - delta * (self.lr as f32);
                            self.opt.states.insert(id, (time, m_new, v_new));

                            let mut out = Tensor::<AdCuda, D>::from_inner(p_new.reshape(dims));
                            if req {
                                out = out.require_grad();
                            }
                            Param::from_mapped_value(id, out, mapper)
                        }
                    }
                    let mut mp = UnfusedFromMap {
                        opt: &mut opt_u,
                        lr: 4e-4,
                        map: &grads_u_tpl,
                    };
                    let next = m.map(&mut mp);
                    ema.update(&next.valid(), 0.995);
                    next
                };

                struct BorrowMapProvider<'a>(&'a HashMap<ParamId, Tensor<Cuda, 1>>);
                impl GradProvider<AdCuda> for BorrowMapProvider<'_> {
                    fn take_grad<const D: usize>(
                        &mut self,
                        id: ParamId,
                        tensor: &Tensor<AdCuda, D>,
                    ) -> Option<Tensor<Cuda, D>> {
                        let dims = tensor.dims();
                        self.0.get(&id).cloned().map(|g| g.reshape(dims))
                    }
                }

                // Warmup both paths (3 steps each to populate m/v/ema & JIT kernels).
                for _ in 0..3 {
                    model_u = step_unfused(model_u, &mut ema_u);
                    let mut prov = BorrowMapProvider(&grads_f_tpl);
                    model_f = opt_f.step_with(4e-4, model_f, &mut prov);
                }
                AdCuda::sync(&device).expect("sync warmup");

                let rounds = 10usize;
                let inner_steps = 10usize;
                let mut u_ms = Vec::with_capacity(rounds);
                let mut f_ms = Vec::with_capacity(rounds);
                for _ in 0..rounds {
                    AdCuda::sync(&device).unwrap();
                    let t0 = Instant::now();
                    for _ in 0..inner_steps {
                        model_u = step_unfused(model_u, &mut ema_u);
                    }
                    AdCuda::sync(&device).unwrap();
                    u_ms.push(t0.elapsed().as_secs_f64() * 1e3 / inner_steps as f64);

                    AdCuda::sync(&device).unwrap();
                    let t1 = Instant::now();
                    for _ in 0..inner_steps {
                        let mut prov = BorrowMapProvider(&grads_f_tpl);
                        model_f = opt_f.step_with(4e-4, model_f, &mut prov);
                    }
                    AdCuda::sync(&device).unwrap();
                    f_ms.push(t1.elapsed().as_secs_f64() * 1e3 / inner_steps as f64);
                }
                u_ms.sort_by(|a, b| a.total_cmp(b));
                f_ms.sort_by(|a, b| a.total_cmp(b));
                eprintln!(
                    "[Wave27B Isolated {tag:13} params={n_params}] unfused(AdamW+Clip+EMA)={:.3}/{:.3}ms -> fused={:.3}/{:.3}ms (min {:.2}x, med {:.2}x, save {:.2}ms/step) | vram={}",
                    u_ms[0],
                    u_ms[rounds / 2],
                    f_ms[0],
                    f_ms[rounds / 2],
                    u_ms[0] / f_ms[0],
                    u_ms[rounds / 2] / f_ms[rounds / 2],
                    u_ms[rounds / 2] - f_ms[rounds / 2],
                    vram()
                );
            }

            // -----------------------------------------------------------------
            // Part 2: Full Training Step A/B/C (`192x3`, B=512, A=16, N=16/32/64)
            //   (A) fwd + bwd only
            //   (B) fwd + bwd + unfused Burn AdamW (Norm 1.0) + V4GpuEma::update
            //   (C) fwd + bwd + fused CubeCL V4FusedAdamW (Norm 1.0 + fused EMA)
            // -----------------------------------------------------------------
            let bs = 512usize;
            let ba = 16usize;
            let opt_cfg = V4FusedAdamWConfig::new()
                .with_weight_decay(1e-4)
                .with_max_grad_norm(Some(1.0));

            for &(tag, smolgen) in &[("static_fp32", false), ("smolgen_fp32", true)] {
                let cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
                for &bn in &[16usize, 32, 64] {
                    let mut rng = SplitMix64::new(27_900 + bn as u64);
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

                    let model_a = V4Model::<AdCuda>::new(cfg, &device);
                    let mut model_b = V4Model::<AdCuda>::new(cfg, &device);
                    let mut ema_b = V4GpuEma::new(model_b.valid());
                    let mut opt_b = UnfusedBurnAdamW::new(opt_cfg);
                    let mut model_c = V4Model::<AdCuda>::new(cfg, &device);
                    let mut opt_c = opt_cfg.with_ema_decay(Some(0.995)).init::<AdCuda>();

                    // Warmup 2 steps each
                    for _ in 0..2 {
                        let o = model_a.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let g = l.backward();
                        let chk = model_a.enc_linear.weight.grad(&g).unwrap().sum().into_data().to_vec::<f32>().unwrap()[0];
                        assert!(chk.is_finite());

                        let ob = model_b.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let lb = masked_t2_kl_loss(ob.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + ob.value.hl_logits.mean()
                            + ob.policy_q.sibling_q.mean();
                        let gb = lb.backward();
                        model_b = opt_b.step(4e-4, model_b, gb);
                        ema_b.update(&model_b.valid(), 0.995);

                        let oc = model_c.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let lc = masked_t2_kl_loss(oc.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + oc.value.hl_logits.mean()
                            + oc.policy_q.sibling_q.mean();
                        let gc = lc.backward();
                        model_c = opt_c.step(4e-4, model_c, gc);
                    }
                    AdCuda::sync(&device).unwrap();

                    let rounds = if bn >= 64 { 6usize } else { 10usize };
                    let mut a_ms = Vec::with_capacity(rounds);
                    let mut b_ms = Vec::with_capacity(rounds);
                    let mut c_ms = Vec::with_capacity(rounds);

                    for _ in 0..rounds {
                        // (A) fwd + bwd only
                        AdCuda::sync(&device).unwrap();
                        let t0 = Instant::now();
                        let o = model_a.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + o.value.hl_logits.mean()
                            + o.policy_q.sibling_q.mean();
                        let g = l.backward();
                        let _ = model_a.enc_linear.weight.grad(&g).unwrap();
                        AdCuda::sync(&device).unwrap();
                        a_ms.push(t0.elapsed().as_secs_f64() * 1e3);

                        // (B) fwd + bwd + unfused Burn AdamW + V4GpuEma::update
                        AdCuda::sync(&device).unwrap();
                        let t1 = Instant::now();
                        let ob = model_b.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let lb = masked_t2_kl_loss(ob.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + ob.value.hl_logits.mean()
                            + ob.policy_q.sibling_q.mean();
                        let gb = lb.backward();
                        model_b = opt_b.step(4e-4, model_b, gb);
                        ema_b.update(&model_b.valid(), 0.995);
                        AdCuda::sync(&device).unwrap();
                        b_ms.push(t1.elapsed().as_secs_f64() * 1e3);

                        // (C) fwd + bwd + fused CubeCL V4FusedAdamW (clip + AdamW + EMA)
                        AdCuda::sync(&device).unwrap();
                        let t2 = Instant::now();
                        let oc = model_c.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                        let lc = masked_t2_kl_loss(oc.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + oc.value.hl_logits.mean()
                            + oc.policy_q.sibling_q.mean();
                        let gc = lc.backward();
                        model_c = opt_c.step(4e-4, model_c, gc);
                        AdCuda::sync(&device).unwrap();
                        c_ms.push(t2.elapsed().as_secs_f64() * 1e3);
                    }

                    a_ms.sort_by(|x, y| x.total_cmp(y));
                    b_ms.sort_by(|x, y| x.total_cmp(y));
                    c_ms.sort_by(|x, y| x.total_cmp(y));
                    let a_med = a_ms[rounds / 2];
                    let b_med = b_ms[rounds / 2];
                    let c_med = c_ms[rounds / 2];
                    let gain_pct = (b_med - c_med) / b_med * 100.0;
                    let opt_overhead_pct = (b_med - a_med) / b_med * 100.0;
                    let mut line = String::new();
                    let _ = write!(
                        line,
                        "[Wave27B Full {tag:12} N={bn:2} B={bs}] A(fwd+bwd)={:.2}/{:.2}ms | B(unfused)={:.2}/{:.2}ms (opt={opt_overhead_pct:.1}%) | C(fused)={:.2}/{:.2}ms (gain={gain_pct:+.1}%, {:.2}x) | vram={}",
                        a_ms[0], a_med, b_ms[0], b_med, c_ms[0], c_med, b_med / c_med, vram()
                    );
                    eprintln!("{line}");
                }
            }
        }

        #[ignore = "Wave 27B clean separate-process VRAM delta probe (set WAVE27B_VRAM_MODE=unfused|fused)"]
        #[test]
        fn v4_wave27b_cuda_optim_vram_probe() {
            let mode = std::env::var("WAVE27B_VRAM_MODE").unwrap_or_else(|_| "fused".to_string());
            let bn: usize = std::env::var("WAVE27B_VRAM_N")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(64);
            let bs = 512usize;
            let ba = 16usize;
            let vram_pre = query_gpu_vram_mib().unwrap_or(0);
            let device = CudaDevice::default();
            let cfg = V4Config::tactical_192x3().with_smolgen(true);
            let opt_cfg = V4FusedAdamWConfig::new()
                .with_weight_decay(1e-4)
                .with_max_grad_norm(Some(1.0));

            let mut rng = SplitMix64::new(27_999 + bn as u64);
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

            let mut model = V4Model::<AdCuda>::new(cfg, &device);
            let mut peak = vram_pre;
            if mode == "unfused" {
                let mut ema = V4GpuEma::new(model.valid());
                let mut opt = UnfusedBurnAdamW::new(opt_cfg);
                for _ in 0..4 {
                    let o = model.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.mean()
                        + o.policy_q.sibling_q.mean();
                    let g = l.backward();
                    model = opt.step(4e-4, model, g);
                    ema.update(&model.valid(), 0.995);
                    AdCuda::sync(&device).unwrap();
                    if let Some(m) = query_gpu_vram_mib() {
                        peak = peak.max(m);
                    }
                }
            } else {
                let mut opt = opt_cfg.with_ema_decay(Some(0.995)).init::<AdCuda>();
                for _ in 0..4 {
                    let o = model.forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.mean()
                        + o.policy_q.sibling_q.mean();
                    let g = l.backward();
                    model = opt.step(4e-4, model, g);
                    AdCuda::sync(&device).unwrap();
                    if let Some(m) = query_gpu_vram_mib() {
                        peak = peak.max(m);
                    }
                }
            }
            let delta = peak.saturating_sub(vram_pre);
            eprintln!(
                "[Wave27B VRAM mode={mode:7} smolgen_fp32 N={bn:2} B={bs}] pre={vram_pre} MiB | peak={peak} MiB | delta=+{delta} MiB"
            );
        }

        struct Wave36bOptimGuard;
        impl Wave36bOptimGuard {
            fn new() -> Self {
                set_wave36b_adamw_group_size(DEFAULT_CUDA_GROUPED_SMALL_ARITY);
                set_wave36b_adamw_max_elems(DEFAULT_CUDA_GROUPED_SMALL_MAX_ELEMS);
                set_wave36b_max_bindings_override(0);
                Self
            }
        }
        impl Drop for Wave36bOptimGuard {
            fn drop(&mut self) {
                set_wave36b_adamw_group_size(DEFAULT_CUDA_GROUPED_SMALL_ARITY);
                set_wave36b_adamw_max_elems(DEFAULT_CUDA_GROUPED_SMALL_MAX_ELEMS);
                set_wave36b_max_bindings_override(0);
            }
        }

        #[test]
        fn v4_optim_cuda_binding_limit_guard_fallback() {
            let _guard = Wave36bOptimGuard::new();
            let device = CudaDevice::default();

            // Verify real CUDA hardware reports >= 1024 bindings.
            let hw_max = cubecl_impl::effective_max_bindings::<CudaRuntime>(&device);
            assert!(hw_max >= 1024, "unexpected CUDA max_bindings={hw_max}");

            // Simulate tight adapters:
            //   6  -> below all single-tensor CubeCL kernels (7/8/9/10) -> clean Burn fallback
            //   8  -> small no-EMA (7) fits CubeCL, EMA (9/10) falls back cleanly to Burn
            //   10 -> single-tensor fits CubeCL, grouped (G>=2 needs >=14) falls back to G=1
            for &limit in &[6u32, 8, 10] {
                set_wave36b_max_bindings_override(limit);
                verify_scalar_lengths_and_edge_cases::<AdCuda>(&device, 1e-6);
            }
            set_wave36b_max_bindings_override(0);
        }

        #[test]
        fn v4_optim_cuda_grouped_parity_and_edge_cases() {
            use crate::v4_moe_burn::V4MoeModel;

            let _guard = Wave36bOptimGuard::new();
            let device = CudaDevice::default();

            // -----------------------------------------------------------------
            // 1. Multi-param edge cases inside a single grouped launch:
            //    mixed lengths (<=65536 & >65536, odd/even/4-aligned), frozen/thawed
            //    (different per-param step counters -> distinct bc1/bc2 inside the same group!),
            //    missing grad EMA-only, NaN/+Inf/-Inf/1e20/zero in one slot while siblings update,
            //    and checkpoint export + load + resume.
            // -----------------------------------------------------------------
            #[derive(burn_core::module::Module, Debug)]
            struct MultiGroupMod<B: Backend> {
                p0: Param<Tensor<B, 1>>,
                p1: Param<Tensor<B, 1>>,
                p2: Param<Tensor<B, 1>>,
                p3: Param<Tensor<B, 1>>,
                p4: Param<Tensor<B, 1>>,
                p5: Param<Tensor<B, 1>>,
                p6: Param<Tensor<B, 1>>,
                p7: Param<Tensor<B, 1>>,
                p_odd: Param<Tensor<B, 1>>,
                p_large: Param<Tensor<B, 1>>,
                p_frozen: Param<Tensor<B, 1>>,
            }

            let make_mod = |seed: u64| -> MultiGroupMod<AdCuda> {
                let mk = |n: usize, s: u64| {
                    Param::from_tensor(
                        Tensor::<AdCuda, 1>::from_data(TensorData::new(rand_vec(n, s, 0.4), [n]), &device)
                            .require_grad(),
                    )
                };
                MultiGroupMod {
                    p0: mk(64, seed),
                    p1: mk(192, seed + 1),
                    p2: mk(512, seed + 2),
                    p3: mk(1024, seed + 3),
                    p4: mk(4096, seed + 4),
                    p5: mk(8192, seed + 5),
                    p6: mk(16384, seed + 6),
                    p7: mk(36864, seed + 7),
                    p_odd: mk(63, seed + 8),
                    p_large: mk(80000, seed + 9),
                    p_frozen: mk(128, seed + 10),
                }
            };

            let collect_ids = |m: &MultiGroupMod<AdCuda>| -> Vec<(ParamId, usize)> {
                struct V(Vec<(ParamId, usize)>);
                impl ModuleVisitor<AdCuda> for V {
                    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<AdCuda, D>>) {
                        self.0.push((p.id, p.val().dims().iter().product()));
                    }
                }
                let mut v = V(Vec::new());
                m.visit(&mut v);
                v.0
            };

            let flatten_mod = |m: &MultiGroupMod<AdCuda>| -> Vec<f32> {
                struct V(Vec<f32>);
                impl ModuleVisitor<AdCuda> for V {
                    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<AdCuda, D>>) {
                        let d = p.val().inner().into_data().to_vec::<f32>().unwrap();
                        self.0.extend_from_slice(&d);
                    }
                }
                let mut v = V(Vec::new());
                m.visit(&mut v);
                v.0
            };

            for &group_size in &[4usize, 8] {
                for &clip_opt in &[Some(0.75f32), None] {
                    for &ema_opt in &[Some(0.95f32), None] {
                        let opt_cfg = V4FusedAdamWConfig::new()
                            .with_weight_decay(1e-2)
                            .with_max_grad_norm(clip_opt)
                            .with_ema_decay(ema_opt);

                        let mut m_g1 = make_mod(36_100);
                        let mut m_gn = make_mod(36_100);
                        let mut o_g1 = opt_cfg.init::<AdCuda>();
                        let mut o_gn = opt_cfg.init::<AdCuda>();

                        let ids_1 = collect_ids(&m_g1);
                        let ids_n = collect_ids(&m_gn);
                        assert_eq!(ids_1.len(), ids_n.len());

                        for step in 1..=6u64 {
                            let mut map1 = HashMap::new();
                            let mut mapn = HashMap::new();
                            for (slot_i, (&(id1, len), &(idn, _))) in
                                ids_1.iter().zip(ids_n.iter()).enumerate()
                            {
                                // Slot 10 (`p_frozen`) is always missing grad.
                                if slot_i == 10 {
                                    continue;
                                }
                                // Slot 2 (`p2`) stays frozen for steps 1..=2, then thaws at step 3
                                // so its `step` count differs from siblings inside the same group!
                                if slot_i == 2 && step <= 2 {
                                    continue;
                                }
                                let mut g = if step == 4 && slot_i == 1 {
                                    vec![0.0f32; len]
                                } else {
                                    rand_vec(len, 36_200 * step + slot_i as u64, 0.5)
                                };
                                // Inject bad grads into ONE slot of the 8-slot group while all
                                // other 7 slots in the same group have clean finite gradients!
                                if step == 5 && slot_i == 3 {
                                    g[7] = f32::NAN;
                                }
                                if step == 5 && slot_i == 5 {
                                    g[0] = f32::INFINITY;
                                }
                                if step == 6 && slot_i == 4 {
                                    g[len - 1] = f32::NEG_INFINITY;
                                }
                                if step == 6 && slot_i == 6 {
                                    g[3] = 1e20f32;
                                }
                                let gt = Tensor::<Cuda, 1>::from_data(TensorData::new(g, [len]), &device);
                                map1.insert(id1, gt.clone());
                                mapn.insert(idn, gt);
                            }

                            set_wave36b_adamw_group_size(1);
                            let mut gp1 = MapGradProvider::<Cuda> { map: map1 };
                            m_g1 = o_g1.step_with(2e-3, m_g1, &mut gp1);

                            set_wave36b_adamw_group_size(group_size);
                            let mut gpn = MapGradProvider::<Cuda> { map: mapn };
                            m_gn = o_gn.step_with(2e-3, m_gn, &mut gpn);
                        }

                        let w1 = flatten_mod(&m_g1);
                        let wn = flatten_mod(&m_gn);
                        let w_err = max_abs_diff(&w1, &wn);
                        assert!(
                            w_err < 1e-7,
                            "G={group_size} clip={clip_opt:?} ema={ema_opt:?} edge weights diff={w_err:.2e}"
                        );
                        // Verify per-param step counters & frozen/thawed divergence
                        assert_eq!(o_gn.param_step(m_gn.p2.id), 4);
                        assert_eq!(o_gn.param_step(m_gn.p0.id), 6);
                        assert_eq!(o_gn.param_step(m_gn.p_frozen.id), 0);

                        if ema_opt.is_some() {
                            // Compare EMA snapshots param-by-param
                            for (&(id1, _), &(idn, _)) in ids_1.iter().zip(ids_n.iter()) {
                                let s1 = o_g1.state_snapshot(id1).unwrap();
                                let sn = o_gn.state_snapshot(idn).unwrap();
                                assert_eq!(s1.step, sn.step);
                                let ee = max_abs_diff(s1.ema.as_ref().unwrap(), sn.ema.as_ref().unwrap());
                                assert!(ee < 1e-7, "G={group_size} ema diff={ee:.2e}");
                            }
                        }

                        // Checkpoint export -> reload onto fresh optimizers -> 1 more grouped step
                        let ckpt1 = o_g1.export_checkpoint(&m_g1);
                        let ckptn = o_gn.export_checkpoint(&m_gn);
                        let mut m_r1 = m_g1.clone();
                        let mut m_rn = m_gn.clone();
                        let mut o_r1 = opt_cfg.init::<AdCuda>();
                        let mut o_rn = opt_cfg.init::<AdCuda>();
                        o_r1.load_checkpoint(&m_r1, &ckpt1, &device).unwrap();
                        o_rn.load_checkpoint(&m_rn, &ckptn, &device).unwrap();
                        let mut map1 = HashMap::new();
                        let mut mapn = HashMap::new();
                        for (slot_i, (&(id1, len), &(idn, _))) in
                            ids_1.iter().zip(ids_n.iter()).enumerate()
                        {
                            if slot_i == 10 {
                                continue;
                            }
                            let gt = Tensor::<Cuda, 1>::from_data(
                                TensorData::new(rand_vec(len, 36_900 + slot_i as u64, 0.3), [len]),
                                &device,
                            );
                            map1.insert(id1, gt.clone());
                            mapn.insert(idn, gt);
                        }
                        set_wave36b_adamw_group_size(1);
                        m_r1 = o_r1.step_with(2e-3, m_r1, &mut MapGradProvider::<Cuda> { map: map1 });
                        set_wave36b_adamw_group_size(group_size);
                        m_rn = o_rn.step_with(2e-3, m_rn, &mut MapGradProvider::<Cuda> { map: mapn });
                        let resume_err = max_abs_diff(&flatten_mod(&m_r1), &flatten_mod(&m_rn));
                        assert!(
                            resume_err < 1e-7,
                            "G={group_size} checkpoint resume diff={resume_err:.2e}"
                        );
                    }
                }
            }

            // -----------------------------------------------------------------
            // 2. 10-step full V4Model (`static` & `smolgen`) + V4MoeModel parity:
            //    G=4 and G=8 vs G=1 on identical gradients (EMA on & off, clip on & off).
            // -----------------------------------------------------------------
            struct CollectIds(Vec<ParamId>);
            impl ModuleVisitor<AdCuda> for CollectIds {
                fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<AdCuda, D>>) {
                    self.0.push(param.id);
                }
            }

            for &smolgen in &[false, true] {
                let cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
                let b = 4usize;
                let n = 8usize;
                let a = 8usize;
                let ent = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(rand_vec(b * n * cfg.entity_dim, 36_301, 0.4), [b, n, cfg.entity_dim]),
                    &device,
                );
                let mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; b * n], [b, n]), &device);
                let mut rng = SplitMix64::new(36_302);
                let codes: Vec<i32> = (0..b * n * n)
                    .map(|_| (rng.next_u64() % PAIR_JOINT_COUNT_TACTICAL as u64) as i32)
                    .collect();
                let pairs = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(codes, [b, n, n]), &device);
                let goal = Tensor::<AdCuda, 2>::from_data(
                    TensorData::new(rand_vec(b * cfg.goal_dim, 36_303, 0.4), [b, cfg.goal_dim]),
                    &device,
                );
                let acts = Tensor::<AdCuda, 3>::from_data(
                    TensorData::new(rand_vec(b * a * cfg.action_dim, 36_304, 0.4), [b, a, cfg.action_dim]),
                    &device,
                );
                let ai = Tensor::<AdCuda, 2, Int>::from_data(
                    TensorData::new((0..b * a).map(|k| (k % n) as i32).collect::<Vec<_>>(), [b, a]),
                    &device,
                );
                let ti = Tensor::<AdCuda, 2, Int>::from_data(
                    TensorData::new((0..b * a).map(|k| ((k + 2) % n) as i32).collect::<Vec<_>>(), [b, a]),
                    &device,
                );
                let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(rand_vec(b * a, 36_305, 1.0), [b, a]), &device);
                let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; b * a], [b, a]), &device);

                for &group_size in &[4usize, 8] {
                    let opt_cfg = V4FusedAdamWConfig::new()
                        .with_weight_decay(1e-4)
                        .with_max_grad_norm(Some(1.0))
                        .with_ema_decay(Some(0.99));

                    let mut m_g1 = V4Model::<AdCuda>::new(cfg, &device);
                    let init_flat = m_g1.flatten_weights();
                    let mut m_gn = V4Model::<AdCuda>::new(cfg, &device)
                        .load_weights_from_flat(&init_flat, &device)
                        .unwrap();

                    let mut f_ids = CollectIds(Vec::new());
                    let mut n_ids = CollectIds(Vec::new());
                    m_g1.visit(&mut f_ids);
                    m_gn.visit(&mut n_ids);
                    let id_map: HashMap<ParamId, ParamId> = f_ids.0.into_iter().zip(n_ids.0).collect();

                    let mut o_g1 = opt_cfg.init::<AdCuda>();
                    let mut o_gn = opt_cfg.init::<AdCuda>();

                    for _ in 0..10 {
                        let out = m_g1.forward(ent.clone(), mask.clone(), pairs.clone(), Some(goal.clone()), acts.clone(), ai.clone(), ti.clone());
                        let loss = masked_t2_kl_loss(out.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                            + out.value.hl_logits.powf_scalar(2.0).mean()
                            + out.policy_q.sibling_q.powf_scalar(2.0).mean();
                        let mut grads = loss.backward();
                        struct Split<'a> {
                            grads: &'a mut <AdCuda as AutodiffBackend>::Gradients,
                            id_map: &'a HashMap<ParamId, ParamId>,
                            m1: HashMap<ParamId, Tensor<Cuda, 1>>,
                            mn: HashMap<ParamId, Tensor<Cuda, 1>>,
                        }
                        impl ModuleVisitor<AdCuda> for Split<'_> {
                            fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<AdCuda, D>>) {
                                if let Some(gt) = p.val().grad_remove(self.grads) {
                                    let len: usize = gt.dims().iter().product();
                                    let flat = gt.reshape([len]);
                                    self.mn.insert(self.id_map[&p.id], flat.clone());
                                    self.m1.insert(p.id, flat);
                                }
                            }
                        }
                        let mut sp = Split {
                            grads: &mut grads,
                            id_map: &id_map,
                            m1: HashMap::new(),
                            mn: HashMap::new(),
                        };
                        m_g1.visit(&mut sp);

                        set_wave36b_adamw_group_size(1);
                        m_g1 = o_g1.step_with(5e-4, m_g1, &mut MapGradProvider::<Cuda> { map: sp.m1 });
                        set_wave36b_adamw_group_size(group_size);
                        m_gn = o_gn.step_with(5e-4, m_gn, &mut MapGradProvider::<Cuda> { map: sp.mn });
                    }

                    let w_err = max_abs_diff(&m_g1.flatten_weights(), &m_gn.flatten_weights());
                    let e_err = max_abs_diff(&o_g1.ema_weights_flat(&m_g1), &o_gn.ema_weights_flat(&m_gn));
                    assert_eq!(o_gn.param_step(m_gn.survival_head.weight.id), 0);
                    assert_eq!(o_gn.param_step(m_gn.enc_linear.weight.id), 10);
                    assert!(w_err < 1e-7, "V4Model smolgen={smolgen} G={group_size} w_err={w_err:.2e}");
                    assert!(e_err < 1e-7, "V4Model smolgen={smolgen} G={group_size} e_err={e_err:.2e}");
                }

                // 10-step V4MoeModel parity (G=8 vs G=1 on identical grads)
                let moe_cfg = cfg.with_moe(8, 2, 128, 128);
                let opt_cfg = V4FusedAdamWConfig::new()
                    .with_weight_decay(1e-4)
                    .with_max_grad_norm(Some(1.0))
                    .with_ema_decay(Some(0.99));

                let mut moe_g1 = V4MoeModel::<AdCuda>::new(moe_cfg, &device).unwrap();
                let mut moe_g8 = moe_g1.clone();
                // Same ParamIds since cloned from identical model; separate optimizers
                let mut om_g1 = opt_cfg.init::<AdCuda>();
                let mut om_g8 = opt_cfg.init::<AdCuda>();

                for _ in 0..10 {
                    let (out, _) = moe_g1.forward_with_counts(ent.clone(), mask.clone(), pairs.clone(), Some(goal.clone()), acts.clone(), ai.clone(), ti.clone());
                    let loss = masked_t2_kl_loss(out.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + out.value.hl_logits.powf_scalar(2.0).mean()
                        + out.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let mut grads = loss.backward();
                    struct PullMoe<'a> {
                        grads: &'a mut <AdCuda as AutodiffBackend>::Gradients,
                        m1: HashMap<ParamId, Tensor<Cuda, 1>>,
                        m8: HashMap<ParamId, Tensor<Cuda, 1>>,
                    }
                    impl ModuleVisitor<AdCuda> for PullMoe<'_> {
                        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<AdCuda, D>>) {
                            if let Some(gt) = p.val().grad_remove(self.grads) {
                                let len: usize = gt.dims().iter().product();
                                let flat = gt.reshape([len]);
                                self.m8.insert(p.id, flat.clone());
                                self.m1.insert(p.id, flat);
                            }
                        }
                    }
                    let mut pm = PullMoe {
                        grads: &mut grads,
                        m1: HashMap::new(),
                        m8: HashMap::new(),
                    };
                    moe_g1.visit(&mut pm);

                    set_wave36b_adamw_group_size(1);
                    moe_g1 = om_g1.step_with(5e-4, moe_g1, &mut MapGradProvider::<Cuda> { map: pm.m1 });
                    set_wave36b_adamw_group_size(8);
                    moe_g8 = om_g8.step_with(5e-4, moe_g8, &mut MapGradProvider::<Cuda> { map: pm.m8 });
                }

                // Compare all MoE params & EMA
                struct FlatAll(Vec<f32>);
                impl ModuleVisitor<AdCuda> for FlatAll {
                    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<AdCuda, D>>) {
                        self.0.extend_from_slice(&p.val().inner().into_data().to_vec::<f32>().unwrap());
                    }
                }
                let mut f1 = FlatAll(Vec::new());
                let mut f8 = FlatAll(Vec::new());
                moe_g1.visit(&mut f1);
                moe_g8.visit(&mut f8);
                let moe_w_err = max_abs_diff(&f1.0, &f8.0);
                assert!(moe_w_err < 1e-7, "V4MoeModel smolgen={smolgen} G=8 w_err={moe_w_err:.2e}");
            }
            eprintln!("[Wave36B Grouped AdamW parity] G=4 & G=8 vs G=1: V4Model + V4MoeModel + frozen/thawed + NaN/Inf/1e20 + ckpt resume ALL < 1e-7 PASS");
        }

        #[test]
        fn v4_optim_cuda_threshold_straddle_parity() {
            let _guard = Wave36bOptimGuard::new();
            let device = CudaDevice::default();

            let g_at = MAX_SAFE_GRAD_FOR_SQ;
            let g_over = f32::from_bits(MAX_SAFE_GRAD_FOR_SQ.to_bits() + 1);
            let g_mid = 1.1e18f32;
            assert!(g_at < g_over && g_over < g_mid && (g_over * g_over) > MAX_SAFE_GRAD_SQ);

            #[derive(burn_core::module::Module, Debug)]
            struct StraddleGroupMod<B: Backend> {
                p0: Param<Tensor<B, 1>>,
                p1: Param<Tensor<B, 1>>,
                p2: Param<Tensor<B, 1>>,
                p3: Param<Tensor<B, 1>>,
                p4: Param<Tensor<B, 1>>,
                p5: Param<Tensor<B, 1>>,
                p6: Param<Tensor<B, 1>>,
                p7: Param<Tensor<B, 1>>,
                p_large: Param<Tensor<B, 1>>,
            }

            let make_mod = || -> StraddleGroupMod<AdCuda> {
                let mk = |n: usize, seed: u64| {
                    Param::from_tensor(
                        Tensor::<AdCuda, 1>::from_data(TensorData::new(rand_vec(n, seed, 0.5), [n]), &device)
                            .require_grad(),
                    )
                };
                StraddleGroupMod {
                    p0: mk(16, 38_100),
                    p1: mk(16, 38_101),
                    p2: mk(16, 38_102),
                    p3: mk(16, 38_103),
                    p4: mk(16, 38_104),
                    p5: mk(16, 38_105),
                    p6: mk(16, 38_106),
                    p7: mk(16, 38_107),
                    p_large: mk(4200, 38_108),
                }
            };

            let collect = |m: &StraddleGroupMod<AdCuda>| -> (Vec<(ParamId, usize)>, Vec<Vec<f32>>) {
                struct V(Vec<(ParamId, usize)>, Vec<Vec<f32>>);
                impl ModuleVisitor<AdCuda> for V {
                    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<AdCuda, D>>) {
                        let data = p.val().inner().into_data().to_vec::<f32>().unwrap();
                        self.0.push((p.id, data.len()));
                        self.1.push(data);
                    }
                }
                let mut v = V(Vec::new(), Vec::new());
                m.visit(&mut v);
                (v.0, v.1)
            };

            // 4 execution paths that MUST agree bit-for-bit on accept/reject and within 1e-6 on values:
            //   (name, use_cubecl_fused, group_size, max_bindings_override)
            let paths: &[(&str, bool, usize, u32)] = &[
                ("burn_fallback", false, 1, 0),
                ("cubecl_g1", true, 1, 0),
                ("cubecl_g8", true, 8, 0),
                ("binding_limit_6", true, 8, 6),
            ];

            // Case A: Unclipped per-lane straddling (g_at, -g_at accept; g_over, -g_over, ±1.1e18 reject)
            for &ema_opt in &[None, Some(0.95f32)] {
                let opt_cfg = V4FusedAdamWConfig::new()
                    .with_weight_decay(1e-2)
                    .with_max_grad_norm(None)
                    .with_ema_decay(ema_opt);
                let mut ref_weights: Option<Vec<Vec<f32>>> = None;
                let mut ref_emas: Option<Vec<Vec<f32>>> = None;

                for &(pname, use_cubecl, gs, max_bind) in paths {
                    set_wave36b_adamw_group_size(gs);
                    set_wave36b_max_bindings_override(max_bind);
                    let mut m = make_mod();
                    let (ids, before) = collect(&m);
                    let mut opt = opt_cfg.init::<AdCuda>().with_cubecl_fused(use_cubecl);

                    let mut gmap = HashMap::new();
                    for (slot, &(id, len)) in ids.iter().enumerate() {
                        let mut g = vec![0.125f32; len];
                        g[0] = g_at;
                        g[1] = -g_at;
                        g[2] = g_over;
                        g[3] = -g_over;
                        g[4] = g_mid;
                        g[5] = -g_mid;
                        g[6] = f32::NAN;
                        g[7] = f32::INFINITY;
                        if slot == 8 {
                            g[len - 2] = g_at;
                            g[len - 1] = g_over;
                        }
                        gmap.insert(id, Tensor::<Cuda, 1>::from_data(TensorData::new(g, [len]), &device));
                    }
                    m = opt.step_with(1e-2, m, &mut MapGradProvider::<Cuda> { map: gmap });
                    let (_, after) = collect(&m);

                    for (slot, (b_v, a_v)) in before.iter().zip(after.iter()).enumerate() {
                        assert!(a_v.iter().all(|v| v.is_finite()), "{pname} slot={slot} non-finite");
                        assert_ne!(a_v[0].to_bits(), b_v[0].to_bits(), "{pname} slot={slot} +g_at must update");
                        assert_ne!(a_v[1].to_bits(), b_v[1].to_bits(), "{pname} slot={slot} -g_at must update");
                        assert_eq!(a_v[2].to_bits(), b_v[2].to_bits(), "{pname} slot={slot} +g_over must skip");
                        assert_eq!(a_v[3].to_bits(), b_v[3].to_bits(), "{pname} slot={slot} -g_over must skip");
                        assert_eq!(a_v[4].to_bits(), b_v[4].to_bits(), "{pname} slot={slot} +1.1e18 must skip");
                        assert_eq!(a_v[5].to_bits(), b_v[5].to_bits(), "{pname} slot={slot} -1.1e18 must skip");
                        assert_eq!(a_v[6].to_bits(), b_v[6].to_bits(), "{pname} slot={slot} NaN must skip");
                        assert_eq!(a_v[7].to_bits(), b_v[7].to_bits(), "{pname} slot={slot} Inf must skip");
                        if slot == 8 {
                            let n = b_v.len();
                            assert_ne!(a_v[n - 2].to_bits(), b_v[n - 2].to_bits(), "{pname} large +g_at must update");
                            assert_eq!(a_v[n - 1].to_bits(), b_v[n - 1].to_bits(), "{pname} large +g_over must skip");
                        }
                    }

                    let emas: Vec<Vec<f32>> = if ema_opt.is_some() {
                        ids.iter()
                            .map(|&(id, _)| opt.state_snapshot(id).unwrap().ema.unwrap())
                            .collect()
                    } else {
                        Vec::new()
                    };

                    if let Some(ref rw) = ref_weights {
                        for (slot, (r, a)) in rw.iter().zip(after.iter()).enumerate() {
                            let diff = max_abs_diff(r, a);
                            assert!(diff < 1e-6, "unclipped {pname} ema={ema_opt:?} slot={slot} vs burn_fallback diff={diff:.2e}");
                        }
                        if ema_opt.is_some() {
                            for (slot, (r, a)) in ref_emas.as_ref().unwrap().iter().zip(emas.iter()).enumerate() {
                                let diff = max_abs_diff(r, a);
                                assert!(diff < 1e-6, "unclipped {pname} EMA slot={slot} vs burn_fallback diff={diff:.2e}");
                            }
                        }
                    } else {
                        ref_weights = Some(after);
                        ref_emas = Some(emas);
                    }
                }
            }

            // Case B: Clipped straddling with huge max_norm (s_clamped == 1.0) and normal clip (max_norm == 1.0)
            for &(clip_norm, expect_over_updates) in &[(1e20f32, false), (1.0f32, true)] {
                for &ema_opt in &[None, Some(0.95f32)] {
                    let opt_cfg = V4FusedAdamWConfig::new()
                        .with_weight_decay(1e-2)
                        .with_max_grad_norm(Some(clip_norm))
                        .with_ema_decay(ema_opt);
                    let mut ref_weights: Option<Vec<Vec<f32>>> = None;

                    for &(pname, use_cubecl, gs, max_bind) in paths {
                        set_wave36b_adamw_group_size(gs);
                        set_wave36b_max_bindings_override(max_bind);
                        let mut m = make_mod();
                        let (ids, before) = collect(&m);
                        let mut opt = opt_cfg.init::<AdCuda>().with_cubecl_fused(use_cubecl);

                        // Assign each slot a distinct straddling gradient norm:
                        //   slot 0: g_at (norm_sq == MAX_SAFE_GRAD_SQ -> ALWAYS accepts)
                        //   slot 1: -g_at (ALWAYS accepts)
                        //   slot 2: g_over (norm_sq > MAX_SAFE_GRAD_SQ -> rejects when clip_norm=1e20, accepts when 1.0)
                        //   slot 3: -g_over
                        //   slot 4: 1.1e18
                        //   slot 5: 0.25 (normal)
                        //   slot 6: g_at (accepts)
                        //   slot 7: g_over
                        //   slot 8 (large, len=4200): g_over (tests Stage-1/Stage-2 large clip path!)
                        let slot_vals = [g_at, -g_at, g_over, -g_over, g_mid, 0.25f32, g_at, g_over, g_over];
                        let mut gmap = HashMap::new();
                        for (slot, &(id, len)) in ids.iter().enumerate() {
                            let mut g = vec![0.0f32; len];
                            g[0] = slot_vals[slot];
                            gmap.insert(id, Tensor::<Cuda, 1>::from_data(TensorData::new(g, [len]), &device));
                        }
                        m = opt.step_with(1e-2, m, &mut MapGradProvider::<Cuda> { map: gmap });
                        let (_, after) = collect(&m);

                        for (slot, (b_v, a_v)) in before.iter().zip(after.iter()).enumerate() {
                            assert!(a_v.iter().all(|v| v.is_finite()), "clip={clip_norm} {pname} slot={slot} non-finite");
                            let is_over = matches!(slot, 2 | 3 | 4 | 7 | 8);
                            let should_update = !is_over || expect_over_updates;
                            if should_update {
                                assert_ne!(a_v[0].to_bits(), b_v[0].to_bits(), "clip={clip_norm} {pname} slot={slot} must update");
                            } else {
                                assert_eq!(a_v, b_v, "clip={clip_norm} {pname} slot={slot} must skip");
                            }
                        }

                        if let Some(ref rw) = ref_weights {
                            for (slot, (r, a)) in rw.iter().zip(after.iter()).enumerate() {
                                let diff = max_abs_diff(r, a);
                                assert!(diff < 1e-6, "clip={clip_norm} {pname} ema={ema_opt:?} slot={slot} vs burn_fallback diff={diff:.2e}");
                            }
                        } else {
                            ref_weights = Some(after);
                        }
                    }
                }
            }

            set_wave36b_max_bindings_override(0);
            set_wave36b_adamw_group_size(DEFAULT_CUDA_GROUPED_SMALL_ARITY);
            eprintln!("[Wave38C V4FusedAdamW threshold straddle parity] Burn fallback == G1 == G8 == binding-limit(6) across small/large x EMA on/off x clip off/1e20/1.0 PASS");
        }

        #[ignore = "Wave 36B RTX 5070 Ti synchronized A/B benchmark for Grouped V4FusedAdamW (G=1 vs G=4 vs G=8)"]
        #[test]
        fn v4_wave36b_cuda_grouped_adamw_ab_bench() {
            use crate::v4_moe_burn::V4MoeModel;

            let _guard = Wave36bOptimGuard::new();
            let device = CudaDevice::default();

            struct BorrowMapProvider<'a>(&'a HashMap<ParamId, Tensor<Cuda, 1>>);
            impl GradProvider<AdCuda> for BorrowMapProvider<'_> {
                fn take_grad<const D: usize>(
                    &mut self,
                    id: ParamId,
                    tensor: &Tensor<AdCuda, D>,
                ) -> Option<Tensor<Cuda, D>> {
                    let dims = tensor.dims();
                    self.0.get(&id).cloned().map(|g| g.reshape(dims))
                }
            }

            // -----------------------------------------------------------------
            // Part 1: Isolated V4FusedAdamW (G=1 vs G=4 vs G=8 x max_elems {4096, 16384, 65536})
            // -----------------------------------------------------------------
            let iso_modes: &[(&str, usize, usize)] = &[
                ("G1", 1, 65536),
                ("G4_4k", 4, 4096),
                ("G4_16k", 4, 16384),
                ("G4_64k", 4, 65536),
                ("G8_4k", 8, 4096),
                ("G8_16k", 8, 16384),
                ("G8_64k", 8, 65536),
            ];

            for &(tag, smolgen, is_moe) in &[
                ("V4_static", false, false),
                ("V4_smolgen", true, false),
                ("MoE_static", false, true),
                ("MoE_smolgen", true, true),
            ] {
                let cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
                let b_s = 16usize;
                let n_s = 16usize;
                let a_s = 16usize;
                let ent = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; b_s * n_s * cfg.entity_dim], [b_s, n_s, cfg.entity_dim]), &device);
                let mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; b_s * n_s], [b_s, n_s]), &device);
                let pairs = Tensor::<AdCuda, 3, Int>::from_data(TensorData::new(vec![0i32; b_s * n_s * n_s], [b_s, n_s, n_s]), &device);
                let goal = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.25f32; b_s * cfg.goal_dim], [b_s, cfg.goal_dim]), &device);
                let acts = Tensor::<AdCuda, 3>::from_data(TensorData::new(vec![0.1f32; b_s * a_s * cfg.action_dim], [b_s, a_s, cfg.action_dim]), &device);
                let ai = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(vec![0i32; b_s * a_s], [b_s, a_s]), &device);
                let ti = Tensor::<AdCuda, 2, Int>::from_data(TensorData::new(vec![1i32; b_s * a_s], [b_s, a_s]), &device);
                let t_pol = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![0.05f32; b_s * a_s], [b_s, a_s]), &device);
                let a_mask = Tensor::<AdCuda, 2>::from_data(TensorData::new(vec![1.0f32; b_s * a_s], [b_s, a_s]), &device);

                let opt_cfg = V4FusedAdamWConfig::new()
                    .with_weight_decay(1e-4)
                    .with_max_grad_norm(Some(1.0))
                    .with_ema_decay(Some(0.995));

                if !is_moe {
                    let base_m = V4Model::<AdCuda>::new(cfg, &device);
                    let o = base_m.forward(ent.clone(), mask.clone(), pairs.clone(), Some(goal.clone()), acts.clone(), ai.clone(), ti.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.mean()
                        + o.policy_q.sibling_q.mean()
                        + base_m.forward_survival(o.tokens).mean();
                    let mut g = l.backward();
                    struct Pull<'a>(&'a mut <AdCuda as AutodiffBackend>::Gradients, HashMap<ParamId, Tensor<Cuda, 1>>);
                    impl ModuleVisitor<AdCuda> for Pull<'_> {
                        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<AdCuda, D>>) {
                            if let Some(gt) = p.val().grad_remove(self.0) {
                                let len: usize = gt.dims().iter().product();
                                self.1.insert(p.id, gt.reshape([len]));
                            }
                        }
                    }
                    let mut pull = Pull(&mut g, HashMap::new());
                    base_m.visit(&mut pull);
                    let grad_tpl = pull.1;
                    let n_params = grad_tpl.len();

                    let mut models: Vec<V4Model<AdCuda>> = iso_modes.iter().map(|_| base_m.clone()).collect();
                    let mut optims: Vec<V4FusedAdamW<AdCuda>> = iso_modes.iter().map(|_| opt_cfg.init::<AdCuda>()).collect();
                    for (mi, &(_, gs, me)) in iso_modes.iter().enumerate() {
                        set_wave36b_adamw_group_size(gs);
                        set_wave36b_adamw_max_elems(me);
                        for _ in 0..3 {
                            let m = models[mi].clone();
                            models[mi] = optims[mi].step_with(4e-4, m, &mut BorrowMapProvider(&grad_tpl));
                        }
                    }
                    AdCuda::sync(&device).unwrap();

                    let rounds = 10usize;
                    let inner = 10usize;
                    let mut times: Vec<Vec<f64>> = vec![Vec::with_capacity(rounds); iso_modes.len()];
                    for _ in 0..rounds {
                        for (mi, &(_, gs, me)) in iso_modes.iter().enumerate() {
                            set_wave36b_adamw_group_size(gs);
                            set_wave36b_adamw_max_elems(me);
                            AdCuda::sync(&device).unwrap();
                            let t0 = Instant::now();
                            for _ in 0..inner {
                                let m = models[mi].clone();
                                models[mi] = optims[mi].step_with(4e-4, m, &mut BorrowMapProvider(&grad_tpl));
                            }
                            AdCuda::sync(&device).unwrap();
                            times[mi].push(t0.elapsed().as_secs_f64() * 1e3 / inner as f64);
                        }
                    }
                    let mut line = format!("[W36B ISO {tag:11} p={n_params:2}]");
                    let mut base_med = 1.0f64;
                    for (mi, &(name, _, _)) in iso_modes.iter().enumerate() {
                        times[mi].sort_by(|a, b| a.total_cmp(b));
                        let med = times[mi][rounds / 2];
                        if mi == 0 {
                            base_med = med;
                        }
                        let _ = write!(line, " {name}={:.3}/{med:.3}ms({:.2}x)", times[mi][0], base_med / med);
                    }
                    eprintln!("{line}");
                } else {
                    let moe_cfg = cfg.with_moe(8, 2, 128, 128);
                    let base_m = V4MoeModel::<AdCuda>::new(moe_cfg, &device).unwrap();
                    let (o, _) = base_m.forward_with_counts(ent.clone(), mask.clone(), pairs.clone(), Some(goal.clone()), acts.clone(), ai.clone(), ti.clone());
                    let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                        + o.value.hl_logits.mean()
                        + o.policy_q.sibling_q.mean();
                    let mut g = l.backward();
                    struct Pull<'a>(&'a mut <AdCuda as AutodiffBackend>::Gradients, HashMap<ParamId, Tensor<Cuda, 1>>);
                    impl ModuleVisitor<AdCuda> for Pull<'_> {
                        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<AdCuda, D>>) {
                            if let Some(gt) = p.val().grad_remove(self.0) {
                                let len: usize = gt.dims().iter().product();
                                self.1.insert(p.id, gt.reshape([len]));
                            }
                        }
                    }
                    let mut pull = Pull(&mut g, HashMap::new());
                    base_m.visit(&mut pull);
                    let grad_tpl = pull.1;
                    let n_params = grad_tpl.len();

                    let mut models: Vec<V4MoeModel<AdCuda>> = iso_modes.iter().map(|_| base_m.clone()).collect();
                    let mut optims: Vec<V4FusedAdamW<AdCuda>> = iso_modes.iter().map(|_| opt_cfg.init::<AdCuda>()).collect();
                    for (mi, &(_, gs, me)) in iso_modes.iter().enumerate() {
                        set_wave36b_adamw_group_size(gs);
                        set_wave36b_adamw_max_elems(me);
                        for _ in 0..3 {
                            let m = models[mi].clone();
                            models[mi] = optims[mi].step_with(4e-4, m, &mut BorrowMapProvider(&grad_tpl));
                        }
                    }
                    AdCuda::sync(&device).unwrap();

                    let rounds = 10usize;
                    let inner = 10usize;
                    let mut times: Vec<Vec<f64>> = vec![Vec::with_capacity(rounds); iso_modes.len()];
                    for _ in 0..rounds {
                        for (mi, &(_, gs, me)) in iso_modes.iter().enumerate() {
                            set_wave36b_adamw_group_size(gs);
                            set_wave36b_adamw_max_elems(me);
                            AdCuda::sync(&device).unwrap();
                            let t0 = Instant::now();
                            for _ in 0..inner {
                                let m = models[mi].clone();
                                models[mi] = optims[mi].step_with(4e-4, m, &mut BorrowMapProvider(&grad_tpl));
                            }
                            AdCuda::sync(&device).unwrap();
                            times[mi].push(t0.elapsed().as_secs_f64() * 1e3 / inner as f64);
                        }
                    }
                    let mut line = format!("[W36B ISO {tag:11} p={n_params:2}]");
                    let mut base_med = 1.0f64;
                    for (mi, &(name, _, _)) in iso_modes.iter().enumerate() {
                        times[mi].sort_by(|a, b| a.total_cmp(b));
                        let med = times[mi][rounds / 2];
                        if mi == 0 {
                            base_med = med;
                        }
                        let _ = write!(line, " {name}={:.3}/{med:.3}ms({:.2}x)", times[mi][0], base_med / med);
                    }
                    eprintln!("{line}");
                }
            }

            // -----------------------------------------------------------------
            // Part 2: Full Training Step A/B (G=1 vs G=4 vs G=8, AMP-BF16, B=512, N=16/32/64)
            // -----------------------------------------------------------------
            let bs = 512usize;
            let ba = 16usize;
            let full_modes: &[(&str, usize, usize)] = &[
                ("G1", 1, 65536),
                ("G4", 4, 65536),
                ("G8", 8, 65536),
            ];
            let opt_cfg = V4FusedAdamWConfig::new()
                .with_weight_decay(1e-4)
                .with_max_grad_norm(Some(1.0))
                .with_ema_decay(Some(0.995));

            for &(tag, smolgen, is_moe) in &[
                ("V4_static", false, false),
                ("V4_smolgen", true, false),
                ("MoE_static", false, true),
                ("MoE_smolgen", true, true),
            ] {
                let cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
                for &bn in &[16usize, 32, 64] {
                    let mut rng = SplitMix64::new(36_700 + bn as u64 + u64::from(smolgen) * 31);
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

                    let rounds = if bn >= 64 { 6usize } else { 8usize };
                    let mut times: Vec<Vec<f64>> = vec![Vec::with_capacity(rounds); full_modes.len()];

                    if !is_moe {
                        let mut models: Vec<V4Model<AdCuda>> = full_modes.iter().map(|_| V4Model::<AdCuda>::new(cfg, &device).with_amp_bf16(true)).collect();
                        let mut optims: Vec<V4FusedAdamW<AdCuda>> = full_modes.iter().map(|_| opt_cfg.init::<AdCuda>()).collect();
                        for (mi, &(_, gs, me)) in full_modes.iter().enumerate() {
                            set_wave36b_adamw_group_size(gs);
                            set_wave36b_adamw_max_elems(me);
                            for _ in 0..2 {
                                let o = models[mi].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                    + o.value.hl_logits.mean()
                                    + o.policy_q.sibling_q.mean();
                                let g = l.backward();
                                let m = models[mi].clone();
                                models[mi] = optims[mi].step(4e-4, m, g);
                            }
                        }
                        AdCuda::sync(&device).unwrap();
                        for _ in 0..rounds {
                            for (mi, &(_, gs, me)) in full_modes.iter().enumerate() {
                                set_wave36b_adamw_group_size(gs);
                                set_wave36b_adamw_max_elems(me);
                                AdCuda::sync(&device).unwrap();
                                let t0 = Instant::now();
                                let o = models[mi].forward(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                    + o.value.hl_logits.mean()
                                    + o.policy_q.sibling_q.mean();
                                let g = l.backward();
                                let m = models[mi].clone();
                                models[mi] = optims[mi].step(4e-4, m, g);
                                AdCuda::sync(&device).unwrap();
                                times[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                            }
                        }
                    } else {
                        let moe_cfg = cfg.with_moe(8, 2, 128, 128);
                        let mut models: Vec<V4MoeModel<AdCuda>> = full_modes.iter().map(|_| V4MoeModel::<AdCuda>::new(moe_cfg, &device).unwrap().with_amp_bf16(true)).collect();
                        let mut optims: Vec<V4FusedAdamW<AdCuda>> = full_modes.iter().map(|_| opt_cfg.init::<AdCuda>()).collect();
                        for (mi, &(_, gs, me)) in full_modes.iter().enumerate() {
                            set_wave36b_adamw_group_size(gs);
                            set_wave36b_adamw_max_elems(me);
                            for _ in 0..2 {
                                let (o, lc) = models[mi].forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                    + o.value.hl_logits.mean()
                                    + o.policy_q.sibling_q.mean();
                                let g = l.backward();
                                let m = models[mi].clone();
                                let mut next = optims[mi].step(4e-4, m, g);
                                next.apply_routing_bias_updates_device(&lc);
                                models[mi] = next;
                            }
                        }
                        AdCuda::sync(&device).unwrap();
                        for _ in 0..rounds {
                            for (mi, &(_, gs, me)) in full_modes.iter().enumerate() {
                                set_wave36b_adamw_group_size(gs);
                                set_wave36b_adamw_max_elems(me);
                                AdCuda::sync(&device).unwrap();
                                let t0 = Instant::now();
                                let (o, lc) = models[mi].forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), ai_t.clone(), ti_t.clone());
                                let l = masked_t2_kl_loss(o.policy_q.policy_logits, t_pol.clone(), a_mask.clone(), 2.0)
                                    + o.value.hl_logits.mean()
                                    + o.policy_q.sibling_q.mean();
                                let g = l.backward();
                                let m = models[mi].clone();
                                let mut next = optims[mi].step(4e-4, m, g);
                                next.apply_routing_bias_updates_device(&lc);
                                models[mi] = next;
                                AdCuda::sync(&device).unwrap();
                                times[mi].push(t0.elapsed().as_secs_f64() * 1e3);
                            }
                        }
                    }

                    let mut line = format!("[W36B FULL {tag:11} N={bn:2} B={bs}]");
                    let mut base_med = 1.0f64;
                    for (mi, &(name, _, _)) in full_modes.iter().enumerate() {
                        times[mi].sort_by(|a, b| a.total_cmp(b));
                        let med = times[mi][rounds / 2];
                        if mi == 0 {
                            base_med = med;
                        }
                        let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", times[mi][0], base_med / med);
                    }
                    eprintln!("{line}");
                }
            }
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn wave45c_optim_device_validation_and_checkpoint_guard() {
        use burn_ndarray::{NdArray, NdArrayDevice};
        type AdNd = Autodiff<NdArray<f32>>;

        #[derive(Module, Debug)]
        struct TinyMod<B: Backend> {
            w: Param<Tensor<B, 1>>,
        }

        let dev = NdArrayDevice::Cpu;
        let model = TinyMod::<AdNd> {
            w: Param::from_tensor(
                Tensor::<AdNd, 1>::from_data(TensorData::new(vec![1.0f32, -2.0], [2]), &dev)
                    .require_grad(),
            ),
        };
        let mut opt = V4FusedAdamW::<AdNd>::new(V4FusedAdamWConfig::default());
        let grads = (model.w.val().square().sum()).backward();
        let model = opt.step(1e-3, model, grads);
        let ckpt = opt.export_checkpoint(&model);

        // Matching device loads cleanly.
        let mut opt2 = V4FusedAdamW::<AdNd>::new(V4FusedAdamWConfig::default());
        opt2.load_checkpoint(&model, &ckpt, &dev)
            .expect("matching device checkpoint must load");

        // When gpu-cuda is compiled, verify inner_tensor_on_cuda_device rejects non-CUDA backend
        // tensors cleanly without touching any GPU hardware.
        #[cfg(feature = "gpu-cuda")]
        {
            let cpu_t = Tensor::<NdArray<f32>, 1>::zeros([2], &dev);
            let cuda_dev0 = burn_cuda::CudaDevice::new(0);
            assert!(
                !cubecl_impl::inner_tensor_on_cuda_device(&cpu_t, &cuda_dev0),
                "non-CUDA tensor must not pass CUDA device equality check"
            );
        }
    }
}
