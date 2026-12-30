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

/// Numerical floor inside `sqrt(grad_norm_sq + CLIP_NORM_SQ_EPS)` for device-side L2 clipping.
/// Prevents division by zero / NaN on all-zero gradients while staying identical to exact L2 norm
/// (`< 1e-9` relative difference for any norm `>= 1e-3`).
const CLIP_NORM_SQ_EPS: f32 = 1e-12;

/// Threshold (in scalar elements) below which per-param L2 clipping + AdamW + EMA executes in a
/// single 256-thread workgroup (`1` kernel launch, `0` intermediate buffers, L1-resident gradient
/// reuse).
#[cfg(feature = "gpu-cubecl")]
const SMALL_SINGLE_CTA_MAX_ELEMS: usize = 4096;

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
    /// count and shapes).
    pub fn load_checkpoint<M: AutodiffModule<B>>(
        &mut self,
        model: &M,
        ckpt: &FusedAdamWCheckpoint,
        device: &B::Device,
    ) -> Result<(), String> {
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

        if collector.ids.len() != ckpt.params.len() {
            return Err(format!(
                "optimizer checkpoint param count mismatch: expected {}, got {}",
                collector.ids.len(),
                ckpt.params.len()
            ));
        }

        let mut new_states = HashMap::with_capacity(collector.ids.len());
        for (idx, ((id, dims), snap_opt)) in
            collector.ids.into_iter().zip(ckpt.params.iter()).enumerate()
        {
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
        #[cfg(feature = "gpu-cuda")]
        if TypeId::of::<Inner>() == TypeId::of::<Cuda>() {
            return cubecl_impl::step_param_cube::<Inner, CudaRuntime, i32, u8, D>(
                p, grad, m_in, v_in, ema_in, scalars,
            );
        }
        #[cfg(feature = "gpu-wgpu")]
        {
            if TypeId::of::<Inner>() == TypeId::of::<Wgpu<f32, i32, u32>>() {
                return cubecl_impl::step_param_cube::<Inner, WgpuRuntime, i32, u32, D>(
                    p, grad, m_in, v_in, ema_in, scalars,
                );
            }
            if TypeId::of::<Inner>() == TypeId::of::<Wgpu<f32, i32, u8>>() {
                return cubecl_impl::step_param_cube::<Inner, WgpuRuntime, i32, u8, D>(
                    p, grad, m_in, v_in, ema_in, scalars,
                );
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
        #[cfg(feature = "gpu-cuda")]
        if TypeId::of::<Inner>() == TypeId::of::<Cuda>() {
            return cubecl_impl::ema_only_cube::<Inner, CudaRuntime, i32, u8, D>(
                ema_in, p, eff_decay,
            );
        }
        #[cfg(feature = "gpu-wgpu")]
        {
            if TypeId::of::<Inner>() == TypeId::of::<Wgpu<f32, i32, u32>>() {
                return cubecl_impl::ema_only_cube::<Inner, WgpuRuntime, i32, u32, D>(
                    ema_in, p, eff_decay,
                );
            }
            if TypeId::of::<Inner>() == TypeId::of::<Wgpu<f32, i32, u8>>() {
                return cubecl_impl::ema_only_cube::<Inner, WgpuRuntime, i32, u8, D>(
                    ema_in, p, eff_decay,
                );
            }
        }
    }
    #[cfg(not(feature = "gpu-cubecl"))]
    let _ = use_cubecl_fused;
    let len: usize = p.dims().iter().product();
    let one_minus = 1.0f32 - eff_decay;
    ema_in * eff_decay + p.reshape([len]) * one_minus
}

/// Max per-element `|g|` whose square (`1e36`) stays safely below `f32::MAX` (`~3.4e38`)
/// so `g * g` in AdamW's second moment `v` cannot overflow to `+Inf` / `NaN`.
const MAX_SAFE_GRAD_FOR_SQ: f32 = 1e18f32;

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
            .lower_equal_elem(MAX_SAFE_GRAD_FOR_SQ * MAX_SAFE_GRAD_FOR_SQ);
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
            let vn = v.clone() * s.beta2 + g_clipped.square() * s.one_minus_b2;
            (m, v, mn, vn)
        }
        _ => {
            let z = p_flat.zeros_like();
            let mn = g_clipped.clone() * s.one_minus_b1;
            let vn = g_clipped.square() * s.one_minus_b2;
            (z.clone(), z, mn, vn)
        }
    };

    let denom = (v_cand.clone() * s.inv_bc2).sqrt() + s.eps;
    let p_cand = p_flat.clone() * s.wd_scale - (m_cand.clone() * s.step_size) / denom;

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

    /// Returns `true` iff `x` is finite (`exp != 0xFF`, i.e., neither `NaN` nor `±Inf`).
    /// Uses IEEE-754 integer bit inspection (`u32::reinterpret`) so it is 100% immune to
    /// fast-math / NaN comparison quirks across CUDA, Vulkan/SPIR-V, DX12, and Metal.
    #[cube]
    fn is_finite_bits_f32(x: f32) -> bool {
        let exp_bits = u32::reinterpret(x) & 0x7F80_0000u32;
        exp_bits < 0x7F80_0000u32
    }

    /// Returns `true` iff `x` is finite and `|x| < 2^60` (~1.15e18) so `x * x` stays strictly
    /// below `2^120` (~1.33e36 < `f32::MAX`), preventing `v` overflow to `+Inf` / `NaN`.
    #[cube]
    fn is_safe_grad_f32(x: f32) -> bool {
        let exp_bits = u32::reinterpret(x) & 0x7F80_0000u32;
        exp_bits < 0x5D80_0000u32
    }

    /// Returns `true` iff every lane in `v` is finite and safe to square (`|x| < 2^60`).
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
    /// `norm_sq` is `NaN`/`Inf`/negative or post-clip `g_scaled^2` would exceed `2^120` (`~1.33e36`).
    /// Uses pure integer bit inspection + imperative `let mut` (portable across CUDA & WGSL/SPIR-V).
    #[cube]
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
                let scaled_exp = u32::reinterpret(scaled_sq) & 0x7F80_0000u32;
                if scaled_exp < 0x7B80_0000u32 {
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

    // Kernel names carry a `_v2` suffix to invalidate CubeCL 0.10's on-disk PTX cache
    // (keyed by kernel struct name + comptime args, without hashing kernel body IR).
    #[cube(launch_unchecked)]
    fn fused_adamw_small_v2_kernel<N: Size>(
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
        let wd_v = Vector::<f32, N>::new(wd_scale);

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
                    let p_new = p_in[i] * wd_v - (m_new * step_v) / denom;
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
                    let p_new = p_in[i] * wd_v - (m_new * step_v) / denom;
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
                            p_v[k] = p_v[k] * wd_scale - (mk * step_size) / dk;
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
    fn fused_adamw_small_ema_v2_kernel<N: Size>(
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
        let wd_v = Vector::<f32, N>::new(wd_scale);
        let ed_v = Vector::<f32, N>::new(ema_decay);
        let eom_v = Vector::<f32, N>::new(ema_one_minus);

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
                    let p_new = p_in[i] * wd_v - (m_new * step_v) / denom;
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
                    let p_new = p_in[i] * wd_v - (m_new * step_v) / denom;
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
                            let pk = p_v[k] * wd_scale - (mk * step_size) / dk;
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

    #[cube(launch_unchecked)]
    fn fused_adamw_large_v2_kernel<N: Size>(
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
    ) {
        let tid = UNIT_POS_X as usize;
        let idx = (CUBE_POS_X as usize) * 256 + tid;

        let clip_scale = if comptime!(has_clip) {
            load_clip_scale_from_partials(partials, num_partials, max_norm)
        } else {
            f32::new(1.0f32)
        };

        if idx >= len_vec {
            terminate!();
        }

        let zero_v = Vector::<f32, N>::new(0.0f32);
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
            let p_new = p_in[idx] * Vector::<f32, N>::new(wd_scale)
                - (m_new * Vector::<f32, N>::new(step_size)) / denom;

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
                let p_new = p_in[idx] * Vector::<f32, N>::new(wd_scale)
                    - (m_new * Vector::<f32, N>::new(step_size)) / denom;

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
                        p_v[k] = p_v[k] * wd_scale - (mk * step_size) / dk;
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
    fn fused_adamw_large_ema_v2_kernel<N: Size>(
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
    ) {
        let tid = UNIT_POS_X as usize;
        let idx = (CUBE_POS_X as usize) * 256 + tid;

        let clip_scale = if comptime!(has_clip) {
            load_clip_scale_from_partials(partials, num_partials, max_norm)
        } else {
            f32::new(1.0f32)
        };

        if idx >= len_vec {
            terminate!();
        }

        let zero_v = Vector::<f32, N>::new(0.0f32);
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
            let p_new = p_in[idx] * Vector::<f32, N>::new(wd_scale)
                - (m_new * Vector::<f32, N>::new(step_size)) / denom;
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
                let p_new = p_in[idx] * Vector::<f32, N>::new(wd_scale)
                    - (m_new * Vector::<f32, N>::new(step_size)) / denom;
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
                        let pk = p_v[k] * wd_scale - (mk * step_size) / dk;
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
                            fused_adamw_small_ema_v2_kernel::launch_unchecked(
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
                            );
                        }
                    } else {
                        unsafe {
                            fused_adamw_small_v2_kernel::launch_unchecked(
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
                            );
                        }
                    }
                } else {
                    let (partials_buf, num_partials) = if has_clip {
                        let k = len_vec.div_ceil(256).clamp(1, MAX_NORM_PARTIAL_BLOCKS);
                        let partials = empty_device_contiguous_dtype(
                            p_in.client.clone(),
                            p_in.device.clone(),
                            Shape::from([k]),
                            DType::F32,
                        );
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
                        (partials, k)
                    } else {
                        // Dead-code eliminated by `comptime!(has_clip)`.
                        (p_in.clone(), 0usize)
                    };

                    let grid = CubeCount::Static(len_vec.div_ceil(256) as u32, 1, 1);
                    if let (Some(ema_o), Some(eff_decay)) = (ema_out.as_ref(), s.ema_eff_decay) {
                        unsafe {
                            fused_adamw_large_ema_v2_kernel::launch_unchecked(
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
                            );
                        }
                    } else {
                        unsafe {
                            fused_adamw_large_v2_kernel::launch_unchecked(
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
    use burn_core::tensor::{Int, TensorData};
    use cortex_env::SplitMix64;

    use crate::v4_burn::{V4GpuEma, V4Model, masked_t2_kl_loss};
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

    /// Exact CPU FP64/FP32 scalar reference for one parameter step (clip + AdamW + optional EMA).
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
        let mut ema_opt = ema;
        for i in 0..p.len() {
            let gi = g[i] * clip_scale;
            m[i] = m[i] * s.beta1 + gi * s.one_minus_b1;
            v[i] = v[i] * s.beta2 + gi * gi * s.one_minus_b2;
            let denom = (v[i] * s.inv_bc2).sqrt() + s.eps;
            p[i] = p[i] * s.wd_scale - (m[i] * s.step_size) / denom;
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
    }
}
