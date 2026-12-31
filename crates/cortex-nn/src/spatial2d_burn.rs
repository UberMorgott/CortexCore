//! Feature-gated Burn 0.21 training module (`Spatial2dBurn<B>`) mirroring
//! [`CpuSpatial2dNet`] (`DW3x3 -> optional FiLM -> SiLU -> PW1x1`, both `DirectResidual`
//! and exact finite-volume `ConservativeFlux`) across `NdArray`, `Wgpu`/`Vulkan`, and `Cuda`,
//! plus rollout-aware `W8`/`W4Group32` QAT and closed-loop perturbed rollout loss helpers.

use std::io;
use std::path::Path;

use burn_core as burn;
use burn_core::module::{Module, Param};
use burn_core::tensor::activation::silu;
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Distribution, Tensor, TensorData};
use burn_nn::conv::{Conv2d, Conv2dConfig};
use burn_nn::{Linear, LinearConfig, PaddingConfig2d};
use cortex_env::SplitMix64;

use crate::spatial2d::{
    CpuSpatial2dNet, Spatial2dBoundary, Spatial2dConfig, Spatial2dQuantMode, Spatial2dStepMode,
};
use crate::v4_burn::{
    cubek_safe_matmul_2d, dtype_to_float_dtype, linear_forward_2d, zero_init_linear,
};
use crate::v4_config::{f16_to_f32, f32_to_f16};

/// Fake-quantization mode for pointwise 1×1 layers during Burn QAT training.
///
/// Depthwise 3×3 convolutions, FiLM projections, and pointwise biases remain FP32 to match
/// [`CpuSpatial2dNet`] inference semantics exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Spatial2dQatMode {
    /// Standard FP32 training (no fake quantization).
    #[default]
    None,
    /// Symmetric per-output-channel `W8` (`-127..=127`) weight STE + per-pixel dynamic `u7`
    /// (`0..=127`) activation STE, matching [`Spatial2dQuantMode::PointwiseW8`].
    PointwiseW8,
    /// Symmetric per-32-input-group `W4Group32` (`-7..=+7`) weight STE + per-pixel dynamic `u7`
    /// (`0..=127`) activation STE, matching [`Spatial2dQuantMode::PointwiseW4`].
    PointwiseW4,
}

/// Per-step loss metric used inside [`spatial2d_rollout_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Spatial2dStepLoss {
    /// Mean absolute error (`|pred - target|.mean()`).
    L1,
    /// C1-smooth Huber loss with quadratic-to-linear threshold `delta > 0`.
    Huber { delta: f32 },
    /// Mean squared error (`(pred - target)^2.mean()`).
    Mse,
}

/// Configuration for closed-loop perturbed rollout training via [`spatial2d_rollout_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spatial2dRolloutConfig {
    /// Minimum rollout horizon (`>= 1`).
    pub min_steps: usize,
    /// Maximum rollout horizon (`>= min_steps`, clamped to `targets.len()`).
    pub max_steps: usize,
    /// Pointwise fake-quantization QAT mode applied at every rollout step.
    pub qat_mode: Spatial2dQatMode,
    /// Per-step loss metric.
    pub step_loss: Spatial2dStepLoss,
    /// Multiplier on mean step loss across `1..=steps_run`.
    pub step_loss_weight: f32,
    /// Multiplier on final (`steps_run`-th) step loss.
    pub final_loss_weight: f32,
    /// Standard deviation of optional zero-mean Gaussian state perturbation added before
    /// intermediate steps `1..steps_run` (NCA pool-style stability; `0.0` disables).
    ///
    /// In [`Spatial2dStepMode::ConservativeFlux`] mode, each noise sample is zero-centered over
    /// `(H, W)` per `(b, c)` so perturbations test spatial stability without injecting net mass.
    pub state_noise_std: f32,
}

impl Default for Spatial2dRolloutConfig {
    fn default() -> Self {
        Self {
            min_steps: 1,
            max_steps: 4,
            qat_mode: Spatial2dQatMode::None,
            step_loss: Spatial2dStepLoss::Huber { delta: 0.05 },
            step_loss_weight: 1.0,
            final_loss_weight: 1.0,
            state_noise_std: 0.0,
        }
    }
}

/// Result of a closed-loop rollout step computed by [`spatial2d_rollout_loss`].
#[derive(Debug)]
pub struct Spatial2dRolloutOutput<B: Backend> {
    /// Differentiable total loss (`step_loss_weight * mean_step_loss + final_loss_weight * final_step_loss`).
    pub total_loss: Tensor<B, 1>,
    /// Mean step loss over `steps_run` autoregressive steps.
    pub mean_step_loss: Tensor<B, 1>,
    /// Loss at the final (`steps_run`-th) step.
    pub final_step_loss: Tensor<B, 1>,
    /// Actual rollout horizon executed (`min_steps..=max_steps.min(targets.len())`).
    pub steps_run: usize,
    /// Final predicted NHWC state `[B, H, W, C]`.
    pub final_state: Tensor<B, 4>,
}

/// Single 2D residual stencil block: depthwise 3×3 conv + pointwise 1×1 linear.
#[derive(Module, Debug)]
pub struct Spatial2dBlockBurn<B: Backend> {
    pub dw: Conv2d<B>,
    pub pw: Linear<B>,
}

/// Resolution-agnostic 2D residual stencil network with optional global FiLM conditioning.
///
/// Public input/output layout is contiguous NHWC `[B, H, W, C]`.
#[derive(Module, Debug)]
pub struct Spatial2dBurn<B: Backend> {
    #[module(skip)]
    pub config: Spatial2dConfig,
    pub film_linear: Option<Linear<B>>,
    pub blocks: Vec<Spatial2dBlockBurn<B>>,
}

impl<B: Backend> Spatial2dBurn<B> {
    /// Initializes a new [`Spatial2dBurn`] with identity-initialized (all-zero) FiLM weights/bias.
    pub fn new(cfg: Spatial2dConfig, device: &B::Device) -> Self {
        cfg.validate().expect("valid Spatial2dConfig");
        let c = cfg.channels;
        let film_linear = if cfg.cond_dim > 0 {
            let film_out = cfg.checked_film_out_dim().expect("valid FiLM dims");
            Some(zero_init_linear(cfg.cond_dim, film_out, device))
        } else {
            None
        };
        let pad_cfg = match cfg.boundary {
            Spatial2dBoundary::ZeroPad => PaddingConfig2d::Explicit(1, 1, 1, 1),
            // ClampEdge applies explicit edge-replicate padding in forward() before Valid conv.
            Spatial2dBoundary::ClampEdge => PaddingConfig2d::Valid,
        };
        let blocks = (0..cfg.blocks)
            .map(|blk_idx| {
                let out_c = cfg.block_pw_out_dim(blk_idx).expect("valid PW1x1 out_dim");
                Spatial2dBlockBurn {
                    dw: Conv2dConfig::new([c, c], [3, 3])
                        .with_groups(c)
                        .with_padding(pad_cfg.clone())
                        .with_bias(true)
                        .init(device),
                    pw: LinearConfig::new(c, out_c).init(device),
                }
            })
            .collect();

        Self {
            config: cfg,
            film_linear,
            blocks,
        }
    }

    /// Forward pass on NHWC `[B, H, W, C]` with optional global conditioning `[B, cond_dim]`.
    pub fn forward(&self, x_nhwc: Tensor<B, 4>, cond: Option<Tensor<B, 2>>) -> Tensor<B, 4> {
        self.forward_with_qat(x_nhwc, cond, Spatial2dQatMode::None)
    }

    /// Forward pass on NHWC `[B, H, W, C]` with optional global conditioning and pointwise STE QAT.
    pub fn forward_with_qat(
        &self,
        x_nhwc: Tensor<B, 4>,
        cond: Option<Tensor<B, 2>>,
        qat_mode: Spatial2dQatMode,
    ) -> Tensor<B, 4> {
        let [b, h, w, c] = x_nhwc.dims();
        assert_eq!(
            c, self.config.channels,
            "Spatial2dBurn::forward: channel dim {c} != expected {}",
            self.config.channels
        );

        let film_all = match (&self.film_linear, cond) {
            (Some(fl), Some(c_in)) => {
                assert_eq!(
                    c_in.dims(),
                    [b, self.config.cond_dim],
                    "Spatial2dBurn::forward: cond dims {:?} != expected [{b}, {}]",
                    c_in.dims(),
                    self.config.cond_dim
                );
                Some(linear_forward_2d(fl, c_in, false, false))
            }
            (Some(_), None) => {
                panic!(
                    "Spatial2dBurn::forward: cond tensor is required when cond_dim={} > 0",
                    self.config.cond_dim
                );
            }
            (None, Some(_)) => {
                panic!("Spatial2dBurn::forward: unexpected cond tensor when cond_dim == 0");
            }
            (None, None) => None,
        };

        let is_conservative = self.config.step_mode == Spatial2dStepMode::ConservativeFlux;
        let x0 = is_conservative.then(|| x_nhwc.clone());
        let last_idx = self.blocks.len() - 1;
        let mut x = x_nhwc;
        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let x_nchw = x.clone().permute([0, 3, 1, 2]);
            let dw_in = match self.config.boundary {
                Spatial2dBoundary::ZeroPad => x_nchw,
                Spatial2dBoundary::ClampEdge => replicate_pad_1(x_nchw, b, c, h, w),
            };
            let mut z = blk.dw.forward(dw_in).permute([0, 2, 3, 1]);

            if let Some(ref f_all) = film_all {
                let off = blk_idx * 2 * c;
                let gamma = f_all
                    .clone()
                    .slice([0..b, off..(off + c)])
                    .reshape([b, 1, 1, c]);
                let beta = f_all
                    .clone()
                    .slice([0..b, (off + c)..(off + 2 * c)])
                    .reshape([b, 1, 1, c]);
                z = (gamma + 1.0) * z + beta;
            }

            let z_act = silu(z);
            let z_2d = z_act.reshape([b * h * w, c]);
            if is_conservative && blk_idx == last_idx {
                let flux = pw_forward_qat(&blk.pw, z_2d, qat_mode).reshape([b, h, w, 4 * c]);
                x = apply_conservative_flux_burn(x0.expect("x0 saved for ConservativeFlux"), flux);
                break;
            } else {
                let delta = pw_forward_qat(&blk.pw, z_2d, qat_mode).reshape([b, h, w, c]);
                x = x + delta;
            }
        }
        x
    }

    /// Extracts canonical flat FP32 weights matching [`CpuSpatial2dNet::from_fp32_weights`].
    ///
    /// Maps Burn depthwise `[C, 1, 3, 3]` (`c * 9 + ky * 3 + kx`) to canonical `[9, C]`
    /// (`(ky * 3 + kx) * C + c`) without kernel flipping.
    pub fn flatten_weights(&self) -> Vec<f32> {
        let expected = self.config.param_count();
        let c = self.config.channels;
        let mut out = Vec::with_capacity(expected);

        if let Some(ref fl) = self.film_linear {
            push_linear(fl, &mut out);
        }

        for blk in &self.blocks {
            let dw_burn = blk
                .dw
                .weight
                .val()
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .expect("f32 dw weight");
            debug_assert_eq!(dw_burn.len(), c * 9);
            for k in 0..9 {
                for ch in 0..c {
                    out.push(dw_burn[ch * 9 + k]);
                }
            }
            let dw_b = blk
                .dw
                .bias
                .as_ref()
                .expect("spatial2d dw bias")
                .val()
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .expect("f32 dw bias");
            out.extend_from_slice(&dw_b);
            push_linear(&blk.pw, &mut out);
        }

        assert_eq!(
            out.len(),
            expected,
            "Spatial2dBurn flattened param count mismatch"
        );
        out
    }

    /// Loads canonical flat FP32 weights into a clone of this model (preserving `ParamId`s).
    pub fn load_from_fp32_weights(&self, flat: &[f32], device: &B::Device) -> Result<Self, String> {
        let expected = self.config.checked_param_count()?;
        if flat.len() != expected {
            return Err(format!("expected {expected} weights, got {}", flat.len()));
        }
        if !flat.iter().all(|v| v.is_finite()) {
            return Err("non-finite FP32 value in Spatial2dBurn weights".into());
        }

        let c = self.config.channels;
        let mut cursor = 0usize;
        let film_linear = self
            .film_linear
            .as_ref()
            .map(|fl| load_linear(fl, flat, &mut cursor, device));

        let mut dw_buf = vec![0.0f32; c * 9];
        let blocks = self
            .blocks
            .iter()
            .map(|blk| {
                let dw_slice = &flat[cursor..cursor + 9 * c];
                cursor += 9 * c;
                for k in 0..9 {
                    for ch in 0..c {
                        dw_buf[ch * 9 + k] = dw_slice[k * c + ch];
                    }
                }
                let mut dw = blk.dw.clone();
                let w_old = blk.dw.weight.val();
                let w_t = Tensor::<B, 4>::from_data(
                    TensorData::new(dw_buf.clone(), [c, 1, 3, 3]),
                    device,
                )
                .set_require_grad(w_old.is_require_grad());
                dw.weight = Param::initialized(blk.dw.weight.id, w_t);

                let b_param = blk.dw.bias.as_ref().expect("spatial2d dw bias");
                dw.bias = Some(load_param(b_param, flat, &mut cursor, device));

                let pw = load_linear(&blk.pw, flat, &mut cursor, device);
                Spatial2dBlockBurn { dw, pw }
            })
            .collect();

        debug_assert_eq!(cursor, expected);
        Ok(Self {
            config: self.config,
            film_linear,
            blocks,
        })
    }

    /// Exports this model into a ready-to-run [`CpuSpatial2dNet`].
    pub fn export_cpu(&self, quant_mode: Spatial2dQuantMode) -> Result<CpuSpatial2dNet, String> {
        CpuSpatial2dNet::from_fp32_weights(self.config, &self.flatten_weights(), quant_mode)
    }

    /// Exports and writes this model directly to a `.cbin` (`CSP2` v1) file.
    pub fn save_cbin(
        &self,
        path: impl AsRef<Path>,
        quant_mode: Spatial2dQuantMode,
    ) -> io::Result<()> {
        let cpu = self
            .export_cpu(quant_mode)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        cpu.save_cbin(path)
    }
}

/// Closed-loop perturbed autoregressive rollout loss for [`Spatial2dBurn`].
///
/// Runs a randomized horizon `k in [cfg.min_steps..=cfg.max_steps.min(targets.len())]` using
/// `model.forward_with_qat(..., cfg.qat_mode)`, optionally injecting zero-mean Gaussian state
/// perturbations before intermediate steps `1..k` (mass-preserving in `ConservativeFlux` mode),
/// and combines the mean multi-step loss with the final-step loss.
pub fn spatial2d_rollout_loss<B: Backend>(
    model: &Spatial2dBurn<B>,
    x0: Tensor<B, 4>,
    targets: &[Tensor<B, 4>],
    cond: Option<Tensor<B, 2>>,
    cfg: Spatial2dRolloutConfig,
    rng: &mut SplitMix64,
) -> Spatial2dRolloutOutput<B> {
    assert!(
        !targets.is_empty(),
        "spatial2d_rollout_loss: targets must be non-empty"
    );
    assert!(
        cfg.min_steps >= 1 && cfg.max_steps >= cfg.min_steps,
        "spatial2d_rollout_loss: invalid step range [{}..={}]",
        cfg.min_steps,
        cfg.max_steps
    );
    assert!(
        targets.len() >= cfg.min_steps,
        "spatial2d_rollout_loss: targets.len() ({}) < cfg.min_steps ({})",
        targets.len(),
        cfg.min_steps
    );
    assert!(
        cfg.step_loss_weight.is_finite() && cfg.step_loss_weight >= 0.0,
        "spatial2d_rollout_loss: step_loss_weight must be finite and >= 0, got {}",
        cfg.step_loss_weight
    );
    assert!(
        cfg.final_loss_weight.is_finite() && cfg.final_loss_weight >= 0.0,
        "spatial2d_rollout_loss: final_loss_weight must be finite and >= 0, got {}",
        cfg.final_loss_weight
    );
    assert!(
        cfg.state_noise_std.is_finite() && cfg.state_noise_std >= 0.0,
        "spatial2d_rollout_loss: state_noise_std must be finite and >= 0, got {}",
        cfg.state_noise_std
    );

    let dims = x0.dims();
    for (idx, target) in targets.iter().enumerate() {
        assert_eq!(
            target.dims(),
            dims,
            "spatial2d_rollout_loss: target[{idx}] dims {:?} != x0 dims {dims:?}",
            target.dims()
        );
    }

    let eff_max = cfg.max_steps.min(targets.len());
    let span = (eff_max - cfg.min_steps + 1) as u64;
    let steps_run = cfg.min_steps + (rng.next_u64() % span) as usize;

    let device = x0.device();
    let is_conservative = model.config.step_mode == Spatial2dStepMode::ConservativeFlux;

    let mut cur = x0;
    let mut sum_loss: Option<Tensor<B, 1>> = None;
    let mut last_loss: Option<Tensor<B, 1>> = None;

    for target in targets.iter().take(steps_run) {
        if last_loss.is_some() && cfg.state_noise_std > 0.0 {
            let mut eps = Tensor::<B, 4>::random(
                dims,
                Distribution::Normal(0.0, cfg.state_noise_std as f64),
                &device,
            )
            .set_require_grad(false);
            if is_conservative {
                let spatial_mean = eps.clone().mean_dim(1).mean_dim(2);
                eps = eps - spatial_mean;
            }
            cur = cur + eps;
        }

        cur = model.forward_with_qat(cur, cond.clone(), cfg.qat_mode);
        let step_l = compute_step_loss(cur.clone(), target.clone(), cfg.step_loss);
        sum_loss = Some(match sum_loss {
            Some(acc) => acc + step_l.clone(),
            None => step_l.clone(),
        });
        last_loss = Some(step_l);
    }

    let mean_step_loss = sum_loss.expect("steps_run >= 1") / (steps_run as f32);
    let final_step_loss = last_loss.expect("steps_run >= 1");
    let total_loss =
        mean_step_loss.clone() * cfg.step_loss_weight + final_step_loss.clone() * cfg.final_loss_weight;

    Spatial2dRolloutOutput {
        total_loss,
        mean_step_loss,
        final_step_loss,
        steps_run,
        final_state: cur,
    }
}

fn compute_step_loss<B: Backend>(
    pred: Tensor<B, 4>,
    target: Tensor<B, 4>,
    kind: Spatial2dStepLoss,
) -> Tensor<B, 1> {
    assert_eq!(
        pred.dims(),
        target.dims(),
        "compute_step_loss: pred dims {:?} != target dims {:?}",
        pred.dims(),
        target.dims()
    );
    let diff = pred - target;
    match kind {
        Spatial2dStepLoss::L1 => diff.abs().mean(),
        Spatial2dStepLoss::Mse => (diff.clone() * diff).mean(),
        Spatial2dStepLoss::Huber { delta } => {
            assert!(
                delta.is_finite() && delta > 0.0,
                "Spatial2dStepLoss::Huber requires finite delta > 0, got {delta}"
            );
            let abs_d = diff.abs();
            let q = abs_d.clone().clamp_max(delta);
            (q.clone() * q.clone() * 0.5f32 + (abs_d - q) * delta).mean()
        }
    }
}

/// Differentiable Lax-Friedrichs shared-face conservative flux divergence on NHWC
/// `[B, H, W, C]` + `[B, H, W, 4*C]` (`fx_p, fx_m, fy_p, fy_m`).
fn apply_conservative_flux_burn<B: Backend>(
    x0: Tensor<B, 4>,
    flux: Tensor<B, 4>,
) -> Tensor<B, 4> {
    let [b, h, w, c] = x0.dims();
    if h == 1 && w == 1 {
        return x0;
    }
    let device = x0.device();
    let dt = x0.dtype();
    let fx_p = flux.clone().slice([0..b, 0..h, 0..w, 0..c]);
    let fx_m = flux.clone().slice([0..b, 0..h, 0..w, c..(2 * c)]);
    let fy_p = flux.clone().slice([0..b, 0..h, 0..w, (2 * c)..(3 * c)]);
    let fy_m = flux.slice([0..b, 0..h, 0..w, (3 * c)..(4 * c)]);

    let mut out = x0;
    if w >= 2 {
        let fx_face = (fx_p.slice([0..b, 0..h, 0..(w - 1), 0..c])
            - fx_m.slice([0..b, 0..h, 1..w, 0..c]))
            * 0.5f32;
        let zero_x = Tensor::<B, 4>::zeros([b, h, 1, c], (&device, dt)).set_require_grad(false);
        let fx_right = Tensor::cat(vec![fx_face.clone(), zero_x.clone()], 2);
        let fx_left = Tensor::cat(vec![zero_x, fx_face], 2);
        out = out - (fx_right - fx_left);
    }
    if h >= 2 {
        let fy_face = (fy_p.slice([0..b, 0..(h - 1), 0..w, 0..c])
            - fy_m.slice([0..b, 1..h, 0..w, 0..c]))
            * 0.5f32;
        let zero_y = Tensor::<B, 4>::zeros([b, 1, w, c], (&device, dt)).set_require_grad(false);
        let fy_bot = Tensor::cat(vec![fy_face.clone(), zero_y.clone()], 1);
        let fy_top = Tensor::cat(vec![zero_y, fy_face], 1);
        out = out - (fy_bot - fy_top);
    }
    out
}

/// Per-row dynamic `u7` (`0..=127`) activation fake quantization with STE.
fn fake_quant_act_u7_2d<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    let x_off = x.clone().set_require_grad(false);
    let x_min = x_off.clone().min_dim(1);
    let x_max = x_off.clone().max_dim(1);
    let range = x_max - x_min.clone();
    let active = range.clone().greater_elem(1e-12f32).float();
    let safe_range = range.clone().clamp_min(1e-12f32);
    let scale = (range / 127.0f32) * active.clone();
    let inv_scale = (safe_range.ones_like() * 127.0f32 / safe_range) * active;
    let q = ((x_off.clone() - x_min.clone()) * inv_scale)
        .round()
        .clamp(0.0f32, 127.0f32);
    let x_fq = q * scale + x_min;
    x + (x_fq - x_off)
}

/// Mirrors [`crate::v4_w4_vnni::PackedW4Group32Matrix`] exact IEEE-754 `f16` per-32-group scale
/// rounding, including underflow-to-zero and overflow rejection (`raw_scale > 65504.0`).
fn round_w4_group_scales_f16<B: Backend, const D: usize>(
    max_abs: Tensor<B, D>,
) -> (Tensor<B, D>, Tensor<B, D>) {
    let shape = max_abs.dims();
    let device = max_abs.device();
    let float_dt = dtype_to_float_dtype(max_abs.dtype());
    let raw_vals = max_abs
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("f32 group max_abs");
    let mut scales = Vec::with_capacity(raw_vals.len());
    let mut inv_scales = Vec::with_capacity(raw_vals.len());
    for &m in &raw_vals {
        assert!(
            m.is_finite(),
            "fake_quant_weight_w4_group32: non-finite weight magnitude {m}"
        );
        let raw_scale = if m > 1e-12 { m / 7.0 } else { 0.0 };
        assert!(
            raw_scale <= 65_504.0,
            "fake_quant_weight_w4_group32: group scale {raw_scale} overflows FP16 max (65504.0)"
        );
        let eff_scale = f16_to_f32(f32_to_f16(raw_scale));
        assert!(
            eff_scale.is_finite(),
            "fake_quant_weight_w4_group32: FP16 group scale overflowed for raw_scale={raw_scale}"
        );
        let inv_scale = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };
        scales.push(eff_scale);
        inv_scales.push(inv_scale);
    }
    let scale_t = Tensor::<B, D>::from_data(TensorData::new(scales, shape), &device)
        .cast(float_dt)
        .set_require_grad(false);
    let inv_scale_t = Tensor::<B, D>::from_data(TensorData::new(inv_scales, shape), &device)
        .cast(float_dt)
        .set_require_grad(false);
    (scale_t, inv_scale_t)
}

/// Symmetric per-32-input-group `W4Group32` (`-7..=+7`) weight fake quantization with STE.
/// Burn `Linear::weight` has shape `[d_in, d_out]`, matching [`crate::QuantLinearW4`] and
/// [`crate::v4_w4_vnni::PackedW4Group32Matrix`] FP16 group scales bit-for-bit.
fn fake_quant_weight_w4_group32<B: Backend>(w: Tensor<B, 2>) -> Tensor<B, 2> {
    let [d_in, d_out] = w.dims();
    let w_off = w.clone().set_require_grad(false);
    let w_fq = if d_in <= 32 {
        let max_abs = w_off.clone().abs().max_dim(0);
        let (scale, inv_scale) = round_w4_group_scales_f16(max_abs);
        let q = (w_off.clone() * inv_scale).round().clamp(-7.0f32, 7.0f32);
        q * scale
    } else {
        let k_pad32 = d_in.div_ceil(32) * 32;
        let n_groups = k_pad32 / 32;
        let w_padded = if k_pad32 > d_in {
            let pad = Tensor::<B, 2>::zeros([k_pad32 - d_in, d_out], (&w_off.device(), w_off.dtype()))
                .set_require_grad(false);
            Tensor::cat(vec![w_off.clone(), pad], 0)
        } else {
            w_off.clone()
        };
        let w_grp = w_padded.reshape([n_groups, 32, d_out]);
        let max_abs = w_grp.clone().abs().max_dim(1);
        let (scale, inv_scale) = round_w4_group_scales_f16(max_abs);
        let q = (w_grp * inv_scale).round().clamp(-7.0f32, 7.0f32);
        let fq_pad = (q * scale).reshape([k_pad32, d_out]);
        if k_pad32 > d_in {
            fq_pad.slice([0..d_in, 0..d_out])
        } else {
            fq_pad
        }
    };
    w + (w_fq - w_off)
}

#[inline]
fn pw_forward_qat<B: Backend>(
    lin: &Linear<B>,
    z_2d: Tensor<B, 2>,
    qat_mode: Spatial2dQatMode,
) -> Tensor<B, 2> {
    match qat_mode {
        Spatial2dQatMode::None => linear_forward_2d(lin, z_2d, false, false),
        Spatial2dQatMode::PointwiseW8 => linear_forward_2d(lin, z_2d, true, false),
        Spatial2dQatMode::PointwiseW4 => {
            let x_q = fake_quant_act_u7_2d(z_2d);
            let w_q = fake_quant_weight_w4_group32(lin.weight.val());
            let o = cubek_safe_matmul_2d(x_q, w_q);
            match &lin.bias {
                Some(b) => o + b.val().unsqueeze::<2>(),
                None => o,
            }
        }
    }
}

/// Differentiable 1-pixel edge-replicate padding on NCHW `[B, C, H, W] -> [B, C, H+2, W+2]`.
fn replicate_pad_1<B: Backend>(
    x: Tensor<B, 4>,
    b: usize,
    c: usize,
    h: usize,
    w: usize,
) -> Tensor<B, 4> {
    let top = x.clone().slice([0..b, 0..c, 0..1, 0..w]);
    let bot = x.clone().slice([0..b, 0..c, (h - 1)..h, 0..w]);
    let x_h = Tensor::cat(vec![top, x, bot], 2);
    let h2 = h + 2;
    let left = x_h.clone().slice([0..b, 0..c, 0..h2, 0..1]);
    let right = x_h.clone().slice([0..b, 0..c, 0..h2, (w - 1)..w]);
    Tensor::cat(vec![left, x_h, right], 3)
}

fn push_linear<B: Backend>(lin: &Linear<B>, out: &mut Vec<f32>) {
    out.extend_from_slice(
        &lin.weight
            .val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32 linear weight"),
    );
    out.extend_from_slice(
        &lin.bias
            .as_ref()
            .expect("spatial2d linear bias")
            .val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32 linear bias"),
    );
}

fn load_param<B: Backend, const D: usize>(
    param: &Param<Tensor<B, D>>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Param<Tensor<B, D>> {
    let old = param.val();
    let dims = old.dims();
    let req_grad = old.is_require_grad();
    let count: usize = dims.iter().product();
    let slice = &flat[*cursor..*cursor + count];
    *cursor += count;
    let tensor = Tensor::<B, D>::from_data(TensorData::new(slice.to_vec(), dims), device)
        .set_require_grad(req_grad);
    Param::initialized(param.id, tensor)
}

fn load_linear<B: Backend>(
    lin: &Linear<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Linear<B> {
    let mut out = lin.clone();
    out.weight = load_param(&lin.weight, flat, cursor, device);
    let b = lin.bias.as_ref().expect("spatial2d linear bias");
    out.bias = Some(load_param(b, flat, cursor, device));
    out
}

#[cfg(all(test, feature = "burn-ndarray"))]
mod tests {
    use super::*;
    use crate::v4_w4_vnni::PackedW4Group32Matrix;
    use burn_ndarray::NdArray;

    type CpuB = NdArray<f32>;

    #[test]
    fn wave44f_w4_ste_matches_deployment_f16_scale_counterexample_and_underflow() {
        let device = Default::default();
        // Astra counterexample: group_max = 1.0, weight = 0.07142.
        // FP32 scale 1/7 gives 0.07142 / 0.14285715 = 0.49994 -> code 0;
        // FP16 rounded scale f16(1/7) = 0.14282227 gives 0.07142 / 0.14282227 = 0.50006 -> code 1!
        let mut w_data = vec![0.0f32; 32];
        w_data[0] = 1.0;
        w_data[1] = 0.07142;

        let expected_scale = f16_to_f32(f32_to_f16(1.0 / 7.0));
        let w_t = Tensor::<CpuB, 2>::from_data(TensorData::new(w_data.clone(), [32, 1]), &device);
        let fq = fake_quant_weight_w4_group32(w_t)
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(
            fq[1].to_bits(),
            expected_scale.to_bits(),
            "QAT STE must round 0.07142 to code +1 * f16(1/7)={expected_scale}, got {}",
            fq[1]
        );

        // Verify exact match with deployment PackedW4Group32Matrix nibble code +1.
        let packed = PackedW4Group32Matrix::try_from_f32(&w_data, 32, 1).expect("pack w4");
        let sc_deploy = f16_to_f32(packed.group_scales_f16.as_slice()[0]);
        assert_eq!(sc_deploy.to_bits(), expected_scale.to_bits());
        // k=1 is in p=0, kb=1, low nibble of dst_nib[lane*4 + 1] (lane=0 -> index 1).
        let q1_deploy = ((packed.nibbles.as_slice()[1] & 0x0F) as i32) - 8;
        assert_eq!(q1_deploy, 1, "deployment W4 code for 0.07142 must be +1");
        let q1_qat = (fq[1] / expected_scale).round() as i32;
        assert_eq!(q1_qat, q1_deploy, "QAT STE code must equal deployment code");

        // Underflow-to-zero: 1e-10 > 1e-12, but raw_scale = 1e-10/7 underflows f16 to 0.0.
        let mut w_tiny = vec![0.0f32; 32];
        w_tiny[0] = 1e-10;
        let w_tiny_t = Tensor::<CpuB, 2>::from_data(TensorData::new(w_tiny.clone(), [32, 1]), &device);
        let fq_tiny = fake_quant_weight_w4_group32(w_tiny_t)
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        assert!(
            fq_tiny.iter().all(|&v| v == 0.0),
            "f16 scale underflow must yield exact zero, got {fq_tiny:?}"
        );
        let packed_tiny = PackedW4Group32Matrix::try_from_f32(&w_tiny, 32, 1).expect("pack tiny");
        assert_eq!(packed_tiny.group_scales_f16.as_slice()[0], 0);
    }

    #[test]
    #[should_panic(expected = "overflows FP16 max")]
    fn wave44f_w4_ste_rejects_f16_scale_overflow() {
        let device = Default::default();
        let mut w_big = vec![0.0f32; 32];
        w_big[0] = 500_000.0; // 500_000 / 7 = 71_428.57 > 65_504.0
        let w_t = Tensor::<CpuB, 2>::from_data(TensorData::new(w_big, [32, 1]), &device);
        let _ = fake_quant_weight_w4_group32(w_t);
    }
}
