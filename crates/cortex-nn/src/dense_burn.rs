//! Feature-gated Burn 0.21 training modules (`DenseMlp<B>`, `SimBaFilmNet<B>`) mirroring
//! [`CpuDenseNet`] bit-for-bit across `NdArray`, `Wgpu`/`Vulkan`, and `Cuda`.
//!
//! Consumer projects own their domain loss functions and training loops; this module provides
//! only the reusable model architectures and canonical `.cbin` (`CDNS` v1) / [`CpuDenseNet`]
//! export & import bridges.

use std::io;
use std::path::Path;

use burn_core as burn;
use burn_core::module::{Module, Param};
use burn_core::tensor::activation::{gelu, relu, sigmoid};
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Tensor, TensorData};
use burn_nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};

use crate::burn_model::SimBaResBlock;
use crate::config::LAYER_NORM_EPS;
use crate::dense_net::{
    CpuDenseNet, DenseActivation, DenseArch, DenseConfig, DenseQuantMode, SIMBAV2_DEFAULT_C_SHIFT,
    SIMBAV2_NORM_EPS,
};
use crate::v4_burn::linear_forward_2d;

#[inline]
fn apply_activation<B: Backend>(act: DenseActivation, x: Tensor<B, 2>) -> Tensor<B, 2> {
    match act {
        DenseActivation::Gelu => gelu(x),
        DenseActivation::ReluSq => {
            let r = relu(x);
            r.clone() * r
        }
    }
}

#[inline]
fn l2_normalize_rows<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    // Scale by detached per-row max-abs (>= 1.0) so large vectors (e.g. 1e20) never overflow x^2.
    let scale = x.clone().detach().abs().max_dim(1).clamp_min(1.0f32);
    let x_scaled = x / scale.clone();
    // Exact division avoids `macerator`'s 12/14-bit `.recip()` on `burn-ndarray` while keeping `1e20` overflow safety.
    let inv_scale = scale.ones_like() / scale;
    let eps_scaled = inv_scale.clone() * inv_scale * SIMBAV2_NORM_EPS;
    let norm_scaled = ((x_scaled.clone() * x_scaled.clone()).sum_dim(1) + eps_scaled).sqrt();
    x_scaled / norm_scaled
}

/// Stacked `Linear -> act` hidden MLP followed by an FP32 `Linear` head.
#[derive(Module, Debug)]
pub struct DenseMlp<B: Backend> {
    #[module(skip)]
    pub config: DenseConfig,
    #[module(skip)]
    pub activation: DenseActivation,
    pub hidden_layers: Vec<Linear<B>>,
    pub head: Linear<B>,
}

impl<B: Backend> DenseMlp<B> {
    pub fn new(cfg: &DenseConfig, device: &B::Device) -> Self {
        assert_eq!(
            cfg.arch,
            DenseArch::MlpGelu,
            "DenseMlp requires DenseArch::MlpGelu"
        );
        cfg.validate().expect("valid DenseConfig");

        let mut hidden_layers = Vec::with_capacity(cfg.blocks);
        for b_idx in 0..cfg.blocks {
            let d_in = if b_idx == 0 {
                cfg.input_dim
            } else {
                cfg.hidden_dim
            };
            hidden_layers.push(LinearConfig::new(d_in, cfg.hidden_dim).init(device));
        }
        let head = LinearConfig::new(cfg.hidden_dim, cfg.output_dim).init(device);

        Self {
            config: *cfg,
            activation: DenseActivation::Gelu,
            hidden_layers,
            head,
        }
    }

    #[inline]
    pub fn with_activation(mut self, activation: DenseActivation) -> Self {
        self.activation = activation;
        self
    }

    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let mut h = x;
        for layer in &self.hidden_layers {
            h = apply_activation(self.activation, linear_forward_2d(layer, h, false, false));
        }
        linear_forward_2d(&self.head, h, false, false)
    }

    /// Extracts canonical flat FP32 weights matching [`CpuDenseNet::from_fp32_weights`].
    pub fn flatten_weights(&self) -> Vec<f32> {
        let expected = self.config.param_count();
        let mut out = Vec::with_capacity(expected);
        for layer in &self.hidden_layers {
            push_linear(layer, &mut out);
        }
        push_linear(&self.head, &mut out);
        assert_eq!(out.len(), expected, "DenseMlp flattened param count mismatch");
        out
    }

    /// Exports this model into a ready-to-run [`CpuDenseNet`] (body quantized to `quant`, head FP32).
    pub fn export_cpu_dense(&self, quant: DenseQuantMode) -> Result<CpuDenseNet, String> {
        CpuDenseNet::from_fp32_weights(self.config, quant, &self.flatten_weights())
            .map(|net| net.with_activation(self.activation))
    }

    /// Exports and writes this model directly to a `.cbin` (`CDNS` v1) file.
    pub fn save_cbin(&self, path: impl AsRef<Path>, quant: DenseQuantMode) -> io::Result<()> {
        let cpu = self
            .export_cpu_dense(quant)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        cpu.save_cbin(path)
    }

    /// Loads canonical flat FP32 weights into a clone of this model (preserving `ParamId`s).
    pub fn load_from_fp32_weights(&self, flat: &[f32], device: &B::Device) -> Result<Self, String> {
        let expected = self.config.checked_param_count()?;
        if flat.len() != expected {
            return Err(format!("expected {expected} weights, got {}", flat.len()));
        }
        if !flat.iter().all(|v| v.is_finite()) {
            return Err("non-finite FP32 value in DenseMlp weights".into());
        }
        let mut cursor = 0usize;
        let hidden_layers = self
            .hidden_layers
            .iter()
            .map(|l| load_linear(l, flat, &mut cursor, device))
            .collect();
        let head = load_linear(&self.head, flat, &mut cursor, device);
        debug_assert_eq!(cursor, expected);
        Ok(Self {
            config: self.config,
            activation: self.activation,
            hidden_layers,
            head,
        })
    }

    /// Loads FP32 weights from a [`CpuDenseNet`] (`DenseQuantMode::Fp32`) with matching config.
    pub fn load_from_cpu_dense(
        &self,
        cpu: &CpuDenseNet,
        device: &B::Device,
    ) -> Result<Self, String> {
        if *cpu.config() != self.config {
            return Err(format!(
                "DenseConfig mismatch: cpu={:?}, model={:?}",
                cpu.config(),
                self.config
            ));
        }
        let flat = cpu.to_fp32_weights()?;
        self.load_from_fp32_weights(&flat, device)
            .map(|m| m.with_activation(cpu.activation()))
    }
}

/// Conditioned residual dense network: `Linear(in -> H)` -> optional FiLM(`cond -> 2H`) ->
/// `blocks` × [`SimBaResBlock`] -> final `LayerNorm` -> FP32 `Linear(H -> out)`.
#[derive(Module, Debug)]
pub struct SimBaFilmNet<B: Backend> {
    #[module(skip)]
    pub config: DenseConfig,
    #[module(skip)]
    pub activation: DenseActivation,
    pub in_proj: Linear<B>,
    pub film_linear: Option<Linear<B>>,
    pub blocks: Vec<SimBaResBlock<B>>,
    pub final_norm: LayerNorm<B>,
    pub head: Linear<B>,
}

impl<B: Backend> SimBaFilmNet<B> {
    pub fn new(cfg: &DenseConfig, device: &B::Device) -> Self {
        assert_eq!(
            cfg.arch,
            DenseArch::SimBaFilm,
            "SimBaFilmNet requires DenseArch::SimBaFilm"
        );
        cfg.validate().expect("valid DenseConfig");

        let h = cfg.hidden_dim;
        let wide = h * 2;
        let in_proj = LinearConfig::new(cfg.input_dim, h).init(device);
        let film_linear = if cfg.cond_dim > 0 {
            Some(LinearConfig::new(cfg.cond_dim, wide).init(device))
        } else {
            None
        };
        let blocks = (0..cfg.blocks)
            .map(|_| SimBaResBlock::new(h, wide, device))
            .collect();
        let final_norm = LayerNormConfig::new(h)
            .with_epsilon(LAYER_NORM_EPS as f64)
            .init(device);
        let head = LinearConfig::new(h, cfg.output_dim).init(device);

        Self {
            config: *cfg,
            activation: DenseActivation::Gelu,
            in_proj,
            film_linear,
            blocks,
            final_norm,
            head,
        }
    }

    #[inline]
    pub fn with_activation(mut self, activation: DenseActivation) -> Self {
        self.activation = activation;
        self
    }

    pub fn forward(&self, x: Tensor<B, 2>, cond: Option<Tensor<B, 2>>) -> Tensor<B, 2> {
        let [b, _] = x.dims();
        let h_dim = self.config.hidden_dim;
        let mut h = linear_forward_2d(&self.in_proj, x, false, false);
        match (&self.film_linear, cond) {
            (Some(film_lin), Some(c)) => {
                assert_eq!(
                    c.dims(),
                    [b, self.config.cond_dim],
                    "SimBaFilmNet::forward: cond dims {:?} != expected [{b}, {}]",
                    c.dims(),
                    self.config.cond_dim
                );
                let film = linear_forward_2d(film_lin, c, false, false);
                let gamma = film.clone().slice([0..b, 0..h_dim]);
                let beta = film.slice([0..b, h_dim..(2 * h_dim)]);
                h = (gamma + 1.0) * h + beta;
            }
            (Some(_), None) => {
                panic!(
                    "SimBaFilmNet::forward: cond tensor is required when cond_dim={} > 0",
                    self.config.cond_dim
                );
            }
            (None, Some(_)) => {
                panic!("SimBaFilmNet::forward: unexpected cond tensor when cond_dim == 0");
            }
            (None, None) => {}
        }
        for blk in &self.blocks {
            if self.activation == DenseActivation::Gelu {
                h = blk.forward(h);
            } else {
                let n = blk.norm.forward(h.clone());
                let u = apply_activation(self.activation, linear_forward_2d(&blk.fc1, n, false, false));
                h = h + linear_forward_2d(&blk.fc2, u, false, false);
            }
        }
        let h = self.final_norm.forward(h);
        linear_forward_2d(&self.head, h, false, false)
    }

    /// Extracts canonical flat FP32 weights matching [`CpuDenseNet::from_fp32_weights`].
    pub fn flatten_weights(&self) -> Vec<f32> {
        let expected = self.config.param_count();
        let mut out = Vec::with_capacity(expected);
        push_linear(&self.in_proj, &mut out);
        if let Some(ref fl) = self.film_linear {
            push_linear(fl, &mut out);
        }
        for blk in &self.blocks {
            push_layer_norm(&blk.norm, &mut out);
            push_linear(&blk.fc1, &mut out);
            push_linear(&blk.fc2, &mut out);
        }
        push_layer_norm(&self.final_norm, &mut out);
        push_linear(&self.head, &mut out);
        assert_eq!(
            out.len(),
            expected,
            "SimBaFilmNet flattened param count mismatch"
        );
        out
    }

    /// Exports this model into a ready-to-run [`CpuDenseNet`] (body quantized to `quant`,
    /// FiLM/LayerNorm/head FP32).
    pub fn export_cpu_dense(&self, quant: DenseQuantMode) -> Result<CpuDenseNet, String> {
        CpuDenseNet::from_fp32_weights(self.config, quant, &self.flatten_weights())
            .map(|net| net.with_activation(self.activation))
    }

    /// Exports and writes this model directly to a `.cbin` (`CDNS` v1) file.
    pub fn save_cbin(&self, path: impl AsRef<Path>, quant: DenseQuantMode) -> io::Result<()> {
        let cpu = self
            .export_cpu_dense(quant)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        cpu.save_cbin(path)
    }

    /// Loads canonical flat FP32 weights into a clone of this model (preserving `ParamId`s).
    pub fn load_from_fp32_weights(&self, flat: &[f32], device: &B::Device) -> Result<Self, String> {
        let expected = self.config.checked_param_count()?;
        if flat.len() != expected {
            return Err(format!("expected {expected} weights, got {}", flat.len()));
        }
        if !flat.iter().all(|v| v.is_finite()) {
            return Err("non-finite FP32 value in SimBaFilmNet weights".into());
        }
        let mut cursor = 0usize;
        let in_proj = load_linear(&self.in_proj, flat, &mut cursor, device);
        let film_linear = self
            .film_linear
            .as_ref()
            .map(|fl| load_linear(fl, flat, &mut cursor, device));
        let blocks = self
            .blocks
            .iter()
            .map(|blk| SimBaResBlock {
                norm: load_layer_norm(&blk.norm, flat, &mut cursor, device),
                fc1: load_linear(&blk.fc1, flat, &mut cursor, device),
                fc2: load_linear(&blk.fc2, flat, &mut cursor, device),
            })
            .collect();
        let final_norm = load_layer_norm(&self.final_norm, flat, &mut cursor, device);
        let head = load_linear(&self.head, flat, &mut cursor, device);
        debug_assert_eq!(cursor, expected);
        Ok(Self {
            config: self.config,
            activation: self.activation,
            in_proj,
            film_linear,
            blocks,
            final_norm,
            head,
        })
    }

    /// Loads FP32 weights from a [`CpuDenseNet`] (`DenseQuantMode::Fp32`) with matching config.
    pub fn load_from_cpu_dense(
        &self,
        cpu: &CpuDenseNet,
        device: &B::Device,
    ) -> Result<Self, String> {
        if *cpu.config() != self.config {
            return Err(format!(
                "DenseConfig mismatch: cpu={:?}, model={:?}",
                cpu.config(),
                self.config
            ));
        }
        let flat = cpu.to_fp32_weights()?;
        self.load_from_fp32_weights(&flat, device)
            .map(|m| m.with_activation(cpu.activation()))
    }
}

/// Hyperspherical SimBaV2 residual block (`arXiv:2502.15280`):
/// `h = l2_norm(fc2(act(fc1(x))))`, `x_next = l2_norm((1 - alpha) * x + alpha * h)`
/// with learnable `alpha = sigmoid(alpha_logit) ∈ (0, 1)`.
#[derive(Module, Debug)]
pub struct SimBaV2Block<B: Backend> {
    pub fc1: Linear<B>,
    pub fc2: Linear<B>,
    pub alpha_logit: Param<Tensor<B, 1>>,
}

impl<B: Backend> SimBaV2Block<B> {
    pub fn new(h: usize, wide: usize, init_alpha_logit: f32, device: &B::Device) -> Self {
        let fc1 = LinearConfig::new(h, wide).init(device);
        let fc2 = LinearConfig::new(wide, h).init(device);
        let alpha_logit = Param::from_tensor(
            Tensor::<B, 1>::from_data(TensorData::new(vec![init_alpha_logit], [1]), device)
                .require_grad(),
        );
        Self {
            fc1,
            fc2,
            alpha_logit,
        }
    }

    pub fn forward(&self, x: Tensor<B, 2>, activation: DenseActivation) -> Tensor<B, 2> {
        let u = apply_activation(activation, linear_forward_2d(&self.fc1, x.clone(), false, false));
        let h = l2_normalize_rows(linear_forward_2d(&self.fc2, u, false, false));
        let alpha = sigmoid(self.alpha_logit.val()).unsqueeze::<2>(); // [1, 1]
        let one_minus_alpha = alpha.clone().neg().add_scalar(1.0);
        l2_normalize_rows(x * one_minus_alpha + h * alpha)
    }
}

/// Hyperspherical SimBaV2 network (`DenseArch::SimBaV2`, ICML 2025 `arXiv:2502.15280`):
/// shifted L2-normalized input encoder (`c_shift` scalar anchor preserving physical magnitude) ->
/// optional FiLM + L2-norm -> `blocks` × [`SimBaV2Block`] -> FP32 `Linear` head.
#[derive(Module, Debug)]
pub struct SimBaV2Net<B: Backend> {
    #[module(skip)]
    pub config: DenseConfig,
    #[module(skip)]
    pub activation: DenseActivation,
    pub c_shift: Param<Tensor<B, 1>>,
    pub c_anchor_proj: Param<Tensor<B, 1>>,
    pub in_proj: Linear<B>,
    pub film_linear: Option<Linear<B>>,
    pub blocks: Vec<SimBaV2Block<B>>,
    pub head: Linear<B>,
}

impl<B: Backend> SimBaV2Net<B> {
    pub fn new(cfg: &DenseConfig, device: &B::Device) -> Self {
        assert_eq!(
            cfg.arch,
            DenseArch::SimBaV2,
            "SimBaV2Net requires DenseArch::SimBaV2"
        );
        cfg.validate().expect("valid DenseConfig");

        let h = cfg.hidden_dim;
        let wide = h * 2;
        let c_shift = Param::from_tensor(
            Tensor::<B, 1>::from_data(TensorData::new(vec![SIMBAV2_DEFAULT_C_SHIFT], [1]), device)
                .require_grad(),
        );
        let in_proj = LinearConfig::new(cfg.input_dim, h).init(device);
        let anchor_init = vec![1.0f32 / (cfg.input_dim as f32 + 1.0).sqrt(); h];
        let c_anchor_proj = Param::from_tensor(
            Tensor::<B, 1>::from_data(TensorData::new(anchor_init, [h]), device).require_grad(),
        );
        let film_linear = if cfg.cond_dim > 0 {
            Some(LinearConfig::new(cfg.cond_dim, wide).init(device))
        } else {
            None
        };
        let p = 1.0f32 / (cfg.blocks as f32 + 1.0);
        let init_alpha_logit = (p / (1.0 - p)).ln();
        let blocks = (0..cfg.blocks)
            .map(|_| SimBaV2Block::new(h, wide, init_alpha_logit, device))
            .collect();
        let head = LinearConfig::new(h, cfg.output_dim).init(device);

        let mut net = Self {
            config: *cfg,
            activation: DenseActivation::Gelu,
            c_shift,
            c_anchor_proj,
            in_proj,
            film_linear,
            blocks,
            head,
        };
        net.project_weights_unit_sphere();
        net
    }

    #[inline]
    pub fn with_activation(mut self, activation: DenseActivation) -> Self {
        self.activation = activation;
        self
    }

    /// Projects all body linear weights (`[in_proj; c_anchor_proj]`, each block's `fc1` and `fc2`)
    /// onto the unit hypersphere per output column while preserving Burn `ParamId`s and `require_grad`.
    pub fn project_weights_unit_sphere(&mut self) {
        // Jointly normalize each output column of [in_proj.weight; c_anchor_proj].
        {
            let w_val = self.in_proj.weight.val();
            let w_req = w_val.is_require_grad();
            let a_val = self.c_anchor_proj.val();
            let a_req = a_val.is_require_grad();
            let a_row = a_val.clone().unsqueeze_dim::<2>(0); // [1, H]
            let scale = Tensor::cat(
                vec![w_val.clone().abs().max_dim(0), a_row.clone().abs()],
                0,
            )
            .max_dim(0)
            .clamp_min(1.0f32); // [1, H]
            let w_s = w_val / scale.clone();
            let a_s = a_row / scale.clone();
            let inv_s = scale.ones_like() / scale;
            let eps_s = inv_s.clone() * inv_s * SIMBAV2_NORM_EPS;
            let sq = (w_s.clone() * w_s.clone()).sum_dim(0) + (a_s.clone() * a_s.clone()) + eps_s;
            let norm = sq.sqrt(); // [1, H]
            let w_normed = (w_s / norm.clone()).detach().set_require_grad(w_req);
            let a_normed = (a_s / norm)
                .squeeze_dim::<1>(0)
                .detach()
                .set_require_grad(a_req);
            self.in_proj.weight = Param::initialized(self.in_proj.weight.id, w_normed);
            self.c_anchor_proj = Param::initialized(self.c_anchor_proj.id, a_normed);
        }
        for blk in &mut self.blocks {
            project_linear_cols_unit_sphere(&mut blk.fc1);
            project_linear_cols_unit_sphere(&mut blk.fc2);
        }
    }

    pub fn forward(&self, x: Tensor<B, 2>, cond: Option<Tensor<B, 2>>) -> Tensor<B, 2> {
        let [b, _] = x.dims();
        let h_dim = self.config.hidden_dim;

        // 1. Hyperspherical input shift + overflow-safe max-abs-scaled L2 normalization.
        let c_shift = self.c_shift.val().unsqueeze::<2>(); // [1, 1]
        let x_max = x.clone().detach().abs().max_dim(1); // [B, 1]
        let c_max = c_shift.clone().detach().abs().expand([b, 1]); // [B, 1]
        let scale = Tensor::cat(vec![x_max, c_max], 1)
            .max_dim(1)
            .clamp_min(1.0f32); // [B, 1]
        let x_s = x / scale.clone(); // [B, D_in]
        let c_s = c_shift / scale.clone(); // [B, 1]
        let inv_s = scale.ones_like() / scale;
        let eps_s = inv_s.clone() * inv_s * SIMBAV2_NORM_EPS;
        let denom = ((x_s.clone() * x_s.clone()).sum_dim(1) + c_s.clone() * c_s.clone() + eps_s)
            .sqrt(); // [B, 1]
        let x_shifted = x_s / denom.clone(); // [B, D_in]
        let c_hat = c_s / denom; // [B, 1]
        let anchor_row = self.c_anchor_proj.val().unsqueeze_dim::<2>(0); // [1, H]
        let mut h = l2_normalize_rows(
            linear_forward_2d(&self.in_proj, x_shifted, false, false) + c_hat * anchor_row,
        );

        // 2. Optional FiLM conditioning + unit-sphere re-projection.
        match (&self.film_linear, cond) {
            (Some(film_lin), Some(c)) => {
                assert_eq!(
                    c.dims(),
                    [b, self.config.cond_dim],
                    "SimBaV2Net::forward: cond dims {:?} != expected [{b}, {}]",
                    c.dims(),
                    self.config.cond_dim
                );
                let film = linear_forward_2d(film_lin, c, false, false);
                let gamma = film.clone().slice([0..b, 0..h_dim]);
                let beta = film.slice([0..b, h_dim..(2 * h_dim)]);
                h = l2_normalize_rows((gamma + 1.0) * h + beta);
            }
            (Some(_), None) => {
                panic!(
                    "SimBaV2Net::forward: cond tensor is required when cond_dim={} > 0",
                    self.config.cond_dim
                );
            }
            (None, Some(_)) => {
                panic!("SimBaV2Net::forward: unexpected cond tensor when cond_dim == 0");
            }
            (None, None) => {}
        }

        // 3. Hyperspherical LERP residual blocks.
        for blk in &self.blocks {
            h = blk.forward(h, self.activation);
        }

        // 4. FP32 output head.
        linear_forward_2d(&self.head, h, false, false)
    }

    /// Extracts canonical flat FP32 weights matching [`CpuDenseNet::from_fp32_weights`].
    pub fn flatten_weights(&self) -> Vec<f32> {
        let expected = self.config.param_count();
        let mut out = Vec::with_capacity(expected);
        push_param_1d(&self.c_shift, &mut out);
        push_param_1d(&self.c_anchor_proj, &mut out);
        push_linear(&self.in_proj, &mut out);
        if let Some(ref fl) = self.film_linear {
            push_linear(fl, &mut out);
        }
        for blk in &self.blocks {
            push_linear(&blk.fc1, &mut out);
            push_linear(&blk.fc2, &mut out);
            push_param_1d(&blk.alpha_logit, &mut out);
        }
        push_linear(&self.head, &mut out);
        assert_eq!(
            out.len(),
            expected,
            "SimBaV2Net flattened param count mismatch"
        );
        out
    }

    /// Exports this model into a ready-to-run [`CpuDenseNet`].
    pub fn export_cpu_dense(&self, quant: DenseQuantMode) -> Result<CpuDenseNet, String> {
        CpuDenseNet::from_fp32_weights(self.config, quant, &self.flatten_weights())
            .map(|net| net.with_activation(self.activation))
    }

    /// Exports and writes this model directly to a `.cbin` (`CDNS`) file.
    pub fn save_cbin(&self, path: impl AsRef<Path>, quant: DenseQuantMode) -> io::Result<()> {
        let cpu = self
            .export_cpu_dense(quant)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        cpu.save_cbin(path)
    }

    /// Loads canonical flat FP32 weights into a clone of this model (preserving `ParamId`s).
    pub fn load_from_fp32_weights(&self, flat: &[f32], device: &B::Device) -> Result<Self, String> {
        let expected = self.config.checked_param_count()?;
        if flat.len() != expected {
            return Err(format!("expected {expected} weights, got {}", flat.len()));
        }
        if !flat.iter().all(|v| v.is_finite()) {
            return Err("non-finite FP32 value in SimBaV2Net weights".into());
        }
        let mut cursor = 0usize;
        let c_shift = load_param(&self.c_shift, flat, &mut cursor, device);
        let c_anchor_proj = load_param(&self.c_anchor_proj, flat, &mut cursor, device);
        let in_proj = load_linear(&self.in_proj, flat, &mut cursor, device);
        let film_linear = self
            .film_linear
            .as_ref()
            .map(|fl| load_linear(fl, flat, &mut cursor, device));
        let blocks = self
            .blocks
            .iter()
            .map(|blk| SimBaV2Block {
                fc1: load_linear(&blk.fc1, flat, &mut cursor, device),
                fc2: load_linear(&blk.fc2, flat, &mut cursor, device),
                alpha_logit: load_param(&blk.alpha_logit, flat, &mut cursor, device),
            })
            .collect();
        let head = load_linear(&self.head, flat, &mut cursor, device);
        debug_assert_eq!(cursor, expected);
        Ok(Self {
            config: self.config,
            activation: self.activation,
            c_shift,
            c_anchor_proj,
            in_proj,
            film_linear,
            blocks,
            head,
        })
    }

    /// Loads FP32 weights from a [`CpuDenseNet`] (`DenseQuantMode::Fp32`) with matching config.
    pub fn load_from_cpu_dense(
        &self,
        cpu: &CpuDenseNet,
        device: &B::Device,
    ) -> Result<Self, String> {
        if *cpu.config() != self.config {
            return Err(format!(
                "DenseConfig mismatch: cpu={:?}, model={:?}",
                cpu.config(),
                self.config
            ));
        }
        let flat = cpu.to_fp32_weights()?;
        self.load_from_fp32_weights(&flat, device)
            .map(|m| m.with_activation(cpu.activation()))
    }
}

fn project_linear_cols_unit_sphere<B: Backend>(lin: &mut Linear<B>) {
    let w_val = lin.weight.val();
    let req_grad = w_val.is_require_grad();
    let scale = w_val.clone().abs().max_dim(0).clamp_min(1.0f32);
    let w_s = w_val / scale.clone();
    let inv_s = scale.ones_like() / scale;
    let eps_s = inv_s.clone() * inv_s * SIMBAV2_NORM_EPS;
    let norm = ((w_s.clone() * w_s.clone()).sum_dim(0) + eps_s).sqrt();
    let normed = (w_s / norm).detach().set_require_grad(req_grad);
    lin.weight = Param::initialized(lin.weight.id, normed);
}

fn push_param_1d<B: Backend>(p: &Param<Tensor<B, 1>>, out: &mut Vec<f32>) {
    out.extend_from_slice(
        &p.val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32"),
    );
}

fn push_linear<B: Backend>(lin: &Linear<B>, out: &mut Vec<f32>) {
    out.extend_from_slice(
        &lin.weight
            .val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32"),
    );
    out.extend_from_slice(
        &lin.bias
            .as_ref()
            .expect("dense linear bias")
            .val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32"),
    );
}

fn push_layer_norm<B: Backend>(ln: &LayerNorm<B>, out: &mut Vec<f32>) {
    out.extend_from_slice(
        &ln.gamma
            .val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32"),
    );
    out.extend_from_slice(
        &ln.beta
            .as_ref()
            .expect("dense layernorm beta")
            .val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32"),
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
    let b = lin.bias.as_ref().expect("dense linear bias");
    out.bias = Some(load_param(b, flat, cursor, device));
    out
}

fn load_layer_norm<B: Backend>(
    ln: &LayerNorm<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> LayerNorm<B> {
    let mut out = ln.clone();
    out.gamma = load_param(&ln.gamma, flat, cursor, device);
    let b = ln.beta.as_ref().expect("dense layernorm beta");
    out.beta = Some(load_param(b, flat, cursor, device));
    out
}

#[cfg(all(test, feature = "burn-ndarray"))]
mod tests {
    use super::*;
    use burn_autodiff::Autodiff;
    use burn_ndarray::NdArray;
    use cortex_env::SplitMix64;

    use crate::v4_vnni::{VnniBackend, has_avx2_u7, has_avx512_vnni, has_avx_vnni};

    type TestB = Autodiff<NdArray<f32>>;

    fn supported_backends() -> Vec<VnniBackend> {
        let mut out = vec![VnniBackend::Scalar];
        if has_avx2_u7() {
            out.push(VnniBackend::Avx2);
        }
        if has_avx_vnni() {
            out.push(VnniBackend::AvxVnni);
        }
        if has_avx512_vnni() {
            out.push(VnniBackend::Avx512Vnni);
        }
        out
    }

    fn gen_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
            .collect()
    }

    #[test]
    fn dense_burn_ndarray_vs_cpu_parity_and_quant_export() {
        let device = Default::default();
        let mut rng = SplitMix64::new(36_500);
        let backends = supported_backends();

        // 1. ItemForge DenseMlp (768->1344->32) + deeper 2-block MLP.
        for cfg in [
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 768,
                hidden_dim: 1344,
                output_dim: 32,
                cond_dim: 0,
                blocks: 1,
                schema_hash: DenseConfig::compute_schema_hash("itemforge_burn", 1),
            },
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 48,
                hidden_dim: 64,
                output_dim: 16,
                cond_dim: 0,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("mlp2_burn", 1),
            },
        ] {
            let model = DenseMlp::<TestB>::new(&cfg, &device);
            let cpu_fp = model.export_cpu_dense(DenseQuantMode::Fp32).expect("fp32");
            let cpu_w8 = model.export_cpu_dense(DenseQuantMode::W8).expect("w8");
            let cpu_w4 = model
                .export_cpu_dense(DenseQuantMode::W4Group32)
                .expect("w4");

            // Reload into fresh Burn model and verify identical flat weights.
            let reloaded_burn = DenseMlp::<TestB>::new(&cfg, &device)
                .load_from_cpu_dense(&cpu_fp, &device)
                .expect("load_from_cpu_dense");
            assert_eq!(model.flatten_weights(), reloaded_burn.flatten_weights());

            let mut sc_fp = cpu_fp.scratch(64);
            let mut sc_w8 = cpu_w8.scratch(64);
            let mut sc_w4 = cpu_w4.scratch(64);

            for &rows in &[1usize, 7, 16] {
                let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.0);
                let x_t = Tensor::<TestB, 2>::from_data(
                    TensorData::new(x.clone(), [rows, cfg.input_dim]),
                    &device,
                );
                let burn_out = model
                    .forward(x_t)
                    .into_data()
                    .to_vec::<f32>()
                    .expect("burn out");
                let mut cpu_out = vec![0.0f32; rows * cfg.output_dim];
                cpu_fp
                    .forward_into(&x, None, rows, &mut sc_fp, &mut cpu_out)
                    .expect("cpu fp32");

                let max_err = burn_out
                    .iter()
                    .zip(cpu_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "DenseMlp Burn vs CpuDenseNet(Fp32) drift {max_err} >= 1e-5 (rows={rows})"
                );

                // W8 / W4Group32 0-ULP parity across VnniBackends.
                for (qnet, sc) in [(&cpu_w8, &mut sc_w8), (&cpu_w4, &mut sc_w4)] {
                    let ref_net = qnet.clone().with_backend(VnniBackend::Scalar);
                    let mut ref_out = vec![0.0f32; rows * cfg.output_dim];
                    ref_net.forward_into(&x, None, rows, sc, &mut ref_out).unwrap();
                    for &be in &backends {
                        let bnet = qnet.clone().with_backend(be);
                        let mut bout = vec![0.0f32; rows * cfg.output_dim];
                        bnet.forward_into(&x, None, rows, sc, &mut bout).unwrap();
                        for (a, b) in bout.iter().zip(ref_out.iter()) {
                            assert_eq!(a.to_bits(), b.to_bits());
                        }
                    }
                }
            }
        }

        // 2. CodeDungeon SimBaFilmNet (96->64->48 b=2, 96->128->48 b=3, and unconditioned).
        for cfg in [
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 96,
                hidden_dim: 64,
                output_dim: 48,
                cond_dim: 16,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("cd_burn_64x2", 1),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 96,
                hidden_dim: 128,
                output_dim: 48,
                cond_dim: 16,
                blocks: 3,
                schema_hash: DenseConfig::compute_schema_hash("cd_burn_128x3", 1),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 96,
                hidden_dim: 64,
                output_dim: 48,
                cond_dim: 0,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("cd_burn_nocond", 1),
            },
        ] {
            let model = SimBaFilmNet::<TestB>::new(&cfg, &device);
            let cpu_fp = model.export_cpu_dense(DenseQuantMode::Fp32).expect("fp32");
            let cpu_w8 = model.export_cpu_dense(DenseQuantMode::W8).expect("w8");
            let cpu_w4 = model
                .export_cpu_dense(DenseQuantMode::W4Group32)
                .expect("w4");

            let reloaded_burn = SimBaFilmNet::<TestB>::new(&cfg, &device)
                .load_from_cpu_dense(&cpu_fp, &device)
                .expect("load_from_cpu_dense");
            assert_eq!(model.flatten_weights(), reloaded_burn.flatten_weights());

            let path = std::env::temp_dir().join(format!(
                "cortex_dense_burn_simba_{:x}.cbin",
                cfg.schema_hash
            ));
            model
                .save_cbin(&path, DenseQuantMode::W4Group32)
                .expect("save_cbin");
            let disk_w4 = CpuDenseNet::load_cbin(&path, Some(cfg.schema_hash)).expect("load_cbin");
            let _ = std::fs::remove_file(&path);

            let mut sc_fp = cpu_fp.scratch(64);
            let mut sc_w8 = cpu_w8.scratch(64);
            let mut sc_w4 = cpu_w4.scratch(64);

            for &rows in &[1usize, 7, 64] {
                let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.0);
                let cond_vec = if cfg.cond_dim > 0 {
                    Some(gen_vec(&mut rng, rows * cfg.cond_dim, 1.0))
                } else {
                    None
                };
                let x_t = Tensor::<TestB, 2>::from_data(
                    TensorData::new(x.clone(), [rows, cfg.input_dim]),
                    &device,
                );
                let c_t = cond_vec.as_ref().map(|cv| {
                    Tensor::<TestB, 2>::from_data(
                        TensorData::new(cv.clone(), [rows, cfg.cond_dim]),
                        &device,
                    )
                });

                let burn_out = model
                    .forward(x_t, c_t)
                    .into_data()
                    .to_vec::<f32>()
                    .expect("burn out");
                let mut cpu_out = vec![0.0f32; rows * cfg.output_dim];
                cpu_fp
                    .forward_into(&x, cond_vec.as_deref(), rows, &mut sc_fp, &mut cpu_out)
                    .expect("cpu fp32");

                let max_err = burn_out
                    .iter()
                    .zip(cpu_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "SimBaFilmNet Burn vs CpuDenseNet(Fp32) drift {max_err} >= 1e-5 (rows={rows})"
                );

                // Verify save_cbin W4 matches export_cpu_dense W4 bit-identically.
                let mut out_mem = vec![0.0f32; rows * cfg.output_dim];
                let mut out_disk = vec![0.0f32; rows * cfg.output_dim];
                cpu_w4
                    .forward_into(&x, cond_vec.as_deref(), rows, &mut sc_w4, &mut out_mem)
                    .unwrap();
                disk_w4
                    .forward_into(&x, cond_vec.as_deref(), rows, &mut sc_w4, &mut out_disk)
                    .unwrap();
                for (a, b) in out_mem.iter().zip(out_disk.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }

                // 0-ULP parity across VnniBackends for W8 and W4.
                for (qnet, sc) in [(&cpu_w8, &mut sc_w8), (&cpu_w4, &mut sc_w4)] {
                    let ref_net = qnet.clone().with_backend(VnniBackend::Scalar);
                    let mut ref_out = vec![0.0f32; rows * cfg.output_dim];
                    ref_net
                        .forward_into(&x, cond_vec.as_deref(), rows, sc, &mut ref_out)
                        .unwrap();
                    for &be in &backends {
                        let bnet = qnet.clone().with_backend(be);
                        let mut bout = vec![0.0f32; rows * cfg.output_dim];
                        bnet.forward_into(&x, cond_vec.as_deref(), rows, sc, &mut bout)
                            .unwrap();
                        for (a, b) in bout.iter().zip(ref_out.iter()) {
                            assert_eq!(a.to_bits(), b.to_bits());
                        }
                    }
                }
            }
        }
    }

    fn sgd_param<const D: usize>(
        p: &mut Param<Tensor<TestB, D>>,
        grads: &<TestB as burn_core::tensor::backend::AutodiffBackend>::Gradients,
        lr: f32,
    ) {
        let g = p.grad(grads).expect("expected gradient on parameter");
        let g_vals = g.clone().into_data().to_vec::<f32>().expect("f32 grad");
        assert!(g_vals.iter().all(|v| v.is_finite()), "non-finite gradient");
        let next = p.val().inner() - g * lr;
        *p = Param::initialized(p.id, Tensor::<TestB, D>::from_inner(next).require_grad());
    }

    fn sgd_linear(
        lin: &mut Linear<TestB>,
        grads: &<TestB as burn_core::tensor::backend::AutodiffBackend>::Gradients,
        lr: f32,
    ) {
        sgd_param(&mut lin.weight, grads, lr);
        if let Some(b) = lin.bias.as_mut() {
            sgd_param(b, grads, lr);
        }
    }

    fn sgd_ln(
        ln: &mut LayerNorm<TestB>,
        grads: &<TestB as burn_core::tensor::backend::AutodiffBackend>::Gradients,
        lr: f32,
    ) {
        sgd_param(&mut ln.gamma, grads, lr);
        if let Some(b) = ln.beta.as_mut() {
            sgd_param(b, grads, lr);
        }
    }

    #[test]
    fn dense_burn_autodiff_3step_training_smoke() {
        let device = Default::default();
        let mut rng = SplitMix64::new(36_900);

        // 1. DenseMlp 3-step MSE training smoke.
        let mlp_cfg = DenseConfig {
            arch: DenseArch::MlpGelu,
            input_dim: 64,
            hidden_dim: 128,
            output_dim: 16,
            cond_dim: 0,
            blocks: 1,
            schema_hash: DenseConfig::compute_schema_hash("mlp_train_smoke", 1),
        };
        let mut mlp = DenseMlp::<TestB>::new(&mlp_cfg, &device);
        let x_mlp = Tensor::<TestB, 2>::from_data(
            TensorData::new(gen_vec(&mut rng, 16 * 64, 1.0), [16, 64]),
            &device,
        );
        let y_mlp = Tensor::<TestB, 2>::from_data(
            TensorData::new(gen_vec(&mut rng, 16 * 16, 1.0), [16, 16]),
            &device,
        );
        let mut mlp_losses = [0.0f32; 3];
        for slot in &mut mlp_losses {
            let pred = mlp.forward(x_mlp.clone());
            let diff = pred - y_mlp.clone();
            let loss = (diff.clone() * diff).mean();
            let lv = loss.clone().into_data().to_vec::<f32>().unwrap()[0];
            assert!(lv.is_finite(), "DenseMlp loss non-finite: {lv}");
            *slot = lv;
            let grads = loss.backward();
            for l in &mut mlp.hidden_layers {
                sgd_linear(l, &grads, 0.1);
            }
            sgd_linear(&mut mlp.head, &grads, 0.1);
        }
        assert!(
            mlp_losses[2] < mlp_losses[0],
            "DenseMlp loss did not drop: {mlp_losses:?}"
        );

        // 2. SimBaFilmNet 3-step MSE training smoke (CodeDungeon shape).
        let cd_cfg = DenseConfig {
            arch: DenseArch::SimBaFilm,
            input_dim: 96,
            hidden_dim: 64,
            output_dim: 48,
            cond_dim: 16,
            blocks: 2,
            schema_hash: DenseConfig::compute_schema_hash("simba_train_smoke", 1),
        };
        let mut net = SimBaFilmNet::<TestB>::new(&cd_cfg, &device);
        let x_cd = Tensor::<TestB, 2>::from_data(
            TensorData::new(gen_vec(&mut rng, 16 * 96, 1.0), [16, 96]),
            &device,
        );
        let c_cd = Tensor::<TestB, 2>::from_data(
            TensorData::new(gen_vec(&mut rng, 16 * 16, 1.0), [16, 16]),
            &device,
        );
        let y_cd = Tensor::<TestB, 2>::from_data(
            TensorData::new(gen_vec(&mut rng, 16 * 48, 1.0), [16, 48]),
            &device,
        );
        let mut cd_losses = [0.0f32; 3];
        for slot in &mut cd_losses {
            let pred = net.forward(x_cd.clone(), Some(c_cd.clone()));
            let diff = pred - y_cd.clone();
            let loss = (diff.clone() * diff).mean();
            let lv = loss.clone().into_data().to_vec::<f32>().unwrap()[0];
            assert!(lv.is_finite(), "SimBaFilmNet loss non-finite: {lv}");
            *slot = lv;
            let grads = loss.backward();
            sgd_linear(&mut net.in_proj, &grads, 0.1);
            if let Some(fl) = net.film_linear.as_mut() {
                sgd_linear(fl, &grads, 0.1);
            }
            for blk in &mut net.blocks {
                sgd_ln(&mut blk.norm, &grads, 0.1);
                sgd_linear(&mut blk.fc1, &grads, 0.1);
                sgd_linear(&mut blk.fc2, &grads, 0.1);
            }
            sgd_ln(&mut net.final_norm, &grads, 0.1);
            sgd_linear(&mut net.head, &grads, 0.1);
        }
        assert!(
            cd_losses[2] < cd_losses[0],
            "SimBaFilmNet loss did not drop: {cd_losses:?}"
        );
    }
}
