//! Feature-gated Burn 0.21 training module (`Spatial2dBurn<B>`) mirroring
//! [`CpuSpatial2dNet`] (`DW3x3 -> optional FiLM -> SiLU -> PW1x1 + residual`) across
//! `NdArray`, `Wgpu`/`Vulkan`, and `Cuda`.

use std::io;
use std::path::Path;

use burn_core as burn;
use burn_core::module::{Module, Param};
use burn_core::tensor::activation::silu;
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Tensor, TensorData};
use burn_nn::conv::{Conv2d, Conv2dConfig};
use burn_nn::{Linear, LinearConfig, PaddingConfig2d};

use crate::spatial2d::{
    CpuSpatial2dNet, Spatial2dBoundary, Spatial2dConfig, Spatial2dQuantMode,
};
use crate::v4_burn::{linear_forward_2d, zero_init_linear};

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
            .map(|_| Spatial2dBlockBurn {
                dw: Conv2dConfig::new([c, c], [3, 3])
                    .with_groups(c)
                    .with_padding(pad_cfg.clone())
                    .with_bias(true)
                    .init(device),
                pw: LinearConfig::new(c, c).init(device),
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
            let delta = linear_forward_2d(&blk.pw, z_2d, false, false).reshape([b, h, w, c]);
            x = x + delta;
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
