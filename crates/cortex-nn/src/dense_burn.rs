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
use burn_core::tensor::activation::gelu;
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Tensor, TensorData};
use burn_nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};

use crate::burn_model::SimBaResBlock;
use crate::config::LAYER_NORM_EPS;
use crate::dense_net::{CpuDenseNet, DenseArch, DenseConfig, DenseQuantMode};
use crate::v4_burn::linear_forward_2d;

/// Stacked `Linear -> GELU` hidden MLP followed by an FP32 `Linear` head.
#[derive(Module, Debug)]
pub struct DenseMlp<B: Backend> {
    #[module(skip)]
    pub config: DenseConfig,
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
            hidden_layers,
            head,
        }
    }

    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let mut h = x;
        for layer in &self.hidden_layers {
            h = gelu(linear_forward_2d(layer, h, false, false));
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
    }
}

/// Conditioned residual dense network: `Linear(in -> H)` -> optional FiLM(`cond -> 2H`) ->
/// `blocks` × [`SimBaResBlock`] -> final `LayerNorm` -> FP32 `Linear(H -> out)`.
#[derive(Module, Debug)]
pub struct SimBaFilmNet<B: Backend> {
    #[module(skip)]
    pub config: DenseConfig,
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
            in_proj,
            film_linear,
            blocks,
            final_norm,
            head,
        }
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
            h = blk.forward(h);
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
    }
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
