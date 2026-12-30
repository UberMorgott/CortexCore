//! Feature-gated Burn 0.21 GPU/CPU training module for PPNN v4 Transformer + 2D PairBias
//! + Action-to-Entity Cross-Attention + Sibling Q-Head.
//!
//! Uses explicit FP32 `(Q @ K^T) * inv_sqrt_d + pair_bias + pad_mask -> softmax -> @ V`
//! (never `flash_attention`, which silently drops additive `attn_bias` in Burn 0.21).

use std::io;
use std::path::Path;

use burn_core as burn;
use burn_core::module::{Initializer, Module, Param};
use burn_core::tensor::activation::{log_softmax, silu, softmax};
use burn_core::tensor::backend::{Backend, DTypeUsage};
use burn_core::tensor::{DType, Element, FloatDType, Int, Tensor, TensorData, Transaction};
use burn_nn::{Linear, LinearConfig};

use crate::v4_config::{
    CbinFormat, PAIR_BUCKETS_TACTICAL, PairBiasSpec, RMS_NORM_EPS, V4Config, load_cbin_v4,
    save_cbin_v4,
};
use crate::v4_cpu::CpuV4Net;
use crate::v4_vnni::{CpuV4VnniNet, save_cbin_v5_compressed};

/// Per-token dynamic `u7` (`0..=127`) fake quantization with Straight-Through Estimator (STE):
/// forward returns exact `u7`-dequantized activations, backward passes gradients straight through.
fn fake_quant_act_u7<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let last = D - 1;
    let x_off = x.clone().set_require_grad(false);
    let x_min = x_off.clone().min_dim(last);
    let x_max = x_off.clone().max_dim(last);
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

/// Symmetric per-output-channel `i8` (`-127..=127`) weight fake quantization with STE.
/// Burn `Linear::weight` has shape `[d_in, d_out]`, so max-abs reduces along dim `0`.
fn fake_quant_weight_i8<B: Backend>(w: Tensor<B, 2>) -> Tensor<B, 2> {
    let w_off = w.clone().set_require_grad(false);
    let max_abs = w_off.clone().abs().max_dim(0);
    let active = max_abs.clone().greater_elem(1e-12f32).float();
    let safe_max = max_abs.clone().clamp_min(1e-12f32);
    let scale = (max_abs / 127.0f32) * active.clone();
    let inv_scale = (safe_max.ones_like() * 127.0f32 / safe_max) * active;
    let q = (w_off.clone() * inv_scale).round().clamp(-127.0f32, 127.0f32);
    let w_fq = q * scale;
    w + (w_fq - w_off)
}

/// Picks the largest Split-K group count `g <= 32` dividing `m = B * seq` with at least 256
/// rows per group (or `1` for pure 2D matmul on small batches). Avoids both Burn's `[B, D_in, D_out]`
/// 3D `dW` explosion (`2.53 GiB/step` at `B = 512`) and huge-K 2D backward SM starvation (`G = 1`
/// at `N = 64`), cutting `dW` intermediates 16x while saturating all SMs.
#[inline]
fn choose_linear_groups(m: usize) -> usize {
    const MAX_G: usize = 32;
    const MIN_ROWS_PER_GROUP: usize = 256;
    let max_g = (m / MIN_ROWS_PER_GROUP).min(MAX_G);
    if max_g < 2 {
        return 1;
    }
    let mut g = max_g;
    while g >= 2 {
        if m.is_multiple_of(g) {
            return g;
        }
        g -= 1;
    }
    1
}

#[inline]
pub(crate) fn bf16_amp_supported<B: Backend>(device: &B::Device) -> bool {
    B::FloatElem::dtype() == DType::F32
        && B::dtype_usage(device, DType::BF16).contains(DTypeUsage::Accelerated)
}

#[inline]
pub(crate) fn dtype_to_float_dtype(dt: DType) -> FloatDType {
    match dt {
        DType::F64 => FloatDType::F64,
        DType::F32 => FloatDType::F32,
        DType::Flex32 => FloatDType::Flex32,
        DType::F16 => FloatDType::F16,
        DType::BF16 => FloatDType::BF16,
        _ => FloatDType::F32,
    }
}

#[inline]
pub(crate) fn backend_float_dtype<B: Backend>() -> DType {
    B::FloatElem::dtype()
}

/// Ensures `x` matches `B::FloatElem`'s dtype (zero-cost no-op when matching).
/// Guards `V4Model<Cuda<bf16, i32>>` against Burn 0.21's global `DeviceSettingsRegistry`
/// locking `CudaDevice(0)` to `F32` when `Cuda<f32>` runs earlier in the same process.
#[inline]
pub(crate) fn ensure_backend_dtype<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let target = B::FloatElem::dtype();
    if x.dtype() == target {
        x
    } else {
        x.cast(dtype_to_float_dtype(target))
    }
}

/// Initializes a `Linear<B>`, eagerly materializing its `Param`s (preventing lazy RNG
/// divergence on `.clone()`) and matching `B::FloatElem`'s dtype even in mixed-dtype processes.
pub(crate) fn init_linear<B: Backend>(cfg: LinearConfig, device: &B::Device) -> Linear<B> {
    let mut lin = cfg.init(device);
    let target = B::FloatElem::dtype();
    let w = lin.weight.val();
    let w = if w.dtype() == target {
        w
    } else {
        let req = w.is_require_grad();
        w.set_require_grad(false)
            .cast(dtype_to_float_dtype(target))
            .set_require_grad(req)
    };
    lin.weight = Param::initialized(lin.weight.id, w);
    if let Some(b) = lin.bias.take() {
        let bv = b.val();
        let bv = if bv.dtype() == target {
            bv
        } else {
            let req = bv.is_require_grad();
            bv.set_require_grad(false)
                .cast(dtype_to_float_dtype(target))
                .set_require_grad(req)
        };
        lin.bias = Some(Param::initialized(b.id, bv));
    }
    lin
}

/// Softmax in FP32 when input is lower precision (e.g. pure `Cuda<bf16, i32>` inference),
/// zero-cost no-op when already `DType::F32`.
#[inline]
pub(crate) fn softmax_f32<B: Backend, const D: usize>(x: Tensor<B, D>, dim: usize) -> Tensor<B, D> {
    let orig_dt = x.dtype();
    if orig_dt == DType::F32 {
        softmax(x, dim)
    } else {
        softmax(x.cast(FloatDType::F32), dim).cast(dtype_to_float_dtype(orig_dt))
    }
}

#[inline]
pub(crate) fn linear_forward_3d<B: Backend>(
    lin: &Linear<B>,
    x: Tensor<B, 3>,
    qat: bool,
    use_bf16: bool,
) -> Tensor<B, 3> {
    linear_forward_3d_impl(lin, x, qat, use_bf16, false)
}

#[inline]
pub(crate) fn linear_forward_3d_impl<B: Backend>(
    lin: &Linear<B>,
    x: Tensor<B, 3>,
    qat: bool,
    use_bf16: bool,
    out_bf16: bool,
) -> Tensor<B, 3> {
    let use_bf16 = use_bf16 && !qat;
    let keep_bf16 = use_bf16 && out_bf16 && lin.bias.is_none();
    let [b, seq, d_in] = x.dims();
    let [_, d_out] = lin.weight.val().dims();
    let m = b * seq;
    let g = choose_linear_groups(m);
    if g >= 2 {
        let xg = x.reshape([g, m / g, d_in]);
        let out = if use_bf16 {
            let x_bf = if xg.dtype() == DType::BF16 {
                xg
            } else {
                xg.cast(FloatDType::BF16)
            };
            let w_bf = lin.weight.val().cast(FloatDType::BF16).unsqueeze::<3>();
            let o = x_bf.matmul(w_bf);
            let o = if keep_bf16 { o } else { o.cast(FloatDType::F32) };
            match &lin.bias {
                Some(bias) => o + bias.val().unsqueeze::<2>().unsqueeze::<3>(),
                None => o,
            }
        } else if !qat {
            lin.forward(xg)
        } else {
            let x_q = fake_quant_act_u7(xg);
            let w_q = fake_quant_weight_i8(lin.weight.val());
            let o = x_q.matmul(w_q.unsqueeze());
            match &lin.bias {
                Some(bias) => o + bias.val().unsqueeze::<2>().unsqueeze::<3>(),
                None => o,
            }
        };
        out.reshape([b, seq, d_out])
    } else {
        linear_forward_2d_impl(lin, x.reshape([m, d_in]), qat, use_bf16, out_bf16)
            .reshape([b, seq, d_out])
    }
}

/// Slices a packed `[d_in, K * part_dim]` weight matrix (and optional bias) into `K` `[d_in, part_dim]`
/// projections instead of slicing `[B, seq, K * part_dim]` activations, avoiding Burn's `zeros +
/// slice_assign` activation-slice backward buffers while keeping `lin.weight` as a single `Param`.
#[cfg(test)]
#[inline]
pub(crate) fn linear_split_3d<B: Backend, const K: usize>(
    lin: &Linear<B>,
    x: Tensor<B, 3>,
    qat: bool,
    use_bf16: bool,
    part_dim: usize,
) -> [Tensor<B, 3>; K] {
    linear_split_3d_impl(lin, x, qat, use_bf16, false, part_dim)
}

#[inline]
pub(crate) fn linear_split_3d_impl<B: Backend, const K: usize>(
    lin: &Linear<B>,
    x: Tensor<B, 3>,
    qat: bool,
    use_bf16: bool,
    out_bf16: bool,
    part_dim: usize,
) -> [Tensor<B, 3>; K] {
    let use_bf16 = use_bf16 && !qat;
    let keep_bf16 = use_bf16 && out_bf16 && lin.bias.is_none();
    let [b, seq, d_in] = x.dims();
    let m = b * seq;
    let g = choose_linear_groups(m);
    let w = if use_bf16 {
        lin.weight.val().cast(FloatDType::BF16)
    } else if qat {
        fake_quant_weight_i8(lin.weight.val())
    } else {
        lin.weight.val()
    };
    let bias_val = lin.bias.as_ref().map(|bi| bi.val());
    if g >= 2 {
        let xg = x.reshape([g, m / g, d_in]);
        let xq = if use_bf16 {
            if xg.dtype() == DType::BF16 {
                xg
            } else {
                xg.cast(FloatDType::BF16)
            }
        } else if qat {
            fake_quant_act_u7(xg)
        } else {
            xg
        };
        core::array::from_fn(|p| {
            let start = p * part_dim;
            let wp = w
                .clone()
                .slice([0..d_in, start..(start + part_dim)])
                .unsqueeze::<3>();
            let o = xq.clone().matmul(wp);
            let o = if use_bf16 && !keep_bf16 {
                o.cast(FloatDType::F32)
            } else {
                o
            };
            let o = match &bias_val {
                Some(bv) => {
                    o + bv
                        .clone()
                        .slice([start..(start + part_dim)])
                        .reshape([1, 1, part_dim])
                }
                None => o,
            };
            o.reshape([b, seq, part_dim])
        })
    } else {
        let x2 = x.reshape([m, d_in]);
        let xq = if use_bf16 {
            if x2.dtype() == DType::BF16 {
                x2
            } else {
                x2.cast(FloatDType::BF16)
            }
        } else if qat {
            fake_quant_act_u7(x2)
        } else {
            x2
        };
        core::array::from_fn(|p| {
            let start = p * part_dim;
            let wp = w.clone().slice([0..d_in, start..(start + part_dim)]);
            let o = xq.clone().matmul(wp);
            let o = if use_bf16 && !keep_bf16 {
                o.cast(FloatDType::F32)
            } else {
                o
            };
            let o = match &bias_val {
                Some(bv) => o + bv.clone().slice([start..(start + part_dim)]).unsqueeze::<2>(),
                None => o,
            };
            o.reshape([b, seq, part_dim])
        })
    }
}

/// Projects one shared `[B, seq, d_in]` tensor through `K` linear layers, reusing a single
/// grouped/2D reshape and (when `qat == true` or `use_bf16 == true`) a single input transform.
#[cfg(test)]
#[inline]
pub(crate) fn linear_multi_3d<B: Backend, const K: usize>(
    lins: [&Linear<B>; K],
    x: Tensor<B, 3>,
    qat: bool,
    use_bf16: bool,
) -> [Tensor<B, 3>; K] {
    linear_multi_3d_impl(lins, x, qat, use_bf16, false)
}

#[inline]
pub(crate) fn linear_multi_3d_impl<B: Backend, const K: usize>(
    lins: [&Linear<B>; K],
    x: Tensor<B, 3>,
    qat: bool,
    use_bf16: bool,
    out_bf16_if_biasless: bool,
) -> [Tensor<B, 3>; K] {
    let use_bf16 = use_bf16 && !qat;
    let [b, seq, d_in] = x.dims();
    let m = b * seq;
    let g = choose_linear_groups(m);
    if g >= 2 {
        let xg = x.reshape([g, m / g, d_in]);
        let xq = if use_bf16 {
            if xg.dtype() == DType::BF16 {
                xg
            } else {
                xg.cast(FloatDType::BF16)
            }
        } else if qat {
            fake_quant_act_u7(xg)
        } else {
            xg
        };
        core::array::from_fn(|i| {
            let lin = lins[i];
            let w = if use_bf16 {
                lin.weight.val().cast(FloatDType::BF16)
            } else if qat {
                fake_quant_weight_i8(lin.weight.val())
            } else {
                lin.weight.val()
            };
            let [_, d_out] = w.dims();
            let o = xq.clone().matmul(w.unsqueeze::<3>());
            let keep_bf16 = use_bf16 && out_bf16_if_biasless && lin.bias.is_none();
            let o = if use_bf16 && !keep_bf16 {
                o.cast(FloatDType::F32)
            } else {
                o
            };
            let o = match &lin.bias {
                Some(bias) => o + bias.val().unsqueeze::<2>().unsqueeze::<3>(),
                None => o,
            };
            o.reshape([b, seq, d_out])
        })
    } else {
        let x2 = x.reshape([m, d_in]);
        let xq = if use_bf16 {
            if x2.dtype() == DType::BF16 {
                x2
            } else {
                x2.cast(FloatDType::BF16)
            }
        } else if qat {
            fake_quant_act_u7(x2)
        } else {
            x2
        };
        core::array::from_fn(|i| {
            let lin = lins[i];
            let w = if use_bf16 {
                lin.weight.val().cast(FloatDType::BF16)
            } else if qat {
                fake_quant_weight_i8(lin.weight.val())
            } else {
                lin.weight.val()
            };
            let [_, d_out] = w.dims();
            let o = xq.clone().matmul(w);
            let keep_bf16 = use_bf16 && out_bf16_if_biasless && lin.bias.is_none();
            let o = if use_bf16 && !keep_bf16 {
                o.cast(FloatDType::F32)
            } else {
                o
            };
            let o = match &lin.bias {
                Some(bias) => o + bias.val().unsqueeze::<2>(),
                None => o,
            };
            o.reshape([b, seq, d_out])
        })
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn linear_forward_3d_legacy<B: Backend>(
    lin: &Linear<B>,
    x: Tensor<B, 3>,
    qat: bool,
) -> Tensor<B, 3> {
    if !qat {
        return lin.forward(x);
    }
    let x_q = fake_quant_act_u7(x);
    let w_q = fake_quant_weight_i8(lin.weight.val());
    let out = x_q.matmul(w_q.unsqueeze());
    match &lin.bias {
        Some(b) => out + b.val().unsqueeze::<2>().unsqueeze::<3>(),
        None => out,
    }
}

#[inline]
pub(crate) fn linear_forward_2d<B: Backend>(
    lin: &Linear<B>,
    x: Tensor<B, 2>,
    qat: bool,
    use_bf16: bool,
) -> Tensor<B, 2> {
    linear_forward_2d_impl(lin, x, qat, use_bf16, false)
}

#[inline]
pub(crate) fn linear_forward_2d_impl<B: Backend>(
    lin: &Linear<B>,
    x: Tensor<B, 2>,
    qat: bool,
    use_bf16: bool,
    out_bf16: bool,
) -> Tensor<B, 2> {
    if use_bf16 && !qat {
        let keep_bf16 = out_bf16 && lin.bias.is_none();
        let x_bf = if x.dtype() == DType::BF16 {
            x
        } else {
            x.cast(FloatDType::BF16)
        };
        let w_bf = lin.weight.val().cast(FloatDType::BF16);
        let out = x_bf.matmul(w_bf);
        let out = if keep_bf16 {
            out
        } else {
            out.cast(FloatDType::F32)
        };
        return match &lin.bias {
            Some(b) => out + b.val().unsqueeze(),
            None => out,
        };
    }
    if !qat {
        return lin.forward(x);
    }
    let x_q = fake_quant_act_u7(x);
    let w_q = fake_quant_weight_i8(lin.weight.val());
    let out = x_q.matmul(w_q);
    match &lin.bias {
        Some(b) => out + b.val().unsqueeze(),
        None => out,
    }
}

/// Explicit FP32 Pre-RMSNorm (`x * rsqrt(mean(x^2) + eps) * gamma`) matching `CpuV4Net`.
/// Automatically promotes non-FP32 inputs (e.g. pure `Cuda<bf16, i32>` inference) to FP32
/// internally and casts back to the original float dtype (zero-cost no-op when already FP32).
#[derive(Module, Debug)]
pub struct V4RmsNorm<B: Backend> {
    pub gamma: Param<Tensor<B, 1>>,
    #[module(skip)]
    pub eps: f32,
}

impl<B: Backend> V4RmsNorm<B> {
    pub fn new(d_model: usize, device: &B::Device) -> Self {
        Self {
            gamma: Param::from_tensor(Tensor::ones([d_model], (device, backend_float_dtype::<B>()))),
            eps: RMS_NORM_EPS,
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let orig_dt = x.dtype();
        #[cfg(feature = "gpu-cuda")]
        let (x, gamma) =
            match crate::v4_cuda_kernels::try_fused_rmsnorm(x, self.gamma.val(), self.eps) {
                Ok(out) => return out,
                Err(inputs) => inputs,
            };
        #[cfg(not(feature = "gpu-cuda"))]
        let gamma = self.gamma.val();

        if orig_dt == DType::F32 {
            let [_, _, d] = x.dims();
            let ms = (x.clone() * x.clone()).mean_dim(2);
            let inv_rms = (ms + self.eps).sqrt().recip();
            x * inv_rms * gamma.reshape([1, 1, d])
        } else {
            let [_, _, d] = x.dims();
            let x_f32 = x.cast(FloatDType::F32);
            let ms = (x_f32.clone() * x_f32.clone()).mean_dim(2);
            let inv_rms = (ms + self.eps).sqrt().recip();
            let gamma_f32 = gamma.cast(FloatDType::F32).reshape([1, 1, d]);
            (x_f32 * inv_rms * gamma_f32).cast(dtype_to_float_dtype(orig_dt))
        }
    }
}

/// Fused (on CUDA) or generic residual-less `RMSNorm + [FiLM] + [Cast->BF16]`.
/// `film_2d` (if `Some`) has shape `[B, 2*D]` (`[fg, fb]`).
#[inline]
pub(crate) fn apply_rmsnorm_film<B: Backend>(
    norm: &V4RmsNorm<B>,
    x: Tensor<B, 3>,
    film_2d: Option<Tensor<B, 2>>,
    out_bf16: bool,
) -> Tensor<B, 3> {
    #[cfg(feature = "gpu-cuda")]
    let (x, film_2d) = match crate::v4_cuda_kernels::try_fused_rmsnorm_film(
        x,
        norm.gamma.val(),
        norm.eps,
        film_2d,
        out_bf16,
    ) {
        Ok(out) => return out,
        Err((x, _, film_2d)) => (x, film_2d),
    };
    #[cfg(not(feature = "gpu-cuda"))]
    let _ = out_bf16;

    let [b, _, d] = x.dims();
    let mut h = norm.forward(x);
    if let Some(fl) = film_2d {
        let fg = fl.clone().slice([0..b, 0..d]).reshape([b, 1, d]);
        let fb = fl.slice([0..b, d..2 * d]).reshape([b, 1, d]);
        h = (fg + 1.0) * h + fb;
    }
    h
}

/// Fused (on CUDA) or generic `x_sum = x + res; y = [Cast]([FiLM](RMSNorm(x_sum)))`.
/// Returns `(x_sum, y)` so Smolgen can read pre-`norm1` `h0 = x_sum[:, 0:1, :]`.
#[inline]
pub(crate) fn apply_res_rmsnorm_film<B: Backend>(
    norm: &V4RmsNorm<B>,
    x: Tensor<B, 3>,
    res: Tensor<B, 3>,
    film_2d: Option<Tensor<B, 2>>,
    out_bf16: bool,
) -> (Tensor<B, 3>, Tensor<B, 3>) {
    #[cfg(feature = "gpu-cuda")]
    let (x, res, film_2d) = match crate::v4_cuda_kernels::try_fused_res_rmsnorm_film(
        x,
        res,
        norm.gamma.val(),
        norm.eps,
        film_2d,
        out_bf16,
    ) {
        Ok(pair) => return pair,
        Err((x, res, _, film_2d)) => (x, res, film_2d),
    };
    #[cfg(not(feature = "gpu-cuda"))]
    let _ = out_bf16;

    let res_aligned = if res.dtype() == x.dtype() {
        res
    } else {
        res.cast(dtype_to_float_dtype(x.dtype()))
    };
    let x_sum = x + res_aligned;
    let h = apply_rmsnorm_film(norm, x_sum.clone(), film_2d, false);
    (x_sum, h)
}

/// Fused (on CUDA) or generic `final_norm(x + res)` (skips writing `x_sum` in inference).
#[inline]
pub(crate) fn apply_res_rmsnorm_only<B: Backend>(
    norm: &V4RmsNorm<B>,
    x: Tensor<B, 3>,
    res: Tensor<B, 3>,
) -> Tensor<B, 3> {
    #[cfg(feature = "gpu-cuda")]
    let (x, res) = match crate::v4_cuda_kernels::try_fused_res_rmsnorm_only(
        x,
        res,
        norm.gamma.val(),
        norm.eps,
    ) {
        Ok(out) => return out,
        Err((x, res, _)) => (x, res),
    };

    let res_aligned = if res.dtype() == x.dtype() {
        res
    } else {
        res.cast(dtype_to_float_dtype(x.dtype()))
    };
    norm.forward(x + res_aligned)
}

#[inline]
pub(crate) fn can_fuse_res_out_bf16<B: Backend>(b: usize, n: usize, d: usize, use_bf16: bool) -> bool {
    if !use_bf16 {
        return false;
    }
    #[cfg(feature = "gpu-cuda")]
    {
        crate::v4_cuda_kernels::can_fused_res_rmsnorm_film::<B>(b, n, d)
    }
    #[cfg(not(feature = "gpu-cuda"))]
    {
        let _ = (b, n, d);
        false
    }
}

/// One Pre-RMSNorm Transformer block: Goal-FiLM + 2D PairBias (with optional Variable-`N` Smolgen)
/// Self-Attention + Goal-FiLM + SwiGLU FFN.
#[derive(Module, Debug)]
pub struct V4TransformerBlock<B: Backend> {
    pub norm1: V4RmsNorm<B>,
    pub qkv: Linear<B>,
    pub o_proj: Linear<B>,
    pub norm2: V4RmsNorm<B>,
    pub gate_up: Linear<B>,
    pub down: Linear<B>,
    /// Optional zero-initialized Smolgen projection `Linear(d_model -> 2 * n_heads)` on `h_0`.
    pub smolgen_proj: Option<Linear<B>>,
    /// When `true`, enables dynamic-dtype BF16 AMP on accelerated FP32 backends (auto-disabled
    /// when `qat == true` or BF16 MMA is unavailable). Defaults to `false`.
    #[module(skip)]
    pub amp_bf16: bool,
    #[module(skip)]
    amp_bf16_supported: bool,
}

impl<B: Backend> V4TransformerBlock<B> {
    pub fn new(
        d_model: usize,
        d_ff: usize,
        n_heads: usize,
        has_smolgen: bool,
        device: &B::Device,
    ) -> Self {
        let smolgen_proj = if has_smolgen {
            Some(zero_init_linear(d_model, 2 * n_heads, device))
        } else {
            None
        };
        Self {
            norm1: V4RmsNorm::new(d_model, device),
            qkv: init_linear(LinearConfig::new(d_model, 3 * d_model).with_bias(false), device),
            o_proj: init_linear(LinearConfig::new(d_model, d_model).with_bias(false), device),
            norm2: V4RmsNorm::new(d_model, device),
            gate_up: init_linear(LinearConfig::new(d_model, 2 * d_ff).with_bias(false), device),
            down: init_linear(LinearConfig::new(d_ff, d_model).with_bias(false), device),
            smolgen_proj,
            amp_bf16: false,
            amp_bf16_supported: bf16_amp_supported::<B>(device),
        }
    }

    #[inline]
    pub fn with_amp_bf16(mut self, enabled: bool) -> Self {
        self.amp_bf16 = enabled;
        self
    }

    #[inline]
    pub fn set_amp_bf16(&mut self, enabled: bool) {
        self.amp_bf16 = enabled;
    }

    #[inline]
    pub const fn is_amp_bf16(&self) -> bool {
        self.amp_bf16
    }

    #[inline]
    pub const fn amp_bf16_active(&self) -> bool {
        self.amp_bf16 && self.amp_bf16_supported
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        n_heads: usize,
        d_ff: usize,
        pair_bias: Tensor<B, 4>,
        pair_bias_dyn: Option<Tensor<B, 4>>,
        pad_penalty: Tensor<B, 4>,
        film_layer: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 3> {
        self.forward_with_qat(
            x,
            n_heads,
            d_ff,
            pair_bias,
            pair_bias_dyn,
            pad_penalty,
            film_layer,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_qat(
        &self,
        x: Tensor<B, 3>,
        n_heads: usize,
        d_ff: usize,
        pair_bias: Tensor<B, 4>,
        pair_bias_dyn: Option<Tensor<B, 4>>,
        pad_penalty: Tensor<B, 4>,
        film_layer: Option<Tensor<B, 2>>,
        qat: bool,
    ) -> Tensor<B, 3> {
        let [b, _, d] = x.dims();

        // Optional Variable-N Smolgen modulation from pre-layer global summary token h_0 (FP32):
        // bias = (1 + 0.5 * tanh(alpha_h)) * LUT1 + (0.5 * tanh(beta_h)) * LUT2
        let eff_pair_bias = match (&self.smolgen_proj, pair_bias_dyn) {
            (Some(sg), Some(pb_dyn)) => {
                let h0 = x.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
                let ab = sg.forward(h0);
                let alpha = ab
                    .clone()
                    .slice([0..b, 0..n_heads])
                    .reshape([b, n_heads, 1, 1]);
                let beta = ab
                    .slice([0..b, n_heads..2 * n_heads])
                    .reshape([b, n_heads, 1, 1]);
                let g1 = alpha.tanh() * 0.5 + 1.0;
                let g2 = beta.tanh() * 0.5;
                pair_bias * g1 + pb_dyn * g2
            }
            _ => pair_bias,
        };

        self.forward_with_eff_pair_bias_opts(
            x,
            n_heads,
            d_ff,
            eff_pair_bias,
            pad_penalty,
            film_layer,
            qat,
            self.amp_bf16_active() && !qat,
        )
    }

    /// Computes factorized Smolgen `[B, H, N, N]` pair bias from pre-layer `h0: [B, D]`,
    /// untracked `indicator: [B, N*N, pb]`, and per-layer basis weights `w1_l, w2_l: [1, H, pb]`.
    #[cfg(test)]
    pub(crate) fn smolgen_pair_bias_factorized(
        &self,
        h0: Tensor<B, 2>,
        n: usize,
        n_heads: usize,
        indicator: &Tensor<B, 3>,
        w1_l: Tensor<B, 3>,
        w2_l: Tensor<B, 3>,
    ) -> Tensor<B, 4> {
        self.smolgen_pair_bias_factorized_opts(h0, n, n_heads, indicator, w1_l, w2_l, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn smolgen_pair_bias_factorized_opts(
        &self,
        h0: Tensor<B, 2>,
        n: usize,
        n_heads: usize,
        indicator: &Tensor<B, 3>,
        w1_l: Tensor<B, 3>,
        w2_l: Tensor<B, 3>,
        use_bf16_gemm: bool,
    ) -> Tensor<B, 4> {
        let [b, _] = h0.dims();
        let [_, _, pb] = indicator.dims();
        let sg = self
            .smolgen_proj
            .as_ref()
            .expect("smolgen_proj must exist for factorized Smolgen forward");

        // Algebraic identity: g1 * (I @ W1_l) + g2 * (I @ W2_l) == I @ (g1 * W1_l + g2 * W2_l).
        // smolgen_proj & gate math stay FP32.
        let ab = sg.forward(h0);
        let alpha = ab
            .clone()
            .slice([0..b, 0..n_heads])
            .reshape([b, n_heads, 1]);
        let beta = ab
            .slice([0..b, n_heads..2 * n_heads])
            .reshape([b, n_heads, 1]);
        let g1 = alpha.tanh() * 0.5 + 1.0;
        let g2 = beta.tanh() * 0.5;
        let w_eff = w1_l * g1 + w2_l * g2; // [b, n_heads, pb]

        if n == 1 {
            // Avoid singleton-row (M=1 / backward K=1) 3D matmul in Burn 0.21 / CubeCL.
            let ind = if indicator.dtype() != w_eff.dtype() {
                indicator.clone().cast(dtype_to_float_dtype(w_eff.dtype()))
            } else {
                indicator.clone()
            };
            (w_eff * ind)
                .sum_dim(2)
                .reshape([b, n_heads, 1, 1])
        } else if n_heads == 1 {
            // Avoid singleton-col (N=1) 3D matmul.
            let ind = if indicator.dtype() != w_eff.dtype() {
                indicator.clone().cast(dtype_to_float_dtype(w_eff.dtype()))
            } else {
                indicator.clone()
            };
            (ind * w_eff)
                .sum_dim(2)
                .reshape([b, 1, n, n])
        } else if pb == 1 {
            let ind = if indicator.dtype() != w_eff.dtype() {
                indicator.clone().cast(dtype_to_float_dtype(w_eff.dtype()))
            } else {
                indicator.clone()
            };
            (w_eff * ind.swap_dims(1, 2)).reshape([b, n_heads, n, n])
        } else if use_bf16_gemm {
            // Right-pad H to a multiple of 16 to avoid Burn 0.21 cubek-matmul unpadded N-dim
            // corruption on fallback shapes (N>64 or disabled W28 with H=6).
            let device = w_eff.device();
            let ind_bf = if indicator.dtype() == DType::BF16 {
                indicator.clone()
            } else {
                indicator.clone().cast(FloatDType::BF16)
            };
            let w_t = w_eff.swap_dims(1, 2);
            let pad_h = n_heads.div_ceil(16) * 16;
            let w_bf = if pad_h > n_heads {
                let zeros =
                    Tensor::<B, 3>::zeros([b, pb, pad_h - n_heads], (&device, w_t.dtype()));
                Tensor::cat(vec![w_t, zeros], 2).cast(FloatDType::BF16)
            } else {
                w_t.cast(FloatDType::BF16)
            };
            let mut out = ind_bf.matmul(w_bf);
            if pad_h > n_heads {
                out = out.slice([0..b, 0..(n * n), 0..n_heads]);
            }
            out.cast(FloatDType::F32)
                .swap_dims(1, 2)
                .reshape([b, n_heads, n, n])
        } else {
            // Right-pad H to a multiple of 16 to avoid Burn 0.21 cubek-matmul unpadded N-dim
            // corruption (3.24e-1 err at H=6 on N=32/N>64 fallback; N<=64 CUDA uses W28 kernel).
            let device = w_eff.device();
            let ind = if indicator.dtype() != w_eff.dtype() {
                indicator.clone().cast(dtype_to_float_dtype(w_eff.dtype()))
            } else {
                indicator.clone()
            };
            let w_t = w_eff.swap_dims(1, 2);
            let pad_h = n_heads.div_ceil(16) * 16;
            let mut out = if pad_h > n_heads {
                let zeros =
                    Tensor::<B, 3>::zeros([b, pb, pad_h - n_heads], (&device, w_t.dtype()));
                ind.matmul(Tensor::cat(vec![w_t, zeros], 2))
            } else {
                ind.matmul(w_t)
            };
            if pad_h > n_heads {
                out = out.slice([0..b, 0..(n * n), 0..n_heads]);
            }
            out.swap_dims(1, 2).reshape([b, n_heads, n, n])
        }
    }

    /// Factorized Smolgen forward: blends basis weights in bucket space (`[B, H, pb]`) before one
    /// batched GEMM `[B, N*N, pb] @ [B, pb, H]`, avoiding `[L, B, H, N, N]` materialization,
    /// 5D non-aligned slicing, and `N*N` gate backward reductions.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn forward_smolgen_factorized_with_qat(
        &self,
        x: Tensor<B, 3>,
        n_heads: usize,
        d_ff: usize,
        indicator: &Tensor<B, 3>,
        w1_l: Tensor<B, 3>,
        w2_l: Tensor<B, 3>,
        pad_penalty: Tensor<B, 4>,
        film_layer: Option<Tensor<B, 2>>,
        qat: bool,
        use_bf16: bool,
    ) -> Tensor<B, 3> {
        let [b, n, d] = x.dims();
        let h0 = x.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
        let eff_pair_bias = self.smolgen_pair_bias_factorized_opts(
            h0,
            n,
            n_heads,
            indicator,
            w1_l,
            w2_l,
            use_bf16 && !qat,
        );

        self.forward_with_eff_pair_bias_opts(
            x,
            n_heads,
            d_ff,
            eff_pair_bias,
            pad_penalty,
            film_layer,
            qat,
            use_bf16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_eff_pair_bias_opts(
        &self,
        x: Tensor<B, 3>,
        n_heads: usize,
        d_ff: usize,
        eff_pair_bias: Tensor<B, 4>,
        pad_penalty: Tensor<B, 4>,
        film_layer: Option<Tensor<B, 2>>,
        qat: bool,
        use_bf16: bool,
    ) -> Tensor<B, 3> {
        let use_bf16 = use_bf16 && !qat;
        let [b, _, d] = x.dims();
        let (film_attn, film_ffn) = match film_layer {
            Some(fl) => (
                Some(fl.clone().slice([0..b, 0..2 * d])),
                Some(fl.slice([0..b, 2 * d..4 * d])),
            ),
            None => (None, None),
        };
        let h1 = apply_rmsnorm_film(&self.norm1, x.clone(), film_attn, use_bf16);
        let (x_mid, ffn) = self.forward_after_norm1_eff_pair_bias(
            x,
            h1,
            n_heads,
            d_ff,
            eff_pair_bias,
            pad_penalty,
            film_ffn,
            qat,
            use_bf16,
            false,
        );
        x_mid + ffn
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_after_norm1_eff_pair_bias(
        &self,
        x: Tensor<B, 3>,
        h: Tensor<B, 3>,
        n_heads: usize,
        d_ff: usize,
        eff_pair_bias: Tensor<B, 4>,
        pad_penalty: Tensor<B, 4>,
        film_ffn: Option<Tensor<B, 2>>,
        qat: bool,
        use_bf16: bool,
        ffn_out_bf16: bool,
    ) -> (Tensor<B, 3>, Tensor<B, 3>) {
        let use_bf16 = use_bf16 && !qat;
        let [b, n, d] = x.dims();
        let head_dim = d / n_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let keep_res_bf16 = can_fuse_res_out_bf16::<B>(b, n, d, use_bf16);

        let [q_raw, k_raw, v_raw] =
            linear_split_3d_impl::<B, 3>(&self.qkv, h, qat, use_bf16, use_bf16, d);
        let bh = b * n_heads;

        // Explicit attention (never flash_attention — Burn 0.21 drops attn_bias in flash).
        // scores + pair_bias + pad_penalty -> softmax always executes in FP32.
        let ctx = if use_bf16 {
            let q = q_raw
                .reshape([b, n, n_heads, head_dim])
                .swap_dims(1, 2)
                .reshape([bh, n, head_dim]);
            let k_t = k_raw
                .reshape([b, n, n_heads, head_dim])
                .swap_dims(1, 2)
                .reshape([bh, n, head_dim])
                .swap_dims(1, 2);
            let v = v_raw
                .reshape([b, n, n_heads, head_dim])
                .swap_dims(1, 2)
                .reshape([bh, n, head_dim]);
            let qk_f32 = q.matmul(k_t).cast(FloatDType::F32);
            #[cfg(feature = "gpu-cuda")]
            let attn_f32 = match crate::v4_cuda_kernels::try_fused_scale_bias_mask_softmax(
                qk_f32,
                eff_pair_bias.reshape([bh, n, n]),
                pad_penalty.reshape([b, n]),
                scale,
                n_heads * n,
            ) {
                Ok(p) => p,
                Err((qk, pb, pad)) => {
                    let scores = qk.reshape([b, n_heads, n, n]) * scale
                        + pb.reshape([b, n_heads, n, n])
                        + pad.reshape([b, 1, 1, n]);
                    softmax(scores, 3).reshape([bh, n, n])
                }
            };
            #[cfg(not(feature = "gpu-cuda"))]
            let attn_f32 = {
                let scores = qk_f32.reshape([b, n_heads, n, n]) * scale + eff_pair_bias + pad_penalty;
                softmax(scores, 3).reshape([bh, n, n])
            };
            attn_f32
                .cast(FloatDType::BF16)
                .matmul(v)
                .reshape([b, n_heads, n, head_dim])
                .swap_dims(1, 2)
                .reshape([b, n, d])
        } else {
            #[cfg(feature = "gpu-cuda")]
            let flash_res = if q_raw.dtype() == DType::F32 {
                crate::v4_cuda_kernels::try_fused_flash_pair_attn_bnhd(
                    q_raw,
                    k_raw,
                    v_raw,
                    Some(eff_pair_bias.reshape([bh, n, n])),
                    pad_penalty.reshape([b, n]),
                    scale,
                    n_heads,
                )
            } else {
                Err((
                    q_raw,
                    k_raw,
                    v_raw,
                    Some(eff_pair_bias.reshape([bh, n, n])),
                    pad_penalty.reshape([b, n]),
                ))
            };
            #[cfg(feature = "gpu-cuda")]
            let ctx = match flash_res {
                Ok(out) => out,
                Err((q_raw, k_raw, v_raw, pb_opt, pad_2d)) => {
                    let q = q_raw
                        .reshape([b, n, n_heads, head_dim])
                        .swap_dims(1, 2)
                        .reshape([bh, n, head_dim]);
                    let k_t = k_raw
                        .reshape([b, n, n_heads, head_dim])
                        .swap_dims(1, 2)
                        .reshape([bh, n, head_dim])
                        .swap_dims(1, 2);
                    let v = v_raw
                        .reshape([b, n, n_heads, head_dim])
                        .swap_dims(1, 2)
                        .reshape([bh, n, head_dim]);
                    let qk = q.matmul(k_t);
                    let pb = pb_opt.unwrap();
                    let attn = if qk.dtype() == DType::F32 {
                        match crate::v4_cuda_kernels::try_fused_scale_bias_mask_softmax(
                            qk,
                            pb,
                            pad_2d,
                            scale,
                            n_heads * n,
                        ) {
                            Ok(p) => p,
                            Err((qk, pb, pad)) => {
                                let scores = qk.reshape([b, n_heads, n, n]) * scale
                                    + pb.reshape([b, n_heads, n, n])
                                    + pad.reshape([b, 1, 1, n]);
                                softmax_f32(scores, 3).reshape([bh, n, n])
                            }
                        }
                    } else {
                        let scores = qk.reshape([b, n_heads, n, n]) * scale
                            + pb.reshape([b, n_heads, n, n])
                            + pad_2d.reshape([b, 1, 1, n]);
                        softmax_f32(scores, 3).reshape([bh, n, n])
                    };
                    attn.matmul(v)
                        .reshape([b, n_heads, n, head_dim])
                        .swap_dims(1, 2)
                        .reshape([b, n, d])
                }
            };
            #[cfg(not(feature = "gpu-cuda"))]
            let ctx = {
                let q = q_raw
                    .reshape([b, n, n_heads, head_dim])
                    .swap_dims(1, 2)
                    .reshape([bh, n, head_dim]);
                let k_t = k_raw
                    .reshape([b, n, n_heads, head_dim])
                    .swap_dims(1, 2)
                    .reshape([bh, n, head_dim])
                    .swap_dims(1, 2);
                let v = v_raw
                    .reshape([b, n, n_heads, head_dim])
                    .swap_dims(1, 2)
                    .reshape([bh, n, head_dim]);
                let qk = q.matmul(k_t);
                let scores = qk.reshape([b, n_heads, n, n]) * scale + eff_pair_bias + pad_penalty;
                let attn = softmax_f32(scores, 3).reshape([bh, n, n]);
                attn.matmul(v)
                    .reshape([b, n_heads, n, head_dim])
                    .swap_dims(1, 2)
                    .reshape([b, n, d])
            };
            ctx
        };
        let o_out = linear_forward_3d_impl(&self.o_proj, ctx, qat, use_bf16, keep_res_bf16);

        // 2. Fused ResidualAdd + Pre-RMSNorm + optional Goal-FiLM (+ Cast->BF16) -> SwiGLU FFN
        let (x_mid, h2) = apply_res_rmsnorm_film(&self.norm2, x, o_out, film_ffn, use_bf16);
        let [gate, up] =
            linear_split_3d_impl::<B, 2>(&self.gate_up, h2, qat, use_bf16, use_bf16, d_ff);
        #[cfg(feature = "gpu-cuda")]
        let swiglu = match crate::v4_cuda_kernels::try_fused_swiglu(gate, up) {
            Ok(out) => out,
            Err((g, u)) => silu(g) * u,
        };
        #[cfg(not(feature = "gpu-cuda"))]
        let swiglu = silu(gate) * up;
        let ffn = linear_forward_3d_impl(
            &self.down,
            swiglu,
            qat,
            use_bf16,
            ffn_out_bf16 && keep_res_bf16,
        );
        (x_mid, ffn)
    }

    /// Wave 28 + Wave 31B zero-materialization block forward: fuses static or Smolgen
    /// `w_eff: [1 or B, H, pb]` + `pair_codes: [B, N, N]` directly inside FlashAttention
    /// (`N <= 64, hd == 32, pb <= 64`) and fuses sub-layer Residual+RMSNorm+FiLM+Cast & BF16 SwiGLU.
    #[cfg(feature = "gpu-cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_after_norm1_fused_pair_bias(
        &self,
        x: Tensor<B, 3>,
        h: Tensor<B, 3>,
        n_heads: usize,
        d_ff: usize,
        pair_codes: &Tensor<B, 3, Int>,
        w_eff: Tensor<B, 3>,
        is_tactical: bool,
        pad_penalty_2d: &Tensor<B, 2>,
        film_ffn: Option<Tensor<B, 2>>,
        qat: bool,
        use_bf16: bool,
        ffn_out_bf16: bool,
    ) -> (Tensor<B, 3>, Tensor<B, 3>) {
        let use_bf16 = use_bf16 && !qat;
        let [b, n, d] = x.dims();
        let head_dim = d / n_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let keep_res_bf16 = can_fuse_res_out_bf16::<B>(b, n, d, use_bf16);

        let [q_raw, k_raw, v_raw] =
            linear_split_3d_impl::<B, 3>(&self.qkv, h, qat, use_bf16, use_bf16, d);
        let ctx = crate::v4_cuda_kernels::try_fused_flash_pair_bias_attn_bnhd(
            q_raw,
            k_raw,
            v_raw,
            pair_codes.clone(),
            w_eff,
            pad_penalty_2d.clone(),
            scale,
            n_heads,
            is_tactical,
        )
        .expect("forward_after_norm1_fused_pair_bias prevalidated by can_fused_flash_pair_bias");
        let o_out = linear_forward_3d_impl(&self.o_proj, ctx, qat, use_bf16, keep_res_bf16);

        let (x_mid, h2) = apply_res_rmsnorm_film(&self.norm2, x, o_out, film_ffn, use_bf16);
        let [gate, up] =
            linear_split_3d_impl::<B, 2>(&self.gate_up, h2, qat, use_bf16, use_bf16, d_ff);
        let swiglu = match crate::v4_cuda_kernels::try_fused_swiglu(gate, up) {
            Ok(out) => out,
            Err((g, u)) => silu(g) * u,
        };
        let ffn = linear_forward_3d_impl(
            &self.down,
            swiglu,
            qat,
            use_bf16,
            ffn_out_bf16 && keep_res_bf16,
        );
        (x_mid, ffn)
    }

    /// Pre-Wave-17 3D packed-activation reference used by parity tests and before/after benchmarks.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_eff_pair_bias_legacy_3d(
        &self,
        x: Tensor<B, 3>,
        n_heads: usize,
        d_ff: usize,
        eff_pair_bias: Tensor<B, 4>,
        pad_penalty: Tensor<B, 4>,
        film_layer: Option<Tensor<B, 2>>,
        qat: bool,
    ) -> Tensor<B, 3> {
        let [b, n, d] = x.dims();
        let head_dim = d / n_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let mut h = self.norm1.forward(x.clone());
        if let Some(ref fl) = film_layer {
            let fg = fl.clone().slice([0..b, 0..d]).reshape([b, 1, d]);
            let fb = fl.clone().slice([0..b, d..2 * d]).reshape([b, 1, d]);
            h = (fg + 1.0) * h + fb;
        }
        let qkv = linear_forward_3d_legacy(&self.qkv, h, qat);
        let q = qkv
            .clone()
            .slice([0..b, 0..n, 0..d])
            .reshape([b, n, n_heads, head_dim])
            .swap_dims(1, 2);
        let k_t = qkv
            .clone()
            .slice([0..b, 0..n, d..2 * d])
            .reshape([b, n, n_heads, head_dim])
            .swap_dims(1, 2)
            .swap_dims(2, 3);
        let v = qkv
            .slice([0..b, 0..n, 2 * d..3 * d])
            .reshape([b, n, n_heads, head_dim])
            .swap_dims(1, 2);
        let scores = q.matmul(k_t) * scale + eff_pair_bias + pad_penalty;
        let attn = softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, n, d]);
        let x = x + linear_forward_3d_legacy(&self.o_proj, ctx, qat);

        let mut h2 = self.norm2.forward(x.clone());
        if let Some(fl) = film_layer {
            let fg = fl.clone().slice([0..b, 2 * d..3 * d]).reshape([b, 1, d]);
            let fb = fl.slice([0..b, 3 * d..4 * d]).reshape([b, 1, d]);
            h2 = (fg + 1.0) * h2 + fb;
        }
        let gu = linear_forward_3d_legacy(&self.gate_up, h2, qat);
        let gate = gu.clone().slice([0..b, 0..n, 0..d_ff]);
        let up = gu.slice([0..b, 0..n, d_ff..2 * d_ff]);
        let ffn = linear_forward_3d_legacy(&self.down, silu(gate) * up, qat);
        x + ffn
    }
}

/// Value + Multi-Task Head outputs from GlobalSummary token 0.
#[derive(Debug, Clone)]
pub struct V4ValueOutput<B: Backend> {
    /// `[B, hl_bins]` HL-Gauss distributional value logits.
    pub hl_logits: Tensor<B, 2>,
    /// `[B, aux_probs]` raw auxiliary probability logits (pre-sigmoid).
    pub aux_prob_logits: Option<Tensor<B, 2>>,
    /// `[B, aux_scalars]` linear auxiliary scalar predictions.
    pub aux_scalars: Option<Tensor<B, 2>>,
}

/// Action-to-Entity Cross-Attention + Sibling Q-Head outputs.
#[derive(Debug, Clone)]
pub struct V4PolicyQOutput<B: Backend> {
    /// `[B, A]` action policy logits.
    pub policy_logits: Tensor<B, 2>,
    /// `[B, A]` sibling Q-priority predictions from parent trunk.
    pub sibling_q: Tensor<B, 2>,
}

/// Full forward output of `V4Model`.
#[derive(Debug, Clone)]
pub struct V4Output<B: Backend> {
    /// `[B, N, d_model]` final trunk entity representations.
    pub tokens: Tensor<B, 3>,
    pub value: V4ValueOutput<B>,
    pub policy_q: V4PolicyQOutput<B>,
}

/// PPNN v4 Transformer + 2D PairBias + Action Cross-Attention + Sibling Q-Head Burn module.
#[derive(Module, Debug)]
pub struct V4Model<B: Backend> {
    #[module(skip)]
    pub config: V4Config,
    /// When `true`, enables `W8/u7` Quantization-Aware Training (STE) on all linear layers
    /// quantized by `CpuV4VnniNet`. Defaults to `false`.
    #[module(skip)]
    pub qat: bool,
    /// When `true`, enables dynamic-dtype BF16 AMP on accelerated FP32 backends (auto-disabled
    /// when `qat == true` or BF16 MMA is unavailable, e.g. `NdArray`). Defaults to `false`.
    #[module(skip)]
    pub amp_bf16: bool,
    #[module(skip)]
    amp_bf16_supported: bool,

    pub enc_linear: Linear<B>,
    pub film_proj: Option<Linear<B>>,
    /// `[n_layers, n_heads, pair_buckets]` trainable additive factorized pair-bias weights (LUT1).
    pub pair_table: Param<Tensor<B, 3>>,
    /// Optional `[n_layers, n_heads, pair_buckets]` dynamic pair-bias basis for Smolgen (LUT2).
    pub pair_table_dyn: Option<Param<Tensor<B, 3>>>,
    /// Tactical-only constant `[2304, 32]` 0/1 indicator LUT built once in `V4Model::new`.
    /// Plain `Tensor` (not `Param`, not skipped) so Burn handles device moves & `.valid()` cleanly
    /// while staying untracked in Autodiff (zero backward `select_assign`).
    pub(crate) tactical_pair_lut: Option<Tensor<B, 2>>,
    pub layers: Vec<V4TransformerBlock<B>>,
    pub final_norm: V4RmsNorm<B>,

    pub val_fc1: Linear<B>,
    pub val_fc2: Linear<B>,

    pub act_proj: Linear<B>,
    pub actor_proj: Linear<B>,
    pub target_proj: Linear<B>,
    pub pol_k: Linear<B>,
    pub pol_v: Linear<B>,
    pub pol_o: Linear<B>,
    pub pol_fc1: Linear<B>,
    pub pol_fc2: Linear<B>,

    /// Training-only per-entity survival auxiliary head (`d_model -> 3` raw logits for
    /// `[alive_end, hp_frac_end, died_within_2_turns]`). Excluded from `.cbin` & CPU inference.
    pub survival_head: Linear<B>,
}

impl<B: Backend> V4Model<B> {
    pub fn new(config: V4Config, device: &B::Device) -> Self {
        config.validate().expect("valid V4Config");
        let d = config.d_model;
        let d_ff = config.d_ff;
        let d_pol = config.d_pol;

        // Zero-initialized FiLM linear so initial modulation is exact identity: (1 + 0)*x + 0.
        let film_proj = if config.goal_dim > 0 {
            Some(zero_init_linear(config.goal_dim, config.film_out_dim(), device))
        } else {
            None
        };

        let pair_table = Param::from_tensor(Tensor::zeros(
            [config.n_layers, config.n_heads, config.pair_buckets],
            (device, backend_float_dtype::<B>()),
        ));
        let pair_table_dyn = if config.has_smolgen {
            Some(Param::from_tensor(Tensor::zeros(
                [config.n_layers, config.n_heads, config.pair_buckets],
                (device, backend_float_dtype::<B>()),
            )))
        } else {
            None
        };
        let tactical_pair_lut = (config.pair_buckets == PAIR_BUCKETS_TACTICAL)
            .then(|| build_tactical_pair_lut(device));

        let layers = (0..config.n_layers)
            .map(|_| {
                V4TransformerBlock::new(d, d_ff, config.n_heads, config.has_smolgen, device)
            })
            .collect();

        Self {
            config,
            qat: false,
            amp_bf16: false,
            amp_bf16_supported: bf16_amp_supported::<B>(device),
            enc_linear: init_linear(
                LinearConfig::new(config.entity_dim, d).with_bias(false),
                device,
            ),
            film_proj,
            pair_table,
            pair_table_dyn,
            tactical_pair_lut,
            layers,
            final_norm: V4RmsNorm::new(d, device),
            val_fc1: init_linear(LinearConfig::new(d, d), device),
            val_fc2: init_linear(LinearConfig::new(d, config.val_out_dim()), device),
            act_proj: init_linear(LinearConfig::new(config.action_dim, d_pol), device),
            actor_proj: init_linear(LinearConfig::new(d, d_pol).with_bias(false), device),
            target_proj: init_linear(LinearConfig::new(d, d_pol).with_bias(false), device),
            pol_k: init_linear(LinearConfig::new(d, d_pol).with_bias(false), device),
            pol_v: init_linear(LinearConfig::new(d, d_pol).with_bias(false), device),
            pol_o: init_linear(LinearConfig::new(d_pol, d_pol), device),
            pol_fc1: init_linear(LinearConfig::new(d_pol, d_pol), device),
            pol_fc2: init_linear(LinearConfig::new(d_pol, 2), device),
            survival_head: init_linear(LinearConfig::new(d, 3), device),
        }
    }

    /// Enables or disables `W8/u7` Quantization-Aware Training (STE) in builder style.
    #[inline]
    pub fn with_qat(mut self, qat: bool) -> Self {
        self.qat = qat;
        self
    }

    /// Enables or disables `W8/u7` Quantization-Aware Training (STE) in-place.
    #[inline]
    pub fn set_qat(&mut self, qat: bool) {
        self.qat = qat;
    }

    /// Returns whether `W8/u7` QAT STE fake-quantization is currently active.
    #[inline]
    pub const fn is_qat(&self) -> bool {
        self.qat
    }

    /// Enables or disables dynamic-dtype BF16 AMP in builder style (propagates to all blocks).
    #[inline]
    pub fn with_amp_bf16(mut self, enabled: bool) -> Self {
        self.set_amp_bf16(enabled);
        self
    }

    /// Enables or disables dynamic-dtype BF16 AMP in-place (propagates to all blocks).
    #[inline]
    pub fn set_amp_bf16(&mut self, enabled: bool) {
        self.amp_bf16 = enabled;
        for layer in &mut self.layers {
            layer.set_amp_bf16(enabled);
        }
    }

    /// Returns whether `amp_bf16` is requested on this model.
    #[inline]
    pub const fn is_amp_bf16(&self) -> bool {
        self.amp_bf16
    }

    /// Returns whether BF16 AMP casting is actually active (`amp_bf16 && !qat` on an FP32 backend
    /// whose device supports hardware-accelerated BF16 MMA).
    #[inline]
    pub const fn amp_bf16_active(&self) -> bool {
        self.amp_bf16 && !self.qat && self.amp_bf16_supported
    }

    /// Computes `[n_layers, B, n_heads, N, N]` additive 2D pair-bias tensor(s) purely on-device
    /// from dense `pair_codes: [B, N, N]` (`0..2304` for the 32-bucket tactical spec, or
    /// `0..pair_buckets` otherwise). Uses an untracked 0/1 indicator + 3D Split-K broadcast GEMM
    /// (16-aligned columns, zero `select_assign`, avoids single-CTA huge-K backward bottleneck).
    /// For the tactical spec, gathers rows from the constant `[2304, 32]` device LUT in a single
    /// untracked `select`. When `has_smolgen == true`, projects both `pair_table` and
    /// `pair_table_dyn` in one fused 16-aligned GEMM.
    pub(crate) fn gather_pair_biases(
        &self,
        pair_codes: Tensor<B, 3, Int>,
    ) -> (Tensor<B, 5>, Option<Tensor<B, 5>>) {
        self.gather_pair_biases_with_groups(pair_codes, None)
    }

    /// Builds the untracked `[B * N * N, pair_buckets]` 0/1 pair-bucket indicator matrix on-device
    /// from dense `pair_codes: [B, N, N]`, preserving exact clamping and tactical special bit.
    pub(crate) fn build_pair_indicator(&self, pair_codes: Tensor<B, 3, Int>) -> Tensor<B, 2> {
        let [b, n, _] = pair_codes.dims();
        let pb = self.config.pair_buckets;
        let bnn = b * n * n;
        let device = pair_codes.device();
        let flat_codes = pair_codes.reshape([bnn]);

        if pb == PAIR_BUCKETS_TACTICAL {
            let c = flat_codes.clamp(0, (PairBiasSpec::JOINT_COUNT - 1) as i32);
            self.tactical_pair_lut
                .as_ref()
                .expect("tactical_pair_lut must exist for PAIR_BUCKETS_TACTICAL")
                .clone()
                .select(0, c)
        } else {
            let c = flat_codes.clamp(0, (pb - 1) as i32);
            let r_pb = Tensor::<B, 1, Int>::arange(0..pb as i64, &device).reshape([1, pb]);
            ensure_backend_dtype(c.reshape([bnn, 1]).equal(r_pb).float())
        }
    }

    pub(crate) fn gather_pair_biases_with_groups(
        &self,
        pair_codes: Tensor<B, 3, Int>,
        split_g: Option<usize>,
    ) -> (Tensor<B, 5>, Option<Tensor<B, 5>>) {
        let [b, n, _] = pair_codes.dims();
        let l = self.config.n_layers;
        let h = self.config.n_heads;
        let pb = self.config.pair_buckets;
        let lh = l * h;
        let bnn = b * n * n;
        let device = pair_codes.device();

        let indicator = self.build_pair_indicator(pair_codes);

        let g = match split_g {
            Some(g) if g >= 2 && bnn.is_multiple_of(g) && bnn / g >= 2 => g,
            Some(_) => 1,
            None => choose_split_k_groups(b, bnn),
        };
        let use_bf16_pb = self.amp_bf16_active();
        let split_k_matmul = |ind: Tensor<B, 2>, w_pad: Tensor<B, 2>, pad_cols: usize| {
            if use_bf16_pb {
                let ind_bf = ind.cast(FloatDType::BF16);
                let w_bf = w_pad.cast(FloatDType::BF16);
                if g >= 2 {
                    ind_bf
                        .reshape([g, bnn / g, pb])
                        .matmul(w_bf.unsqueeze::<3>())
                        .cast(FloatDType::F32)
                        .reshape([bnn, pad_cols])
                } else {
                    ind_bf.matmul(w_bf).cast(FloatDType::F32)
                }
            } else if g >= 2 {
                ind.reshape([g, bnn / g, pb])
                    .matmul(w_pad.unsqueeze::<3>())
                    .reshape([bnn, pad_cols])
            } else {
                ind.matmul(w_pad)
            }
        };

        let pt1_t = self.pair_table.val().reshape([lh, pb]).swap_dims(0, 1);

        if let Some(ref pt_dyn) = self.pair_table_dyn {
            let pt2_t = pt_dyn.val().reshape([lh, pb]).swap_dims(0, 1);
            let cols = 2 * lh;
            let pad_cols = cols.div_ceil(16) * 16;
            let combined = if pad_cols > cols {
                let zeros = Tensor::<B, 2>::zeros(
                    [pb, pad_cols - cols],
                    (&device, backend_float_dtype::<B>()),
                );
                Tensor::cat(vec![pt1_t, pt2_t, zeros], 1)
            } else {
                Tensor::cat(vec![pt1_t, pt2_t], 1)
            };
            let out_both = split_k_matmul(indicator, combined, pad_cols);
            let pb1 = out_both
                .clone()
                .slice([0..bnn, 0..lh])
                .reshape([b, n, n, l, h])
                .permute([3, 0, 4, 1, 2]);
            let pb2 = out_both
                .slice([0..bnn, lh..cols])
                .reshape([b, n, n, l, h])
                .permute([3, 0, 4, 1, 2]);
            (pb1, Some(pb2))
        } else {
            // [B*N*N, pb] @ [pb, pad_lh] -> [B*N*N, lh] -> [B, N, N, L, H] -> [L, B, H, N, N]
            // Right-pad L*H to a multiple of 16 (e.g. 18 -> 32) so Blackwell MMA/TMA tiles stay 16-aligned.
            let pad_lh = lh.div_ceil(16) * 16;
            let out_flat = if pad_lh > lh {
                let zeros = Tensor::<B, 2>::zeros(
                    [pb, pad_lh - lh],
                    (&device, backend_float_dtype::<B>()),
                );
                let pt_padded = Tensor::cat(vec![pt1_t, zeros], 1);
                split_k_matmul(indicator, pt_padded, pad_lh).slice([0..bnn, 0..lh])
            } else {
                split_k_matmul(indicator, pt1_t, lh)
            };
            let pb1 = out_flat
                .reshape([b, n, n, l, h])
                .permute([3, 0, 4, 1, 2]);
            (pb1, None)
        }
    }

    #[inline]
    fn extract_row0(x: &Tensor<B, 3>) -> Tensor<B, 2> {
        #[cfg(feature = "gpu-cuda")]
        if let Ok(h0) = crate::v4_policy_cuda::try_fused_extract_row0(x.clone()) {
            return h0;
        }
        let [b, _, d] = x.dims();
        x.clone().slice([0..b, 0..1, 0..d]).reshape([b, d])
    }

    pub fn forward_trunk(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 3> {
        let entity_mask = ensure_backend_dtype(entity_mask);
        let pad_penalty_2d = (entity_mask.neg() + 1.0) * (-1e9f32);
        self.forward_trunk_with_pad_penalty(entities, pad_penalty_2d, pair_codes, goal)
    }

    fn forward_trunk_with_pad_penalty(
        &self,
        entities: Tensor<B, 3>,
        pad_penalty_2d: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 3> {
        let entities = ensure_backend_dtype(entities);
        let goal = goal.map(ensure_backend_dtype);

        #[cfg(feature = "gpu-cuda")]
        {
            let [b, n, _] = entities.dims();
            let head_dim = self.config.d_model / self.config.n_heads;
            let use_bf16 = self.amp_bf16_active();
            if crate::v4_cuda_kernels::can_fused_flash_pair_bias::<B>(
                b,
                n,
                self.config.n_heads,
                head_dim,
                self.config.pair_buckets,
                use_bf16,
            ) {
                return self.forward_trunk_fused_pair_bias(
                    entities,
                    pad_penalty_2d,
                    pair_codes,
                    goal,
                );
            }
        }

        if let Some(ref pt_dyn) = self.pair_table_dyn {
            return self.forward_trunk_smolgen_factorized(
                entities,
                pad_penalty_2d,
                pair_codes,
                pt_dyn,
                goal,
            );
        }
        let (all_pair_bias, all_pair_bias_dyn) = self.gather_pair_biases(pair_codes);
        self.forward_trunk_with_pair_biases_pad(
            entities,
            pad_penalty_2d,
            all_pair_bias,
            all_pair_bias_dyn,
            goal,
        )
    }

    /// Wave 28 fused in-kernel PairBias trunk (`N <= 64, head_dim == 32, pb <= 64` on CUDA):
    /// skips `build_pair_indicator`, `gather_pair_biases`, and `indicator @ w_eff`, keeping only
    /// `[B, N, N]` `i32` `pair_codes` + per-layer `[1 or B, H, pb]` `w_eff` in SRAM/registers.
    #[cfg(feature = "gpu-cuda")]
    fn forward_trunk_fused_pair_bias(
        &self,
        entities: Tensor<B, 3>,
        pad_penalty_2d: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 3> {
        let [b, _, _] = entities.dims();
        let d = self.config.d_model;
        let n_heads = self.config.n_heads;
        let d_ff = self.config.d_ff;
        let pb = self.config.pair_buckets;
        let is_tactical = pb == PAIR_BUCKETS_TACTICAL;
        let use_bf16 = self.amp_bf16_active();

        let pt1 = self.pair_table.val();
        let pt2 = self.pair_table_dyn.as_ref().map(|p| p.val());

        let mut x = linear_forward_3d(&self.enc_linear, entities, self.qat, use_bf16);

        let all_film = match (&self.film_proj, goal) {
            (Some(fp), Some(g)) => Some(linear_forward_2d(fp, g, self.qat, false)),
            _ => None,
        };

        let mut pending_ffn: Option<Tensor<B, 3>> = None;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let (film_attn, film_ffn) = match &all_film {
                Some(f) => {
                    let start = l_idx * 4 * d;
                    (
                        Some(f.clone().slice([0..b, start..(start + 2 * d)])),
                        Some(f.clone().slice([0..b, (start + 2 * d)..(start + 4 * d)])),
                    )
                }
                None => (None, None),
            };
            let h1 = if let Some(prev_ffn) = pending_ffn.take() {
                let (x_next, h) =
                    apply_res_rmsnorm_film(&layer.norm1, x, prev_ffn, film_attn, use_bf16);
                x = x_next;
                h
            } else {
                apply_rmsnorm_film(&layer.norm1, x.clone(), film_attn, use_bf16)
            };

            let w1_l = pt1.clone().slice([l_idx..(l_idx + 1), 0..n_heads, 0..pb]);
            let w_eff = match (&layer.smolgen_proj, &pt2) {
                (Some(sg), Some(pt2_t)) => {
                    let w2_l = pt2_t.clone().slice([l_idx..(l_idx + 1), 0..n_heads, 0..pb]);
                    let h0 = Self::extract_row0(&x);
                    let ab = sg.forward(h0);
                    let blended = if use_bf16 || ab.dtype() == DType::BF16 {
                        crate::v4_policy_cuda::try_fused_smolgen_blend(ab, w1_l, w2_l)
                    } else {
                        Err((ab, w1_l, w2_l))
                    };
                    match blended {
                        Ok(we) => we,
                        Err((ab, w1_l, w2_l)) => {
                            let alpha = ab
                                .clone()
                                .slice([0..b, 0..n_heads])
                                .reshape([b, n_heads, 1]);
                            let beta = ab
                                .slice([0..b, n_heads..2 * n_heads])
                                .reshape([b, n_heads, 1]);
                            let g1 = alpha.tanh() * 0.5 + 1.0;
                            let g2 = beta.tanh() * 0.5;
                            w1_l * g1 + w2_l * g2
                        }
                    }
                }
                _ => w1_l,
            };
            let (x_mid, ffn_out) = layer.forward_after_norm1_fused_pair_bias(
                x,
                h1,
                n_heads,
                d_ff,
                &pair_codes,
                w_eff,
                is_tactical,
                &pad_penalty_2d,
                film_ffn,
                self.qat,
                use_bf16,
                true,
            );
            x = x_mid;
            pending_ffn = Some(ffn_out);
        }

        match pending_ffn {
            Some(ffn_last) => apply_res_rmsnorm_only(&self.final_norm, x, ffn_last),
            None => self.final_norm.forward(x),
        }
    }

    /// Factorized Smolgen trunk: computes untracked `[B, N*N, pb]` indicator once, then per layer
    /// blends `[1, H, pb]` basis weights with `[B, H, 1]` gates in bucket space before one batched
    /// matmul `[B, N*N, pb] @ [B, pb, H]`.
    fn forward_trunk_smolgen_factorized(
        &self,
        entities: Tensor<B, 3>,
        pad_penalty_2d: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        pair_table_dyn: &Param<Tensor<B, 3>>,
        goal: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 3> {
        let [b, n, _] = entities.dims();
        let d = self.config.d_model;
        let n_heads = self.config.n_heads;
        let d_ff = self.config.d_ff;
        let pb = self.config.pair_buckets;

        let use_bf16 = self.amp_bf16_active();

        let indicator = self
            .build_pair_indicator(pair_codes)
            .reshape([b, n * n, pb]);
        let indicator = if use_bf16 {
            indicator.cast(FloatDType::BF16)
        } else {
            indicator
        };
        let pt1 = self.pair_table.val();
        let pt2 = pair_table_dyn.val();

        let mut x = linear_forward_3d(&self.enc_linear, entities, self.qat, use_bf16);
        let pad_penalty = pad_penalty_2d.reshape([b, 1, 1, n]);

        let all_film = match (&self.film_proj, goal) {
            (Some(fp), Some(g)) => Some(linear_forward_2d(fp, g, self.qat, false)),
            _ => None,
        };

        let mut pending_ffn: Option<Tensor<B, 3>> = None;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let (film_attn, film_ffn) = match &all_film {
                Some(f) => {
                    let start = l_idx * 4 * d;
                    (
                        Some(f.clone().slice([0..b, start..(start + 2 * d)])),
                        Some(f.clone().slice([0..b, (start + 2 * d)..(start + 4 * d)])),
                    )
                }
                None => (None, None),
            };
            let h1 = if let Some(prev_ffn) = pending_ffn.take() {
                let (x_next, h) =
                    apply_res_rmsnorm_film(&layer.norm1, x, prev_ffn, film_attn, use_bf16);
                x = x_next;
                h
            } else {
                apply_rmsnorm_film(&layer.norm1, x.clone(), film_attn, use_bf16)
            };

            let w1_l = pt1.clone().slice([l_idx..(l_idx + 1), 0..n_heads, 0..pb]);
            let w2_l = pt2.clone().slice([l_idx..(l_idx + 1), 0..n_heads, 0..pb]);
            let h0 = Self::extract_row0(&x);
            let eff_pair_bias = layer.smolgen_pair_bias_factorized_opts(
                h0,
                n,
                n_heads,
                &indicator,
                w1_l,
                w2_l,
                use_bf16 && !self.qat,
            );
            let (x_mid, ffn_out) = layer.forward_after_norm1_eff_pair_bias(
                x,
                h1,
                n_heads,
                d_ff,
                eff_pair_bias,
                pad_penalty.clone(),
                film_ffn,
                self.qat,
                use_bf16,
                true,
            );
            x = x_mid;
            pending_ffn = Some(ffn_out);
        }

        match pending_ffn {
            Some(ffn_last) => apply_res_rmsnorm_only(&self.final_norm, x, ffn_last),
            None => self.final_norm.forward(x),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn forward_trunk_with_pair_biases(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        all_pair_bias: Tensor<B, 5>,
        all_pair_bias_dyn: Option<Tensor<B, 5>>,
        goal: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 3> {
        let pad_penalty_2d = (ensure_backend_dtype(entity_mask).neg() + 1.0) * (-1e9f32);
        self.forward_trunk_with_pair_biases_pad(
            entities,
            pad_penalty_2d,
            all_pair_bias,
            all_pair_bias_dyn,
            goal,
        )
    }

    fn forward_trunk_with_pair_biases_pad(
        &self,
        entities: Tensor<B, 3>,
        pad_penalty_2d: Tensor<B, 2>,
        all_pair_bias: Tensor<B, 5>,
        all_pair_bias_dyn: Option<Tensor<B, 5>>,
        goal: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 3> {
        let [b, n, _] = entities.dims();
        let d = self.config.d_model;
        let n_heads = self.config.n_heads;
        let d_ff = self.config.d_ff;
        let use_bf16 = self.amp_bf16_active();

        let mut x = linear_forward_3d(&self.enc_linear, entities, self.qat, use_bf16);
        let pad_penalty = pad_penalty_2d.reshape([b, 1, 1, n]);

        let all_film = match (&self.film_proj, goal) {
            (Some(fp), Some(g)) => Some(linear_forward_2d(fp, g, self.qat, false)),
            _ => None,
        };

        let mut pending_ffn: Option<Tensor<B, 3>> = None;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let (film_attn, film_ffn) = match &all_film {
                Some(f) => {
                    let start = l_idx * 4 * d;
                    (
                        Some(f.clone().slice([0..b, start..(start + 2 * d)])),
                        Some(f.clone().slice([0..b, (start + 2 * d)..(start + 4 * d)])),
                    )
                }
                None => (None, None),
            };
            let h1 = if let Some(prev_ffn) = pending_ffn.take() {
                let (x_next, h) =
                    apply_res_rmsnorm_film(&layer.norm1, x, prev_ffn, film_attn, use_bf16);
                x = x_next;
                h
            } else {
                apply_rmsnorm_film(&layer.norm1, x.clone(), film_attn, use_bf16)
            };

            let pb_l = all_pair_bias
                .clone()
                .slice([l_idx..(l_idx + 1), 0..b, 0..n_heads, 0..n, 0..n])
                .reshape([b, n_heads, n, n]);
            let pb_dyn_l = all_pair_bias_dyn.as_ref().map(|pbd| {
                pbd.clone()
                    .slice([l_idx..(l_idx + 1), 0..b, 0..n_heads, 0..n, 0..n])
                    .reshape([b, n_heads, n, n])
            });
            let eff_pair_bias = match (&layer.smolgen_proj, pb_dyn_l) {
                (Some(sg), Some(pb_dyn)) => {
                    let h0 = Self::extract_row0(&x);
                    let ab = sg.forward(h0);
                    let alpha = ab
                        .clone()
                        .slice([0..b, 0..n_heads])
                        .reshape([b, n_heads, 1, 1]);
                    let beta = ab
                        .slice([0..b, n_heads..2 * n_heads])
                        .reshape([b, n_heads, 1, 1]);
                    let g1 = alpha.tanh() * 0.5 + 1.0;
                    let g2 = beta.tanh() * 0.5;
                    pb_l * g1 + pb_dyn * g2
                }
                _ => pb_l,
            };
            let (x_mid, ffn_out) = layer.forward_after_norm1_eff_pair_bias(
                x,
                h1,
                n_heads,
                d_ff,
                eff_pair_bias,
                pad_penalty.clone(),
                film_ffn,
                self.qat,
                use_bf16,
                true,
            );
            x = x_mid;
            pending_ffn = Some(ffn_out);
        }

        match pending_ffn {
            Some(ffn_last) => apply_res_rmsnorm_only(&self.final_norm, x, ffn_last),
            None => self.final_norm.forward(x),
        }
    }

    /// Training-only per-entity survival auxiliary head (`[B, N, d_model] -> [B, N, 3]` raw logits
    /// for `[alive_end, hp_frac_end, died_within_2_turns]`).
    /// Excluded from `.cbin` checkpoints (0 bytes) and CPU inference (0 ms).
    pub fn forward_survival(&self, tokens: Tensor<B, 3>) -> Tensor<B, 3> {
        linear_forward_3d(&self.survival_head, tokens, false, false)
    }

    /// Evaluates Value + Multi-Task head from GlobalSummary token `H[:, 0, :]`.
    pub fn forward_value(&self, tokens: &Tensor<B, 3>) -> V4ValueOutput<B> {
        let [b, _, _] = tokens.dims();
        let h0 = Self::extract_row0(tokens);
        let h = silu(linear_forward_2d(
            &self.val_fc1,
            h0,
            self.qat,
            self.amp_bf16_active(),
        ));
        let raw = self.val_fc2.forward(h);

        let hl_bins = self.config.hl_bins;
        let aux_p = self.config.aux_probs;
        let aux_s = self.config.aux_scalars;

        let hl_logits = raw.clone().slice([0..b, 0..hl_bins]);
        let aux_prob_logits = if aux_p > 0 {
            Some(raw.clone().slice([0..b, hl_bins..(hl_bins + aux_p)]))
        } else {
            None
        };
        let aux_scalars = if aux_s > 0 {
            Some(raw.slice([0..b, (hl_bins + aux_p)..(hl_bins + aux_p + aux_s)]))
        } else {
            None
        };

        V4ValueOutput {
            hl_logits,
            aux_prob_logits,
            aux_scalars,
        }
    }

    /// Evaluates Action-to-Entity Cross-Attention + Sibling Q-Head.
    /// `actor_idx` and `target_idx` are `[B, A]` integer tensors where `< 0` or `>= N` gathers zero.
    pub fn forward_policy_q(
        &self,
        tokens: &Tensor<B, 3>,
        entity_mask: &Tensor<B, 2>,
        actions: Tensor<B, 3>,
        actor_idx: Tensor<B, 2, Int>,
        target_idx: Tensor<B, 2, Int>,
    ) -> V4PolicyQOutput<B> {
        let entity_mask_b = ensure_backend_dtype(entity_mask.clone());
        let pad_penalty_2d = (entity_mask_b.neg() + 1.0) * (-1e9f32);
        self.forward_policy_q_with_pad_penalty(
            tokens,
            pad_penalty_2d,
            actions,
            actor_idx,
            target_idx,
        )
    }

    fn forward_policy_q_with_pad_penalty(
        &self,
        tokens: &Tensor<B, 3>,
        pad_penalty_2d: Tensor<B, 2>,
        actions: Tensor<B, 3>,
        actor_idx: Tensor<B, 2, Int>,
        target_idx: Tensor<B, 2, Int>,
    ) -> V4PolicyQOutput<B> {
        let [b, n, _] = tokens.dims();
        let [_, a, _] = actions.dims();
        assert_eq!(
            actor_idx.dims(),
            [b, a],
            "forward_policy_q: actor_idx dims {:?} != [B={b}, A={a}]",
            actor_idx.dims()
        );
        assert_eq!(
            target_idx.dims(),
            [b, a],
            "forward_policy_q: target_idx dims {:?} != [B={b}, A={a}]",
            target_idx.dims()
        );
        let d_pol = self.config.d_pol;
        let n_pol_heads = self.config.n_pol_heads;
        let pol_head_dim = self.config.pol_head_dim();
        let device = tokens.device();

        let use_bf16 = self.amp_bf16_active();
        let actions = ensure_backend_dtype(actions);

        let [actor_e, target_e, pol_k_raw, pol_v_raw] = linear_multi_3d_impl(
            [&self.actor_proj, &self.target_proj, &self.pol_k, &self.pol_v],
            tokens.clone(),
            self.qat,
            use_bf16,
            use_bf16,
        );
        let act_e = linear_forward_3d(&self.act_proj, actions, self.qat, use_bf16);

        #[cfg(feature = "gpu-cuda")]
        let q_a = match crate::v4_policy_cuda::try_fused_gather_pair_add(
            act_e, actor_e, target_e, actor_idx, target_idx,
        ) {
            Ok(q) => q,
            Err((act_e, actor_e, target_e, actor_idx, target_idx)) => {
                let n_range = Tensor::<B, 1, Int>::arange(0..n as i64, &device).reshape([1, 1, n]);
                let actor_oh = ensure_backend_dtype(
                    actor_idx.reshape([b, a, 1]).equal(n_range.clone()).float(),
                );
                let target_oh =
                    ensure_backend_dtype(target_idx.reshape([b, a, 1]).equal(n_range).float());
                let (g_actor, g_target) = if use_bf16 {
                    (
                        actor_oh.cast(FloatDType::BF16).matmul(actor_e).cast(FloatDType::F32),
                        target_oh.cast(FloatDType::BF16).matmul(target_e).cast(FloatDType::F32),
                    )
                } else {
                    (actor_oh.matmul(actor_e), target_oh.matmul(target_e))
                };
                act_e + g_actor + g_target
            }
        };
        #[cfg(not(feature = "gpu-cuda"))]
        let q_a = {
            let n_range = Tensor::<B, 1, Int>::arange(0..n as i64, &device).reshape([1, 1, n]);
            let actor_oh = ensure_backend_dtype(
                actor_idx.reshape([b, a, 1]).equal(n_range.clone()).float(),
            );
            let target_oh =
                ensure_backend_dtype(target_idx.reshape([b, a, 1]).equal(n_range).float());
            let (g_actor, g_target) = if use_bf16 {
                (
                    actor_oh.cast(FloatDType::BF16).matmul(actor_e).cast(FloatDType::F32),
                    target_oh.cast(FloatDType::BF16).matmul(target_e).cast(FloatDType::F32),
                )
            } else {
                (actor_oh.matmul(actor_e), target_oh.matmul(target_e))
            };
            act_e + g_actor + g_target
        };

        let scale = 1.0f32 / (pol_head_dim as f32).sqrt();

        #[cfg(feature = "gpu-cuda")]
        let fused_ctx = crate::v4_policy_cuda::try_fused_policy_cross_attn(
            q_a.clone(),
            pol_k_raw,
            pol_v_raw,
            pad_penalty_2d,
            scale,
            n_pol_heads,
        );

        let ctx = {
            #[cfg(feature = "gpu-cuda")]
            let fallback_inputs = match fused_ctx {
                Ok(c) => Some(c),
                Err((_, pol_k_raw, pol_v_raw, pad_penalty_2d)) => {
                    let bh = b * n_pol_heads;
                    let k_t = pol_k_raw
                        .reshape([b, n, n_pol_heads, pol_head_dim])
                        .swap_dims(1, 2)
                        .reshape([bh, n, pol_head_dim])
                        .swap_dims(1, 2);
                    let v = pol_v_raw
                        .reshape([b, n, n_pol_heads, pol_head_dim])
                        .swap_dims(1, 2)
                        .reshape([bh, n, pol_head_dim]);
                    let c = if use_bf16 {
                        let q_h = q_a
                            .clone()
                            .cast(FloatDType::BF16)
                            .reshape([b, a, n_pol_heads, pol_head_dim])
                            .swap_dims(1, 2)
                            .reshape([bh, a, pol_head_dim]);
                        let qk_f32 = q_h.matmul(k_t).cast(FloatDType::F32);
                        let attn_f32 = match crate::v4_cuda_kernels::try_fused_scale_mask_softmax(
                            qk_f32,
                            pad_penalty_2d,
                            scale,
                            n_pol_heads * a,
                        ) {
                            Ok(p) => p,
                            Err((qk, pad)) => {
                                let scores = qk.reshape([b, n_pol_heads, a, n]) * scale
                                    + pad.reshape([b, 1, 1, n]);
                                softmax(scores, 3).reshape([bh, a, n])
                            }
                        };
                        attn_f32
                            .cast(FloatDType::BF16)
                            .matmul(v)
                            .reshape([b, n_pol_heads, a, pol_head_dim])
                            .swap_dims(1, 2)
                            .reshape([b, a, d_pol])
                    } else {
                        let q_h = q_a
                            .clone()
                            .reshape([b, a, n_pol_heads, pol_head_dim])
                            .swap_dims(1, 2)
                            .reshape([bh, a, pol_head_dim]);
                        let qk = q_h.matmul(k_t);
                        let attn = if qk.dtype() == DType::F32 {
                            match crate::v4_cuda_kernels::try_fused_scale_mask_softmax(
                                qk,
                                pad_penalty_2d,
                                scale,
                                n_pol_heads * a,
                            ) {
                                Ok(p) => p,
                                Err((qk, pad)) => {
                                    let scores = qk.reshape([b, n_pol_heads, a, n]) * scale
                                        + pad.reshape([b, 1, 1, n]);
                                    softmax_f32(scores, 3).reshape([bh, a, n])
                                }
                            }
                        } else {
                            let scores = qk.reshape([b, n_pol_heads, a, n]) * scale
                                + pad_penalty_2d.reshape([b, 1, 1, n]);
                            softmax_f32(scores, 3).reshape([bh, a, n])
                        };
                        attn.matmul(v)
                            .reshape([b, n_pol_heads, a, pol_head_dim])
                            .swap_dims(1, 2)
                            .reshape([b, a, d_pol])
                    };
                    Some(c)
                }
            };
            #[cfg(feature = "gpu-cuda")]
            {
                fallback_inputs.unwrap()
            }
            #[cfg(not(feature = "gpu-cuda"))]
            {
                let bh = b * n_pol_heads;
                let k_t = pol_k_raw
                    .reshape([b, n, n_pol_heads, pol_head_dim])
                    .swap_dims(1, 2)
                    .reshape([bh, n, pol_head_dim])
                    .swap_dims(1, 2);
                let v = pol_v_raw
                    .reshape([b, n, n_pol_heads, pol_head_dim])
                    .swap_dims(1, 2)
                    .reshape([bh, n, pol_head_dim]);
                if use_bf16 {
                    let q_h = q_a
                        .clone()
                        .cast(FloatDType::BF16)
                        .reshape([b, a, n_pol_heads, pol_head_dim])
                        .swap_dims(1, 2)
                        .reshape([bh, a, pol_head_dim]);
                    let qk_f32 = q_h.matmul(k_t).cast(FloatDType::F32);
                    let scores = qk_f32.reshape([b, n_pol_heads, a, n]) * scale
                        + pad_penalty_2d.reshape([b, 1, 1, n]);
                    let attn_f32 = softmax(scores, 3).reshape([bh, a, n]);
                    attn_f32
                        .cast(FloatDType::BF16)
                        .matmul(v)
                        .reshape([b, n_pol_heads, a, pol_head_dim])
                        .swap_dims(1, 2)
                        .reshape([b, a, d_pol])
                } else {
                    let q_h = q_a
                        .clone()
                        .reshape([b, a, n_pol_heads, pol_head_dim])
                        .swap_dims(1, 2)
                        .reshape([bh, a, pol_head_dim]);
                    let qk = q_h.matmul(k_t);
                    let scores = qk.reshape([b, n_pol_heads, a, n]) * scale
                        + pad_penalty_2d.reshape([b, 1, 1, n]);
                    let attn = softmax_f32(scores, 3).reshape([bh, a, n]);
                    attn.matmul(v)
                        .reshape([b, n_pol_heads, a, pol_head_dim])
                        .swap_dims(1, 2)
                        .reshape([b, a, d_pol])
                }
            }
        };

        let res = q_a + linear_forward_3d(&self.pol_o, ctx, self.qat, use_bf16);
        let h = silu(linear_forward_3d(&self.pol_fc1, res, self.qat, use_bf16));
        let out = linear_forward_3d(&self.pol_fc2, h, false, false);

        let policy_logits = out.clone().slice([0..b, 0..a, 0..1]).reshape([b, a]);
        let sibling_q = out.slice([0..b, 0..a, 1..2]).reshape([b, a]);

        V4PolicyQOutput {
            policy_logits,
            sibling_q,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
        actions: Tensor<B, 3>,
        actor_idx: Tensor<B, 2, Int>,
        target_idx: Tensor<B, 2, Int>,
    ) -> V4Output<B> {
        let entity_mask_b = ensure_backend_dtype(entity_mask);
        let pad_penalty_2d = (entity_mask_b.neg() + 1.0) * (-1e9f32);
        let tokens = self.forward_trunk_with_pad_penalty(
            entities,
            pad_penalty_2d.clone(),
            pair_codes,
            goal,
        );
        let value = self.forward_value(&tokens);
        let policy_q = self.forward_policy_q_with_pad_penalty(
            &tokens,
            pad_penalty_2d,
            actions,
            actor_idx,
            target_idx,
        );
        V4Output {
            tokens,
            value,
            policy_q,
        }
    }

    /// Pre-Wave-17 3D packed-activation reference forward (keeps Wave 15B factorized Smolgen
    /// so Wave 17 parity & benchmarks isolate the exact Wave 17 changes).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_legacy_3d_ref(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
        actions: Tensor<B, 3>,
        actor_idx: Tensor<B, 2, Int>,
        target_idx: Tensor<B, 2, Int>,
    ) -> V4Output<B> {
        let [b, n, _] = entities.dims();
        let d = self.config.d_model;
        let n_heads = self.config.n_heads;
        let d_ff = self.config.d_ff;
        let pb = self.config.pair_buckets;

        let mut x = linear_forward_3d_legacy(&self.enc_linear, entities, self.qat);
        let pad_penalty = ((entity_mask.clone().neg() + 1.0) * (-1e9f32)).reshape([b, 1, 1, n]);
        let all_film = match (&self.film_proj, goal) {
            (Some(fp), Some(g)) => Some(linear_forward_2d(fp, g, self.qat, false)),
            _ => None,
        };

        if let Some(ref pt_dyn) = self.pair_table_dyn {
            let indicator = self.build_pair_indicator(pair_codes).reshape([b, n * n, pb]);
            let pt1 = self.pair_table.val();
            let pt2 = pt_dyn.val();
            for (l_idx, layer) in self.layers.iter().enumerate() {
                let w1_l = pt1.clone().slice([l_idx..(l_idx + 1), 0..n_heads, 0..pb]);
                let w2_l = pt2.clone().slice([l_idx..(l_idx + 1), 0..n_heads, 0..pb]);
                let h0 = x.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
                let eff_pb =
                    layer.smolgen_pair_bias_factorized(h0, n, n_heads, &indicator, w1_l, w2_l);
                let film_l = all_film.as_ref().map(|f| {
                    let start = l_idx * 4 * d;
                    f.clone().slice([0..b, start..(start + 4 * d)])
                });
                x = layer.forward_with_eff_pair_bias_legacy_3d(
                    x,
                    n_heads,
                    d_ff,
                    eff_pb,
                    pad_penalty.clone(),
                    film_l,
                    self.qat,
                );
            }
        } else {
            let (all_pb, _) = self.gather_pair_biases(pair_codes);
            for (l_idx, layer) in self.layers.iter().enumerate() {
                let pb_l = all_pb
                    .clone()
                    .slice([l_idx..(l_idx + 1), 0..b, 0..n_heads, 0..n, 0..n])
                    .reshape([b, n_heads, n, n]);
                let film_l = all_film.as_ref().map(|f| {
                    let start = l_idx * 4 * d;
                    f.clone().slice([0..b, start..(start + 4 * d)])
                });
                x = layer.forward_with_eff_pair_bias_legacy_3d(
                    x,
                    n_heads,
                    d_ff,
                    pb_l,
                    pad_penalty.clone(),
                    film_l,
                    self.qat,
                );
            }
        }
        let tokens = self.final_norm.forward(x);
        let value = self.forward_value(&tokens);

        let [_, a, _] = actions.dims();
        let d_pol = self.config.d_pol;
        let n_pol_heads = self.config.n_pol_heads;
        let pol_head_dim = self.config.pol_head_dim();
        let device = tokens.device();
        let n_range = Tensor::<B, 1, Int>::arange(0..n as i64, &device).reshape([1, 1, n]);
        let actor_oh = actor_idx.reshape([b, a, 1]).equal(n_range.clone()).float();
        let target_oh = target_idx.reshape([b, a, 1]).equal(n_range).float();

        let g_actor =
            actor_oh.matmul(linear_forward_3d_legacy(&self.actor_proj, tokens.clone(), self.qat));
        let g_target =
            target_oh.matmul(linear_forward_3d_legacy(&self.target_proj, tokens.clone(), self.qat));
        let q_a = linear_forward_3d_legacy(&self.act_proj, actions, self.qat) + g_actor + g_target;

        let k_t = linear_forward_3d_legacy(&self.pol_k, tokens.clone(), self.qat)
            .reshape([b, n, n_pol_heads, pol_head_dim])
            .swap_dims(1, 2)
            .swap_dims(2, 3);
        let v = linear_forward_3d_legacy(&self.pol_v, tokens.clone(), self.qat)
            .reshape([b, n, n_pol_heads, pol_head_dim])
            .swap_dims(1, 2);
        let q_h = q_a
            .clone()
            .reshape([b, a, n_pol_heads, pol_head_dim])
            .swap_dims(1, 2);
        let scale = 1.0f32 / (pol_head_dim as f32).sqrt();
        let scores = q_h.matmul(k_t) * scale + pad_penalty;
        let attn = softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, a, d_pol]);

        let res = q_a + linear_forward_3d_legacy(&self.pol_o, ctx, self.qat);
        let h = silu(linear_forward_3d_legacy(&self.pol_fc1, res, self.qat));
        let out = self.pol_fc2.forward(h);

        let policy_logits = out.clone().slice([0..b, 0..a, 0..1]).reshape([b, a]);
        let sibling_q = out.slice([0..b, 0..a, 1..2]).reshape([b, a]);
        V4Output {
            tokens,
            value,
            policy_q: V4PolicyQOutput {
                policy_logits,
                sibling_q,
            },
        }
    }

    /// Extracts all weights in canonical `V4WeightLayout` order matching `CpuV4Net`.
    pub fn flatten_weights(&self) -> Vec<f32> {
        let expected = self.config.param_count();
        let mut out = Vec::with_capacity(expected);
        self.flatten_weights_into(&mut out);
        out
    }

    /// Appends canonical weights into a reusable buffer (clears `out` first) using a single
    /// batched `Transaction` to avoid per-parameter host-sync stalls on GPU backends.
    pub fn flatten_weights_into(&self, out: &mut Vec<f32>) {
        let expected = self.config.param_count();
        out.clear();
        if out.capacity() < expected {
            out.reserve(expected - out.len());
        }
        let mut tx = Transaction::<B>::default().register(self.enc_linear.weight.val());
        if let Some(ref fp) = self.film_proj {
            tx = register_linear(tx, fp);
        }
        tx = tx.register(self.pair_table.val());
        for layer in &self.layers {
            tx = tx
                .register(layer.norm1.gamma.val())
                .register(layer.qkv.weight.val())
                .register(layer.o_proj.weight.val())
                .register(layer.norm2.gamma.val())
                .register(layer.gate_up.weight.val())
                .register(layer.down.weight.val());
        }
        tx = tx.register(self.final_norm.gamma.val());
        tx = register_linear(tx, &self.val_fc1);
        tx = register_linear(tx, &self.val_fc2);
        tx = register_linear(tx, &self.act_proj);
        tx = tx
            .register(self.actor_proj.weight.val())
            .register(self.target_proj.weight.val())
            .register(self.pol_k.weight.val())
            .register(self.pol_v.weight.val());
        tx = register_linear(tx, &self.pol_o);
        tx = register_linear(tx, &self.pol_fc1);
        tx = register_linear(tx, &self.pol_fc2);
        if self.config.has_smolgen {
            tx = tx.register(self.pair_table_dyn.as_ref().expect("pair_table_dyn").val());
            for layer in &self.layers {
                tx = register_linear(tx, layer.smolgen_proj.as_ref().expect("smolgen_proj"));
            }
        }
        for data in tx.execute() {
            let f32_data = data.convert::<f32>();
            out.extend_from_slice(f32_data.as_slice::<f32>().expect("f32"));
        }
        assert_eq!(out.len(), expected, "v4 flattened parameter count mismatch");
    }

    pub fn load_weights_from_flat(&self, flat: &[f32], device: &B::Device) -> Result<Self, String> {
        let expected = self.config.param_count();
        let base_expected = self.config.with_smolgen(false).param_count();
        let load_smolgen = if flat.len() == expected {
            self.config.has_smolgen
        } else if self.config.has_smolgen && flat.len() == base_expected {
            // Backward-compatible warm-start: load legacy v4 weights and zero-init Smolgen.
            false
        } else {
            return Err(format!("expected {expected} weights, got {}", flat.len()));
        };

        let mut cursor = 0usize;
        let enc_linear = load_linear_nobias(&self.enc_linear, flat, &mut cursor, device);
        let film_proj = self
            .film_proj
            .as_ref()
            .map(|fp| load_linear(fp, flat, &mut cursor, device));
        let pair_table = load_param(&self.pair_table, flat, &mut cursor, device);
        let amp_supported = bf16_amp_supported::<B>(device);
        let mut layers: Vec<V4TransformerBlock<B>> = self
            .layers
            .iter()
            .map(|l| V4TransformerBlock {
                norm1: load_rmsnorm(&l.norm1, flat, &mut cursor, device),
                qkv: load_linear_nobias(&l.qkv, flat, &mut cursor, device),
                o_proj: load_linear_nobias(&l.o_proj, flat, &mut cursor, device),
                norm2: load_rmsnorm(&l.norm2, flat, &mut cursor, device),
                gate_up: load_linear_nobias(&l.gate_up, flat, &mut cursor, device),
                down: load_linear_nobias(&l.down, flat, &mut cursor, device),
                smolgen_proj: l.smolgen_proj.as_ref().map(|sg| {
                    zero_init_linear_preserve_id(sg, device)
                }),
                amp_bf16: l.amp_bf16,
                amp_bf16_supported: amp_supported,
            })
            .collect();
        let final_norm = load_rmsnorm(&self.final_norm, flat, &mut cursor, device);
        let val_fc1 = load_linear(&self.val_fc1, flat, &mut cursor, device);
        let val_fc2 = load_linear(&self.val_fc2, flat, &mut cursor, device);
        let act_proj = load_linear(&self.act_proj, flat, &mut cursor, device);
        let actor_proj = load_linear_nobias(&self.actor_proj, flat, &mut cursor, device);
        let target_proj = load_linear_nobias(&self.target_proj, flat, &mut cursor, device);
        let pol_k = load_linear_nobias(&self.pol_k, flat, &mut cursor, device);
        let pol_v = load_linear_nobias(&self.pol_v, flat, &mut cursor, device);
        let pol_o = load_linear(&self.pol_o, flat, &mut cursor, device);
        let pol_fc1 = load_linear(&self.pol_fc1, flat, &mut cursor, device);
        let pol_fc2 = load_linear(&self.pol_fc2, flat, &mut cursor, device);

        let pair_table_dyn = if let Some(ref ptd) = self.pair_table_dyn {
            if load_smolgen {
                Some(load_param(ptd, flat, &mut cursor, device))
            } else {
                let old = ptd.val();
                let req = old.is_require_grad();
                Some(Param::initialized(
                    ptd.id,
                    Tensor::zeros(old.dims(), (device, backend_float_dtype::<B>()))
                        .set_require_grad(req),
                ))
            }
        } else {
            None
        };

        if load_smolgen {
            for (dst_l, src_l) in layers.iter_mut().zip(self.layers.iter()) {
                let sg = src_l.smolgen_proj.as_ref().expect("smolgen_proj");
                dst_l.smolgen_proj = Some(load_linear(sg, flat, &mut cursor, device));
            }
        }

        if cursor != flat.len() {
            return Err(format!(
                "v4 loader consumed {cursor} floats, expected {}",
                flat.len()
            ));
        }

        Ok(Self {
            config: self.config,
            qat: self.qat,
            amp_bf16: self.amp_bf16,
            amp_bf16_supported: amp_supported,
            enc_linear,
            film_proj,
            pair_table,
            pair_table_dyn,
            tactical_pair_lut: self
                .tactical_pair_lut
                .as_ref()
                .map(|lut| lut.clone().to_device(device)),
            layers,
            final_norm,
            val_fc1,
            val_fc2,
            act_proj,
            actor_proj,
            target_proj,
            pol_k,
            pol_v,
            pol_o,
            pol_fc1,
            pol_fc2,
            survival_head: self.survival_head.clone(),
        })
    }

    /// Builds a fresh `V4Model<B2>` on `dst_device` and transfers canonical weights via a single
    /// batched `Transaction` export (e.g. exporting an FP32 training model to pure `Cuda<bf16, i32>`
    /// inference for GPU Reanalyse).
    pub fn to_backend_model<B2: Backend>(&self, dst_device: &B2::Device) -> V4Model<B2> {
        let flat = self.flatten_weights();
        V4Model::<B2>::new(self.config, dst_device)
            .load_weights_from_flat(&flat, dst_device)
            .expect("matching v4 config")
    }

    /// Exports this model's weights into a pure `Cuda<bf16, i32>` inference model on `device`.
    #[cfg(feature = "gpu-cuda")]
    pub fn cast_to_bf16_inference(
        &self,
        device: &burn_cuda::CudaDevice,
    ) -> V4Model<burn_cuda::Cuda<burn_core::tensor::bf16, i32>> {
        self.to_backend_model(device)
    }

    /// Exports this Burn `V4Model` directly into a ready-to-run SIMD `CpuV4Net` (baking the 2D pair-bias LUT).
    pub fn to_cpu_v4(&self) -> CpuV4Net {
        CpuV4Net::from_weights(self.config, self.flatten_weights()).expect("valid v4 weights")
    }

    /// Exports this Burn `V4Model` directly into a single-copy `W8/u7` `CpuV4VnniNet`.
    pub fn to_cpu_v4_vnni(&self) -> CpuV4VnniNet {
        CpuV4VnniNet::from_weights(self.config, self.flatten_weights()).expect("valid v4 weights")
    }

    /// Exports a compressed `.cbin` v5 (`W8` or `W4Group32`) deployment checkpoint directly from
    /// this model's FP32 weights.
    pub fn save_cbin_v5_compressed(
        &self,
        path: impl AsRef<Path>,
        format: CbinFormat,
    ) -> io::Result<()> {
        save_cbin_v5_compressed(path, &self.config, &self.flatten_weights(), format)
    }

    /// Transfers weights into an existing `CpuV4Net` reusing `scratch_flat` and `dst`'s aligned buffers.
    pub fn copy_weights_into_cpu_v4(&self, dst: &mut CpuV4Net, scratch_flat: &mut Vec<f32>) {
        self.flatten_weights_into(scratch_flat);
        dst.update_weights_inplace(scratch_flat)
            .expect("matching v4 config");
    }

    /// Exports `.cbin` v4 (or v5 when `has_smolgen == true`) checkpoint with full `V4Config`,
    /// exact FP32 weights, and baked pair-bias LUT(s).
    pub fn save_cbin_v4(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let flat = self.flatten_weights();
        let layout = self.config.layout();
        let pt = &flat[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len];
        let mut baked_lut = PairBiasSpec::bake_lut(
            pt,
            self.config.n_layers,
            self.config.n_heads,
            self.config.pair_buckets,
        );
        if let Some(ptd) = layout.pair_table_dyn {
            let lut2 = PairBiasSpec::bake_lut(
                &flat[ptd.off..ptd.off + ptd.len],
                self.config.n_layers,
                self.config.n_heads,
                self.config.pair_buckets,
            );
            baked_lut.extend_from_slice(&lut2);
        }
        save_cbin_v4(path, &self.config, &flat, &baked_lut)
    }

    pub fn load_cbin_v4(
        &self,
        path: impl AsRef<Path>,
        device: &B::Device,
    ) -> Result<Self, String> {
        let (cfg, flat, _lut) =
            load_cbin_v4(path, Some(self.config.schema_hash)).map_err(|e| e.to_string())?;
        let compatible_legacy_v4 =
            self.config.has_smolgen && !cfg.has_smolgen && cfg == self.config.with_smolgen(false);
        if cfg != self.config && !compatible_legacy_v4 {
            return Err(format!(
                "v4 config mismatch: file={cfg:?}, model={:?}",
                self.config
            ));
        }
        self.load_weights_from_flat(&flat, device)
    }
}

/// On-device Polyak EMA shadow model for [`V4Model`] with warmup ramp
/// (`eff_decay = decay.min((1 + step) / (10 + step))`).
///
/// Updates all trunk, `film_proj`, `pair_table`, optional Smolgen (`pair_table_dyn` +
/// `smolgen_proj`), `final_norm`, value/policy/Q heads, and training-only `survival_head`
/// strictly on-device with zero host sync per step.
#[derive(Debug, Clone)]
pub struct V4GpuEma<B: Backend> {
    model: V4Model<B>,
    steps: u64,
}

impl<B: Backend> V4GpuEma<B> {
    pub fn new(initial: V4Model<B>) -> Self {
        Self {
            model: initial,
            steps: 0,
        }
    }

    #[inline]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    #[inline]
    pub fn set_steps(&mut self, steps: u64) {
        self.steps = steps;
    }

    /// Hard-copies `online` weights into the EMA shadow model (keeps `steps`).
    pub fn sync_from(&mut self, online: &V4Model<B>) {
        self.model = online.clone();
    }

    /// Performs one on-device Polyak EMA update from `online` using warmup-clamped `decay`.
    pub fn update(&mut self, online: &V4Model<B>, decay: f32) {
        self.steps = self.steps.saturating_add(1);
        let eff_decay = decay.min((1.0 + self.steps as f32) / (10.0 + self.steps as f32));
        let one_minus = 1.0 - eff_decay;

        ema_linear(&mut self.model.enc_linear, &online.enc_linear, eff_decay, one_minus);
        if let (Some(ef), Some(lf)) = (self.model.film_proj.as_mut(), online.film_proj.as_ref()) {
            ema_linear(ef, lf, eff_decay, one_minus);
        }
        ema_param(&mut self.model.pair_table, &online.pair_table, eff_decay, one_minus);
        if let (Some(epd), Some(lpd)) = (
            self.model.pair_table_dyn.as_mut(),
            online.pair_table_dyn.as_ref(),
        ) {
            ema_param(epd, lpd, eff_decay, one_minus);
        }
        for (el, ll) in self.model.layers.iter_mut().zip(online.layers.iter()) {
            ema_v4_block(el, ll, eff_decay, one_minus);
        }
        ema_rmsnorm(&mut self.model.final_norm, &online.final_norm, eff_decay, one_minus);
        ema_linear(&mut self.model.val_fc1, &online.val_fc1, eff_decay, one_minus);
        ema_linear(&mut self.model.val_fc2, &online.val_fc2, eff_decay, one_minus);
        ema_linear(&mut self.model.act_proj, &online.act_proj, eff_decay, one_minus);
        ema_linear(&mut self.model.actor_proj, &online.actor_proj, eff_decay, one_minus);
        ema_linear(&mut self.model.target_proj, &online.target_proj, eff_decay, one_minus);
        ema_linear(&mut self.model.pol_k, &online.pol_k, eff_decay, one_minus);
        ema_linear(&mut self.model.pol_v, &online.pol_v, eff_decay, one_minus);
        ema_linear(&mut self.model.pol_o, &online.pol_o, eff_decay, one_minus);
        ema_linear(&mut self.model.pol_fc1, &online.pol_fc1, eff_decay, one_minus);
        ema_linear(&mut self.model.pol_fc2, &online.pol_fc2, eff_decay, one_minus);
        ema_linear(
            &mut self.model.survival_head,
            &online.survival_head,
            eff_decay,
            one_minus,
        );
    }

    #[inline]
    pub fn inner(&self) -> &V4Model<B> {
        &self.model
    }

    #[inline]
    pub fn set_qat(&mut self, qat: bool) {
        self.model.set_qat(qat);
    }

    #[inline]
    pub fn set_amp_bf16(&mut self, enabled: bool) {
        self.model.set_amp_bf16(enabled);
    }

    pub fn to_cpu_v4(&self) -> CpuV4Net {
        self.model.to_cpu_v4()
    }

    pub fn to_cpu_v4_vnni(&self) -> CpuV4VnniNet {
        self.model.to_cpu_v4_vnni()
    }

    pub fn save_cbin_v4(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.model.save_cbin_v4(path)
    }

    pub fn save_cbin_v5_compressed(
        &self,
        path: impl AsRef<Path>,
        format: CbinFormat,
    ) -> io::Result<()> {
        self.model.save_cbin_v5_compressed(path, format)
    }
}

#[inline]
fn ema_param<B: Backend, const D: usize>(
    ema: &mut Param<Tensor<B, D>>,
    online: &Param<Tensor<B, D>>,
    decay: f32,
    one_minus: f32,
) {
    // Strip autodiff tracking on both inputs so repeated EMA updates never accumulate a graph.
    let next = ema.val().set_require_grad(false) * decay
        + online.val().set_require_grad(false) * one_minus;
    *ema = Param::initialized(ema.id, next);
}

#[inline]
fn ema_linear<B: Backend>(ema: &mut Linear<B>, online: &Linear<B>, decay: f32, one_minus: f32) {
    ema_param(&mut ema.weight, &online.weight, decay, one_minus);
    if let (Some(eb), Some(lb)) = (ema.bias.as_mut(), online.bias.as_ref()) {
        ema_param(eb, lb, decay, one_minus);
    }
}

#[inline]
fn ema_rmsnorm<B: Backend>(
    ema: &mut V4RmsNorm<B>,
    online: &V4RmsNorm<B>,
    decay: f32,
    one_minus: f32,
) {
    ema_param(&mut ema.gamma, &online.gamma, decay, one_minus);
}

#[inline]
fn ema_v4_block<B: Backend>(
    ema: &mut V4TransformerBlock<B>,
    online: &V4TransformerBlock<B>,
    decay: f32,
    one_minus: f32,
) {
    ema_rmsnorm(&mut ema.norm1, &online.norm1, decay, one_minus);
    ema_linear(&mut ema.qkv, &online.qkv, decay, one_minus);
    ema_linear(&mut ema.o_proj, &online.o_proj, decay, one_minus);
    ema_rmsnorm(&mut ema.norm2, &online.norm2, decay, one_minus);
    ema_linear(&mut ema.gate_up, &online.gate_up, decay, one_minus);
    ema_linear(&mut ema.down, &online.down, decay, one_minus);
    if let (Some(esg), Some(lsg)) = (ema.smolgen_proj.as_mut(), online.smolgen_proj.as_ref()) {
        ema_linear(esg, lsg, decay, one_minus);
    }
}

// --- distillation helpers ---

/// Masked temperature-scaled policy distillation loss `T^2 * KL(softmax(z_t / T) || softmax(z_s / T))`
/// over `[B, A]` student/teacher logits and binary `action_mask` (`1.0` valid, `0.0` padded).
/// Teacher logits are detached; rows with zero valid actions contribute `0.0`.
pub fn masked_t2_kl_loss<B: Backend>(
    student_logits: Tensor<B, 2>,
    teacher_logits: Tensor<B, 2>,
    action_mask: Tensor<B, 2>,
    temperature: f32,
) -> Tensor<B, 1> {
    let t = temperature.max(1e-4);
    let inv_t = 1.0f32 / t;
    let mask = action_mask.set_require_grad(false);
    let pad_penalty = (mask.clone().neg() + 1.0) * (-1e9f32);

    let s_scaled = (student_logits * mask.clone()) * inv_t + pad_penalty.clone();
    let t_scaled = (teacher_logits.set_require_grad(false) * mask.clone()) * inv_t + pad_penalty;

    let raw_log_p_t = log_softmax(t_scaled, 1);
    let p_t = raw_log_p_t.clone().exp() * mask.clone();
    let log_p_t = raw_log_p_t * mask.clone();
    let log_p_s = log_softmax(s_scaled, 1) * mask.clone();

    let kl_row = (p_t * (log_p_t - log_p_s)).sum_dim(1).clamp_min(0.0) * (t * t);
    let row_valid = mask.sum_dim(1).greater_elem(0.0).float();
    (kl_row * row_valid.clone()).sum() / row_valid.sum().clamp_min(1.0)
}

// --- helpers ---

/// Picks the largest safe Split-K group count `g <= 256` dividing `bnn` with `bnn / g >= 2`
/// (never `k_chunk == 1`), or `1` to fall back to 2D `matmul` when splitting is not possible
/// (e.g. `b < 2` or `n == 1`). Capping at `256` matches the measured RTX 5070 Ti optimum for
/// both static (`pad=32`) and Smolgen (`pad=48`) while avoiding the `g=512` Smolgen cliff.
#[inline]
pub(crate) fn choose_split_k_groups(b: usize, bnn: usize) -> usize {
    const MAX_G: usize = 256;
    if b < 2 || bnn / b < 2 || !bnn.is_multiple_of(b) {
        return 1;
    }
    if b <= MAX_G {
        return b;
    }
    let mut g = MAX_G;
    while g >= 2 {
        if b.is_multiple_of(g) && bnn / g >= 2 {
            return g;
        }
        g -= 1;
    }
    1
}

pub(crate) fn build_tactical_pair_lut<B: Backend>(device: &B::Device) -> Tensor<B, 2> {
    let mut data = vec![0.0f32; PairBiasSpec::JOINT_COUNT * PAIR_BUCKETS_TACTICAL];
    for code in 0..PairBiasSpec::JOINT_COUNT {
        let row = &mut data[code * PAIR_BUCKETS_TACTICAL..(code + 1) * PAIR_BUCKETS_TACTICAL];
        let ([b0, b1, b2, b3, b4], b5) = PairBiasSpec::bucket_indices(code as u32);
        row[b0] = 1.0;
        row[b1] = 1.0;
        row[b2] = 1.0;
        row[b3] = 1.0;
        row[b4] = 1.0;
        if let Some(sp) = b5 {
            row[sp] = 1.0;
        }
    }
    Tensor::from_data(
        TensorData::new(data, [PairBiasSpec::JOINT_COUNT, PAIR_BUCKETS_TACTICAL]),
        (device, backend_float_dtype::<B>()),
    )
}

pub(crate) fn zero_init_linear<B: Backend>(d_in: usize, d_out: usize, device: &B::Device) -> Linear<B> {
    let mut lin = LinearConfig::new(d_in, d_out)
        .with_initializer(Initializer::Zeros)
        .init(device);
    let w_old = lin.weight.val();
    lin.weight = Param::initialized(
        lin.weight.id,
        Tensor::zeros(w_old.dims(), (device, backend_float_dtype::<B>()))
            .set_require_grad(w_old.is_require_grad()),
    );
    if let Some(bias) = lin.bias.take() {
        let b_old = bias.val();
        lin.bias = Some(Param::initialized(
            bias.id,
            Tensor::zeros(b_old.dims(), (device, backend_float_dtype::<B>()))
                .set_require_grad(b_old.is_require_grad()),
        ));
    }
    lin
}

fn zero_init_linear_preserve_id<B: Backend>(lin: &Linear<B>, device: &B::Device) -> Linear<B> {
    let mut out = lin.clone();
    let w_old = lin.weight.val();
    out.weight = Param::initialized(
        lin.weight.id,
        Tensor::zeros(w_old.dims(), (device, backend_float_dtype::<B>()))
            .set_require_grad(w_old.is_require_grad()),
    );
    if let Some(ref b) = lin.bias {
        let b_old = b.val();
        out.bias = Some(Param::initialized(
            b.id,
            Tensor::zeros(b_old.dims(), (device, backend_float_dtype::<B>()))
                .set_require_grad(b_old.is_require_grad()),
        ));
    }
    out
}

#[inline]
fn register_linear<B: Backend>(tx: Transaction<B>, lin: &Linear<B>) -> Transaction<B> {
    tx.register(lin.weight.val())
        .register(lin.bias.as_ref().expect("bias").val())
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
    let tensor = Tensor::<B, D>::from_data(
        TensorData::new(slice.to_vec(), dims),
        (device, backend_float_dtype::<B>()),
    )
    .set_require_grad(req_grad);
    Param::initialized(param.id, tensor)
}

fn load_linear_nobias<B: Backend>(
    lin: &Linear<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Linear<B> {
    let mut out = lin.clone();
    out.weight = load_param(&lin.weight, flat, cursor, device);
    out
}

fn load_linear<B: Backend>(
    lin: &Linear<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Linear<B> {
    let mut out = lin.clone();
    out.weight = load_param(&lin.weight, flat, cursor, device);
    let b = lin.bias.as_ref().expect("bias");
    out.bias = Some(load_param(b, flat, cursor, device));
    out
}

fn load_rmsnorm<B: Backend>(
    rn: &V4RmsNorm<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> V4RmsNorm<B> {
    let mut out = rn.clone();
    out.gamma = load_param(&rn.gamma, flat, cursor, device);
    out
}
