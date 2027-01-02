//! Feature-gated Burn 0.21 differentiable Sparse SwiGLU MoE block (`V4MoeFfn<B>`),
//! mirroring `CpuV4MoeFfn` / `CpuV4VnniMoeFfn` with DeepSeek-V3 aux-loss-free routing bias.
//!
//! Wave 27A: `V4MoeFfn::forward_device` executes routing, unbiased weight normalization,
//! expert load counting, and shared + routed SwiGLU experts 100% on-device with zero host syncs.

use std::io;
use std::path::Path;

use burn_core as burn;
use burn_core::module::{Module, Param};
use burn_core::tensor::activation::{sigmoid, silu, softmax};
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{DType, FloatDType, Int, Tensor, TensorData, Transaction};
use burn_nn::{Linear, LinearConfig};

use crate::v4_burn::{
    V4Output, V4PolicyQOutput, V4RmsNorm, V4ValueOutput, apply_res_rmsnorm_film,
    apply_res_rmsnorm_only, apply_rmsnorm_film, backend_float_dtype, bf16_amp_supported,
    build_tactical_pair_lut, can_fuse_res_out_bf16, choose_split_k_groups, cubek_safe_matmul_2d,
    cubek_safe_matmul_3d, cubek_safe_matmul_3d_unfused, dtype_to_float_dtype, ensure_backend_dtype,
    init_linear, linear_forward_2d, linear_forward_3d, linear_forward_3d_impl,
    linear_multi_3d_impl, linear_split_3d_impl, softmax_f32, zero_init_linear,
};
use crate::v4_config::{PAIR_BUCKETS_TACTICAL, PairBiasSpec};
use crate::v4_moe::{
    CpuV4MoeFfn, CpuV4MoeNet, CpuV4VnniMoeFfn, CpuV4VnniMoeNet, V4MoeConfig, V4MoeTrunkLayout,
    update_routing_bias,
};

#[cfg(feature = "gpu-wgpu")]
static ENABLE_WGPU_MOE_FLASH_PAIR_BIAS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);
#[cfg(feature = "gpu-wgpu")]
static WGPU_MOE_MAX_STORAGE_BYTES_OVERRIDE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Runtime A/B toggle for Wave 39B portable WGPU `V4MoeModel` FlashPairBias.
#[cfg(feature = "gpu-wgpu")]
#[doc(hidden)]
#[inline]
pub fn set_wgpu_moe_flash_pair_bias_switch(enabled: bool) {
    ENABLE_WGPU_MOE_FLASH_PAIR_BIAS.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(feature = "gpu-wgpu")]
#[doc(hidden)]
#[inline]
pub fn wgpu_moe_flash_pair_bias_switch() -> bool {
    ENABLE_WGPU_MOE_FLASH_PAIR_BIAS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Runtime A/B toggle for Wave 43A portable WGPU sparse grouped MoE routed experts.
#[cfg(feature = "gpu-wgpu")]
#[doc(hidden)]
#[inline]
pub fn set_wgpu_moe_sparse_enabled(enabled: bool) {
    crate::v4_wgpu_kernels::set_moe_sparse_switch(enabled);
}

#[cfg(feature = "gpu-wgpu")]
#[doc(hidden)]
#[inline]
pub fn wgpu_moe_sparse_enabled() -> bool {
    crate::v4_wgpu_kernels::moe_sparse_switch()
}

#[cfg(feature = "gpu-wgpu")]
#[doc(hidden)]
#[inline]
pub fn wgpu_moe_sparse_dispatch_count() -> u64 {
    crate::v4_wgpu_kernels::moe_sparse_dispatch_count()
}

/// Test-only override for the WGPU adapter storage buffer binding byte limit (`0` = real adapter).
/// Clamped to `min(override, hardware_limit)` so overrides can only restrict, never exceed hardware.
#[cfg(feature = "gpu-wgpu")]
#[doc(hidden)]
#[inline]
pub fn set_wgpu_moe_max_storage_bytes_override(max_bytes: u64) {
    WGPU_MOE_MAX_STORAGE_BYTES_OVERRIDE.store(max_bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Returns the reported WGPU adapter storage buffer binding limit (`max_page_size`) in bytes,
/// or `None` for non-WGPU backends. Pure host struct read (zero GPU syncs).
#[cfg(feature = "gpu-wgpu")]
#[doc(hidden)]
#[inline]
pub fn wgpu_moe_max_storage_buffer_bytes<B: Backend>(device: &B::Device) -> Option<u64> {
    use burn_wgpu::{WgpuDevice, WgpuRuntime};
    use core::any::Any;
    use cubecl::prelude::Runtime;

    let wdev = (device as &dyn Any).downcast_ref::<WgpuDevice>()?;
    let hw_limit = WgpuRuntime::client(wdev).properties().memory.max_page_size;
    let ov = WGPU_MOE_MAX_STORAGE_BYTES_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if ov > 0 {
        return Some(ov.min(hw_limit));
    }
    Some(hw_limit)
}

#[cfg(feature = "gpu-wgpu")]
#[inline]
fn wgpu_moe_flash_pair_bias_enabled() -> bool {
    ENABLE_WGPU_MOE_FLASH_PAIR_BIAS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Upper-bound row count produced by `cubek_safe_matmul_2d` under Autodiff on WGPU:
/// even non-multiples of 128 are padded up to `next_multiple_of(128)`, while odd rows and
/// multiples of 128 remain exact.
#[cfg(feature = "gpu-wgpu")]
#[inline]
fn wgpu_cubek_padded_rows(rows: usize) -> usize {
    if rows > 0 && (rows & 1) == 0 && !rows.is_multiple_of(128) {
        rows.next_multiple_of(128)
    } else {
        rows
    }
}

/// Plans contiguous `[start, end)` token chunks covering `0..total_rows` such that EVERY chunk
/// satisfies `wgpu_cubek_padded_rows(end - start) <= max_padded_rows`.
/// Returns `Err` when `max_padded_rows == 0` (even 1 token exceeds the storage binding cap).
#[cfg(feature = "gpu-wgpu")]
fn plan_wgpu_cubek_row_chunks(
    total_rows: usize,
    max_padded_rows: usize,
) -> Result<Vec<(usize, usize)>, String> {
    if total_rows == 0 {
        return Ok(Vec::new());
    }
    if max_padded_rows == 0 {
        return Err("single padded token row exceeds WGPU storage buffer binding limit".into());
    }
    if wgpu_cubek_padded_rows(total_rows) <= max_padded_rows {
        return Ok(vec![(0, total_rows)]);
    }
    let mut ranges = Vec::new();
    let mut start = 0usize;
    if max_padded_rows >= 128 {
        let chunk = max_padded_rows & !127;
        while start < total_rows {
            let end = (start + chunk).min(total_rows);
            ranges.push((start, end));
            start = end;
        }
    } else {
        // Under Autodiff, any even chunk `< 128` pads to 128 > max_padded_rows, so every chunk
        // (including the final tail) must use odd length `<= max_padded_rows`.
        let max_odd = if (max_padded_rows & 1) == 1 {
            max_padded_rows
        } else {
            max_padded_rows - 1
        };
        while start < total_rows {
            let rem = total_rows - start;
            let take = if rem > max_odd {
                max_odd
            } else if (rem & 1) == 1 {
                rem
            } else {
                rem - 1
            };
            ranges.push((start, start + take));
            start += take;
        }
    }
    Ok(ranges)
}

/// Plans contiguous `[start, end)` token chunks covering `0..total_rows`.
/// Under Autodiff (`is_ad = true`), enforces `wgpu_cubek_padded_rows(end - start) <= max_rows`;
/// on non-AD inference (`is_ad = false`), `cubek_safe_matmul_2d` does not pad M, so plain linear
/// chunks of size `<= max_rows` are used without 128-row padding or odd-chunking.
#[cfg(feature = "gpu-wgpu")]
fn plan_wgpu_row_chunks(
    total_rows: usize,
    max_rows: usize,
    is_ad: bool,
) -> Result<Vec<(usize, usize)>, String> {
    if is_ad {
        return plan_wgpu_cubek_row_chunks(total_rows, max_rows);
    }
    if total_rows == 0 {
        return Ok(Vec::new());
    }
    if max_rows == 0 {
        return Err("single padded token row exceeds WGPU storage buffer binding limit".into());
    }
    if total_rows <= max_rows {
        return Ok(vec![(0, total_rows)]);
    }
    let mut ranges = Vec::with_capacity(total_rows.div_ceil(max_rows));
    let mut start = 0usize;
    while start < total_rows {
        let end = (start + max_rows).min(total_rows);
        ranges.push((start, end));
        start = end;
    }
    Ok(ranges)
}

/// Chooses a Split-K batch-group factor `g` for MoE matmuls while strictly avoiding
/// `cubek-matmul 0.2.0` ghost K-stage OOB NaN boundaries (`K_group % 64 == 32` for BF16,
/// `K_group % 32 == 16` for F32/TF32).
#[cfg(feature = "gpu-cuda")]
#[inline]
fn choose_moe_split_k_groups(
    t: usize,
    max_g_cap: usize,
    min_rows_per_group: usize,
    is_bf16: bool,
) -> usize {
    let max_g = (t / min_rows_per_group).min(max_g_cap);
    if max_g < 2 {
        return 1;
    }
    let mut g = max_g;
    while g >= 2 {
        if t.is_multiple_of(g) {
            let k_group = t / g;
            let safe = if is_bf16 {
                k_group % 64 != 32
            } else {
                k_group % 32 != 16
            };
            if safe {
                return g;
            }
        }
        g -= 1;
    }
    1
}

/// Device-resident exact Top-`top_k` selection over `biased: [t, k]` with deterministic
/// smaller-index tie-breaking matching `CpuV4MoeFfn` across every backend (NdArray & CUDA).
///
/// Computes exact strict total-order ranks `(b_j > b_i) || (b_j == b_i && j < i)` in O(1) depth,
/// completely immune to backend-specific parallel reduction tie-break ordering.
fn select_top_k_mask_pairwise<B: Backend>(
    biased: Tensor<B, 2>,
    top_k: usize,
) -> Tensor<B, 2> {
    let [t, k] = biased.dims();
    let device = biased.device();
    if top_k >= k {
        return Tensor::<B, 2>::ones([t, k], (&device, DType::F32)).set_require_grad(false);
    }
    let b_i = biased.clone().unsqueeze_dim::<3>(2); // [t, k, 1]
    let b_j = biased.unsqueeze_dim::<3>(1); // [t, 1, k]
    let strictly_better = b_j.clone().greater(b_i.clone());
    let tied = b_j.equal(b_i);
    let idx = Tensor::<B, 1, Int>::arange(0..k as i64, &device);
    let j_lt_i = idx.clone().reshape([1, 1, k]).lower(idx.reshape([1, k, 1]));
    let beats = strictly_better.bool_or(tied.bool_and(j_lt_i));
    let rank = beats.float().sum_dim(2).reshape([t, k]);
    let mask = rank.lower_elem(top_k as f32).float();
    let mask = if mask.dtype() == DType::F32 {
        mask
    } else {
        mask.cast(FloatDType::F32)
    };
    mask.set_require_grad(false)
}

/// Iterative `O(top_k * t * k)` exact smaller-index tie-breaking Top-`top_k` mask for large `k > 32`.
fn select_top_k_mask_iterative<B: Backend>(
    biased: Tensor<B, 2>,
    top_k: usize,
) -> Tensor<B, 2> {
    let [t, k] = biased.dims();
    let device = biased.device();
    if top_k >= k {
        return Tensor::<B, 2>::ones([t, k], (&device, DType::F32)).set_require_grad(false);
    }
    let idx_row = Tensor::<B, 1, Int>::arange(0..k as i64, &device).reshape([1, k]);
    let idx_grid = idx_row.clone().expand([t, k]);
    let mut work = biased;
    let mut sel_mask = Tensor::<B, 2>::zeros([t, k], (&device, DType::F32));
    for step in 0..top_k {
        let max_val = work.clone().max_dim(1); // [t, 1]
        let is_max = work.clone().equal(max_val); // [t, k]
        let cand_idx = idx_grid.clone().mask_fill(is_max.bool_not(), k as i64);
        let best_idx = cand_idx.min_dim(1); // [t, 1]
        let one_hot = idx_row.clone().equal(best_idx); // [t, k]
        let oh = one_hot.clone().float();
        let oh = if oh.dtype() == DType::F32 {
            oh
        } else {
            oh.cast(FloatDType::F32)
        };
        sel_mask = sel_mask + oh;
        if step + 1 < top_k {
            work = work.mask_fill(one_hot, f32::NEG_INFINITY);
        }
    }
    sel_mask.set_require_grad(false)
}

#[inline]
fn select_top_k_mask_device<B: Backend>(biased: Tensor<B, 2>, top_k: usize) -> Tensor<B, 2> {
    let [_t, k] = biased.dims();
    #[cfg(feature = "gpu-wgpu")]
    let t = _t;
    #[cfg(feature = "gpu-wgpu")]
    if t > 0
        && k > 0
        && let Some(limit) = wgpu_moe_max_storage_buffer_bytes::<B>(&biased.device())
    {
        if k <= 32 {
            // Guard pairwise `[t, k, k]` materialization (`t * k * k * 4` bytes) against WGPU
            // storage binding limits by chunking tokens or falling back to iterative O(t * k).
            let pair_row_bytes = (k as u64).saturating_mul(k as u64).saturating_mul(4);
            if pair_row_bytes > 0 && (t as u64).saturating_mul(pair_row_bytes) > limit {
                if limit >= pair_row_bytes {
                    let chunk_t = ((limit / pair_row_bytes) as usize).max(1);
                    let mut chunks = Vec::with_capacity(t.div_ceil(chunk_t));
                    let mut start = 0usize;
                    while start < t {
                        let end = (start + chunk_t).min(t);
                        chunks.push(select_top_k_mask_pairwise(
                            biased.clone().slice([start..end, 0..k]),
                            top_k,
                        ));
                        start = end;
                    }
                    return Tensor::cat(chunks, 0).set_require_grad(false);
                }
                let iter_row_bytes = (k as u64).saturating_mul(4);
                if iter_row_bytes > 0
                    && (t as u64).saturating_mul(iter_row_bytes) > limit
                    && limit >= iter_row_bytes
                {
                    let chunk_t = ((limit / iter_row_bytes) as usize).max(1);
                    let mut chunks = Vec::with_capacity(t.div_ceil(chunk_t));
                    let mut start = 0usize;
                    while start < t {
                        let end = (start + chunk_t).min(t);
                        chunks.push(select_top_k_mask_iterative(
                            biased.clone().slice([start..end, 0..k]),
                            top_k,
                        ));
                        start = end;
                    }
                    return Tensor::cat(chunks, 0).set_require_grad(false);
                }
                return select_top_k_mask_iterative(biased, top_k);
            }
        } else {
            let iter_row_bytes = (k as u64).saturating_mul(4);
            if iter_row_bytes > 0
                && (t as u64).saturating_mul(iter_row_bytes) > limit
                && limit >= iter_row_bytes
            {
                let chunk_t = ((limit / iter_row_bytes) as usize).max(1);
                let mut chunks = Vec::with_capacity(t.div_ceil(chunk_t));
                let mut start = 0usize;
                while start < t {
                    let end = (start + chunk_t).min(t);
                    chunks.push(select_top_k_mask_iterative(
                        biased.clone().slice([start..end, 0..k]),
                        top_k,
                    ));
                    start = end;
                }
                return Tensor::cat(chunks, 0).set_require_grad(false);
            }
        }
    }
    if k <= 32 {
        select_top_k_mask_pairwise(biased, top_k)
    } else {
        select_top_k_mask_iterative(biased, top_k)
    }
}

/// Single bias-free SwiGLU expert (`down(silu(gate) * up)`).
#[derive(Module, Debug)]
pub struct V4MoeExpertBurn<B: Backend> {
    pub gate_up: Linear<B>,
    pub down: Linear<B>,
}

impl<B: Backend> V4MoeExpertBurn<B> {
    pub fn new(d_model: usize, d_ff: usize, device: &B::Device) -> Self {
        Self {
            gate_up: init_linear(LinearConfig::new(d_model, 2 * d_ff).with_bias(false), device),
            down: init_linear(LinearConfig::new(d_ff, d_model).with_bias(false), device),
        }
    }

    pub fn forward(&self, x: Tensor<B, 2>, d_ff: usize) -> Tensor<B, 2> {
        self.forward_opts(x, d_ff, false)
    }

    fn forward_opts(&self, x_in: Tensor<B, 2>, d_ff: usize, use_bf16_amp: bool) -> Tensor<B, 2> {
        let [_, d_in] = x_in.dims();
        // Slice small [d_in, 2*d_ff] weight instead of large [m, 2*d_ff] activation.
        let w_gu = if use_bf16_amp {
            self.gate_up.weight.val().cast(FloatDType::BF16)
        } else {
            self.gate_up.weight.val()
        };
        let w_dn = if use_bf16_amp {
            self.down.weight.val().cast(FloatDType::BF16)
        } else {
            self.down.weight.val()
        };
        let w_gate = w_gu.clone().slice([0..d_in, 0..d_ff]);
        let w_up = w_gu.slice([0..d_in, d_ff..2 * d_ff]);
        let gate = cubek_safe_matmul_2d(x_in.clone(), w_gate);
        let up = cubek_safe_matmul_2d(x_in, w_up);
        #[cfg(feature = "gpu-cuda")]
        let swiglu = {
            let [m, _] = gate.dims();
            match crate::v4_cuda_kernels::try_fused_swiglu(
                gate.reshape([1, m, d_ff]),
                up.reshape([1, m, d_ff]),
            ) {
                Ok(out) => out.reshape([m, d_ff]),
                Err((g, u)) => (silu(g) * u).reshape([m, d_ff]),
            }
        };
        #[cfg(not(feature = "gpu-cuda"))]
        let swiglu = silu(gate) * up;
        let out = cubek_safe_matmul_2d(swiglu, w_dn);
        if use_bf16_amp {
            out.cast(FloatDType::F32)
        } else {
            out
        }
    }
}

/// Differentiable DeepSeek-V3 style Sparse SwiGLU MoE FFN (`1 shared + Top-k of K` routed experts).
///
/// - `router` stays FP32; gradients flow through normalized unbiased selected `scores` (`p_i`)
///   and through the shared + selected routed experts.
/// - `routing_bias` is excluded from Burn's `Module` parameters (`#[module(skip)]`) so optimizers
///   never overwrite it; update it post-step via [`Self::apply_routing_bias_update`] or
///   [`Self::apply_routing_bias_update_device`].
#[derive(Module, Debug)]
pub struct V4MoeFfn<B: Backend> {
    pub router: Linear<B>,
    pub shared: V4MoeExpertBurn<B>,
    pub routed: Vec<V4MoeExpertBurn<B>>,
    #[module(skip)]
    pub routing_bias: Vec<f32>,
    #[module(skip)]
    pub d_model: usize,
    #[module(skip)]
    pub num_routed_experts: usize,
    #[module(skip)]
    pub top_k: usize,
    #[module(skip)]
    pub shared_d_ff: usize,
    #[module(skip)]
    pub expert_d_ff: usize,
    #[module(skip)]
    pub bias_update_rate: f32,
    /// When `true`, enables dynamic-dtype BF16 AMP on expert GEMMs (router/counts/weights stay FP32).
    #[module(skip)]
    pub amp_bf16: bool,
    #[module(skip)]
    amp_bf16_supported: bool,
}

impl<B: Backend> V4MoeFfn<B> {
    pub fn new(cfg: &V4MoeConfig, device: &B::Device) -> Result<Self, String> {
        cfg.validate()?;
        let d = cfg.base.d_model;
        let k = cfg.num_routed_experts;
        let routed = (0..k)
            .map(|_| V4MoeExpertBurn::new(d, cfg.expert_d_ff, device))
            .collect();
        Ok(Self {
            router: init_linear(LinearConfig::new(d, k).with_bias(true), device),
            shared: V4MoeExpertBurn::new(d, cfg.shared_d_ff, device),
            routed,
            routing_bias: vec![0.0f32; k],
            d_model: d,
            num_routed_experts: k,
            top_k: cfg.top_k,
            shared_d_ff: cfg.shared_d_ff,
            expert_d_ff: cfg.expert_d_ff,
            bias_update_rate: cfg.bias_update_rate,
            amp_bf16: false,
            amp_bf16_supported: bf16_amp_supported::<B>(device),
        })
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

    #[inline]
    pub fn routing_bias(&self) -> &[f32] {
        &self.routing_bias
    }

    #[inline]
    pub fn routing_bias_mut(&mut self) -> &mut [f32] {
        &mut self.routing_bias
    }

    /// Applies the training-only aux-loss-free load-balancing update `b_i += gamma * sign(avg - count_i)`.
    #[inline]
    pub fn apply_routing_bias_update(&mut self, counts: &[u64]) {
        update_routing_bias(&mut self.routing_bias, counts, self.bias_update_rate);
    }

    /// Syncs an accumulated device-resident `[K]` count tensor (summed across one or more calls to
    /// [`Self::forward_device`]) once to host and applies the DeepSeek-V3 routing bias update.
    pub fn apply_routing_bias_update_device(&mut self, counts_device: &Tensor<B, 1>) {
        let counts_f = counts_device
            .clone()
            .set_require_grad(false)
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("expert_counts_device to_vec");
        let counts_u64: Vec<u64> = counts_f
            .into_iter()
            .map(|v| v.max(0.0).round() as u64)
            .collect();
        self.apply_routing_bias_update(&counts_u64);
    }

    /// Internal device-resident routing: computes `(weights: [t, k], counts_device: [k])`
    /// strictly in FP32 (promoting on pure `Cuda<bf16>` so `counts_dev` stays exact > 256 & `1e-20`
    /// never underflows) with zero host syncs.
    fn compute_routing_device(
        &self,
        x_flat: &Tensor<B, 2>,
        entity_mask: Option<&Tensor<B, 2>>,
    ) -> (Tensor<B, 2>, Tensor<B, 1>) {
        let [t, _] = x_flat.dims();
        let k = self.num_routed_experts;
        let device = x_flat.device();

        // Differentiable FP32 router scores: sigmoid(x @ W_r + b_r) in [T, K].
        let router_w = self.router.weight.val();
        let router_logits = {
            #[cfg(feature = "gpu-wgpu")]
            let wgpu_router_chunks: Option<Vec<(usize, usize)>> =
                wgpu_moe_max_storage_buffer_bytes::<B>(&device).map(|limit| {
                    let [_, d] = x_flat.dims();
                    let pad_d = d.next_multiple_of(128);
                    let pad_k = k.next_multiple_of(128);
                    let router_w_bytes = (pad_d as u64)
                        .saturating_mul(pad_k as u64)
                        .saturating_mul(4);
                    assert!(
                        router_w_bytes <= limit,
                        "WGPU MoE unsupported shape: router weight [d={d}, k={k}] padded ({router_w_bytes} B) exceeds storage buffer limit ({limit} B)"
                    );
                    let router_out_bytes = (t as u64).saturating_mul(k as u64).saturating_mul(4);
                    assert!(
                        router_out_bytes <= limit,
                        "WGPU MoE unsupported shape: router output [t={t}, k={k}] ({router_out_bytes} B) exceeds storage buffer limit ({limit} B)"
                    );
                    let router_row_bytes = (pad_d.max(pad_k) as u64).saturating_mul(4);
                    let max_rows = limit
                        .checked_div(router_row_bytes)
                        .map_or(t, |v| v as usize);
                    let is_ad = crate::v4_burn::is_cubek_autodiff_backend::<B>();
                    plan_wgpu_row_chunks(t, max_rows, is_ad).unwrap_or_else(|e| {
                        panic!(
                            "WGPU MoE unsupported router shape (t={t}, d={d}, k={k}, limit={limit} B): {e}"
                        )
                    })
                });

            let eval_router_chunk = |x_chunk: Tensor<B, 2>, w: Tensor<B, 2>| -> Tensor<B, 2> {
                let [ct, d] = x_chunk.dims();
                if x_chunk.dtype() == DType::F32 && w.dtype() == DType::F32 {
                    #[cfg(feature = "gpu-cuda")]
                    let g_sk = if crate::v4_moe_cuda::split_k_moe_enabled() && w.is_require_grad()
                    {
                        choose_moe_split_k_groups(ct, 16, 512, false)
                    } else {
                        1
                    };
                    #[cfg(not(feature = "gpu-cuda"))]
                    let g_sk = 1usize;
                    if g_sk >= 2 {
                        let out = cubek_safe_matmul_3d(
                            x_chunk.reshape([g_sk, ct / g_sk, d]),
                            w.unsqueeze::<3>(),
                        )
                        .reshape([ct, k]);
                        match &self.router.bias {
                            Some(b) => out + b.val().unsqueeze::<2>(),
                            None => out,
                        }
                    } else {
                        let _ = ct;
                        linear_forward_2d(&self.router, x_chunk, false, false)
                    }
                } else {
                    let x_f32 = if x_chunk.dtype() == DType::F32 {
                        x_chunk
                    } else {
                        x_chunk.cast(FloatDType::F32)
                    };
                    let w_f32 = if w.dtype() == DType::F32 {
                        w
                    } else {
                        w.cast(FloatDType::F32)
                    };
                    let out = cubek_safe_matmul_2d(x_f32, w_f32);
                    match &self.router.bias {
                        Some(b) => {
                            let bv = b.val();
                            let b_f32 = if bv.dtype() == DType::F32 {
                                bv
                            } else {
                                bv.cast(FloatDType::F32)
                            };
                            out + b_f32.unsqueeze::<2>()
                        }
                        None => out,
                    }
                }
            };

            #[cfg(feature = "gpu-wgpu")]
            if let Some(chunks) = wgpu_router_chunks
                && chunks.len() > 1
            {
                let [_, d] = x_flat.dims();
                let mut out_chunks = Vec::with_capacity(chunks.len());
                for (start, end) in chunks {
                    let x_c = x_flat.clone().slice([start..end, 0..d]);
                    out_chunks.push(eval_router_chunk(x_c, router_w.clone()));
                }
                Tensor::cat(out_chunks, 0)
            } else {
                eval_router_chunk(x_flat.clone(), router_w)
            }
            #[cfg(not(feature = "gpu-wgpu"))]
            {
                eval_router_chunk(x_flat.clone(), router_w)
            }
        };
        #[cfg(feature = "gpu-cuda")]
        let router_logits = {
            let bias_opt = if self.routing_bias.iter().all(|&b| b == 0.0) {
                None
            } else {
                Some(
                    Tensor::<B, 1>::from_data(
                        TensorData::new(self.routing_bias.clone(), [k]),
                        (&device, DType::F32),
                    )
                    .set_require_grad(false),
                )
            };
            let mask_opt = entity_mask.map(|m| m.clone().set_require_grad(false).reshape([t]));
            match crate::v4_moe_cuda::try_fused_moe_routing(
                router_logits,
                bias_opt,
                mask_opt,
                self.top_k,
            ) {
                Ok(out) => return out,
                Err(logits_back) => logits_back,
            }
        };

        let scores = sigmoid(router_logits);

        // Untracked biased logits for deterministic Top-k selection (FP32).
        let scores_off = scores.clone().set_require_grad(false);
        let biased = if self.routing_bias.iter().all(|&b| b == 0.0) {
            scores_off
        } else {
            let bias_t = Tensor::<B, 2>::from_data(
                TensorData::new(self.routing_bias.clone(), [1, k]),
                (&device, DType::F32),
            )
            .set_require_grad(false);
            scores_off + bias_t
        };

        let mut sel_mask = select_top_k_mask_device(biased, self.top_k);
        if let Some(mask) = entity_mask {
            let valid = mask
                .clone()
                .set_require_grad(false)
                .reshape([t, 1])
                .greater_elem(0.0f32)
                .float();
            let valid = if valid.dtype() == DType::F32 {
                valid
            } else {
                valid.cast(FloatDType::F32)
            };
            sel_mask = (sel_mask * valid).set_require_grad(false);
        }

        // Device-resident expert load counts [K] (exact integer counts in FP32, untracked).
        let counts_dev = sel_mask
            .clone()
            .sum_dim(0)
            .reshape([k])
            .set_require_grad(false);

        // Differentiable unbiased combine weights: p_i = s_i / (Σ_{j in top_k} s_j).max(1e-20).
        let selected_scores = scores * sel_mask;
        let denom = selected_scores.clone().sum_dim(1).clamp_min(1e-20f32);
        let weights = selected_scores / denom;
        (weights, counts_dev)
    }

    /// 100% device-resident differentiable MoE forward returning
    /// `(y: [B, N, D], expert_counts_device: [K])` with **zero host syncs**.
    ///
    /// - Contains zero `.into_data()` / `.to_data()` calls: callers can run `N` GPU training steps
    ///   while accumulating `expert_counts_device` on GPU and sync once via
    ///   [`Self::apply_routing_bias_update_device`].
    /// - Padded/masked tokens (`entity_mask <= 0.0`) are excluded from `expert_counts_device` and
    ///   receive zero routed-expert contribution (matching `CpuV4MoeFfn` & `CpuV4VnniMoeFfn`).
    /// - Never drops valid tokens; deterministic smaller-index tie-breaking matches CPU.
    pub fn forward_device(
        &self,
        x: Tensor<B, 3>,
        entity_mask: Option<&Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, Tensor<B, 1>) {
        self.forward_device_opts(x, entity_mask, self.amp_bf16_active(), false)
    }

    fn forward_device_opts(
        &self,
        x: Tensor<B, 3>,
        entity_mask: Option<&Tensor<B, 2>>,
        use_bf16: bool,
        out_bf16: bool,
    ) -> (Tensor<B, 3>, Tensor<B, 1>) {
        #[cfg(feature = "gpu-cuda")]
        {
            self.forward_device_opts_prepared(x, entity_mask, use_bf16, out_bf16, None)
        }
        #[cfg(not(feature = "gpu-cuda"))]
        {
            let x = ensure_backend_dtype(x);
            let [b, n, d] = x.dims();
            let t = b * n;
            let k = self.num_routed_experts;
            let device = x.device();

            if t == 0 {
                return (
                    x.zeros_like(),
                    Tensor::<B, 1>::zeros([k], (&device, DType::F32)).set_require_grad(false),
                );
            }

            #[cfg(feature = "gpu-wgpu")]
            if let Some(limit) = wgpu_moe_max_storage_buffer_bytes::<B>(&device) {
                let io_bytes = (t as u64).saturating_mul(d as u64).saturating_mul(4);
                assert!(
                    io_bytes <= limit,
                    "WGPU MoE unsupported shape: activation/output [t={t}, d={d}] ({io_bytes} B) exceeds storage buffer limit ({limit} B)"
                );
                let routing_bytes = (t as u64).saturating_mul(k as u64).saturating_mul(4);
                assert!(
                    routing_bytes <= limit,
                    "WGPU MoE unsupported shape: routing tensor [t={t}, k={k}] ({routing_bytes} B) exceeds storage buffer limit ({limit} B)"
                );
            }

            let x_flat = x.reshape([t, d]);
            let (weights, counts_dev) = self.compute_routing_device(&x_flat, entity_mask);
            let y_flat = self.eval_experts_fused(x_flat, weights, use_bf16, out_bf16);
            (y_flat.reshape([b, n, d]), counts_dev)
        }
    }

    #[cfg(feature = "gpu-cuda")]
    fn forward_device_opts_prepared(
        &self,
        x: Tensor<B, 3>,
        entity_mask: Option<&Tensor<B, 2>>,
        use_bf16: bool,
        out_bf16: bool,
        prepared: Option<&V4MoePreparedLayerWeights<B>>,
    ) -> (Tensor<B, 3>, Tensor<B, 1>) {
        let x = ensure_backend_dtype(x);
        let [b, n, d] = x.dims();
        let t = b * n;
        let k = self.num_routed_experts;
        let device = x.device();

        if t == 0 {
            return (
                x.zeros_like(),
                Tensor::<B, 1>::zeros([k], (&device, DType::F32)).set_require_grad(false),
            );
        }

        #[cfg(feature = "gpu-wgpu")]
        if let Some(limit) = wgpu_moe_max_storage_buffer_bytes::<B>(&device) {
            let io_bytes = (t as u64).saturating_mul(d as u64).saturating_mul(4);
            assert!(
                io_bytes <= limit,
                "WGPU MoE unsupported shape: activation/output [t={t}, d={d}] ({io_bytes} B) exceeds storage buffer limit ({limit} B)"
            );
            let routing_bytes = (t as u64).saturating_mul(k as u64).saturating_mul(4);
            assert!(
                routing_bytes <= limit,
                "WGPU MoE unsupported shape: routing tensor [t={t}, k={k}] ({routing_bytes} B) exceeds storage buffer limit ({limit} B)"
            );
        }

        let x_flat = x.reshape([t, d]);
        let (weights, counts_dev) = self.compute_routing_device(&x_flat, entity_mask);
        let y_flat = self.eval_experts_fused_impl(x_flat, weights, use_bf16, out_bf16, prepared);
        (y_flat.reshape([b, n, d]), counts_dev)
    }

    /// Weight-split fused 2D expert evaluation: concatenates tiny `[d, e_ff]` weight slices
    /// (avoiding activation-slice backward buffers) and folds the combine sum `Σ_e w_e * (h_e @ W_dn_e)`
    /// directly into a single `down` GEMM. When `shared_d_ff == expert_d_ff`, fuses the shared
    /// expert into the same 3 total 2D GEMMs. Runs expert GEMMs + Weighted-SwiGLU in BF16 under
    /// AMP-BF16 or pure `Cuda<bf16>`, keeping FP32 routing weights exact.
    #[cfg(not(feature = "gpu-cuda"))]
    fn eval_experts_fused(
        &self,
        x_flat: Tensor<B, 2>,
        weights: Tensor<B, 2>,
        use_bf16: bool,
        out_bf16: bool,
    ) -> Tensor<B, 2> {
        self.eval_experts_fused_core(x_flat, weights, use_bf16, out_bf16)
    }

    #[cfg(feature = "gpu-cuda")]
    fn eval_experts_fused_impl(
        &self,
        x_flat: Tensor<B, 2>,
        weights: Tensor<B, 2>,
        use_bf16: bool,
        out_bf16: bool,
        prepared: Option<&V4MoePreparedLayerWeights<B>>,
    ) -> Tensor<B, 2> {
        let [t, d] = x_flat.dims();
        let k = self.num_routed_experts;
        let e_ff = self.expert_d_ff;
        let s_ff = self.shared_d_ff;
        let device = x_flat.device();

        let in_dt = x_flat.dtype();
        let use_bf16_amp = use_bf16 && in_dt == DType::F32;
        let x_in = if use_bf16_amp {
            x_flat.cast(FloatDType::BF16)
        } else {
            x_flat
        };

        // Wave 35D + Wave 36A: Zero-Sync GPU Sparse Top-K Grouped BF16 Tensor-Core Routed Experts
        // with fused pack+cast (or immutable prepared inference snapshot).
        if crate::v4_moe_cuda::can_fused_moe_sparse_routed_bf16::<B>(
            &device,
            t,
            d,
            k,
            self.top_k,
            e_ff,
            x_in.dtype(),
        ) {
            let (w_s_gu, w_s_dn, g_sk) = if let Some(prep) = prepared {
                (prep.w_s_gu_bf16.clone(), prep.w_s_dn_bf16.clone(), 1usize)
            } else {
                let w_s_gu_raw = self.shared.gate_up.weight.val();
                let g_sk = if crate::v4_moe_cuda::split_k_moe_enabled() && w_s_gu_raw.is_require_grad() {
                    choose_moe_split_k_groups(t, 16, 512, x_in.dtype() == DType::BF16)
                } else {
                    1
                };
                let w_s_gu = if use_bf16_amp {
                    w_s_gu_raw.cast(FloatDType::BF16)
                } else {
                    w_s_gu_raw
                };
                let w_s_dn = if use_bf16_amp {
                    self.shared.down.weight.val().cast(FloatDType::BF16)
                } else {
                    self.shared.down.weight.val()
                };
                (w_s_gu, w_s_dn, g_sk)
            };
            let gu_s = if g_sk >= 2 {
                cubek_safe_matmul_3d(
                    x_in.clone().reshape([g_sk, t / g_sk, d]),
                    w_s_gu.unsqueeze::<3>(),
                )
                .reshape([t, 2 * s_ff])
            } else {
                cubek_safe_matmul_2d(x_in.clone(), w_s_gu)
            };
            let h_s = match crate::v4_moe_cuda::try_fused_swiglu_interleaved(gu_s) {
                Ok(out) => out,
                Err(gu) => {
                    let gs = gu.clone().slice([0..t, 0..s_ff]);
                    let us = gu.slice([0..t, s_ff..2 * s_ff]);
                    silu(gs) * us
                }
            };
            let y_shared = if g_sk >= 2 {
                cubek_safe_matmul_3d(
                    h_s.reshape([g_sk, t / g_sk, s_ff]),
                    w_s_dn.unsqueeze::<3>(),
                )
                .reshape([t, d])
            } else {
                cubek_safe_matmul_2d(h_s, w_s_dn)
            };

            let (w_gu_stack, w_dn_stack) = if let Some(prep) = prepared {
                (prep.w_gu_bf16.clone(), prep.w_dn_bf16.clone())
            } else {
                let mut w_gus = Vec::with_capacity(k);
                let mut w_dns = Vec::with_capacity(k);
                for expert in &self.routed {
                    w_gus.push(expert.gate_up.weight.val());
                    w_dns.push(expert.down.weight.val());
                }
                let w_gu_stack = match crate::v4_moe_cuda::try_fused_pack_routed_weights_bf16(w_gus)
                {
                    Ok(packed) => packed,
                    Err(w_gus) => {
                        if use_bf16_amp {
                            Tensor::stack::<3>(w_gus, 0).cast(FloatDType::BF16)
                        } else {
                            Tensor::stack::<3>(w_gus, 0)
                        }
                    }
                };
                let w_dn_stack = match crate::v4_moe_cuda::try_fused_pack_routed_weights_bf16(w_dns)
                {
                    Ok(packed) => packed,
                    Err(w_dns) => {
                        if use_bf16_amp {
                            Tensor::stack::<3>(w_dns, 0).cast(FloatDType::BF16)
                        } else {
                            Tensor::stack::<3>(w_dns, 0)
                        }
                    }
                };
                (w_gu_stack, w_dn_stack)
            };
            let keep_out_bf16 = !use_bf16_amp || out_bf16;
            return crate::v4_moe_cuda::try_fused_moe_sparse_routed_bf16(
                x_in,
                weights,
                w_gu_stack,
                w_dn_stack,
                y_shared,
                self.top_k,
                keep_out_bf16,
            )
            .expect("prevalidated sparse routed bf16 moe");
        }
        self.eval_experts_fused_core_in(x_in, weights, use_bf16_amp, out_bf16)
    }

    #[cfg(not(feature = "gpu-cuda"))]
    fn eval_experts_fused_core(
        &self,
        x_flat: Tensor<B, 2>,
        weights: Tensor<B, 2>,
        use_bf16: bool,
        out_bf16: bool,
    ) -> Tensor<B, 2> {
        let in_dt = x_flat.dtype();
        let use_bf16_amp = use_bf16 && in_dt == DType::F32;
        let x_in = if use_bf16_amp {
            x_flat.cast(FloatDType::BF16)
        } else {
            x_flat
        };
        self.eval_experts_fused_core_in(x_in, weights, use_bf16_amp, out_bf16)
    }

    fn eval_experts_fused_core_in(
        &self,
        x_in: Tensor<B, 2>,
        weights: Tensor<B, 2>,
        use_bf16_amp: bool,
        out_bf16: bool,
    ) -> Tensor<B, 2> {
        #[cfg(feature = "gpu-wgpu")]
        {
            let [t, d] = x_in.dims();
            let k = self.num_routed_experts;
            let e_ff = self.expert_d_ff;
            let s_ff = self.shared_d_ff;
            if let Some(limit) = wgpu_moe_max_storage_buffer_bytes::<B>(&x_in.device()) {
                let is_ad = crate::v4_burn::is_cubek_autodiff_backend::<B>();
                let eff_rows = if is_ad { wgpu_cubek_padded_rows(t) } else { t };
                // Wave 43A: Portable WGPU Sparse Grouped Expert GEMM + Fused Weighted SwiGLU
                // (runs after CUDA rejection and before dense chunking; falls back cleanly to
                // dense if toggled off, non-F32, or storage/grid limits cannot fit even 1 token).
                let max_sparse_chunk = crate::v4_wgpu_kernels::wgpu_moe_sparse_max_chunk_tokens::<B>(
                    &x_in.device(),
                    d,
                    k,
                    self.top_k,
                    e_ff,
                    s_ff,
                    x_in.dtype(),
                    limit,
                );
                if t > 0 && max_sparse_chunk > 0 && !use_bf16_amp {
                    let mut w_gus = Vec::with_capacity(k);
                    let mut w_dns = Vec::with_capacity(k);
                    for expert in &self.routed {
                        w_gus.push(expert.gate_up.weight.val());
                        w_dns.push(expert.down.weight.val());
                    }
                    let w_gu_stack = Tensor::stack::<3>(w_gus, 0);
                    let w_dn_stack = Tensor::stack::<3>(w_dns, 0);

                    if eff_rows <= max_sparse_chunk {
                        let y_shared = self.shared.forward_opts(x_in.clone(), s_ff, false);
                        if let Ok(out) = crate::v4_wgpu_kernels::try_wgpu_fused_moe_sparse_routed(
                            x_in.clone(),
                            weights.clone(),
                            w_gu_stack,
                            w_dn_stack,
                            y_shared,
                            self.top_k,
                            limit,
                        ) {
                            return out;
                        }
                    } else if let Ok(chunk_ranges) =
                        plan_wgpu_row_chunks(t, max_sparse_chunk, is_ad)
                    {
                        let mut chunks = Vec::with_capacity(chunk_ranges.len());
                        let mut all_ok = true;
                        for (start, end) in chunk_ranges {
                            let x_c = x_in.clone().slice([start..end, 0..d]);
                            let w_c = weights.clone().slice([start..end, 0..k]);
                            let y_shared_c = self.shared.forward_opts(x_c.clone(), s_ff, false);
                            match crate::v4_wgpu_kernels::try_wgpu_fused_moe_sparse_routed(
                                x_c,
                                w_c,
                                w_gu_stack.clone(),
                                w_dn_stack.clone(),
                                y_shared_c,
                                self.top_k,
                                limit,
                            ) {
                                Ok(out_c) => chunks.push(out_c),
                                Err(_) => {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        if all_ok {
                            return Tensor::cat(chunks, 0);
                        }
                    }
                }

                // Keep static concatenated dense weights AND cubek-128-row-padded `[chunk_t, padded_cols]`
                // FP32 buffers strictly within the adapter's binding limit. If static concatenated weights
                // or a single dense row exceed `limit`, fall back to per-expert evaluation.
                let max_cols = if s_ff == e_ff {
                    (k + 1).saturating_mul(e_ff)
                } else {
                    k.saturating_mul(e_ff).max(s_ff)
                };
                let padded_cols = max_cols.next_multiple_of(128);
                let padded_d = d.next_multiple_of(128);
                let dense_static_cat_bytes = (padded_d as u64)
                    .saturating_mul(padded_cols as u64)
                    .saturating_mul(4);
                let row_bytes = (padded_cols.max(padded_d) as u64).saturating_mul(4);
                let max_rows = limit.checked_div(row_bytes).map_or(t, |v| v as usize);
                if dense_static_cat_bytes > limit || max_rows == 0 {
                    return self.eval_experts_per_expert_chunked(
                        x_in,
                        weights,
                        use_bf16_amp,
                        out_bf16,
                        limit,
                    );
                }
                let padded_total_bytes = (eff_rows as u64).saturating_mul(row_bytes);
                if row_bytes > 0 && padded_total_bytes > limit {
                    let chunk_ranges = plan_wgpu_row_chunks(t, max_rows, is_ad)
                        .expect("max_rows >= 1 guarantees valid dense chunk plan");
                    let mut chunks = Vec::with_capacity(chunk_ranges.len());
                    for (start, end) in chunk_ranges {
                        let x_c = x_in.clone().slice([start..end, 0..d]);
                        let w_c = weights.clone().slice([start..end, 0..k]);
                        chunks.push(self.eval_experts_fused_core_chunk(
                            x_c,
                            w_c,
                            use_bf16_amp,
                            out_bf16,
                        ));
                    }
                    return Tensor::cat(chunks, 0);
                }
            }
        }
        self.eval_experts_fused_core_chunk(x_in, weights, use_bf16_amp, out_bf16)
    }

    #[cfg(feature = "gpu-wgpu")]
    fn eval_experts_per_expert_chunked(
        &self,
        x_in: Tensor<B, 2>,
        weights: Tensor<B, 2>,
        use_bf16_amp: bool,
        out_bf16: bool,
        limit: u64,
    ) -> Tensor<B, 2> {
        let [t, d] = x_in.dims();
        let k = self.num_routed_experts;
        let e_ff = self.expert_d_ff;
        let s_ff = self.shared_d_ff;
        let max_ff = s_ff.max(e_ff);
        let pad_d = d.next_multiple_of(128);
        let pad_ff = max_ff.next_multiple_of(128);

        // Explicitly reject unsupported shapes where an individual expert's weights or the final
        // concatenated `[t, d]` output cannot fit within the advertised storage cap.
        let raw_gu_w_bytes = (d as u64)
            .saturating_mul((2 * max_ff) as u64)
            .saturating_mul(4);
        let padded_expert_w_bytes = (pad_d as u64)
            .saturating_mul(pad_ff as u64)
            .saturating_mul(4);
        let single_expert_w_bytes = raw_gu_w_bytes.max(padded_expert_w_bytes);
        assert!(
            single_expert_w_bytes <= limit,
            "WGPU MoE unsupported shape: individual expert weight (d={d}, s_ff={s_ff}, e_ff={e_ff}, {single_expert_w_bytes} B) exceeds storage buffer limit ({limit} B)"
        );
        let out_bytes = (t as u64).saturating_mul(d as u64).saturating_mul(4);
        assert!(
            out_bytes <= limit,
            "WGPU MoE unsupported shape: concatenated output [t={t}, d={d}] ({out_bytes} B) exceeds storage buffer limit ({limit} B)"
        );

        let single_row_bytes = (pad_ff.max(pad_d) as u64).saturating_mul(4);
        let max_rows = limit
            .checked_div(single_row_bytes)
            .map_or(t, |v| v as usize);
        let is_ad = crate::v4_burn::is_cubek_autodiff_backend::<B>();
        let chunk_ranges = plan_wgpu_row_chunks(t, max_rows, is_ad).unwrap_or_else(|e| {
            panic!(
                "WGPU MoE unsupported shape in per-expert fallback (t={t}, d={d}, s_ff={s_ff}, e_ff={e_ff}, limit={limit} B): {e}"
            )
        });

        let eval_chunk = |x_c: Tensor<B, 2>, w_c: Tensor<B, 2>| -> Tensor<B, 2> {
            let [c_t, _] = x_c.dims();
            let mut acc = self.shared.forward_opts(x_c.clone(), s_ff, use_bf16_amp);
            for (ei, expert) in self.routed.iter().enumerate() {
                let y_e = expert.forward_opts(x_c.clone(), e_ff, use_bf16_amp);
                let w_e = w_c.clone().slice([0..c_t, ei..ei + 1]);
                acc = acc + y_e * w_e;
            }
            if use_bf16_amp && out_bf16 {
                acc.cast(FloatDType::BF16)
            } else {
                acc
            }
        };

        if chunk_ranges.len() <= 1 {
            eval_chunk(x_in, weights)
        } else {
            let mut chunks = Vec::with_capacity(chunk_ranges.len());
            for (start, end) in chunk_ranges {
                chunks.push(eval_chunk(
                    x_in.clone().slice([start..end, 0..d]),
                    weights.clone().slice([start..end, 0..k]),
                ));
            }
            Tensor::cat(chunks, 0)
        }
    }

    fn eval_experts_fused_core_chunk(
        &self,
        x_in: Tensor<B, 2>,
        weights: Tensor<B, 2>,
        use_bf16_amp: bool,
        out_bf16: bool,
    ) -> Tensor<B, 2> {
        let [t, d] = x_in.dims();
        let k = self.num_routed_experts;
        let e_ff = self.expert_d_ff;
        let s_ff = self.shared_d_ff;
        let device = x_in.device();
        let run_bf16 = use_bf16_amp || x_in.dtype() == DType::BF16;

        if s_ff == e_ff {
            #[cfg(feature = "gpu-cuda")]
            if crate::v4_moe_cuda::can_fused_moe_weighted_swiglu_interleaved::<B>(
                t,
                k + 1,
                e_ff,
                k,
                true,
                x_in.dtype(),
            ) {
                let w_s_gu_leaf = self.shared.gate_up.weight.val();
                let need_grad_leaf = w_s_gu_leaf.is_require_grad()
                    || self
                        .routed
                        .first()
                        .is_some_and(|e| e.gate_up.weight.val().is_require_grad());
                let mut w_gus = Vec::with_capacity(k + 1);
                let mut w_dns = Vec::with_capacity(k + 1);
                w_gus.push(w_s_gu_leaf);
                w_dns.push(self.shared.down.weight.val());
                for expert in &self.routed {
                    w_gus.push(expert.gate_up.weight.val());
                    w_dns.push(expert.down.weight.val());
                }
                let w_gu_cat = if use_bf16_amp {
                    Tensor::cat(w_gus, 1).cast(FloatDType::BF16)
                } else {
                    Tensor::cat(w_gus, 1)
                };
                let w_d_cat = if use_bf16_amp {
                    Tensor::cat(w_dns, 0).cast(FloatDType::BF16)
                } else {
                    Tensor::cat(w_dns, 0)
                };
                let g_sk = if crate::v4_moe_cuda::split_k_moe_enabled() && need_grad_leaf {
                    choose_moe_split_k_groups(t, 8, 2048, x_in.dtype() == DType::BF16)
                } else {
                    1
                };
                let gu_out = if g_sk >= 2 {
                    cubek_safe_matmul_3d(
                        x_in.reshape([g_sk, t / g_sk, d]),
                        w_gu_cat.unsqueeze::<3>(),
                    )
                    .reshape([t, k + 1, 2 * e_ff])
                } else {
                    cubek_safe_matmul_2d(x_in, w_gu_cat).reshape([t, k + 1, 2 * e_ff])
                };
                let h = crate::v4_moe_cuda::try_fused_moe_weighted_swiglu_interleaved_routed(
                    gu_out, weights, true,
                )
                .expect("prevalidated interleaved moe weighted swiglu");
                let out = if g_sk >= 2 {
                    cubek_safe_matmul_3d(
                        h.reshape([g_sk, t / g_sk, (k + 1) * e_ff]),
                        w_d_cat.unsqueeze::<3>(),
                    )
                    .reshape([t, d])
                } else {
                    cubek_safe_matmul_2d(h.reshape([t, (k + 1) * e_ff]), w_d_cat)
                };
                return if use_bf16_amp && !out_bf16 {
                    out.cast(FloatDType::F32)
                } else {
                    out
                };
            }

            let mut w_gates = Vec::with_capacity(k + 1);
            let mut w_ups = Vec::with_capacity(k + 1);
            let mut w_dns = Vec::with_capacity(k + 1);

            let s_gu = self.shared.gate_up.weight.val();
            w_gates.push(s_gu.clone().slice([0..d, 0..s_ff]));
            w_ups.push(s_gu.slice([0..d, s_ff..2 * s_ff]));
            w_dns.push(self.shared.down.weight.val());

            for expert in &self.routed {
                let gu = expert.gate_up.weight.val();
                w_gates.push(gu.clone().slice([0..d, 0..e_ff]));
                w_ups.push(gu.slice([0..d, e_ff..2 * e_ff]));
                w_dns.push(expert.down.weight.val());
            }

            let w_g_cat = if use_bf16_amp {
                Tensor::cat(w_gates, 1).cast(FloatDType::BF16)
            } else {
                Tensor::cat(w_gates, 1)
            };
            let w_u_cat = if use_bf16_amp {
                Tensor::cat(w_ups, 1).cast(FloatDType::BF16)
            } else {
                Tensor::cat(w_ups, 1)
            };
            let w_d_cat = if use_bf16_amp {
                Tensor::cat(w_dns, 0).cast(FloatDType::BF16)
            } else {
                Tensor::cat(w_dns, 0)
            };

            let gate = cubek_safe_matmul_2d(x_in.clone(), w_g_cat).reshape([t, k + 1, e_ff]);
            let up = cubek_safe_matmul_2d(x_in, w_u_cat).reshape([t, k + 1, e_ff]);
            #[cfg(feature = "gpu-cuda")]
            let h = match crate::v4_cuda_kernels::try_fused_moe_weighted_swiglu(
                gate, up, weights, true,
            ) {
                Ok(out) => out,
                Err((gate, up, weights)) => {
                    let swiglu = match crate::v4_cuda_kernels::try_fused_swiglu(gate, up) {
                        Ok(out) => out,
                        Err((g, u)) => silu(g) * u,
                    };
                    let ones = Tensor::<B, 2>::ones([t, 1], (&device, DType::F32))
                        .set_require_grad(false);
                    let weights_all = Tensor::cat(vec![ones, weights], 1);
                    let weights_all = if run_bf16 {
                        weights_all.cast(FloatDType::BF16)
                    } else {
                        weights_all
                    };
                    swiglu * weights_all.unsqueeze_dim::<3>(2)
                }
            };
            #[cfg(not(feature = "gpu-cuda"))]
            let h = {
                // Keep `silu(gate) * up * weights` as Burn ops on WGPU so `burn-fusion` fuses
                // SwiGLU + routing weighting into a single pass (splitting at custom SwiGLU was ~1.00x / regressed).
                let swiglu = silu(gate) * up;
                let ones =
                    Tensor::<B, 2>::ones([t, 1], (&device, DType::F32)).set_require_grad(false);
                let weights_all = Tensor::cat(vec![ones, weights], 1);
                let weights_all = if run_bf16 {
                    weights_all.cast(FloatDType::BF16)
                } else {
                    weights_all
                };
                swiglu * weights_all.unsqueeze_dim::<3>(2)
            };
            let out = cubek_safe_matmul_2d(h.reshape([t, (k + 1) * e_ff]), w_d_cat);
            if use_bf16_amp && !out_bf16 {
                out.cast(FloatDType::F32)
            } else {
                out
            }
        } else {
            let y_shared = self.shared.forward_opts(x_in.clone(), s_ff, use_bf16_amp);
            #[cfg(feature = "gpu-cuda")]
            if crate::v4_moe_cuda::can_fused_moe_weighted_swiglu_interleaved::<B>(
                t,
                k,
                e_ff,
                k,
                false,
                x_in.dtype(),
            ) {
                let need_grad_leaf = self
                    .routed
                    .first()
                    .is_some_and(|e| e.gate_up.weight.val().is_require_grad());
                let mut w_gus = Vec::with_capacity(k);
                let mut w_dns = Vec::with_capacity(k);
                for expert in &self.routed {
                    w_gus.push(expert.gate_up.weight.val());
                    w_dns.push(expert.down.weight.val());
                }
                let w_gu_cat = if use_bf16_amp {
                    Tensor::cat(w_gus, 1).cast(FloatDType::BF16)
                } else {
                    Tensor::cat(w_gus, 1)
                };
                let w_d_cat = if use_bf16_amp {
                    Tensor::cat(w_dns, 0).cast(FloatDType::BF16)
                } else {
                    Tensor::cat(w_dns, 0)
                };
                let g_sk = if crate::v4_moe_cuda::split_k_moe_enabled() && need_grad_leaf {
                    choose_moe_split_k_groups(t, 8, 2048, x_in.dtype() == DType::BF16)
                } else {
                    1
                };
                let gu_out = if g_sk >= 2 {
                    cubek_safe_matmul_3d(
                        x_in.reshape([g_sk, t / g_sk, d]),
                        w_gu_cat.unsqueeze::<3>(),
                    )
                    .reshape([t, k, 2 * e_ff])
                } else {
                    cubek_safe_matmul_2d(x_in, w_gu_cat).reshape([t, k, 2 * e_ff])
                };
                let h = crate::v4_moe_cuda::try_fused_moe_weighted_swiglu_interleaved_routed(
                    gu_out, weights, false,
                )
                .expect("prevalidated interleaved moe weighted swiglu");
                let y_routed = if g_sk >= 2 {
                    cubek_safe_matmul_3d(
                        h.reshape([g_sk, t / g_sk, k * e_ff]),
                        w_d_cat.unsqueeze::<3>(),
                    )
                    .reshape([t, d])
                } else {
                    cubek_safe_matmul_2d(h.reshape([t, k * e_ff]), w_d_cat)
                };
                let y_routed = if use_bf16_amp {
                    y_routed.cast(FloatDType::F32)
                } else {
                    y_routed
                };
                let y_sum = y_shared + y_routed;
                return if use_bf16_amp && out_bf16 {
                    y_sum.cast(FloatDType::BF16)
                } else {
                    y_sum
                };
            }
            let mut w_gates = Vec::with_capacity(k);
            let mut w_ups = Vec::with_capacity(k);
            let mut w_dns = Vec::with_capacity(k);
            for expert in &self.routed {
                let gu = expert.gate_up.weight.val();
                w_gates.push(gu.clone().slice([0..d, 0..e_ff]));
                w_ups.push(gu.slice([0..d, e_ff..2 * e_ff]));
                w_dns.push(expert.down.weight.val());
            }
            let w_g_cat = if use_bf16_amp {
                Tensor::cat(w_gates, 1).cast(FloatDType::BF16)
            } else {
                Tensor::cat(w_gates, 1)
            };
            let w_u_cat = if use_bf16_amp {
                Tensor::cat(w_ups, 1).cast(FloatDType::BF16)
            } else {
                Tensor::cat(w_ups, 1)
            };
            let w_d_cat = if use_bf16_amp {
                Tensor::cat(w_dns, 0).cast(FloatDType::BF16)
            } else {
                Tensor::cat(w_dns, 0)
            };
            let gate = cubek_safe_matmul_2d(x_in.clone(), w_g_cat).reshape([t, k, e_ff]);
            let up = cubek_safe_matmul_2d(x_in, w_u_cat).reshape([t, k, e_ff]);
            #[cfg(feature = "gpu-cuda")]
            let h = match crate::v4_cuda_kernels::try_fused_moe_weighted_swiglu(
                gate, up, weights, false,
            ) {
                Ok(out) => out,
                Err((gate, up, weights)) => {
                    let swiglu = match crate::v4_cuda_kernels::try_fused_swiglu(gate, up) {
                        Ok(out) => out,
                        Err((g, u)) => silu(g) * u,
                    };
                    let w_routed = if run_bf16 {
                        weights.cast(FloatDType::BF16)
                    } else {
                        weights
                    };
                    swiglu * w_routed.unsqueeze_dim::<3>(2)
                }
            };
            #[cfg(not(feature = "gpu-cuda"))]
            let h = {
                let swiglu = silu(gate) * up;
                let w_routed = if run_bf16 {
                    weights.cast(FloatDType::BF16)
                } else {
                    weights
                };
                swiglu * w_routed.unsqueeze_dim::<3>(2)
            };
            let y_routed = cubek_safe_matmul_2d(h.reshape([t, k * e_ff]), w_d_cat);
            let y_routed = if use_bf16_amp {
                y_routed.cast(FloatDType::F32)
            } else {
                y_routed
            };
            let y_sum = y_shared + y_routed;
            if use_bf16_amp && out_bf16 {
                y_sum.cast(FloatDType::BF16)
            } else {
                y_sum
            }
        }
    }

    /// Differentiable MoE forward returning `(y: [B, N, D], expert_counts: Vec<u64>)`.
    ///
    /// Executes the entire forward pass on device via [`Self::forward_device`] and transfers only
    /// the `[K]` load-count vector to host at the end. For zero-sync multi-step GPU training,
    /// prefer [`Self::forward_device`] and sync accumulated counts via
    /// [`Self::apply_routing_bias_update_device`].
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        entity_mask: Option<&Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, Vec<u64>) {
        let [b, n, _] = x.dims();
        if b * n == 0 {
            return (
                ensure_backend_dtype(x).zeros_like(),
                vec![0u64; self.num_routed_experts],
            );
        }
        let (y, counts_dev) = self.forward_device(x, entity_mask);
        let counts_f = counts_dev
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("expert_counts_device to_vec");
        let expert_counts = counts_f
            .into_iter()
            .map(|v| v.max(0.0).round() as u64)
            .collect();
        (y, expert_counts)
    }

    /// Exports Burn `V4MoeFfn<B>` parameters to a zero-alloc FP32 `CpuV4MoeFfn` in one batched `Transaction`.
    pub fn to_cpu_moe_ffn(&self) -> CpuV4MoeFfn {
        let mut tx = Transaction::default()
            .register(self.router.weight.val())
            .register(
                self.router
                    .bias
                    .as_ref()
                    .expect("router must have bias")
                    .val(),
            )
            .register(self.shared.gate_up.weight.val())
            .register(self.shared.down.weight.val());
        for expert in &self.routed {
            tx = tx
                .register(expert.gate_up.weight.val())
                .register(expert.down.weight.val());
        }
        let mut datas = tx.execute().into_iter();
        let mut next_vec = || -> Vec<f32> {
            datas
                .next()
                .expect("missing tensor in V4MoeFfn transaction")
                .convert::<f32>()
                .to_vec::<f32>()
                .expect("tensor data to_vec::<f32>")
        };

        let router_w = next_vec();
        let router_bias = next_vec();
        let shared_gu = next_vec();
        let shared_dn = next_vec();
        let mut routed_vecs = Vec::with_capacity(self.num_routed_experts);
        for _ in 0..self.num_routed_experts {
            routed_vecs.push((next_vec(), next_vec()));
        }
        let routed_refs: Vec<(&[f32], &[f32])> = routed_vecs
            .iter()
            .map(|(gu, dn)| (gu.as_slice(), dn.as_slice()))
            .collect();

        CpuV4MoeFfn::from_parts(
            self.d_model,
            self.num_routed_experts,
            self.top_k,
            self.shared_d_ff,
            self.expert_d_ff,
            self.bias_update_rate,
            &router_w,
            &router_bias,
            &self.routing_bias,
            (&shared_gu, &shared_dn),
            &routed_refs,
        )
        .expect("V4MoeFfn::to_cpu_moe_ffn valid dimensions")
    }

    /// Exports Burn `V4MoeFfn<B>` directly to a quantized `W8/u7` `CpuV4VnniMoeFfn`.
    pub fn to_cpu_vnni_moe_ffn(&self) -> CpuV4VnniMoeFfn {
        self.to_cpu_moe_ffn().to_vnni()
    }

    fn register_in_tx(&self, mut tx: Transaction<B>) -> Transaction<B> {
        tx = tx
            .register(self.router.weight.val())
            .register(
                self.router
                    .bias
                    .as_ref()
                    .expect("router must have bias")
                    .val(),
            )
            .register(self.shared.gate_up.weight.val())
            .register(self.shared.down.weight.val());
        for expert in &self.routed {
            tx = tx
                .register(expert.gate_up.weight.val())
                .register(expert.down.weight.val());
        }
        tx
    }

    pub fn load_from_cpu_ffn(&self, cpu: &CpuV4MoeFfn, device: &B::Device) -> Self {
        let (router_w, router_bias, routing_bias, (s_gu, s_dn), routed_parts) =
            cpu.export_raw_parts();
        let router = Linear {
            weight: load_param_slice(&self.router.weight, &router_w, device),
            bias: Some(load_param_slice(
                self.router.bias.as_ref().expect("router bias"),
                &router_bias,
                device,
            )),
        };
        let shared = V4MoeExpertBurn {
            gate_up: Linear {
                weight: load_param_slice(&self.shared.gate_up.weight, &s_gu, device),
                bias: None,
            },
            down: Linear {
                weight: load_param_slice(&self.shared.down.weight, &s_dn, device),
                bias: None,
            },
        };
        let routed = self
            .routed
            .iter()
            .zip(routed_parts.iter())
            .map(|(dst, (gu, dn))| V4MoeExpertBurn {
                gate_up: Linear {
                    weight: load_param_slice(&dst.gate_up.weight, gu, device),
                    bias: None,
                },
                down: Linear {
                    weight: load_param_slice(&dst.down.weight, dn, device),
                    bias: None,
                },
            })
            .collect();
        Self {
            router,
            shared,
            routed,
            routing_bias,
            d_model: self.d_model,
            num_routed_experts: self.num_routed_experts,
            top_k: self.top_k,
            shared_d_ff: self.shared_d_ff,
            expert_d_ff: self.expert_d_ff,
            bias_update_rate: cpu.bias_update_rate(),
            amp_bf16: self.amp_bf16,
            amp_bf16_supported: bf16_amp_supported::<B>(device),
        }
    }
}

// ---------------------------------------------------------------------------
// Full-Trunk Sparse MoE Transformer: V4MoeTransformerBlock<B> & V4MoeModel<B>
// ---------------------------------------------------------------------------

#[inline]
fn register_linear<B: Backend>(tx: Transaction<B>, lin: &Linear<B>) -> Transaction<B> {
    tx.register(lin.weight.val())
        .register(lin.bias.as_ref().expect("bias").val())
}

fn load_param_slice<B: Backend, const D: usize>(
    param: &Param<Tensor<B, D>>,
    slice: &[f32],
    device: &B::Device,
) -> Param<Tensor<B, D>> {
    let old = param.val();
    let dims = old.dims();
    let req_grad = old.is_require_grad();
    let expected: usize = dims.iter().product();
    assert_eq!(slice.len(), expected, "param slice length mismatch");
    let tensor = Tensor::<B, D>::from_data(
        TensorData::new(slice.to_vec(), dims),
        (device, backend_float_dtype::<B>()),
    )
    .set_require_grad(req_grad);
    Param::initialized(param.id, tensor)
}

fn load_param_cursor<B: Backend, const D: usize>(
    param: &Param<Tensor<B, D>>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Param<Tensor<B, D>> {
    let count: usize = param.val().dims().iter().product();
    let slice = &flat[*cursor..*cursor + count];
    *cursor += count;
    load_param_slice(param, slice, device)
}

fn load_linear_nobias<B: Backend>(
    lin: &Linear<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Linear<B> {
    let mut out = lin.clone();
    out.weight = load_param_cursor(&lin.weight, flat, cursor, device);
    out
}

fn load_linear<B: Backend>(
    lin: &Linear<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Linear<B> {
    let mut out = lin.clone();
    out.weight = load_param_cursor(&lin.weight, flat, cursor, device);
    let b = lin.bias.as_ref().expect("bias");
    out.bias = Some(load_param_cursor(b, flat, cursor, device));
    out
}

fn load_rmsnorm<B: Backend>(
    rn: &V4RmsNorm<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> V4RmsNorm<B> {
    let mut out = rn.clone();
    out.gamma = load_param_cursor(&rn.gamma, flat, cursor, device);
    out
}

#[inline]
fn blend_smolgen_weights<B: Backend>(
    ab: Tensor<B, 2>,
    w1_l: Tensor<B, 3>,
    w2_l: Tensor<B, 3>,
    use_bf16: bool,
) -> Tensor<B, 3> {
    #[cfg(not(feature = "gpu-cuda"))]
    let _ = use_bf16;

    #[allow(unused_labels)]
    'smolgen_blend: {
        #[cfg(feature = "gpu-cuda")]
        let (ab, w1_l, w2_l) = if crate::v4_moe_cuda::w38b_smolgen_blend_enabled()
            && (use_bf16 || ab.dtype() == DType::BF16)
        {
            match crate::v4_policy_cuda::try_fused_smolgen_blend(ab, w1_l, w2_l) {
                Ok(we) => break 'smolgen_blend we,
                Err(args) => args,
            }
        } else {
            (ab, w1_l, w2_l)
        };
        #[cfg(feature = "gpu-wgpu")]
        let (ab, w1_l, w2_l) =
            match crate::v4_wgpu_kernels::try_wgpu_fused_smolgen_blend(ab, w1_l, w2_l) {
                Ok(we) => break 'smolgen_blend we,
                Err(args) => args,
            };
        let [b, _] = ab.dims();
        let [_, n_heads, _] = w1_l.dims();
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

/// One Pre-RMSNorm Sparse MoE Transformer block: Goal-FiLM + 2D PairBias (with optional
/// Variable-`N` Smolgen) Self-Attention + Goal-FiLM + device-resident [`V4MoeFfn`].
#[derive(Module, Debug)]
pub struct V4MoeTransformerBlock<B: Backend> {
    pub norm1: V4RmsNorm<B>,
    pub qkv: Linear<B>,
    pub o_proj: Linear<B>,
    pub norm2: V4RmsNorm<B>,
    pub moe: V4MoeFfn<B>,
    pub smolgen_proj: Option<Linear<B>>,
    /// When `true`, enables dynamic-dtype BF16 AMP on accelerated FP32 backends. Defaults to `false`.
    #[module(skip)]
    pub amp_bf16: bool,
    #[module(skip)]
    amp_bf16_supported: bool,
}

impl<B: Backend> V4MoeTransformerBlock<B> {
    pub fn new(cfg: &V4MoeConfig, device: &B::Device) -> Result<Self, String> {
        cfg.validate()?;
        let base = &cfg.base;
        let d = base.d_model;
        let smolgen_proj = if base.has_smolgen {
            Some(zero_init_linear(d, 2 * base.n_heads, device))
        } else {
            None
        };
        let moe = V4MoeFfn::new(cfg, device)?;
        Ok(Self {
            norm1: V4RmsNorm::new(d, device),
            qkv: init_linear(LinearConfig::new(d, 3 * d).with_bias(false), device),
            o_proj: init_linear(LinearConfig::new(d, d).with_bias(false), device),
            norm2: V4RmsNorm::new(d, device),
            moe,
            smolgen_proj,
            amp_bf16: false,
            amp_bf16_supported: bf16_amp_supported::<B>(device),
        })
    }

    #[inline]
    pub fn with_amp_bf16(mut self, enabled: bool) -> Self {
        self.set_amp_bf16(enabled);
        self
    }

    #[inline]
    pub fn set_amp_bf16(&mut self, enabled: bool) {
        self.amp_bf16 = enabled;
        self.moe.set_amp_bf16(enabled);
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
    fn smolgen_pair_bias_factorized(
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
        let ab = linear_forward_2d(sg, h0, false, false);
        let w_eff = blend_smolgen_weights(ab, w1_l, w2_l, use_bf16_gemm);

        if n == 1 {
            let ind = if indicator.dtype() != w_eff.dtype() {
                indicator.clone().cast(dtype_to_float_dtype(w_eff.dtype()))
            } else {
                indicator.clone()
            };
            (w_eff * ind)
                .sum_dim(2)
                .reshape([b, n_heads, 1, 1])
        } else if n_heads == 1 {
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
            let mut out = cubek_safe_matmul_3d(ind_bf, w_bf);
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
                cubek_safe_matmul_3d(ind, Tensor::cat(vec![w_t, zeros], 2))
            } else {
                cubek_safe_matmul_3d(ind, w_t)
            };
            if pad_h > n_heads {
                out = out.slice([0..b, 0..(n * n), 0..n_heads]);
            }
            out.swap_dims(1, 2).reshape([b, n_heads, n, n])
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_eff_pair_bias(
        &self,
        x: Tensor<B, 3>,
        h: Tensor<B, 3>,
        entity_mask: &Tensor<B, 2>,
        n_heads: usize,
        eff_pair_bias: Tensor<B, 4>,
        pad_penalty: Tensor<B, 4>,
        film_ffn: Option<Tensor<B, 2>>,
        use_bf16: bool,
        ffn_out_bf16: bool,
        #[cfg(feature = "gpu-cuda")] prepared: Option<&V4MoePreparedLayerWeights<B>>,
    ) -> (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 1>) {
        let [b, n, d] = x.dims();
        let head_dim = d / n_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let bh = b * n_heads;
        let keep_res_bf16 = can_fuse_res_out_bf16::<B>(b, n, d, use_bf16);

        let [q_raw, k_raw, v_raw] =
            linear_split_3d_impl::<B, 3>(&self.qkv, h, false, use_bf16, use_bf16, d);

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
            let qk_f32 = cubek_safe_matmul_3d_unfused(q, k_t).cast(FloatDType::F32);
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
            cubek_safe_matmul_3d_unfused(attn_f32.cast(FloatDType::BF16), v)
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
                    let qk = cubek_safe_matmul_3d_unfused(q, k_t);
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
                    cubek_safe_matmul_3d_unfused(attn, v)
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
                let qk = cubek_safe_matmul_3d(q, k_t);
                let scores = qk.reshape([b, n_heads, n, n]) * scale + eff_pair_bias + pad_penalty;
                let attn = softmax_f32(scores, 3).reshape([bh, n, n]);
                cubek_safe_matmul_3d(attn, v)
                    .reshape([b, n_heads, n, head_dim])
                    .swap_dims(1, 2)
                    .reshape([b, n, d])
            };
            ctx
        };

        let o_out = linear_forward_3d_impl(&self.o_proj, ctx, false, use_bf16, keep_res_bf16);

        // 2. Fused ResidualAdd + Pre-RMSNorm (+ optional Goal-FiLM) -> Zero-host-sync Sparse MoE FFN
        // Keep `h2` in FP32 under AMP-BF16 so the MoE router runs strictly in FP32.
        let (x_mid, h2) = apply_res_rmsnorm_film(&self.norm2, x, o_out, film_ffn, false);
        #[cfg(feature = "gpu-cuda")]
        let (ffn_out, counts_dev) = self.moe.forward_device_opts_prepared(
            h2,
            Some(entity_mask),
            use_bf16,
            ffn_out_bf16 && keep_res_bf16,
            prepared,
        );
        #[cfg(not(feature = "gpu-cuda"))]
        let (ffn_out, counts_dev) = self.moe.forward_device_opts(
            h2,
            Some(entity_mask),
            use_bf16,
            ffn_out_bf16 && keep_res_bf16,
        );
        (x_mid, ffn_out, counts_dev)
    }

    /// Wave 28 + Wave 31B + Wave 36A zero-materialization block forward: fuses static or Smolgen
    /// `w_eff: [1 or B, H, pb]` and `pair_codes: [B, N, N]` directly inside FlashAttention
    /// (`N <= 64, hd == 32, pb <= 64`) using Wave 35B packed QKV (with split fallback), followed by
    /// fused Residual+RMSNorm+FiLM and zero-host-sync [`V4MoeFfn`].
    #[cfg(feature = "gpu-cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_with_fused_pair_bias(
        &self,
        x: Tensor<B, 3>,
        h: Tensor<B, 3>,
        entity_mask: &Tensor<B, 2>,
        n_heads: usize,
        pair_codes: &Tensor<B, 3, Int>,
        w_eff: Tensor<B, 3>,
        is_tactical: bool,
        pad_penalty_2d: &Tensor<B, 2>,
        film_ffn: Option<Tensor<B, 2>>,
        use_bf16: bool,
        ffn_out_bf16: bool,
        prepared: Option<&V4MoePreparedLayerWeights<B>>,
    ) -> (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 1>) {
        let [b, n, d] = x.dims();
        let head_dim = d / n_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let keep_res_bf16 = can_fuse_res_out_bf16::<B>(b, n, d, use_bf16);

        let ctx = if crate::v4_cuda_kernels::wave35b_packed_qkv_enabled()
            && crate::v4_moe_cuda::w36a_packed_qkv_enabled()
        {
            let qkv = linear_forward_3d_impl(&self.qkv, h, false, use_bf16, use_bf16);
            crate::v4_cuda_kernels::try_fused_flash_pair_bias_attn_packed_qkv(
                qkv,
                pair_codes.clone(),
                w_eff,
                pad_penalty_2d.clone(),
                scale,
                n_heads,
                is_tactical,
            )
            .expect("forward_with_fused_pair_bias prevalidated by can_fused_flash_pair_bias")
        } else {
            let [q_raw, k_raw, v_raw] =
                linear_split_3d_impl::<B, 3>(&self.qkv, h, false, use_bf16, use_bf16, d);
            crate::v4_cuda_kernels::try_fused_flash_pair_bias_attn_bnhd(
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
            .expect("forward_with_fused_pair_bias prevalidated by can_fused_flash_pair_bias")
        };
        let o_out = linear_forward_3d_impl(&self.o_proj, ctx, false, use_bf16, keep_res_bf16);

        // Keep `h2` in FP32 under AMP-BF16 so the MoE router runs strictly in FP32.
        let (x_mid, h2) = apply_res_rmsnorm_film(&self.norm2, x, o_out, film_ffn, false);
        let (ffn_out, counts_dev) = self.moe.forward_device_opts_prepared(
            h2,
            Some(entity_mask),
            use_bf16,
            ffn_out_bf16 && keep_res_bf16,
            prepared,
        );
        (x_mid, ffn_out, counts_dev)
    }

    /// Wave 39B portable WGPU zero-materialization block forward: fuses static or Smolgen
    /// `w_eff: [1 or B, H, pb]` and `pair_codes: [B, N, N]` directly inside Wave 38A packed-QKV
    /// FP32 FlashAttention (`N <= 64, hd == 32, pb <= 64`), followed by Wave 35A fused
    /// Residual+RMSNorm+FiLM and zero-host-sync [`V4MoeFfn`].
    #[cfg(feature = "gpu-wgpu")]
    #[allow(clippy::too_many_arguments)]
    fn forward_with_wgpu_fused_pair_bias(
        &self,
        x: Tensor<B, 3>,
        h: Tensor<B, 3>,
        entity_mask: &Tensor<B, 2>,
        n_heads: usize,
        pair_codes: &Tensor<B, 3, Int>,
        w_eff: Tensor<B, 3>,
        is_tactical: bool,
        pad_penalty_2d: &Tensor<B, 2>,
        film_ffn: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 1>) {
        let [_, _, d] = x.dims();
        let head_dim = d / n_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let qkv = linear_forward_3d_impl(&self.qkv, h, false, false, false);
        let ctx = crate::v4_wgpu_kernels::try_wgpu_fused_flash_pair_bias_attn_packed_qkv(
            qkv,
            pair_codes.clone(),
            w_eff,
            pad_penalty_2d.clone(),
            scale,
            n_heads,
            is_tactical,
        )
        .expect(
            "forward_with_wgpu_fused_pair_bias prevalidated by can_wgpu_fused_flash_pair_bias",
        );
        let o_out = linear_forward_3d_impl(&self.o_proj, ctx, false, false, false);

        let (x_mid, h2) = apply_res_rmsnorm_film(&self.norm2, x, o_out, film_ffn, false);
        let (ffn_out, counts_dev) =
            self.moe.forward_device_opts(h2, Some(entity_mask), false, false);
        (x_mid, ffn_out, counts_dev)
    }
}

/// End-to-end Burn 0.21 GPU/NdArray Sparse MoE Transformer (`V4Model` encoder, FiLM,
/// PairBias/Smolgen attention, value head, policy/Q cross-attention head, and per-layer
/// zero-host-sync [`V4MoeFfn`]). Works seamlessly with [`crate::V4FusedAdamW`].
#[derive(Module, Debug)]
pub struct V4MoeModel<B: Backend> {
    #[module(skip)]
    pub config: V4MoeConfig,
    /// When `true`, enables dynamic-dtype BF16 AMP on accelerated FP32 backends (auto-disabled
    /// when BF16 MMA is unavailable, e.g. `NdArray`). Defaults to `false`.
    #[module(skip)]
    pub amp_bf16: bool,
    #[module(skip)]
    amp_bf16_supported: bool,

    pub enc_linear: Linear<B>,
    pub film_proj: Option<Linear<B>>,
    pub pair_table: Param<Tensor<B, 3>>,
    pub pair_table_dyn: Option<Param<Tensor<B, 3>>>,
    pub(crate) tactical_pair_lut: Option<Tensor<B, 2>>,
    pub layers: Vec<V4MoeTransformerBlock<B>>,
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

    /// Training-only per-entity survival auxiliary head (`d_model -> 3`). Excluded from `.cbin` v6.
    pub survival_head: Linear<B>,
}

impl<B: Backend> V4MoeModel<B> {
    pub fn new(config: V4MoeConfig, device: &B::Device) -> Result<Self, String> {
        config.validate()?;
        let base = &config.base;
        let d = base.d_model;
        let d_pol = base.d_pol;

        let film_proj = if base.goal_dim > 0 {
            Some(zero_init_linear(base.goal_dim, base.film_out_dim(), device))
        } else {
            None
        };
        let pair_table = Param::from_tensor(Tensor::zeros(
            [base.n_layers, base.n_heads, base.pair_buckets],
            (device, backend_float_dtype::<B>()),
        ));
        let pair_table_dyn = if base.has_smolgen {
            Some(Param::from_tensor(Tensor::zeros(
                [base.n_layers, base.n_heads, base.pair_buckets],
                (device, backend_float_dtype::<B>()),
            )))
        } else {
            None
        };
        let tactical_pair_lut =
            (base.pair_buckets == PAIR_BUCKETS_TACTICAL).then(|| build_tactical_pair_lut(device));

        let mut layers = Vec::with_capacity(base.n_layers);
        for _ in 0..base.n_layers {
            layers.push(V4MoeTransformerBlock::new(&config, device)?);
        }

        Ok(Self {
            config,
            amp_bf16: false,
            amp_bf16_supported: bf16_amp_supported::<B>(device),
            enc_linear: init_linear(
                LinearConfig::new(base.entity_dim, d).with_bias(false),
                device,
            ),
            film_proj,
            pair_table,
            pair_table_dyn,
            tactical_pair_lut,
            layers,
            final_norm: V4RmsNorm::new(d, device),
            val_fc1: init_linear(LinearConfig::new(d, d), device),
            val_fc2: init_linear(LinearConfig::new(d, base.val_out_dim()), device),
            act_proj: init_linear(LinearConfig::new(base.action_dim, d_pol), device),
            actor_proj: init_linear(LinearConfig::new(d, d_pol).with_bias(false), device),
            target_proj: init_linear(LinearConfig::new(d, d_pol).with_bias(false), device),
            pol_k: init_linear(LinearConfig::new(d, d_pol).with_bias(false), device),
            pol_v: init_linear(LinearConfig::new(d, d_pol).with_bias(false), device),
            pol_o: init_linear(LinearConfig::new(d_pol, d_pol), device),
            pol_fc1: init_linear(LinearConfig::new(d_pol, d_pol), device),
            pol_fc2: init_linear(LinearConfig::new(d_pol, 2), device),
            survival_head: init_linear(LinearConfig::new(d, 3), device),
        })
    }

    /// Enables or disables dynamic-dtype BF16 AMP in builder style (propagates to all blocks & MoE FFNs).
    #[inline]
    pub fn with_amp_bf16(mut self, enabled: bool) -> Self {
        self.set_amp_bf16(enabled);
        self
    }

    /// Enables or disables dynamic-dtype BF16 AMP in-place (propagates to all blocks & MoE FFNs).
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

    /// Returns whether BF16 AMP casting is actually active (`amp_bf16` on an FP32 backend whose
    /// device supports hardware-accelerated BF16 MMA).
    #[inline]
    pub const fn amp_bf16_active(&self) -> bool {
        self.amp_bf16 && self.amp_bf16_supported
    }

    fn build_pair_indicator(&self, pair_codes: Tensor<B, 3, Int>) -> Tensor<B, 2> {
        let [b, n, _] = pair_codes.dims();
        let pb = self.config.base.pair_buckets;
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

    fn gather_static_pair_biases(&self, pair_codes: Tensor<B, 3, Int>) -> Tensor<B, 5> {
        let [b, n, _] = pair_codes.dims();
        let base = &self.config.base;
        let l = base.n_layers;
        let h = base.n_heads;
        let pb = base.pair_buckets;
        let lh = l * h;
        let bnn = b * n * n;
        let device = pair_codes.device();

        let indicator = self.build_pair_indicator(pair_codes);
        let g = choose_split_k_groups(b, bnn);
        let use_bf16_pb = self.amp_bf16_active();
        let pt1_t = self.pair_table.val().reshape([lh, pb]).swap_dims(0, 1);
        let pad_lh = lh.div_ceil(16) * 16;

        let split_matmul = |ind: Tensor<B, 2>, w: Tensor<B, 2>, cols: usize| {
            if use_bf16_pb {
                let ind_bf = ind.cast(FloatDType::BF16);
                let w_bf = w.cast(FloatDType::BF16);
                if g >= 2 {
                    cubek_safe_matmul_3d(ind_bf.reshape([g, bnn / g, pb]), w_bf.unsqueeze::<3>())
                        .cast(FloatDType::F32)
                        .reshape([bnn, cols])
                } else {
                    cubek_safe_matmul_2d(ind_bf, w_bf).cast(FloatDType::F32)
                }
            } else if g >= 2 {
                cubek_safe_matmul_3d(ind.reshape([g, bnn / g, pb]), w.unsqueeze::<3>())
                    .reshape([bnn, cols])
            } else {
                cubek_safe_matmul_2d(ind, w)
            }
        };

        let out_flat = if pad_lh > lh {
            let zeros = Tensor::<B, 2>::zeros(
                [pb, pad_lh - lh],
                (&device, backend_float_dtype::<B>()),
            );
            let pt_padded = Tensor::cat(vec![pt1_t, zeros], 1);
            split_matmul(indicator, pt_padded, pad_lh).slice([0..bnn, 0..lh])
        } else {
            split_matmul(indicator, pt1_t, lh)
        };
        out_flat
            .reshape([b, n, n, l, h])
            .permute([3, 0, 4, 1, 2])
    }

    #[inline]
    fn extract_row0(x: &Tensor<B, 3>) -> Tensor<B, 2> {
        #[cfg(feature = "gpu-cuda")]
        {
            let fused = if crate::v4_moe_cuda::w38b_row0_enabled() {
                crate::v4_policy_cuda::try_fused_extract_row0(x.clone())
            } else {
                Err(x.clone())
            };
            if let Ok(h0) = fused {
                return h0;
            }
        }
        #[cfg(feature = "gpu-wgpu")]
        if let Ok(h0) = crate::v4_wgpu_kernels::try_wgpu_fused_extract_row0(x.clone()) {
            return h0;
        }
        let [b, _, d] = x.dims();
        x.clone().slice([0..b, 0..1, 0..d]).reshape([b, d])
    }

    /// Wave 28 fused in-kernel PairBias trunk (`N <= 64, head_dim == 32, pb <= 64` on CUDA):
    /// skips `build_pair_indicator`, `gather_static_pair_biases`, and `indicator @ w_eff`,
    /// keeping only `[B, N, N]` `i32` `pair_codes` + per-layer `[1 or B, H, pb]` `w_eff` in SRAM.
    #[cfg(feature = "gpu-cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_trunk_fused_pair_bias(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pad_penalty_2d: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
        prepared_layers: Option<&[V4MoePreparedLayerWeights<B>]>,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 1>>) {
        let [b, _, _] = entities.dims();
        let base = &self.config.base;
        let d = base.d_model;
        let n_heads = base.n_heads;
        let pb = base.pair_buckets;
        let is_tactical = pb == PAIR_BUCKETS_TACTICAL;
        let use_bf16 = self.amp_bf16_active();

        let pt1 = self.pair_table.val();
        let pt2 = self.pair_table_dyn.as_ref().map(|p| p.val());

        let mut x = linear_forward_3d(&self.enc_linear, entities, false, use_bf16);

        let all_film = match (&self.film_proj, goal) {
            (Some(fp), Some(g)) => Some(linear_forward_2d(fp, g, false, false)),
            _ => None,
        };

        let mut layer_counts = Vec::with_capacity(self.layers.len());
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
                    let ab = linear_forward_2d(sg, h0, false, false);
                    blend_smolgen_weights(ab, w1_l, w2_l, use_bf16)
                }
                _ => w1_l,
            };
            let (x_mid, ffn_out, cnt) = layer.forward_with_fused_pair_bias(
                x,
                h1,
                &entity_mask,
                n_heads,
                &pair_codes,
                w_eff,
                is_tactical,
                &pad_penalty_2d,
                film_ffn,
                use_bf16,
                true,
                prepared_layers.map(|pl| &pl[l_idx]),
            );
            x = x_mid;
            pending_ffn = Some(ffn_out);
            layer_counts.push(cnt);
        }

        let tokens = match pending_ffn {
            Some(ffn_last) => apply_res_rmsnorm_only(&self.final_norm, x, ffn_last),
            None => self.final_norm.forward(x),
        };
        (tokens, layer_counts)
    }

    /// Wave 39B portable WGPU fused in-kernel PairBias trunk (`N <= 64, head_dim == 32, pb <= 64`):
    /// skips `build_pair_indicator`, `gather_static_pair_biases`, and `indicator @ w_eff`,
    /// keeping only `[B, N, N]` `i32` `pair_codes` + per-layer `[1 or B, H, pb]` `w_eff` in SMEM.
    #[cfg(feature = "gpu-wgpu")]
    #[allow(clippy::too_many_arguments)]
    fn forward_trunk_wgpu_fused_pair_bias(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pad_penalty_2d: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 1>>) {
        let [b, _, _] = entities.dims();
        let base = &self.config.base;
        let d = base.d_model;
        let n_heads = base.n_heads;
        let pb = base.pair_buckets;
        let is_tactical = pb == PAIR_BUCKETS_TACTICAL;

        let pt1 = self.pair_table.val();
        let pt2 = self.pair_table_dyn.as_ref().map(|p| p.val());

        let mut x = linear_forward_3d(&self.enc_linear, entities, false, false);

        let all_film = match (&self.film_proj, goal) {
            (Some(fp), Some(g)) => Some(linear_forward_2d(fp, g, false, false)),
            _ => None,
        };

        let mut layer_counts = Vec::with_capacity(self.layers.len());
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
                    apply_res_rmsnorm_film(&layer.norm1, x, prev_ffn, film_attn, false);
                x = x_next;
                h
            } else {
                apply_rmsnorm_film(&layer.norm1, x.clone(), film_attn, false)
            };

            let w1_l = pt1.clone().slice([l_idx..(l_idx + 1), 0..n_heads, 0..pb]);
            let w_eff = match (&layer.smolgen_proj, &pt2) {
                (Some(sg), Some(pt2_t)) => {
                    let w2_l = pt2_t.clone().slice([l_idx..(l_idx + 1), 0..n_heads, 0..pb]);
                    let h0 = Self::extract_row0(&x);
                    let ab = linear_forward_2d(sg, h0, false, false);
                    blend_smolgen_weights(ab, w1_l, w2_l, false)
                }
                _ => w1_l,
            };
            let (x_mid, ffn_out, cnt) = layer.forward_with_wgpu_fused_pair_bias(
                x,
                h1,
                &entity_mask,
                n_heads,
                &pair_codes,
                w_eff,
                is_tactical,
                &pad_penalty_2d,
                film_ffn,
            );
            x = x_mid;
            pending_ffn = Some(ffn_out);
            layer_counts.push(cnt);
        }

        let tokens = match pending_ffn {
            Some(ffn_last) => apply_res_rmsnorm_only(&self.final_norm, x, ffn_last),
            None => self.final_norm.forward(x),
        };
        (tokens, layer_counts)
    }

    /// 100% device-resident Sparse MoE Transformer trunk returning
    /// `(tokens: [B, N, d_model], layer_counts: Vec<Tensor<B, 1>>)` with **zero host syncs**.
    ///
    /// Each `layer_counts[l]` has shape `[K]` (untracked exact integer counts in FP32) and can be
    /// accumulated on GPU across `N` steps before calling [`Self::apply_routing_bias_updates_device`].
    pub fn forward_trunk_with_counts(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 1>>) {
        self.forward_trunk_with_counts_impl(
            entities,
            entity_mask,
            pair_codes,
            goal,
            #[cfg(feature = "gpu-cuda")]
            None,
        )
    }

    fn forward_trunk_with_counts_impl(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
        #[cfg(feature = "gpu-cuda")] prepared_layers: Option<&[V4MoePreparedLayerWeights<B>]>,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 1>>) {
        let entity_mask = ensure_backend_dtype(entity_mask);
        let pad_penalty_2d = (entity_mask.clone().neg() + 1.0) * (-1e9f32);
        self.forward_trunk_with_counts_pad_impl(
            entities,
            entity_mask,
            pad_penalty_2d,
            pair_codes,
            goal,
            #[cfg(feature = "gpu-cuda")]
            prepared_layers,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_trunk_with_counts_pad_impl(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pad_penalty_2d: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
        #[cfg(feature = "gpu-cuda")] prepared_layers: Option<&[V4MoePreparedLayerWeights<B>]>,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 1>>) {
        let entities = ensure_backend_dtype(entities);
        let goal = goal.map(ensure_backend_dtype);

        #[cfg(feature = "gpu-cuda")]
        {
            let [b, n, _] = entities.dims();
            let base = &self.config.base;
            let head_dim = base.d_model / base.n_heads;
            let use_bf16 = self.amp_bf16_active();
            if crate::v4_cuda_kernels::can_fused_flash_pair_bias::<B>(
                b,
                n,
                base.n_heads,
                head_dim,
                base.pair_buckets,
                use_bf16,
            ) {
                return self.forward_trunk_fused_pair_bias(
                    entities,
                    entity_mask,
                    pad_penalty_2d,
                    pair_codes,
                    goal,
                    prepared_layers,
                );
            }
        }

        #[cfg(feature = "gpu-wgpu")]
        {
            let [b, n, _] = entities.dims();
            let base = &self.config.base;
            let head_dim = base.d_model / base.n_heads;
            if wgpu_moe_flash_pair_bias_enabled()
                && entities.dtype() == DType::F32
                && pad_penalty_2d.dtype() == DType::F32
                && pair_codes.dtype() == DType::I32
                && crate::v4_wgpu_kernels::can_wgpu_fused_flash_pair_bias::<B>(
                    &entities.device(),
                    b,
                    n,
                    base.n_heads,
                    head_dim,
                    base.pair_buckets,
                )
            {
                return self.forward_trunk_wgpu_fused_pair_bias(
                    entities,
                    entity_mask,
                    pad_penalty_2d,
                    pair_codes,
                    goal,
                );
            }
        }

        let [b, n, _] = entities.dims();
        let base = &self.config.base;
        let d = base.d_model;
        let n_heads = base.n_heads;
        let pb = base.pair_buckets;
        let use_bf16 = self.amp_bf16_active();

        let mut x = linear_forward_3d(&self.enc_linear, entities, false, use_bf16);
        let pad_penalty = pad_penalty_2d.reshape([b, 1, 1, n]);
        let all_film = match (&self.film_proj, goal) {
            (Some(fp), Some(g)) => Some(linear_forward_2d(fp, g, false, false)),
            _ => None,
        };

        let mut layer_counts = Vec::with_capacity(self.layers.len());
        let mut pending_ffn: Option<Tensor<B, 3>> = None;

        if let Some(ref pt_dyn) = self.pair_table_dyn {
            let indicator = self.build_pair_indicator(pair_codes).reshape([b, n * n, pb]);
            let indicator = if use_bf16 {
                indicator.cast(FloatDType::BF16)
            } else {
                indicator
            };
            let pt1 = self.pair_table.val();
            let pt2 = pt_dyn.val();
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
                let eff_pb = layer.smolgen_pair_bias_factorized(
                    h0,
                    n,
                    n_heads,
                    &indicator,
                    w1_l,
                    w2_l,
                    use_bf16,
                );
                let (x_mid, ffn_out, cnt) = layer.forward_with_eff_pair_bias(
                    x,
                    h1,
                    &entity_mask,
                    n_heads,
                    eff_pb,
                    pad_penalty.clone(),
                    film_ffn,
                    use_bf16,
                    true,
                    #[cfg(feature = "gpu-cuda")]
                    prepared_layers.map(|pl| &pl[l_idx]),
                );
                x = x_mid;
                pending_ffn = Some(ffn_out);
                layer_counts.push(cnt);
            }
        } else {
            let all_pb = self.gather_static_pair_biases(pair_codes);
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

                let pb_l = all_pb
                    .clone()
                    .slice([l_idx..(l_idx + 1), 0..b, 0..n_heads, 0..n, 0..n])
                    .reshape([b, n_heads, n, n]);
                let (x_mid, ffn_out, cnt) = layer.forward_with_eff_pair_bias(
                    x,
                    h1,
                    &entity_mask,
                    n_heads,
                    pb_l,
                    pad_penalty.clone(),
                    film_ffn,
                    use_bf16,
                    true,
                    #[cfg(feature = "gpu-cuda")]
                    prepared_layers.map(|pl| &pl[l_idx]),
                );
                x = x_mid;
                pending_ffn = Some(ffn_out);
                layer_counts.push(cnt);
            }
        }

        let tokens = match pending_ffn {
            Some(ffn_last) => apply_res_rmsnorm_only(&self.final_norm, x, ffn_last),
            None => self.final_norm.forward(x),
        };
        (tokens, layer_counts)
    }

    pub fn forward_survival(&self, tokens: Tensor<B, 3>) -> Tensor<B, 3> {
        linear_forward_3d(&self.survival_head, tokens, false, false)
    }

    pub fn forward_value(&self, tokens: &Tensor<B, 3>) -> V4ValueOutput<B> {
        let [b, _, _] = tokens.dims();
        let base = &self.config.base;
        let h0 = Self::extract_row0(tokens);
        let h = silu(linear_forward_2d(
            &self.val_fc1,
            h0,
            false,
            self.amp_bf16_active(),
        ));
        let raw = linear_forward_2d(&self.val_fc2, h, false, false);

        let hl_bins = base.hl_bins;
        let aux_p = base.aux_probs;
        let aux_s = base.aux_scalars;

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
        let base = &self.config.base;
        let d_pol = base.d_pol;
        let n_pol_heads = base.n_pol_heads;
        let pol_head_dim = base.pol_head_dim();
        let device = tokens.device();
        let use_bf16 = self.amp_bf16_active();

        let actions = ensure_backend_dtype(actions);

        let [actor_e, target_e, pol_k_raw, pol_v_raw] = linear_multi_3d_impl(
            [&self.actor_proj, &self.target_proj, &self.pol_k, &self.pol_v],
            tokens.clone(),
            false,
            use_bf16,
            use_bf16,
        );
        let act_e = linear_forward_3d(&self.act_proj, actions, false, use_bf16);

        #[allow(unused_labels)]
        let q_a = 'gather: {
            #[cfg(feature = "gpu-cuda")]
            let (act_e, actor_e, target_e, actor_idx, target_idx) =
                if crate::v4_moe_cuda::w38b_gather_enabled() {
                    match crate::v4_policy_cuda::try_fused_gather_pair_add(
                        act_e, actor_e, target_e, actor_idx, target_idx,
                    ) {
                        Ok(q) => break 'gather q,
                        Err(args) => args,
                    }
                } else {
                    (act_e, actor_e, target_e, actor_idx, target_idx)
                };
            #[cfg(feature = "gpu-wgpu")]
            let (act_e, actor_e, target_e, actor_idx, target_idx) =
                match crate::v4_wgpu_kernels::try_wgpu_fused_gather_pair_add(
                    act_e, actor_e, target_e, actor_idx, target_idx,
                ) {
                    Ok(q) => break 'gather q,
                    Err(args) => args,
                };
            let n_range =
                Tensor::<B, 1, Int>::arange(0..n as i64, &device).reshape([1, 1, n]);
            let actor_oh = ensure_backend_dtype(
                actor_idx.reshape([b, a, 1]).equal(n_range.clone()).float(),
            );
            let target_oh =
                ensure_backend_dtype(target_idx.reshape([b, a, 1]).equal(n_range).float());
            let (g_actor, g_target) = if use_bf16 {
                (
                    cubek_safe_matmul_3d_unfused(actor_oh.cast(FloatDType::BF16), actor_e)
                        .cast(FloatDType::F32),
                    cubek_safe_matmul_3d_unfused(target_oh.cast(FloatDType::BF16), target_e)
                        .cast(FloatDType::F32),
                )
            } else {
                (
                    cubek_safe_matmul_3d_unfused(actor_oh, actor_e),
                    cubek_safe_matmul_3d_unfused(target_oh, target_e),
                )
            };
            act_e + g_actor + g_target
        };

        let scale = 1.0f32 / (pol_head_dim as f32).sqrt();

        #[allow(unused_labels)]
        let ctx = 'xattn: {
            #[cfg(feature = "gpu-cuda")]
            let (pol_k_raw, pol_v_raw, pad_penalty_2d) =
                if crate::v4_moe_cuda::w38b_xattn_enabled() {
                    match crate::v4_policy_cuda::try_fused_policy_cross_attn(
                        q_a.clone(),
                        pol_k_raw,
                        pol_v_raw,
                        pad_penalty_2d,
                        scale,
                        n_pol_heads,
                    ) {
                        Ok(c) => break 'xattn c,
                        Err((_, k, v, p)) => (k, v, p),
                    }
                } else {
                    (pol_k_raw, pol_v_raw, pad_penalty_2d)
                };
            #[cfg(feature = "gpu-wgpu")]
            let (pol_k_raw, pol_v_raw, pad_penalty_2d) =
                match crate::v4_wgpu_kernels::try_wgpu_fused_policy_cross_attn(
                    q_a.clone(),
                    pol_k_raw,
                    pol_v_raw,
                    pad_penalty_2d,
                    scale,
                    n_pol_heads,
                ) {
                    Ok(c) => break 'xattn c,
                    Err((_, k, v, p)) => (k, v, p),
                };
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
                let qk_f32 = cubek_safe_matmul_3d_unfused(q_h, k_t).cast(FloatDType::F32);
                #[cfg(feature = "gpu-cuda")]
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
                #[cfg(not(feature = "gpu-cuda"))]
                let attn_f32 = {
                    let scores = qk_f32.reshape([b, n_pol_heads, a, n]) * scale
                        + pad_penalty_2d.reshape([b, 1, 1, n]);
                    softmax(scores, 3).reshape([bh, a, n])
                };
                cubek_safe_matmul_3d_unfused(attn_f32.cast(FloatDType::BF16), v)
                    .reshape([b, n_pol_heads, a, pol_head_dim])
                    .swap_dims(1, 2)
                    .reshape([b, a, d_pol])
            } else {
                let q_h = q_a
                    .clone()
                    .reshape([b, a, n_pol_heads, pol_head_dim])
                    .swap_dims(1, 2)
                    .reshape([bh, a, pol_head_dim]);
                let qk = cubek_safe_matmul_3d_unfused(q_h, k_t);
                #[cfg(feature = "gpu-cuda")]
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
                #[cfg(not(feature = "gpu-cuda"))]
                let attn = {
                    let scores = qk.reshape([b, n_pol_heads, a, n]) * scale
                        + pad_penalty_2d.reshape([b, 1, 1, n]);
                    softmax_f32(scores, 3).reshape([bh, a, n])
                };
                cubek_safe_matmul_3d_unfused(attn, v)
                    .reshape([b, n_pol_heads, a, pol_head_dim])
                    .swap_dims(1, 2)
                    .reshape([b, a, d_pol])
            }
        };

        let res = q_a + linear_forward_3d(&self.pol_o, ctx, false, use_bf16);
        let h = silu(linear_forward_3d(&self.pol_fc1, res, false, use_bf16));
        let out = linear_forward_3d(&self.pol_fc2, h, false, false);

        let policy_logits = out.clone().slice([0..b, 0..a, 0..1]).reshape([b, a]);
        let sibling_q = out.slice([0..b, 0..a, 1..2]).reshape([b, a]);
        V4PolicyQOutput {
            policy_logits,
            sibling_q,
        }
    }

    /// Full zero-host-sync forward pass returning `(V4Output<B>, layer_counts: Vec<Tensor<B, 1>>)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_counts(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
        actions: Tensor<B, 3>,
        actor_idx: Tensor<B, 2, Int>,
        target_idx: Tensor<B, 2, Int>,
    ) -> (V4Output<B>, Vec<Tensor<B, 1>>) {
        self.forward_with_counts_impl(
            entities,
            entity_mask,
            pair_codes,
            goal,
            actions,
            actor_idx,
            target_idx,
            #[cfg(feature = "gpu-cuda")]
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_counts_impl(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
        actions: Tensor<B, 3>,
        actor_idx: Tensor<B, 2, Int>,
        target_idx: Tensor<B, 2, Int>,
        #[cfg(feature = "gpu-cuda")] prepared_layers: Option<&[V4MoePreparedLayerWeights<B>]>,
    ) -> (V4Output<B>, Vec<Tensor<B, 1>>) {
        let entity_mask = ensure_backend_dtype(entity_mask);
        let pad_penalty_2d = (entity_mask.clone().neg() + 1.0) * (-1e9f32);
        let (tokens, layer_counts) = self.forward_trunk_with_counts_pad_impl(
            entities,
            entity_mask,
            pad_penalty_2d.clone(),
            pair_codes,
            goal,
            #[cfg(feature = "gpu-cuda")]
            prepared_layers,
        );
        let value = self.forward_value(&tokens);
        let policy_q = self.forward_policy_q_with_pad_penalty(
            &tokens,
            pad_penalty_2d,
            actions,
            actor_idx,
            target_idx,
        );
        (
            V4Output {
                tokens,
                value,
                policy_q,
            },
            layer_counts,
        )
    }

    /// Applies DeepSeek-V3 aux-loss-free load-balancing bias updates across all layers from
    /// accumulated device-resident `[K]` count tensors using ONE batched `Transaction` sync.
    pub fn apply_routing_bias_updates_device(&mut self, layer_counts: &[Tensor<B, 1>]) {
        assert_eq!(
            layer_counts.len(),
            self.layers.len(),
            "layer_counts len mismatch"
        );
        let mut tx = Transaction::<B>::default();
        for c in layer_counts {
            tx = tx.register(c.clone().set_require_grad(false));
        }
        let datas = tx.execute();
        for (layer, data) in self.layers.iter_mut().zip(datas) {
            let counts_u64: Vec<u64> = data
                .convert::<f32>()
                .to_vec::<f32>()
                .expect("layer_counts to_vec::<f32>")
                .into_iter()
                .map(|v| v.max(0.0).round() as u64)
                .collect();
            layer.moe.apply_routing_bias_update(&counts_u64);
        }
    }

    /// Applies DeepSeek-V3 aux-loss-free load-balancing bias updates from host count slices.
    pub fn apply_routing_bias_updates(&mut self, layer_counts: &[&[u64]]) {
        assert_eq!(layer_counts.len(), self.layers.len());
        for (layer, &counts) in self.layers.iter_mut().zip(layer_counts.iter()) {
            layer.moe.apply_routing_bias_update(counts);
        }
    }

    /// Exports the entire Burn `V4MoeModel<B>` into a zero-alloc FP32 [`CpuV4MoeNet`] using ONE
    /// single batched `Transaction` (zero per-tensor GPU->CPU sync stalls).
    pub fn to_cpu_moe_net(&self) -> CpuV4MoeNet {
        let base = &self.config.base;
        let trunk_layout = V4MoeTrunkLayout::compute(base);

        let mut tx = Transaction::<B>::default().register(self.enc_linear.weight.val());
        let mut trunk_tensors = 1usize;
        if let Some(ref fp) = self.film_proj {
            tx = register_linear(tx, fp);
            trunk_tensors += 2;
        }
        tx = tx.register(self.pair_table.val());
        trunk_tensors += 1;
        for layer in &self.layers {
            tx = tx
                .register(layer.norm1.gamma.val())
                .register(layer.qkv.weight.val())
                .register(layer.o_proj.weight.val())
                .register(layer.norm2.gamma.val());
            trunk_tensors += 4;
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
        trunk_tensors += 1 + 2 + 2 + 2 + 4 + 2 + 2 + 2;

        if base.has_smolgen {
            tx = tx.register(self.pair_table_dyn.as_ref().expect("pair_table_dyn").val());
            trunk_tensors += 1;
            for layer in &self.layers {
                tx = register_linear(tx, layer.smolgen_proj.as_ref().expect("smolgen_proj"));
                trunk_tensors += 2;
            }
        }

        // Register all per-layer MoE FFN parameters in the exact same batched Transaction!
        for layer in &self.layers {
            tx = layer.moe.register_in_tx(tx);
        }

        let mut datas = tx.execute().into_iter();
        let mut trunk_weights = Vec::with_capacity(trunk_layout.total_trunk_params);
        for _ in 0..trunk_tensors {
            let d = datas
                .next()
                .expect("missing trunk tensor in V4MoeModel transaction")
                .convert::<f32>();
            trunk_weights.extend_from_slice(d.as_slice::<f32>().expect("f32"));
        }
        assert_eq!(
            trunk_weights.len(),
            trunk_layout.total_trunk_params,
            "V4MoeModel trunk weight count mismatch"
        );

        let mut next_vec = || -> Vec<f32> {
            datas
                .next()
                .expect("missing MoE tensor in V4MoeModel transaction")
                .convert::<f32>()
                .to_vec::<f32>()
                .expect("f32")
        };

        let mut layer_ffns = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let m = &layer.moe;
            let router_w = next_vec();
            let router_bias = next_vec();
            let shared_gu = next_vec();
            let shared_dn = next_vec();
            let mut routed_vecs = Vec::with_capacity(m.num_routed_experts);
            for _ in 0..m.num_routed_experts {
                routed_vecs.push((next_vec(), next_vec()));
            }
            let routed_refs: Vec<(&[f32], &[f32])> = routed_vecs
                .iter()
                .map(|(gu, dn)| (gu.as_slice(), dn.as_slice()))
                .collect();
            layer_ffns.push(
                CpuV4MoeFfn::from_parts(
                    m.d_model,
                    m.num_routed_experts,
                    m.top_k,
                    m.shared_d_ff,
                    m.expert_d_ff,
                    m.bias_update_rate,
                    &router_w,
                    &router_bias,
                    &m.routing_bias,
                    (&shared_gu, &shared_dn),
                    &routed_refs,
                )
                .expect("valid V4MoeFfn export"),
            );
        }

        CpuV4MoeNet::from_parts(self.config, trunk_weights, layer_ffns)
            .expect("valid CpuV4MoeNet export")
    }

    /// Exports this Burn `V4MoeModel<B>` directly to a quantized `W8/u7` [`CpuV4VnniMoeNet`].
    pub fn to_cpu_vnni_moe_net(&self) -> CpuV4VnniMoeNet {
        self.to_cpu_moe_net().to_vnni()
    }

    /// Saves this Burn `V4MoeModel<B>` straight to a `.cbin` v6 (`CORTEXM6`) full-model checkpoint.
    pub fn save_cbin_v6(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.to_cpu_moe_net().save_cbin_v6(path)
    }

    /// Builds a fresh `V4MoeModel<B2>` on `dst_device` and transfers all trunk, head, and
    /// per-layer MoE weights + `routing_bias` via one single batched `Transaction` export
    /// (e.g. exporting an FP32 training model to pure `Cuda<bf16, i32>` inference).
    pub fn to_backend_model<B2: Backend>(&self, dst_device: &B2::Device) -> V4MoeModel<B2> {
        let cpu = self.to_cpu_moe_net();
        V4MoeModel::<B2>::from_cpu_moe_net(&cpu, dst_device)
    }

    /// Exports this model's weights into a pure `Cuda<bf16, i32>` inference model on `device`.
    #[cfg(feature = "gpu-cuda")]
    pub fn cast_to_bf16_inference(
        &self,
        device: &burn_cuda::CudaDevice,
    ) -> V4MoeModel<burn_cuda::Cuda<burn_core::tensor::bf16, i32>> {
        self.to_backend_model(device)
    }

    /// Builds an opt-in, **immutable** inference-only prepared weight snapshot holding pre-packed
    /// BF16 routed-expert (`[K, D, 2*e_ff]`, `[K, e_ff, D]`) and shared-expert weights per layer.
    ///
    /// **Immutability contract**:
    /// - Strictly inference-only (panics if called on an `Autodiff` training backend; call
    ///   `model.valid().prepare_cuda_inference()` or `model.cast_to_bf16_inference(&dev).prepare_cuda_inference()`).
    /// - Owns an immutable snapshot of the current weights + `routing_bias`; never mutates or
    ///   caches by `ParamId`. Rebuild after any weight update or device move.
    #[cfg(feature = "gpu-cuda")]
    pub fn prepare_cuda_inference(&self) -> V4MoePreparedInfer<B> {
        assert!(
            !crate::v4_burn::is_cubek_autodiff_backend::<B>(),
            "V4MoePreparedInfer is immutable and inference-only; call model.valid().prepare_cuda_inference() instead"
        );
        let mut prepared_layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let m = &layer.moe;
            let w_s_gu_raw = m.shared.gate_up.weight.val().set_require_grad(false);
            let w_s_dn_raw = m.shared.down.weight.val().set_require_grad(false);
            let w_s_gu_bf16 = if w_s_gu_raw.dtype() == DType::BF16 {
                w_s_gu_raw
            } else {
                w_s_gu_raw.cast(FloatDType::BF16)
            };
            let w_s_dn_bf16 = if w_s_dn_raw.dtype() == DType::BF16 {
                w_s_dn_raw
            } else {
                w_s_dn_raw.cast(FloatDType::BF16)
            };
            let mut w_gus = Vec::with_capacity(m.num_routed_experts);
            let mut w_dns = Vec::with_capacity(m.num_routed_experts);
            for expert in &m.routed {
                w_gus.push(expert.gate_up.weight.val().set_require_grad(false));
                w_dns.push(expert.down.weight.val().set_require_grad(false));
            }
            let w_gu_bf16 = match crate::v4_moe_cuda::try_fused_pack_routed_weights_bf16(w_gus) {
                Ok(p) => p,
                Err(w_gus) => {
                    let st = Tensor::stack::<3>(w_gus, 0);
                    if st.dtype() == DType::BF16 {
                        st
                    } else {
                        st.cast(FloatDType::BF16)
                    }
                }
            }
            .set_require_grad(false);
            let w_dn_bf16 = match crate::v4_moe_cuda::try_fused_pack_routed_weights_bf16(w_dns) {
                Ok(p) => p,
                Err(w_dns) => {
                    let st = Tensor::stack::<3>(w_dns, 0);
                    if st.dtype() == DType::BF16 {
                        st
                    } else {
                        st.cast(FloatDType::BF16)
                    }
                }
            }
            .set_require_grad(false);
            prepared_layers.push(V4MoePreparedLayerWeights {
                w_s_gu_bf16,
                w_s_dn_bf16,
                w_gu_bf16,
                w_dn_bf16,
            });
        }
        V4MoePreparedInfer {
            model: self.clone(),
            layers: prepared_layers,
        }
    }

    /// Constructs a fresh `V4MoeModel<B>` on `device` initialized from a [`CpuV4MoeNet`].
    pub fn from_cpu_moe_net(cpu: &CpuV4MoeNet, device: &B::Device) -> Self {
        Self::new(*cpu.config(), device)
            .expect("valid CpuV4MoeNet config")
            .load_from_cpu_moe_net(cpu, device)
            .expect("matching CpuV4MoeNet config")
    }

    /// Loads all trunk, head, and per-layer MoE weights + `routing_bias` from a [`CpuV4MoeNet`]
    /// while preserving existing `ParamId`s.
    pub fn load_from_cpu_moe_net(
        &self,
        cpu: &CpuV4MoeNet,
        device: &B::Device,
    ) -> Result<Self, String> {
        if *cpu.config() != self.config {
            return Err(format!(
                "V4MoeModel config mismatch: cpu={:?}, model={:?}",
                cpu.config(),
                self.config
            ));
        }
        let flat = cpu.trunk_weights();
        let mut cursor = 0usize;
        let amp_supported = bf16_amp_supported::<B>(device);

        let enc_linear = load_linear_nobias(&self.enc_linear, flat, &mut cursor, device);
        let film_proj = self
            .film_proj
            .as_ref()
            .map(|fp| load_linear(fp, flat, &mut cursor, device));
        let pair_table = load_param_cursor(&self.pair_table, flat, &mut cursor, device);

        let mut layers: Vec<V4MoeTransformerBlock<B>> = self
            .layers
            .iter()
            .enumerate()
            .map(|(l_idx, l)| V4MoeTransformerBlock {
                norm1: load_rmsnorm(&l.norm1, flat, &mut cursor, device),
                qkv: load_linear_nobias(&l.qkv, flat, &mut cursor, device),
                o_proj: load_linear_nobias(&l.o_proj, flat, &mut cursor, device),
                norm2: load_rmsnorm(&l.norm2, flat, &mut cursor, device),
                moe: l.moe.load_from_cpu_ffn(cpu.layer_ffn(l_idx), device),
                smolgen_proj: l.smolgen_proj.clone(),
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

        let pair_table_dyn = self
            .pair_table_dyn
            .as_ref()
            .map(|ptd| load_param_cursor(ptd, flat, &mut cursor, device));

        if self.config.base.has_smolgen {
            for (dst_l, src_l) in layers.iter_mut().zip(self.layers.iter()) {
                let sg = src_l.smolgen_proj.as_ref().expect("smolgen_proj");
                dst_l.smolgen_proj = Some(load_linear(sg, flat, &mut cursor, device));
            }
        }

        if cursor != flat.len() {
            return Err(format!(
                "V4MoeModel loader consumed {cursor} floats, expected {}",
                flat.len()
            ));
        }

        Ok(Self {
            config: self.config,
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
}

/// Pre-packed immutable BF16 expert weights for one MoE layer (inference-only).
#[cfg(feature = "gpu-cuda")]
#[derive(Clone, Debug)]
pub(crate) struct V4MoePreparedLayerWeights<B: Backend> {
    pub(crate) w_s_gu_bf16: Tensor<B, 2>,
    pub(crate) w_s_dn_bf16: Tensor<B, 2>,
    pub(crate) w_gu_bf16: Tensor<B, 3>,
    pub(crate) w_dn_bf16: Tensor<B, 3>,
}

/// Opt-in **immutable** inference-only prepared snapshot for [`V4MoeModel<B>`].
///
/// Pre-packs every layer's routed-expert (`[K, D, 2*e_ff]`, `[K, e_ff, D]`) and shared-expert
/// BF16 weights once so pure inference skips per-call expert weight packing & casting.
/// Never caches by `ParamId`; rebuild via [`V4MoeModel::prepare_cuda_inference`] after any weight
/// change or device move.
#[cfg(feature = "gpu-cuda")]
#[derive(Clone, Debug)]
pub struct V4MoePreparedInfer<B: Backend> {
    model: V4MoeModel<B>,
    layers: Vec<V4MoePreparedLayerWeights<B>>,
}

#[cfg(feature = "gpu-cuda")]
impl<B: Backend> V4MoePreparedInfer<B> {
    #[inline]
    pub fn model(&self) -> &V4MoeModel<B> {
        &self.model
    }

    #[inline]
    pub const fn config(&self) -> &V4MoeConfig {
        &self.model.config
    }

    /// Zero-host-sync prepared trunk forward using pre-packed BF16 expert weights.
    pub fn forward_trunk_with_counts(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 1>>) {
        self.model.forward_trunk_with_counts_impl(
            entities,
            entity_mask,
            pair_codes,
            goal,
            Some(&self.layers),
        )
    }

    /// Zero-host-sync full prepared forward pass (trunk + value + policy/Q heads).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_counts(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
        actions: Tensor<B, 3>,
        actor_idx: Tensor<B, 2, Int>,
        target_idx: Tensor<B, 2, Int>,
    ) -> (V4Output<B>, Vec<Tensor<B, 1>>) {
        self.model.forward_with_counts_impl(
            entities,
            entity_mask,
            pair_codes,
            goal,
            actions,
            actor_idx,
            target_idx,
            Some(&self.layers),
        )
    }
}

#[cfg(all(test, any(feature = "burn-ndarray", feature = "gpu-cuda")))]
mod tests {
    use super::*;
    use crate::v4_config::V4Config;
    use crate::v4_moe::CpuV4MoeScratch;
    use burn_core::tensor::backend::AutodiffBackend;
    use cortex_env::SplitMix64;

    fn assert_grad_nonzero_finite(name: &str, data: &[f32]) {
        assert!(
            data.iter().all(|v| v.is_finite()),
            "{name} grad has non-finite values"
        );
        let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            max_abs > 1e-7,
            "{name} grad is unexpectedly zero (max_abs={max_abs})"
        );
    }

    fn verify_moe_parity_and_grads<B: AutodiffBackend>(
        device: &B::Device,
        fwd_tol: f32,
        backend_name: &str,
    ) {
        // 1. Standard tactical 192x3 MoE (K=8, top_k=2, shared=128, expert=128) with skewed bias + mask
        let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
        let mut moe = V4MoeFfn::<B>::new(&cfg, device).expect("init burn moe");
        for (i, b) in moe.routing_bias_mut().iter_mut().enumerate() {
            *b = (i as f32 - 3.5) * 0.04;
        }

        let b = 2usize;
        let n = 16usize;
        let t = b * n;
        let d = cfg.base.d_model;
        let mut rng = SplitMix64::new(25_25_01);
        let x_vec: Vec<f32> = (0..t * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let mut mask_vec = vec![1.0f32; t];
        mask_vec[n - 1] = 0.0;
        mask_vec[t - 1] = 0.0;
        mask_vec[t - 2] = 0.0;

        let x_t = Tensor::<B, 3>::from_data(TensorData::new(x_vec.clone(), [b, n, d]), device)
            .require_grad();
        let mask_t =
            Tensor::<B, 2>::from_data(TensorData::new(mask_vec.clone(), [b, n]), device);

        let (y_burn, counts_dev) = moe.forward_device(x_t.clone(), Some(&mask_t));
        let y_burn_vec = y_burn
            .clone()
            .into_data()
            .to_vec::<f32>()
            .expect("y_burn to_vec");
        let counts_burn: Vec<u64> = counts_dev
            .clone()
            .into_data()
            .to_vec::<f32>()
            .expect("counts_dev to_vec")
            .into_iter()
            .map(|v| v.round() as u64)
            .collect();

        let cpu = moe.to_cpu_moe_ffn();
        let mut sc = CpuV4MoeScratch::for_config(&cfg, t);
        let mut y_cpu = vec![0.0f32; t * d];
        let mut counts_cpu = vec![0u64; 8];
        cpu.forward(
            &x_vec,
            Some(&mask_vec),
            &mut y_cpu,
            Some(&mut counts_cpu),
            &mut sc,
        );

        assert_eq!(
            counts_burn, counts_cpu,
            "{backend_name}: Burn vs CPU routing counts mismatch"
        );
        let valid_tokens = mask_vec.iter().filter(|&&m| m > 0.0).count() as u64;
        assert_eq!(counts_burn.iter().sum::<u64>(), valid_tokens * 2);

        let max_err = y_burn_vec
            .iter()
            .zip(y_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < fwd_tol,
            "{backend_name}: V4MoeFfn vs CpuV4MoeFfn max_err={max_err} (tol={fwd_tol})"
        );

        // 2. Autodiff gradient check: router, shared, selected routed experts, and input x
        let weights_loss: Vec<f32> = (0..t * d)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let w_loss = Tensor::<B, 3>::from_data(TensorData::new(weights_loss, [b, n, d]), device);
        let loss = (y_burn * w_loss).sum();
        let grads = loss.backward();

        let rw_g = moe
            .router
            .weight
            .grad(&grads)
            .expect("router.weight grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let rb_g = moe
            .router
            .bias
            .as_ref()
            .unwrap()
            .grad(&grads)
            .expect("router.bias grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let sg_g = moe
            .shared
            .gate_up
            .weight
            .grad(&grads)
            .expect("shared.gate_up grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let sd_g = moe
            .shared
            .down
            .weight
            .grad(&grads)
            .expect("shared.down grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let x_g = x_t
            .grad(&grads)
            .expect("input x grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();

        assert_grad_nonzero_finite("router.weight", &rw_g);
        assert_grad_nonzero_finite("router.bias", &rb_g);
        assert_grad_nonzero_finite("shared.gate_up", &sg_g);
        assert_grad_nonzero_finite("shared.down", &sd_g);
        assert_grad_nonzero_finite("input x", &x_g);

        let mut selected_checked = 0usize;
        for (e, &cnt) in counts_burn.iter().enumerate() {
            let gu_g = moe.routed[e]
                .gate_up
                .weight
                .grad(&grads)
                .expect("routed expert gate_up grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let dn_g = moe.routed[e]
                .down
                .weight
                .grad(&grads)
                .expect("routed expert down grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            if cnt > 0 {
                assert_grad_nonzero_finite(&format!("routed[{e}].gate_up"), &gu_g);
                assert_grad_nonzero_finite(&format!("routed[{e}].down"), &dn_g);
                selected_checked += 1;
            } else {
                let max_gu = gu_g.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let max_dn = dn_g.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                assert!(
                    max_gu < 1e-6 && max_dn < 1e-6,
                    "{backend_name}: unselected routed[{e}] must have ~0 grad, got gu={max_gu}, dn={max_dn}"
                );
            }
        }
        assert!(selected_checked >= 2, "expected >= 2 active routed experts");

        // 3. Exact tie-breaking test (all-zero router & zero bias -> every expert ties at 0.5 -> must pick 0..top_k)
        //    Also exercises shared_d_ff (128) != expert_d_ff (64), zero-bias path, and top_k=1 / top_k=2.
        for &tk in &[1usize, 2usize] {
            let tie_cfg = V4Config::tactical_192x3().with_moe(8, tk, 128, 64);
            let mut tie_moe = V4MoeFfn::<B>::new(&tie_cfg, device).expect("init tie moe");
            tie_moe.router.weight = burn_core::module::Param::from_tensor(
                Tensor::<B, 2>::zeros([d, 8], device),
            );
            tie_moe.router.bias = Some(burn_core::module::Param::from_tensor(
                Tensor::<B, 1>::zeros([8], device),
            ));
            let x_tie =
                Tensor::<B, 3>::from_data(TensorData::new(x_vec.clone(), [b, n, d]), device);
            let (y_tie, c_tie) = tie_moe.forward(x_tie, Some(&mask_t));
            let mut expected_tie_counts = vec![0u64; 8];
            expected_tie_counts[..tk].fill(valid_tokens);
            assert_eq!(
                c_tie, expected_tie_counts,
                "{backend_name}: exact smaller-index tie-break failed for top_k={tk}"
            );

            let cpu_tie = tie_moe.to_cpu_moe_ffn();
            let mut sc_tie = CpuV4MoeScratch::for_config(&tie_cfg, t);
            let mut y_cpu_tie = vec![0.0f32; t * d];
            let mut c_cpu_tie = vec![0u64; 8];
            cpu_tie.forward(
                &x_vec,
                Some(&mask_vec),
                &mut y_cpu_tie,
                Some(&mut c_cpu_tie),
                &mut sc_tie,
            );
            assert_eq!(c_tie, c_cpu_tie);
            let y_tie_vec = y_tie.into_data().to_vec::<f32>().unwrap();
            let tie_err = y_tie_vec
                .iter()
                .zip(y_cpu_tie.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                tie_err < fwd_tol,
                "{backend_name}: tie/diff-shared-ff parity err={tie_err} (top_k={tk})"
            );
        }

        // 4. Device-resident multi-step count accumulation + apply_routing_bias_update_device
        let mut moe_host_upd = V4MoeFfn::<B>::new(&cfg, device).expect("init host upd");
        moe_host_upd.routing_bias.clone_from(&moe.routing_bias);
        let before = moe.routing_bias().to_vec();
        let acc_counts_dev = counts_dev.clone() + counts_dev;
        let doubled_host: Vec<u64> = counts_burn.iter().map(|&c| c * 2).collect();
        moe.apply_routing_bias_update_device(&acc_counts_dev);
        moe_host_upd.apply_routing_bias_update(&doubled_host);
        assert_eq!(moe.routing_bias(), moe_host_upd.routing_bias());
        if counts_burn.iter().any(|&c| c != counts_burn[0]) {
            assert_ne!(moe.routing_bias(), before.as_slice());
        }

        // 5. Export to VNNI smoke check
        let vnni = moe.to_cpu_vnni_moe_ffn();
        let mut y_vnni = vec![0.0f32; t * d];
        vnni.forward(&x_vec, Some(&mask_vec), &mut y_vnni, None, &mut sc);
        assert!(y_vnni.iter().all(|v| v.is_finite()));

        // 6. Iterative exact tie-break helper parity vs pairwise helper
        let tie_logits = Tensor::<B, 2>::from_data(
            TensorData::new(
                vec![
                    0.5f32, 0.5, 0.5, 0.2, 0.5, 0.1, 0.5, 0.0,
                    0.1, 0.9, 0.9, 0.3, 0.9, 0.2, 0.4, 0.8,
                ],
                [2, 8],
            ),
            device,
        );
        for &tk in &[1usize, 2, 3] {
            let p_mask = select_top_k_mask_pairwise(tie_logits.clone(), tk)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let i_mask = select_top_k_mask_iterative(tie_logits.clone(), tk)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(
                p_mask, i_mask,
                "{backend_name}: pairwise vs iterative mismatch for top_k={tk}"
            );
        }
    }

    #[test]
    fn v4_moe_forward_device_static_zero_host_sync_audit() {
        let src = include_str!("v4_moe_burn.rs");
        let device_fns = [
            "fn select_top_k_mask_pairwise",
            "fn select_top_k_mask_iterative",
            "fn select_top_k_mask_device",
            "fn compute_routing_device",
            "pub fn forward_device",
            "fn forward_device_opts",
            "fn forward_device_opts_prepared",
            "fn eval_experts_fused_impl",
            "fn eval_experts_fused_core_in",
            "fn eval_experts_fused_core_chunk",
            "fn blend_smolgen_weights",
            "fn extract_row0",
            "fn smolgen_pair_bias_factorized",
            "fn forward_with_eff_pair_bias",
            "fn forward_with_fused_pair_bias",
            "fn forward_with_wgpu_fused_pair_bias",
            "fn forward_trunk_fused_pair_bias",
            "fn forward_trunk_wgpu_fused_pair_bias",
            "pub fn forward_trunk_with_counts",
            "fn forward_trunk_with_counts_impl",
            "fn forward_trunk_with_counts_pad_impl",
            "pub fn forward_value",
            "pub fn forward_policy_q",
            "fn forward_policy_q_with_pad_penalty",
            "pub fn forward_with_counts",
            "fn forward_with_counts_impl",
            "pub fn prepare_cuda_inference",
        ];
        for sig in device_fns {
            let start = src
                .find(sig)
                .unwrap_or_else(|| panic!("missing function `{sig}` in v4_moe_burn.rs"));
            let tail = &src[start..];
            let open = tail.find('{').expect("fn opening brace");
            let mut depth = 0usize;
            let mut end = open;
            for (idx, ch) in tail[open..].char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            end = open + idx + 1;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let body = &tail[..end];
            assert!(
                !body.contains(".into_data(") && !body.contains(".to_data("),
                "host sync found inside device-resident `{sig}`"
            );
        }
    }

    fn verify_full_moe_model_parity_grads_and_adamw<B: AutodiffBackend>(
        device: &B::Device,
        fwd_tol: f32,
        backend_name: &str,
    ) {
        use crate::v4_moe::{CpuV4MoeNetScratch, CpuV4VnniMoeNetScratch};
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};

        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let base_cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
            let cfg = base_cfg.with_moe(8, 2, 128, 128);
            let mut model = V4MoeModel::<B>::new(cfg, device).expect("init V4MoeModel");

            // Populate non-zero pair_table, pair_table_dyn, film_proj, smolgen_proj, and routing_bias
            // so every single codepath & gradient is non-trivial.
            let mut rng = SplitMix64::new(30_500 + if smolgen { 1 } else { 0 });
            let fill_vec = |rng: &mut SplitMix64, len: usize, scale: f32| -> Vec<f32> {
                (0..len)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
                    .collect()
            };
            let pt_len = base_cfg.n_layers * base_cfg.n_heads * base_cfg.pair_buckets;
            model.pair_table = Param::initialized(
                model.pair_table.id,
                Tensor::<B, 3>::from_data(
                    TensorData::new(
                        fill_vec(&mut rng, pt_len, 0.2),
                        [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                    ),
                    device,
                )
                .require_grad(),
            );
            if let Some(ref ptd) = model.pair_table_dyn {
                model.pair_table_dyn = Some(Param::initialized(
                    ptd.id,
                    Tensor::<B, 3>::from_data(
                        TensorData::new(
                            fill_vec(&mut rng, pt_len, 0.15),
                            [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                        ),
                        device,
                    )
                    .require_grad(),
                ));
            }
            if let Some(ref mut fp) = model.film_proj {
                let fd = base_cfg.film_out_dim();
                fp.weight = Param::initialized(
                    fp.weight.id,
                    Tensor::<B, 2>::from_data(
                        TensorData::new(
                            fill_vec(&mut rng, base_cfg.goal_dim * fd, 0.05),
                            [base_cfg.goal_dim, fd],
                        ),
                        device,
                    )
                    .require_grad(),
                );
            }
            for (l_idx, layer) in model.layers.iter_mut().enumerate() {
                if let Some(ref mut sg) = layer.smolgen_proj {
                    let sg_out = 2 * base_cfg.n_heads;
                    sg.weight = Param::initialized(
                        sg.weight.id,
                        Tensor::<B, 2>::from_data(
                            TensorData::new(
                                fill_vec(&mut rng, base_cfg.d_model * sg_out, 0.05),
                                [base_cfg.d_model, sg_out],
                            ),
                            device,
                        )
                        .require_grad(),
                    );
                }
                for (k, b) in layer.moe.routing_bias_mut().iter_mut().enumerate() {
                    *b = ((k as f32 - 3.5) + (l_idx as f32) * 0.25) * 0.03;
                }
            }

            let b = 2usize;
            let n = 16usize;
            let a = 8usize;
            let ent_vec = fill_vec(&mut rng, b * n * base_cfg.entity_dim, 1.0);
            let mut mask_vec = vec![1.0f32; b * n];
            mask_vec[n - 1] = 0.0;
            mask_vec[2 * n - 1] = 0.0;
            mask_vec[2 * n - 2] = 0.0;
            let pair_vec: Vec<i32> = (0..b * n * n).map(|k| (k % 2304) as i32).collect();
            let goal_vec = fill_vec(&mut rng, b * base_cfg.goal_dim, 0.5);
            let act_vec = fill_vec(&mut rng, b * a * base_cfg.action_dim, 1.0);
            let actor_vec: Vec<i32> = (0..b * a)
                .map(|i| if i % 5 == 0 { -1 } else { (i % (n - 2)) as i32 })
                .collect();
            let target_vec: Vec<i32> = (0..b * a)
                .map(|i| if i % 4 == 0 { -1 } else { ((i * 3 + 1) % (n - 2)) as i32 })
                .collect();

            let ent_t = Tensor::<B, 3>::from_data(
                TensorData::new(ent_vec.clone(), [b, n, base_cfg.entity_dim]),
                device,
            );
            let mask_t =
                Tensor::<B, 2>::from_data(TensorData::new(mask_vec.clone(), [b, n]), device);
            let pair_t = Tensor::<B, 3, Int>::from_data(
                TensorData::new(pair_vec.clone(), [b, n, n]),
                device,
            );
            let goal_t = Tensor::<B, 2>::from_data(
                TensorData::new(goal_vec.clone(), [b, base_cfg.goal_dim]),
                device,
            );
            let act_t = Tensor::<B, 3>::from_data(
                TensorData::new(act_vec.clone(), [b, a, base_cfg.action_dim]),
                device,
            );
            let actor_t =
                Tensor::<B, 2, Int>::from_data(TensorData::new(actor_vec.clone(), [b, a]), device);
            let target_t = Tensor::<B, 2, Int>::from_data(
                TensorData::new(target_vec.clone(), [b, a]),
                device,
            );

            // 1. Forward parity vs CpuV4MoeNet (single-Transaction export)
            let (out, layer_counts) = model.forward_with_counts(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                actor_t.clone(),
                target_t.clone(),
            );
            assert_eq!(layer_counts.len(), base_cfg.n_layers);

            let cpu = model.to_cpu_moe_net();
            let mut sc = CpuV4MoeNetScratch::for_config(&cfg, n, a, 2);

            let hl_burn = out.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
            let aux_p_burn = out
                .value
                .aux_prob_logits
                .as_ref()
                .unwrap()
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let aux_s_burn = out
                .value
                .aux_scalars
                .as_ref()
                .unwrap()
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let pol_burn = out
                .policy_q
                .policy_logits
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let q_burn = out
                .policy_q
                .sibling_q
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();

            for bi in 0..b {
                let ent_b = &ent_vec[bi * n * base_cfg.entity_dim..(bi + 1) * n * base_cfg.entity_dim];
                let mask_b = &mask_vec[bi * n..(bi + 1) * n];
                let pair_b: Vec<u32> = pair_vec[bi * n * n..(bi + 1) * n * n]
                    .iter()
                    .map(|&v| v as u32)
                    .collect();
                let goal_b = &goal_vec[bi * base_cfg.goal_dim..(bi + 1) * base_cfg.goal_dim];
                let act_b = &act_vec[bi * a * base_cfg.action_dim..(bi + 1) * a * base_cfg.action_dim];
                let actor_b: Vec<i16> = actor_vec[bi * a..(bi + 1) * a]
                    .iter()
                    .map(|&v| v as i16)
                    .collect();
                let target_b: Vec<i16> = target_vec[bi * a..(bi + 1) * a]
                    .iter()
                    .map(|&v| v as i16)
                    .collect();

                cpu.forward_trunk(ent_b, mask_b, &pair_b, goal_b, &mut sc);
                let _ = cpu.forward_value(&mut sc);
                let mut pol_cpu = vec![0.0f32; a];
                let mut q_cpu = vec![0.0f32; a];
                cpu.forward_policy_q_into(act_b, &actor_b, &target_b, &mut sc, &mut pol_cpu, &mut q_cpu);

                let hl_err = sc
                    .hl_logits()
                    .iter()
                    .zip(&hl_burn[bi * base_cfg.hl_bins..(bi + 1) * base_cfg.hl_bins])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let ap_err = sc
                    .aux_prob_logits()
                    .iter()
                    .zip(&aux_p_burn[bi * base_cfg.aux_probs..(bi + 1) * base_cfg.aux_probs])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let as_err = sc
                    .aux_scalar_outputs()
                    .iter()
                    .zip(&aux_s_burn[bi * base_cfg.aux_scalars..(bi + 1) * base_cfg.aux_scalars])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let pol_err = pol_cpu
                    .iter()
                    .zip(&pol_burn[bi * a..(bi + 1) * a])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let q_err = q_cpu
                    .iter()
                    .zip(&q_burn[bi * a..(bi + 1) * a])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);

                assert!(
                    hl_err < fwd_tol && ap_err < fwd_tol && as_err < fwd_tol && pol_err < fwd_tol && q_err < fwd_tol,
                    "{backend_name} ({label}) b={bi}: parity err hl={hl_err} ap={ap_err} as={as_err} pol={pol_err} q={q_err} (tol={fwd_tol})"
                );
            }

            // 2. Roundtrip from_cpu_moe_net + VNNI export smoke check
            let reloaded = V4MoeModel::<B>::from_cpu_moe_net(&cpu, device);
            let (out_rt, _) = reloaded.forward_with_counts(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                actor_t.clone(),
                target_t.clone(),
            );
            let hl_rt = out_rt.value.hl_logits.into_data().to_vec::<f32>().unwrap();
            let rt_err = hl_rt
                .iter()
                .zip(hl_burn.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                rt_err < 1e-5,
                "{backend_name} ({label}): from_cpu_moe_net roundtrip err={rt_err}"
            );

            let vnni = model.to_cpu_vnni_moe_net();
            let mut vsc = CpuV4VnniMoeNetScratch::for_config(&cfg, n, a, 2);
            let pair_u32: Vec<u32> = pair_vec[..n * n].iter().map(|&v| v as u32).collect();
            let vv = vnni.eval_value_only(
                &ent_vec[..n * base_cfg.entity_dim],
                &mask_vec[..n],
                &pair_u32,
                &goal_vec[..base_cfg.goal_dim],
                &mut vsc,
            );
            assert!(vv.value_unit.is_finite());

            // 3. Full-model autodiff gradient check across encoder, attention, ALL layer MoE
            //    routers/shared/selected experts, value head, and policy/Q head
            let loss = (out.value.hl_logits.clone() * out.value.hl_logits.clone()).mean()
                + (out.value.aux_prob_logits.as_ref().unwrap().clone().powf_scalar(2.0)).mean()
                + (out.value.aux_scalars.as_ref().unwrap().clone().powf_scalar(2.0)).mean()
                + (out.policy_q.policy_logits.clone() * out.policy_q.policy_logits.clone()).mean()
                + (out.policy_q.sibling_q.clone() * out.policy_q.sibling_q.clone()).mean();
            let grads = loss.backward();

            let check_param_2d = |name: &str, p: &Param<Tensor<B, 2>>| {
                let g = p
                    .grad(&grads)
                    .unwrap_or_else(|| panic!("{backend_name} ({label}): missing grad for {name}"))
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                assert_grad_nonzero_finite(&format!("{backend_name}/{label}/{name}"), &g);
            };
            let check_param_1d = |name: &str, p: &Param<Tensor<B, 1>>| {
                let g = p
                    .grad(&grads)
                    .unwrap_or_else(|| panic!("{backend_name} ({label}): missing grad for {name}"))
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                assert_grad_nonzero_finite(&format!("{backend_name}/{label}/{name}"), &g);
            };

            check_param_2d("enc_linear", &model.enc_linear.weight);
            check_param_2d("film_proj", &model.film_proj.as_ref().unwrap().weight);
            let pt_g = model
                .pair_table
                .grad(&grads)
                .expect("pair_table grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert_grad_nonzero_finite(&format!("{backend_name}/{label}/pair_table"), &pt_g);
            if let Some(ref ptd) = model.pair_table_dyn {
                let ptd_g = ptd
                    .grad(&grads)
                    .expect("pair_table_dyn grad")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                assert_grad_nonzero_finite(
                    &format!("{backend_name}/{label}/pair_table_dyn"),
                    &ptd_g,
                );
            }

            for (l_idx, (layer, cnt_dev)) in
                model.layers.iter().zip(layer_counts.iter()).enumerate()
            {
                check_param_1d(&format!("L{l_idx}.norm1"), &layer.norm1.gamma);
                check_param_2d(&format!("L{l_idx}.qkv"), &layer.qkv.weight);
                check_param_2d(&format!("L{l_idx}.o_proj"), &layer.o_proj.weight);
                check_param_1d(&format!("L{l_idx}.norm2"), &layer.norm2.gamma);
                if let Some(ref sg) = layer.smolgen_proj {
                    check_param_2d(&format!("L{l_idx}.smolgen_proj"), &sg.weight);
                }
                check_param_2d(&format!("L{l_idx}.moe.router.w"), &layer.moe.router.weight);
                check_param_1d(
                    &format!("L{l_idx}.moe.router.b"),
                    layer.moe.router.bias.as_ref().unwrap(),
                );
                check_param_2d(
                    &format!("L{l_idx}.moe.shared.gu"),
                    &layer.moe.shared.gate_up.weight,
                );
                check_param_2d(
                    &format!("L{l_idx}.moe.shared.dn"),
                    &layer.moe.shared.down.weight,
                );

                let counts_host: Vec<u64> = cnt_dev
                    .clone()
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(|v| v.round() as u64)
                    .collect();
                let mut active_experts = 0usize;
                for (e, &c) in counts_host.iter().enumerate() {
                    if c > 0 {
                        check_param_2d(
                            &format!("L{l_idx}.moe.routed[{e}].gu"),
                            &layer.moe.routed[e].gate_up.weight,
                        );
                        check_param_2d(
                            &format!("L{l_idx}.moe.routed[{e}].dn"),
                            &layer.moe.routed[e].down.weight,
                        );
                        active_experts += 1;
                    }
                }
                assert!(
                    active_experts >= 2,
                    "{backend_name} ({label}) L{l_idx}: expected >=2 active routed experts"
                );
            }

            check_param_1d("final_norm", &model.final_norm.gamma);
            check_param_2d("val_fc1", &model.val_fc1.weight);
            check_param_2d("val_fc2", &model.val_fc2.weight);
            check_param_2d("act_proj", &model.act_proj.weight);
            check_param_2d("actor_proj", &model.actor_proj.weight);
            check_param_2d("target_proj", &model.target_proj.weight);
            check_param_2d("pol_k", &model.pol_k.weight);
            check_param_2d("pol_v", &model.pol_v.weight);
            check_param_2d("pol_o", &model.pol_o.weight);
            check_param_2d("pol_fc1", &model.pol_fc1.weight);
            check_param_2d("pol_fc2", &model.pol_fc2.weight);

            // 4. 5 consecutive training steps with V4FusedAdamW + on-device count accumulation
            //    + apply_routing_bias_updates_device (loss strictly decreases!)
            let mut optim = V4FusedAdamW::<B>::new(V4FusedAdamWConfig::default());
            let target_hl = Tensor::<B, 2>::zeros([b, base_cfg.hl_bins], device);
            let target_pol = Tensor::<B, 2>::zeros([b, a], device);
            let mut acc_counts: Option<Vec<Tensor<B, 1>>> = None;
            let biases_before: Vec<Vec<f32>> = model
                .layers
                .iter()
                .map(|l| l.moe.routing_bias().to_vec())
                .collect();

            let mut losses = Vec::with_capacity(5);
            for _step in 0..5 {
                let (o, lc) = model.forward_with_counts(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                let l = (o.value.hl_logits - target_hl.clone()).powf_scalar(2.0).mean()
                    + (o.policy_q.policy_logits - target_pol.clone())
                        .powf_scalar(2.0)
                        .mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let lv = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                assert!(lv.is_finite(), "{backend_name} ({label}): non-finite loss");
                losses.push(lv);

                let g = l.backward();
                model = optim.step(3e-4, model, g);

                acc_counts = Some(match acc_counts {
                    None => lc,
                    Some(prev) => prev
                        .into_iter()
                        .zip(lc)
                        .map(|(a_c, b_c)| a_c + b_c)
                        .collect(),
                });
            }
            assert!(
                losses[4] < losses[0],
                "{backend_name} ({label}): V4FusedAdamW 5-step loss did not decrease: {losses:?}"
            );

            model.apply_routing_bias_updates_device(acc_counts.as_ref().unwrap());
            let biases_after: Vec<Vec<f32>> = model
                .layers
                .iter()
                .map(|l| l.moe.routing_bias().to_vec())
                .collect();
            for (l_idx, b_vec) in biases_after.iter().enumerate() {
                assert!(
                    b_vec.iter().all(|v| v.is_finite()),
                    "{backend_name} ({label}) L{l_idx}: non-finite routing bias"
                );
            }
            assert_ne!(
                biases_before, biases_after,
                "{backend_name} ({label}): expected routing bias update across 5 steps"
            );
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_ndarray_moe_matches_cpu_and_backprops_router_and_experts() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        verify_moe_parity_and_grads::<B>(&device, 1e-4, "NdArray");
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_ndarray_v4_moe_model_parity_grads_and_fused_adamw() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        verify_full_moe_model_parity_grads_and_adamw::<B>(&device, 1e-4, "NdArray");
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn burn_cuda_moe_matches_cpu_and_backprops_router_and_experts() {
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();
        verify_moe_parity_and_grads::<B>(&device, 1e-3, "CUDA");
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn burn_cuda_v4_moe_model_parity_grads_and_fused_adamw() {
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();
        verify_full_moe_model_parity_grads_and_adamw::<B>(&device, 1e-3, "CUDA");
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "Wave 30 RTX 5070 Ti full V4MoeModel + V4FusedAdamW benchmark (run with --release --features gpu-cuda -- --ignored --nocapture --test-threads=1)"]
    #[test]
    fn wave30_cuda_v4_moe_model_benchmark() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        use std::time::Instant;

        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();
        let bs = 512usize;
        let a = 16usize;

        println!(
            "\n=== Wave 30 RTX 5070 Ti V4MoeModel (192x3, K=8, top_k=2, 128/128, 2.68M params) + V4FusedAdamW ==="
        );
        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            for &(bn, iters) in &[(16usize, 20usize), (32, 15)] {
                let base_cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
                let cfg = base_cfg.with_moe(8, 2, 128, 128);
                let mut model = V4MoeModel::<B>::new(cfg, &device).expect("init V4MoeModel");
                let mut optim = V4FusedAdamW::<B>::new(V4FusedAdamWConfig::default());

                let mut rng = SplitMix64::new(30_900 + bn as u64);
                let ent_vec: Vec<f32> = (0..bs * bn * base_cfg.entity_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let mask_vec: Vec<f32> = (0..bs * bn)
                    .map(|i| if i % bn == bn - 1 { 0.0 } else { 1.0 })
                    .collect();
                let pair_vec: Vec<i32> = (0..bs * bn * bn).map(|k| (k % 2304) as i32).collect();
                let goal_vec: Vec<f32> = (0..bs * base_cfg.goal_dim)
                    .map(|_| rng.next_f32() - 0.5)
                    .collect();
                let act_vec: Vec<f32> = (0..bs * a * base_cfg.action_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let actor_vec: Vec<i32> = (0..bs * a).map(|i| (i % (bn - 1)) as i32).collect();
                let target_vec: Vec<i32> =
                    (0..bs * a).map(|i| ((i * 3 + 1) % (bn - 1)) as i32).collect();

                let ent_t = Tensor::<B, 3>::from_data(
                    TensorData::new(ent_vec, [bs, bn, base_cfg.entity_dim]),
                    &device,
                );
                let mask_t =
                    Tensor::<B, 2>::from_data(TensorData::new(mask_vec, [bs, bn]), &device);
                let pair_t = Tensor::<B, 3, Int>::from_data(
                    TensorData::new(pair_vec, [bs, bn, bn]),
                    &device,
                );
                let goal_t = Tensor::<B, 2>::from_data(
                    TensorData::new(goal_vec, [bs, base_cfg.goal_dim]),
                    &device,
                );
                let act_t = Tensor::<B, 3>::from_data(
                    TensorData::new(act_vec, [bs, a, base_cfg.action_dim]),
                    &device,
                );
                let actor_t =
                    Tensor::<B, 2, Int>::from_data(TensorData::new(actor_vec, [bs, a]), &device);
                let target_t =
                    Tensor::<B, 2, Int>::from_data(TensorData::new(target_vec, [bs, a]), &device);

                // Warmup 4 steps
                for _ in 0..4 {
                    let (o, lc) = model.forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        actor_t.clone(),
                        target_t.clone(),
                    );
                    let loss = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let grads = loss.backward();
                    model = optim.step(1e-4, model, grads);
                    model.apply_routing_bias_updates_device(&lc);
                }

                // Timed loop: accumulate routing counts on-device (0 host syncs inside loop!)
                let mut acc_counts: Option<Vec<Tensor<B, 1>>> = None;
                B::sync(&device).expect("pre-sync");
                let t0 = Instant::now();
                for _ in 0..iters {
                    let (o, lc) = model.forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        actor_t.clone(),
                        target_t.clone(),
                    );
                    let loss = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let grads = loss.backward();
                    model = optim.step(1e-4, model, grads);
                    acc_counts = Some(match acc_counts {
                        None => lc,
                        Some(prev) => prev
                            .into_iter()
                            .zip(lc)
                            .map(|(a_c, b_c)| a_c + b_c)
                            .collect(),
                    });
                }
                B::sync(&device).expect("post-sync");
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let sps = (bs as f64) / (ms / 1000.0);

                model.apply_routing_bias_updates_device(acc_counts.as_ref().unwrap());
                // Verify post-bench outputs remain finite
                let (o_chk, _) = model.forward_with_counts(
                    ent_t,
                    mask_t,
                    pair_t,
                    Some(goal_t),
                    act_t,
                    actor_t,
                    target_t,
                );
                let chk = o_chk
                    .value
                    .hl_logits
                    .mean()
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()[0];
                assert!(chk.is_finite(), "{label} N={bn}: non-finite post-bench output");

                println!(
                    "  {label:<7} B={bs} N={bn:2} A={a} ({} params): {ms:6.2} ms/step | {sps:8.0} samp/s",
                    cfg.total_model_params(),
                );
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "Wave 27A RTX 5070 Ti CUDA A/B benchmark (run with --release --features gpu-cuda -- --ignored --nocapture --test-threads=1)"]
    #[test]
    fn wave27a_cuda_v4_moe_benchmark() {
        use crate::v4_moe::select_top_k_row;
        use burn_autodiff::Autodiff;
        use burn_core::tensor::IndexingUpdateOp;
        use burn_cuda::{Cuda, CudaDevice};
        use std::time::Instant;

        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();

        // Exact Wave 25B host-sync reference implementation.
        let forward_host_sync_old =
            |moe: &V4MoeFfn<B>, x: Tensor<B, 3>, entity_mask: Option<&Tensor<B, 2>>| -> Tensor<B, 3> {
                let [b, n, d] = x.dims();
                let t = b * n;
                let k = moe.num_routed_experts;
                let top_k = moe.top_k;
                let dev = x.device();
                let x_flat = x.reshape([t, d]);
                let mut acc = moe.shared.forward(x_flat.clone(), moe.shared_d_ff);
                let scores = sigmoid(moe.router.forward(x_flat.clone()));
                let scores_host: Vec<f32> = scores
                    .clone()
                    .set_require_grad(false)
                    .into_data()
                    .to_vec::<f32>()
                    .expect("scores");
                let mask_host: Option<Vec<f32>> = entity_mask.map(|m| {
                    m.clone()
                        .set_require_grad(false)
                        .into_data()
                        .to_vec::<f32>()
                        .expect("mask")
                });
                let mut per_expert_tokens: Vec<Vec<i32>> = vec![Vec::new(); k];
                let mut sel_mask_flat = vec![0.0f32; t * k];
                let mut sel_idx = vec![0usize; top_k];
                let mut sel_key = vec![0.0f32; top_k];
                let mut tok_e = vec![0u32; top_k];
                let mut tok_w = vec![0.0f32; top_k];
                for tok in 0..t {
                    if let Some(ref mh) = mask_host
                        && mh[tok] <= 0.0
                    {
                        continue;
                    }
                    select_top_k_row(
                        &scores_host[tok * k..(tok + 1) * k],
                        &moe.routing_bias,
                        top_k,
                        &mut sel_idx,
                        &mut sel_key,
                        &mut tok_e,
                        &mut tok_w,
                    );
                    for &e in &tok_e {
                        let ei = e as usize;
                        per_expert_tokens[ei].push(tok as i32);
                        sel_mask_flat[tok * k + ei] = 1.0;
                    }
                }
                let sel_mask =
                    Tensor::<B, 2>::from_data(TensorData::new(sel_mask_flat, [t, k]), &dev)
                        .set_require_grad(false);
                let selected_scores = scores * sel_mask;
                let denom = selected_scores.clone().sum_dim(1).clamp_min(1e-20f32);
                let weights = selected_scores / denom;
                for (e, tok_ids) in per_expert_tokens.into_iter().enumerate() {
                    let cnt = tok_ids.len();
                    if cnt == 0 {
                        continue;
                    }
                    let idx_t =
                        Tensor::<B, 1, Int>::from_data(TensorData::new(tok_ids, [cnt]), &dev);
                    let x_e = x_flat.clone().select(0, idx_t.clone());
                    let y_e = moe.routed[e].forward(x_e, moe.expert_d_ff);
                    let w_e = weights
                        .clone()
                        .slice([0..t, e..e + 1])
                        .select(0, idx_t.clone());
                    acc = acc.select_assign(0, idx_t, y_e * w_e, IndexingUpdateOp::Add);
                }
                acc.reshape([b, n, d])
            };

        let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
        let mut moe = V4MoeFfn::<B>::new(&cfg, &device).expect("init moe");
        for (i, b) in moe.routing_bias_mut().iter_mut().enumerate() {
            *b = (i as f32 - 3.5) * 0.03;
        }
        let d = cfg.base.d_model;

        type MoeFwdFn<B> =
            dyn Fn(&V4MoeFfn<B>, Tensor<B, 3>, Option<&Tensor<B, 2>>) -> Tensor<B, 3>;
        let bench_fn = |label: &str,
                        moe: &V4MoeFfn<B>,
                        x_t: &Tensor<B, 3>,
                        mask_t: &Tensor<B, 2>,
                        w_loss: &Tensor<B, 3>,
                        iters: usize,
                        f: &MoeFwdFn<B>|
         -> f64 {
            for _ in 0..5 {
                let y = f(moe, x_t.clone().require_grad(), Some(mask_t));
                let loss = (y * w_loss.clone()).sum();
                let grads = loss.backward();
                let g_r = moe.router.weight.grad(&grads).expect("g_r");
                let g_s = moe.shared.down.weight.grad(&grads).expect("g_s");
                let g_e = moe.routed[0].down.weight.grad(&grads).expect("g_e");
                let _ = (g_r.sum() + g_s.sum() + g_e.sum())
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
            }
            B::sync(&device).expect("pre-sync");
            let t0 = Instant::now();
            for _ in 0..iters {
                let y = f(moe, x_t.clone().require_grad(), Some(mask_t));
                let loss = (y * w_loss.clone()).sum();
                let grads = loss.backward();
                let g_r = moe.router.weight.grad(&grads).expect("g_r");
                let g_s = moe.shared.down.weight.grad(&grads).expect("g_s");
                let g_e = moe.routed[0].down.weight.grad(&grads).expect("g_e");
                std::hint::black_box(g_r.sum() + g_s.sum() + g_e.sum());
            }
            B::sync(&device).expect("post-sync");
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let y = f(moe, x_t.clone().require_grad(), Some(mask_t));
            let grads = (y * w_loss.clone()).sum().backward();
            let check = moe
                .router
                .weight
                .grad(&grads)
                .unwrap()
                .sum()
                .into_data()
                .to_vec::<f32>()
                .unwrap()[0];
            assert!(check.is_finite(), "{label} non-finite grad");
            ms
        };

        println!("\n=== Wave 27A RTX 5070 Ti V4MoeFfn fwd+bwd benchmark (K=8, top_k=2, d=192, ff=128/128) ===");
        for &(bs, bn, iters) in &[(32usize, 16usize, 40usize), (128, 16, 30), (256, 32, 20)] {
            let t = bs * bn;
            let mut rng = SplitMix64::new(27_000 + t as u64);
            let x_vec: Vec<f32> = (0..t * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mask_vec: Vec<f32> = (0..t).map(|i| if i % 16 == 15 { 0.0 } else { 1.0 }).collect();
            let w_vec: Vec<f32> = (0..t * d).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();

            let x_t = Tensor::<B, 3>::from_data(TensorData::new(x_vec, [bs, bn, d]), &device);
            let mask_t = Tensor::<B, 2>::from_data(TensorData::new(mask_vec, [bs, bn]), &device);
            let w_loss = Tensor::<B, 3>::from_data(TensorData::new(w_vec, [bs, bn, d]), &device);

            let ms_old = bench_fn(
                "old_host_sync",
                &moe,
                &x_t,
                &mask_t,
                &w_loss,
                iters,
                &forward_host_sync_old,
            );
            let ms_new = bench_fn(
                "new_device_resident",
                &moe,
                &x_t,
                &mask_t,
                &w_loss,
                iters,
                &|m, x, mk| m.forward_device(x, mk).0,
            );

            println!(
                "T={t:4} (B={bs:3}xN={bn:2}): old_host_sync={ms_old:6.3}ms | new_device_resident={ms_new:6.3}ms | speedup={:5.2}x",
                ms_old / ms_new,
            );
        }
    }

    fn populate_active_moe_model<B: Backend>(
        model: &mut V4MoeModel<B>,
        device: &B::Device,
        seed: u64,
    ) {
        let base_cfg = model.config.base;
        let mut rng = SplitMix64::new(seed);
        let mut fill_vec = |len: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
                .collect()
        };
        let dt = backend_float_dtype::<B>();
        let pt_len = base_cfg.n_layers * base_cfg.n_heads * base_cfg.pair_buckets;
        let req = model.pair_table.val().is_require_grad();
        model.pair_table = Param::initialized(
            model.pair_table.id,
            Tensor::<B, 3>::from_data(
                TensorData::new(
                    fill_vec(pt_len, 0.2),
                    [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                ),
                (device, dt),
            )
            .set_require_grad(req),
        );
        if let Some(ref ptd) = model.pair_table_dyn {
            let req_d = ptd.val().is_require_grad();
            model.pair_table_dyn = Some(Param::initialized(
                ptd.id,
                Tensor::<B, 3>::from_data(
                    TensorData::new(
                        fill_vec(pt_len, 0.15),
                        [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                    ),
                    (device, dt),
                )
                .set_require_grad(req_d),
            ));
        }
        if let Some(ref mut fp) = model.film_proj {
            let fd = base_cfg.film_out_dim();
            let req_f = fp.weight.val().is_require_grad();
            fp.weight = Param::initialized(
                fp.weight.id,
                Tensor::<B, 2>::from_data(
                    TensorData::new(
                        fill_vec(base_cfg.goal_dim * fd, 0.05),
                        [base_cfg.goal_dim, fd],
                    ),
                    (device, dt),
                )
                .set_require_grad(req_f),
            );
        }
        for (l_idx, layer) in model.layers.iter_mut().enumerate() {
            if let Some(ref mut sg) = layer.smolgen_proj {
                let sg_out = 2 * base_cfg.n_heads;
                let req_s = sg.weight.val().is_require_grad();
                sg.weight = Param::initialized(
                    sg.weight.id,
                    Tensor::<B, 2>::from_data(
                        TensorData::new(
                            fill_vec(base_cfg.d_model * sg_out, 0.08),
                            [base_cfg.d_model, sg_out],
                        ),
                        (device, dt),
                    )
                    .set_require_grad(req_s),
                );
            }
            for (k, b) in layer.moe.routing_bias_mut().iter_mut().enumerate() {
                *b = ((k as f32 - 3.5) + (l_idx as f32) * 0.25) * 0.03;
            }
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_ndarray_wave31a_amp_bf16_fallback_and_smolgen_pad_h() {
        use crate::v4_burn::V4Model;
        use crate::v4_cpu::CpuV4Scratch;
        use crate::v4_moe::CpuV4MoeNetScratch;
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;

        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();

        // 1. NdArray amp_bf16=true fallback must be bit-exact vs FP32 + to_backend_model roundtrip
        for &smolgen in &[false, true] {
            let base_cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
            let cfg = base_cfg.with_moe(8, 2, 128, 128);
            let mut base = V4MoeModel::<B>::new(cfg, &device).expect("init moe");
            populate_active_moe_model(&mut base, &device, 31_100 + u64::from(smolgen));
            assert!(!base.is_amp_bf16() && !base.amp_bf16_active());

            let amp = base.clone().with_amp_bf16(true);
            assert!(amp.is_amp_bf16());
            assert!(amp.layers.iter().all(|l| l.is_amp_bf16() && l.moe.is_amp_bf16()));
            assert!(
                !amp.amp_bf16_active(),
                "NdArray lacks accelerated BF16 MMA and must stay FP32"
            );

            let (b, n, a) = (1usize, 16usize, 8usize);
            let mut rng = SplitMix64::new(31_110);
            let ent: Vec<f32> = (0..b * n * base_cfg.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mut mask = vec![1.0f32; b * n];
            mask[n - 1] = 0.0;
            let pairs: Vec<i32> = (0..b * n * n).map(|i| ((i * 17) % 2304) as i32).collect();
            let goal: Vec<f32> = (0..b * base_cfg.goal_dim)
                .map(|_| rng.next_f32() - 0.5)
                .collect();
            let acts: Vec<f32> = (0..b * a * base_cfg.action_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let actor: Vec<i32> = (0..b * a).map(|i| (i % (n - 1)) as i32).collect();
            let target: Vec<i32> = (0..b * a).map(|i| ((i * 3 + 1) % (n - 1)) as i32).collect();

            let ent_t = Tensor::<B, 3>::from_data(
                TensorData::new(ent, [b, n, base_cfg.entity_dim]),
                &device,
            );
            let mask_t = Tensor::<B, 2>::from_data(TensorData::new(mask, [b, n]), &device);
            let pair_t = Tensor::<B, 3, Int>::from_data(TensorData::new(pairs, [b, n, n]), &device);
            let goal_t =
                Tensor::<B, 2>::from_data(TensorData::new(goal, [b, base_cfg.goal_dim]), &device);
            let act_t = Tensor::<B, 3>::from_data(
                TensorData::new(acts, [b, a, base_cfg.action_dim]),
                &device,
            );
            let actor_t = Tensor::<B, 2, Int>::from_data(TensorData::new(actor, [b, a]), &device);
            let target_t = Tensor::<B, 2, Int>::from_data(TensorData::new(target, [b, a]), &device);

            let (o_fp, _) = base.forward_with_counts(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                actor_t.clone(),
                target_t.clone(),
            );
            let (o_amp, _) = amp.forward_with_counts(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                actor_t.clone(),
                target_t.clone(),
            );
            assert_eq!(
                o_fp.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap(),
                o_amp.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap(),
            );
            assert_eq!(
                o_fp.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap(),
                o_amp.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap(),
            );

            // to_backend_model -> NdArray<f32> (inference backend)
            let inf = base.to_backend_model::<NdArray<f32>>(&device);
            let (o_inf, _) = inf.forward_with_counts(
                ent_t.inner(),
                mask_t.inner(),
                pair_t.inner(),
                Some(goal_t.inner()),
                act_t.inner(),
                actor_t.inner(),
                target_t.inner(),
            );
            assert_eq!(
                o_fp.value.hl_logits.into_data().to_vec::<f32>().unwrap(),
                o_inf.value.hl_logits.into_data().to_vec::<f32>().unwrap(),
            );
        }

        // 2. N=70 Smolgen (H=6 -> pad_h=16) parity vs CpuV4MoeNet & CpuV4Net on NdArray
        let smol_cfg = V4Config::tactical_192x3().with_smolgen(true);
        let moe_cfg = smol_cfg.with_moe(8, 2, 128, 128);
        let n = 70usize;
        let a = 8usize;
        let mut rng = SplitMix64::new(31_170);
        let ent: Vec<f32> = (0..n * smol_cfg.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut mask = vec![1.0f32; n];
        mask[n - 1] = 0.0;
        let pairs_i32: Vec<i32> = (0..n * n).map(|i| ((i * 29 + 3) % 2304) as i32).collect();
        let pairs_u32: Vec<u32> = pairs_i32.iter().map(|&c| c as u32).collect();
        let goal: Vec<f32> = (0..smol_cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
        let acts: Vec<f32> = (0..a * smol_cfg.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actor_i32: Vec<i32> = (0..a).map(|i| (i % (n - 2)) as i32).collect();
        let target_i32: Vec<i32> = (0..a).map(|i| ((i * 5 + 1) % (n - 2)) as i32).collect();
        let actor_i16: Vec<i16> = actor_i32.iter().map(|&v| v as i16).collect();
        let target_i16: Vec<i16> = target_i32.iter().map(|&v| v as i16).collect();

        let ent_t = Tensor::<NdArray<f32>, 3>::from_data(
            TensorData::new(ent.clone(), [1, n, smol_cfg.entity_dim]),
            &device,
        );
        let mask_t =
            Tensor::<NdArray<f32>, 2>::from_data(TensorData::new(mask.clone(), [1, n]), &device);
        let pair_t = Tensor::<NdArray<f32>, 3, Int>::from_data(
            TensorData::new(pairs_i32.clone(), [1, n, n]),
            &device,
        );
        let goal_t = Tensor::<NdArray<f32>, 2>::from_data(
            TensorData::new(goal.clone(), [1, smol_cfg.goal_dim]),
            &device,
        );
        let act_t = Tensor::<NdArray<f32>, 3>::from_data(
            TensorData::new(acts.clone(), [1, a, smol_cfg.action_dim]),
            &device,
        );
        let actor_t =
            Tensor::<NdArray<f32>, 2, Int>::from_data(TensorData::new(actor_i32, [1, a]), &device);
        let target_t =
            Tensor::<NdArray<f32>, 2, Int>::from_data(TensorData::new(target_i32, [1, a]), &device);

        // MoE N=70
        let mut moe_m = V4MoeModel::<NdArray<f32>>::new(moe_cfg, &device).expect("moe n70");
        populate_active_moe_model(&mut moe_m, &device, 31_171);
        let (moe_out, _) = moe_m.forward_with_counts(
            ent_t.clone(),
            mask_t.clone(),
            pair_t.clone(),
            Some(goal_t.clone()),
            act_t.clone(),
            actor_t.clone(),
            target_t.clone(),
        );
        let moe_cpu = moe_m.to_cpu_moe_net();
        let mut moe_sc = CpuV4MoeNetScratch::for_config(&moe_cfg, n, a, 2);
        moe_cpu.forward_trunk(&ent, &mask, &pairs_u32, &goal, &mut moe_sc);
        let _ = moe_cpu.forward_value(&mut moe_sc);
        let moe_hl_err = moe_out
            .value
            .hl_logits
            .into_data()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(moe_sc.hl_logits())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(moe_hl_err < 1e-4, "NdArray MoE N=70 Smolgen hl_err={moe_hl_err}");

        // Dense V4Model N=70
        let mut dense_m = V4Model::<NdArray<f32>>::new(smol_cfg, &device);
        let pt_len = smol_cfg.n_layers * smol_cfg.n_heads * smol_cfg.pair_buckets;
        let pt_v: Vec<f32> = (0..pt_len).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.2).collect();
        let ptd_v: Vec<f32> = (0..pt_len).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.15).collect();
        dense_m.pair_table = Param::initialized(
            dense_m.pair_table.id,
            Tensor::from_data(
                TensorData::new(pt_v, [smol_cfg.n_layers, smol_cfg.n_heads, smol_cfg.pair_buckets]),
                &device,
            ),
        );
        dense_m.pair_table_dyn = Some(Param::initialized(
            dense_m.pair_table_dyn.as_ref().unwrap().id,
            Tensor::from_data(
                TensorData::new(ptd_v, [smol_cfg.n_layers, smol_cfg.n_heads, smol_cfg.pair_buckets]),
                &device,
            ),
        ));
        for l in &mut dense_m.layers {
            let sg = l.smolgen_proj.as_mut().unwrap();
            let sg_v: Vec<f32> = (0..smol_cfg.d_model * 2 * smol_cfg.n_heads)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.08)
                .collect();
            sg.weight = Param::initialized(
                sg.weight.id,
                Tensor::from_data(
                    TensorData::new(sg_v, [smol_cfg.d_model, 2 * smol_cfg.n_heads]),
                    &device,
                ),
            );
        }
        let dense_out = dense_m.forward(
            ent_t,
            mask_t,
            pair_t,
            Some(goal_t),
            act_t,
            actor_t,
            target_t,
        );
        let dense_cpu = dense_m.to_cpu_v4();
        let mut dense_sc = CpuV4Scratch::for_config(&smol_cfg, n, a, 2);
        dense_cpu.forward_trunk(&ent, &mask, &pairs_u32, &goal, &mut dense_sc);
        let _ = dense_cpu.forward_value(&mut dense_sc);
        let mut pol_cpu = vec![0.0f32; a];
        let mut q_cpu = vec![0.0f32; a];
        dense_cpu.forward_policy_q_into(&acts, &actor_i16, &target_i16, &mut dense_sc, &mut pol_cpu, &mut q_cpu);
        let dense_hl_err = dense_out
            .value
            .hl_logits
            .into_data()
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .zip(dense_sc.hl_logits())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(dense_hl_err < 1e-4, "NdArray Dense N=70 Smolgen hl_err={dense_hl_err}");
    }

    #[cfg(feature = "gpu-cuda")]
    struct Wave28SwitchResetGuard;
    #[cfg(feature = "gpu-cuda")]
    impl Drop for Wave28SwitchResetGuard {
        fn drop(&mut self) {
            crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
            crate::v4_cuda_kernels::set_wave28_switches(true, true);
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn burn_cuda_wave31a_smolgen_pad_h_fallback_parity() {
        use crate::v4_burn::V4Model;
        use crate::v4_cpu::CpuV4Scratch;
        use crate::v4_moe::CpuV4MoeNetScratch;
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};

        type AdC = Autodiff<Cuda<f32>>;
        let _guard = Wave28SwitchResetGuard;
        let device = CudaDevice::default();

        let smol_cfg = V4Config::tactical_192x3().with_smolgen(true);
        let moe_cfg = smol_cfg.with_moe(8, 2, 128, 128);
        let b = 2usize;
        let a = 8usize;

        // Test BOTH N=32 (forced W28=false fallback — where H=6 previously gave 3.24e-1 error!)
        // AND N=70 (automatic N>64 fallback) in FP32 and AMP-BF16 for BOTH V4Model and V4MoeModel.
        for &(n, force_fallback) in &[(32usize, true), (70usize, false)] {
            if force_fallback {
                crate::v4_cuda_kernels::set_wave28_switches(false, false);
            } else {
                crate::v4_cuda_kernels::set_wave28_switches(true, true);
            }

            let mut rng = SplitMix64::new(31_200 + n as u64);
            let mut fill = |len: usize, scale: f32| -> Vec<f32> {
                (0..len)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
                    .collect()
            };
            let ent = fill(b * n * smol_cfg.entity_dim, 1.0);
            let mut mask = vec![1.0f32; b * n];
            mask[n - 1] = 0.0;
            mask[2 * n - 1] = 0.0;
            let pairs_i32: Vec<i32> = (0..b * n * n).map(|k| ((k * 31 + 7) % 2304) as i32).collect();
            let goal = fill(b * smol_cfg.goal_dim, 0.5);
            let acts = fill(b * a * smol_cfg.action_dim, 1.0);
            let actor_i32: Vec<i32> = (0..b * a).map(|i| (i % (n - 2)) as i32).collect();
            let target_i32: Vec<i32> = (0..b * a).map(|i| ((i * 3 + 1) % (n - 2)) as i32).collect();

            let ent_t = Tensor::<AdC, 3>::from_data(
                TensorData::new(ent.clone(), [b, n, smol_cfg.entity_dim]),
                &device,
            );
            let mask_t =
                Tensor::<AdC, 2>::from_data(TensorData::new(mask.clone(), [b, n]), &device);
            let pair_t = Tensor::<AdC, 3, Int>::from_data(
                TensorData::new(pairs_i32.clone(), [b, n, n]),
                &device,
            );
            let goal_t = Tensor::<AdC, 2>::from_data(
                TensorData::new(goal.clone(), [b, smol_cfg.goal_dim]),
                &device,
            );
            let act_t = Tensor::<AdC, 3>::from_data(
                TensorData::new(acts.clone(), [b, a, smol_cfg.action_dim]),
                &device,
            );
            let actor_t = Tensor::<AdC, 2, Int>::from_data(
                TensorData::new(actor_i32.clone(), [b, a]),
                &device,
            );
            let target_t = Tensor::<AdC, 2, Int>::from_data(
                TensorData::new(target_i32.clone(), [b, a]),
                &device,
            );

            // --- Dense V4Model vs CpuV4Net ---
            let mut dense = V4Model::<AdC>::new(smol_cfg, &device);
            let pt_len = smol_cfg.n_layers * smol_cfg.n_heads * smol_cfg.pair_buckets;
            dense.pair_table = Param::initialized(
                dense.pair_table.id,
                Tensor::from_data(
                    TensorData::new(
                        fill(pt_len, 0.2),
                        [smol_cfg.n_layers, smol_cfg.n_heads, smol_cfg.pair_buckets],
                    ),
                    &device,
                )
                .require_grad(),
            );
            dense.pair_table_dyn = Some(Param::initialized(
                dense.pair_table_dyn.as_ref().unwrap().id,
                Tensor::from_data(
                    TensorData::new(
                        fill(pt_len, 0.15),
                        [smol_cfg.n_layers, smol_cfg.n_heads, smol_cfg.pair_buckets],
                    ),
                    &device,
                )
                .require_grad(),
            ));
            if let Some(ref mut fp) = dense.film_proj {
                let fd = smol_cfg.film_out_dim();
                fp.weight = Param::initialized(
                    fp.weight.id,
                    Tensor::from_data(
                        TensorData::new(fill(smol_cfg.goal_dim * fd, 0.05), [smol_cfg.goal_dim, fd]),
                        &device,
                    )
                    .require_grad(),
                );
            }
            for l in &mut dense.layers {
                let sg = l.smolgen_proj.as_mut().unwrap();
                sg.weight = Param::initialized(
                    sg.weight.id,
                    Tensor::from_data(
                        TensorData::new(
                            fill(smol_cfg.d_model * 2 * smol_cfg.n_heads, 0.08),
                            [smol_cfg.d_model, 2 * smol_cfg.n_heads],
                        ),
                        &device,
                    )
                    .require_grad(),
                );
            }
            let dense_cpu = dense.to_cpu_v4();
            let mut dense_sc = CpuV4Scratch::for_config(&smol_cfg, n, a, 2);

            for &(amp, tol) in &[(false, 2e-3f32), (true, 5e-2f32)] {
                let m = dense.clone().with_amp_bf16(amp);
                let out = m.forward(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                let hl_b = out.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
                let pol_b = out
                    .policy_q
                    .policy_logits
                    .clone()
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                let mut max_hl = 0.0f32;
                let mut max_pol = 0.0f32;
                for bi in 0..b {
                    let pair_u32: Vec<u32> = pairs_i32[bi * n * n..(bi + 1) * n * n]
                        .iter()
                        .map(|&v| v as u32)
                        .collect();
                    let a_i16: Vec<i16> = actor_i32[bi * a..(bi + 1) * a]
                        .iter()
                        .map(|&v| v as i16)
                        .collect();
                    let t_i16: Vec<i16> = target_i32[bi * a..(bi + 1) * a]
                        .iter()
                        .map(|&v| v as i16)
                        .collect();
                    dense_cpu.forward_trunk(
                        &ent[bi * n * smol_cfg.entity_dim..(bi + 1) * n * smol_cfg.entity_dim],
                        &mask[bi * n..(bi + 1) * n],
                        &pair_u32,
                        &goal[bi * smol_cfg.goal_dim..(bi + 1) * smol_cfg.goal_dim],
                        &mut dense_sc,
                    );
                    let _ = dense_cpu.forward_value(&mut dense_sc);
                    let mut p_c = vec![0.0f32; a];
                    let mut q_c = vec![0.0f32; a];
                    dense_cpu.forward_policy_q_into(
                        &acts[bi * a * smol_cfg.action_dim..(bi + 1) * a * smol_cfg.action_dim],
                        &a_i16,
                        &t_i16,
                        &mut dense_sc,
                        &mut p_c,
                        &mut q_c,
                    );
                    for (x, y) in dense_sc
                        .hl_logits()
                        .iter()
                        .zip(&hl_b[bi * smol_cfg.hl_bins..(bi + 1) * smol_cfg.hl_bins])
                    {
                        max_hl = max_hl.max((x - y).abs());
                    }
                    for (x, y) in p_c.iter().zip(&pol_b[bi * a..(bi + 1) * a]) {
                        max_pol = max_pol.max((x - y).abs());
                    }
                }
                assert!(
                    max_hl < tol && max_pol < tol,
                    "CUDA V4Model Smolgen pad_h fallback N={n} amp={amp}: hl={max_hl:.3e} pol={max_pol:.3e} (tol={tol:.3e})"
                );
                let grads = (out.value.hl_logits.powf_scalar(2.0).mean()
                    + out.policy_q.policy_logits.powf_scalar(2.0).mean())
                .backward();
                let ptd_g = m
                    .pair_table_dyn
                    .as_ref()
                    .unwrap()
                    .grad(&grads)
                    .expect("dense ptd grad")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                assert_grad_nonzero_finite(&format!("dense_n{n}_amp{amp}_ptd"), &ptd_g);
                let sg_g = m.layers[0]
                    .smolgen_proj
                    .as_ref()
                    .unwrap()
                    .weight
                    .grad(&grads)
                    .expect("dense sg grad")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                assert_grad_nonzero_finite(&format!("dense_n{n}_amp{amp}_sg"), &sg_g);
                println!(
                    "  [pad_h] V4Model    N={n} amp={amp:<5} fallback={force_fallback:<5}: hl={max_hl:.3e} pol={max_pol:.3e}"
                );
            }

            // --- MoE V4MoeModel vs CpuV4MoeNet ---
            let mut moe = V4MoeModel::<AdC>::new(moe_cfg, &device).expect("init moe");
            populate_active_moe_model(&mut moe, &device, 31_250 + n as u64);
            let moe_cpu = moe.to_cpu_moe_net();
            let mut moe_sc = CpuV4MoeNetScratch::for_config(&moe_cfg, n, a, 2);

            let mut fp_moe_counts: Option<Vec<Vec<u64>>> = None;
            for &(amp, base_tol) in &[(false, 2e-3f32), (true, 5e-2f32)] {
                let m = moe.clone().with_amp_bf16(amp);
                let (out, lcs) = m.forward_with_counts(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                let counts: Vec<Vec<u64>> = lcs
                    .iter()
                    .map(|c| {
                        c.clone()
                            .into_data()
                            .to_vec::<f32>()
                            .unwrap()
                            .iter()
                            .map(|v| v.round() as u64)
                            .collect()
                    })
                    .collect();
                let same_route = match &fp_moe_counts {
                    None => {
                        fp_moe_counts = Some(counts);
                        true
                    }
                    Some(fp_c) => *fp_c == counts,
                };
                let tol = if amp && !same_route { 1.5e-1f32 } else { base_tol };
                let hl_b = out.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
                let pol_b = out
                    .policy_q
                    .policy_logits
                    .clone()
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                let mut max_hl = 0.0f32;
                let mut max_pol = 0.0f32;
                for bi in 0..b {
                    let pair_u32: Vec<u32> = pairs_i32[bi * n * n..(bi + 1) * n * n]
                        .iter()
                        .map(|&v| v as u32)
                        .collect();
                    let a_i16: Vec<i16> = actor_i32[bi * a..(bi + 1) * a]
                        .iter()
                        .map(|&v| v as i16)
                        .collect();
                    let t_i16: Vec<i16> = target_i32[bi * a..(bi + 1) * a]
                        .iter()
                        .map(|&v| v as i16)
                        .collect();
                    moe_cpu.forward_trunk(
                        &ent[bi * n * smol_cfg.entity_dim..(bi + 1) * n * smol_cfg.entity_dim],
                        &mask[bi * n..(bi + 1) * n],
                        &pair_u32,
                        &goal[bi * smol_cfg.goal_dim..(bi + 1) * smol_cfg.goal_dim],
                        &mut moe_sc,
                    );
                    let _ = moe_cpu.forward_value(&mut moe_sc);
                    let mut p_c = vec![0.0f32; a];
                    let mut q_c = vec![0.0f32; a];
                    moe_cpu.forward_policy_q_into(
                        &acts[bi * a * smol_cfg.action_dim..(bi + 1) * a * smol_cfg.action_dim],
                        &a_i16,
                        &t_i16,
                        &mut moe_sc,
                        &mut p_c,
                        &mut q_c,
                    );
                    for (x, y) in moe_sc
                        .hl_logits()
                        .iter()
                        .zip(&hl_b[bi * smol_cfg.hl_bins..(bi + 1) * smol_cfg.hl_bins])
                    {
                        max_hl = max_hl.max((x - y).abs());
                    }
                    for (x, y) in p_c.iter().zip(&pol_b[bi * a..(bi + 1) * a]) {
                        max_pol = max_pol.max((x - y).abs());
                    }
                }
                assert!(
                    max_hl < tol && max_pol < tol,
                    "CUDA V4MoeModel Smolgen pad_h fallback N={n} amp={amp} (same_route={same_route}): hl={max_hl:.3e} pol={max_pol:.3e} (tol={tol:.3e})"
                );
                let grads = (out.value.hl_logits.powf_scalar(2.0).mean()
                    + out.policy_q.policy_logits.powf_scalar(2.0).mean())
                .backward();
                let ptd_g = m
                    .pair_table_dyn
                    .as_ref()
                    .unwrap()
                    .grad(&grads)
                    .expect("moe ptd grad")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                assert_grad_nonzero_finite(&format!("moe_n{n}_amp{amp}_ptd"), &ptd_g);
                let sg_g = m.layers[0]
                    .smolgen_proj
                    .as_ref()
                    .unwrap()
                    .weight
                    .grad(&grads)
                    .expect("moe sg grad")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                assert_grad_nonzero_finite(&format!("moe_n{n}_amp{amp}_sg"), &sg_g);
                println!(
                    "  [pad_h] V4MoeModel N={n} amp={amp:<5} fallback={force_fallback:<5}: hl={max_hl:.3e} pol={max_pol:.3e}"
                );
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn burn_cuda_wave31a_moe_amp_bf16_pure_bf16_and_w28_parity() {
        use crate::v4_moe::CpuV4MoeNetScratch;
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};

        type AdC = Autodiff<Cuda<f32>>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave28SwitchResetGuard;
        let device = CudaDevice::default();

        let b = 2usize;
        let a = 8usize;

        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let base_cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
            let cfg = base_cfg.with_moe(8, 2, 128, 128);
            let mut model_fp32 = V4MoeModel::<AdC>::new(cfg, &device).expect("init moe");
            populate_active_moe_model(&mut model_fp32, &device, 31_300 + u64::from(smolgen));
            let model_amp = model_fp32.clone().with_amp_bf16(true);
            assert!(model_amp.amp_bf16_active(), "RTX 5070 Ti must activate AMP-BF16");
            assert!(
                model_amp
                    .layers
                    .iter()
                    .all(|l| l.amp_bf16_active() && l.moe.amp_bf16_active())
            );

            let cpu = model_fp32.to_cpu_moe_net();
            let model_bf16 = model_fp32.cast_to_bf16_inference(&device);
            assert_eq!(
                model_bf16.enc_linear.weight.val().dtype(),
                DType::BF16,
                "pure Cuda<bf16> weights must be BF16 even after Cuda<f32> in same process"
            );
            assert_eq!(
                model_bf16.layers[0].moe.shared.gate_up.weight.val().dtype(),
                DType::BF16
            );

            // Roundtrip to_cpu_moe_net from pure Cuda<bf16>
            let cpu_from_bf16 = model_bf16.to_cpu_moe_net();
            let w_rt_err = cpu
                .trunk_weights()
                .iter()
                .zip(cpu_from_bf16.trunk_weights().iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(w_rt_err < 2e-3, "{label}: pure BF16 roundtrip trunk w_rt_err={w_rt_err}");

            for &n in &[32usize, 64usize, 70usize] {
                let mut rng = SplitMix64::new(31_400 + n as u64 + if smolgen { 1000 } else { 0 });
                let mut fill = |len: usize, scale: f32| -> Vec<f32> {
                    (0..len)
                        .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
                        .collect()
                };
                let ent = fill(b * n * base_cfg.entity_dim, 1.0);
                let mut mask = vec![1.0f32; b * n];
                mask[n - 1] = 0.0;
                mask[2 * n - 1] = 0.0;
                let pairs_i32: Vec<i32> =
                    (0..b * n * n).map(|k| ((k * 19 + 5) % 2304) as i32).collect();
                let goal = fill(b * base_cfg.goal_dim, 0.5);
                let acts = fill(b * a * base_cfg.action_dim, 1.0);
                let actor_i32: Vec<i32> = (0..b * a)
                    .map(|i| if i % 5 == 0 { -1 } else { (i % (n - 2)) as i32 })
                    .collect();
                let target_i32: Vec<i32> = (0..b * a)
                    .map(|i| if i % 4 == 0 { -1 } else { ((i * 3 + 1) % (n - 2)) as i32 })
                    .collect();

                let ent_t = Tensor::<AdC, 3>::from_data(
                    TensorData::new(ent.clone(), [b, n, base_cfg.entity_dim]),
                    &device,
                );
                let mask_t =
                    Tensor::<AdC, 2>::from_data(TensorData::new(mask.clone(), [b, n]), &device);
                let pair_t = Tensor::<AdC, 3, Int>::from_data(
                    TensorData::new(pairs_i32.clone(), [b, n, n]),
                    &device,
                );
                let goal_t = Tensor::<AdC, 2>::from_data(
                    TensorData::new(goal.clone(), [b, base_cfg.goal_dim]),
                    &device,
                );
                let act_t = Tensor::<AdC, 3>::from_data(
                    TensorData::new(acts.clone(), [b, a, base_cfg.action_dim]),
                    &device,
                );
                let actor_t = Tensor::<AdC, 2, Int>::from_data(
                    TensorData::new(actor_i32.clone(), [b, a]),
                    &device,
                );
                let target_t = Tensor::<AdC, 2, Int>::from_data(
                    TensorData::new(target_i32.clone(), [b, a]),
                    &device,
                );

                // Reference CPU outputs
                let mut sc = CpuV4MoeNetScratch::for_config(&cfg, n, a, 2);
                let mut cpu_hl = Vec::with_capacity(b * base_cfg.hl_bins);
                let mut cpu_pol = Vec::with_capacity(b * a);
                let mut cpu_q = Vec::with_capacity(b * a);
                for bi in 0..b {
                    let pair_u32: Vec<u32> = pairs_i32[bi * n * n..(bi + 1) * n * n]
                        .iter()
                        .map(|&v| v as u32)
                        .collect();
                    let a_i16: Vec<i16> = actor_i32[bi * a..(bi + 1) * a]
                        .iter()
                        .map(|&v| v as i16)
                        .collect();
                    let t_i16: Vec<i16> = target_i32[bi * a..(bi + 1) * a]
                        .iter()
                        .map(|&v| v as i16)
                        .collect();
                    cpu.forward_trunk(
                        &ent[bi * n * base_cfg.entity_dim..(bi + 1) * n * base_cfg.entity_dim],
                        &mask[bi * n..(bi + 1) * n],
                        &pair_u32,
                        &goal[bi * base_cfg.goal_dim..(bi + 1) * base_cfg.goal_dim],
                        &mut sc,
                    );
                    let _ = cpu.forward_value(&mut sc);
                    let mut p_c = vec![0.0f32; a];
                    let mut q_c = vec![0.0f32; a];
                    cpu.forward_policy_q_into(
                        &acts[bi * a * base_cfg.action_dim..(bi + 1) * a * base_cfg.action_dim],
                        &a_i16,
                        &t_i16,
                        &mut sc,
                        &mut p_c,
                        &mut q_c,
                    );
                    cpu_hl.extend_from_slice(sc.hl_logits());
                    cpu_pol.extend_from_slice(&p_c);
                    cpu_q.extend_from_slice(&q_c);
                }

                let max_diff = |xs: &[f32], ys: &[f32]| -> f32 {
                    xs.iter().zip(ys.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
                };
                let valid_tokens = mask.iter().filter(|&&m| m > 0.0).count() as u64;

                // 1) FP32 + W28 (or N=70 fallback)
                let (o_fp, lc_fp) = model_fp32.forward_with_counts(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                let fp_hl = max_diff(
                    &o_fp.value.hl_logits.into_data().to_vec::<f32>().unwrap(),
                    &cpu_hl,
                );
                let fp_pol = max_diff(
                    &o_fp.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(),
                    &cpu_pol,
                );
                let fp_q = max_diff(
                    &o_fp.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap(),
                    &cpu_q,
                );
                assert!(
                    fp_hl < 2e-3 && fp_pol < 2e-3 && fp_q < 2e-3,
                    "{label} N={n} FP32+W28 parity failed: hl={fp_hl:.3e} pol={fp_pol:.3e} q={fp_q:.3e}"
                );
                for c in &lc_fp {
                    assert_eq!(c.dtype(), DType::F32);
                    let sum: u64 = c
                        .clone()
                        .into_data()
                        .to_vec::<f32>()
                        .unwrap()
                        .iter()
                        .map(|v| v.round() as u64)
                        .sum();
                    assert_eq!(sum, valid_tokens * cfg.top_k as u64);
                }

                let mean_diff = |xs: &[f32], ys: &[f32]| -> f32 {
                    let s: f32 = xs.iter().zip(ys.iter()).map(|(x, y)| (x - y).abs()).sum();
                    s / (xs.len().max(1) as f32)
                };
                let extract_counts = |lcs: &[Tensor<AdC, 1>]| -> Vec<Vec<u64>> {
                    lcs.iter()
                        .map(|c| {
                            c.clone()
                                .into_data()
                                .to_vec::<f32>()
                                .unwrap()
                                .iter()
                                .map(|v| v.round() as u64)
                                .collect()
                        })
                        .collect()
                };
                let fp_counts = extract_counts(&lc_fp);

                // 2) AMP-BF16 + W28 (or N=70 fallback) + full gradient audit
                let (o_amp, lc_amp) = model_amp.forward_with_counts(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                assert_eq!(o_amp.value.hl_logits.dtype(), DType::F32);
                assert_eq!(o_amp.policy_q.policy_logits.dtype(), DType::F32);
                for c in &lc_amp {
                    assert_eq!(c.dtype(), DType::F32);
                }
                let amp_counts = extract_counts(&lc_amp);
                let amp_counts_exact = amp_counts == fp_counts;
                let amp_hl_v = o_amp.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
                let amp_pol_v = o_amp.policy_q.policy_logits.clone().into_data().to_vec::<f32>().unwrap();
                let amp_q_v = o_amp.policy_q.sibling_q.clone().into_data().to_vec::<f32>().unwrap();
                let amp_hl = max_diff(&amp_hl_v, &cpu_hl);
                let amp_pol = max_diff(&amp_pol_v, &cpu_pol);
                let amp_q = max_diff(&amp_q_v, &cpu_q);
                let amp_q_mean = mean_diff(&amp_q_v, &cpu_q);
                // Strict BF16 bound when discrete Top-k routing is identical; allow single-token
                // boundary flip under BF16 perturbation while keeping mean_abs tight.
                let (amp_max_tol, amp_mean_tol) = if amp_counts_exact {
                    (2.5e-2f32, 1.5e-2f32)
                } else {
                    (1.5e-1f32, 2.5e-2f32)
                };
                assert!(
                    amp_hl < amp_max_tol
                        && amp_pol < amp_max_tol
                        && amp_q < amp_max_tol
                        && amp_q_mean < amp_mean_tol,
                    "{label} N={n} AMP-BF16+W28 parity failed (same_route={amp_counts_exact}): hl={amp_hl:.3e} pol={amp_pol:.3e} q={amp_q:.3e} q_mean={amp_q_mean:.3e}"
                );
                let loss = o_amp.value.hl_logits.powf_scalar(2.0).mean()
                    + o_amp.policy_q.policy_logits.powf_scalar(2.0).mean()
                    + o_amp.policy_q.sibling_q.powf_scalar(2.0).mean();
                let grads = loss.backward();
                for (l_idx, layer) in model_amp.layers.iter().enumerate() {
                    let rw_g = layer
                        .moe
                        .router
                        .weight
                        .grad(&grads)
                        .expect("amp router grad");
                    assert_eq!(rw_g.dtype(), DType::F32);
                    assert_grad_nonzero_finite(
                        &format!("{label}_n{n}_L{l_idx}_router"),
                        &rw_g.into_data().to_vec::<f32>().unwrap(),
                    );
                    let sd_g = layer
                        .moe
                        .shared
                        .down
                        .weight
                        .grad(&grads)
                        .expect("amp shared grad");
                    assert_eq!(sd_g.dtype(), DType::F32);
                    assert_grad_nonzero_finite(
                        &format!("{label}_n{n}_L{l_idx}_shared_dn"),
                        &sd_g.into_data().to_vec::<f32>().unwrap(),
                    );
                    let qkv_g = layer.qkv.weight.grad(&grads).expect("amp qkv grad");
                    assert_eq!(qkv_g.dtype(), DType::F32);
                    assert_grad_nonzero_finite(
                        &format!("{label}_n{n}_L{l_idx}_qkv"),
                        &qkv_g.into_data().to_vec::<f32>().unwrap(),
                    );
                }
                let pt_g = model_amp.pair_table.grad(&grads).expect("amp pt grad");
                assert_eq!(pt_g.dtype(), DType::F32);
                assert_grad_nonzero_finite(
                    &format!("{label}_n{n}_pt"),
                    &pt_g.into_data().to_vec::<f32>().unwrap(),
                );
                if let Some(ref ptd) = model_amp.pair_table_dyn {
                    let ptd_g = ptd.grad(&grads).expect("amp ptd grad");
                    assert_eq!(ptd_g.dtype(), DType::F32);
                    assert_grad_nonzero_finite(
                        &format!("{label}_n{n}_ptd"),
                        &ptd_g.into_data().to_vec::<f32>().unwrap(),
                    );
                }

                // 3) Pure Cuda<bf16, i32> inference + W28 (or N=70 fallback)
                let ent_bf = Tensor::<CudaBf16, 3>::from_data(
                    TensorData::new(ent, [b, n, base_cfg.entity_dim]),
                    (&device, DType::BF16),
                );
                let mask_bf = Tensor::<CudaBf16, 2>::from_data(
                    TensorData::new(mask, [b, n]),
                    (&device, DType::BF16),
                );
                let pair_bf = Tensor::<CudaBf16, 3, Int>::from_data(
                    TensorData::new(pairs_i32, [b, n, n]),
                    &device,
                );
                let goal_bf = Tensor::<CudaBf16, 2>::from_data(
                    TensorData::new(goal, [b, base_cfg.goal_dim]),
                    (&device, DType::BF16),
                );
                let act_bf = Tensor::<CudaBf16, 3>::from_data(
                    TensorData::new(acts, [b, a, base_cfg.action_dim]),
                    (&device, DType::BF16),
                );
                let actor_bf = Tensor::<CudaBf16, 2, Int>::from_data(
                    TensorData::new(actor_i32, [b, a]),
                    &device,
                );
                let target_bf = Tensor::<CudaBf16, 2, Int>::from_data(
                    TensorData::new(target_i32, [b, a]),
                    &device,
                );
                let (o_bf, lc_bf) = model_bf16.forward_with_counts(
                    ent_bf,
                    mask_bf,
                    pair_bf,
                    Some(goal_bf),
                    act_bf,
                    actor_bf,
                    target_bf,
                );
                let bf_hl_v = o_bf
                    .value
                    .hl_logits
                    .into_data()
                    .convert::<f32>()
                    .to_vec::<f32>()
                    .unwrap();
                let bf_pol_v = o_bf
                    .policy_q
                    .policy_logits
                    .into_data()
                    .convert::<f32>()
                    .to_vec::<f32>()
                    .unwrap();
                let bf_q_v = o_bf
                    .policy_q
                    .sibling_q
                    .into_data()
                    .convert::<f32>()
                    .to_vec::<f32>()
                    .unwrap();
                let bf_hl = max_diff(&bf_hl_v, &cpu_hl);
                let bf_pol = max_diff(&bf_pol_v, &cpu_pol);
                let bf_q = max_diff(&bf_q_v, &cpu_q);
                let bf_q_mean = mean_diff(&bf_q_v, &cpu_q);
                let mut bf_counts = Vec::with_capacity(lc_bf.len());
                for c in &lc_bf {
                    assert_eq!(c.dtype(), DType::F32, "pure Cuda<bf16> counts_dev must be FP32");
                    let cv: Vec<u64> = c
                        .clone()
                        .into_data()
                        .to_vec::<f32>()
                        .unwrap()
                        .iter()
                        .map(|v| v.round() as u64)
                        .collect();
                    let sum: u64 = cv.iter().sum();
                    assert_eq!(sum, valid_tokens * cfg.top_k as u64);
                    bf_counts.push(cv);
                }
                let bf_counts_exact = bf_counts == fp_counts;
                let (bf_max_tol, bf_mean_tol) = if bf_counts_exact {
                    (3.5e-2f32, 1.5e-2f32)
                } else {
                    (1.5e-1f32, 2.5e-2f32)
                };
                assert!(
                    bf_hl < bf_max_tol
                        && bf_pol < bf_max_tol
                        && bf_q < bf_max_tol
                        && bf_q_mean < bf_mean_tol,
                    "{label} N={n} pure Cuda<bf16> parity failed (same_route={bf_counts_exact}): hl={bf_hl:.3e} pol={bf_pol:.3e} q={bf_q:.3e} q_mean={bf_q_mean:.3e}"
                );
                println!(
                    "  [W31A parity] {label:<7} N={n:2}: FP32 hl={fp_hl:.2e} pol={fp_pol:.2e} | AMP(rt={amp_counts_exact}) hl={amp_hl:.2e} pol={amp_pol:.2e} q={amp_q:.2e} | BF16(rt={bf_counts_exact}) hl={bf_hl:.2e} pol={bf_pol:.2e} q={bf_q:.2e}"
                );
            }

            // 4) 5-step V4FusedAdamW convergence with AMP-BF16 + W28 at N=32
            let mut train_m = model_fp32.clone().with_amp_bf16(true);
            let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
            let n_tr = 32usize;
            let mut rng = SplitMix64::new(31_600 + u64::from(smolgen));
            let ent_tr = Tensor::<AdC, 3>::from_data(
                TensorData::new(
                    (0..b * n_tr * base_cfg.entity_dim)
                        .map(|_| rng.next_f32() * 2.0 - 1.0)
                        .collect(),
                    [b, n_tr, base_cfg.entity_dim],
                ),
                &device,
            );
            let mask_tr = Tensor::<AdC, 2>::ones([b, n_tr], &device);
            let pair_tr = Tensor::<AdC, 3, Int>::from_data(
                TensorData::new((0..b * n_tr * n_tr).map(|k| (k % 2304) as i32).collect(), [b, n_tr, n_tr]),
                &device,
            );
            let goal_tr = Tensor::<AdC, 2>::from_data(
                TensorData::new(
                    (0..b * base_cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect(),
                    [b, base_cfg.goal_dim],
                ),
                &device,
            );
            let act_tr = Tensor::<AdC, 3>::from_data(
                TensorData::new(
                    (0..b * a * base_cfg.action_dim)
                        .map(|_| rng.next_f32() * 2.0 - 1.0)
                        .collect(),
                    [b, a, base_cfg.action_dim],
                ),
                &device,
            );
            let actor_tr = Tensor::<AdC, 2, Int>::from_data(
                TensorData::new((0..b * a).map(|i| (i % n_tr) as i32).collect(), [b, a]),
                &device,
            );
            let target_tr = Tensor::<AdC, 2, Int>::from_data(
                TensorData::new((0..b * a).map(|i| ((i * 3 + 1) % n_tr) as i32).collect(), [b, a]),
                &device,
            );
            let mut acc_c: Option<Vec<Tensor<AdC, 1>>> = None;
            let mut losses = Vec::with_capacity(5);
            for _ in 0..5 {
                let (o, lc) = train_m.forward_with_counts(
                    ent_tr.clone(),
                    mask_tr.clone(),
                    pair_tr.clone(),
                    Some(goal_tr.clone()),
                    act_tr.clone(),
                    actor_tr.clone(),
                    target_tr.clone(),
                );
                let l = o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let lv = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                assert!(lv.is_finite(), "{label} AMP-BF16 AdamW non-finite loss");
                losses.push(lv);
                let g = l.backward();
                train_m = optim.step(3e-4, train_m, g);
                acc_c = Some(match acc_c {
                    None => lc,
                    Some(prev) => prev.into_iter().zip(lc).map(|(p, c)| p + c).collect(),
                });
            }
            train_m.apply_routing_bias_updates_device(acc_c.as_ref().unwrap());
            assert!(
                losses[4] < losses[0],
                "{label} AMP-BF16+W28 V4FusedAdamW 5-step loss did not decrease: {losses:?}"
            );
            println!(
                "  [W31A AdamW 5-step] {label:<7}: {:.4} -> {:.4}",
                losses[0], losses[4]
            );
        }

        // 5) Pure Cuda<bf16> exact counts_dev > 256 (odd count = 307, impossible in BF16!) + s_ff != e_ff AMP
        let cfg_diff = V4Config::tactical_192x3().with_moe(8, 2, 128, 64);
        let mut ffn_bf = V4MoeFfn::<CudaBf16>::new(&cfg_diff, &device).expect("init bf16 ffn");
        ffn_bf.router.weight = Param::initialized(
            ffn_bf.router.weight.id,
            Tensor::zeros([192, 8], (&device, DType::BF16)),
        );
        ffn_bf.router.bias = Some(Param::initialized(
            ffn_bf.router.bias.as_ref().unwrap().id,
            Tensor::zeros([8], (&device, DType::BF16)),
        ));
        let (bb, nn) = (10usize, 32usize);
        let mut mask_odd = vec![1.0f32; bb * nn];
        for m in mask_odd.iter_mut().skip(307) {
            *m = 0.0;
        }
        let x_bf = Tensor::<CudaBf16, 3>::ones([bb, nn, 192], (&device, DType::BF16));
        let mask_bf = Tensor::<CudaBf16, 2>::from_data(
            TensorData::new(mask_odd, [bb, nn]),
            (&device, DType::BF16),
        );
        let (y_bf, cnt_bf) = ffn_bf.forward_device(x_bf, Some(&mask_bf));
        assert_eq!(y_bf.dtype(), DType::BF16);
        assert_eq!(cnt_bf.dtype(), DType::F32);
        let cnt_vec = cnt_bf.into_data().to_vec::<f32>().unwrap();
        assert_eq!(
            cnt_vec,
            vec![307.0, 307.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "pure Cuda<bf16> counts_dev must stay exact FP32 > 256 (odd=307)"
        );

        let ffn_amp = V4MoeFfn::<AdC>::new(&cfg_diff, &device)
            .expect("init amp diff ffn")
            .with_amp_bf16(true);
        let x_ad = Tensor::<AdC, 3>::ones([2, 16, 192], &device).require_grad();
        let (y_amp, _) = ffn_amp.forward_device(x_ad.clone(), None);
        assert_eq!(y_amp.dtype(), DType::F32);
        let g_diff = y_amp.powf_scalar(2.0).mean().backward();
        assert_grad_nonzero_finite(
            "diff_ff_amp_shared_dn",
            &ffn_amp
                .shared
                .down
                .weight
                .grad(&g_diff)
                .unwrap()
                .into_data()
                .to_vec::<f32>()
                .unwrap(),
        );
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "Wave 31A RTX 5070 Ti A/B benchmark (run with --release --features gpu-cuda -- --ignored --nocapture --test-threads=1)"]
    #[test]
    fn wave31a_cuda_v4_moe_benchmark() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};
        use std::time::Instant;

        type AdC = Autodiff<Cuda<f32>>;
        type CudaF32 = Cuda<f32>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave28SwitchResetGuard;
        let device = CudaDevice::default();
        let bs = 512usize;
        let a = 16usize;

        let make_inputs_ad = |base_cfg: V4Config, bn: usize, seed: u64| {
            let mut rng = SplitMix64::new(seed);
            let ent: Vec<f32> = (0..bs * bn * base_cfg.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mask: Vec<f32> = (0..bs * bn)
                .map(|i| if i % bn == bn - 1 { 0.0 } else { 1.0 })
                .collect();
            let pair: Vec<i32> = (0..bs * bn * bn).map(|k| (k % 2304) as i32).collect();
            let goal: Vec<f32> = (0..bs * base_cfg.goal_dim)
                .map(|_| rng.next_f32() - 0.5)
                .collect();
            let act: Vec<f32> = (0..bs * a * base_cfg.action_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let actor: Vec<i32> = (0..bs * a).map(|i| (i % (bn - 1)) as i32).collect();
            let target: Vec<i32> = (0..bs * a).map(|i| ((i * 3 + 1) % (bn - 1)) as i32).collect();
            (
                Tensor::<AdC, 3>::from_data(TensorData::new(ent, [bs, bn, base_cfg.entity_dim]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(mask, [bs, bn]), &device),
                Tensor::<AdC, 3, Int>::from_data(TensorData::new(pair, [bs, bn, bn]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(goal, [bs, base_cfg.goal_dim]), &device),
                Tensor::<AdC, 3>::from_data(TensorData::new(act, [bs, a, base_cfg.action_dim]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(actor, [bs, a]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(target, [bs, a]), &device),
            )
        };

        let run_train = |cfg: V4MoeConfig, bn: usize, iters: usize, amp: bool, w28: bool| -> f64 {
            crate::v4_cuda_kernels::set_wave28_switches(w28, w28);
            let mut model = V4MoeModel::<AdC>::new(cfg, &device)
                .expect("init moe")
                .with_amp_bf16(amp);
            let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
            let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) =
                make_inputs_ad(cfg.base, bn, 31_900 + bn as u64);

            for _ in 0..4 {
                let (o, lc) = model.forward_with_counts(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                let loss = o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let grads = loss.backward();
                model = optim.step(1e-4, model, grads);
                model.apply_routing_bias_updates_device(&lc);
            }

            let mut acc_counts: Option<Vec<Tensor<AdC, 1>>> = None;
            AdC::sync(&device).expect("pre-sync");
            let t0 = Instant::now();
            for _ in 0..iters {
                let (o, lc) = model.forward_with_counts(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                let loss = o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let grads = loss.backward();
                model = optim.step(1e-4, model, grads);
                acc_counts = Some(match acc_counts {
                    None => lc,
                    Some(prev) => prev.into_iter().zip(lc).map(|(p, c)| p + c).collect(),
                });
            }
            AdC::sync(&device).expect("post-sync");
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            model.apply_routing_bias_updates_device(acc_counts.as_ref().unwrap());
            let (o_chk, _) = model.forward_with_counts(
                ent_t, mask_t, pair_t, Some(goal_t), act_t, actor_t, target_t,
            );
            let chk = o_chk.value.hl_logits.mean().into_data().to_vec::<f32>().unwrap()[0];
            assert!(chk.is_finite(), "non-finite post-bench train output");
            ms
        };

        let run_infer_f32 = |cfg: V4MoeConfig, bn: usize, iters: usize, w28: bool| -> f64 {
            crate::v4_cuda_kernels::set_wave28_switches(w28, w28);
            let model = V4MoeModel::<CudaF32>::new(cfg, &device).expect("init f32 infer");
            let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) =
                make_inputs_ad(cfg.base, bn, 31_950 + bn as u64);
            let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) = (
                ent_t.inner(),
                mask_t.inner(),
                pair_t.inner(),
                goal_t.inner(),
                act_t.inner(),
                actor_t.inner(),
                target_t.inner(),
            );
            for _ in 0..5 {
                let (o, _) = model.forward_with_counts(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                let _ = o.value.hl_logits.mean().into_data();
            }
            CudaF32::sync(&device).expect("pre-sync");
            let t0 = Instant::now();
            for _ in 0..iters {
                let (o, lc) = model.forward_with_counts(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits, lc));
            }
            CudaF32::sync(&device).expect("post-sync");
            t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
        };

        let run_infer_bf16 = |cfg: V4MoeConfig, bn: usize, iters: usize, w28: bool| -> f64 {
            crate::v4_cuda_kernels::set_wave28_switches(w28, w28);
            let model = V4MoeModel::<CudaBf16>::new(cfg, &device).expect("init bf16 infer");
            let mut rng = SplitMix64::new(31_960 + bn as u64);
            let ent: Vec<f32> = (0..bs * bn * cfg.base.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mask: Vec<f32> = (0..bs * bn)
                .map(|i| if i % bn == bn - 1 { 0.0 } else { 1.0 })
                .collect();
            let pair: Vec<i32> = (0..bs * bn * bn).map(|k| (k % 2304) as i32).collect();
            let goal: Vec<f32> = (0..bs * cfg.base.goal_dim)
                .map(|_| rng.next_f32() - 0.5)
                .collect();
            let act: Vec<f32> = (0..bs * a * cfg.base.action_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let actor: Vec<i32> = (0..bs * a).map(|i| (i % (bn - 1)) as i32).collect();
            let target: Vec<i32> = (0..bs * a).map(|i| ((i * 3 + 1) % (bn - 1)) as i32).collect();

            let ent_t = Tensor::<CudaBf16, 3>::from_data(
                TensorData::new(ent, [bs, bn, cfg.base.entity_dim]),
                (&device, DType::BF16),
            );
            let mask_t = Tensor::<CudaBf16, 2>::from_data(
                TensorData::new(mask, [bs, bn]),
                (&device, DType::BF16),
            );
            let pair_t =
                Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(pair, [bs, bn, bn]), &device);
            let goal_t = Tensor::<CudaBf16, 2>::from_data(
                TensorData::new(goal, [bs, cfg.base.goal_dim]),
                (&device, DType::BF16),
            );
            let act_t = Tensor::<CudaBf16, 3>::from_data(
                TensorData::new(act, [bs, a, cfg.base.action_dim]),
                (&device, DType::BF16),
            );
            let actor_t =
                Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(actor, [bs, a]), &device);
            let target_t =
                Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(target, [bs, a]), &device);

            for _ in 0..5 {
                let (o, _) = model.forward_with_counts(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                let _ = o.value.hl_logits.mean().into_data();
            }
            CudaBf16::sync(&device).expect("pre-sync");
            let t0 = Instant::now();
            for _ in 0..iters {
                let (o, lc) = model.forward_with_counts(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits, lc));
            }
            CudaBf16::sync(&device).expect("post-sync");
            t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
        };

        // Optional isolated single-case mode for clean separate-process nvidia-smi VRAM delta:
        // W31A_VRAM_MODE=<train_fp32_w24|train_amp_w28|infer_f32_w24|infer_bf16_w28>:<static|smolgen>:<n>
        if let Ok(spec) = std::env::var("W31A_VRAM_MODE") {
            let parts: Vec<&str> = spec.split(':').collect();
            assert_eq!(parts.len(), 3, "W31A_VRAM_MODE format: mode:kind:n");
            let mode = parts[0];
            let smolgen = parts[1] == "smolgen";
            let bn: usize = parts[2].parse().expect("valid n");
            let cfg = V4Config::tactical_192x3()
                .with_smolgen(smolgen)
                .with_moe(8, 2, 128, 128);
            let query_vram_mib = || -> Option<u64> {
                let out = std::process::Command::new("nvidia-smi")
                    .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                    .output()
                    .ok()?;
                let s = String::from_utf8_lossy(&out.stdout);
                s.lines().next()?.trim().parse::<u64>().ok()
            };
            let v0 = query_vram_mib().unwrap_or(0);
            let ms = match mode {
                "train_fp32_w24" => run_train(cfg, bn, 12, false, false),
                "train_amp_w28" => run_train(cfg, bn, 12, true, true),
                "infer_f32_w24" => run_infer_f32(cfg, bn, 20, false),
                "infer_bf16_w28" => run_infer_bf16(cfg, bn, 20, true),
                other => panic!("unknown W31A_VRAM_MODE `{other}`"),
            };
            let v1 = query_vram_mib().unwrap_or(0);
            println!(
                "VRAM_ISO mode={mode} kind={} N={bn} ms={ms:.2} sps={:.0} vram_before={v0}MiB vram_after={v1}MiB delta={}MiB",
                parts[1],
                (bs as f64) / (ms / 1000.0),
                v1.saturating_sub(v0),
            );
            return;
        }

        println!(
            "\n=== Wave 31A RTX 5070 Ti V4MoeModel (192x3, K=8, top_k=2, 128/128, 2.68M params) A/B (B={bs}, A={a}) ==="
        );
        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let cfg = V4Config::tactical_192x3()
                .with_smolgen(smolgen)
                .with_moe(8, 2, 128, 128);
            for &(bn, tr_iters, inf_iters) in &[(16usize, 20usize, 30usize), (32, 15, 25), (64, 12, 20)] {
                let ms_base = run_train(cfg, bn, tr_iters, false, false);
                let ms_fp_w28 = run_train(cfg, bn, tr_iters, false, true);
                let ms_amp_w28 = run_train(cfg, bn, tr_iters, true, true);
                println!(
                    "  TRAIN {label:<7} N={bn:2}: FP32+W24={ms_base:6.2}ms ({:7.0}s/s) | FP32+W28={ms_fp_w28:6.2}ms ({:4.2}x) | AMP+W28={ms_amp_w28:6.2}ms ({:7.0}s/s, {:4.2}x)",
                    (bs as f64) / (ms_base / 1000.0),
                    ms_base / ms_fp_w28,
                    (bs as f64) / (ms_amp_w28 / 1000.0),
                    ms_base / ms_amp_w28,
                );
                let ms_if32_w24 = run_infer_f32(cfg, bn, inf_iters, false);
                let ms_ibf16_w28 = run_infer_bf16(cfg, bn, inf_iters, true);
                println!(
                    "  INFER {label:<7} N={bn:2}: F32+W24 ={ms_if32_w24:6.2}ms ({:7.0}s/s) | BF16+W28={ms_ibf16_w28:6.2}ms ({:7.0}s/s, {:4.2}x)",
                    (bs as f64) / (ms_if32_w24 / 1000.0),
                    (bs as f64) / (ms_ibf16_w28 / 1000.0),
                    ms_if32_w24 / ms_ibf16_w28,
                );
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    struct Wave31bSwitchResetGuard;
    #[cfg(feature = "gpu-cuda")]
    impl Drop for Wave31bSwitchResetGuard {
        fn drop(&mut self) {
            crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn wave31b_cuda_v4_moe_parity() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::module::AutodiffModule;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};

        type AdC = Autodiff<Cuda<f32>>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave31bSwitchResetGuard;
        let device = CudaDevice::default();

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| {
                    assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                    (x - y).abs()
                })
                .fold(0.0f32, f32::max)
        };

        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let base_cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
            let cfg = base_cfg.with_moe(8, 2, 128, 128);
            let mut model = V4MoeModel::<AdC>::new(cfg, &device).expect("init V4MoeModel");

            // Populate non-zero FiLM, pair_table, pair_table_dyn, smolgen_proj, routing_bias
            let mut rng = SplitMix64::new(31_700 + u64::from(smolgen));
            let fill = |rng: &mut SplitMix64, len: usize, sc: f32| -> Vec<f32> {
                (0..len).map(|_| (rng.next_f32() * 2.0 - 1.0) * sc).collect()
            };
            let pt_len = base_cfg.n_layers * base_cfg.n_heads * base_cfg.pair_buckets;
            model.pair_table = Param::initialized(
                model.pair_table.id,
                Tensor::<AdC, 3>::from_data(
                    TensorData::new(fill(&mut rng, pt_len, 0.2), [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets]),
                    &device,
                )
                .require_grad(),
            );
            if let Some(ref ptd) = model.pair_table_dyn {
                model.pair_table_dyn = Some(Param::initialized(
                    ptd.id,
                    Tensor::<AdC, 3>::from_data(
                        TensorData::new(fill(&mut rng, pt_len, 0.15), [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets]),
                        &device,
                    )
                    .require_grad(),
                ));
            }
            if let Some(ref mut fp) = model.film_proj {
                let fd = base_cfg.film_out_dim();
                fp.weight = Param::initialized(
                    fp.weight.id,
                    Tensor::<AdC, 2>::from_data(TensorData::new(fill(&mut rng, base_cfg.goal_dim * fd, 0.05), [base_cfg.goal_dim, fd]), &device)
                        .require_grad(),
                );
            }
            for layer in &mut model.layers {
                if let Some(ref mut sg) = layer.smolgen_proj {
                    let sg_out = 2 * base_cfg.n_heads;
                    sg.weight = Param::initialized(
                        sg.weight.id,
                        Tensor::<AdC, 2>::from_data(TensorData::new(fill(&mut rng, base_cfg.d_model * sg_out, 0.05), [base_cfg.d_model, sg_out]), &device)
                            .require_grad(),
                    );
                }
            }

            let b = 2usize;
            let a = 8usize;
            for &(amp, n) in &[
                (false, 1usize),
                (false, 16),
                (false, 64),
                (false, 70),
                (true, 16),
                (true, 32),
                (true, 64),
                (true, 70),
            ] {
                let m = model.clone().with_amp_bf16(amp);
                let mut irng = SplitMix64::new(31_750 + n as u64 + u64::from(smolgen) * 17);
                let ent_v = fill(&mut irng, b * n * base_cfg.entity_dim, 0.8);
                let mut mask_v = vec![1.0f32; b * n];
                if n >= 4 {
                    mask_v[n - 1] = 0.0;
                }
                let pair_v: Vec<i32> = (0..b * n * n).map(|k| (k % 2304) as i32).collect();
                let goal_v = fill(&mut irng, b * base_cfg.goal_dim, 0.5);
                let act_v = fill(&mut irng, b * a * base_cfg.action_dim, 0.8);
                let actor_v: Vec<i32> = (0..b * a).map(|i| (i % n) as i32).collect();
                let target_v: Vec<i32> = (0..b * a).map(|i| ((i * 3 + 1) % n) as i32).collect();

                let mk = || {
                    (
                        Tensor::<AdC, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base_cfg.entity_dim]), &device),
                        Tensor::<AdC, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), &device),
                        Tensor::<AdC, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdC, 2>::from_data(TensorData::new(goal_v.clone(), [b, base_cfg.goal_dim]), &device)),
                        Tensor::<AdC, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base_cfg.action_dim]), &device),
                        Tensor::<AdC, 2, Int>::from_data(TensorData::new(actor_v.clone(), [b, a]), &device),
                        Tensor::<AdC, 2, Int>::from_data(TensorData::new(target_v.clone(), [b, a]), &device),
                    )
                };

                // Baseline (Wave 31A without Wave 31B)
                crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                crate::v4_cuda_kernels::set_wave31b_switches(false, false, false);
                let (e, mk_t, p, g, ac, ai, ti) = mk();
                let (o_ref, c_ref) = m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                let l_ref = o_ref.value.hl_logits.clone().powf_scalar(2.0).mean()
                    + o_ref.policy_q.policy_logits.clone().powf_scalar(2.0).mean()
                    + o_ref.policy_q.sibling_q.clone().powf_scalar(2.0).mean();
                let gr_ref = l_ref.backward();

                // Wave 31B enabled
                crate::v4_cuda_kernels::set_wave31b_switches(true, true, true);
                let (e, mk_t, p, g, ac, ai, ti) = mk();
                let (o_f, c_f) = m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                let l_f = o_f.value.hl_logits.clone().powf_scalar(2.0).mean()
                    + o_f.policy_q.policy_logits.clone().powf_scalar(2.0).mean()
                    + o_f.policy_q.sibling_q.clone().powf_scalar(2.0).mean();
                let gr_f = l_f.backward();

                let same_route = c_ref.iter().zip(c_f.iter()).all(|(a_c, b_c)| {
                    a_c.clone().into_data().to_vec::<f32>().unwrap()
                        == b_c.clone().into_data().to_vec::<f32>().unwrap()
                });
                let tol = if !amp {
                    1e-3f32
                } else if same_route {
                    4e-2f32
                } else {
                    1.5e-1f32
                };
                let e_hl = max_diff(&o_ref.value.hl_logits.into_data().to_vec::<f32>().unwrap(), &o_f.value.hl_logits.into_data().to_vec::<f32>().unwrap());
                let e_pol = max_diff(&o_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap(), &o_f.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap());
                assert!(e_hl < tol && e_pol < tol, "W31B MoE {label} amp={amp} N={n} rt={same_route}: hl={e_hl:.2e} pol={e_pol:.2e}");
                if !amp || same_route {
                    let e_r0 = max_diff(
                        &m.layers[0].moe.router.weight.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                        &m.layers[0].moe.router.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                    );
                    let e_s0 = max_diff(
                        &m.layers[0].moe.shared.gate_up.weight.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                        &m.layers[0].moe.shared.gate_up.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                    );
                    let e_fn = max_diff(
                        &m.final_norm.gamma.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap(),
                        &m.final_norm.gamma.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap(),
                    );
                    assert!(e_r0 < tol && e_s0 < tol && e_fn < tol, "W31B MoE grads {label} amp={amp} N={n}: r0={e_r0:.2e} s0={e_s0:.2e} fn={e_fn:.2e}");
                }

                // Pure Cuda<bf16, i32> parity
                if !amp && (n == 16 || n == 64) {
                    let bf_m = model.valid().cast_to_bf16_inference(&device);
                    let mk_bf = || {
                        (
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base_cfg.entity_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), &device),
                            Some(Tensor::<CudaBf16, 2>::from_data(TensorData::new(goal_v.clone(), [b, base_cfg.goal_dim]), (&device, DType::BF16))),
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base_cfg.action_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(actor_v.clone(), [b, a]), &device),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(target_v.clone(), [b, a]), &device),
                        )
                    };
                    crate::v4_cuda_kernels::set_wave31b_switches(false, false, false);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (ob_ref, _) = bf_m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    crate::v4_cuda_kernels::set_wave31b_switches(true, true, true);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (ob_f, cb_f) = bf_m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    for c in &cb_f {
                        assert_eq!(c.dtype(), DType::F32);
                    }
                    let e_bf = max_diff(
                        &ob_ref.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                        &ob_f.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                    );
                    assert!(e_bf < 1.5e-1, "W31B MoE pure-BF16 {label} N={n} err={e_bf:.2e}");
                }
            }

            // 5-step V4FusedAdamW convergence with AMP-BF16 + W28 + W31B
            crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
            let mut tr_m = model.clone().with_amp_bf16(true);
            let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
            let n_tr = 32usize;
            let ent_tr = Tensor::<AdC, 3>::from_data(TensorData::new(fill(&mut rng, b * n_tr * base_cfg.entity_dim, 0.8), [b, n_tr, base_cfg.entity_dim]), &device);
            let mask_tr = Tensor::<AdC, 2>::ones([b, n_tr], &device);
            let pair_tr = Tensor::<AdC, 3, Int>::from_data(TensorData::new((0..b * n_tr * n_tr).map(|k| (k % 2304) as i32).collect(), [b, n_tr, n_tr]), &device);
            let goal_tr = Tensor::<AdC, 2>::from_data(TensorData::new(fill(&mut rng, b * base_cfg.goal_dim, 0.5), [b, base_cfg.goal_dim]), &device);
            let act_tr = Tensor::<AdC, 3>::from_data(TensorData::new(fill(&mut rng, b * a * base_cfg.action_dim, 0.8), [b, a, base_cfg.action_dim]), &device);
            let actor_tr = Tensor::<AdC, 2, Int>::from_data(TensorData::new((0..b * a).map(|i| (i % n_tr) as i32).collect(), [b, a]), &device);
            let target_tr = Tensor::<AdC, 2, Int>::from_data(TensorData::new((0..b * a).map(|i| ((i * 3 + 1) % n_tr) as i32).collect(), [b, a]), &device);
            let mut losses = Vec::with_capacity(5);
            for _ in 0..5 {
                let (o, lc) = tr_m.forward_with_counts(ent_tr.clone(), mask_tr.clone(), pair_tr.clone(), Some(goal_tr.clone()), act_tr.clone(), actor_tr.clone(), target_tr.clone());
                let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let lv = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                assert!(lv.is_finite());
                losses.push(lv);
                let g = l.backward();
                tr_m = optim.step(3e-4, tr_m, g);
                tr_m.apply_routing_bias_updates_device(&lc);
            }
            assert!(losses[4] < losses[0], "W31B MoE {label} 5-step loss did not decrease: {losses:?}");
        }
        eprintln!("[Wave31B full V4MoeModel parity] ALL PASS (FP32 + AMP-BF16 + pure-BF16 + 5-step V4FusedAdamW)");
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "Wave 31B RTX 5070 Ti A/B benchmark for V4MoeModel (sub-kernel breakdown + AMP-BF16+W28+V4FusedAdamW + pure Cuda<bf16> + VRAM)"]
    #[test]
    fn wave31b_cuda_v4_moe_ab_benchmark() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};
        use std::fmt::Write as _;
        use std::time::Instant;

        type AdC = Autodiff<Cuda<f32>>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave31bSwitchResetGuard;
        let device = CudaDevice::default();
        let bs = 512usize;
        let a = 16usize;

        let query_vram_mib = || -> u64 {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };

        let make_inputs_ad = |base_cfg: V4Config, bn: usize, seed: u64| {
            let mut rng = SplitMix64::new(seed);
            let ent: Vec<f32> = (0..bs * bn * base_cfg.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mask: Vec<f32> = (0..bs * bn).map(|i| if i % bn == bn - 1 { 0.0 } else { 1.0 }).collect();
            let pair: Vec<i32> = (0..bs * bn * bn).map(|k| (k % 2304) as i32).collect();
            let goal: Vec<f32> = (0..bs * base_cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
            let act: Vec<f32> = (0..bs * a * base_cfg.action_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let actor: Vec<i32> = (0..bs * a).map(|i| (i % (bn - 1)) as i32).collect();
            let target: Vec<i32> = (0..bs * a).map(|i| ((i * 3 + 1) % (bn - 1)) as i32).collect();
            (
                Tensor::<AdC, 3>::from_data(TensorData::new(ent, [bs, bn, base_cfg.entity_dim]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(mask, [bs, bn]), &device),
                Tensor::<AdC, 3, Int>::from_data(TensorData::new(pair, [bs, bn, bn]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(goal, [bs, base_cfg.goal_dim]), &device),
                Tensor::<AdC, 3>::from_data(TensorData::new(act, [bs, a, base_cfg.action_dim]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(actor, [bs, a]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(target, [bs, a]), &device),
            )
        };

        // Optional isolated VRAM mode: W31B_MOE_VRAM_MODE=<train_base|train_w31b|infer_base|infer_w31b>:<static|smolgen>:<n>
        if let Ok(spec) = std::env::var("W31B_MOE_VRAM_MODE") {
            let parts: Vec<&str> = spec.split(':').collect();
            assert_eq!(parts.len(), 3);
            let mode = parts[0];
            let smolgen = parts[1] == "smolgen";
            let bn: usize = parts[2].parse().unwrap();
            let cfg = V4Config::tactical_192x3().with_smolgen(smolgen).with_moe(8, 2, 128, 128);
            let on = mode.ends_with("w31b");
            crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
            crate::v4_cuda_kernels::set_wave31b_switches(on, on, on);

            let v0 = query_vram_mib();
            let ms = if mode.starts_with("train") {
                let mut model = V4MoeModel::<AdC>::new(cfg, &device).unwrap().with_amp_bf16(true);
                let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
                let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) = make_inputs_ad(cfg.base, bn, 31_960 + bn as u64);
                for _ in 0..3 {
                    let (o, lc) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    model = optim.step(1e-4, model, g);
                    model.apply_routing_bias_updates_device(&lc);
                }
                AdC::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 12usize;
                for _ in 0..iters {
                    let (o, _lc) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    model = optim.step(1e-4, model, g);
                }
                AdC::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            } else {
                let model = V4MoeModel::<CudaBf16>::new(cfg, &device).unwrap();
                let mut rng = SplitMix64::new(31_970 + bn as u64);
                let ent_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new((0..bs * bn * cfg.base.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect(), [bs, bn, cfg.base.entity_dim]), (&device, DType::BF16));
                let mask_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let pair_t = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new((0..bs * bn * bn).map(|k| (k % 2304) as i32).collect(), [bs, bn, bn]), &device);
                let goal_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]), (&device, DType::BF16));
                let act_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * a * cfg.base.action_dim], [bs, a, cfg.base.action_dim]), (&device, DType::BF16));
                let actor_t = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| (i % bn) as i32).collect(), [bs, a]), &device);
                let target_t = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| ((i * 3 + 1) % bn) as i32).collect(), [bs, a]), &device);
                for _ in 0..4 {
                    let (o, _) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    let _ = o.value.hl_logits.sum().into_data();
                }
                CudaBf16::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 20usize;
                for _ in 0..iters {
                    let (o, lc) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits, lc));
                }
                CudaBf16::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let v1 = query_vram_mib();
            eprintln!(
                "W31B_MOE_VRAM mode={mode} kind={} N={bn} ms={ms:.2} sps={:.0} vram_before={v0}MiB vram_after={v1}MiB delta={}MiB",
                parts[1],
                bs as f64 / (ms * 1e-3),
                v1.saturating_sub(v0),
            );
            return;
        }

        // Sub-kernel interleaved A/B: base (W31A) vs +swi(BF16 SwiGLU) vs +mws(MoE Weighted-SwiGLU) vs +nrm(Res+RMSNorm+FiLM) vs all
        let cfgs: &[(&str, bool, bool, bool)] = &[
            ("base", false, false, false),
            ("+swi", true, false, false),
            ("+mws", false, true, false),
            ("+nrm", false, false, true),
            ("all", true, true, true),
        ];

        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let cfg = V4Config::tactical_192x3().with_smolgen(smolgen).with_moe(8, 2, 128, 128);
            for &bn in &[16usize, 32, 64] {
                let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) =
                    make_inputs_ad(cfg.base, bn, 31_980 + bn as u64 + u64::from(smolgen) * 10);
                let mut models: Vec<V4MoeModel<AdC>> = cfgs
                    .iter()
                    .map(|_| V4MoeModel::<AdC>::new(cfg, &device).unwrap().with_amp_bf16(true))
                    .collect();
                let mut optims: Vec<V4FusedAdamW<AdC>> = cfgs
                    .iter()
                    .map(|_| V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default()))
                    .collect();
                let steps = if bn >= 64 { 8usize } else { 12usize };
                let mut per_ms: Vec<Vec<f64>> =
                    (0..cfgs.len()).map(|_| Vec::with_capacity(steps)).collect();

                let mut run_tr = |ci: usize, swi: bool, mws: bool, nrm: bool| {
                    crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                    crate::v4_cuda_kernels::set_wave31b_switches(swi, mws, nrm);
                    let (o, _lc) = models[ci].forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        actor_t.clone(),
                        target_t.clone(),
                    );
                    let l = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    let m = models[ci].clone();
                    models[ci] = optims[ci].step(1e-4, m, g);
                };

                for (ci, &(_, swi, mws, nrm)) in cfgs.iter().enumerate() {
                    for _ in 0..2 {
                        run_tr(ci, swi, mws, nrm);
                    }
                }
                for _ in 0..steps {
                    for (ci, &(_, swi, mws, nrm)) in cfgs.iter().enumerate() {
                        AdC::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_tr(ci, swi, mws, nrm);
                        AdC::sync(&device).expect("post");
                        per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line = format!("[W31B MoE TRAIN+ADAMW {label:7} N={bn:2}]");
                let mut base_med = 1.0f64;
                for (ci, &(name, _, _, _)) in cfgs.iter().enumerate() {
                    let mut v = per_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_med = med;
                    }
                    let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_med / med);
                }
                eprintln!("{line}");

                // Pure Cuda<bf16> inference interleaved A/B
                let bf_m = V4MoeModel::<CudaBf16>::new(cfg, &device).unwrap();
                let mut rng = SplitMix64::new(31_990 + bn as u64);
                let ent_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new((0..bs * bn * cfg.base.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect(), [bs, bn, cfg.base.entity_dim]), (&device, DType::BF16));
                let mask_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let pair_b = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new((0..bs * bn * bn).map(|k| (k % 2304) as i32).collect(), [bs, bn, bn]), &device);
                let goal_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]), (&device, DType::BF16));
                let act_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * a * cfg.base.action_dim], [bs, a, cfg.base.action_dim]), (&device, DType::BF16));
                let actor_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| (i % bn) as i32).collect(), [bs, a]), &device);
                let target_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| ((i * 3 + 1) % bn) as i32).collect(), [bs, a]), &device);

                let mut inf_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(14); cfgs.len()];
                let run_inf = |swi: bool, mws: bool, nrm: bool| {
                    crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                    crate::v4_cuda_kernels::set_wave31b_switches(swi, mws, nrm);
                    let (o, _) = bf_m.forward_with_counts(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), actor_b.clone(), target_b.clone());
                    let chk = o.value.hl_logits.sum().into_data().convert::<f32>().to_vec::<f32>().unwrap()[0];
                    assert!(chk.is_finite());
                };
                for &(_, swi, mws, nrm) in cfgs {
                    for _ in 0..3 {
                        run_inf(swi, mws, nrm);
                    }
                }
                for _ in 0..14 {
                    for (ci, &(_, swi, mws, nrm)) in cfgs.iter().enumerate() {
                        CudaBf16::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_inf(swi, mws, nrm);
                        CudaBf16::sync(&device).expect("post");
                        inf_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line_i = format!("[W31B MoE PURE-BF16   {label:7} N={bn:2}]");
                let mut base_imed = 1.0f64;
                for (ci, &(name, _, _, _)) in cfgs.iter().enumerate() {
                    let mut v = inf_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_imed = med;
                    }
                    let _ = write!(line_i, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_imed / med);
                }
                eprintln!("{line_i}");
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    struct Wave34bSwitchResetGuard;
    #[cfg(feature = "gpu-cuda")]
    impl Drop for Wave34bSwitchResetGuard {
        fn drop(&mut self) {
            crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
            crate::v4_moe_cuda::set_wave34b_switches(true, true);
            crate::v4_moe_cuda::set_wave35d_switches(true, true, true);
            crate::v4_moe_cuda::set_wave36a_mode(crate::v4_moe_cuda::W36A_DEFAULT_MODE);
            crate::v4_moe_cuda::set_wave38b_mask(crate::v4_moe_cuda::W38B_DEFAULT_MASK);
            crate::v4_policy_cuda::set_wave35c_mode(3);
            crate::v4_policy_cuda::set_wave35c_smolgen_blend(true);
            crate::v4_policy_cuda::set_wave35c_policy_parts(true, true);
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn wave34b_cuda_v4_moe_parity() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::module::AutodiffModule;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};

        type AdC = Autodiff<Cuda<f32>>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave34bSwitchResetGuard;
        let device = CudaDevice::default();

        // Guard against cubek-matmul 0.2.0 ghost K-stage OOB NaN boundaries:
        assert_eq!(choose_moe_split_k_groups(1088, 16, 512, true), 1); // 1088/2=544 (%64==32) rejected
        assert_eq!(choose_moe_split_k_groups(4160, 8, 2048, true), 1); // 4160/2=2080 (%64==32) rejected
        assert_eq!(choose_moe_split_k_groups(1056, 16, 512, false), 1); // 1056/2=528 (%32==16) rejected
        assert_eq!(choose_moe_split_k_groups(32768, 16, 512, true), 16);
        assert_eq!(choose_moe_split_k_groups(32768, 8, 2048, true), 8);

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| {
                    assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                    (x - y).abs()
                })
                .fold(0.0f32, f32::max)
        };

        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let base_cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
            let cfg = base_cfg.with_moe(8, 2, 128, 128);
            let mut model = V4MoeModel::<AdC>::new(cfg, &device).expect("init V4MoeModel");

            let mut rng = SplitMix64::new(34_100 + u64::from(smolgen));
            let fill = |rng: &mut SplitMix64, len: usize, sc: f32| -> Vec<f32> {
                (0..len).map(|_| (rng.next_f32() * 2.0 - 1.0) * sc).collect()
            };
            let pt_len = base_cfg.n_layers * base_cfg.n_heads * base_cfg.pair_buckets;
            model.pair_table = Param::initialized(
                model.pair_table.id,
                Tensor::<AdC, 3>::from_data(
                    TensorData::new(
                        fill(&mut rng, pt_len, 0.2),
                        [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                    ),
                    &device,
                )
                .require_grad(),
            );
            if let Some(ref ptd) = model.pair_table_dyn {
                model.pair_table_dyn = Some(Param::initialized(
                    ptd.id,
                    Tensor::<AdC, 3>::from_data(
                        TensorData::new(
                            fill(&mut rng, pt_len, 0.15),
                            [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                        ),
                        &device,
                    )
                    .require_grad(),
                ));
            }
            if let Some(ref mut fp) = model.film_proj {
                let fd = base_cfg.film_out_dim();
                fp.weight = Param::initialized(
                    fp.weight.id,
                    Tensor::<AdC, 2>::from_data(
                        TensorData::new(fill(&mut rng, base_cfg.goal_dim * fd, 0.05), [base_cfg.goal_dim, fd]),
                        &device,
                    )
                    .require_grad(),
                );
            }
            for (li, layer) in model.layers.iter_mut().enumerate() {
                // Non-zero routing_bias on every layer!
                for (ei, b) in layer.moe.routing_bias_mut().iter_mut().enumerate() {
                    *b = ((li as f32) * 0.03 - 0.04) + ((ei as f32) - 3.5) * 0.02;
                }
                if let Some(ref mut sg) = layer.smolgen_proj {
                    let sg_out = 2 * base_cfg.n_heads;
                    sg.weight = Param::initialized(
                        sg.weight.id,
                        Tensor::<AdC, 2>::from_data(
                            TensorData::new(fill(&mut rng, base_cfg.d_model * sg_out, 0.05), [base_cfg.d_model, sg_out]),
                            &device,
                        )
                        .require_grad(),
                    );
                }
            }

            let b = 2usize;
            let a = 8usize;
            for &(amp, n) in &[
                (false, 1usize),
                (false, 16),
                (false, 64),
                (false, 70),
                (true, 16),
                (true, 32),
                (true, 64),
                (true, 70),
            ] {
                let m = model.clone().with_amp_bf16(amp);
                let mut irng = SplitMix64::new(34_200 + n as u64 + u64::from(smolgen) * 17);
                let ent_v = fill(&mut irng, b * n * base_cfg.entity_dim, 0.8);
                let mut mask_v = vec![1.0f32; b * n];
                if n >= 4 {
                    mask_v[n - 1] = 0.0;
                }
                let pair_v: Vec<i32> = (0..b * n * n).map(|k| (k % 2304) as i32).collect();
                let goal_v = fill(&mut irng, b * base_cfg.goal_dim, 0.5);
                let act_v = fill(&mut irng, b * a * base_cfg.action_dim, 0.8);
                let actor_v: Vec<i32> = (0..b * a).map(|i| (i % n) as i32).collect();
                let target_v: Vec<i32> = (0..b * a).map(|i| ((i * 3 + 1) % n) as i32).collect();

                let mk = || {
                    (
                        Tensor::<AdC, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base_cfg.entity_dim]), &device),
                        Tensor::<AdC, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), &device),
                        Tensor::<AdC, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdC, 2>::from_data(TensorData::new(goal_v.clone(), [b, base_cfg.goal_dim]), &device)),
                        Tensor::<AdC, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base_cfg.action_dim]), &device),
                        Tensor::<AdC, 2, Int>::from_data(TensorData::new(actor_v.clone(), [b, a]), &device),
                        Tensor::<AdC, 2, Int>::from_data(TensorData::new(target_v.clone(), [b, a]), &device),
                    )
                };

                // Baseline (W31B, fallback routing & split gate/up)
                crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                crate::v4_moe_cuda::set_wave34b_switches(false, false);
                let (e, mk_t, p, g, ac, ai, ti) = mk();
                let (o_ref, c_ref) = m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                let l_ref = o_ref.value.hl_logits.clone().powf_scalar(2.0).mean()
                    + o_ref.policy_q.policy_logits.clone().powf_scalar(2.0).mean()
                    + o_ref.policy_q.sibling_q.clone().powf_scalar(2.0).mean();
                let gr_ref = l_ref.backward();
                let ref_hl = o_ref.value.hl_logits.into_data().to_vec::<f32>().unwrap();
                let ref_pol = o_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
                let ref_counts: Vec<Vec<f32>> = c_ref
                    .iter()
                    .map(|c| c.clone().into_data().to_vec::<f32>().unwrap())
                    .collect();
                let ref_r0 = m.layers[0].moe.router.weight.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap();
                let ref_s0 = m.layers[0].moe.shared.gate_up.weight.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap();
                let ref_e0 = m.layers[0].moe.routed[0].gate_up.weight.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap();

                // Test both `(route=true, igu=false)` and `(route=true, igu=true)`
                for &(use_igu, tag) in &[(false, "route"), (true, "route+igu")] {
                    crate::v4_moe_cuda::set_wave34b_switches(true, use_igu);
                    let (e, mk_t, p, g, ac, ai, ti) = mk();
                    let (o_f, c_f) = m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    let l_f = o_f.value.hl_logits.clone().powf_scalar(2.0).mean()
                        + o_f.policy_q.policy_logits.clone().powf_scalar(2.0).mean()
                        + o_f.policy_q.sibling_q.clone().powf_scalar(2.0).mean();
                    let gr_f = l_f.backward();

                    let f_counts: Vec<Vec<f32>> = c_f
                        .iter()
                        .map(|c| c.clone().into_data().to_vec::<f32>().unwrap())
                        .collect();
                    let same_route = ref_counts == f_counts;
                    if !use_igu && !amp {
                        assert!(same_route, "W34B route-only FP32 counts must match exact {label} N={n}: {ref_counts:?} vs {f_counts:?}");
                    }
                    let tol = if !amp {
                        1e-3f32
                    } else if same_route {
                        4e-2f32
                    } else {
                        1.5e-1f32
                    };
                    let e_hl = max_diff(&ref_hl, &o_f.value.hl_logits.into_data().to_vec::<f32>().unwrap());
                    let e_pol = max_diff(&ref_pol, &o_f.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap());
                    assert!(
                        e_hl < tol && e_pol < tol,
                        "W34B {tag} {label} amp={amp} N={n} rt={same_route}: hl={e_hl:.2e} pol={e_pol:.2e}"
                    );
                    if !amp || same_route {
                        let e_r0 = max_diff(&ref_r0, &m.layers[0].moe.router.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap());
                        let e_s0 = max_diff(&ref_s0, &m.layers[0].moe.shared.gate_up.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap());
                        let e_e0 = max_diff(&ref_e0, &m.layers[0].moe.routed[0].gate_up.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap());
                        assert!(
                            e_r0 < tol && e_s0 < tol && e_e0 < tol,
                            "W34B {tag} grads {label} amp={amp} N={n}: r0={e_r0:.2e} s0={e_s0:.2e} e0={e_e0:.2e}"
                        );
                    }
                }

                // Pure Cuda<bf16, i32> parity
                if !amp && (n == 16 || n == 64) {
                    let bf_m = model.valid().cast_to_bf16_inference(&device);
                    let mk_bf = || {
                        (
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base_cfg.entity_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), &device),
                            Some(Tensor::<CudaBf16, 2>::from_data(TensorData::new(goal_v.clone(), [b, base_cfg.goal_dim]), (&device, DType::BF16))),
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base_cfg.action_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(actor_v.clone(), [b, a]), &device),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(target_v.clone(), [b, a]), &device),
                        )
                    };
                    crate::v4_moe_cuda::set_wave34b_switches(false, false);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (ob_ref, _) = bf_m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    crate::v4_moe_cuda::set_wave34b_switches(true, true);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (ob_f, cb_f) = bf_m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    for c in &cb_f {
                        assert_eq!(c.dtype(), DType::F32);
                    }
                    let e_bf = max_diff(
                        &ob_ref.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                        &ob_f.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                    );
                    assert!(e_bf < 1.5e-1, "W34B pure-BF16 {label} N={n} err={e_bf:.2e}");
                }
            }

            // 5-step V4FusedAdamW convergence with AMP-BF16 + W28 + W31B + W34B
            crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
            crate::v4_moe_cuda::set_wave34b_switches(true, true);
            let mut tr_m = model.clone().with_amp_bf16(true);
            let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
            let n_tr = 32usize;
            let ent_tr = Tensor::<AdC, 3>::from_data(TensorData::new(fill(&mut rng, b * n_tr * base_cfg.entity_dim, 0.8), [b, n_tr, base_cfg.entity_dim]), &device);
            let mask_tr = Tensor::<AdC, 2>::ones([b, n_tr], &device);
            let pair_tr = Tensor::<AdC, 3, Int>::from_data(TensorData::new((0..b * n_tr * n_tr).map(|k| (k % 2304) as i32).collect(), [b, n_tr, n_tr]), &device);
            let goal_tr = Tensor::<AdC, 2>::from_data(TensorData::new(fill(&mut rng, b * base_cfg.goal_dim, 0.5), [b, base_cfg.goal_dim]), &device);
            let act_tr = Tensor::<AdC, 3>::from_data(TensorData::new(fill(&mut rng, b * a * base_cfg.action_dim, 0.8), [b, a, base_cfg.action_dim]), &device);
            let actor_tr = Tensor::<AdC, 2, Int>::from_data(TensorData::new((0..b * a).map(|i| (i % n_tr) as i32).collect(), [b, a]), &device);
            let target_tr = Tensor::<AdC, 2, Int>::from_data(TensorData::new((0..b * a).map(|i| ((i * 3 + 1) % n_tr) as i32).collect(), [b, a]), &device);
            let mut losses = Vec::with_capacity(5);
            for _ in 0..5 {
                let (o, lc) = tr_m.forward_with_counts(ent_tr.clone(), mask_tr.clone(), pair_tr.clone(), Some(goal_tr.clone()), act_tr.clone(), actor_tr.clone(), target_tr.clone());
                let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let lv = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                assert!(lv.is_finite());
                losses.push(lv);
                let g = l.backward();
                tr_m = optim.step(3e-4, tr_m, g);
                tr_m.apply_routing_bias_updates_device(&lc);
            }
            assert!(losses[4] < losses[0], "W34B MoE {label} 5-step loss did not decrease: {losses:?}");
        }
        eprintln!("[Wave34B full V4MoeModel parity] ALL PASS (FP32 + AMP-BF16 + pure-BF16 + 5-step V4FusedAdamW)");
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "Wave 34B RTX 5070 Ti A/B benchmark (isolated routing microbench + V4MoeModel AMP-BF16+W28+W31B+V4FusedAdamW + pure Cuda<bf16> + VRAM)"]
    #[test]
    fn wave34b_cuda_v4_moe_ab_benchmark() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};
        use std::fmt::Write as _;
        use std::time::Instant;

        type AdC = Autodiff<Cuda<f32>>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave34bSwitchResetGuard;
        let device = CudaDevice::default();

        // Guard against cubek-matmul 0.2.0 ghost K-stage OOB NaN boundaries:
        assert_eq!(choose_moe_split_k_groups(1088, 16, 512, true), 1); // 1088/2=544 (%64==32) rejected
        assert_eq!(choose_moe_split_k_groups(4160, 8, 2048, true), 1); // 4160/2=2080 (%64==32) rejected
        assert_eq!(choose_moe_split_k_groups(1056, 16, 512, false), 1); // 1056/2=528 (%32==16) rejected
        assert_eq!(choose_moe_split_k_groups(32768, 16, 512, true), 16);
        assert_eq!(choose_moe_split_k_groups(32768, 8, 2048, true), 8);
        let bs = 512usize;
        let a = 16usize;

        let query_vram_mib = || -> u64 {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };

        let make_inputs_ad = |base_cfg: V4Config, bn: usize, seed: u64| {
            let mut rng = SplitMix64::new(seed);
            let ent: Vec<f32> = (0..bs * bn * base_cfg.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mask: Vec<f32> = (0..bs * bn).map(|i| if i % bn == bn - 1 { 0.0 } else { 1.0 }).collect();
            let pair: Vec<i32> = (0..bs * bn * bn).map(|k| (k % 2304) as i32).collect();
            let goal: Vec<f32> = (0..bs * base_cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
            let act: Vec<f32> = (0..bs * a * base_cfg.action_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let actor: Vec<i32> = (0..bs * a).map(|i| (i % (bn - 1)) as i32).collect();
            let target: Vec<i32> = (0..bs * a).map(|i| ((i * 3 + 1) % (bn - 1)) as i32).collect();
            (
                Tensor::<AdC, 3>::from_data(TensorData::new(ent, [bs, bn, base_cfg.entity_dim]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(mask, [bs, bn]), &device),
                Tensor::<AdC, 3, Int>::from_data(TensorData::new(pair, [bs, bn, bn]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(goal, [bs, base_cfg.goal_dim]), &device),
                Tensor::<AdC, 3>::from_data(TensorData::new(act, [bs, a, base_cfg.action_dim]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(actor, [bs, a]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(target, [bs, a]), &device),
            )
        };

        // Optional isolated VRAM mode: W34B_MOE_VRAM_MODE=<train_base|train_route|train_all|infer_base|infer_all>:<static|smolgen>:<n>
        if let Ok(spec) = std::env::var("W34B_MOE_VRAM_MODE") {
            let parts: Vec<&str> = spec.split(':').collect();
            assert_eq!(parts.len(), 3);
            let mode = parts[0];
            let smolgen = parts[1] == "smolgen";
            let bn: usize = parts[2].parse().unwrap();
            let cfg = V4Config::tactical_192x3().with_smolgen(smolgen).with_moe(8, 2, 128, 128);
            let (route_on, igu_on) = match mode {
                "train_base" | "infer_base" => (false, false),
                "train_route" | "infer_route" => (true, false),
                "train_all" | "infer_all" => (true, true),
                other => panic!("unknown W34B_MOE_VRAM_MODE `{other}`"),
            };
            crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
            crate::v4_moe_cuda::set_wave34b_switches(route_on, igu_on);

            let v0 = query_vram_mib();
            let ms = if mode.starts_with("train") {
                let mut model = V4MoeModel::<AdC>::new(cfg, &device).unwrap().with_amp_bf16(true);
                let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
                let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) = make_inputs_ad(cfg.base, bn, 34_960 + bn as u64);
                for _ in 0..3 {
                    let (o, lc) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    model = optim.step(1e-4, model, g);
                    model.apply_routing_bias_updates_device(&lc);
                }
                AdC::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 12usize;
                for _ in 0..iters {
                    let (o, _lc) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    model = optim.step(1e-4, model, g);
                }
                AdC::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            } else {
                let model = V4MoeModel::<CudaBf16>::new(cfg, &device).unwrap();
                let mut rng = SplitMix64::new(34_970 + bn as u64);
                let ent_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new((0..bs * bn * cfg.base.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect(), [bs, bn, cfg.base.entity_dim]), (&device, DType::BF16));
                let mask_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let pair_t = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new((0..bs * bn * bn).map(|k| (k % 2304) as i32).collect(), [bs, bn, bn]), &device);
                let goal_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]), (&device, DType::BF16));
                let act_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * a * cfg.base.action_dim], [bs, a, cfg.base.action_dim]), (&device, DType::BF16));
                let actor_t = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| (i % bn) as i32).collect(), [bs, a]), &device);
                let target_t = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| ((i * 3 + 1) % bn) as i32).collect(), [bs, a]), &device);
                for _ in 0..4 {
                    let (o, _) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    let _ = o.value.hl_logits.sum().into_data();
                }
                CudaBf16::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 20usize;
                for _ in 0..iters {
                    let (o, lc) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits, lc));
                }
                CudaBf16::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let v1 = query_vram_mib();
            eprintln!(
                "W34B_MOE_VRAM mode={mode} kind={} N={bn} ms={ms:.2} sps={:.0} vram_before={v0}MiB vram_after={v1}MiB delta={}MiB",
                parts[1],
                bs as f64 / (ms * 1e-3),
                v1.saturating_sub(v0),
            );
            return;
        }

        // 1. Isolated MoE routing microbenchmark (3-layer equivalent = 3 calls per iter, fwd+bwd)
        for &t in &[8192usize, 16384, 32768] {
            let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
            let mut ffn = V4MoeFfn::<AdC>::new(&cfg, &device).unwrap();
            for (i, b) in ffn.routing_bias_mut().iter_mut().enumerate() {
                *b = (i as f32 - 3.5) * 0.01;
            }
            let mut rng = SplitMix64::new(34_500 + t as u64);
            let x_t = Tensor::<AdC, 2>::from_data(
                TensorData::new((0..t * cfg.base.d_model).map(|_| rng.next_f32() - 0.5).collect(), [t, cfg.base.d_model]),
                &device,
            );
            let mask_t = Tensor::<AdC, 2>::from_data(
                TensorData::new((0..t).map(|i| if i % 16 == 15 { 0.0f32 } else { 1.0f32 }).collect(), [1, t]),
                &device,
            );
            let dw_t = Tensor::<AdC, 2>::from_data(
                TensorData::new((0..t * 8).map(|_| rng.next_f32() - 0.5).collect(), [t, 8]),
                &device,
            );

            let run_route = |fused: bool| -> f64 {
                crate::v4_moe_cuda::set_wave34b_switches(fused, false);
                for _ in 0..4 {
                    let (w, _c) = ffn.compute_routing_device(&x_t, Some(&mask_t));
                    let g = (w * dw_t.clone()).sum().backward();
                    std::hint::black_box(ffn.router.weight.grad(&g));
                }
                AdC::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 30usize;
                for _ in 0..iters {
                    for _ in 0..3 {
                        let (w, c) = ffn.compute_routing_device(&x_t, Some(&mask_t));
                        let g = (w * dw_t.clone()).sum().backward();
                        std::hint::black_box((ffn.router.weight.grad(&g), c));
                    }
                }
                AdC::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let ms_old = run_route(false);
            let ms_new = run_route(true);
            eprintln!(
                "[W34B ISO ROUTING x3L T={t:5}] burn={ms_old:5.3}ms | fused={ms_new:5.3}ms ({:.2}x, -{:.3}ms)",
                ms_old / ms_new,
                ms_old - ms_new,
            );
        }

        // 2. Interleaved full V4MoeModel A/B: base (W31B) vs +route vs +igu vs all
        let cfgs: &[(&str, bool, bool)] = &[
            ("base", false, false),
            ("+route", true, false),
            ("+igu", false, true),
            ("all", true, true),
        ];

        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let cfg = V4Config::tactical_192x3().with_smolgen(smolgen).with_moe(8, 2, 128, 128);
            for &bn in &[16usize, 32, 64] {
                let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) =
                    make_inputs_ad(cfg.base, bn, 34_980 + bn as u64 + u64::from(smolgen) * 10);
                let mut models: Vec<V4MoeModel<AdC>> = cfgs
                    .iter()
                    .map(|_| V4MoeModel::<AdC>::new(cfg, &device).unwrap().with_amp_bf16(true))
                    .collect();
                let mut optims: Vec<V4FusedAdamW<AdC>> = cfgs
                    .iter()
                    .map(|_| V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default()))
                    .collect();
                let steps = if bn >= 64 { 8usize } else { 12usize };
                let mut per_ms: Vec<Vec<f64>> =
                    (0..cfgs.len()).map(|_| Vec::with_capacity(steps)).collect();

                let mut run_tr = |ci: usize, route_on: bool, igu_on: bool, update_bias: bool| {
                    crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                    crate::v4_moe_cuda::set_wave34b_switches(route_on, igu_on);
                    let (o, lc) = models[ci].forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        actor_t.clone(),
                        target_t.clone(),
                    );
                    let l = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    let m = models[ci].clone();
                    models[ci] = optims[ci].step(1e-4, m, g);
                    if update_bias {
                        models[ci].apply_routing_bias_updates_device(&lc);
                    }
                };

                // Warmup includes routing_bias update so timed steps exercise realistic non-zero bias!
                for (ci, &(_, route_on, igu_on)) in cfgs.iter().enumerate() {
                    for _ in 0..2 {
                        run_tr(ci, route_on, igu_on, true);
                    }
                }
                for _ in 0..steps {
                    for (ci, &(_, route_on, igu_on)) in cfgs.iter().enumerate() {
                        AdC::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_tr(ci, route_on, igu_on, false);
                        AdC::sync(&device).expect("post");
                        per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line = format!("[W34B MoE TRAIN+ADAMW {label:7} N={bn:2}]");
                let mut base_med = 1.0f64;
                for (ci, &(name, _, _)) in cfgs.iter().enumerate() {
                    let mut v = per_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_med = med;
                    }
                    let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_med / med);
                }
                eprintln!("{line}");

                // Pure Cuda<bf16> inference interleaved A/B
                let bf_m = V4MoeModel::<CudaBf16>::new(cfg, &device).unwrap();
                let mut rng = SplitMix64::new(34_990 + bn as u64);
                let ent_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new((0..bs * bn * cfg.base.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect(), [bs, bn, cfg.base.entity_dim]), (&device, DType::BF16));
                let mask_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let pair_b = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new((0..bs * bn * bn).map(|k| (k % 2304) as i32).collect(), [bs, bn, bn]), &device);
                let goal_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]), (&device, DType::BF16));
                let act_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * a * cfg.base.action_dim], [bs, a, cfg.base.action_dim]), (&device, DType::BF16));
                let actor_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| (i % bn) as i32).collect(), [bs, a]), &device);
                let target_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| ((i * 3 + 1) % bn) as i32).collect(), [bs, a]), &device);

                let mut inf_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(14); cfgs.len()];
                let run_inf = |route_on: bool, igu_on: bool| {
                    crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                    crate::v4_moe_cuda::set_wave34b_switches(route_on, igu_on);
                    let (o, _) = bf_m.forward_with_counts(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), actor_b.clone(), target_b.clone());
                    let chk = o.value.hl_logits.sum().into_data().convert::<f32>().to_vec::<f32>().unwrap()[0];
                    assert!(chk.is_finite());
                };
                for &(_, route_on, igu_on) in cfgs {
                    for _ in 0..3 {
                        run_inf(route_on, igu_on);
                    }
                }
                for _ in 0..14 {
                    for (ci, &(_, route_on, igu_on)) in cfgs.iter().enumerate() {
                        CudaBf16::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_inf(route_on, igu_on);
                        CudaBf16::sync(&device).expect("post");
                        inf_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line_i = format!("[W34B MoE PURE-BF16   {label:7} N={bn:2}]");
                let mut base_imed = 1.0f64;
                for (ci, &(name, _, _)) in cfgs.iter().enumerate() {
                    let mut v = inf_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_imed = med;
                    }
                    let _ = write!(line_i, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_imed / med);
                }
                eprintln!("{line_i}");
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn wave35d_cuda_v4_moe_parity() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::module::AutodiffModule;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};

        type AdC = Autodiff<Cuda<f32>>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave34bSwitchResetGuard;
        let device = CudaDevice::default();

        // Guard against cubek-matmul 0.2.0 ghost K-stage OOB NaN boundaries:
        assert_eq!(choose_moe_split_k_groups(1088, 16, 512, true), 1); // 1088/2=544 (%64==32) rejected
        assert_eq!(choose_moe_split_k_groups(4160, 8, 2048, true), 1); // 4160/2=2080 (%64==32) rejected
        assert_eq!(choose_moe_split_k_groups(1056, 16, 512, false), 1); // 1056/2=528 (%32==16) rejected
        assert_eq!(choose_moe_split_k_groups(32768, 16, 512, true), 16);
        assert_eq!(choose_moe_split_k_groups(32768, 8, 2048, true), 8);

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| {
                    assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                    (x - y).abs()
                })
                .fold(0.0f32, f32::max)
        };

        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let base_cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
            let cfg = base_cfg.with_moe(8, 2, 128, 128);
            let mut model = V4MoeModel::<AdC>::new(cfg, &device).expect("init V4MoeModel");

            let mut rng = SplitMix64::new(35_100 + u64::from(smolgen));
            let fill = |rng: &mut SplitMix64, len: usize, sc: f32| -> Vec<f32> {
                (0..len).map(|_| (rng.next_f32() * 2.0 - 1.0) * sc).collect()
            };
            let pt_len = base_cfg.n_layers * base_cfg.n_heads * base_cfg.pair_buckets;
            model.pair_table = Param::initialized(
                model.pair_table.id,
                Tensor::<AdC, 3>::from_data(
                    TensorData::new(
                        fill(&mut rng, pt_len, 0.2),
                        [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                    ),
                    &device,
                )
                .require_grad(),
            );
            if let Some(ref ptd) = model.pair_table_dyn {
                model.pair_table_dyn = Some(Param::initialized(
                    ptd.id,
                    Tensor::<AdC, 3>::from_data(
                        TensorData::new(
                            fill(&mut rng, pt_len, 0.15),
                            [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                        ),
                        &device,
                    )
                    .require_grad(),
                ));
            }
            for (li, layer) in model.layers.iter_mut().enumerate() {
                for (ei, b) in layer.moe.routing_bias_mut().iter_mut().enumerate() {
                    // Force expert 0 and expert 7 to be empty (`count[k]==0`) on layer 1!
                    if li == 1 && (ei == 0 || ei == 7) {
                        *b = -10.0;
                    } else {
                        *b = ((li as f32) * 0.03 - 0.04) + ((ei as f32) - 3.5) * 0.02;
                    }
                }
            }

            let b = 2usize;
            let a = 8usize;
            for &(amp, n) in &[
                (false, 1usize),
                (false, 16),
                (false, 64),
                (false, 70),
                (true, 1),
                (true, 16),
                (true, 32),
                (true, 64),
                (true, 70),
            ] {
                let m = model.clone().with_amp_bf16(amp);
                let mut irng = SplitMix64::new(35_200 + n as u64 + u64::from(smolgen) * 17);
                let ent_v = fill(&mut irng, b * n * base_cfg.entity_dim, 0.8);
                let mut mask_v = vec![1.0f32; b * n];
                if n >= 4 {
                    mask_v[n - 1] = 0.0;
                }
                let pair_v: Vec<i32> = (0..b * n * n).map(|k| (k % 2304) as i32).collect();
                let goal_v = fill(&mut irng, b * base_cfg.goal_dim, 0.5);
                let act_v = fill(&mut irng, b * a * base_cfg.action_dim, 0.8);
                let actor_v: Vec<i32> = (0..b * a).map(|i| (i % n) as i32).collect();
                let target_v: Vec<i32> = (0..b * a).map(|i| ((i * 3 + 1) % n) as i32).collect();

                let mk = || {
                    (
                        Tensor::<AdC, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base_cfg.entity_dim]), &device),
                        Tensor::<AdC, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), &device),
                        Tensor::<AdC, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdC, 2>::from_data(TensorData::new(goal_v.clone(), [b, base_cfg.goal_dim]), &device)),
                        Tensor::<AdC, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base_cfg.action_dim]), &device),
                        Tensor::<AdC, 2, Int>::from_data(TensorData::new(actor_v.clone(), [b, a]), &device),
                        Tensor::<AdC, 2, Int>::from_data(TensorData::new(target_v.clone(), [b, a]), &device),
                    )
                };

                // Reference: Wave 34B (`skip_zero=false, split_k=false, sparse_bf16=false`)
                crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                crate::v4_moe_cuda::set_wave34b_switches(true, true);
                crate::v4_moe_cuda::set_wave35d_switches(false, false, false);
                let (e, mk_t, p, g, ac, ai, ti) = mk();
                let (o_ref, c_ref) = m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                let l_ref = o_ref.value.hl_logits.clone().powf_scalar(2.0).mean()
                    + o_ref.policy_q.policy_logits.clone().powf_scalar(2.0).mean()
                    + o_ref.policy_q.sibling_q.clone().powf_scalar(2.0).mean();
                let gr_ref = l_ref.backward();
                let ref_hl = o_ref.value.hl_logits.into_data().to_vec::<f32>().unwrap();
                let ref_pol = o_ref.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
                let ref_counts: Vec<Vec<f32>> = c_ref
                    .iter()
                    .map(|c| c.clone().into_data().to_vec::<f32>().unwrap())
                    .collect();
                assert_eq!(ref_counts[1][0], 0.0, "layer 1 expert 0 must be empty");
                assert_eq!(ref_counts[1][7], 0.0, "layer 1 expert 7 must be empty");
                let ref_r0 = m.layers[0].moe.router.weight.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap();
                let ref_s0 = m.layers[0].moe.shared.gate_up.weight.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap();
                let ref_e0 = m.layers[0].moe.routed[0].gate_up.weight.grad(&gr_ref).unwrap().into_data().to_vec::<f32>().unwrap();

                for &(sparse_on, tag) in &[(false, "part1"), (true, "w35d_all")] {
                    crate::v4_moe_cuda::set_wave35d_switches(true, true, sparse_on);
                    let (e, mk_t, p, g, ac, ai, ti) = mk();
                    let (o_f, c_f) = m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    let l_f = o_f.value.hl_logits.clone().powf_scalar(2.0).mean()
                        + o_f.policy_q.policy_logits.clone().powf_scalar(2.0).mean()
                        + o_f.policy_q.sibling_q.clone().powf_scalar(2.0).mean();
                    let gr_f = l_f.backward();

                    let f_counts: Vec<Vec<f32>> = c_f
                        .iter()
                        .map(|c| c.clone().into_data().to_vec::<f32>().unwrap())
                        .collect();
                    assert_eq!(f_counts[1][0], 0.0, "empty expert 0 count mismatch");
                    assert_eq!(f_counts[1][7], 0.0, "empty expert 7 count mismatch");
                    // Empty experts on layer 1 must have exact zero grads!
                    let g_empty0 = m.layers[1].moe.routed[0].gate_up.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap();
                    let g_empty7 = m.layers[1].moe.routed[7].down.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap();
                    assert!(g_empty0.iter().all(|&v| v == 0.0), "W35D {tag} empty expert 0 grad non-zero");
                    assert!(g_empty7.iter().all(|&v| v == 0.0), "W35D {tag} empty expert 7 grad non-zero");

                    let same_route = ref_counts == f_counts;
                    let tol = if !amp {
                        1e-3f32
                    } else if same_route {
                        4e-2f32
                    } else {
                        1.5e-1f32
                    };
                    let e_hl = max_diff(&ref_hl, &o_f.value.hl_logits.into_data().to_vec::<f32>().unwrap());
                    let e_pol = max_diff(&ref_pol, &o_f.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap());
                    assert!(
                        e_hl < tol && e_pol < tol,
                        "W35D {tag} {label} amp={amp} N={n} rt={same_route}: hl={e_hl:.2e} pol={e_pol:.2e}"
                    );
                    if !amp || same_route {
                        let e_r0 = max_diff(&ref_r0, &m.layers[0].moe.router.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap());
                        let e_s0 = max_diff(&ref_s0, &m.layers[0].moe.shared.gate_up.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap());
                        let e_e0 = max_diff(&ref_e0, &m.layers[0].moe.routed[0].gate_up.weight.grad(&gr_f).unwrap().into_data().to_vec::<f32>().unwrap());
                        assert!(
                            e_r0 < tol && e_s0 < tol && e_e0 < tol,
                            "W35D {tag} grads {label} amp={amp} N={n}: r0={e_r0:.2e} s0={e_s0:.2e} e0={e_e0:.2e}"
                        );
                    }
                }

                // Pure Cuda<bf16, i32> parity (including odd T > 256 at B=21, N=15 -> 315!)
                if !amp && (n == 16 || n == 64) {
                    let bf_m = model.valid().cast_to_bf16_inference(&device);
                    let mk_bf = || {
                        (
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base_cfg.entity_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), &device),
                            Some(Tensor::<CudaBf16, 2>::from_data(TensorData::new(goal_v.clone(), [b, base_cfg.goal_dim]), (&device, DType::BF16))),
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base_cfg.action_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(actor_v.clone(), [b, a]), &device),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(target_v.clone(), [b, a]), &device),
                        )
                    };
                    crate::v4_moe_cuda::set_wave35d_switches(false, false, false);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (ob_ref, _) = bf_m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    crate::v4_moe_cuda::set_wave35d_switches(true, true, true);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (ob_f, cb_f) = bf_m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    for c in &cb_f {
                        assert_eq!(c.dtype(), DType::F32);
                    }
                    let e_bf = max_diff(
                        &ob_ref.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                        &ob_f.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                    );
                    assert!(e_bf < 1.5e-1, "W35D pure-BF16 {label} N={n} err={e_bf:.2e}");
                }
            }

            // Odd count > 256 check (`B=19, N=17 -> T=323`, exact F32 counts on pure BF16!)
            {
                let bf_m = model.valid().cast_to_bf16_inference(&device);
                let bo = 19usize;
                let no = 17usize;
                let ent_o = Tensor::<CudaBf16, 3>::from_data(TensorData::new(fill(&mut rng, bo * no * base_cfg.entity_dim, 0.5), [bo, no, base_cfg.entity_dim]), (&device, DType::BF16));
                let mask_o = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bo * no], [bo, no]), (&device, DType::BF16));
                let pair_o = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new((0..bo * no * no).map(|k| (k % 2304) as i32).collect(), [bo, no, no]), &device);
                let goal_o = Tensor::<CudaBf16, 2>::from_data(TensorData::new(fill(&mut rng, bo * base_cfg.goal_dim, 0.3), [bo, base_cfg.goal_dim]), (&device, DType::BF16));
                let act_o = Tensor::<CudaBf16, 3>::from_data(TensorData::new(fill(&mut rng, bo * a * base_cfg.action_dim, 0.5), [bo, a, base_cfg.action_dim]), (&device, DType::BF16));
                let actor_o = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bo * a).map(|i| (i % no) as i32).collect(), [bo, a]), &device);
                let target_o = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bo * a).map(|i| ((i * 3 + 1) % no) as i32).collect(), [bo, a]), &device);
                crate::v4_moe_cuda::set_wave35d_switches(true, true, true);
                let (_, counts_o) = bf_m.forward_with_counts(ent_o, mask_o, pair_o, Some(goal_o), act_o, actor_o, target_o);
                for c in &counts_o {
                    let s: f32 = c.clone().into_data().to_vec::<f32>().unwrap().iter().sum();
                    assert_eq!(s, (bo * no * 2) as f32, "exact odd count sum mismatch");
                }
            }

            // 5-step V4FusedAdamW convergence with AMP-BF16 + W35D
            crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
            crate::v4_moe_cuda::set_wave34b_switches(true, true);
            crate::v4_moe_cuda::set_wave35d_switches(true, true, true);
            let mut tr_m = model.clone().with_amp_bf16(true);
            let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
            let n_tr = 32usize;
            let ent_tr = Tensor::<AdC, 3>::from_data(TensorData::new(fill(&mut rng, b * n_tr * base_cfg.entity_dim, 0.8), [b, n_tr, base_cfg.entity_dim]), &device);
            let mask_tr = Tensor::<AdC, 2>::ones([b, n_tr], &device);
            let pair_tr = Tensor::<AdC, 3, Int>::from_data(TensorData::new((0..b * n_tr * n_tr).map(|k| (k % 2304) as i32).collect(), [b, n_tr, n_tr]), &device);
            let goal_tr = Tensor::<AdC, 2>::from_data(TensorData::new(fill(&mut rng, b * base_cfg.goal_dim, 0.5), [b, base_cfg.goal_dim]), &device);
            let act_tr = Tensor::<AdC, 3>::from_data(TensorData::new(fill(&mut rng, b * a * base_cfg.action_dim, 0.8), [b, a, base_cfg.action_dim]), &device);
            let actor_tr = Tensor::<AdC, 2, Int>::from_data(TensorData::new((0..b * a).map(|i| (i % n_tr) as i32).collect(), [b, a]), &device);
            let target_tr = Tensor::<AdC, 2, Int>::from_data(TensorData::new((0..b * a).map(|i| ((i * 3 + 1) % n_tr) as i32).collect(), [b, a]), &device);
            let mut losses = Vec::with_capacity(5);
            for _ in 0..5 {
                let (o, lc) = tr_m.forward_with_counts(ent_tr.clone(), mask_tr.clone(), pair_tr.clone(), Some(goal_tr.clone()), act_tr.clone(), actor_tr.clone(), target_tr.clone());
                let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let lv = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                assert!(lv.is_finite());
                losses.push(lv);
                let g = l.backward();
                tr_m = optim.step(3e-4, tr_m, g);
                tr_m.apply_routing_bias_updates_device(&lc);
            }
            assert!(losses[4] < losses[0], "W35D MoE {label} 5-step loss did not decrease: {losses:?}");
        }
        eprintln!("[Wave35D full V4MoeModel parity] ALL PASS (FP32 + AMP-BF16 + pure-BF16 + empty-expert + odd>256 + 5-step V4FusedAdamW)");
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "Wave 35D RTX 5070 Ti A/B benchmark (isolated MoE FFN microbench + V4MoeModel AMP-BF16+W34B+V4FusedAdamW + pure Cuda<bf16> + VRAM)"]
    #[test]
    fn wave35d_cuda_v4_moe_ab_benchmark() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};
        use std::fmt::Write as _;
        use std::time::Instant;

        type AdC = Autodiff<Cuda<f32>>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave34bSwitchResetGuard;
        let device = CudaDevice::default();

        // Guard against cubek-matmul 0.2.0 ghost K-stage OOB NaN boundaries:
        assert_eq!(choose_moe_split_k_groups(1088, 16, 512, true), 1); // 1088/2=544 (%64==32) rejected
        assert_eq!(choose_moe_split_k_groups(4160, 8, 2048, true), 1); // 4160/2=2080 (%64==32) rejected
        assert_eq!(choose_moe_split_k_groups(1056, 16, 512, false), 1); // 1056/2=528 (%32==16) rejected
        assert_eq!(choose_moe_split_k_groups(32768, 16, 512, true), 16);
        assert_eq!(choose_moe_split_k_groups(32768, 8, 2048, true), 8);
        let bs = 512usize;
        let a = 16usize;

        let query_vram_mib = || -> u64 {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };

        let make_inputs_ad = |base_cfg: V4Config, bn: usize, seed: u64| {
            let mut rng = SplitMix64::new(seed);
            let ent: Vec<f32> = (0..bs * bn * base_cfg.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mask: Vec<f32> = (0..bs * bn).map(|i| if i % bn == bn - 1 { 0.0 } else { 1.0 }).collect();
            let pair: Vec<i32> = (0..bs * bn * bn).map(|k| (k % 2304) as i32).collect();
            let goal: Vec<f32> = (0..bs * base_cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
            let act: Vec<f32> = (0..bs * a * base_cfg.action_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let actor: Vec<i32> = (0..bs * a).map(|i| (i % (bn - 1)) as i32).collect();
            let target: Vec<i32> = (0..bs * a).map(|i| ((i * 3 + 1) % (bn - 1)) as i32).collect();
            (
                Tensor::<AdC, 3>::from_data(TensorData::new(ent, [bs, bn, base_cfg.entity_dim]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(mask, [bs, bn]), &device),
                Tensor::<AdC, 3, Int>::from_data(TensorData::new(pair, [bs, bn, bn]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(goal, [bs, base_cfg.goal_dim]), &device),
                Tensor::<AdC, 3>::from_data(TensorData::new(act, [bs, a, base_cfg.action_dim]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(actor, [bs, a]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(target, [bs, a]), &device),
            )
        };

        // Separate-process VRAM mode: W35D_MOE_VRAM_MODE=<train_w34b|train_part1|train_all|infer_w34b|infer_all>:<static|smolgen>:<n>
        if let Ok(spec) = std::env::var("W35D_MOE_VRAM_MODE") {
            let parts: Vec<&str> = spec.split(':').collect();
            assert_eq!(parts.len(), 3);
            let mode = parts[0];
            let smolgen = parts[1] == "smolgen";
            let bn: usize = parts[2].parse().unwrap();
            let cfg = V4Config::tactical_192x3().with_smolgen(smolgen).with_moe(8, 2, 128, 128);
            let (sk_z, sk_m, sp_bf) = match mode {
                "train_w34b" | "infer_w34b" => (false, false, false),
                "train_part1" | "infer_part1" => (true, true, false),
                "train_all" | "infer_all" => (true, true, true),
                other => panic!("unknown W35D_MOE_VRAM_MODE `{other}`"),
            };
            crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
            crate::v4_moe_cuda::set_wave34b_switches(true, true);
            crate::v4_moe_cuda::set_wave35d_switches(sk_z, sk_m, sp_bf);

            let v0 = query_vram_mib();
            let ms = if mode.starts_with("train") {
                let mut model = V4MoeModel::<AdC>::new(cfg, &device).unwrap().with_amp_bf16(true);
                let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
                let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) = make_inputs_ad(cfg.base, bn, 35_960 + bn as u64);
                for _ in 0..3 {
                    let (o, lc) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    model = optim.step(1e-4, model, g);
                    model.apply_routing_bias_updates_device(&lc);
                }
                AdC::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 12usize;
                for _ in 0..iters {
                    let (o, _lc) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    model = optim.step(1e-4, model, g);
                }
                AdC::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            } else {
                let model = V4MoeModel::<CudaBf16>::new(cfg, &device).unwrap();
                let mut rng = SplitMix64::new(35_970 + bn as u64);
                let ent_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new((0..bs * bn * cfg.base.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect(), [bs, bn, cfg.base.entity_dim]), (&device, DType::BF16));
                let mask_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let pair_t = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new((0..bs * bn * bn).map(|k| (k % 2304) as i32).collect(), [bs, bn, bn]), &device);
                let goal_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]), (&device, DType::BF16));
                let act_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * a * cfg.base.action_dim], [bs, a, cfg.base.action_dim]), (&device, DType::BF16));
                let actor_t = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| (i % bn) as i32).collect(), [bs, a]), &device);
                let target_t = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| ((i * 3 + 1) % bn) as i32).collect(), [bs, a]), &device);
                for _ in 0..4 {
                    let (o, _) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    let _ = o.value.hl_logits.sum().into_data();
                }
                CudaBf16::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 20usize;
                for _ in 0..iters {
                    let (o, lc) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits, lc));
                }
                CudaBf16::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let v1 = query_vram_mib();
            eprintln!(
                "W35D_MOE_VRAM mode={mode} kind={} N={bn} ms={ms:.2} sps={:.0} vram_before={v0}MiB vram_after={v1}MiB delta={}MiB",
                parts[1],
                bs as f64 / (ms * 1e-3),
                v1.saturating_sub(v0),
            );
            return;
        }

        // 1. Isolated 3-layer MoE FFN microbenchmark (AMP-BF16 fwd+bwd)
        let iso_cfgs: &[(&str, bool, bool, bool)] = &[
            ("w34b", false, false, false),
            ("part1", true, true, false),
            ("w35d_all", true, true, true),
        ];
        for &t in &[8192usize, 16384, 32768] {
            let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
            let ffn = V4MoeFfn::<AdC>::new(&cfg, &device).unwrap().with_amp_bf16(true);
            let mut rng = SplitMix64::new(35_500 + t as u64);
            let x_t = Tensor::<AdC, 3>::from_data(
                TensorData::new((0..t * cfg.base.d_model).map(|_| rng.next_f32() - 0.5).collect(), [bs, t / bs, cfg.base.d_model]),
                &device,
            );
            let mask_t = Tensor::<AdC, 2>::from_data(
                TensorData::new((0..t).map(|i| if i % 16 == 15 { 0.0f32 } else { 1.0f32 }).collect(), [bs, t / bs]),
                &device,
            );
            let dy_t = Tensor::<AdC, 3>::from_data(
                TensorData::new((0..t * cfg.base.d_model).map(|_| rng.next_f32() - 0.5).collect(), [bs, t / bs, cfg.base.d_model]),
                &device,
            );
            let mut line = format!("[W35D ISO MoE-FFN x3L T={t:5}]");
            let mut base_ms = 1.0f64;
            for (ci, &(name, skz, skm, sp)) in iso_cfgs.iter().enumerate() {
                crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                crate::v4_moe_cuda::set_wave34b_switches(true, true);
                crate::v4_moe_cuda::set_wave35d_switches(skz, skm, sp);
                for _ in 0..3 {
                    let (y, _c) = ffn.forward_device_opts(x_t.clone(), Some(&mask_t), true, true);
                    let g = (y * dy_t.clone().cast(FloatDType::BF16)).sum().backward();
                    std::hint::black_box(ffn.routed[0].gate_up.weight.grad(&g));
                }
                AdC::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 10usize;
                for _ in 0..iters {
                    for _ in 0..3 {
                        let (y, c) = ffn.forward_device_opts(x_t.clone(), Some(&mask_t), true, true);
                        let g = (y * dy_t.clone().cast(FloatDType::BF16)).sum().backward();
                        std::hint::black_box((ffn.routed[0].gate_up.weight.grad(&g), c));
                    }
                }
                AdC::sync(&device).expect("post");
                let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                if ci == 0 {
                    base_ms = ms;
                }
                let _ = write!(line, " {name}={ms:5.2}ms({:.2}x)", base_ms / ms);
            }
            eprintln!("{line}");
        }

        // 2. Interleaved full V4MoeModel A/B: w34b vs part1 vs w35d_all
        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let cfg = V4Config::tactical_192x3().with_smolgen(smolgen).with_moe(8, 2, 128, 128);
            for &bn in &[16usize, 32, 64] {
                let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) =
                    make_inputs_ad(cfg.base, bn, 35_980 + bn as u64 + u64::from(smolgen) * 10);
                let mut models: Vec<V4MoeModel<AdC>> = iso_cfgs
                    .iter()
                    .map(|_| V4MoeModel::<AdC>::new(cfg, &device).unwrap().with_amp_bf16(true))
                    .collect();
                let mut optims: Vec<V4FusedAdamW<AdC>> = iso_cfgs
                    .iter()
                    .map(|_| V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default()))
                    .collect();
                let steps = if bn >= 64 { 8usize } else { 12usize };
                let mut per_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); iso_cfgs.len()];

                let mut run_tr = |ci: usize, skz: bool, skm: bool, sp: bool, update_bias: bool| {
                    crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                    crate::v4_moe_cuda::set_wave34b_switches(true, true);
                    crate::v4_moe_cuda::set_wave35d_switches(skz, skm, sp);
                    let (o, lc) = models[ci].forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        actor_t.clone(),
                        target_t.clone(),
                    );
                    let l = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    let m = models[ci].clone();
                    models[ci] = optims[ci].step(1e-4, m, g);
                    if update_bias {
                        models[ci].apply_routing_bias_updates_device(&lc);
                    }
                };

                for (ci, &(_, skz, skm, sp)) in iso_cfgs.iter().enumerate() {
                    for _ in 0..2 {
                        run_tr(ci, skz, skm, sp, true);
                    }
                }
                for _ in 0..steps {
                    for (ci, &(_, skz, skm, sp)) in iso_cfgs.iter().enumerate() {
                        AdC::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_tr(ci, skz, skm, sp, false);
                        AdC::sync(&device).expect("post");
                        per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line = format!("[W35D MoE TRAIN+ADAMW {label:7} N={bn:2}]");
                let mut base_med = 1.0f64;
                for (ci, &(name, _, _, _)) in iso_cfgs.iter().enumerate() {
                    let mut v = per_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_med = med;
                    }
                    let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_med / med);
                }
                eprintln!("{line}");

                // Pure Cuda<bf16> inference interleaved A/B
                let bf_m = V4MoeModel::<CudaBf16>::new(cfg, &device).unwrap();
                let mut rng = SplitMix64::new(35_990 + bn as u64);
                let ent_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new((0..bs * bn * cfg.base.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect(), [bs, bn, cfg.base.entity_dim]), (&device, DType::BF16));
                let mask_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let pair_b = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new((0..bs * bn * bn).map(|k| (k % 2304) as i32).collect(), [bs, bn, bn]), &device);
                let goal_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]), (&device, DType::BF16));
                let act_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * a * cfg.base.action_dim], [bs, a, cfg.base.action_dim]), (&device, DType::BF16));
                let actor_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| (i % bn) as i32).collect(), [bs, a]), &device);
                let target_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| ((i * 3 + 1) % bn) as i32).collect(), [bs, a]), &device);

                let mut inf_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(14); iso_cfgs.len()];
                let run_inf = |skz: bool, skm: bool, sp: bool| {
                    crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                    crate::v4_moe_cuda::set_wave34b_switches(true, true);
                    crate::v4_moe_cuda::set_wave35d_switches(skz, skm, sp);
                    let (o, _) = bf_m.forward_with_counts(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), actor_b.clone(), target_b.clone());
                    let chk = o.value.hl_logits.sum().into_data().convert::<f32>().to_vec::<f32>().unwrap()[0];
                    assert!(chk.is_finite());
                };
                for &(_, skz, skm, sp) in iso_cfgs {
                    for _ in 0..3 {
                        run_inf(skz, skm, sp);
                    }
                }
                for _ in 0..14 {
                    for (ci, &(_, skz, skm, sp)) in iso_cfgs.iter().enumerate() {
                        CudaBf16::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_inf(skz, skm, sp);
                        CudaBf16::sync(&device).expect("post");
                        inf_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line_i = format!("[W35D MoE PURE-BF16   {label:7} N={bn:2}]");
                let mut base_imed = 1.0f64;
                for (ci, &(name, _, _, _)) in iso_cfgs.iter().enumerate() {
                    let mut v = inf_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_imed = med;
                    }
                    let _ = write!(line_i, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_imed / med);
                }
                eprintln!("{line_i}");
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn wave36a_cuda_v4_moe_parity() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::module::AutodiffModule;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};

        type AdC = Autodiff<Cuda<f32>>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave34bSwitchResetGuard;
        let device = CudaDevice::default();

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| {
                    assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                    (x - y).abs()
                })
                .fold(0.0f32, f32::max)
        };

        // 1. Unequal-width (`s_ff = 128 != e_ff = 64`) `out_bf16 = {true, false}` under AMP-BF16
        //    across sparse-enabled, sparse-disabled (interleaved), and dense split fallback!
        {
            let cfg_uneq = V4Config::tactical_192x3().with_moe(8, 3, 128, 64);
            let ffn = V4MoeFfn::<AdC>::new(&cfg_uneq, &device)
                .unwrap()
                .with_amp_bf16(true);
            let mut rng = SplitMix64::new(36_050);
            let b = 2usize;
            let n = 16usize;
            let d = cfg_uneq.base.d_model;
            let x_v: Vec<f32> = (0..b * n * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.6).collect();
            let mask_v: Vec<f32> = (0..b * n).map(|i| if i == 5 { 0.0 } else { 1.0 }).collect();
            let dy_v: Vec<f32> = (0..b * n * d).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.5).collect();

            for &out_bf16 in &[false, true] {
                let run_ffn = |sparse_on: bool, igu_on: bool| {
                    crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                    crate::v4_moe_cuda::set_wave34b_switches(true, igu_on);
                    crate::v4_moe_cuda::set_wave35d_switches(true, true, sparse_on);
                    crate::v4_moe_cuda::set_wave36a_mode(crate::v4_moe_cuda::W36A_DEFAULT_MODE);
                    let xt = Tensor::<AdC, 3>::from_data(TensorData::new(x_v.clone(), [b, n, d]), &device)
                        .require_grad();
                    let mt = Tensor::<AdC, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), &device);
                    let (y, cnt) = ffn.forward_device_opts(xt.clone(), Some(&mt), true, out_bf16);
                    assert_eq!(
                        y.dtype(),
                        if out_bf16 { DType::BF16 } else { DType::F32 },
                        "unequal-width out_bf16={out_bf16} sparse={sparse_on} igu={igu_on} dtype mismatch"
                    );
                    let dyt = Tensor::<AdC, 3>::from_data(
                        TensorData::new(dy_v.clone(), [b, n, d]),
                        (&device, if out_bf16 { DType::BF16 } else { DType::F32 }),
                    );
                    let g = (y.clone() * dyt).sum().backward();
                    (
                        y.into_data().convert::<f32>().to_vec::<f32>().unwrap(),
                        cnt.into_data().to_vec::<f32>().unwrap(),
                        xt.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap(),
                        ffn.router.weight.grad(&g).unwrap().into_data().to_vec::<f32>().unwrap(),
                    )
                };
                let (y_sp, c_sp, dx_sp, dr_sp) = run_ffn(true, true);
                let (y_igu, c_igu, dx_igu, dr_igu) = run_ffn(false, true);
                let (y_den, c_den, dx_den, dr_den) = run_ffn(false, false);
                assert_eq!(c_sp, c_igu);
                assert_eq!(c_sp, c_den);
                assert!(max_diff(&y_sp, &y_igu) < 2e-2, "uneq sparse vs igu y mismatch");
                assert!(max_diff(&y_igu, &y_den) < 2e-2, "uneq igu vs dense y mismatch");
                assert!(max_diff(&dx_sp, &dx_igu) < 4e-2, "uneq sparse vs igu dx mismatch");
                assert!(max_diff(&dx_igu, &dx_den) < 4e-2, "uneq igu vs dense dx mismatch");
                assert!(max_diff(&dr_sp, &dr_igu) < 4e-2, "uneq sparse vs igu router grad mismatch");
                assert!(max_diff(&dr_igu, &dr_den) < 4e-2, "uneq igu vs dense router grad mismatch");
            }
            crate::v4_moe_cuda::set_wave34b_switches(true, true);
            crate::v4_moe_cuda::set_wave35d_switches(true, true, true);
        }

        // 2. Full V4MoeModel parity: baseline W36A_MODE=0 vs {1=qkv, 2=pack, 4=active_bits, 7=all}
        //    across static & smolgen, FP32 / AMP-BF16 / pure Cuda<bf16> / V4MoePreparedInfer,
        //    plus empty experts, unequal widths, top_k=3, and 5-step V4FusedAdamW!
        for &(label, smolgen, top_k, e_ff) in &[
            ("static_128_k2", false, 2usize, 128usize),
            ("smolgen_128_k2", true, 2usize, 128usize),
            ("smolgen_64_k3", true, 3usize, 64usize),
        ] {
            let base_cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
            let cfg = base_cfg.with_moe(8, top_k, 128, e_ff);
            let mut model = V4MoeModel::<AdC>::new(cfg, &device).expect("init V4MoeModel");

            // Prepared snapshot MUST panic on Autodiff backend (cannot misuse during training!).
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = model.prepare_cuda_inference();
                }))
                .is_err(),
                "prepare_cuda_inference must reject Autodiff<Cuda>"
            );

            let mut rng = SplitMix64::new(36_100 + u64::from(smolgen) * 7 + top_k as u64 * 13);
            let fill = |rng: &mut SplitMix64, len: usize, sc: f32| -> Vec<f32> {
                (0..len).map(|_| (rng.next_f32() * 2.0 - 1.0) * sc).collect()
            };
            let pt_len = base_cfg.n_layers * base_cfg.n_heads * base_cfg.pair_buckets;
            model.pair_table = Param::initialized(
                model.pair_table.id,
                Tensor::<AdC, 3>::from_data(
                    TensorData::new(
                        fill(&mut rng, pt_len, 0.2),
                        [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                    ),
                    &device,
                )
                .require_grad(),
            );
            if let Some(ref ptd) = model.pair_table_dyn {
                model.pair_table_dyn = Some(Param::initialized(
                    ptd.id,
                    Tensor::<AdC, 3>::from_data(
                        TensorData::new(
                            fill(&mut rng, pt_len, 0.15),
                            [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                        ),
                        &device,
                    )
                    .require_grad(),
                ));
            }
            for (li, layer) in model.layers.iter_mut().enumerate() {
                for (ei, b) in layer.moe.routing_bias_mut().iter_mut().enumerate() {
                    if li == 1 && (ei == 0 || ei == 7) {
                        *b = -10.0; // force empty experts 0 & 7 on layer 1
                    } else {
                        *b = ((li as f32) * 0.03 - 0.04) + ((ei as f32) - 3.5) * 0.02;
                    }
                }
            }

            let b = 2usize;
            let a = 8usize;
            let shapes: &[(bool, usize)] = if top_k == 3 {
                &[(true, 16), (true, 64)]
            } else {
                &[(false, 16), (false, 64), (true, 1), (true, 16), (true, 32), (true, 64), (true, 70)]
            };
            for &(amp, n) in shapes {
                let m = model.clone().with_amp_bf16(amp);
                let mut irng = SplitMix64::new(36_200 + n as u64 + u64::from(smolgen) * 19);
                let ent_v = fill(&mut irng, b * n * base_cfg.entity_dim, 0.8);
                let mut mask_v = vec![1.0f32; b * n];
                if n >= 4 {
                    mask_v[n - 1] = 0.0;
                }
                let pair_v: Vec<i32> = (0..b * n * n).map(|k| (k % 2304) as i32).collect();
                let goal_v = fill(&mut irng, b * base_cfg.goal_dim, 0.5);
                let act_v = fill(&mut irng, b * a * base_cfg.action_dim, 0.8);
                let actor_v: Vec<i32> = (0..b * a).map(|i| (i % n) as i32).collect();
                let target_v: Vec<i32> = (0..b * a).map(|i| ((i * 3 + 1) % n) as i32).collect();

                let mk = || {
                    (
                        Tensor::<AdC, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base_cfg.entity_dim]), &device),
                        Tensor::<AdC, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), &device),
                        Tensor::<AdC, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), &device),
                        Some(Tensor::<AdC, 2>::from_data(TensorData::new(goal_v.clone(), [b, base_cfg.goal_dim]), &device)),
                        Tensor::<AdC, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base_cfg.action_dim]), &device),
                        Tensor::<AdC, 2, Int>::from_data(TensorData::new(actor_v.clone(), [b, a]), &device),
                        Tensor::<AdC, 2, Int>::from_data(TensorData::new(target_v.clone(), [b, a]), &device),
                    )
                };

                crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                crate::v4_moe_cuda::set_wave34b_switches(true, true);
                crate::v4_moe_cuda::set_wave35d_switches(true, true, true);
                crate::v4_moe_cuda::set_wave36a_mode(0);
                let (e, mk_t, p, g, ac, ai, ti) = mk();
                let (o0, c0) = m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                let l0 = o0.value.hl_logits.clone().powf_scalar(2.0).mean()
                    + o0.policy_q.policy_logits.clone().powf_scalar(2.0).mean()
                    + o0.policy_q.sibling_q.clone().powf_scalar(2.0).mean();
                let gr0 = l0.backward();
                let hl0 = o0.value.hl_logits.into_data().to_vec::<f32>().unwrap();
                let pol0 = o0.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
                let cnt0: Vec<Vec<f32>> = c0.iter().map(|c| c.clone().into_data().to_vec::<f32>().unwrap()).collect();
                let qkv0 = m.layers[0].qkv.weight.grad(&gr0).unwrap().into_data().to_vec::<f32>().unwrap();
                let r0 = m.layers[0].moe.router.weight.grad(&gr0).unwrap().into_data().to_vec::<f32>().unwrap();
                let e0 = m.layers[0].moe.routed[0].gate_up.weight.grad(&gr0).unwrap().into_data().to_vec::<f32>().unwrap();

                for &mode in &[1u8, 2, 3] {
                    crate::v4_moe_cuda::set_wave36a_mode(mode);
                    let (e, mk_t, p, g, ac, ai, ti) = mk();
                    let (om, cm) = m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    let lm = om.value.hl_logits.clone().powf_scalar(2.0).mean()
                        + om.policy_q.policy_logits.clone().powf_scalar(2.0).mean()
                        + om.policy_q.sibling_q.clone().powf_scalar(2.0).mean();
                    let grm = lm.backward();

                    let cntm: Vec<Vec<f32>> = cm.iter().map(|c| c.clone().into_data().to_vec::<f32>().unwrap()).collect();
                    assert_eq!(cntm[1][0], 0.0);
                    assert_eq!(cntm[1][7], 0.0);
                    let g_empty0 = m.layers[1].moe.routed[0].gate_up.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap();
                    let g_empty7 = m.layers[1].moe.routed[7].down.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap();
                    assert!(g_empty0.iter().all(|&v| v == 0.0), "W36A m={mode} empty expert 0 grad non-zero");
                    assert!(g_empty7.iter().all(|&v| v == 0.0), "W36A m={mode} empty expert 7 grad non-zero");

                    let same_rt = cnt0 == cntm;
                    let tol = if mode == 2 {
                        1e-5f32 // pack+cast is bit-identical!
                    } else if !amp {
                        1e-3f32
                    } else if same_rt {
                        4e-2f32
                    } else {
                        1.5e-1f32
                    };
                    let e_hl = max_diff(&hl0, &om.value.hl_logits.into_data().to_vec::<f32>().unwrap());
                    let e_pol = max_diff(&pol0, &om.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap());
                    assert!(
                        e_hl < tol && e_pol < tol,
                        "W36A m={mode} {label} amp={amp} N={n} rt={same_rt}: hl={e_hl:.2e} pol={e_pol:.2e}"
                    );
                    if !amp || same_rt {
                        let e_qkv = max_diff(&qkv0, &m.layers[0].qkv.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap());
                        let e_r0 = max_diff(&r0, &m.layers[0].moe.router.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap());
                        let e_e0 = max_diff(&e0, &m.layers[0].moe.routed[0].gate_up.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap());
                        assert!(
                            e_qkv < tol && e_r0 < tol && e_e0 < tol,
                            "W36A m={mode} grads {label} amp={amp} N={n}: qkv={e_qkv:.2e} r0={e_r0:.2e} e0={e_e0:.2e}"
                        );
                    }
                }

                // Pure Cuda<bf16, i32> + V4MoePreparedInfer parity
                if amp && (n == 16 || n == 64) {
                    let bf_m = model.valid().cast_to_bf16_inference(&device);
                    let prep_bf = bf_m.prepare_cuda_inference();
                    let mk_bf = || {
                        (
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(ent_v.clone(), [b, n, base_cfg.entity_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new(pair_v.clone(), [b, n, n]), &device),
                            Some(Tensor::<CudaBf16, 2>::from_data(TensorData::new(goal_v.clone(), [b, base_cfg.goal_dim]), (&device, DType::BF16))),
                            Tensor::<CudaBf16, 3>::from_data(TensorData::new(act_v.clone(), [b, a, base_cfg.action_dim]), (&device, DType::BF16)),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(actor_v.clone(), [b, a]), &device),
                            Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new(target_v.clone(), [b, a]), &device),
                        )
                    };
                    crate::v4_moe_cuda::set_wave36a_mode(0);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (ob0, _) = bf_m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    crate::v4_moe_cuda::set_wave36a_mode(3);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (ob7, cb7) = bf_m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (obp, cbp) = prep_bf.forward_with_counts(e, mk_t, p, g, ac, ai, ti);

                    let p0 = ob0.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let p7 = ob7.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let pp = obp.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    assert_eq!(p7, pp, "V4MoePreparedInfer must be bit-identical to pure BF16 W36A");
                    for (c1, c2) in cb7.iter().zip(cbp.iter()) {
                        assert_eq!(
                            c1.clone().into_data().to_vec::<f32>().unwrap(),
                            c2.clone().into_data().to_vec::<f32>().unwrap()
                        );
                    }
                    let e_bf = max_diff(&p0, &p7);
                    assert!(e_bf < 1e-1, "W36A pure-BF16 {label} N={n} err={e_bf:.2e}");
                }
            }

            // 5-step V4FusedAdamW convergence with AMP-BF16 + W36A mode=3
            if top_k == 2 {
                crate::v4_moe_cuda::set_wave36a_mode(3);
                let mut tr_m = model.clone().with_amp_bf16(true);
                let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
                let n_tr = 32usize;
                let ent_tr = Tensor::<AdC, 3>::from_data(TensorData::new(fill(&mut rng, b * n_tr * base_cfg.entity_dim, 0.8), [b, n_tr, base_cfg.entity_dim]), &device);
                let mask_tr = Tensor::<AdC, 2>::ones([b, n_tr], &device);
                let pair_tr = Tensor::<AdC, 3, Int>::from_data(TensorData::new((0..b * n_tr * n_tr).map(|k| (k % 2304) as i32).collect(), [b, n_tr, n_tr]), &device);
                let goal_tr = Tensor::<AdC, 2>::from_data(TensorData::new(fill(&mut rng, b * base_cfg.goal_dim, 0.5), [b, base_cfg.goal_dim]), &device);
                let act_tr = Tensor::<AdC, 3>::from_data(TensorData::new(fill(&mut rng, b * a * base_cfg.action_dim, 0.8), [b, a, base_cfg.action_dim]), &device);
                let actor_tr = Tensor::<AdC, 2, Int>::from_data(TensorData::new((0..b * a).map(|i| (i % n_tr) as i32).collect(), [b, a]), &device);
                let target_tr = Tensor::<AdC, 2, Int>::from_data(TensorData::new((0..b * a).map(|i| ((i * 3 + 1) % n_tr) as i32).collect(), [b, a]), &device);
                let mut losses = Vec::with_capacity(5);
                for _ in 0..5 {
                    let (o, lc) = tr_m.forward_with_counts(ent_tr.clone(), mask_tr.clone(), pair_tr.clone(), Some(goal_tr.clone()), act_tr.clone(), actor_tr.clone(), target_tr.clone());
                    let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let lv = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                    assert!(lv.is_finite());
                    losses.push(lv);
                    let g = l.backward();
                    tr_m = optim.step(3e-4, tr_m, g);
                    tr_m.apply_routing_bias_updates_device(&lc);
                }
                assert!(losses[4] < losses[0], "W36A MoE {label} 5-step loss did not decrease: {losses:?}");
            }
        }
        eprintln!("[Wave36A full V4MoeModel parity] ALL PASS (unequal out_bf16 + FP32/AMP-BF16/pure-BF16/PreparedInfer + empty experts + top_k=3 + 5-step AdamW)");
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "Wave 36A RTX 5070 Ti A/B benchmark (isolated pack+cast + MoE-FFN + V4MoeModel W36A_MODE={0,1,2,4,7} train + pure BF16 + prepared infer + VRAM)"]
    #[test]
    fn wave36a_cuda_v4_moe_ab_benchmark() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};
        use std::fmt::Write as _;
        use std::time::Instant;

        type AdC = Autodiff<Cuda<f32>>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave34bSwitchResetGuard;
        let device = CudaDevice::default();
        let bs = 512usize;
        let a = 16usize;

        let query_vram_mib = || -> u64 {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };

        let make_inputs_ad = |base_cfg: V4Config, bn: usize, seed: u64| {
            let mut rng = SplitMix64::new(seed);
            let ent: Vec<f32> = (0..bs * bn * base_cfg.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mask: Vec<f32> = (0..bs * bn).map(|i| if i % bn == bn - 1 { 0.0 } else { 1.0 }).collect();
            let pair: Vec<i32> = (0..bs * bn * bn).map(|k| (k % 2304) as i32).collect();
            let goal: Vec<f32> = (0..bs * base_cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
            let act: Vec<f32> = (0..bs * a * base_cfg.action_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let actor: Vec<i32> = (0..bs * a).map(|i| (i % (bn - 1)) as i32).collect();
            let target: Vec<i32> = (0..bs * a).map(|i| ((i * 3 + 1) % (bn - 1)) as i32).collect();
            (
                Tensor::<AdC, 3>::from_data(TensorData::new(ent, [bs, bn, base_cfg.entity_dim]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(mask, [bs, bn]), &device),
                Tensor::<AdC, 3, Int>::from_data(TensorData::new(pair, [bs, bn, bn]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(goal, [bs, base_cfg.goal_dim]), &device),
                Tensor::<AdC, 3>::from_data(TensorData::new(act, [bs, a, base_cfg.action_dim]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(actor, [bs, a]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(target, [bs, a]), &device),
            )
        };

        // Separate-process VRAM mode: W36A_VRAM_MODE=<train_m0|train_m7|infer_m0|infer_m7|infer_prep>:<static|smolgen>:<n>
        if let Ok(spec) = std::env::var("W36A_VRAM_MODE") {
            let parts: Vec<&str> = spec.split(':').collect();
            assert_eq!(parts.len(), 3);
            let mode_s = parts[0];
            let smolgen = parts[1] == "smolgen";
            let bn: usize = parts[2].parse().unwrap();
            let cfg = V4Config::tactical_192x3().with_smolgen(smolgen).with_moe(8, 2, 128, 128);
            let (w36_bits, use_prep) = match mode_s {
                "train_m0" | "infer_m0" => (0u8, false),
                "train_m1" | "infer_m1" => (1u8, false),
                "train_m2" | "infer_m2" => (2u8, false),
                "train_m3" | "infer_m3" => (3u8, false),
                "infer_prep" => (3u8, true),
                other => panic!("unknown W36A_VRAM_MODE `{other}`"),
            };
            crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
            crate::v4_moe_cuda::set_wave34b_switches(true, true);
            crate::v4_moe_cuda::set_wave35d_switches(true, true, true);
            crate::v4_moe_cuda::set_wave36a_mode(w36_bits);

            let v0 = query_vram_mib();
            let ms = if mode_s.starts_with("train") {
                let mut model = V4MoeModel::<AdC>::new(cfg, &device).unwrap().with_amp_bf16(true);
                let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
                let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) =
                    make_inputs_ad(cfg.base, bn, 36_960 + bn as u64);
                for _ in 0..3 {
                    let (o, lc) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    model = optim.step(1e-4, model, g);
                    model.apply_routing_bias_updates_device(&lc);
                }
                AdC::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 12usize;
                for _ in 0..iters {
                    let (o, _lc) = model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone());
                    let l = o.value.hl_logits.powf_scalar(2.0).mean() + o.policy_q.policy_logits.powf_scalar(2.0).mean() + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    model = optim.step(1e-4, model, g);
                }
                AdC::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            } else {
                let model = V4MoeModel::<CudaBf16>::new(cfg, &device).unwrap();
                let prep = use_prep.then(|| model.prepare_cuda_inference());
                let mut rng = SplitMix64::new(36_970 + bn as u64);
                let ent_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new((0..bs * bn * cfg.base.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect(), [bs, bn, cfg.base.entity_dim]), (&device, DType::BF16));
                let mask_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let pair_t = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new((0..bs * bn * bn).map(|k| (k % 2304) as i32).collect(), [bs, bn, bn]), &device);
                let goal_t = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]), (&device, DType::BF16));
                let act_t = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * a * cfg.base.action_dim], [bs, a, cfg.base.action_dim]), (&device, DType::BF16));
                let actor_t = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| (i % bn) as i32).collect(), [bs, a]), &device);
                let target_t = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| ((i * 3 + 1) % bn) as i32).collect(), [bs, a]), &device);
                for _ in 0..4 {
                    let (o, _) = if let Some(ref p) = prep {
                        p.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone())
                    } else {
                        model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone())
                    };
                    let _ = o.value.hl_logits.sum().into_data();
                }
                CudaBf16::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 20usize;
                for _ in 0..iters {
                    let (o, lc) = if let Some(ref p) = prep {
                        p.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone())
                    } else {
                        model.forward_with_counts(ent_t.clone(), mask_t.clone(), pair_t.clone(), Some(goal_t.clone()), act_t.clone(), actor_t.clone(), target_t.clone())
                    };
                    std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits, lc));
                }
                CudaBf16::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let v1 = query_vram_mib();
            eprintln!(
                "W36A_VRAM mode={mode_s} kind={} N={bn} ms={ms:.2} sps={:.0} vram_before={v0}MiB vram_after={v1}MiB delta={}MiB",
                parts[1],
                bs as f64 / (ms * 1e-3),
                v1.saturating_sub(v0),
            );
            return;
        }

        // 1. Isolated 3-layer Pack+Cast microbench (K=8, W_gu=[192,256] + W_dn=[128,192])
        {
            let mut rng = SplitMix64::new(36_400);
            let mk_w = |r: usize, c: usize, rng: &mut SplitMix64| -> Vec<Tensor<AdC, 2>> {
                (0..8)
                    .map(|_| {
                        Tensor::<AdC, 2>::from_data(
                            TensorData::new((0..r * c).map(|_| rng.next_f32() - 0.5).collect(), [r, c]),
                            &device,
                        )
                        .require_grad()
                    })
                    .collect()
            };
            let w_gu_s = mk_w(192, 256, &mut rng);
            let w_dn_s = mk_w(128, 192, &mut rng);
            let d_gu = Tensor::<AdC, 3>::from_data(
                TensorData::new(vec![0.1f32; 8 * 192 * 256], [8, 192, 256]),
                (&device, DType::BF16),
            );
            let d_dn = Tensor::<AdC, 3>::from_data(
                TensorData::new(vec![0.1f32; 8 * 128 * 192], [8, 128, 192]),
                (&device, DType::BF16),
            );
            let run_pack = |fused: bool| {
                crate::v4_moe_cuda::set_wave36a_mode(if fused { 2 } else { 0 });
                for _ in 0..3 {
                    let pgu = if fused {
                        crate::v4_moe_cuda::try_fused_pack_routed_weights_bf16(w_gu_s.clone()).unwrap()
                    } else {
                        Tensor::stack::<3>(w_gu_s.clone(), 0).cast(FloatDType::BF16)
                    };
                    let pdn = if fused {
                        crate::v4_moe_cuda::try_fused_pack_routed_weights_bf16(w_dn_s.clone()).unwrap()
                    } else {
                        Tensor::stack::<3>(w_dn_s.clone(), 0).cast(FloatDType::BF16)
                    };
                    let g = ((pgu * d_gu.clone()).sum() + (pdn * d_dn.clone()).sum()).backward();
                    std::hint::black_box(w_gu_s[0].grad(&g));
                }
            };
            for &fused in &[false, true] {
                for _ in 0..5 {
                    run_pack(fused);
                }
            }
            let mut ms_pair = [0.0f64; 2];
            for (ci, &fused) in [false, true].iter().enumerate() {
                AdC::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 30usize;
                for _ in 0..iters {
                    run_pack(fused);
                }
                AdC::sync(&device).expect("post");
                ms_pair[ci] = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            }
            eprintln!(
                "[W36A ISO PACK+CAST x3L K=8 fwd+bwd] stack+cast={:.3}ms fused={:.3}ms ({:.2}x)",
                ms_pair[0],
                ms_pair[1],
                ms_pair[0] / ms_pair[1]
            );
        }

        // 2. Interleaved full V4MoeModel A/B: W36A_MODE in {0=base, 1=qkv, 2=pack, 3=all(qkv+pack)}
        let tr_cfgs: &[(&str, u8)] = &[
            ("m0_base", 0),
            ("m1_qkv", 1),
            ("m2_pack", 2),
            ("m3_all", 3),
        ];
        let inf_cfgs: &[(&str, u8, bool)] = &[
            ("m0_base", 0, false),
            ("m1_qkv", 1, false),
            ("m2_pack", 2, false),
            ("m3_all", 3, false),
            ("prep", 3, true),
        ];

        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let cfg = V4Config::tactical_192x3().with_smolgen(smolgen).with_moe(8, 2, 128, 128);
            for &bn in &[16usize, 32, 64] {
                let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) =
                    make_inputs_ad(cfg.base, bn, 36_980 + bn as u64 + u64::from(smolgen) * 10);
                let mut models: Vec<V4MoeModel<AdC>> = tr_cfgs
                    .iter()
                    .map(|_| V4MoeModel::<AdC>::new(cfg, &device).unwrap().with_amp_bf16(true))
                    .collect();
                let mut optims: Vec<V4FusedAdamW<AdC>> = tr_cfgs
                    .iter()
                    .map(|_| V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default()))
                    .collect();
                let steps = if bn >= 64 { 8usize } else { 12usize };
                let mut per_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(steps); tr_cfgs.len()];

                let mut run_tr = |ci: usize, bits: u8, update_bias: bool| {
                    crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                    crate::v4_moe_cuda::set_wave34b_switches(true, true);
                    crate::v4_moe_cuda::set_wave35d_switches(true, true, true);
                    crate::v4_moe_cuda::set_wave36a_mode(bits);
                    let (o, lc) = models[ci].forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        actor_t.clone(),
                        target_t.clone(),
                    );
                    let l = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    let m = models[ci].clone();
                    models[ci] = optims[ci].step(1e-4, m, g);
                    if update_bias {
                        models[ci].apply_routing_bias_updates_device(&lc);
                    }
                };

                for (ci, &(_, bits)) in tr_cfgs.iter().enumerate() {
                    for _ in 0..2 {
                        run_tr(ci, bits, true);
                    }
                }
                for _ in 0..steps {
                    for (ci, &(_, bits)) in tr_cfgs.iter().enumerate() {
                        AdC::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_tr(ci, bits, false);
                        AdC::sync(&device).expect("post");
                        per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line = format!("[W36A MoE TRAIN+ADAMW {label:7} N={bn:2}]");
                let mut base_med = 1.0f64;
                for (ci, &(name, _)) in tr_cfgs.iter().enumerate() {
                    let mut v = per_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_med = med;
                    }
                    let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_med / med);
                }
                eprintln!("{line}");

                // Pure Cuda<bf16> + V4MoePreparedInfer interleaved A/B
                let bf_m = V4MoeModel::<CudaBf16>::new(cfg, &device).unwrap();
                crate::v4_moe_cuda::set_wave36a_mode(3);
                let prep_bf = bf_m.prepare_cuda_inference();
                let mut rng = SplitMix64::new(36_990 + bn as u64);
                let ent_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new((0..bs * bn * cfg.base.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect(), [bs, bn, cfg.base.entity_dim]), (&device, DType::BF16));
                let mask_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), (&device, DType::BF16));
                let pair_b = Tensor::<CudaBf16, 3, Int>::from_data(TensorData::new((0..bs * bn * bn).map(|k| (k % 2304) as i32).collect(), [bs, bn, bn]), &device);
                let goal_b = Tensor::<CudaBf16, 2>::from_data(TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]), (&device, DType::BF16));
                let act_b = Tensor::<CudaBf16, 3>::from_data(TensorData::new(vec![0.1f32; bs * a * cfg.base.action_dim], [bs, a, cfg.base.action_dim]), (&device, DType::BF16));
                let actor_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| (i % bn) as i32).collect(), [bs, a]), &device);
                let target_b = Tensor::<CudaBf16, 2, Int>::from_data(TensorData::new((0..bs * a).map(|i| ((i * 3 + 1) % bn) as i32).collect(), [bs, a]), &device);

                let mut inf_ms: Vec<Vec<f64>> = vec![Vec::with_capacity(14); inf_cfgs.len()];
                let run_inf = |bits: u8, use_prep: bool| {
                    crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                    crate::v4_moe_cuda::set_wave34b_switches(true, true);
                    crate::v4_moe_cuda::set_wave35d_switches(true, true, true);
                    crate::v4_moe_cuda::set_wave36a_mode(bits);
                    let (o, lc) = if use_prep {
                        prep_bf.forward_with_counts(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), actor_b.clone(), target_b.clone())
                    } else {
                        bf_m.forward_with_counts(ent_b.clone(), mask_b.clone(), pair_b.clone(), Some(goal_b.clone()), act_b.clone(), actor_b.clone(), target_b.clone())
                    };
                    std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits, lc));
                };
                for &(_, bits, use_prep) in inf_cfgs {
                    for _ in 0..3 {
                        run_inf(bits, use_prep);
                    }
                }
                for _ in 0..14 {
                    for (ci, &(_, bits, use_prep)) in inf_cfgs.iter().enumerate() {
                        CudaBf16::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_inf(bits, use_prep);
                        CudaBf16::sync(&device).expect("post");
                        inf_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line_i = format!("[W36A MoE PURE-BF16   {label:7} N={bn:2}]");
                let mut base_imed = 1.0f64;
                for (ci, &(name, _, _)) in inf_cfgs.iter().enumerate() {
                    let mut v = inf_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_imed = med;
                    }
                    let _ = write!(line_i, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_imed / med);
                }
                eprintln!("{line_i}");
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn wave38b_cuda_v4_moe_parity() {
        use crate::v4_moe_cuda::{
            W38B_DEFAULT_MASK, W38B_POLICY_MASK, W38B_ROW0_SMOLGEN_MASK, set_wave38b_mask,
        };
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::module::AutodiffModule;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};

        type AdC = Autodiff<Cuda<f32>>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave34bSwitchResetGuard;
        let device = CudaDevice::default();

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| {
                    assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                    (x - y).abs()
                })
                .fold(0.0f32, f32::max)
        };

        let fill = |rng: &mut SplitMix64, len: usize, sc: f32| -> Vec<f32> {
            (0..len)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * sc)
                .collect()
        };

        // 1. Upfront [B, A] shape assertions for actor_idx / target_idx in forward_policy_q
        {
            let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
            let m = V4MoeModel::<AdC>::new(cfg, &device).unwrap();
            let tok = Tensor::<AdC, 3>::zeros([2, 8, cfg.base.d_model], &device);
            let mask = Tensor::<AdC, 2>::ones([2, 8], &device);
            let act = Tensor::<AdC, 3>::zeros([2, 4, cfg.base.action_dim], &device);
            let bad_idx = Tensor::<AdC, 2, Int>::zeros([2, 3], &device);
            let ok_idx = Tensor::<AdC, 2, Int>::zeros([2, 4], &device);
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = m.forward_policy_q(&tok, &mask, act.clone(), bad_idx.clone(), ok_idx.clone());
                }))
                .is_err(),
                "actor_idx shape mismatch must panic"
            );
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = m.forward_policy_q(&tok, &mask, act, ok_idx, bad_idx);
                }))
                .is_err(),
                "target_idx shape mismatch must panic"
            );
        }

        // 2. Full V4MoeModel parity across static & Smolgen, FP32 / AMP-BF16 / pure-BF16 /
        //    V4MoePreparedInfer, negative/OOB/duplicate indices, A>64 & N>64 fallbacks,
        //    exact MoE router counts with masked tokens, and 5-step V4FusedAdamW.
        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let base_cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
            let cfg = base_cfg.with_moe(8, 2, 128, 128);
            let mut model = V4MoeModel::<AdC>::new(cfg, &device).expect("init V4MoeModel");

            let mut rng = SplitMix64::new(38_100 + u64::from(smolgen) * 11);
            let pt_len = base_cfg.n_layers * base_cfg.n_heads * base_cfg.pair_buckets;
            model.pair_table = Param::initialized(
                model.pair_table.id,
                Tensor::<AdC, 3>::from_data(
                    TensorData::new(
                        fill(&mut rng, pt_len, 0.2),
                        [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                    ),
                    &device,
                )
                .require_grad(),
            );
            if let Some(ref ptd) = model.pair_table_dyn {
                model.pair_table_dyn = Some(Param::initialized(
                    ptd.id,
                    Tensor::<AdC, 3>::from_data(
                        TensorData::new(
                            fill(&mut rng, pt_len, 0.15),
                            [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                        ),
                        &device,
                    )
                    .require_grad(),
                ));
            }
            if let Some(ref mut fp) = model.film_proj {
                let fd = base_cfg.film_out_dim();
                fp.weight = Param::initialized(
                    fp.weight.id,
                    Tensor::<AdC, 2>::from_data(
                        TensorData::new(
                            fill(&mut rng, base_cfg.goal_dim * fd, 0.05),
                            [base_cfg.goal_dim, fd],
                        ),
                        &device,
                    )
                    .require_grad(),
                );
            }
            for (li, layer) in model.layers.iter_mut().enumerate() {
                if let Some(ref mut sg) = layer.smolgen_proj {
                    let sg_out = 2 * base_cfg.n_heads;
                    sg.weight = Param::initialized(
                        sg.weight.id,
                        Tensor::<AdC, 2>::from_data(
                            TensorData::new(
                                fill(&mut rng, base_cfg.d_model * sg_out, 0.08),
                                [base_cfg.d_model, sg_out],
                            ),
                            &device,
                        )
                        .require_grad(),
                    );
                }
                for (ei, b) in layer.moe.routing_bias_mut().iter_mut().enumerate() {
                    *b = ((li as f32) * 0.02 - 0.03) + ((ei as f32) - 3.5) * 0.025;
                }
            }

            let b = 3usize;
            // Exercises: N=1/A=1, standard N=16/32/64, A>64 fallback (A=70), N>64 fallback (N=70).
            let cases: &[(bool, usize, usize)] = &[
                (false, 16, 16),
                (false, 16, 70),
                (false, 64, 16),
                (true, 1, 1),
                (true, 16, 16),
                (true, 16, 70),
                (true, 32, 16),
                (true, 64, 32),
                (true, 70, 16),
            ];

            for &(amp, n, a) in cases {
                let m = model.clone().with_amp_bf16(amp);
                let mut irng =
                    SplitMix64::new(38_200 + (n * 131 + a * 17) as u64 + u64::from(smolgen) * 7);
                let ent_v = fill(&mut irng, b * n * base_cfg.entity_dim, 0.8);
                let mut mask_v = vec![1.0f32; b * n];
                if n >= 4 {
                    mask_v[n - 1] = 0.0;
                    mask_v[2 * n - 1] = 0.0;
                    mask_v[2 * n - 2] = 0.0;
                }
                let valid_tokens: f32 = mask_v.iter().filter(|&&v| v > 0.0).count() as f32;
                let pair_v: Vec<i32> = (0..b * n * n).map(|k| (k % 2304) as i32).collect();
                let goal_v = fill(&mut irng, b * base_cfg.goal_dim, 0.5);
                let act_v = fill(&mut irng, b * a * base_cfg.action_dim, 0.8);
                // Mix valid, negative (-1/-2), OOB (n, n+5), and intentional duplicates (0, 0, 1, 1).
                let actor_v: Vec<i32> = (0..b * a)
                    .map(|k| match k % 9 {
                        0 => -1,
                        1 => n as i32,
                        2 | 3 => 0,
                        4 | 5 => (1 % n) as i32,
                        _ => (k % n) as i32,
                    })
                    .collect();
                let target_v: Vec<i32> = (0..b * a)
                    .map(|k| match k % 8 {
                        0 => -2,
                        1 => (n + 5) as i32,
                        2 | 3 => (2 % n) as i32,
                        _ => ((k * 3 + 1) % n) as i32,
                    })
                    .collect();

                let mk = || {
                    (
                        Tensor::<AdC, 3>::from_data(
                            TensorData::new(ent_v.clone(), [b, n, base_cfg.entity_dim]),
                            &device,
                        ),
                        Tensor::<AdC, 2>::from_data(TensorData::new(mask_v.clone(), [b, n]), &device),
                        Tensor::<AdC, 3, Int>::from_data(
                            TensorData::new(pair_v.clone(), [b, n, n]),
                            &device,
                        ),
                        Some(Tensor::<AdC, 2>::from_data(
                            TensorData::new(goal_v.clone(), [b, base_cfg.goal_dim]),
                            &device,
                        )),
                        Tensor::<AdC, 3>::from_data(
                            TensorData::new(act_v.clone(), [b, a, base_cfg.action_dim]),
                            &device,
                        ),
                        Tensor::<AdC, 2, Int>::from_data(
                            TensorData::new(actor_v.clone(), [b, a]),
                            &device,
                        ),
                        Tensor::<AdC, 2, Int>::from_data(
                            TensorData::new(target_v.clone(), [b, a]),
                            &device,
                        ),
                    )
                };

                crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
                crate::v4_moe_cuda::set_wave34b_switches(true, true);
                crate::v4_moe_cuda::set_wave35d_switches(true, true, true);
                crate::v4_moe_cuda::set_wave36a_mode(crate::v4_moe_cuda::W36A_DEFAULT_MODE);
                crate::v4_policy_cuda::set_wave35c_mode(3);
                crate::v4_policy_cuda::set_wave35c_smolgen_blend(true);
                crate::v4_policy_cuda::set_wave35c_policy_parts(true, true);

                // Baseline (Wave 38B disabled)
                set_wave38b_mask(0);
                let (e, mk_t, p, g, ac, ai, ti) = mk();
                let (o0, c0) = m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                let l0 = o0.value.hl_logits.clone().powf_scalar(2.0).mean()
                    + o0.policy_q.policy_logits.clone().powf_scalar(2.0).mean()
                    + o0.policy_q.sibling_q.clone().powf_scalar(2.0).mean();
                let gr0 = l0.backward();
                let hl0 = o0.value.hl_logits.into_data().to_vec::<f32>().unwrap();
                let pol0 = o0.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap();
                let sq0 = o0.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap();
                let cnt0: Vec<Vec<f32>> = c0
                    .iter()
                    .map(|c| c.clone().into_data().to_vec::<f32>().unwrap())
                    .collect();
                for cnt in &cnt0 {
                    let sum: f32 = cnt.iter().sum();
                    assert_eq!(sum, valid_tokens * 2.0, "masked tokens must not route");
                }
                let g_enc0 = m.enc_linear.weight.grad(&gr0).unwrap().into_data().to_vec::<f32>().unwrap();
                let g_val0 = m.val_fc1.weight.grad(&gr0).unwrap().into_data().to_vec::<f32>().unwrap();
                let g_act0 = m.actor_proj.weight.grad(&gr0).unwrap().into_data().to_vec::<f32>().unwrap();
                let g_tgt0 = m.target_proj.weight.grad(&gr0).unwrap().into_data().to_vec::<f32>().unwrap();
                let g_pk0 = m.pol_k.weight.grad(&gr0).unwrap().into_data().to_vec::<f32>().unwrap();
                let g_pv0 = m.pol_v.weight.grad(&gr0).unwrap().into_data().to_vec::<f32>().unwrap();
                let g_r0 = m.layers[0].moe.router.weight.grad(&gr0).unwrap().into_data().to_vec::<f32>().unwrap();
                let g_sg0 = smolgen.then(|| {
                    m.layers[0]
                        .smolgen_proj
                        .as_ref()
                        .unwrap()
                        .weight
                        .grad(&gr0)
                        .unwrap()
                        .into_data()
                        .to_vec::<f32>()
                        .unwrap()
                });
                let g_pt20 = smolgen.then(|| {
                    m.pair_table_dyn
                        .as_ref()
                        .unwrap()
                        .grad(&gr0)
                        .unwrap()
                        .into_data()
                        .to_vec::<f32>()
                        .unwrap()
                });

                for &mask_bits in &[W38B_ROW0_SMOLGEN_MASK, W38B_POLICY_MASK, W38B_DEFAULT_MASK] {
                    set_wave38b_mask(mask_bits);
                    let (e, mk_t, p, g, ac, ai, ti) = mk();
                    let (om, cm) = m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    assert_eq!(om.value.hl_logits.dtype(), DType::F32);
                    assert_eq!(om.policy_q.policy_logits.dtype(), DType::F32);
                    assert_eq!(om.policy_q.sibling_q.dtype(), DType::F32);
                    let lm = om.value.hl_logits.clone().powf_scalar(2.0).mean()
                        + om.policy_q.policy_logits.clone().powf_scalar(2.0).mean()
                        + om.policy_q.sibling_q.clone().powf_scalar(2.0).mean();
                    let grm = lm.backward();

                    let cntm: Vec<Vec<f32>> = cm
                        .iter()
                        .map(|c| c.clone().into_data().to_vec::<f32>().unwrap())
                        .collect();
                    for cnt in &cntm {
                        let sum: f32 = cnt.iter().sum();
                        assert_eq!(sum, valid_tokens * 2.0, "W38B masked token count mismatch");
                    }
                    let same_rt = cnt0 == cntm;
                    if !amp {
                        assert!(
                            same_rt,
                            "W38B FP32 must keep exact routing counts ({label} N={n} A={a} m={mask_bits})"
                        );
                    }
                    let tol_out = if !amp {
                        5e-4f32
                    } else if same_rt {
                        4e-2f32
                    } else {
                        1.5e-1f32
                    };
                    let tol_gr = if !amp { 5e-4f32 } else { 5e-2f32 };

                    let e_out = max_diff(&hl0, &om.value.hl_logits.into_data().to_vec::<f32>().unwrap())
                        .max(max_diff(&pol0, &om.policy_q.policy_logits.into_data().to_vec::<f32>().unwrap()))
                        .max(max_diff(&sq0, &om.policy_q.sibling_q.into_data().to_vec::<f32>().unwrap()));
                    assert!(
                        e_out < tol_out,
                        "W38B {label} amp={amp} N={n} A={a} m={mask_bits} rt={same_rt}: out={e_out:.2e}"
                    );
                    if !amp || same_rt {
                        let mut e_gr = max_diff(
                            &g_enc0,
                            &m.enc_linear.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap(),
                        )
                        .max(max_diff(
                            &g_val0,
                            &m.val_fc1.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap(),
                        ))
                        .max(max_diff(
                            &g_act0,
                            &m.actor_proj.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap(),
                        ))
                        .max(max_diff(
                            &g_tgt0,
                            &m.target_proj.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap(),
                        ))
                        .max(max_diff(
                            &g_pk0,
                            &m.pol_k.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap(),
                        ))
                        .max(max_diff(
                            &g_pv0,
                            &m.pol_v.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap(),
                        ))
                        .max(max_diff(
                            &g_r0,
                            &m.layers[0].moe.router.weight.grad(&grm).unwrap().into_data().to_vec::<f32>().unwrap(),
                        ));
                        if let Some(ref ref_sg) = g_sg0 {
                            e_gr = e_gr.max(max_diff(
                                ref_sg,
                                &m.layers[0]
                                    .smolgen_proj
                                    .as_ref()
                                    .unwrap()
                                    .weight
                                    .grad(&grm)
                                    .unwrap()
                                    .into_data()
                                    .to_vec::<f32>()
                                    .unwrap(),
                            ));
                        }
                        if let Some(ref ref_pt2) = g_pt20 {
                            e_gr = e_gr.max(max_diff(
                                ref_pt2,
                                &m.pair_table_dyn
                                    .as_ref()
                                    .unwrap()
                                    .grad(&grm)
                                    .unwrap()
                                    .into_data()
                                    .to_vec::<f32>()
                                    .unwrap(),
                            ));
                        }
                        assert!(
                            e_gr < tol_gr,
                            "W38B grads {label} amp={amp} N={n} A={a} m={mask_bits}: gr={e_gr:.2e}"
                        );
                    }
                }

                // Pure Cuda<bf16, i32> + V4MoePreparedInfer parity
                if amp && ((n == 16 && (a == 16 || a == 70)) || (n == 64 && a == 32)) {
                    let bf_m = model.valid().cast_to_bf16_inference(&device);
                    let prep_bf = bf_m.prepare_cuda_inference();
                    let mk_bf = || {
                        (
                            Tensor::<CudaBf16, 3>::from_data(
                                TensorData::new(ent_v.clone(), [b, n, base_cfg.entity_dim]),
                                (&device, DType::BF16),
                            ),
                            Tensor::<CudaBf16, 2>::from_data(
                                TensorData::new(mask_v.clone(), [b, n]),
                                (&device, DType::BF16),
                            ),
                            Tensor::<CudaBf16, 3, Int>::from_data(
                                TensorData::new(pair_v.clone(), [b, n, n]),
                                &device,
                            ),
                            Some(Tensor::<CudaBf16, 2>::from_data(
                                TensorData::new(goal_v.clone(), [b, base_cfg.goal_dim]),
                                (&device, DType::BF16),
                            )),
                            Tensor::<CudaBf16, 3>::from_data(
                                TensorData::new(act_v.clone(), [b, a, base_cfg.action_dim]),
                                (&device, DType::BF16),
                            ),
                            Tensor::<CudaBf16, 2, Int>::from_data(
                                TensorData::new(actor_v.clone(), [b, a]),
                                &device,
                            ),
                            Tensor::<CudaBf16, 2, Int>::from_data(
                                TensorData::new(target_v.clone(), [b, a]),
                                &device,
                            ),
                        )
                    };
                    set_wave38b_mask(0);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (ob0, _) = bf_m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);

                    set_wave38b_mask(W38B_DEFAULT_MASK);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (ob3, cb3) = bf_m.forward_with_counts(e, mk_t, p, g, ac, ai, ti);
                    let (e, mk_t, p, g, ac, ai, ti) = mk_bf();
                    let (obp, cbp) = prep_bf.forward_with_counts(e, mk_t, p, g, ac, ai, ti);

                    assert_eq!(ob3.policy_q.policy_logits.dtype(), DType::BF16);
                    let hl_b0 = ob0.value.hl_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let hl_b3 = ob3.value.hl_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let hl_bp = obp.value.hl_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let pol_b0 = ob0.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let pol_b3 = ob3.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let pol_bp = obp.policy_q.policy_logits.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let sq_b0 = ob0.policy_q.sibling_q.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let sq_b3 = ob3.policy_q.sibling_q.into_data().convert::<f32>().to_vec::<f32>().unwrap();
                    let sq_bp = obp.policy_q.sibling_q.into_data().convert::<f32>().to_vec::<f32>().unwrap();

                    assert_eq!(hl_b3, hl_bp, "PreparedInfer hl_logits must be bit-identical");
                    assert_eq!(pol_b3, pol_bp, "PreparedInfer policy_logits must be bit-identical");
                    assert_eq!(sq_b3, sq_bp, "PreparedInfer sibling_q must be bit-identical");
                    for (c1, c2) in cb3.iter().zip(cbp.iter()) {
                        assert_eq!(
                            c1.clone().into_data().to_vec::<f32>().unwrap(),
                            c2.clone().into_data().to_vec::<f32>().unwrap()
                        );
                    }
                    let e_bf = max_diff(&hl_b0, &hl_b3)
                        .max(max_diff(&pol_b0, &pol_b3))
                        .max(max_diff(&sq_b0, &sq_b3));
                    assert!(e_bf < 5e-2, "W38B pure-BF16 {label} N={n} A={a}: err={e_bf:.2e}");
                }
            }

            // 5-step V4FusedAdamW convergence with AMP-BF16 + W38B enabled
            set_wave38b_mask(W38B_DEFAULT_MASK);
            let mut tr_m = model.clone().with_amp_bf16(true);
            let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
            let n_tr = 32usize;
            let a_tr = 16usize;
            let ent_tr = Tensor::<AdC, 3>::from_data(
                TensorData::new(fill(&mut rng, b * n_tr * base_cfg.entity_dim, 0.8), [b, n_tr, base_cfg.entity_dim]),
                &device,
            );
            let mask_tr = Tensor::<AdC, 2>::ones([b, n_tr], &device);
            let pair_tr = Tensor::<AdC, 3, Int>::from_data(
                TensorData::new((0..b * n_tr * n_tr).map(|k| (k % 2304) as i32).collect(), [b, n_tr, n_tr]),
                &device,
            );
            let goal_tr = Tensor::<AdC, 2>::from_data(
                TensorData::new(fill(&mut rng, b * base_cfg.goal_dim, 0.5), [b, base_cfg.goal_dim]),
                &device,
            );
            let act_tr = Tensor::<AdC, 3>::from_data(
                TensorData::new(fill(&mut rng, b * a_tr * base_cfg.action_dim, 0.8), [b, a_tr, base_cfg.action_dim]),
                &device,
            );
            let actor_tr = Tensor::<AdC, 2, Int>::from_data(
                TensorData::new((0..b * a_tr).map(|i| if i % 7 == 0 { -1 } else { (i % n_tr) as i32 }).collect(), [b, a_tr]),
                &device,
            );
            let target_tr = Tensor::<AdC, 2, Int>::from_data(
                TensorData::new((0..b * a_tr).map(|i| if i % 9 == 0 { n_tr as i32 } else { ((i * 3 + 1) % n_tr) as i32 }).collect(), [b, a_tr]),
                &device,
            );
            let mut losses = Vec::with_capacity(5);
            for _ in 0..5 {
                let (o, lc) = tr_m.forward_with_counts(
                    ent_tr.clone(),
                    mask_tr.clone(),
                    pair_tr.clone(),
                    Some(goal_tr.clone()),
                    act_tr.clone(),
                    actor_tr.clone(),
                    target_tr.clone(),
                );
                let l = o.value.hl_logits.powf_scalar(2.0).mean()
                    + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let lv = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                assert!(lv.is_finite());
                losses.push(lv);
                let g = l.backward();
                tr_m = optim.step(3e-4, tr_m, g);
                tr_m.apply_routing_bias_updates_device(&lc);
            }
            assert!(
                losses[4] < losses[0],
                "W38B MoE {label} 5-step loss did not decrease: {losses:?}"
            );
        }
        eprintln!(
            "[Wave38B full V4MoeModel parity] ALL PASS (FP32/AMP-BF16/pure-BF16/PreparedInfer + neg/OOB/dup idx + A>64/N>64 + exact mask counts + 5-step AdamW)"
        );
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "Wave 38B RTX 5070 Ti synced interleaved A/B benchmark (baseline vs row0+smolgen vs policy vs all, train + pure BF16 + V4MoePreparedInfer + VRAM)"]
    #[test]
    fn wave38b_cuda_v4_moe_ab_benchmark() {
        use crate::v4_moe_cuda::{
            W38B_DEFAULT_MASK, W38B_POLICY_MASK, W38B_ROW0_SMOLGEN_MASK, set_wave38b_mask,
        };
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_core::tensor::bf16;
        use burn_cuda::{Cuda, CudaDevice};
        use std::fmt::Write as _;
        use std::time::Instant;

        type AdC = Autodiff<Cuda<f32>>;
        type CudaBf16 = Cuda<bf16, i32>;
        let _guard = Wave34bSwitchResetGuard;
        let device = CudaDevice::default();
        let bs = 512usize;
        let a = 16usize;

        let query_vram_mib = || -> u64 {
            std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse::<u64>().ok())
                .unwrap_or(0)
        };

        let make_inputs_ad = |base_cfg: V4Config, bn: usize, seed: u64| {
            let mut rng = SplitMix64::new(seed);
            let ent: Vec<f32> = (0..bs * bn * base_cfg.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mask: Vec<f32> = (0..bs * bn)
                .map(|i| if i % bn == bn - 1 { 0.0 } else { 1.0 })
                .collect();
            let pair: Vec<i32> = (0..bs * bn * bn).map(|k| (k % 2304) as i32).collect();
            let goal: Vec<f32> = (0..bs * base_cfg.goal_dim)
                .map(|_| rng.next_f32() - 0.5)
                .collect();
            let act: Vec<f32> = (0..bs * a * base_cfg.action_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let actor: Vec<i32> = (0..bs * a).map(|i| (i % (bn - 1)) as i32).collect();
            let target: Vec<i32> = (0..bs * a).map(|i| ((i * 3 + 1) % (bn - 1)) as i32).collect();
            (
                Tensor::<AdC, 3>::from_data(TensorData::new(ent, [bs, bn, base_cfg.entity_dim]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(mask, [bs, bn]), &device),
                Tensor::<AdC, 3, Int>::from_data(TensorData::new(pair, [bs, bn, bn]), &device),
                Tensor::<AdC, 2>::from_data(TensorData::new(goal, [bs, base_cfg.goal_dim]), &device),
                Tensor::<AdC, 3>::from_data(TensorData::new(act, [bs, a, base_cfg.action_dim]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(actor, [bs, a]), &device),
                Tensor::<AdC, 2, Int>::from_data(TensorData::new(target, [bs, a]), &device),
            )
        };

        let reset_all_prev_waves = || {
            crate::v4_cuda_kernels::set_all_kernel_switches(true, true, true, true);
            crate::v4_moe_cuda::set_wave34b_switches(true, true);
            crate::v4_moe_cuda::set_wave35d_switches(true, true, true);
            crate::v4_moe_cuda::set_wave36a_mode(crate::v4_moe_cuda::W36A_DEFAULT_MODE);
            crate::v4_policy_cuda::set_wave35c_mode(3);
            crate::v4_policy_cuda::set_wave35c_smolgen_blend(true);
            crate::v4_policy_cuda::set_wave35c_policy_parts(true, true);
        };

        // Separate-process VRAM mode:
        // W38B_VRAM_MODE=<train_base|train_all|infer_base|infer_all|prep_base|prep_all>:<static|smolgen>:<n>
        if let Ok(spec) = std::env::var("W38B_VRAM_MODE") {
            let parts: Vec<&str> = spec.split(':').collect();
            assert_eq!(parts.len(), 3);
            let mode_s = parts[0];
            let smolgen = parts[1] == "smolgen";
            let bn: usize = parts[2].parse().unwrap();
            let cfg = V4Config::tactical_192x3()
                .with_smolgen(smolgen)
                .with_moe(8, 2, 128, 128);
            let (w38_mask, use_prep) = match mode_s {
                "train_base" | "infer_base" => (0u8, false),
                "train_all" | "infer_all" => (W38B_DEFAULT_MASK, false),
                "prep_base" => (0u8, true),
                "prep_all" => (W38B_DEFAULT_MASK, true),
                other => panic!("unknown W38B_VRAM_MODE `{other}`"),
            };
            reset_all_prev_waves();
            set_wave38b_mask(w38_mask);

            let v0 = query_vram_mib();
            let ms = if mode_s.starts_with("train") {
                let mut model = V4MoeModel::<AdC>::new(cfg, &device)
                    .unwrap()
                    .with_amp_bf16(true);
                let mut optim = V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default());
                let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) =
                    make_inputs_ad(cfg.base, bn, 38_960 + bn as u64);
                for _ in 0..3 {
                    let (o, lc) = model.forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        actor_t.clone(),
                        target_t.clone(),
                    );
                    let l = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    model = optim.step(1e-4, model, g);
                    model.apply_routing_bias_updates_device(&lc);
                }
                AdC::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 12usize;
                for _ in 0..iters {
                    let (o, _lc) = model.forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        actor_t.clone(),
                        target_t.clone(),
                    );
                    let l = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    model = optim.step(1e-4, model, g);
                }
                AdC::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            } else {
                let model = V4MoeModel::<CudaBf16>::new(cfg, &device).unwrap();
                let prep = use_prep.then(|| model.prepare_cuda_inference());
                let mut rng = SplitMix64::new(38_970 + bn as u64);
                let ent_t = Tensor::<CudaBf16, 3>::from_data(
                    TensorData::new(
                        (0..bs * bn * cfg.base.entity_dim)
                            .map(|_| rng.next_f32() * 2.0 - 1.0)
                            .collect(),
                        [bs, bn, cfg.base.entity_dim],
                    ),
                    (&device, DType::BF16),
                );
                let mask_t = Tensor::<CudaBf16, 2>::from_data(
                    TensorData::new(vec![1.0f32; bs * bn], [bs, bn]),
                    (&device, DType::BF16),
                );
                let pair_t = Tensor::<CudaBf16, 3, Int>::from_data(
                    TensorData::new((0..bs * bn * bn).map(|k| (k % 2304) as i32).collect(), [bs, bn, bn]),
                    &device,
                );
                let goal_t = Tensor::<CudaBf16, 2>::from_data(
                    TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]),
                    (&device, DType::BF16),
                );
                let act_t = Tensor::<CudaBf16, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * a * cfg.base.action_dim], [bs, a, cfg.base.action_dim]),
                    (&device, DType::BF16),
                );
                let actor_t = Tensor::<CudaBf16, 2, Int>::from_data(
                    TensorData::new((0..bs * a).map(|i| (i % bn) as i32).collect(), [bs, a]),
                    &device,
                );
                let target_t = Tensor::<CudaBf16, 2, Int>::from_data(
                    TensorData::new((0..bs * a).map(|i| ((i * 3 + 1) % bn) as i32).collect(), [bs, a]),
                    &device,
                );
                for _ in 0..4 {
                    let (o, _) = if let Some(ref p) = prep {
                        p.forward_with_counts(
                            ent_t.clone(),
                            mask_t.clone(),
                            pair_t.clone(),
                            Some(goal_t.clone()),
                            act_t.clone(),
                            actor_t.clone(),
                            target_t.clone(),
                        )
                    } else {
                        model.forward_with_counts(
                            ent_t.clone(),
                            mask_t.clone(),
                            pair_t.clone(),
                            Some(goal_t.clone()),
                            act_t.clone(),
                            actor_t.clone(),
                            target_t.clone(),
                        )
                    };
                    let _ = o.value.hl_logits.sum().into_data();
                }
                CudaBf16::sync(&device).expect("pre");
                let t0 = Instant::now();
                let iters = 20usize;
                for _ in 0..iters {
                    let (o, lc) = if let Some(ref p) = prep {
                        p.forward_with_counts(
                            ent_t.clone(),
                            mask_t.clone(),
                            pair_t.clone(),
                            Some(goal_t.clone()),
                            act_t.clone(),
                            actor_t.clone(),
                            target_t.clone(),
                        )
                    } else {
                        model.forward_with_counts(
                            ent_t.clone(),
                            mask_t.clone(),
                            pair_t.clone(),
                            Some(goal_t.clone()),
                            act_t.clone(),
                            actor_t.clone(),
                            target_t.clone(),
                        )
                    };
                    std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits, lc));
                }
                CudaBf16::sync(&device).expect("post");
                t0.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            let v1 = query_vram_mib();
            eprintln!(
                "W38B_VRAM mode={mode_s} kind={} N={bn} ms={ms:.2} sps={:.0} vram_before={v0}MiB vram_after={v1}MiB delta={}MiB",
                parts[1],
                bs as f64 / (ms * 1e-3),
                v1.saturating_sub(v0),
            );
            return;
        }

        let cfgs: &[(&str, u8)] = &[
            ("base", 0),
            ("r0_sg", W38B_ROW0_SMOLGEN_MASK),
            ("pol", W38B_POLICY_MASK),
            ("all", W38B_DEFAULT_MASK),
        ];

        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let cfg = V4Config::tactical_192x3()
                .with_smolgen(smolgen)
                .with_moe(8, 2, 128, 128);
            for &bn in &[16usize, 32, 64] {
                let (ent_t, mask_t, pair_t, goal_t, act_t, actor_t, target_t) =
                    make_inputs_ad(cfg.base, bn, 38_980 + bn as u64 + u64::from(smolgen) * 10);
                let mut models: Vec<V4MoeModel<AdC>> = cfgs
                    .iter()
                    .map(|_| {
                        V4MoeModel::<AdC>::new(cfg, &device)
                            .unwrap()
                            .with_amp_bf16(true)
                    })
                    .collect();
                let mut optims: Vec<V4FusedAdamW<AdC>> = cfgs
                    .iter()
                    .map(|_| V4FusedAdamW::<AdC>::new(V4FusedAdamWConfig::default()))
                    .collect();
                let steps = if bn >= 64 { 8usize } else { 12usize };
                let mut per_ms: Vec<Vec<f64>> =
                    (0..cfgs.len()).map(|_| Vec::with_capacity(steps)).collect();

                let mut run_tr = |ci: usize, bits: u8, update_bias: bool| {
                    reset_all_prev_waves();
                    set_wave38b_mask(bits);
                    let (o, lc) = models[ci].forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        actor_t.clone(),
                        target_t.clone(),
                    );
                    let l = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let g = l.backward();
                    let m = models[ci].clone();
                    models[ci] = optims[ci].step(1e-4, m, g);
                    if update_bias {
                        models[ci].apply_routing_bias_updates_device(&lc);
                    }
                };

                for (ci, &(_, bits)) in cfgs.iter().enumerate() {
                    for _ in 0..2 {
                        run_tr(ci, bits, true);
                    }
                }
                for _ in 0..steps {
                    for (ci, &(_, bits)) in cfgs.iter().enumerate() {
                        AdC::sync(&device).expect("pre");
                        let t0 = Instant::now();
                        run_tr(ci, bits, false);
                        AdC::sync(&device).expect("post");
                        per_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                let mut line = format!("[W38B MoE TRAIN+ADAMW {label:7} N={bn:2}]");
                let mut base_med = 1.0f64;
                for (ci, &(name, _)) in cfgs.iter().enumerate() {
                    let mut v = per_ms[ci].clone();
                    v.sort_by(|a, b| a.total_cmp(b));
                    let med = v[v.len() / 2];
                    if ci == 0 {
                        base_med = med;
                    }
                    let _ = write!(line, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_med / med);
                }
                eprintln!("{line}");

                // Pure Cuda<bf16> & V4MoePreparedInfer interleaved A/B
                let bf_m = V4MoeModel::<CudaBf16>::new(cfg, &device).unwrap();
                reset_all_prev_waves();
                set_wave38b_mask(W38B_DEFAULT_MASK);
                let prep_bf = bf_m.prepare_cuda_inference();
                let mut rng = SplitMix64::new(38_990 + bn as u64);
                let ent_b = Tensor::<CudaBf16, 3>::from_data(
                    TensorData::new(
                        (0..bs * bn * cfg.base.entity_dim)
                            .map(|_| rng.next_f32() * 2.0 - 1.0)
                            .collect(),
                        [bs, bn, cfg.base.entity_dim],
                    ),
                    (&device, DType::BF16),
                );
                let mask_b = Tensor::<CudaBf16, 2>::from_data(
                    TensorData::new(vec![1.0f32; bs * bn], [bs, bn]),
                    (&device, DType::BF16),
                );
                let pair_b = Tensor::<CudaBf16, 3, Int>::from_data(
                    TensorData::new((0..bs * bn * bn).map(|k| (k % 2304) as i32).collect(), [bs, bn, bn]),
                    &device,
                );
                let goal_b = Tensor::<CudaBf16, 2>::from_data(
                    TensorData::new(vec![0.25f32; bs * cfg.base.goal_dim], [bs, cfg.base.goal_dim]),
                    (&device, DType::BF16),
                );
                let act_b = Tensor::<CudaBf16, 3>::from_data(
                    TensorData::new(vec![0.1f32; bs * a * cfg.base.action_dim], [bs, a, cfg.base.action_dim]),
                    (&device, DType::BF16),
                );
                let actor_b = Tensor::<CudaBf16, 2, Int>::from_data(
                    TensorData::new((0..bs * a).map(|i| (i % bn) as i32).collect(), [bs, a]),
                    &device,
                );
                let target_b = Tensor::<CudaBf16, 2, Int>::from_data(
                    TensorData::new((0..bs * a).map(|i| ((i * 3 + 1) % bn) as i32).collect(), [bs, a]),
                    &device,
                );

                for &(mode_label, use_prep) in &[("PURE-BF16 ", false), ("PREP-BF16 ", true)] {
                    let mut inf_ms: Vec<Vec<f64>> =
                        (0..cfgs.len()).map(|_| Vec::with_capacity(14)).collect();
                    let run_inf = |bits: u8| {
                        reset_all_prev_waves();
                        set_wave38b_mask(bits);
                        let (o, lc) = if use_prep {
                            prep_bf.forward_with_counts(
                                ent_b.clone(),
                                mask_b.clone(),
                                pair_b.clone(),
                                Some(goal_b.clone()),
                                act_b.clone(),
                                actor_b.clone(),
                                target_b.clone(),
                            )
                        } else {
                            bf_m.forward_with_counts(
                                ent_b.clone(),
                                mask_b.clone(),
                                pair_b.clone(),
                                Some(goal_b.clone()),
                                act_b.clone(),
                                actor_b.clone(),
                                target_b.clone(),
                            )
                        };
                        std::hint::black_box((o.value.hl_logits, o.policy_q.policy_logits, lc));
                    };
                    for &(_, bits) in cfgs {
                        for _ in 0..3 {
                            run_inf(bits);
                        }
                    }
                    for _ in 0..14 {
                        for (ci, &(_, bits)) in cfgs.iter().enumerate() {
                            CudaBf16::sync(&device).expect("pre");
                            let t0 = Instant::now();
                            run_inf(bits);
                            CudaBf16::sync(&device).expect("post");
                            inf_ms[ci].push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    let mut line_i = format!("[W38B MoE {mode_label} {label:7} N={bn:2}]");
                    let mut base_imed = 1.0f64;
                    for (ci, &(name, _)) in cfgs.iter().enumerate() {
                        let mut v = inf_ms[ci].clone();
                        v.sort_by(|a, b| a.total_cmp(b));
                        let med = v[v.len() / 2];
                        if ci == 0 {
                            base_imed = med;
                        }
                        let _ = write!(line_i, " {name}={:5.2}/{med:5.2}ms({:.2}x)", v[0], base_imed / med);
                    }
                    eprintln!("{line_i}");
                }
            }
        }
    }

    #[cfg(feature = "gpu-wgpu")]
    #[test]
    fn wave45c_wgpu_cubek_row_chunk_planner_enforces_padded_cap() {
        assert!(plan_wgpu_cubek_row_chunks(16, 0).is_err());
        assert_eq!(plan_wgpu_cubek_row_chunks(0, 0).unwrap(), vec![]);

        for total in [1usize, 2, 16, 17, 64, 127, 128, 129, 250, 640] {
            for max_padded in [1usize, 2, 10, 15, 16, 64, 127, 128, 153, 256, 400] {
                let ranges = plan_wgpu_cubek_row_chunks(total, max_padded)
                    .expect("max_padded >= 1 must produce valid chunk plan");
                let mut cursor = 0usize;
                for (s, e) in ranges {
                    assert_eq!(s, cursor, "non-contiguous chunk for total={total} max={max_padded}");
                    assert!(e > s, "empty chunk for total={total} max={max_padded}");
                    let len = e - s;
                    assert!(
                        wgpu_cubek_padded_rows(len) <= max_padded,
                        "padded chunk {} (len={len}) exceeded max_padded={max_padded} for total={total}",
                        wgpu_cubek_padded_rows(len)
                    );
                    cursor = e;
                }
                assert_eq!(cursor, total, "incomplete coverage for total={total} max={max_padded}");
            }
        }

        // Non-AD inference skips 128-row padding / odd-chunking.
        assert_eq!(plan_wgpu_row_chunks(64, 64, false).unwrap(), vec![(0, 64)]);
        assert_eq!(
            plan_wgpu_row_chunks(100, 64, false).unwrap(),
            vec![(0, 64), (64, 100)]
        );
    }
}
