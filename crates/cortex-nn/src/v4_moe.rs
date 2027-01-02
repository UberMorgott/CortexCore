//! Optional Fine-Grained Sparse SwiGLU Mixture-of-Experts (DeepSeek-V3 style:
//! `1 shared + Top-k of K` routed experts with aux-loss-free load-balancing bias).
//!
//! - 100% backwards compatible with all dense `V4Config` / `.cbin` v4 & v5 models.
//! - Zero steady-state heap allocations on both FP32 (`CpuV4MoeFfn`) and W8/u7
//!   (`CpuV4VnniMoeFfn`) via reusable `CpuV4MoeScratch`.
//! - Deterministic ascending expert-index scatter-accumulation guarantees **0 ULP bit-exact**
//!   parity across all 4 `VnniBackend`s (`Scalar == AVX2 == AVX-VNNI == AVX512-VNNI`).
//! - Self-validating `.cbin` v6 MoE checkpoint serialization (`CBIN_V6_MOE_VERSION = 6`).

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use cortex_env::SplitMix64;
use serde::{Deserialize, Serialize};

use crate::config::LinearSlice;
use crate::layer0_delta_cache::Layer0DeltaCache;
use crate::math::sigmoid_f32;
use crate::simd::{self, AlignedBuf, SimdTier};
use crate::v4_config::{MatrixSlice, PairBiasSpec, RMS_NORM_EPS, V4Config, VecSlice};
use crate::v4_cpu::{
    CpuV4Scratch, CpuV4Value, PackedLinear, PackedSmolgen, PackedV4Weights, V4StateRef,
    decode_v4_value, next_batch_chunk_end, next_model_gen,
};
use crate::v4_vnni::{
    CpuV4VnniScratch, PackedI8Linear, PackedI8Matrix, VnniBackend, active_vnni_backend, gemm_w8u7,
    gemm_w8u7_add_residual, gemm_w8u7_ob_range, quantize_activations_u7, read_finite_f32_vec,
    rms_norm_batch_fp32_and_u7, rms_norm_batch_u7, rms_norm_film_batch_fp32_and_u7,
    rms_norm_film_batch_u7, swiglu_batch_u7,
};
use crate::v4_w4_vnni::{
    CpuV4W4Scratch, PackedW4Group32Matrix, PackedW4Linear, gemm_w4u7_add_residual_gsum,
    gemm_w4u7_gsum, gemm_w4u7_ob_range_gsum, quantize_activations_u7_gsum,
    rms_norm_batch_fp32_and_u7_gsum, rms_norm_batch_u7_gsum, rms_norm_film_batch_fp32_and_u7_gsum,
    rms_norm_film_batch_u7_gsum, swiglu_batch_u7_gsum,
};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub const CBIN_V6_MOE_MAGIC: [u8; 4] = *b"CBIN";
pub const CBIN_V6_MOE_VERSION: u32 = 6;
/// Distinct 8-byte magic for full-trunk Sparse MoE `.cbin` v6 checkpoints (100% backwards-compatible
/// with FFN-only `CBIN_V6_MOE_MAGIC` checkpoints).
pub const CBIN_V6_MOE_NET_MAGIC: [u8; 8] = *b"CORTEXM6";
pub const CBIN_V6_MOE_NET_VERSION: u32 = 6;
pub const CBIN_V6_MOE_NET_FLAG_SMOLGEN: u32 = 1 << 0;
/// Flag indicating native `W4Group32` quantized payload in a `CORTEXM6` `.cbin` v6 checkpoint.
pub const CBIN_V6_MOE_NET_FLAG_W4G32: u32 = 1 << 1;
/// DeepSeek-V3 sigmoid routing with aux-loss-free selection bias and unbiased combine weights.
pub const CBIN_V6_MOE_ROUTING_DSV3: u32 = 1;
pub const DEFAULT_MOE_BIAS_UPDATE_RATE: f32 = 1e-3;

/// Optional Sparse SwiGLU MoE configuration wrapping an unchanged dense `V4Config`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct V4MoeConfig {
    pub base: V4Config,
    /// Number of routed experts (`K >= 2`, e.g. `8`).
    pub num_routed_experts: usize,
    /// Number of active routed experts selected per token (`1 <= top_k <= num_routed_experts`, default `2`).
    pub top_k: usize,
    /// Hidden SwiGLU width of the always-on shared expert (positive multiple of 16, e.g. `128`).
    pub shared_d_ff: usize,
    /// Hidden SwiGLU width of each routed expert (positive multiple of 16, e.g. `128`).
    pub expert_d_ff: usize,
    /// Aux-loss-free load-balancing bias step size `gamma` (e.g. `1e-3`).
    pub bias_update_rate: f32,
}

impl V4Config {
    /// Wraps this dense `V4Config` in a fine-grained DeepSeek-V3 style Sparse SwiGLU `V4MoeConfig`
    /// without altering any fields or struct literals of `V4Config`.
    #[inline]
    pub const fn with_moe(
        self,
        num_routed_experts: usize,
        top_k: usize,
        shared_d_ff: usize,
        expert_d_ff: usize,
    ) -> V4MoeConfig {
        V4MoeConfig {
            base: self,
            num_routed_experts,
            top_k,
            shared_d_ff,
            expert_d_ff,
            bias_update_rate: DEFAULT_MOE_BIAS_UPDATE_RATE,
        }
    }
}

impl V4MoeConfig {
    #[inline]
    pub const fn with_bias_update_rate(mut self, gamma: f32) -> Self {
        self.bias_update_rate = gamma;
        self
    }

    pub fn validate(&self) -> Result<(), String> {
        self.base.validate()?;
        validate_moe_dims(
            self.base.d_model,
            self.num_routed_experts,
            self.top_k,
            self.shared_d_ff,
            self.expert_d_ff,
            self.bias_update_rate,
        )
    }

    /// Total trainable FFN parameters in one MoE layer (router `W, b` + shared SwiGLU + `K` routed SwiGLUs).
    #[inline]
    pub const fn layer_total_ffn_params(&self) -> usize {
        let d = self.base.d_model;
        let router = d * self.num_routed_experts + self.num_routed_experts;
        let shared = 3 * d * self.shared_d_ff;
        let routed = self.num_routed_experts * 3 * d * self.expert_d_ff;
        router + shared + routed
    }

    /// Active FFN parameters touched per token in one MoE layer (router + shared + `top_k` routed).
    #[inline]
    pub const fn layer_active_ffn_params(&self) -> usize {
        let d = self.base.d_model;
        let router = d * self.num_routed_experts + self.num_routed_experts;
        let shared = 3 * d * self.shared_d_ff;
        let routed = self.top_k * 3 * d * self.expert_d_ff;
        router + shared + routed
    }

    /// Total FFN parameters across all `base.n_layers` layers.
    #[inline]
    pub const fn total_ffn_params(&self) -> usize {
        self.base.n_layers * self.layer_total_ffn_params()
    }

    /// Active FFN parameters per token across all `base.n_layers` layers.
    #[inline]
    pub const fn active_ffn_params(&self) -> usize {
        self.base.n_layers * self.layer_active_ffn_params()
    }

    /// Dense baseline FFN parameters across all `base.n_layers` layers (`3 * d_model * d_ff * n_layers`).
    #[inline]
    pub const fn dense_ffn_params(&self) -> usize {
        self.base.n_layers * 3 * self.base.d_model * self.base.d_ff
    }

    /// Active FFN MACs per token in one MoE layer (router GEMM + shared SwiGLU + `top_k` routed SwiGLUs).
    #[inline]
    pub const fn layer_active_macs(&self) -> usize {
        let d = self.base.d_model;
        d * self.num_routed_experts + 3 * d * (self.shared_d_ff + self.top_k * self.expert_d_ff)
    }

    /// Dense baseline FFN MACs per token in one layer (`3 * d_model * d_ff`).
    #[inline]
    pub const fn dense_layer_macs(&self) -> usize {
        3 * self.base.d_model * self.base.d_ff
    }

    /// Expert width capacity ratio relative to the dense `base.d_ff`:
    /// `(shared_d_ff + K * expert_d_ff) / base.d_ff`.
    #[inline]
    pub fn capacity_ratio(&self) -> f32 {
        (self.shared_d_ff + self.num_routed_experts * self.expert_d_ff) as f32
            / self.base.d_ff as f32
    }

    /// Active expert width ratio per token relative to the dense `base.d_ff`:
    /// `(shared_d_ff + top_k * expert_d_ff) / base.d_ff`.
    #[inline]
    pub fn active_width_ratio(&self) -> f32 {
        (self.shared_d_ff + self.top_k * self.expert_d_ff) as f32 / self.base.d_ff as f32
    }

    /// Total full-model parameters (`CpuV4MoeNet` / `V4MoeModel` excluding training-only survival head):
    /// non-FFN trunk + heads + all layers' MoE FFNs.
    #[inline]
    pub fn total_model_params(&self) -> usize {
        self.base.param_count() - self.dense_ffn_params() + self.total_ffn_params()
    }

    /// Active full-model parameters touched per token:
    /// non-FFN trunk + heads + all layers' active MoE FFN parameters.
    #[inline]
    pub fn active_model_params(&self) -> usize {
        self.base.param_count() - self.dense_ffn_params() + self.active_ffn_params()
    }

    /// Total full-model parameter capacity ratio relative to the dense `base` `V4Config`.
    #[inline]
    pub fn total_model_capacity_ratio(&self) -> f32 {
        self.total_model_params() as f32 / self.base.param_count() as f32
    }
}

pub(crate) fn validate_moe_dims(
    d_model: usize,
    num_routed_experts: usize,
    top_k: usize,
    shared_d_ff: usize,
    expert_d_ff: usize,
    bias_update_rate: f32,
) -> Result<(), String> {
    if d_model < 16 || !d_model.is_multiple_of(16) {
        return Err(format!(
            "d_model ({d_model}) must be a multiple of 16 >= 16"
        ));
    }
    if num_routed_experts < 2 {
        return Err(format!(
            "num_routed_experts ({num_routed_experts}) must be >= 2"
        ));
    }
    if top_k == 0 || top_k > num_routed_experts {
        return Err(format!(
            "top_k ({top_k}) must satisfy 1 <= top_k <= num_routed_experts ({num_routed_experts})"
        ));
    }
    if shared_d_ff < 16 || !shared_d_ff.is_multiple_of(16) {
        return Err(format!(
            "shared_d_ff ({shared_d_ff}) must be a multiple of 16 >= 16"
        ));
    }
    if expert_d_ff < 16 || !expert_d_ff.is_multiple_of(16) {
        return Err(format!(
            "expert_d_ff ({expert_d_ff}) must be a multiple of 16 >= 16"
        ));
    }
    if !bias_update_rate.is_finite() || bias_update_rate < 0.0 {
        return Err(format!(
            "bias_update_rate ({bias_update_rate}) must be finite and >= 0.0"
        ));
    }
    Ok(())
}

fn check_finite_slice(sl: &[f32], label: &str) -> Result<(), String> {
    if let Some(idx) = sl.iter().position(|v| !v.is_finite()) {
        return Err(format!("{label} at index {idx} is non-finite (NaN or Inf)"));
    }
    Ok(())
}

/// DeepSeek-V3 aux-loss-free load-balancing routing bias update (training-only, outside optimizer).
///
/// Computes target `avg = (sum_i expert_counts[i]) / K` (which equals `(top_k * valid_tokens) / K`
/// since no valid tokens are dropped and padded tokens are excluded), then updates:
/// `routing_bias[i] += gamma * sign(avg - expert_counts[i])`.
pub fn update_routing_bias(routing_bias: &mut [f32], expert_counts: &[u64], gamma: f32) {
    assert_eq!(
        routing_bias.len(),
        expert_counts.len(),
        "routing_bias and expert_counts length mismatch"
    );
    if routing_bias.is_empty() || gamma == 0.0 {
        return;
    }
    let total_assignments: u64 = expert_counts.iter().copied().sum();
    if total_assignments == 0 {
        return;
    }
    let avg = total_assignments as f64 / routing_bias.len() as f64;
    for (b, &count) in routing_bias.iter_mut().zip(expert_counts.iter()) {
        let diff = avg - count as f64;
        if diff > 0.0 {
            *b += gamma;
        } else if diff < 0.0 {
            *b -= gamma;
        }
    }
}

/// Deterministic Top-`top_k` selection over `scores[k] + routing_bias[k]` (tie-break by smaller
/// expert index), normalizing the **unbiased** selected `scores`: `p_i = s_i / (Σ s_j).max(1e-20)`.
#[inline]
pub(crate) fn select_top_k_row(
    scores: &[f32],
    routing_bias: &[f32],
    top_k: usize,
    sel_idx: &mut [usize],
    sel_key: &mut [f32],
    out_experts: &mut [u32],
    out_weights: &mut [f32],
) {
    let k = scores.len();
    debug_assert_eq!(routing_bias.len(), k);
    debug_assert!(top_k >= 1 && top_k <= k);
    debug_assert!(out_experts.len() >= top_k && out_weights.len() >= top_k);

    if top_k == 2 {
        let mut b0_k = f32::NEG_INFINITY;
        let mut b0_i = usize::MAX;
        let mut b1_k = f32::NEG_INFINITY;
        let mut b1_i = usize::MAX;
        for i in 0..k {
            let key = scores[i] + routing_bias[i];
            if b0_i == usize::MAX || key > b0_k || (key == b0_k && i < b0_i) {
                b1_k = b0_k;
                b1_i = b0_i;
                b0_k = key;
                b0_i = i;
            } else if b1_i == usize::MAX || key > b1_k || (key == b1_k && i < b1_i) {
                b1_k = key;
                b1_i = i;
            }
        }
        let s0 = scores[b0_i];
        let s1 = scores[b1_i];
        let inv = 1.0 / (s0 + s1).max(1e-20);
        out_experts[0] = b0_i as u32;
        out_experts[1] = b1_i as u32;
        out_weights[0] = s0 * inv;
        out_weights[1] = s1 * inv;
        return;
    }

    if top_k == 1 {
        let mut b0_k = f32::NEG_INFINITY;
        let mut b0_i = usize::MAX;
        for i in 0..k {
            let key = scores[i] + routing_bias[i];
            if b0_i == usize::MAX || key > b0_k || (key == b0_k && i < b0_i) {
                b0_k = key;
                b0_i = i;
            }
        }
        let s0 = scores[b0_i];
        out_experts[0] = b0_i as u32;
        out_weights[0] = s0 / s0.max(1e-20);
        return;
    }

    debug_assert!(sel_idx.len() >= top_k && sel_key.len() >= top_k);
    sel_idx[..top_k].fill(usize::MAX);
    sel_key[..top_k].fill(f32::NEG_INFINITY);

    for i in 0..k {
        let key = scores[i] + routing_bias[i];
        let last = top_k - 1;
        if sel_idx[last] != usize::MAX
            && !(key > sel_key[last] || (key == sel_key[last] && i < sel_idx[last]))
        {
            continue;
        }
        let mut pos = last;
        while pos > 0 {
            let prev = pos - 1;
            let better = sel_idx[prev] == usize::MAX
                || key > sel_key[prev]
                || (key == sel_key[prev] && i < sel_idx[prev]);
            if better {
                sel_idx[pos] = sel_idx[prev];
                sel_key[pos] = sel_key[prev];
                pos = prev;
            } else {
                break;
            }
        }
        sel_idx[pos] = i;
        sel_key[pos] = key;
    }

    let mut sum = 0.0f32;
    for &idx in &sel_idx[..top_k] {
        sum += scores[idx];
    }
    let inv = 1.0 / sum.max(1e-20);
    for r in 0..top_k {
        let idx = sel_idx[r];
        out_experts[r] = idx as u32;
        out_weights[r] = scores[idx] * inv;
    }
}

/// Reusable zero-allocation scratch workspace shared by `CpuV4MoeFfn` and `CpuV4VnniMoeFfn`.
#[derive(Debug, Clone)]
pub struct CpuV4MoeScratch {
    max_tokens: usize,
    d_model: usize,
    num_routed_experts: usize,
    top_k: usize,
    shared_d_ff: usize,
    expert_d_ff: usize,

    // Router & counting-sort routing buffers
    router_logits: Vec<f32>,
    row_scores: Vec<f32>,
    sel_idx: Vec<usize>,
    sel_key: Vec<f32>,
    token_experts: Vec<u32>,
    token_weights: Vec<f32>,
    expert_counts: Vec<usize>,
    expert_offsets: Vec<usize>,
    expert_cursors: Vec<usize>,
    sorted_tokens: Vec<u32>,
    sorted_weights: Vec<f32>,

    // FP32 working buffers
    shared_gate_up: Vec<f32>,
    shared_act: Vec<f32>,
    expert_in: Vec<f32>,
    expert_gate_up: Vec<f32>,
    expert_act: Vec<f32>,
    expert_out: Vec<f32>,

    // VNNI u7 working buffers
    x_u7: Vec<u8>,
    x_scales: Vec<f32>,
    x_mins: Vec<f32>,
    expert_in_u7: Vec<u8>,
    expert_in_scales: Vec<f32>,
    expert_in_mins: Vec<f32>,
    swiglu_row: Vec<f32>,
    act_u7: Vec<u8>,
    act_scales: Vec<f32>,
    act_mins: Vec<f32>,
}

impl CpuV4MoeScratch {
    pub fn for_config(cfg: &V4MoeConfig, max_tokens: usize) -> Self {
        Self::new(
            cfg.base.d_model,
            cfg.num_routed_experts,
            cfg.top_k,
            cfg.shared_d_ff,
            cfg.expert_d_ff,
            max_tokens,
        )
    }

    pub fn new(
        d_model: usize,
        num_routed_experts: usize,
        top_k: usize,
        shared_d_ff: usize,
        expert_d_ff: usize,
        max_tokens: usize,
    ) -> Self {
        let mut s = Self {
            max_tokens: 0,
            d_model: 0,
            num_routed_experts: 0,
            top_k: 0,
            shared_d_ff: 0,
            expert_d_ff: 0,
            router_logits: Vec::new(),
            row_scores: Vec::new(),
            sel_idx: Vec::new(),
            sel_key: Vec::new(),
            token_experts: Vec::new(),
            token_weights: Vec::new(),
            expert_counts: Vec::new(),
            expert_offsets: Vec::new(),
            expert_cursors: Vec::new(),
            sorted_tokens: Vec::new(),
            sorted_weights: Vec::new(),
            shared_gate_up: Vec::new(),
            shared_act: Vec::new(),
            expert_in: Vec::new(),
            expert_gate_up: Vec::new(),
            expert_act: Vec::new(),
            expert_out: Vec::new(),
            x_u7: Vec::new(),
            x_scales: Vec::new(),
            x_mins: Vec::new(),
            expert_in_u7: Vec::new(),
            expert_in_scales: Vec::new(),
            expert_in_mins: Vec::new(),
            swiglu_row: Vec::new(),
            act_u7: Vec::new(),
            act_scales: Vec::new(),
            act_mins: Vec::new(),
        };
        s.grow_capacity(
            max_tokens.max(1),
            d_model,
            num_routed_experts,
            top_k,
            shared_d_ff,
            expert_d_ff,
        );
        s
    }

    #[inline]
    fn ensure_capacity(
        &mut self,
        tokens: usize,
        d_model: usize,
        num_routed_experts: usize,
        top_k: usize,
        shared_d_ff: usize,
        expert_d_ff: usize,
    ) {
        if tokens <= self.max_tokens
            && d_model <= self.d_model
            && num_routed_experts <= self.num_routed_experts
            && top_k <= self.top_k
            && shared_d_ff <= self.shared_d_ff
            && expert_d_ff <= self.expert_d_ff
        {
            return;
        }
        self.grow_capacity(
            tokens.max(self.max_tokens),
            d_model.max(self.d_model),
            num_routed_experts.max(self.num_routed_experts),
            top_k.max(self.top_k),
            shared_d_ff.max(self.shared_d_ff),
            expert_d_ff.max(self.expert_d_ff),
        );
    }

    #[cold]
    #[inline(never)]
    fn grow_capacity(
        &mut self,
        max_tokens: usize,
        d_model: usize,
        num_routed_experts: usize,
        top_k: usize,
        shared_d_ff: usize,
        expert_d_ff: usize,
    ) {
        self.max_tokens = max_tokens;
        self.d_model = d_model;
        self.num_routed_experts = num_routed_experts;
        self.top_k = top_k;
        self.shared_d_ff = shared_d_ff;
        self.expert_d_ff = expert_d_ff;

        let k_pad16 = num_routed_experts.div_ceil(16) * 16;
        let max_assign = max_tokens * top_k;
        let d_pad4 = d_model.div_ceil(4) * 4;
        let max_ff = shared_d_ff.max(expert_d_ff);
        let max_ff_pad4 = max_ff.div_ceil(4) * 4;

        self.router_logits.resize(max_tokens * k_pad16, 0.0);
        self.row_scores.resize(num_routed_experts, 0.0);
        self.sel_idx.resize(top_k, 0);
        self.sel_key.resize(top_k, 0.0);
        self.token_experts.resize(max_assign, 0);
        self.token_weights.resize(max_assign, 0.0);
        self.expert_counts.resize(num_routed_experts, 0);
        self.expert_offsets.resize(num_routed_experts + 1, 0);
        self.expert_cursors.resize(num_routed_experts, 0);
        self.sorted_tokens.resize(max_assign, 0);
        self.sorted_weights.resize(max_assign, 0.0);

        self.shared_gate_up.resize(max_tokens * 2 * shared_d_ff, 0.0);
        self.shared_act.resize(max_tokens * shared_d_ff, 0.0);
        self.expert_in.resize(max_tokens * d_model, 0.0);
        self.expert_gate_up.resize(max_tokens * 2 * expert_d_ff, 0.0);
        self.expert_act.resize(max_tokens * expert_d_ff, 0.0);
        self.expert_out.resize(max_tokens * d_model, 0.0);

        self.x_u7.resize(max_tokens * d_pad4, 0);
        self.x_scales.resize(max_tokens, 0.0);
        self.x_mins.resize(max_tokens, 0.0);
        self.expert_in_u7.resize(max_tokens * d_pad4, 0);
        self.expert_in_scales.resize(max_tokens, 0.0);
        self.expert_in_mins.resize(max_tokens, 0.0);
        self.swiglu_row.resize(max_ff, 0.0);
        self.act_u7.resize(max_tokens * max_ff_pad4, 0);
        self.act_scales.resize(max_tokens, 0.0);
        self.act_mins.resize(max_tokens, 0.0);
    }
}

/// Reusable zero-allocation scratch workspace for native `W4Group32 / u7` [`CpuV4W4MoeFfn`].
///
/// Wraps [`CpuV4MoeScratch`] (for FP32 routing, counting-sort, and intermediate buffers) alongside
/// `k_pad32`-aligned `u7` activations and precomputed per-32-group `neg_gsum_x8` (`-8 * sum u7`).
#[derive(Debug, Clone)]
pub struct CpuV4W4MoeScratch {
    pub moe: CpuV4MoeScratch,
    max_tokens: usize,
    d_pad32: usize,
    max_ff_pad32: usize,
    x_u7_pad32: Vec<u8>,
    x_neg_gsum: Vec<i32>,
    expert_in_u7_pad32: Vec<u8>,
    expert_in_neg_gsum: Vec<i32>,
    act_u7_pad32: Vec<u8>,
    act_neg_gsum: Vec<i32>,
}

impl CpuV4W4MoeScratch {
    pub fn for_config(cfg: &V4MoeConfig, max_tokens: usize) -> Self {
        Self::new(
            cfg.base.d_model,
            cfg.num_routed_experts,
            cfg.top_k,
            cfg.shared_d_ff,
            cfg.expert_d_ff,
            max_tokens,
        )
    }

    pub fn new(
        d_model: usize,
        num_routed_experts: usize,
        top_k: usize,
        shared_d_ff: usize,
        expert_d_ff: usize,
        max_tokens: usize,
    ) -> Self {
        let max_t = max_tokens.max(1);
        let d_pad32 = d_model.div_ceil(32) * 32;
        let max_ff_pad32 = shared_d_ff.max(expert_d_ff).div_ceil(32) * 32;
        Self {
            moe: CpuV4MoeScratch::new(
                d_model,
                num_routed_experts,
                top_k,
                shared_d_ff,
                expert_d_ff,
                max_t,
            ),
            max_tokens: max_t,
            d_pad32,
            max_ff_pad32,
            x_u7_pad32: vec![0u8; max_t * d_pad32],
            x_neg_gsum: vec![0i32; max_t * (d_pad32 / 32)],
            expert_in_u7_pad32: vec![0u8; max_t * d_pad32],
            expert_in_neg_gsum: vec![0i32; max_t * (d_pad32 / 32)],
            act_u7_pad32: vec![0u8; max_t * max_ff_pad32],
            act_neg_gsum: vec![0i32; max_t * (max_ff_pad32 / 32)],
        }
    }

    #[inline]
    fn ensure_capacity(
        &mut self,
        tokens: usize,
        d_model: usize,
        num_routed_experts: usize,
        top_k: usize,
        shared_d_ff: usize,
        expert_d_ff: usize,
    ) {
        self.moe.ensure_capacity(
            tokens,
            d_model,
            num_routed_experts,
            top_k,
            shared_d_ff,
            expert_d_ff,
        );
        let d_pad32 = d_model.div_ceil(32) * 32;
        let max_ff_pad32 = shared_d_ff.max(expert_d_ff).div_ceil(32) * 32;
        if tokens <= self.max_tokens && d_pad32 <= self.d_pad32 && max_ff_pad32 <= self.max_ff_pad32
        {
            return;
        }
        self.grow_w4_capacity(
            tokens.max(self.max_tokens),
            d_pad32.max(self.d_pad32),
            max_ff_pad32.max(self.max_ff_pad32),
        );
    }

    #[cold]
    #[inline(never)]
    fn grow_w4_capacity(&mut self, max_tokens: usize, d_pad32: usize, max_ff_pad32: usize) {
        self.max_tokens = max_tokens;
        self.d_pad32 = d_pad32;
        self.max_ff_pad32 = max_ff_pad32;
        self.x_u7_pad32.resize(max_tokens * d_pad32, 0);
        self.x_neg_gsum.resize(max_tokens * (d_pad32 / 32), 0);
        self.expert_in_u7_pad32.resize(max_tokens * d_pad32, 0);
        self.expert_in_neg_gsum.resize(max_tokens * (d_pad32 / 32), 0);
        self.act_u7_pad32.resize(max_tokens * max_ff_pad32, 0);
        self.act_neg_gsum.resize(max_tokens * (max_ff_pad32 / 32), 0);
    }
}

/// Unpacks a `[O/64, K, 64]` packed FP32 buffer back to row-major `[d_in, d_out]` bit-identically.
fn unpack_matrix_o64(packed: &[f32], d_in: usize, d_out: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; d_in * d_out];
    let n_panels = d_out.div_ceil(64);
    let panel_elems = d_in * 64;
    for p in 0..n_panels {
        let col = p * 64;
        let valid = (d_out - col).min(64);
        let p_src = &packed[p * panel_elems..(p + 1) * panel_elems];
        for k in 0..d_in {
            let s = k * 64;
            let d = k * d_out + col;
            out[d..d + valid].copy_from_slice(&p_src[s..s + valid]);
        }
    }
    out
}

/// Packs a `[d_in, k]` FP32 router matrix into `[k_pad16/64, d_in, 64]` with zero-padded columns.
fn pack_router_w(src: &[f32], d_in: usize, k: usize, k_pad16: usize) -> AlignedBuf {
    debug_assert_eq!(src.len(), d_in * k);
    let mut padded = vec![0.0f32; d_in * k_pad16];
    for r in 0..d_in {
        padded[r * k_pad16..r * k_pad16 + k].copy_from_slice(&src[r * k..r * k + k]);
    }
    simd::pack_matrix_o64(&padded, d_in, k_pad16)
}

fn unpack_router_w(packed: &[f32], d_in: usize, k: usize, k_pad16: usize) -> Vec<f32> {
    let padded = unpack_matrix_o64(packed, d_in, k_pad16);
    let mut out = vec![0.0f32; d_in * k];
    for r in 0..d_in {
        out[r * k..r * k + k].copy_from_slice(&padded[r * k_pad16..r * k_pad16 + k]);
    }
    out
}

/// Single-dispatch scatter-AXPY: for each `(tok, w, i)` in `0..cnt`,
/// `dst_rows[tok * d..(tok + 1) * d] += w * src_rows[i * d..(i + 1) * d]` (`d % 16 == 0`).
#[inline]
fn scatter_axpy_rows(
    tier: SimdTier,
    d: usize,
    tokens: &[u32],
    weights: &[f32],
    src_rows: &[f32],
    dst_rows: &mut [f32],
) {
    let cnt = tokens.len();
    debug_assert_eq!(d % 16, 0);
    debug_assert_eq!(weights.len(), cnt);
    debug_assert!(src_rows.len() >= cnt * d);
    if cnt == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            scatter_axpy_avx512(d, tokens, weights, src_rows, dst_rows);
        },
        SimdTier::Avx2 => unsafe {
            scatter_axpy_avx2(d, tokens, weights, src_rows, dst_rows);
        },
        SimdTier::Scalar => scatter_axpy_scalar(d, tokens, weights, src_rows, dst_rows),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scatter_axpy_scalar(d, tokens, weights, src_rows, dst_rows);
    }
}

fn scatter_axpy_scalar(
    d: usize,
    tokens: &[u32],
    weights: &[f32],
    src_rows: &[f32],
    dst_rows: &mut [f32],
) {
    for (i, (&tok, &w)) in tokens.iter().zip(weights.iter()).enumerate() {
        let src = &src_rows[i * d..(i + 1) * d];
        let dst_off = (tok as usize) * d;
        let dst = &mut dst_rows[dst_off..dst_off + d];
        for (o, &s) in dst.iter_mut().zip(src.iter()) {
            *o += w * s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scatter_axpy_avx2(
    d: usize,
    tokens: &[u32],
    weights: &[f32],
    src_rows: &[f32],
    dst_rows: &mut [f32],
) {
    let dst_len = dst_rows.len();
    for (i, (&tok, &w)) in tokens.iter().zip(weights.iter()).enumerate() {
        let dst_off = (tok as usize) * d;
        assert!(dst_off + d <= dst_len);
        let sv = _mm256_set1_ps(w);
        unsafe {
            let sp = src_rows.as_ptr().add(i * d);
            let dp = dst_rows.as_mut_ptr().add(dst_off);
            let mut j = 0usize;
            while j + 16 <= d {
                let v0 = _mm256_fmadd_ps(sv, _mm256_loadu_ps(sp.add(j)), _mm256_loadu_ps(dp.add(j)));
                let v1 = _mm256_fmadd_ps(
                    sv,
                    _mm256_loadu_ps(sp.add(j + 8)),
                    _mm256_loadu_ps(dp.add(j + 8)),
                );
                _mm256_storeu_ps(dp.add(j), v0);
                _mm256_storeu_ps(dp.add(j + 8), v1);
                j += 16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn scatter_axpy_avx512(
    d: usize,
    tokens: &[u32],
    weights: &[f32],
    src_rows: &[f32],
    dst_rows: &mut [f32],
) {
    let dst_len = dst_rows.len();
    for (i, (&tok, &w)) in tokens.iter().zip(weights.iter()).enumerate() {
        let dst_off = (tok as usize) * d;
        assert!(dst_off + d <= dst_len);
        let sv = _mm512_set1_ps(w);
        unsafe {
            let sp = src_rows.as_ptr().add(i * d);
            let dp = dst_rows.as_mut_ptr().add(dst_off);
            let mut j = 0usize;
            while j + 64 <= d {
                let v0 = _mm512_fmadd_ps(sv, _mm512_loadu_ps(sp.add(j)), _mm512_loadu_ps(dp.add(j)));
                let v1 = _mm512_fmadd_ps(
                    sv,
                    _mm512_loadu_ps(sp.add(j + 16)),
                    _mm512_loadu_ps(dp.add(j + 16)),
                );
                let v2 = _mm512_fmadd_ps(
                    sv,
                    _mm512_loadu_ps(sp.add(j + 32)),
                    _mm512_loadu_ps(dp.add(j + 32)),
                );
                let v3 = _mm512_fmadd_ps(
                    sv,
                    _mm512_loadu_ps(sp.add(j + 48)),
                    _mm512_loadu_ps(dp.add(j + 48)),
                );
                _mm512_storeu_ps(dp.add(j), v0);
                _mm512_storeu_ps(dp.add(j + 16), v1);
                _mm512_storeu_ps(dp.add(j + 32), v2);
                _mm512_storeu_ps(dp.add(j + 48), v3);
                j += 64;
            }
            while j + 16 <= d {
                let v = _mm512_fmadd_ps(sv, _mm512_loadu_ps(sp.add(j)), _mm512_loadu_ps(dp.add(j)));
                _mm512_storeu_ps(dp.add(j), v);
                j += 16;
            }
        }
    }
}

/// Shared FP32 router + counting-sort dispatch into `scratch` (used by both FP32 & VNNI MoE).
#[allow(clippy::too_many_arguments)]
fn route_tokens(
    fp32_tier: SimdTier,
    t: usize,
    d_model: usize,
    k: usize,
    k_pad16: usize,
    top_k: usize,
    x: &[f32],
    entity_mask: Option<&[f32]>,
    router_w_packed: &[f32],
    router_b_pad: &[f32],
    routing_bias: &[f32],
    expert_counts_out: Option<&mut [u64]>,
    scratch: &mut CpuV4MoeScratch,
) {
    // 1. FP32 router GEMM: logits[t, k_pad16] = x[t, d_model] @ router_w + router_b
    simd::gemm_packed64(
        fp32_tier,
        t,
        d_model,
        k_pad16,
        x,
        router_w_packed,
        router_b_pad,
        &mut scratch.router_logits[..t * k_pad16],
    );

    // 2. Pass 1: sigmoid scores -> biased Top-k -> unbiased combine weights -> per-expert counts
    scratch.expert_counts[..k].fill(0);
    let logits_all = &scratch.router_logits[..t * k_pad16];
    let row_scores = &mut scratch.row_scores[..k];
    let sel_idx = &mut scratch.sel_idx[..top_k];
    let sel_key = &mut scratch.sel_key[..top_k];

    for tok in 0..t {
        if let Some(mask) = entity_mask
            && mask[tok] <= 0.0
        {
            continue;
        }
        let lrow = &logits_all[tok * k_pad16..tok * k_pad16 + k];
        for (dst, &lv) in row_scores.iter_mut().zip(lrow.iter()) {
            *dst = sigmoid_f32(lv);
        }
        let base = tok * top_k;
        select_top_k_row(
            row_scores,
            &routing_bias[..k],
            top_k,
            sel_idx,
            sel_key,
            &mut scratch.token_experts[base..base + top_k],
            &mut scratch.token_weights[base..base + top_k],
        );
        for &e in &scratch.token_experts[base..base + top_k] {
            scratch.expert_counts[e as usize] += 1;
        }
    }

    if let Some(counts_out) = expert_counts_out {
        assert_eq!(counts_out.len(), k, "expert_counts_out length mismatch");
        for (dst, &c) in counts_out.iter_mut().zip(scratch.expert_counts[..k].iter()) {
            *dst = c as u64;
        }
    }

    // 3. Prefix sums + Pass 2: group token assignments by expert index (0..K)
    scratch.expert_offsets[0] = 0;
    for e in 0..k {
        let off = scratch.expert_offsets[e];
        scratch.expert_cursors[e] = off;
        scratch.expert_offsets[e + 1] = off + scratch.expert_counts[e];
    }

    for tok in 0..t {
        if let Some(mask) = entity_mask
            && mask[tok] <= 0.0
        {
            continue;
        }
        let base = tok * top_k;
        for r in 0..top_k {
            let e = scratch.token_experts[base + r] as usize;
            let pos = scratch.expert_cursors[e];
            scratch.expert_cursors[e] = pos + 1;
            scratch.sorted_tokens[pos] = tok as u32;
            scratch.sorted_weights[pos] = scratch.token_weights[base + r];
        }
    }
}

#[derive(Debug, Clone)]
struct PackedFp32Expert {
    gate_up_w: AlignedBuf,
    down_w: AlignedBuf,
}

/// Zero-allocation FP32 CPU Sparse SwiGLU MoE FFN (`1 shared + Top-k of K` routed experts).
#[derive(Debug, Clone)]
pub struct CpuV4MoeFfn {
    d_model: usize,
    num_routed_experts: usize,
    k_pad16: usize,
    top_k: usize,
    shared_d_ff: usize,
    expert_d_ff: usize,
    bias_update_rate: f32,
    router_w: AlignedBuf,
    router_bias: AlignedBuf,
    routing_bias: Vec<f32>,
    shared: PackedFp32Expert,
    routed: Vec<PackedFp32Expert>,
    zero_bias: AlignedBuf,
    tier: SimdTier,
}

impl CpuV4MoeFfn {
    /// Deterministic initialization for tests and benchmarks (Xavier-scaled weights, zero biases).
    pub fn deterministic_init(cfg: &V4MoeConfig, seed: u64) -> Result<Self, String> {
        cfg.validate()?;
        let d = cfg.base.d_model;
        let k = cfg.num_routed_experts;
        let mut rng = SplitMix64::new(seed);
        let fill_mat = |rng: &mut SplitMix64, d_in: usize, d_out: usize| -> Vec<f32> {
            let scale = (2.0 / (d_in + d_out) as f32).sqrt();
            (0..d_in * d_out)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
                .collect()
        };

        let router_w = fill_mat(&mut rng, d, k);
        let router_bias: Vec<f32> = (0..k).map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.05).collect();
        let routing_bias = vec![0.0f32; k];
        let shared_gu = fill_mat(&mut rng, d, 2 * cfg.shared_d_ff);
        let shared_down = fill_mat(&mut rng, cfg.shared_d_ff, d);
        let mut routed = Vec::with_capacity(k);
        for _ in 0..k {
            routed.push((
                fill_mat(&mut rng, d, 2 * cfg.expert_d_ff),
                fill_mat(&mut rng, cfg.expert_d_ff, d),
            ));
        }

        Self::from_parts(
            d,
            k,
            cfg.top_k,
            cfg.shared_d_ff,
            cfg.expert_d_ff,
            cfg.bias_update_rate,
            &router_w,
            &router_bias,
            &routing_bias,
            (&shared_gu, &shared_down),
            &routed
                .iter()
                .map(|(gu, dn)| (gu.as_slice(), dn.as_slice()))
                .collect::<Vec<_>>(),
        )
    }

    /// Constructs `CpuV4MoeFfn` from raw row-major FP32 weights (`[d_in, d_out]`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        d_model: usize,
        num_routed_experts: usize,
        top_k: usize,
        shared_d_ff: usize,
        expert_d_ff: usize,
        bias_update_rate: f32,
        router_w: &[f32],
        router_bias: &[f32],
        routing_bias: &[f32],
        shared: (&[f32], &[f32]),
        routed: &[(&[f32], &[f32])],
    ) -> Result<Self, String> {
        validate_moe_dims(
            d_model,
            num_routed_experts,
            top_k,
            shared_d_ff,
            expert_d_ff,
            bias_update_rate,
        )?;
        if router_w.len() != d_model * num_routed_experts {
            return Err(format!(
                "router_w len {} != {}",
                router_w.len(),
                d_model * num_routed_experts
            ));
        }
        if router_bias.len() != num_routed_experts || routing_bias.len() != num_routed_experts {
            return Err("router_bias / routing_bias len mismatch".into());
        }
        if shared.0.len() != d_model * 2 * shared_d_ff || shared.1.len() != shared_d_ff * d_model {
            return Err("shared expert weight len mismatch".into());
        }
        if routed.len() != num_routed_experts {
            return Err(format!(
                "routed expert count {} != {num_routed_experts}",
                routed.len()
            ));
        }
        for (i, &(gu, dn)) in routed.iter().enumerate() {
            if gu.len() != d_model * 2 * expert_d_ff || dn.len() != expert_d_ff * d_model {
                return Err(format!("routed expert {i} weight len mismatch"));
            }
        }
        check_finite_slice(router_w, "router_w")?;
        check_finite_slice(router_bias, "router_bias")?;
        check_finite_slice(routing_bias, "routing_bias")?;
        check_finite_slice(shared.0, "shared.gate_up")?;
        check_finite_slice(shared.1, "shared.down")?;
        for (i, &(gu, dn)) in routed.iter().enumerate() {
            if let Some(idx) = gu.iter().position(|v| !v.is_finite()) {
                return Err(format!(
                    "routed expert {i} gate_up at index {idx} is non-finite (NaN or Inf)"
                ));
            }
            if let Some(idx) = dn.iter().position(|v| !v.is_finite()) {
                return Err(format!(
                    "routed expert {i} down at index {idx} is non-finite (NaN or Inf)"
                ));
            }
        }

        let k_pad16 = num_routed_experts.div_ceil(16) * 16;
        let router_w_packed = pack_router_w(router_w, d_model, num_routed_experts, k_pad16);
        let mut router_b_pad = AlignedBuf::zeros(k_pad16);
        router_b_pad.as_mut_slice()[..num_routed_experts].copy_from_slice(router_bias);

        let shared_packed = PackedFp32Expert {
            gate_up_w: simd::pack_matrix_o64(shared.0, d_model, 2 * shared_d_ff),
            down_w: simd::pack_matrix_o64(shared.1, shared_d_ff, d_model),
        };
        let routed_packed = routed
            .iter()
            .map(|&(gu, dn)| PackedFp32Expert {
                gate_up_w: simd::pack_matrix_o64(gu, d_model, 2 * expert_d_ff),
                down_w: simd::pack_matrix_o64(dn, expert_d_ff, d_model),
            })
            .collect();

        let zero_len = d_model.max(2 * shared_d_ff).max(2 * expert_d_ff);

        Ok(Self {
            d_model,
            num_routed_experts,
            k_pad16,
            top_k,
            shared_d_ff,
            expert_d_ff,
            bias_update_rate,
            router_w: router_w_packed,
            router_bias: router_b_pad,
            routing_bias: routing_bias.to_vec(),
            shared: shared_packed,
            routed: routed_packed,
            zero_bias: AlignedBuf::zeros(zero_len),
            tier: simd::active_tier(),
        })
    }

    #[inline]
    pub fn with_tier(mut self, tier: SimdTier) -> Self {
        tier.assert_supported();
        self.tier = tier;
        self
    }

    #[inline]
    pub const fn tier(&self) -> SimdTier {
        self.tier
    }

    #[inline]
    pub const fn d_model(&self) -> usize {
        self.d_model
    }

    #[inline]
    pub const fn num_routed_experts(&self) -> usize {
        self.num_routed_experts
    }

    #[inline]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    #[inline]
    pub const fn shared_d_ff(&self) -> usize {
        self.shared_d_ff
    }

    #[inline]
    pub const fn expert_d_ff(&self) -> usize {
        self.expert_d_ff
    }

    #[inline]
    pub const fn bias_update_rate(&self) -> f32 {
        self.bias_update_rate
    }

    #[inline]
    pub fn routing_bias(&self) -> &[f32] {
        &self.routing_bias
    }

    #[inline]
    pub fn routing_bias_mut(&mut self) -> &mut [f32] {
        &mut self.routing_bias
    }

    #[inline]
    pub fn apply_routing_bias_update(&mut self, expert_counts: &[u64]) {
        update_routing_bias(&mut self.routing_bias, expert_counts, self.bias_update_rate);
    }

    /// Fallibly quantizes this FP32 MoE FFN into a single-representation `CpuV4VnniMoeFfn`
    /// (`W8/u7` experts + FP32 router), returning `Err` on non-finite values or W8 scale/sum overflow.
    pub fn try_to_vnni(&self) -> Result<CpuV4VnniMoeFfn, String> {
        CpuV4VnniMoeFfn::try_from_fp32(self)
    }

    /// Quantizes this FP32 MoE FFN into a single-representation `CpuV4VnniMoeFfn` (`W8/u7` experts + FP32 router).
    pub fn to_vnni(&self) -> CpuV4VnniMoeFfn {
        CpuV4VnniMoeFfn::from_fp32(self)
    }

    /// Fallibly quantizes this FP32 MoE FFN into a native `W4Group32 / u7` `CpuV4W4MoeFfn`,
    /// returning `Err` on non-finite values or FP16 group-scale overflow.
    pub fn try_to_w4(&self) -> Result<CpuV4W4MoeFfn, String> {
        CpuV4W4MoeFfn::try_from_fp32(self)
    }

    /// Quantizes this FP32 MoE FFN into a native `W4Group32 / u7` `CpuV4W4MoeFfn` (`W4Group32` experts + FP32 router).
    pub fn to_w4(&self) -> CpuV4W4MoeFfn {
        CpuV4W4MoeFfn::from_fp32(self)
    }

    /// Executes `out[T, d_model] = shared(x) + Σ_{i in top_k} p_i * expert_i(x)` with **0 steady-state allocations**.
    ///
    /// Tokens with `entity_mask[t] <= 0.0` are excluded from routing and `expert_counts_out`
    /// (their routed contribution is `0.0`).
    pub fn forward(
        &self,
        x: &[f32],
        entity_mask: Option<&[f32]>,
        out: &mut [f32],
        expert_counts_out: Option<&mut [u64]>,
        scratch: &mut CpuV4MoeScratch,
    ) {
        let d = self.d_model;
        assert!(x.len().is_multiple_of(d), "x len must be a multiple of d_model");
        let t = x.len() / d;
        assert!(out.len() >= t * d, "out buffer too short");
        if let Some(m) = entity_mask {
            assert_eq!(m.len(), t, "entity_mask len mismatch");
        }
        if t == 0 {
            if let Some(c) = expert_counts_out {
                c.fill(0);
            }
            return;
        }

        let k = self.num_routed_experts;
        let top_k = self.top_k;
        let tier = self.tier;
        let zero_b = self.zero_bias.as_slice();
        scratch.ensure_capacity(t, d, k, top_k, self.shared_d_ff, self.expert_d_ff);

        route_tokens(
            tier,
            t,
            d,
            k,
            self.k_pad16,
            top_k,
            x,
            entity_mask,
            self.router_w.as_slice(),
            self.router_bias.as_slice(),
            &self.routing_bias,
            expert_counts_out,
            scratch,
        );

        // Shared expert directly into `out[..t * d]`
        simd::gemm_packed64(
            tier,
            t,
            d,
            2 * self.shared_d_ff,
            x,
            self.shared.gate_up_w.as_slice(),
            zero_b,
            &mut scratch.shared_gate_up[..t * 2 * self.shared_d_ff],
        );
        simd::swiglu_batch_into(
            tier,
            t,
            self.shared_d_ff,
            &scratch.shared_gate_up[..t * 2 * self.shared_d_ff],
            &mut scratch.shared_act[..t * self.shared_d_ff],
        );
        simd::gemm_packed64(
            tier,
            t,
            self.shared_d_ff,
            d,
            &scratch.shared_act[..t * self.shared_d_ff],
            self.shared.down_w.as_slice(),
            zero_b,
            &mut out[..t * d],
        );

        // Routed experts in strictly ascending index order `0..K` for deterministic accumulation
        let e_ff = self.expert_d_ff;
        for (e, expert) in self.routed.iter().enumerate() {
            let start = scratch.expert_offsets[e];
            let end = scratch.expert_offsets[e + 1];
            let cnt = end - start;
            if cnt == 0 {
                continue;
            }
            let toks = &scratch.sorted_tokens[start..end];
            let wts = &scratch.sorted_weights[start..end];

            // Gather assigned tokens into contiguous `expert_in[cnt, d]` (zero-copy when cnt == 1)
            let ein: &[f32] = if cnt == 1 {
                let s = (toks[0] as usize) * d;
                &x[s..s + d]
            } else {
                let buf = &mut scratch.expert_in[..cnt * d];
                for (i, &tok) in toks.iter().enumerate() {
                    let s = (tok as usize) * d;
                    buf[i * d..(i + 1) * d].copy_from_slice(&x[s..s + d]);
                }
                buf
            };

            simd::gemm_packed64(
                tier,
                cnt,
                d,
                2 * e_ff,
                ein,
                expert.gate_up_w.as_slice(),
                zero_b,
                &mut scratch.expert_gate_up[..cnt * 2 * e_ff],
            );
            simd::swiglu_batch_into(
                tier,
                cnt,
                e_ff,
                &scratch.expert_gate_up[..cnt * 2 * e_ff],
                &mut scratch.expert_act[..cnt * e_ff],
            );
            simd::gemm_packed64(
                tier,
                cnt,
                e_ff,
                d,
                &scratch.expert_act[..cnt * e_ff],
                expert.down_w.as_slice(),
                zero_b,
                &mut scratch.expert_out[..cnt * d],
            );

            scatter_axpy_rows(
                tier,
                d,
                toks,
                wts,
                &scratch.expert_out[..cnt * d],
                &mut out[..t * d],
            );
        }
    }

    /// Writes the raw FP32 MoE FFN payload (router + biases + shared + indexed routed experts).
    pub(crate) fn write_payload_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let d = self.d_model;
        let k = self.num_routed_experts;
        let write_f32s = |w: &mut W, vals: &[f32]| -> io::Result<()> {
            for &v in vals {
                w.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        };

        let router_w = unpack_router_w(self.router_w.as_slice(), d, k, self.k_pad16);
        write_f32s(w, &router_w)?;
        write_f32s(w, &self.router_bias.as_slice()[..k])?;
        write_f32s(w, &self.routing_bias)?;

        let shared_gu = unpack_matrix_o64(self.shared.gate_up_w.as_slice(), d, 2 * self.shared_d_ff);
        let shared_dn = unpack_matrix_o64(self.shared.down_w.as_slice(), self.shared_d_ff, d);
        write_f32s(w, &shared_gu)?;
        write_f32s(w, &shared_dn)?;

        for (e, expert) in self.routed.iter().enumerate() {
            w.write_all(&(e as u32).to_le_bytes())?;
            let gu = unpack_matrix_o64(expert.gate_up_w.as_slice(), d, 2 * self.expert_d_ff);
            let dn = unpack_matrix_o64(expert.down_w.as_slice(), self.expert_d_ff, d);
            write_f32s(w, &gu)?;
            write_f32s(w, &dn)?;
        }
        Ok(())
    }

    /// Reads the raw FP32 MoE FFN payload from `r`.
    pub(crate) fn read_payload_from<R: Read>(
        r: &mut R,
        d: usize,
        k: usize,
        top_k: usize,
        shared_d_ff: usize,
        expert_d_ff: usize,
        bias_update_rate: f32,
    ) -> io::Result<Self> {
        let router_w = read_finite_f32_vec(r, d * k, "v6 MoE router_w")?;
        let router_bias = read_finite_f32_vec(r, k, "v6 MoE router_bias")?;
        let routing_bias = read_finite_f32_vec(r, k, "v6 MoE routing_bias")?;
        let shared_gu = read_finite_f32_vec(r, d * 2 * shared_d_ff, "v6 MoE shared.gate_up")?;
        let shared_dn = read_finite_f32_vec(r, shared_d_ff * d, "v6 MoE shared.down")?;

        let mut routed_vecs = Vec::with_capacity(k);
        for e in 0..k {
            let mut idx_b = [0u8; 4];
            r.read_exact(&mut idx_b)?;
            let idx = u32::from_le_bytes(idx_b) as usize;
            if idx != e {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("v6 MoE routed expert index mismatch: got {idx}, expected {e}"),
                ));
            }
            let gu = read_finite_f32_vec(r, d * 2 * expert_d_ff, "v6 MoE routed.gate_up")?;
            let dn = read_finite_f32_vec(r, expert_d_ff * d, "v6 MoE routed.down")?;
            routed_vecs.push((gu, dn));
        }

        let routed_refs: Vec<(&[f32], &[f32])> = routed_vecs
            .iter()
            .map(|(gu, dn)| (gu.as_slice(), dn.as_slice()))
            .collect();
        Self::from_parts(
            d,
            k,
            top_k,
            shared_d_ff,
            expert_d_ff,
            bias_update_rate,
            &router_w,
            &router_bias,
            &routing_bias,
            (&shared_gu, &shared_dn),
            &routed_refs,
        )
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Exports unpacked row-major FP32 weights `(router_w, router_bias, routing_bias, shared, routed)`
    /// for Burn `V4MoeModel::from_cpu_moe_net`.
    #[cfg(feature = "burn-backend")]
    #[allow(clippy::type_complexity)]
    pub(crate) fn export_raw_parts(
        &self,
    ) -> (
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        (Vec<f32>, Vec<f32>),
        Vec<(Vec<f32>, Vec<f32>)>,
    ) {
        let d = self.d_model;
        let k = self.num_routed_experts;
        let router_w = unpack_router_w(self.router_w.as_slice(), d, k, self.k_pad16);
        let router_bias = self.router_bias.as_slice()[..k].to_vec();
        let routing_bias = self.routing_bias.clone();
        let shared = (
            unpack_matrix_o64(self.shared.gate_up_w.as_slice(), d, 2 * self.shared_d_ff),
            unpack_matrix_o64(self.shared.down_w.as_slice(), self.shared_d_ff, d),
        );
        let routed = self
            .routed
            .iter()
            .map(|e| {
                (
                    unpack_matrix_o64(e.gate_up_w.as_slice(), d, 2 * self.expert_d_ff),
                    unpack_matrix_o64(e.down_w.as_slice(), self.expert_d_ff, d),
                )
            })
            .collect();
        (router_w, router_bias, routing_bias, shared, routed)
    }

    /// Saves this MoE FFN layer to a validated `.cbin` v6 MoE checkpoint (`CBIN_V6_MOE_VERSION = 6`).
    pub fn save_cbin_v6(&self, path: impl AsRef<Path>, schema_hash: u64) -> io::Result<()> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let d = self.d_model;
        let k = self.num_routed_experts;
        let payload_bytes = cbin_v6_moe_payload_bytes(d, k, self.shared_d_ff, self.expert_d_ff)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "v6 payload size overflow"))?;

        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(&CBIN_V6_MOE_MAGIC)?;
        w.write_all(&CBIN_V6_MOE_VERSION.to_le_bytes())?;
        w.write_all(&CBIN_V6_MOE_ROUTING_DSV3.to_le_bytes())?;
        w.write_all(&(d as u32).to_le_bytes())?;
        w.write_all(&(k as u32).to_le_bytes())?;
        w.write_all(&(self.top_k as u32).to_le_bytes())?;
        w.write_all(&(self.shared_d_ff as u32).to_le_bytes())?;
        w.write_all(&(self.expert_d_ff as u32).to_le_bytes())?;
        w.write_all(&self.bias_update_rate.to_le_bytes())?;
        w.write_all(&schema_hash.to_le_bytes())?;
        w.write_all(&payload_bytes.to_le_bytes())?;

        self.write_payload_to(&mut w)?;
        w.flush()
    }

    /// Loads and validates a `.cbin` v6 MoE checkpoint into `CpuV4MoeFfn`.
    pub fn load_cbin_v6(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);
        let hdr = read_v6_moe_header_from(&mut r)?;

        if let Some(exp) = expected_schema_hash
            && hdr.schema_hash != exp
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "v6 MoE schema_hash mismatch: checkpoint={:#018x}, expected={exp:#018x}",
                    hdr.schema_hash
                ),
            ));
        }

        let ffn = Self::read_payload_from(
            &mut r,
            hdr.d_model as usize,
            hdr.num_routed_experts as usize,
            hdr.top_k as usize,
            hdr.shared_d_ff as usize,
            hdr.expert_d_ff as usize,
            hdr.bias_update_rate,
        )?;

        let mut extra = [0u8; 1];
        if r.read(&mut extra)? != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected trailing bytes after .cbin v6 MoE payload",
            ));
        }
        Ok(ffn)
    }
}

#[derive(Debug, Clone)]
struct PackedVnniExpert {
    gate_up: PackedI8Matrix,
    down: PackedI8Matrix,
}

/// Zero-allocation quantized `W8/u7` CPU Sparse SwiGLU MoE FFN (FP32 router + W8/u7 experts).
///
/// Quantizes input `x[T, d_model]` to `u7` **once** per forward pass and shares those `u7` rows
/// across the shared expert and all routed experts (4× less gather bandwidth), accumulating routed
/// experts in ascending index order for **0 ULP bit-exact** parity across all 4 `VnniBackend`s.
#[derive(Debug, Clone)]
pub struct CpuV4VnniMoeFfn {
    d_model: usize,
    num_routed_experts: usize,
    k_pad16: usize,
    top_k: usize,
    shared_d_ff: usize,
    expert_d_ff: usize,
    bias_update_rate: f32,
    router_w: AlignedBuf,
    router_bias: AlignedBuf,
    routing_bias: Vec<f32>,
    shared: PackedVnniExpert,
    routed: Vec<PackedVnniExpert>,
    backend: VnniBackend,
    fp32_tier: SimdTier,
}

impl CpuV4VnniMoeFfn {
    /// Fallibly quantizes a `CpuV4MoeFfn` into `W8/u7` packed expert panels while keeping the
    /// router weights, router bias, and load-balancing `routing_bias` in exact FP32. Returns
    /// `Err` if any router/expert weight is non-finite or overflows W8 quantization bounds.
    pub fn try_from_fp32(src: &CpuV4MoeFfn) -> Result<Self, String> {
        let d = src.d_model;
        check_finite_slice(src.router_w.as_slice(), "router_w")?;
        check_finite_slice(
            &src.router_bias.as_slice()[..src.num_routed_experts],
            "router_bias",
        )?;
        check_finite_slice(&src.routing_bias, "routing_bias")?;

        let shared_gu = unpack_matrix_o64(src.shared.gate_up_w.as_slice(), d, 2 * src.shared_d_ff);
        let shared_dn = unpack_matrix_o64(src.shared.down_w.as_slice(), src.shared_d_ff, d);
        let shared = PackedVnniExpert {
            gate_up: PackedI8Matrix::try_from_f32(&shared_gu, d, 2 * src.shared_d_ff)
                .map_err(String::from)?,
            down: PackedI8Matrix::try_from_f32(&shared_dn, src.shared_d_ff, d)
                .map_err(String::from)?,
        };
        let routed = src
            .routed
            .iter()
            .map(|e| -> Result<PackedVnniExpert, String> {
                let gu = unpack_matrix_o64(e.gate_up_w.as_slice(), d, 2 * src.expert_d_ff);
                let dn = unpack_matrix_o64(e.down_w.as_slice(), src.expert_d_ff, d);
                Ok(PackedVnniExpert {
                    gate_up: PackedI8Matrix::try_from_f32(&gu, d, 2 * src.expert_d_ff)
                        .map_err(String::from)?,
                    down: PackedI8Matrix::try_from_f32(&dn, src.expert_d_ff, d)
                        .map_err(String::from)?,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            d_model: src.d_model,
            num_routed_experts: src.num_routed_experts,
            k_pad16: src.k_pad16,
            top_k: src.top_k,
            shared_d_ff: src.shared_d_ff,
            expert_d_ff: src.expert_d_ff,
            bias_update_rate: src.bias_update_rate,
            router_w: src.router_w.clone(),
            router_bias: src.router_bias.clone(),
            routing_bias: src.routing_bias.clone(),
            shared,
            routed,
            backend: active_vnni_backend(),
            fp32_tier: src.tier,
        })
    }

    /// Quantizes a `CpuV4MoeFfn` into `W8/u7` packed expert panels while keeping the router FP32.
    pub fn from_fp32(src: &CpuV4MoeFfn) -> Self {
        Self::try_from_fp32(src)
            .unwrap_or_else(|err| panic!("CpuV4VnniMoeFfn::from_fp32: {err}"))
    }

    /// Loads a `.cbin` v6 MoE checkpoint and quantizes expert weights straight to `W8/u7`.
    pub fn load_cbin_v6(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        let fp32 = CpuV4MoeFfn::load_cbin_v6(path, expected_schema_hash)?;
        Self::try_from_fp32(&fp32).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    #[inline]
    pub fn with_backend(mut self, backend: VnniBackend) -> Self {
        backend.assert_supported();
        self.backend = backend;
        self
    }

    #[inline]
    pub const fn backend(&self) -> VnniBackend {
        self.backend
    }

    #[inline]
    pub fn with_fp32_tier(mut self, tier: SimdTier) -> Self {
        tier.assert_supported();
        self.fp32_tier = tier;
        self
    }

    #[inline]
    pub const fn fp32_tier(&self) -> SimdTier {
        self.fp32_tier
    }

    #[inline]
    pub const fn d_model(&self) -> usize {
        self.d_model
    }

    #[inline]
    pub const fn num_routed_experts(&self) -> usize {
        self.num_routed_experts
    }

    #[inline]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    #[inline]
    pub const fn shared_d_ff(&self) -> usize {
        self.shared_d_ff
    }

    #[inline]
    pub const fn expert_d_ff(&self) -> usize {
        self.expert_d_ff
    }

    #[inline]
    pub const fn bias_update_rate(&self) -> f32 {
        self.bias_update_rate
    }

    #[inline]
    pub fn routing_bias(&self) -> &[f32] {
        &self.routing_bias
    }

    #[inline]
    pub fn routing_bias_mut(&mut self) -> &mut [f32] {
        &mut self.routing_bias
    }

    #[inline]
    pub fn apply_routing_bias_update(&mut self, expert_counts: &[u64]) {
        update_routing_bias(&mut self.routing_bias, expert_counts, self.bias_update_rate);
    }

    #[inline]
    pub fn resident_bytes(&self) -> usize {
        let mut total = (self.router_w.as_slice().len()
            + self.router_bias.as_slice().len()
            + self.routing_bias.len())
            * 4;
        total += self.shared.gate_up.resident_bytes() + self.shared.down.resident_bytes();
        for e in &self.routed {
            total += e.gate_up.resident_bytes() + e.down.resident_bytes();
        }
        total
    }

    /// Executes quantized `W8/u7` MoE FFN with **0 steady-state heap allocations** and
    /// **0 ULP bit-exact** parity across all 4 `VnniBackend`s (`Scalar == AVX2 == AVX-VNNI == AVX512-VNNI`).
    pub fn forward(
        &self,
        x: &[f32],
        entity_mask: Option<&[f32]>,
        out: &mut [f32],
        expert_counts_out: Option<&mut [u64]>,
        scratch: &mut CpuV4MoeScratch,
    ) {
        let d = self.d_model;
        assert!(x.len().is_multiple_of(d), "x len must be a multiple of d_model");
        let t = x.len() / d;
        assert!(out.len() >= t * d, "out buffer too short");
        if let Some(m) = entity_mask {
            assert_eq!(m.len(), t, "entity_mask len mismatch");
        }
        if t == 0 {
            if let Some(c) = expert_counts_out {
                c.fill(0);
            }
            return;
        }

        let k = self.num_routed_experts;
        let top_k = self.top_k;
        let backend = self.backend;
        let fp32_tier = self.fp32_tier;
        let d_pad4 = self.shared.gate_up.k_pad4;
        scratch.ensure_capacity(t, d, k, top_k, self.shared_d_ff, self.expert_d_ff);

        route_tokens(
            fp32_tier,
            t,
            d,
            k,
            self.k_pad16,
            top_k,
            x,
            entity_mask,
            self.router_w.as_slice(),
            self.router_bias.as_slice(),
            &self.routing_bias,
            expert_counts_out,
            scratch,
        );

        // Quantize x[t, d] to u7 ONCE for shared + all routed experts (4x smaller gather!).
        quantize_activations_u7(
            backend,
            t,
            d,
            x,
            &mut scratch.x_u7[..t * d_pad4],
            &mut scratch.x_scales[..t],
            &mut scratch.x_mins[..t],
        );

        // Shared expert directly into `out[..t * d]`
        let s_ff = self.shared_d_ff;
        let s_ff_pad4 = self.shared.down.k_pad4;
        gemm_w8u7(
            backend,
            t,
            &self.shared.gate_up,
            &scratch.x_u7[..t * d_pad4],
            &scratch.x_scales[..t],
            &scratch.x_mins[..t],
            None,
            &mut scratch.shared_gate_up[..t * 2 * s_ff],
        );
        swiglu_batch_u7(
            fp32_tier,
            backend,
            t,
            s_ff,
            s_ff_pad4,
            &scratch.shared_gate_up[..t * 2 * s_ff],
            &mut scratch.swiglu_row[..s_ff],
            &mut scratch.act_u7[..t * s_ff_pad4],
            &mut scratch.act_scales[..t],
            &mut scratch.act_mins[..t],
        );
        gemm_w8u7(
            backend,
            t,
            &self.shared.down,
            &scratch.act_u7[..t * s_ff_pad4],
            &scratch.act_scales[..t],
            &scratch.act_mins[..t],
            None,
            &mut out[..t * d],
        );

        // Routed experts in strictly ascending index order `0..K`
        let e_ff = self.expert_d_ff;
        let e_ff_pad4 = self.routed[0].down.k_pad4;
        for (e, expert) in self.routed.iter().enumerate() {
            let start = scratch.expert_offsets[e];
            let end = scratch.expert_offsets[e + 1];
            let cnt = end - start;
            if cnt == 0 {
                continue;
            }
            let toks = &scratch.sorted_tokens[start..end];
            let wts = &scratch.sorted_weights[start..end];

            // Gather pre-quantized u7 rows + (scale, min) into contiguous buffers (zero-copy when cnt == 1)
            if cnt == 1 {
                let ti = toks[0] as usize;
                gemm_w8u7(
                    backend,
                    1,
                    &expert.gate_up,
                    &scratch.x_u7[ti * d_pad4..(ti + 1) * d_pad4],
                    &scratch.x_scales[ti..ti + 1],
                    &scratch.x_mins[ti..ti + 1],
                    None,
                    &mut scratch.expert_gate_up[..2 * e_ff],
                );
            } else {
                let ein_u7 = &mut scratch.expert_in_u7[..cnt * d_pad4];
                let ein_sc = &mut scratch.expert_in_scales[..cnt];
                let ein_mn = &mut scratch.expert_in_mins[..cnt];
                let x_u7 = &scratch.x_u7[..t * d_pad4];
                let x_sc = &scratch.x_scales[..t];
                let x_mn = &scratch.x_mins[..t];
                for (i, &tok) in toks.iter().enumerate() {
                    let ti = tok as usize;
                    let s = ti * d_pad4;
                    ein_u7[i * d_pad4..(i + 1) * d_pad4].copy_from_slice(&x_u7[s..s + d_pad4]);
                    ein_sc[i] = x_sc[ti];
                    ein_mn[i] = x_mn[ti];
                }

                gemm_w8u7(
                    backend,
                    cnt,
                    &expert.gate_up,
                    ein_u7,
                    ein_sc,
                    ein_mn,
                    None,
                    &mut scratch.expert_gate_up[..cnt * 2 * e_ff],
                );
            }
            swiglu_batch_u7(
                fp32_tier,
                backend,
                cnt,
                e_ff,
                e_ff_pad4,
                &scratch.expert_gate_up[..cnt * 2 * e_ff],
                &mut scratch.swiglu_row[..e_ff],
                &mut scratch.act_u7[..cnt * e_ff_pad4],
                &mut scratch.act_scales[..cnt],
                &mut scratch.act_mins[..cnt],
            );
            gemm_w8u7(
                backend,
                cnt,
                &expert.down,
                &scratch.act_u7[..cnt * e_ff_pad4],
                &scratch.act_scales[..cnt],
                &scratch.act_mins[..cnt],
                None,
                &mut scratch.expert_out[..cnt * d],
            );

            scatter_axpy_rows(
                fp32_tier,
                d,
                toks,
                wts,
                &scratch.expert_out[..cnt * d],
                &mut out[..t * d],
            );
        }
    }

    /// Fused pre-quantized `W8/u7` MoE FFN accumulating directly into residual `h_buf[T, d_model]`:
    /// `h_buf += shared(x_u7) + Σ_{i in top_k(router(x_fp32))} p_i * expert_i(x_u7)`.
    ///
    /// Eliminates redundant `norm2` quantization reread and the separate `ffn_out` write +
    /// `add_inplace` residual pass, with **0 steady-state heap allocations** and **0 ULP bit-exact**
    /// parity across all 4 `VnniBackend`s (`Scalar == AVX2 == AVX-VNNI == AVX512-VNNI`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_add_residual_prequant(
        &self,
        x_fp32: &[f32],
        x_u7: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
        entity_mask: Option<&[f32]>,
        h_buf: &mut [f32],
        expert_counts_out: Option<&mut [u64]>,
        scratch: &mut CpuV4MoeScratch,
    ) {
        let d = self.d_model;
        assert!(
            x_fp32.len().is_multiple_of(d),
            "x_fp32 len must be a multiple of d_model"
        );
        let t = x_fp32.len() / d;
        let d_pad4 = self.shared.gate_up.k_pad4;
        assert!(h_buf.len() >= t * d, "h_buf buffer too short");
        assert!(
            x_u7.len() >= t * d_pad4 && x_scales.len() >= t && x_mins.len() >= t,
            "pre-quantized u7 activation buffer too short"
        );
        if let Some(m) = entity_mask {
            assert_eq!(m.len(), t, "entity_mask len mismatch");
        }
        if t == 0 {
            if let Some(c) = expert_counts_out {
                c.fill(0);
            }
            return;
        }

        let k = self.num_routed_experts;
        let top_k = self.top_k;
        let backend = self.backend;
        let fp32_tier = self.fp32_tier;
        scratch.ensure_capacity(t, d, k, top_k, self.shared_d_ff, self.expert_d_ff);

        route_tokens(
            fp32_tier,
            t,
            d,
            k,
            self.k_pad16,
            top_k,
            x_fp32,
            entity_mask,
            self.router_w.as_slice(),
            self.router_bias.as_slice(),
            &self.routing_bias,
            expert_counts_out,
            scratch,
        );

        // Shared expert fused directly into residual `h_buf[..t * d]`
        let s_ff = self.shared_d_ff;
        let s_ff_pad4 = self.shared.down.k_pad4;
        gemm_w8u7(
            backend,
            t,
            &self.shared.gate_up,
            &x_u7[..t * d_pad4],
            &x_scales[..t],
            &x_mins[..t],
            None,
            &mut scratch.shared_gate_up[..t * 2 * s_ff],
        );
        swiglu_batch_u7(
            fp32_tier,
            backend,
            t,
            s_ff,
            s_ff_pad4,
            &scratch.shared_gate_up[..t * 2 * s_ff],
            &mut scratch.swiglu_row[..s_ff],
            &mut scratch.act_u7[..t * s_ff_pad4],
            &mut scratch.act_scales[..t],
            &mut scratch.act_mins[..t],
        );
        gemm_w8u7_add_residual(
            backend,
            t,
            &self.shared.down,
            &scratch.act_u7[..t * s_ff_pad4],
            &scratch.act_scales[..t],
            &scratch.act_mins[..t],
            None,
            &mut h_buf[..t * d],
        );

        // Routed experts in strictly ascending index order `0..K`, scattering directly into `h_buf`
        let e_ff = self.expert_d_ff;
        let e_ff_pad4 = self.routed[0].down.k_pad4;
        for (e, expert) in self.routed.iter().enumerate() {
            let start = scratch.expert_offsets[e];
            let end = scratch.expert_offsets[e + 1];
            let cnt = end - start;
            if cnt == 0 {
                continue;
            }
            let toks = &scratch.sorted_tokens[start..end];
            let wts = &scratch.sorted_weights[start..end];

            if cnt == 1 {
                let ti = toks[0] as usize;
                gemm_w8u7(
                    backend,
                    1,
                    &expert.gate_up,
                    &x_u7[ti * d_pad4..(ti + 1) * d_pad4],
                    &x_scales[ti..ti + 1],
                    &x_mins[ti..ti + 1],
                    None,
                    &mut scratch.expert_gate_up[..2 * e_ff],
                );
            } else {
                let ein_u7 = &mut scratch.expert_in_u7[..cnt * d_pad4];
                let ein_sc = &mut scratch.expert_in_scales[..cnt];
                let ein_mn = &mut scratch.expert_in_mins[..cnt];
                for (i, &tok) in toks.iter().enumerate() {
                    let ti = tok as usize;
                    let s = ti * d_pad4;
                    ein_u7[i * d_pad4..(i + 1) * d_pad4].copy_from_slice(&x_u7[s..s + d_pad4]);
                    ein_sc[i] = x_scales[ti];
                    ein_mn[i] = x_mins[ti];
                }

                gemm_w8u7(
                    backend,
                    cnt,
                    &expert.gate_up,
                    ein_u7,
                    ein_sc,
                    ein_mn,
                    None,
                    &mut scratch.expert_gate_up[..cnt * 2 * e_ff],
                );
            }

            swiglu_batch_u7(
                fp32_tier,
                backend,
                cnt,
                e_ff,
                e_ff_pad4,
                &scratch.expert_gate_up[..cnt * 2 * e_ff],
                &mut scratch.swiglu_row[..e_ff],
                &mut scratch.act_u7[..cnt * e_ff_pad4],
                &mut scratch.act_scales[..cnt],
                &mut scratch.act_mins[..cnt],
            );
            gemm_w8u7(
                backend,
                cnt,
                &expert.down,
                &scratch.act_u7[..cnt * e_ff_pad4],
                &scratch.act_scales[..cnt],
                &scratch.act_mins[..cnt],
                None,
                &mut scratch.expert_out[..cnt * d],
            );

            scatter_axpy_rows(
                fp32_tier,
                d,
                toks,
                wts,
                &scratch.expert_out[..cnt * d],
                &mut h_buf[..t * d],
            );
        }
    }
}

#[derive(Debug, Clone)]
struct PackedW4Expert {
    gate_up: PackedW4Group32Matrix,
    down: PackedW4Group32Matrix,
}

/// Zero-allocation native `W4Group32 / u7` CPU Sparse SwiGLU MoE FFN (FP32 router + native 4-bit
/// per-32-group `PackedW4Group32Matrix` experts).
///
/// Quantizes input `x[T, d_model]` to `(u7, scale, min, neg_gsum_x8)` **once** per forward pass
/// and shares those pre-quantized rows + group sums across the shared expert and all routed
/// experts, accumulating routed experts in strictly ascending `0..K` index order for **0 ULP
/// bit-exact** parity across all 4 `VnniBackend`s (`Scalar == AVX2 == AVX-VNNI == AVX512-VNNI`).
#[derive(Debug, Clone)]
pub struct CpuV4W4MoeFfn {
    d_model: usize,
    num_routed_experts: usize,
    k_pad16: usize,
    top_k: usize,
    shared_d_ff: usize,
    expert_d_ff: usize,
    bias_update_rate: f32,
    router_w: AlignedBuf,
    router_bias: AlignedBuf,
    routing_bias: Vec<f32>,
    shared: PackedW4Expert,
    routed: Vec<PackedW4Expert>,
    backend: VnniBackend,
    fp32_tier: SimdTier,
}

impl CpuV4W4MoeFfn {
    /// Fallibly quantizes a `CpuV4MoeFfn` into native `W4Group32 / u7` expert panels while keeping
    /// the router weights, router bias, and load-balancing `routing_bias` in exact FP32. Returns
    /// `Err` if any router/expert weight is non-finite or overflows the FP16 per-32-group scale.
    pub fn try_from_fp32(src: &CpuV4MoeFfn) -> Result<Self, String> {
        let d = src.d_model;
        check_finite_slice(src.router_w.as_slice(), "router_w")?;
        check_finite_slice(&src.router_bias.as_slice()[..src.num_routed_experts], "router_bias")?;
        check_finite_slice(&src.routing_bias, "routing_bias")?;

        let shared_gu = unpack_matrix_o64(src.shared.gate_up_w.as_slice(), d, 2 * src.shared_d_ff);
        let shared_dn = unpack_matrix_o64(src.shared.down_w.as_slice(), src.shared_d_ff, d);
        let shared = PackedW4Expert {
            gate_up: PackedW4Group32Matrix::try_from_f32(&shared_gu, d, 2 * src.shared_d_ff)
                .map_err(String::from)?,
            down: PackedW4Group32Matrix::try_from_f32(&shared_dn, src.shared_d_ff, d)
                .map_err(String::from)?,
        };
        let routed = src
            .routed
            .iter()
            .map(|e| -> Result<PackedW4Expert, String> {
                let gu = unpack_matrix_o64(e.gate_up_w.as_slice(), d, 2 * src.expert_d_ff);
                let dn = unpack_matrix_o64(e.down_w.as_slice(), src.expert_d_ff, d);
                Ok(PackedW4Expert {
                    gate_up: PackedW4Group32Matrix::try_from_f32(&gu, d, 2 * src.expert_d_ff)
                        .map_err(String::from)?,
                    down: PackedW4Group32Matrix::try_from_f32(&dn, src.expert_d_ff, d)
                        .map_err(String::from)?,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            d_model: src.d_model,
            num_routed_experts: src.num_routed_experts,
            k_pad16: src.k_pad16,
            top_k: src.top_k,
            shared_d_ff: src.shared_d_ff,
            expert_d_ff: src.expert_d_ff,
            bias_update_rate: src.bias_update_rate,
            router_w: src.router_w.clone(),
            router_bias: src.router_bias.clone(),
            routing_bias: src.routing_bias.clone(),
            shared,
            routed,
            backend: active_vnni_backend(),
            fp32_tier: src.tier,
        })
    }

    /// Quantizes a `CpuV4MoeFfn` into native `W4Group32 / u7` expert panels while keeping the
    /// router weights, router bias, and load-balancing `routing_bias` in exact FP32.
    pub fn from_fp32(src: &CpuV4MoeFfn) -> Self {
        Self::try_from_fp32(src)
            .unwrap_or_else(|err| panic!("CpuV4W4MoeFfn::from_fp32: {err}"))
    }

    /// Loads a `.cbin` v6 FFN-only MoE checkpoint and quantizes expert weights straight to native
    /// `W4Group32`.
    pub fn load_cbin_v6(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        let fp32 = CpuV4MoeFfn::load_cbin_v6(path, expected_schema_hash)?;
        Self::try_from_fp32(&fp32).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    #[inline]
    pub fn with_backend(mut self, backend: VnniBackend) -> Self {
        backend.assert_supported();
        self.backend = backend;
        self
    }

    #[inline]
    pub const fn backend(&self) -> VnniBackend {
        self.backend
    }

    #[inline]
    pub fn with_fp32_tier(mut self, tier: SimdTier) -> Self {
        tier.assert_supported();
        self.fp32_tier = tier;
        self
    }

    #[inline]
    pub const fn fp32_tier(&self) -> SimdTier {
        self.fp32_tier
    }

    #[inline]
    pub const fn d_model(&self) -> usize {
        self.d_model
    }

    #[inline]
    pub const fn num_routed_experts(&self) -> usize {
        self.num_routed_experts
    }

    #[inline]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    #[inline]
    pub const fn shared_d_ff(&self) -> usize {
        self.shared_d_ff
    }

    #[inline]
    pub const fn expert_d_ff(&self) -> usize {
        self.expert_d_ff
    }

    #[inline]
    pub const fn bias_update_rate(&self) -> f32 {
        self.bias_update_rate
    }

    #[inline]
    pub fn routing_bias(&self) -> &[f32] {
        &self.routing_bias
    }

    #[inline]
    pub fn routing_bias_mut(&mut self) -> &mut [f32] {
        &mut self.routing_bias
    }

    #[inline]
    pub fn apply_routing_bias_update(&mut self, expert_counts: &[u64]) {
        update_routing_bias(&mut self.routing_bias, expert_counts, self.bias_update_rate);
    }

    /// Resident heap bytes held by all quantized W4 expert weight matrices (excluding FP32 router).
    #[inline]
    pub fn weight_matrix_bytes(&self) -> usize {
        let mut total = self.shared.gate_up.resident_bytes() + self.shared.down.resident_bytes();
        for e in &self.routed {
            total += e.gate_up.resident_bytes() + e.down.resident_bytes();
        }
        total
    }

    /// Total resident heap bytes held by this native W4 MoE FFN (FP32 router + W4 experts).
    #[inline]
    pub fn resident_bytes(&self) -> usize {
        let router_bytes = (self.router_w.as_slice().len()
            + self.router_bias.as_slice().len()
            + self.routing_bias.len())
            * 4;
        router_bytes + self.weight_matrix_bytes()
    }

    /// Executes native `W4Group32 / u7` MoE FFN with **0 steady-state heap allocations** and
    /// **0 ULP bit-exact** parity across all 4 `VnniBackend`s (`Scalar == AVX2 == AVX-VNNI == AVX512-VNNI`).
    pub fn forward(
        &self,
        x: &[f32],
        entity_mask: Option<&[f32]>,
        out: &mut [f32],
        expert_counts_out: Option<&mut [u64]>,
        scratch: &mut CpuV4W4MoeScratch,
    ) {
        let d = self.d_model;
        assert!(x.len().is_multiple_of(d), "x len must be a multiple of d_model");
        let t = x.len() / d;
        assert!(out.len() >= t * d, "out buffer too short");
        if let Some(m) = entity_mask {
            assert_eq!(m.len(), t, "entity_mask len mismatch");
        }
        if t == 0 {
            if let Some(c) = expert_counts_out {
                c.fill(0);
            }
            return;
        }

        let k = self.num_routed_experts;
        let top_k = self.top_k;
        let backend = self.backend;
        let fp32_tier = self.fp32_tier;
        let d_pad32 = self.shared.gate_up.k_pad32();
        let d_groups = self.shared.gate_up.n_groups();
        scratch.ensure_capacity(t, d, k, top_k, self.shared_d_ff, self.expert_d_ff);

        route_tokens(
            fp32_tier,
            t,
            d,
            k,
            self.k_pad16,
            top_k,
            x,
            entity_mask,
            self.router_w.as_slice(),
            self.router_bias.as_slice(),
            &self.routing_bias,
            expert_counts_out,
            &mut scratch.moe,
        );

        // Quantize x[t, d] -> (u7, scale, min, neg_gsum_x8) ONCE for shared + all routed experts.
        quantize_activations_u7_gsum(
            backend,
            t,
            d,
            x,
            &mut scratch.x_u7_pad32[..t * d_pad32],
            &mut scratch.moe.x_scales[..t],
            &mut scratch.moe.x_mins[..t],
            &mut scratch.x_neg_gsum[..t * d_groups],
        );

        // Shared expert directly into `out[..t * d]`
        let s_ff = self.shared_d_ff;
        let s_ff_pad32 = self.shared.down.k_pad32();
        let s_ff_groups = self.shared.down.n_groups();
        gemm_w4u7_gsum(
            backend,
            t,
            &self.shared.gate_up,
            &scratch.x_u7_pad32[..t * d_pad32],
            &scratch.moe.x_scales[..t],
            &scratch.moe.x_mins[..t],
            &scratch.x_neg_gsum[..t * d_groups],
            None,
            &mut scratch.moe.shared_gate_up[..t * 2 * s_ff],
        );
        swiglu_batch_u7_gsum(
            fp32_tier,
            backend,
            t,
            s_ff,
            s_ff_pad32,
            &scratch.moe.shared_gate_up[..t * 2 * s_ff],
            &mut scratch.moe.swiglu_row[..s_ff],
            &mut scratch.act_u7_pad32[..t * s_ff_pad32],
            &mut scratch.moe.act_scales[..t],
            &mut scratch.moe.act_mins[..t],
            &mut scratch.act_neg_gsum[..t * s_ff_groups],
        );
        gemm_w4u7_gsum(
            backend,
            t,
            &self.shared.down,
            &scratch.act_u7_pad32[..t * s_ff_pad32],
            &scratch.moe.act_scales[..t],
            &scratch.moe.act_mins[..t],
            &scratch.act_neg_gsum[..t * s_ff_groups],
            None,
            &mut out[..t * d],
        );

        // Routed experts in strictly ascending index order `0..K`
        let e_ff = self.expert_d_ff;
        let e_ff_pad32 = self.routed[0].down.k_pad32();
        let e_ff_groups = self.routed[0].down.n_groups();
        for (e, expert) in self.routed.iter().enumerate() {
            let start = scratch.moe.expert_offsets[e];
            let end = scratch.moe.expert_offsets[e + 1];
            let cnt = end - start;
            if cnt == 0 {
                continue;
            }
            let toks = &scratch.moe.sorted_tokens[start..end];
            let wts = &scratch.moe.sorted_weights[start..end];

            if cnt == 1 {
                // Zero-copy fast path for single-token expert assignment (incl. final-layer H[0] pruning).
                let ti = toks[0] as usize;
                gemm_w4u7_gsum(
                    backend,
                    1,
                    &expert.gate_up,
                    &scratch.x_u7_pad32[ti * d_pad32..(ti + 1) * d_pad32],
                    &scratch.moe.x_scales[ti..ti + 1],
                    &scratch.moe.x_mins[ti..ti + 1],
                    &scratch.x_neg_gsum[ti * d_groups..(ti + 1) * d_groups],
                    None,
                    &mut scratch.moe.expert_gate_up[..2 * e_ff],
                );
            } else {
                // Gather pre-quantized u7 rows + (scale, min) + neg_gsum_x8 into contiguous buffers.
                let ein_u7 = &mut scratch.expert_in_u7_pad32[..cnt * d_pad32];
                let ein_sc = &mut scratch.moe.expert_in_scales[..cnt];
                let ein_mn = &mut scratch.moe.expert_in_mins[..cnt];
                let ein_gs = &mut scratch.expert_in_neg_gsum[..cnt * d_groups];
                let x_u7 = &scratch.x_u7_pad32[..t * d_pad32];
                let x_sc = &scratch.moe.x_scales[..t];
                let x_mn = &scratch.moe.x_mins[..t];
                let x_gs = &scratch.x_neg_gsum[..t * d_groups];
                for (i, &tok) in toks.iter().enumerate() {
                    let ti = tok as usize;
                    let s = ti * d_pad32;
                    ein_u7[i * d_pad32..(i + 1) * d_pad32].copy_from_slice(&x_u7[s..s + d_pad32]);
                    ein_sc[i] = x_sc[ti];
                    ein_mn[i] = x_mn[ti];
                    let gs = ti * d_groups;
                    ein_gs[i * d_groups..(i + 1) * d_groups]
                        .copy_from_slice(&x_gs[gs..gs + d_groups]);
                }

                gemm_w4u7_gsum(
                    backend,
                    cnt,
                    &expert.gate_up,
                    ein_u7,
                    ein_sc,
                    ein_mn,
                    ein_gs,
                    None,
                    &mut scratch.moe.expert_gate_up[..cnt * 2 * e_ff],
                );
            }

            swiglu_batch_u7_gsum(
                fp32_tier,
                backend,
                cnt,
                e_ff,
                e_ff_pad32,
                &scratch.moe.expert_gate_up[..cnt * 2 * e_ff],
                &mut scratch.moe.swiglu_row[..e_ff],
                &mut scratch.act_u7_pad32[..cnt * e_ff_pad32],
                &mut scratch.moe.act_scales[..cnt],
                &mut scratch.moe.act_mins[..cnt],
                &mut scratch.act_neg_gsum[..cnt * e_ff_groups],
            );
            gemm_w4u7_gsum(
                backend,
                cnt,
                &expert.down,
                &scratch.act_u7_pad32[..cnt * e_ff_pad32],
                &scratch.moe.act_scales[..cnt],
                &scratch.moe.act_mins[..cnt],
                &scratch.act_neg_gsum[..cnt * e_ff_groups],
                None,
                &mut scratch.moe.expert_out[..cnt * d],
            );

            scatter_axpy_rows(
                fp32_tier,
                d,
                toks,
                wts,
                &scratch.moe.expert_out[..cnt * d],
                &mut out[..t * d],
            );
        }
    }

    /// Fused pre-quantized native `W4Group32 / u7` MoE FFN accumulating directly into residual
    /// `h_buf[T, d_model]`:
    /// `h_buf += shared(x_u7) + Σ_{i in top_k(router(x_fp32))} p_i * expert_i(x_u7)`.
    ///
    /// Eliminates redundant `norm2` quantization reread and the separate `ffn_out` write +
    /// `add_inplace` residual pass, with **0 steady-state heap allocations** and **0 ULP bit-exact**
    /// parity across all 4 `VnniBackend`s (`Scalar == AVX2 == AVX-VNNI == AVX512-VNNI`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_add_residual_prequant(
        &self,
        x_fp32: &[f32],
        x_u7: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
        x_neg_gsum: &[i32],
        entity_mask: Option<&[f32]>,
        h_buf: &mut [f32],
        expert_counts_out: Option<&mut [u64]>,
        scratch: &mut CpuV4W4MoeScratch,
    ) {
        let d = self.d_model;
        assert!(
            x_fp32.len().is_multiple_of(d),
            "x_fp32 len must be a multiple of d_model"
        );
        let t = x_fp32.len() / d;
        let d_pad32 = self.shared.gate_up.k_pad32();
        let d_groups = self.shared.gate_up.n_groups();
        assert!(h_buf.len() >= t * d, "h_buf buffer too short");
        assert!(
            x_u7.len() >= t * d_pad32
                && x_scales.len() >= t
                && x_mins.len() >= t
                && x_neg_gsum.len() >= t * d_groups,
            "pre-quantized u7+gsum activation buffer too short"
        );
        if let Some(m) = entity_mask {
            assert_eq!(m.len(), t, "entity_mask len mismatch");
        }
        if t == 0 {
            if let Some(c) = expert_counts_out {
                c.fill(0);
            }
            return;
        }

        let k = self.num_routed_experts;
        let top_k = self.top_k;
        let backend = self.backend;
        let fp32_tier = self.fp32_tier;
        scratch.ensure_capacity(t, d, k, top_k, self.shared_d_ff, self.expert_d_ff);

        route_tokens(
            fp32_tier,
            t,
            d,
            k,
            self.k_pad16,
            top_k,
            x_fp32,
            entity_mask,
            self.router_w.as_slice(),
            self.router_bias.as_slice(),
            &self.routing_bias,
            expert_counts_out,
            &mut scratch.moe,
        );

        // Shared expert fused directly into residual `h_buf[..t * d]`
        let s_ff = self.shared_d_ff;
        let s_ff_pad32 = self.shared.down.k_pad32();
        let s_ff_groups = self.shared.down.n_groups();
        gemm_w4u7_gsum(
            backend,
            t,
            &self.shared.gate_up,
            &x_u7[..t * d_pad32],
            &x_scales[..t],
            &x_mins[..t],
            &x_neg_gsum[..t * d_groups],
            None,
            &mut scratch.moe.shared_gate_up[..t * 2 * s_ff],
        );
        swiglu_batch_u7_gsum(
            fp32_tier,
            backend,
            t,
            s_ff,
            s_ff_pad32,
            &scratch.moe.shared_gate_up[..t * 2 * s_ff],
            &mut scratch.moe.swiglu_row[..s_ff],
            &mut scratch.act_u7_pad32[..t * s_ff_pad32],
            &mut scratch.moe.act_scales[..t],
            &mut scratch.moe.act_mins[..t],
            &mut scratch.act_neg_gsum[..t * s_ff_groups],
        );
        gemm_w4u7_add_residual_gsum(
            backend,
            t,
            &self.shared.down,
            &scratch.act_u7_pad32[..t * s_ff_pad32],
            &scratch.moe.act_scales[..t],
            &scratch.moe.act_mins[..t],
            &scratch.act_neg_gsum[..t * s_ff_groups],
            None,
            &mut h_buf[..t * d],
        );

        // Routed experts in strictly ascending index order `0..K`, scattering directly into `h_buf`
        let e_ff = self.expert_d_ff;
        let e_ff_pad32 = self.routed[0].down.k_pad32();
        let e_ff_groups = self.routed[0].down.n_groups();
        for (e, expert) in self.routed.iter().enumerate() {
            let start = scratch.moe.expert_offsets[e];
            let end = scratch.moe.expert_offsets[e + 1];
            let cnt = end - start;
            if cnt == 0 {
                continue;
            }
            let toks = &scratch.moe.sorted_tokens[start..end];
            let wts = &scratch.moe.sorted_weights[start..end];

            if cnt == 1 {
                let ti = toks[0] as usize;
                gemm_w4u7_gsum(
                    backend,
                    1,
                    &expert.gate_up,
                    &x_u7[ti * d_pad32..(ti + 1) * d_pad32],
                    &x_scales[ti..ti + 1],
                    &x_mins[ti..ti + 1],
                    &x_neg_gsum[ti * d_groups..(ti + 1) * d_groups],
                    None,
                    &mut scratch.moe.expert_gate_up[..2 * e_ff],
                );
            } else {
                let ein_u7 = &mut scratch.expert_in_u7_pad32[..cnt * d_pad32];
                let ein_sc = &mut scratch.moe.expert_in_scales[..cnt];
                let ein_mn = &mut scratch.moe.expert_in_mins[..cnt];
                let ein_gs = &mut scratch.expert_in_neg_gsum[..cnt * d_groups];
                for (i, &tok) in toks.iter().enumerate() {
                    let ti = tok as usize;
                    let s = ti * d_pad32;
                    ein_u7[i * d_pad32..(i + 1) * d_pad32].copy_from_slice(&x_u7[s..s + d_pad32]);
                    ein_sc[i] = x_scales[ti];
                    ein_mn[i] = x_mins[ti];
                    let gs = ti * d_groups;
                    ein_gs[i * d_groups..(i + 1) * d_groups]
                        .copy_from_slice(&x_neg_gsum[gs..gs + d_groups]);
                }

                gemm_w4u7_gsum(
                    backend,
                    cnt,
                    &expert.gate_up,
                    ein_u7,
                    ein_sc,
                    ein_mn,
                    ein_gs,
                    None,
                    &mut scratch.moe.expert_gate_up[..cnt * 2 * e_ff],
                );
            }

            swiglu_batch_u7_gsum(
                fp32_tier,
                backend,
                cnt,
                e_ff,
                e_ff_pad32,
                &scratch.moe.expert_gate_up[..cnt * 2 * e_ff],
                &mut scratch.moe.swiglu_row[..e_ff],
                &mut scratch.act_u7_pad32[..cnt * e_ff_pad32],
                &mut scratch.moe.act_scales[..cnt],
                &mut scratch.moe.act_mins[..cnt],
                &mut scratch.act_neg_gsum[..cnt * e_ff_groups],
            );
            gemm_w4u7_gsum(
                backend,
                cnt,
                &expert.down,
                &scratch.act_u7_pad32[..cnt * e_ff_pad32],
                &scratch.moe.act_scales[..cnt],
                &scratch.moe.act_mins[..cnt],
                &scratch.act_neg_gsum[..cnt * e_ff_groups],
                None,
                &mut scratch.moe.expert_out[..cnt * d],
            );

            scatter_axpy_rows(
                fp32_tier,
                d,
                toks,
                wts,
                &scratch.moe.expert_out[..cnt * d],
                &mut h_buf[..t * d],
            );
        }
    }

    fn write_w4_payload_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let d = self.d_model;
        let k = self.num_routed_experts;
        let rw = unpack_router_w(self.router_w.as_slice(), d, k, self.k_pad16);
        for &v in &rw {
            w.write_all(&v.to_le_bytes())?;
        }
        for &v in &self.router_bias.as_slice()[..k] {
            w.write_all(&v.to_le_bytes())?;
        }
        for &v in &self.routing_bias[..k] {
            w.write_all(&v.to_le_bytes())?;
        }
        write_w4_group32_matrix(w, &self.shared.gate_up)?;
        write_w4_group32_matrix(w, &self.shared.down)?;
        for e in &self.routed {
            write_w4_group32_matrix(w, &e.gate_up)?;
            write_w4_group32_matrix(w, &e.down)?;
        }
        Ok(())
    }

    fn read_w4_payload_from<R: Read>(
        r: &mut R,
        d_model: usize,
        num_routed_experts: usize,
        top_k: usize,
        shared_d_ff: usize,
        expert_d_ff: usize,
        bias_update_rate: f32,
    ) -> io::Result<Self> {
        let k = num_routed_experts;
        let k_pad16 = k.div_ceil(16) * 16;
        let router_w_raw = read_finite_f32_vec(r, d_model * k, "v6 W4 MoE router_w")?;
        let router_bias_raw = read_finite_f32_vec(r, k, "v6 W4 MoE router_bias")?;
        let routing_bias = read_finite_f32_vec(r, k, "v6 W4 MoE routing_bias")?;

        let shared = PackedW4Expert {
            gate_up: PackedW4Group32Matrix::read_cbin_v5_w4_group32(r, d_model, 2 * shared_d_ff)?,
            down: PackedW4Group32Matrix::read_cbin_v5_w4_group32(r, shared_d_ff, d_model)?,
        };
        let mut routed = Vec::with_capacity(k);
        for _ in 0..k {
            let gate_up =
                PackedW4Group32Matrix::read_cbin_v5_w4_group32(r, d_model, 2 * expert_d_ff)?;
            let down = PackedW4Group32Matrix::read_cbin_v5_w4_group32(r, expert_d_ff, d_model)?;
            routed.push(PackedW4Expert { gate_up, down });
        }

        let mut rb_pad = vec![0.0f32; k_pad16];
        rb_pad[..k].copy_from_slice(&router_bias_raw);

        Ok(Self {
            d_model,
            num_routed_experts: k,
            k_pad16,
            top_k,
            shared_d_ff,
            expert_d_ff,
            bias_update_rate,
            router_w: pack_router_w(&router_w_raw, d_model, k, k_pad16),
            router_bias: AlignedBuf::from_slice_padded(&rb_pad),
            routing_bias,
            shared,
            routed,
            backend: active_vnni_backend(),
            fp32_tier: simd::active_tier(),
        })
    }
}

/// Parsed `.cbin` v6 MoE checkpoint header (`CBIN_V6_MOE_VERSION = 6`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbinV6MoeHeader {
    pub version: u32,
    pub routing_version: u32,
    pub d_model: u32,
    pub num_routed_experts: u32,
    pub top_k: u32,
    pub shared_d_ff: u32,
    pub expert_d_ff: u32,
    pub bias_update_rate: f32,
    pub schema_hash: u64,
    pub payload_bytes: u64,
}

fn cbin_v6_moe_payload_bytes(
    d_model: usize,
    k: usize,
    shared_d_ff: usize,
    expert_d_ff: usize,
) -> Option<u64> {
    let d = d_model as u64;
    let ku = k as u64;
    let sff = shared_d_ff as u64;
    let eff = expert_d_ff as u64;
    let router_elems = d.checked_mul(ku)?.checked_add(ku)?.checked_add(ku)?;
    let shared_elems = d.checked_mul(3)?.checked_mul(sff)?;
    let routed_elems = ku.checked_mul(d.checked_mul(3)?.checked_mul(eff)?)?;
    let float_bytes = router_elems
        .checked_add(shared_elems)?
        .checked_add(routed_elems)?
        .checked_mul(4)?;
    let tag_bytes = ku.checked_mul(4)?;
    float_bytes.checked_add(tag_bytes)
}

fn read_v6_moe_header_from<R: Read>(r: &mut R) -> io::Result<CbinV6MoeHeader> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if magic != CBIN_V6_MOE_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid .cbin v6 MoE magic header (expected CBIN)",
        ));
    }
    let read_u32 = |r: &mut R| -> io::Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    let read_u64 = |r: &mut R| -> io::Result<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    };
    let read_f32 = |r: &mut R| -> io::Result<f32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(f32::from_le_bytes(b))
    };

    let version = read_u32(r)?;
    if version != CBIN_V6_MOE_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported .cbin v6 MoE version {version}, expected {CBIN_V6_MOE_VERSION}"),
        ));
    }
    let routing_version = read_u32(r)?;
    if routing_version != CBIN_V6_MOE_ROUTING_DSV3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "unsupported .cbin v6 MoE routing_version {routing_version}, expected {CBIN_V6_MOE_ROUTING_DSV3}"
            ),
        ));
    }

    let d_model = read_u32(r)?;
    let num_routed_experts = read_u32(r)?;
    let top_k = read_u32(r)?;
    let shared_d_ff = read_u32(r)?;
    let expert_d_ff = read_u32(r)?;
    let bias_update_rate = read_f32(r)?;
    let schema_hash = read_u64(r)?;
    let payload_bytes = read_u64(r)?;

    validate_moe_dims(
        d_model as usize,
        num_routed_experts as usize,
        top_k as usize,
        shared_d_ff as usize,
        expert_d_ff as usize,
        bias_update_rate,
    )
    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let expected_bytes = cbin_v6_moe_payload_bytes(
        d_model as usize,
        num_routed_experts as usize,
        shared_d_ff as usize,
        expert_d_ff as usize,
    )
    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "v6 payload size overflow"))?;
    if payload_bytes != expected_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "v6 MoE payload_bytes mismatch: header={payload_bytes}, expected={expected_bytes}"
            ),
        ));
    }

    Ok(CbinV6MoeHeader {
        version,
        routing_version,
        d_model,
        num_routed_experts,
        top_k,
        shared_d_ff,
        expert_d_ff,
        bias_update_rate,
        schema_hash,
        payload_bytes,
    })
}

/// Inspects `.cbin` v6 MoE header metadata without reading expert weights.
pub fn read_cbin_v6_moe_header(path: impl AsRef<Path>) -> io::Result<CbinV6MoeHeader> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    read_v6_moe_header_from(&mut r)
}

// ---------------------------------------------------------------------------
// Full-Trunk Sparse MoE Transformer: CpuV4MoeNet (FP32) & CpuV4VnniMoeNet (W8/u7)
// + Self-Validating .cbin v6 Full-Model Serialization (CBIN_V6_MOE_NET_MAGIC)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub(crate) struct V4MoeTrunkLayerLayout {
    pub(crate) norm1: VecSlice,
    pub(crate) qkv: MatrixSlice,
    pub(crate) o_proj: MatrixSlice,
    pub(crate) norm2: VecSlice,
}

/// Canonical flat layout for all non-FFN trunk & head weights of a full-trunk MoE model
/// (mirrors `V4WeightLayout` with each layer's dense `gate_up`/`down` omitted).
#[derive(Debug, Clone)]
pub(crate) struct V4MoeTrunkLayout {
    pub(crate) enc_proj: MatrixSlice,
    pub(crate) film_proj: Option<LinearSlice>,
    pub(crate) pair_table: VecSlice,
    pub(crate) layers: Vec<V4MoeTrunkLayerLayout>,
    pub(crate) final_norm: VecSlice,
    pub(crate) val_fc1: LinearSlice,
    pub(crate) val_fc2: LinearSlice,
    pub(crate) act_proj: LinearSlice,
    pub(crate) actor_proj: MatrixSlice,
    pub(crate) target_proj: MatrixSlice,
    pub(crate) pol_k: MatrixSlice,
    pub(crate) pol_v: MatrixSlice,
    pub(crate) pol_o: LinearSlice,
    pub(crate) pol_fc1: LinearSlice,
    pub(crate) pol_fc2: LinearSlice,
    pub(crate) pair_table_dyn: Option<VecSlice>,
    pub(crate) smolgen_projs: Vec<LinearSlice>,
    pub(crate) total_trunk_params: usize,
}

impl V4MoeTrunkLayout {
    pub(crate) fn compute(cfg: &V4Config) -> Self {
        let mut cursor = 0usize;
        let alloc_mat = |c: &mut usize, d_in: usize, d_out: usize| {
            let sl = MatrixSlice {
                w_off: *c,
                d_in,
                d_out,
            };
            *c += d_in * d_out;
            sl
        };
        let alloc_lin = |c: &mut usize, d_in: usize, d_out: usize| {
            let w_off = *c;
            *c += d_in * d_out;
            let b_off = *c;
            *c += d_out;
            LinearSlice {
                w_off,
                b_off,
                d_in,
                d_out,
            }
        };
        let alloc_vec = |c: &mut usize, len: usize| {
            let sl = VecSlice { off: *c, len };
            *c += len;
            sl
        };

        let d = cfg.d_model;
        let d_pol = cfg.d_pol;
        let enc_proj = alloc_mat(&mut cursor, cfg.entity_dim, d);
        let film_proj = (cfg.goal_dim > 0).then(|| alloc_lin(&mut cursor, cfg.goal_dim, cfg.film_out_dim()));
        let pair_table = alloc_vec(&mut cursor, cfg.n_layers * cfg.n_heads * cfg.pair_buckets);

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(V4MoeTrunkLayerLayout {
                norm1: alloc_vec(&mut cursor, d),
                qkv: alloc_mat(&mut cursor, d, 3 * d),
                o_proj: alloc_mat(&mut cursor, d, d),
                norm2: alloc_vec(&mut cursor, d),
            });
        }

        let final_norm = alloc_vec(&mut cursor, d);
        let val_fc1 = alloc_lin(&mut cursor, d, d);
        let val_fc2 = alloc_lin(&mut cursor, d, cfg.val_out_dim());
        let act_proj = alloc_lin(&mut cursor, cfg.action_dim, d_pol);
        let actor_proj = alloc_mat(&mut cursor, d, d_pol);
        let target_proj = alloc_mat(&mut cursor, d, d_pol);
        let pol_k = alloc_mat(&mut cursor, d, d_pol);
        let pol_v = alloc_mat(&mut cursor, d, d_pol);
        let pol_o = alloc_lin(&mut cursor, d_pol, d_pol);
        let pol_fc1 = alloc_lin(&mut cursor, d_pol, d_pol);
        let pol_fc2 = alloc_lin(&mut cursor, d_pol, 2);

        let (pair_table_dyn, smolgen_projs) = if cfg.has_smolgen {
            let ptd = alloc_vec(&mut cursor, cfg.n_layers * cfg.n_heads * cfg.pair_buckets);
            let mut projs = Vec::with_capacity(cfg.n_layers);
            for _ in 0..cfg.n_layers {
                projs.push(alloc_lin(&mut cursor, d, 2 * cfg.n_heads));
            }
            (Some(ptd), projs)
        } else {
            (None, Vec::new())
        };

        Self {
            enc_proj,
            film_proj,
            pair_table,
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
            pair_table_dyn,
            smolgen_projs,
            total_trunk_params: cursor,
        }
    }
}

fn bake_moe_pair_luts(cfg: &V4Config, layout: &V4MoeTrunkLayout, flat: &[f32]) -> Vec<f32> {
    let pt = &flat[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len];
    let mut baked = PairBiasSpec::bake_lut(pt, cfg.n_layers, cfg.n_heads, cfg.pair_buckets);
    if let Some(ptd) = layout.pair_table_dyn {
        let lut2 = PairBiasSpec::bake_lut(
            &flat[ptd.off..ptd.off + ptd.len],
            cfg.n_layers,
            cfg.n_heads,
            cfg.pair_buckets,
        );
        baked.extend_from_slice(&lut2);
    }
    baked
}

/// Reusable zero-allocation scratch workspace for FP32 [`CpuV4MoeNet`].
#[derive(Debug, Clone)]
pub struct CpuV4MoeNetScratch {
    pub v4: CpuV4Scratch,
    pub moe: CpuV4MoeScratch,
}

impl CpuV4MoeNetScratch {
    pub fn for_config(
        cfg: &V4MoeConfig,
        max_entities: usize,
        max_actions: usize,
        trunk_cache_slots: usize,
    ) -> Self {
        Self {
            v4: CpuV4Scratch::for_config(&cfg.base, max_entities, max_actions, trunk_cache_slots),
            moe: CpuV4MoeScratch::for_config(cfg, max_entities.max(1)),
        }
    }

    #[inline]
    pub fn clear_cache(&mut self) {
        self.v4.clear_cache();
    }

    #[inline]
    pub fn active_tokens(&self) -> &[f32] {
        self.v4.active_tokens()
    }

    #[inline]
    pub fn hl_logits(&self) -> &[f32] {
        self.v4.hl_logits()
    }

    #[inline]
    pub fn aux_prob_logits(&self) -> &[f32] {
        self.v4.aux_prob_logits()
    }

    #[inline]
    pub fn aux_scalar_outputs(&self) -> &[f32] {
        self.v4.aux_scalar_outputs()
    }

    #[inline]
    pub fn active_kv_cached(&self) -> bool {
        self.v4.active_kv_cached()
    }
}

/// Reusable zero-allocation scratch workspace for quantized `W8/u7` [`CpuV4VnniMoeNet`].
#[derive(Debug, Clone)]
pub struct CpuV4VnniMoeNetScratch {
    pub vnni: CpuV4VnniScratch,
    pub moe: CpuV4MoeScratch,
}

impl CpuV4VnniMoeNetScratch {
    pub fn for_config(
        cfg: &V4MoeConfig,
        max_entities: usize,
        max_actions: usize,
        trunk_cache_slots: usize,
    ) -> Self {
        Self {
            vnni: CpuV4VnniScratch::for_config(
                &cfg.base,
                max_entities,
                max_actions,
                trunk_cache_slots,
            ),
            moe: CpuV4MoeScratch::for_config(cfg, max_entities.max(1)),
        }
    }

    #[inline]
    pub fn clear_cache(&mut self) {
        self.vnni.clear_cache();
    }

    #[inline]
    pub fn active_tokens(&self) -> &[f32] {
        self.vnni.active_tokens()
    }

    #[inline]
    pub fn hl_logits(&self) -> &[f32] {
        self.vnni.hl_logits()
    }

    #[inline]
    pub fn aux_prob_logits(&self) -> &[f32] {
        self.vnni.v4.aux_prob_logits()
    }

    #[inline]
    pub fn aux_scalar_outputs(&self) -> &[f32] {
        self.vnni.v4.aux_scalar_outputs()
    }

    #[inline]
    pub fn active_kv_cached(&self) -> bool {
        self.vnni.active_kv_cached()
    }
}

/// Reusable zero-allocation scratch workspace for native `W4Group32 / u7` [`CpuV4W4MoeNet`].
#[derive(Debug, Clone)]
pub struct CpuV4W4MoeNetScratch {
    pub w4: CpuV4W4Scratch,
    pub moe: CpuV4W4MoeScratch,
}

impl CpuV4W4MoeNetScratch {
    pub fn for_config(
        cfg: &V4MoeConfig,
        max_entities: usize,
        max_actions: usize,
        trunk_cache_slots: usize,
    ) -> Self {
        Self {
            w4: CpuV4W4Scratch::for_config(
                &cfg.base,
                max_entities,
                max_actions,
                trunk_cache_slots,
            ),
            moe: CpuV4W4MoeScratch::for_config(cfg, max_entities.max(1)),
        }
    }

    #[inline]
    pub fn clear_cache(&mut self) {
        self.w4.clear_cache();
    }

    #[inline]
    pub fn active_tokens(&self) -> &[f32] {
        self.w4.active_tokens()
    }

    #[inline]
    pub fn hl_logits(&self) -> &[f32] {
        self.w4.hl_logits()
    }

    #[inline]
    pub fn aux_prob_logits(&self) -> &[f32] {
        self.w4.v4.aux_prob_logits()
    }

    #[inline]
    pub fn aux_scalar_outputs(&self) -> &[f32] {
        self.w4.v4.aux_scalar_outputs()
    }

    #[inline]
    pub fn active_kv_cached(&self) -> bool {
        self.w4.active_kv_cached()
    }
}

/// Default per-chunk token cap for batched FP32 `CpuV4MoeNet` inference (empirically optimal on Zen-5:
/// yields ~64 tokens/expert for K=8 top-2 while keeping narrow 128-wide expert buffers cache-hot).
pub const DEFAULT_MOE_FP32_BATCH_CHUNK_TOKENS: usize = 256;
/// Default per-chunk token cap for batched `W8/u7` `CpuV4VnniMoeNet` inference (empirically optimal on Zen-5:
/// yields ~64 tokens/expert for K=8 top-2, cutting `M=256` latency by 4–8% vs `128`).
pub const DEFAULT_MOE_VNNI_BATCH_CHUNK_TOKENS: usize = 256;
/// Default per-chunk token cap for batched native `W4Group32 / u7` `CpuV4W4MoeNet` inference.
pub const DEFAULT_MOE_W4_BATCH_CHUNK_TOKENS: usize = 256;

/// Pre-allocated zero-allocation scratch buffers for multi-state batched FP32 [`CpuV4MoeNet`]
/// inference (`forward_trunk_batch` and `eval_batch`).
#[derive(Debug, Clone)]
pub struct CpuV4MoeNetBatchScratch {
    d_model: usize,
    num_routed_experts: usize,
    top_k: usize,
    shared_d_ff: usize,
    expert_d_ff: usize,
    entity_dim: usize,
    goal_dim: usize,
    film_dim: usize,
    val_out_pad: usize,
    max_hd: usize,
    max_batch: usize,
    max_entities_per_state: usize,
    max_total_entities: usize,
    max_chunk_tokens: usize,

    batch_len: usize,
    total_tokens: usize,
    offsets: Vec<usize>,
    chunk_offsets: Vec<usize>,

    entities_batch: Vec<f32>,
    chunk_mask: Vec<f32>,
    chunk_tok0_mask: Vec<f32>,
    goals_batch: Vec<f32>,
    film_batch: Vec<f32>,
    h: Vec<f32>,
    /// Reusable `[chunk_m, d_model]` workspace (`normed` / `attn_ctx`).
    buf_d0: Vec<f32>,
    /// Reusable `[chunk_m, d_model]` workspace (`attn_out` / `ffn_out`).
    buf_d1: Vec<f32>,
    qkv: Vec<f32>,
    moe: CpuV4MoeScratch,

    // Single-state attention workspace reused per state
    attn_kt: Vec<f32>,
    attn_vh: Vec<f32>,
    attn_mask_bias: Vec<f32>,
    attn_probs: Vec<f32>,
    smolgen_g1: Vec<f32>,
    smolgen_g2: Vec<f32>,

    // Batched value head buffers
    val_h0_batch: Vec<f32>,
    val_h_batch: Vec<f32>,
    val_out_batch: Vec<f32>,
}

impl CpuV4MoeNetBatchScratch {
    /// Pre-allocates contiguous buffers for `(max_batch, max_entities_per_state)` so repeated
    /// `forward_trunk_batch` and `eval_batch` calls perform **0 heap allocations**.
    pub fn for_net(net: &CpuV4MoeNet, max_batch: usize, max_entities_per_state: usize) -> Self {
        let cfg = net.config();
        let base = &cfg.base;
        let max_b = max_batch.max(1);
        let max_e = max_entities_per_state.max(1);
        let max_total = max_b * max_e;
        let max_chunk_tokens = DEFAULT_MOE_FP32_BATCH_CHUNK_TOKENS;
        let chunk_tok_cap = max_total.min(max_chunk_tokens).max(max_e);
        let tok_rows = chunk_tok_cap.max(max_b);
        let max_e_pad16 = max_e.div_ceil(16) * 16;

        let d = base.d_model;
        let entity_dim = base.entity_dim;
        let goal_dim = base.goal_dim;
        let film_dim = if goal_dim > 0 { base.film_out_dim() } else { 0 };
        let val_out_pad = net.val_out_pad;
        let max_hd = base.head_dim().max(base.pol_head_dim());

        Self {
            d_model: d,
            num_routed_experts: cfg.num_routed_experts,
            top_k: cfg.top_k,
            shared_d_ff: cfg.shared_d_ff,
            expert_d_ff: cfg.expert_d_ff,
            entity_dim,
            goal_dim,
            film_dim,
            val_out_pad,
            max_hd,
            max_batch: max_b,
            max_entities_per_state: max_e,
            max_total_entities: max_total,
            max_chunk_tokens,
            batch_len: 0,
            total_tokens: 0,
            offsets: vec![0usize; max_b + 1],
            chunk_offsets: vec![0usize; max_b + 1],
            entities_batch: vec![0.0; chunk_tok_cap * entity_dim],
            chunk_mask: vec![1.0; chunk_tok_cap],
            chunk_tok0_mask: vec![1.0; max_b],
            goals_batch: vec![0.0; max_b * goal_dim],
            film_batch: vec![0.0; max_b * film_dim],
            h: vec![0.0; max_total * d],
            buf_d0: vec![0.0; tok_rows * d],
            buf_d1: vec![0.0; tok_rows * d],
            qkv: vec![0.0; chunk_tok_cap * 3 * d],
            moe: CpuV4MoeScratch::for_config(cfg, tok_rows),
            attn_kt: vec![0.0; max_hd * max_e_pad16],
            attn_vh: vec![0.0; max_e * max_hd],
            attn_mask_bias: vec![-1e9; max_e_pad16],
            attn_probs: vec![0.0; 4 * max_e_pad16],
            smolgen_g1: vec![1.0; base.n_heads],
            smolgen_g2: vec![0.0; base.n_heads],
            val_h0_batch: vec![0.0; max_b * d],
            val_h_batch: vec![0.0; max_b * d],
            val_out_batch: vec![0.0; max_b * val_out_pad],
        }
    }

    /// Overrides the internal per-chunk token cap (resizes chunk buffers eagerly for 0 steady-state allocs).
    pub fn with_max_chunk_tokens(mut self, max_chunk_tokens: usize) -> Self {
        self.set_max_chunk_tokens(max_chunk_tokens);
        self
    }

    /// Sets the internal per-chunk token cap (resizes chunk buffers eagerly for 0 steady-state allocs).
    pub fn set_max_chunk_tokens(&mut self, max_chunk_tokens: usize) {
        self.max_chunk_tokens = max_chunk_tokens.max(1);
        let tok_cap = self
            .max_total_entities
            .min(self.max_chunk_tokens)
            .max(self.max_entities_per_state);
        self.ensure_chunk_capacity(self.max_batch, tok_cap, self.max_entities_per_state);
    }

    #[inline]
    pub const fn max_chunk_tokens(&self) -> usize {
        self.max_chunk_tokens
    }

    #[inline]
    pub const fn max_batch(&self) -> usize {
        self.max_batch
    }

    #[inline]
    pub const fn batch_len(&self) -> usize {
        self.batch_len
    }

    /// Token offsets `[0..=batch_len]` populated by `forward_trunk_batch`.
    #[inline]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets[..=self.batch_len]
    }

    /// All concatenated final trunk tokens `[total_tokens * d_model]` from `forward_trunk_batch`.
    #[inline]
    pub fn tokens(&self) -> &[f32] {
        &self.h[..self.total_tokens * self.d_model]
    }

    /// Final trunk tokens `[n_idx * d_model]` for state `idx` from `forward_trunk_batch`.
    #[inline]
    pub fn state_tokens(&self, idx: usize) -> &[f32] {
        let start = self.offsets[idx] * self.d_model;
        let end = self.offsets[idx + 1] * self.d_model;
        &self.h[start..end]
    }

    #[inline]
    fn ensure_chunk_capacity(&mut self, chunk_b: usize, chunk_m: usize, max_n: usize) {
        let d = self.d_model;
        let tok_rows = chunk_m.max(chunk_b);
        let max_n_pad16 = max_n.div_ceil(16) * 16;
        if self.chunk_offsets.len() > chunk_b
            && self.entities_batch.len() >= chunk_m * self.entity_dim
            && self.chunk_mask.len() >= chunk_m
            && self.chunk_tok0_mask.len() >= chunk_b
            && (self.goal_dim == 0 || self.goals_batch.len() >= chunk_b * self.goal_dim)
            && (self.film_dim == 0 || self.film_batch.len() >= chunk_b * self.film_dim)
            && self.buf_d0.len() >= tok_rows * d
            && self.buf_d1.len() >= tok_rows * d
            && self.qkv.len() >= chunk_m * 3 * d
            && self.val_h0_batch.len() >= chunk_b * d
            && self.attn_mask_bias.len() >= max_n_pad16
            && self.attn_probs.len() >= 4 * max_n_pad16
            && self.attn_kt.len() >= self.max_hd * max_n_pad16
            && self.attn_vh.len() >= max_n * self.max_hd
            && self.moe.max_tokens >= tok_rows
        {
            return;
        }
        self.grow_chunk_capacity(chunk_b, chunk_m, max_n);
    }

    #[cold]
    #[inline(never)]
    fn grow_chunk_capacity(&mut self, chunk_b: usize, chunk_m: usize, max_n: usize) {
        let d = self.d_model;
        let tok_rows = chunk_m.max(chunk_b);
        if self.chunk_offsets.len() < chunk_b + 1 {
            self.chunk_offsets.resize(chunk_b + 1, 0);
        }
        if self.entities_batch.len() < chunk_m * self.entity_dim {
            self.entities_batch.resize(chunk_m * self.entity_dim, 0.0);
        }
        if self.chunk_mask.len() < chunk_m {
            self.chunk_mask.resize(chunk_m, 1.0);
        }
        if self.chunk_tok0_mask.len() < chunk_b {
            self.chunk_tok0_mask.resize(chunk_b, 1.0);
        }
        if self.goal_dim > 0 && self.goals_batch.len() < chunk_b * self.goal_dim {
            self.goals_batch.resize(chunk_b * self.goal_dim, 0.0);
        }
        if self.film_dim > 0 && self.film_batch.len() < chunk_b * self.film_dim {
            self.film_batch.resize(chunk_b * self.film_dim, 0.0);
        }
        if self.buf_d0.len() < tok_rows * d {
            self.buf_d0.resize(tok_rows * d, 0.0);
        }
        if self.buf_d1.len() < tok_rows * d {
            self.buf_d1.resize(tok_rows * d, 0.0);
        }
        if self.qkv.len() < chunk_m * 3 * d {
            self.qkv.resize(chunk_m * 3 * d, 0.0);
        }
        if self.val_h0_batch.len() < chunk_b * d {
            self.val_h0_batch.resize(chunk_b * d, 0.0);
            self.val_h_batch.resize(chunk_b * d, 0.0);
            self.val_out_batch.resize(chunk_b * self.val_out_pad, 0.0);
        }
        let max_n_pad16 = max_n.div_ceil(16) * 16;
        if self.attn_mask_bias.len() < max_n_pad16 {
            self.attn_mask_bias.resize(max_n_pad16, -1e9);
        }
        if self.attn_probs.len() < 4 * max_n_pad16 {
            self.attn_probs.resize(4 * max_n_pad16, 0.0);
        }
        if self.attn_kt.len() < self.max_hd * max_n_pad16 {
            self.attn_kt.resize(self.max_hd * max_n_pad16, 0.0);
        }
        if self.attn_vh.len() < max_n * self.max_hd {
            self.attn_vh.resize(max_n * self.max_hd, 0.0);
        }
        self.moe.ensure_capacity(
            tok_rows,
            d,
            self.num_routed_experts,
            self.top_k,
            self.shared_d_ff,
            self.expert_d_ff,
        );
    }
}

/// Pre-allocated zero-allocation scratch buffers for multi-state batched `W8/u7`
/// [`CpuV4VnniMoeNet`] inference (`forward_trunk_batch` and `eval_batch`).
#[derive(Debug, Clone)]
pub struct CpuV4VnniMoeNetBatchScratch {
    d_model: usize,
    num_routed_experts: usize,
    top_k: usize,
    shared_d_ff: usize,
    expert_d_ff: usize,
    goal_dim: usize,
    film_dim: usize,
    val_out_pad: usize,
    max_hd: usize,
    max_k_pad4: usize,
    max_batch: usize,
    max_entities_per_state: usize,
    max_total_entities: usize,
    max_chunk_tokens: usize,

    batch_len: usize,
    total_tokens: usize,
    offsets: Vec<usize>,
    chunk_offsets: Vec<usize>,

    chunk_mask: Vec<f32>,
    chunk_tok0_mask: Vec<f32>,
    goals_batch: Vec<f32>,
    film_batch: Vec<f32>,
    h: Vec<f32>,
    /// Single L1-hot FP32 row reused by fused RMSNorm±FiLM -> u7 quantization.
    norm_row: Vec<f32>,
    qkv: Vec<f32>,
    /// Reusable `[chunk_m, d_model]` workspace (`attn_ctx` / `norm2` FP32 input to MoE FFN).
    buf_d0: Vec<f32>,
    /// Reusable `[chunk_m, d_model]` workspace (`ffn_out` from MoE FFN).
    buf_d1: Vec<f32>,
    moe: CpuV4MoeScratch,

    // Single-state attention workspace reused per state
    attn_kt: Vec<f32>,
    attn_vh: Vec<f32>,
    attn_mask_bias: Vec<f32>,
    attn_probs: Vec<f32>,
    smolgen_g1: Vec<f32>,
    smolgen_g2: Vec<f32>,

    // Batched value head buffers
    val_h0_batch: Vec<f32>,
    val_h_batch: Vec<f32>,
    val_out_batch: Vec<f32>,

    // Quantized u7 activation buffers (enc_proj, film, qkv, o_proj, val_fc1)
    act_u7: Vec<u8>,
    act_scales: Vec<f32>,
    act_mins: Vec<f32>,
}

impl CpuV4VnniMoeNetBatchScratch {
    /// Pre-allocates contiguous FP32 + `u7` buffers for `(max_batch, max_entities_per_state)` so
    /// repeated `forward_trunk_batch` and `eval_batch` calls perform **0 heap allocations**.
    pub fn for_net(net: &CpuV4VnniMoeNet, max_batch: usize, max_entities_per_state: usize) -> Self {
        let cfg = net.config();
        let base = &cfg.base;
        let max_b = max_batch.max(1);
        let max_e = max_entities_per_state.max(1);
        let max_total = max_b * max_e;
        let max_chunk_tokens = DEFAULT_MOE_VNNI_BATCH_CHUNK_TOKENS;
        let chunk_tok_cap = max_total.min(max_chunk_tokens).max(max_e);
        let tok_rows = chunk_tok_cap.max(max_b);
        let max_e_pad16 = max_e.div_ceil(16) * 16;

        let d = base.d_model;
        let goal_dim = base.goal_dim;
        let film_dim = if goal_dim > 0 { base.film_out_dim() } else { 0 };
        let val_out_pad = net.val_out_pad;
        let max_hd = base.head_dim().max(base.pol_head_dim());
        let max_k = d.max(base.entity_dim).max(goal_dim);
        let max_k_pad4 = max_k.div_ceil(4) * 4;

        Self {
            d_model: d,
            num_routed_experts: cfg.num_routed_experts,
            top_k: cfg.top_k,
            shared_d_ff: cfg.shared_d_ff,
            expert_d_ff: cfg.expert_d_ff,
            goal_dim,
            film_dim,
            val_out_pad,
            max_hd,
            max_k_pad4,
            max_batch: max_b,
            max_entities_per_state: max_e,
            max_total_entities: max_total,
            max_chunk_tokens,
            batch_len: 0,
            total_tokens: 0,
            offsets: vec![0usize; max_b + 1],
            chunk_offsets: vec![0usize; max_b + 1],
            chunk_mask: vec![1.0; chunk_tok_cap],
            chunk_tok0_mask: vec![1.0; max_b],
            goals_batch: vec![0.0; max_b * goal_dim],
            film_batch: vec![0.0; max_b * film_dim],
            h: vec![0.0; max_total * d],
            norm_row: vec![0.0; d],
            qkv: vec![0.0; chunk_tok_cap * 3 * d],
            buf_d0: vec![0.0; tok_rows * d],
            buf_d1: vec![0.0; tok_rows * d],
            moe: CpuV4MoeScratch::for_config(cfg, tok_rows),
            attn_kt: vec![0.0; max_hd * max_e_pad16],
            attn_vh: vec![0.0; max_e * max_hd],
            attn_mask_bias: vec![-1e9; max_e_pad16],
            attn_probs: vec![0.0; 4 * max_e_pad16],
            smolgen_g1: vec![1.0; base.n_heads],
            smolgen_g2: vec![0.0; base.n_heads],
            val_h0_batch: vec![0.0; max_b * d],
            val_h_batch: vec![0.0; max_b * d],
            val_out_batch: vec![0.0; max_b * val_out_pad],
            act_u7: vec![0u8; tok_rows * max_k_pad4],
            act_scales: vec![0.0; tok_rows],
            act_mins: vec![0.0; tok_rows],
        }
    }

    /// Overrides the internal per-chunk token cap (resizes chunk buffers eagerly for 0 steady-state allocs).
    pub fn with_max_chunk_tokens(mut self, max_chunk_tokens: usize) -> Self {
        self.set_max_chunk_tokens(max_chunk_tokens);
        self
    }

    /// Sets the internal per-chunk token cap (resizes chunk buffers eagerly for 0 steady-state allocs).
    pub fn set_max_chunk_tokens(&mut self, max_chunk_tokens: usize) {
        self.max_chunk_tokens = max_chunk_tokens.max(1);
        let tok_cap = self
            .max_total_entities
            .min(self.max_chunk_tokens)
            .max(self.max_entities_per_state);
        self.ensure_chunk_capacity(self.max_batch, tok_cap, self.max_entities_per_state);
    }

    #[inline]
    pub const fn max_chunk_tokens(&self) -> usize {
        self.max_chunk_tokens
    }

    #[inline]
    pub const fn max_batch(&self) -> usize {
        self.max_batch
    }

    #[inline]
    pub const fn batch_len(&self) -> usize {
        self.batch_len
    }

    /// Token offsets `[0..=batch_len]` populated by `forward_trunk_batch`.
    #[inline]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets[..=self.batch_len]
    }

    /// All concatenated final trunk tokens `[total_tokens * d_model]` from `forward_trunk_batch`.
    #[inline]
    pub fn tokens(&self) -> &[f32] {
        &self.h[..self.total_tokens * self.d_model]
    }

    /// Final trunk tokens `[n_idx * d_model]` for state `idx` from `forward_trunk_batch`.
    #[inline]
    pub fn state_tokens(&self, idx: usize) -> &[f32] {
        let start = self.offsets[idx] * self.d_model;
        let end = self.offsets[idx + 1] * self.d_model;
        &self.h[start..end]
    }

    #[inline]
    fn ensure_chunk_capacity(&mut self, chunk_b: usize, chunk_m: usize, max_n: usize) {
        let d = self.d_model;
        let tok_rows = chunk_m.max(chunk_b);
        let max_n_pad16 = max_n.div_ceil(16) * 16;
        if self.chunk_offsets.len() > chunk_b
            && self.chunk_mask.len() >= chunk_m
            && self.chunk_tok0_mask.len() >= chunk_b
            && (self.goal_dim == 0 || self.goals_batch.len() >= chunk_b * self.goal_dim)
            && (self.film_dim == 0 || self.film_batch.len() >= chunk_b * self.film_dim)
            && self.qkv.len() >= chunk_m * 3 * d
            && self.buf_d0.len() >= tok_rows * d
            && self.buf_d1.len() >= tok_rows * d
            && self.val_h0_batch.len() >= chunk_b * d
            && self.act_u7.len() >= tok_rows * self.max_k_pad4
            && self.act_scales.len() >= tok_rows
            && self.attn_mask_bias.len() >= max_n_pad16
            && self.attn_probs.len() >= 4 * max_n_pad16
            && self.attn_kt.len() >= self.max_hd * max_n_pad16
            && self.attn_vh.len() >= max_n * self.max_hd
            && self.moe.max_tokens >= tok_rows
        {
            return;
        }
        self.grow_chunk_capacity(chunk_b, chunk_m, max_n);
    }

    #[cold]
    #[inline(never)]
    fn grow_chunk_capacity(&mut self, chunk_b: usize, chunk_m: usize, max_n: usize) {
        let d = self.d_model;
        let tok_rows = chunk_m.max(chunk_b);
        if self.chunk_offsets.len() < chunk_b + 1 {
            self.chunk_offsets.resize(chunk_b + 1, 0);
        }
        if self.chunk_mask.len() < chunk_m {
            self.chunk_mask.resize(chunk_m, 1.0);
        }
        if self.chunk_tok0_mask.len() < chunk_b {
            self.chunk_tok0_mask.resize(chunk_b, 1.0);
        }
        if self.goal_dim > 0 && self.goals_batch.len() < chunk_b * self.goal_dim {
            self.goals_batch.resize(chunk_b * self.goal_dim, 0.0);
        }
        if self.film_dim > 0 && self.film_batch.len() < chunk_b * self.film_dim {
            self.film_batch.resize(chunk_b * self.film_dim, 0.0);
        }
        if self.qkv.len() < chunk_m * 3 * d {
            self.qkv.resize(chunk_m * 3 * d, 0.0);
        }
        if self.buf_d0.len() < tok_rows * d {
            self.buf_d0.resize(tok_rows * d, 0.0);
        }
        if self.buf_d1.len() < tok_rows * d {
            self.buf_d1.resize(tok_rows * d, 0.0);
        }
        if self.val_h0_batch.len() < chunk_b * d {
            self.val_h0_batch.resize(chunk_b * d, 0.0);
            self.val_h_batch.resize(chunk_b * d, 0.0);
            self.val_out_batch.resize(chunk_b * self.val_out_pad, 0.0);
        }
        let needed_u7 = tok_rows * self.max_k_pad4;
        if self.act_u7.len() < needed_u7 {
            self.act_u7.resize(needed_u7, 0);
        }
        if self.act_scales.len() < tok_rows {
            self.act_scales.resize(tok_rows, 0.0);
            self.act_mins.resize(tok_rows, 0.0);
        }
        let max_n_pad16 = max_n.div_ceil(16) * 16;
        if self.attn_mask_bias.len() < max_n_pad16 {
            self.attn_mask_bias.resize(max_n_pad16, -1e9);
        }
        if self.attn_probs.len() < 4 * max_n_pad16 {
            self.attn_probs.resize(4 * max_n_pad16, 0.0);
        }
        if self.attn_kt.len() < self.max_hd * max_n_pad16 {
            self.attn_kt.resize(self.max_hd * max_n_pad16, 0.0);
        }
        if self.attn_vh.len() < max_n * self.max_hd {
            self.attn_vh.resize(max_n * self.max_hd, 0.0);
        }
        self.moe.ensure_capacity(
            tok_rows,
            d,
            self.num_routed_experts,
            self.top_k,
            self.shared_d_ff,
            self.expert_d_ff,
        );
    }
}

/// Pre-allocated zero-allocation scratch buffers for multi-state batched native `W4Group32 / u7`
/// [`CpuV4W4MoeNet`] inference (`forward_trunk_batch` and `eval_batch`).
#[derive(Debug, Clone)]
pub struct CpuV4W4MoeNetBatchScratch {
    d_model: usize,
    num_routed_experts: usize,
    top_k: usize,
    shared_d_ff: usize,
    expert_d_ff: usize,
    goal_dim: usize,
    film_dim: usize,
    val_out_pad: usize,
    max_hd: usize,
    max_k_pad32: usize,
    max_batch: usize,
    max_entities_per_state: usize,
    max_total_entities: usize,
    max_chunk_tokens: usize,

    batch_len: usize,
    total_tokens: usize,
    offsets: Vec<usize>,
    chunk_offsets: Vec<usize>,

    chunk_mask: Vec<f32>,
    chunk_tok0_mask: Vec<f32>,
    goals_batch: Vec<f32>,
    film_batch: Vec<f32>,
    h: Vec<f32>,
    norm_row: Vec<f32>,
    qkv: Vec<f32>,
    buf_d0: Vec<f32>,
    buf_d1: Vec<f32>,
    moe: CpuV4W4MoeScratch,

    attn_kt: Vec<f32>,
    attn_vh: Vec<f32>,
    attn_mask_bias: Vec<f32>,
    attn_probs: Vec<f32>,
    smolgen_g1: Vec<f32>,
    smolgen_g2: Vec<f32>,

    val_h0_batch: Vec<f32>,
    val_h_batch: Vec<f32>,
    val_out_batch: Vec<f32>,

    act_u7: Vec<u8>,
    act_scales: Vec<f32>,
    act_mins: Vec<f32>,
    act_neg_gsum: Vec<i32>,
}

impl CpuV4W4MoeNetBatchScratch {
    /// Pre-allocates contiguous FP32 + `k_pad32`-aligned `u7` + `neg_gsum_x8` buffers for
    /// `(max_batch, max_entities_per_state)` so repeated `forward_trunk_batch` and `eval_batch`
    /// calls perform **0 heap allocations**.
    pub fn for_net(net: &CpuV4W4MoeNet, max_batch: usize, max_entities_per_state: usize) -> Self {
        let cfg = net.config();
        let base = &cfg.base;
        let max_b = max_batch.max(1);
        let max_e = max_entities_per_state.max(1);
        let max_total = max_b * max_e;
        let max_chunk_tokens = DEFAULT_MOE_W4_BATCH_CHUNK_TOKENS;
        let chunk_tok_cap = max_total.min(max_chunk_tokens).max(max_e);
        let tok_rows = chunk_tok_cap.max(max_b);
        let max_e_pad16 = max_e.div_ceil(16) * 16;

        let d = base.d_model;
        let goal_dim = base.goal_dim;
        let film_dim = if goal_dim > 0 { base.film_out_dim() } else { 0 };
        let val_out_pad = net.val_out_pad;
        let max_hd = base.head_dim().max(base.pol_head_dim());
        let max_k = d.max(base.entity_dim).max(goal_dim);
        let max_k_pad32 = max_k.div_ceil(32) * 32;

        Self {
            d_model: d,
            num_routed_experts: cfg.num_routed_experts,
            top_k: cfg.top_k,
            shared_d_ff: cfg.shared_d_ff,
            expert_d_ff: cfg.expert_d_ff,
            goal_dim,
            film_dim,
            val_out_pad,
            max_hd,
            max_k_pad32,
            max_batch: max_b,
            max_entities_per_state: max_e,
            max_total_entities: max_total,
            max_chunk_tokens,
            batch_len: 0,
            total_tokens: 0,
            offsets: vec![0usize; max_b + 1],
            chunk_offsets: vec![0usize; max_b + 1],
            chunk_mask: vec![1.0; chunk_tok_cap],
            chunk_tok0_mask: vec![1.0; max_b],
            goals_batch: vec![0.0; max_b * goal_dim],
            film_batch: vec![0.0; max_b * film_dim],
            h: vec![0.0; max_total * d],
            norm_row: vec![0.0; d],
            qkv: vec![0.0; chunk_tok_cap * 3 * d],
            buf_d0: vec![0.0; tok_rows * d],
            buf_d1: vec![0.0; tok_rows * d],
            moe: CpuV4W4MoeScratch::for_config(cfg, tok_rows),
            attn_kt: vec![0.0; max_hd * max_e_pad16],
            attn_vh: vec![0.0; max_e * max_hd],
            attn_mask_bias: vec![-1e9; max_e_pad16],
            attn_probs: vec![0.0; 4 * max_e_pad16],
            smolgen_g1: vec![1.0; base.n_heads],
            smolgen_g2: vec![0.0; base.n_heads],
            val_h0_batch: vec![0.0; max_b * d],
            val_h_batch: vec![0.0; max_b * d],
            val_out_batch: vec![0.0; max_b * val_out_pad],
            act_u7: vec![0u8; tok_rows * max_k_pad32],
            act_scales: vec![0.0; tok_rows],
            act_mins: vec![0.0; tok_rows],
            act_neg_gsum: vec![0i32; tok_rows * (max_k_pad32 / 32)],
        }
    }

    pub fn with_max_chunk_tokens(mut self, max_chunk_tokens: usize) -> Self {
        self.set_max_chunk_tokens(max_chunk_tokens);
        self
    }

    pub fn set_max_chunk_tokens(&mut self, max_chunk_tokens: usize) {
        self.max_chunk_tokens = max_chunk_tokens.max(1);
        let tok_cap = self
            .max_total_entities
            .min(self.max_chunk_tokens)
            .max(self.max_entities_per_state);
        self.ensure_chunk_capacity(self.max_batch, tok_cap, self.max_entities_per_state);
    }

    #[inline]
    pub const fn max_chunk_tokens(&self) -> usize {
        self.max_chunk_tokens
    }

    #[inline]
    pub const fn max_batch(&self) -> usize {
        self.max_batch
    }

    #[inline]
    pub const fn batch_len(&self) -> usize {
        self.batch_len
    }

    #[inline]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets[..=self.batch_len]
    }

    #[inline]
    pub fn tokens(&self) -> &[f32] {
        &self.h[..self.total_tokens * self.d_model]
    }

    #[inline]
    pub fn state_tokens(&self, idx: usize) -> &[f32] {
        let start = self.offsets[idx] * self.d_model;
        let end = self.offsets[idx + 1] * self.d_model;
        &self.h[start..end]
    }

    #[inline]
    fn ensure_chunk_capacity(&mut self, chunk_b: usize, chunk_m: usize, max_n: usize) {
        let d = self.d_model;
        let tok_rows = chunk_m.max(chunk_b);
        let max_n_pad16 = max_n.div_ceil(16) * 16;
        if self.chunk_offsets.len() > chunk_b
            && self.chunk_mask.len() >= chunk_m
            && self.chunk_tok0_mask.len() >= chunk_b
            && (self.goal_dim == 0 || self.goals_batch.len() >= chunk_b * self.goal_dim)
            && (self.film_dim == 0 || self.film_batch.len() >= chunk_b * self.film_dim)
            && self.qkv.len() >= chunk_m * 3 * d
            && self.buf_d0.len() >= tok_rows * d
            && self.buf_d1.len() >= tok_rows * d
            && self.val_h0_batch.len() >= chunk_b * d
            && self.act_u7.len() >= tok_rows * self.max_k_pad32
            && self.act_scales.len() >= tok_rows
            && self.act_neg_gsum.len() >= tok_rows * (self.max_k_pad32 / 32)
            && self.attn_mask_bias.len() >= max_n_pad16
            && self.attn_probs.len() >= 4 * max_n_pad16
            && self.attn_kt.len() >= self.max_hd * max_n_pad16
            && self.attn_vh.len() >= max_n * self.max_hd
            && self.moe.max_tokens >= tok_rows
        {
            return;
        }
        self.grow_chunk_capacity(chunk_b, chunk_m, max_n);
    }

    #[cold]
    #[inline(never)]
    fn grow_chunk_capacity(&mut self, chunk_b: usize, chunk_m: usize, max_n: usize) {
        let d = self.d_model;
        let tok_rows = chunk_m.max(chunk_b);
        if self.chunk_offsets.len() < chunk_b + 1 {
            self.chunk_offsets.resize(chunk_b + 1, 0);
        }
        if self.chunk_mask.len() < chunk_m {
            self.chunk_mask.resize(chunk_m, 1.0);
        }
        if self.chunk_tok0_mask.len() < chunk_b {
            self.chunk_tok0_mask.resize(chunk_b, 1.0);
        }
        if self.goal_dim > 0 && self.goals_batch.len() < chunk_b * self.goal_dim {
            self.goals_batch.resize(chunk_b * self.goal_dim, 0.0);
        }
        if self.film_dim > 0 && self.film_batch.len() < chunk_b * self.film_dim {
            self.film_batch.resize(chunk_b * self.film_dim, 0.0);
        }
        if self.qkv.len() < chunk_m * 3 * d {
            self.qkv.resize(chunk_m * 3 * d, 0.0);
        }
        if self.buf_d0.len() < tok_rows * d {
            self.buf_d0.resize(tok_rows * d, 0.0);
        }
        if self.buf_d1.len() < tok_rows * d {
            self.buf_d1.resize(tok_rows * d, 0.0);
        }
        if self.val_h0_batch.len() < chunk_b * d {
            self.val_h0_batch.resize(chunk_b * d, 0.0);
            self.val_h_batch.resize(chunk_b * d, 0.0);
            self.val_out_batch.resize(chunk_b * self.val_out_pad, 0.0);
        }
        let needed_u7 = tok_rows * self.max_k_pad32;
        if self.act_u7.len() < needed_u7 {
            self.act_u7.resize(needed_u7, 0);
        }
        if self.act_scales.len() < tok_rows {
            self.act_scales.resize(tok_rows, 0.0);
            self.act_mins.resize(tok_rows, 0.0);
        }
        let needed_g = tok_rows * (self.max_k_pad32 / 32);
        if self.act_neg_gsum.len() < needed_g {
            self.act_neg_gsum.resize(needed_g, 0);
        }
        let max_n_pad16 = max_n.div_ceil(16) * 16;
        if self.attn_mask_bias.len() < max_n_pad16 {
            self.attn_mask_bias.resize(max_n_pad16, -1e9);
        }
        if self.attn_probs.len() < 4 * max_n_pad16 {
            self.attn_probs.resize(4 * max_n_pad16, 0.0);
        }
        if self.attn_kt.len() < self.max_hd * max_n_pad16 {
            self.attn_kt.resize(self.max_hd * max_n_pad16, 0.0);
        }
        if self.attn_vh.len() < max_n * self.max_hd {
            self.attn_vh.resize(max_n * self.max_hd, 0.0);
        }
        self.moe.ensure_capacity(
            tok_rows,
            d,
            self.num_routed_experts,
            self.top_k,
            self.shared_d_ff,
            self.expert_d_ff,
        );
    }
}

#[derive(Debug, Clone)]
struct PackedMoeLayerFp32 {
    norm1: AlignedBuf,
    qkv_w: AlignedBuf,
    o_w: AlignedBuf,
    norm2: AlignedBuf,
    smolgen: Option<PackedSmolgen>,
    ffn: CpuV4MoeFfn,
}

/// Zero-allocation FP32 end-to-end Sparse MoE Transformer (`CpuV4Net` encoder, FiLM,
/// PairBias/Smolgen attention, Wave 22 `H[0]` value pruning, value & policy/Q heads,
/// with `CpuV4MoeFfn` in every transformer layer).
#[derive(Debug)]
pub struct CpuV4MoeNet {
    config: V4MoeConfig,
    trunk_weights: Vec<f32>,
    baked_pair_lut: Vec<f32>,
    enc_w: AlignedBuf,
    film_proj: Option<PackedLinear>,
    layers: Vec<PackedMoeLayerFp32>,
    final_norm: AlignedBuf,
    val_fc1: PackedLinear,
    val_fc2_w_pad: AlignedBuf,
    val_fc2_b_pad: AlignedBuf,
    val_out_pad: usize,
    act_proj: PackedLinear,
    pol_kvat_w: AlignedBuf,
    pol_o: PackedLinear,
    pol_fc1: PackedLinear,
    pol_fc2_w0: AlignedBuf,
    pol_fc2_w1: AlignedBuf,
    pol_fc2_b: [f32; 2],
    zero_bias: AlignedBuf,
    tier: SimdTier,
    model_gen: usize,
}

impl Clone for CpuV4MoeNet {
    fn clone(&self) -> Self {
        Self {
            config: self.config,
            trunk_weights: self.trunk_weights.clone(),
            baked_pair_lut: self.baked_pair_lut.clone(),
            enc_w: self.enc_w.clone(),
            film_proj: self.film_proj.clone(),
            layers: self.layers.clone(),
            final_norm: self.final_norm.clone(),
            val_fc1: self.val_fc1.clone(),
            val_fc2_w_pad: self.val_fc2_w_pad.clone(),
            val_fc2_b_pad: self.val_fc2_b_pad.clone(),
            val_out_pad: self.val_out_pad,
            act_proj: self.act_proj.clone(),
            pol_kvat_w: self.pol_kvat_w.clone(),
            pol_o: self.pol_o.clone(),
            pol_fc1: self.pol_fc1.clone(),
            pol_fc2_w0: self.pol_fc2_w0.clone(),
            pol_fc2_w1: self.pol_fc2_w1.clone(),
            pol_fc2_b: self.pol_fc2_b,
            zero_bias: self.zero_bias.clone(),
            tier: self.tier,
            model_gen: next_model_gen(),
        }
    }
}

impl CpuV4MoeNet {
    /// Deterministic initialization for tests and benchmarks (unit RMSNorm gammas, zero-init FiLM
    /// & Smolgen, Xavier-like projections, per-layer deterministic `CpuV4MoeFfn`).
    pub fn deterministic_init(config: V4MoeConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let base = &config.base;
        let layout = V4MoeTrunkLayout::compute(base);
        let mut w = vec![0.0f32; layout.total_trunk_params];
        let mut rng = SplitMix64::new(seed);

        let fill_mat = |w: &mut [f32], rng: &mut SplitMix64, sl: MatrixSlice| {
            let scale = (1.0 / (sl.d_in as f32)).sqrt();
            for v in &mut w[sl.w_off..sl.w_off + sl.d_in * sl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * scale;
            }
        };
        let fill_lin = |w: &mut [f32], rng: &mut SplitMix64, sl: LinearSlice| {
            let scale = (1.0 / (sl.d_in as f32)).sqrt();
            for v in &mut w[sl.w_off..sl.w_off + sl.d_in * sl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * scale;
            }
            for v in &mut w[sl.b_off..sl.b_off + sl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.05;
            }
        };
        let fill_ones = |w: &mut [f32], sl: VecSlice| {
            w[sl.off..sl.off + sl.len].fill(1.0);
        };

        fill_mat(&mut w, &mut rng, layout.enc_proj);
        for v in &mut w[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.2;
        }
        for l in &layout.layers {
            fill_ones(&mut w, l.norm1);
            fill_mat(&mut w, &mut rng, l.qkv);
            fill_mat(&mut w, &mut rng, l.o_proj);
            fill_ones(&mut w, l.norm2);
        }
        fill_ones(&mut w, layout.final_norm);
        fill_lin(&mut w, &mut rng, layout.val_fc1);
        fill_lin(&mut w, &mut rng, layout.val_fc2);
        fill_lin(&mut w, &mut rng, layout.act_proj);
        fill_mat(&mut w, &mut rng, layout.actor_proj);
        fill_mat(&mut w, &mut rng, layout.target_proj);
        fill_mat(&mut w, &mut rng, layout.pol_k);
        fill_mat(&mut w, &mut rng, layout.pol_v);
        fill_lin(&mut w, &mut rng, layout.pol_o);
        fill_lin(&mut w, &mut rng, layout.pol_fc1);
        fill_lin(&mut w, &mut rng, layout.pol_fc2);

        let mut layer_ffns = Vec::with_capacity(base.n_layers);
        for l in 0..base.n_layers {
            layer_ffns.push(CpuV4MoeFfn::deterministic_init(
                &config,
                seed.wrapping_add(1000 + l as u64),
            )?);
        }
        Self::from_parts(config, w, layer_ffns)
    }

    /// Constructs `CpuV4MoeNet` from canonical flat non-FFN trunk/head weights and `n_layers`
    /// `CpuV4MoeFfn` instances.
    pub fn from_parts(
        config: V4MoeConfig,
        trunk_weights: Vec<f32>,
        layer_ffns: Vec<CpuV4MoeFfn>,
    ) -> Result<Self, String> {
        config.validate()?;
        let base = &config.base;
        let layout = V4MoeTrunkLayout::compute(base);
        if trunk_weights.len() != layout.total_trunk_params {
            return Err(format!(
                "v4 MoE trunk weight len {} != expected {}",
                trunk_weights.len(),
                layout.total_trunk_params
            ));
        }
        if let Some(idx) = trunk_weights.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "v4 MoE trunk weight at index {idx} is non-finite (NaN or Inf)"
            ));
        }
        if layer_ffns.len() != base.n_layers {
            return Err(format!(
                "v4 MoE layer_ffns count {} != n_layers ({})",
                layer_ffns.len(),
                base.n_layers
            ));
        }
        for (l, ffn) in layer_ffns.iter().enumerate() {
            if ffn.d_model != base.d_model
                || ffn.num_routed_experts != config.num_routed_experts
                || ffn.top_k != config.top_k
                || ffn.shared_d_ff != config.shared_d_ff
                || ffn.expert_d_ff != config.expert_d_ff
            {
                return Err(format!("v4 MoE layer {l} FFN dimensions mismatch config"));
            }
            check_finite_slice(&ffn.routing_bias, "v4 MoE layer FFN routing_bias")?;
        }

        let flat = trunk_weights.as_slice();
        let baked_pair_lut = bake_moe_pair_luts(base, &layout, flat);
        let tier = simd::active_tier();

        let pack_mat = |sl: MatrixSlice| {
            simd::pack_matrix_o64(&flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out], sl.d_in, sl.d_out)
        };
        let pack_lin = |sl: LinearSlice| PackedLinear {
            w: simd::pack_matrix_o64(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                sl.d_in,
                sl.d_out,
            ),
            b: AlignedBuf::from_slice_padded(&flat[sl.b_off..sl.b_off + sl.d_out]),
        };
        let pack_vec =
            |sl: VecSlice| AlignedBuf::from_slice_padded(&flat[sl.off..sl.off + sl.len]);

        let layers = layout
            .layers
            .iter()
            .zip(layer_ffns)
            .enumerate()
            .map(|(i, (l, ffn))| PackedMoeLayerFp32 {
                norm1: pack_vec(l.norm1),
                qkv_w: pack_mat(l.qkv),
                o_w: pack_mat(l.o_proj),
                norm2: pack_vec(l.norm2),
                smolgen: layout
                    .smolgen_projs
                    .get(i)
                    .map(|&sl| PackedSmolgen::from_flat(sl, flat)),
                ffn: ffn.with_tier(tier),
            })
            .collect();

        let val_out = base.val_out_dim();
        let val_out_pad = val_out.div_ceil(16) * 16;
        let mut val_fc2_w_pad = AlignedBuf::zeros(simd::pack_o64_len(base.d_model, val_out_pad));
        let mut val_fc2_b_pad = AlignedBuf::zeros(val_out_pad);
        PackedV4Weights::pack_val_fc2(
            base,
            layout.val_fc2,
            flat,
            val_out_pad,
            &mut val_fc2_w_pad,
            &mut val_fc2_b_pad,
        );

        let mut pol_fc2_w0 = AlignedBuf::zeros(base.d_pol);
        let mut pol_fc2_w1 = AlignedBuf::zeros(base.d_pol);
        let pol_fc2_b = PackedV4Weights::pack_pol_fc2(
            base,
            layout.pol_fc2,
            flat,
            &mut pol_fc2_w0,
            &mut pol_fc2_w1,
        );

        let mut pol_kvat_w = AlignedBuf::zeros(simd::pack_o64_len(base.d_model, 4 * base.d_pol));
        PackedV4Weights::pack_kvat_o64_into(
            &flat[layout.pol_k.w_off..layout.pol_k.w_off + base.d_model * base.d_pol],
            &flat[layout.pol_v.w_off..layout.pol_v.w_off + base.d_model * base.d_pol],
            &flat[layout.actor_proj.w_off..layout.actor_proj.w_off + base.d_model * base.d_pol],
            &flat[layout.target_proj.w_off..layout.target_proj.w_off + base.d_model * base.d_pol],
            base.d_model,
            base.d_pol,
            pol_kvat_w.as_mut_slice(),
        );

        let enc_w = pack_mat(layout.enc_proj);
        let film_proj = layout.film_proj.map(pack_lin);
        let final_norm = pack_vec(layout.final_norm);
        let val_fc1 = pack_lin(layout.val_fc1);
        let act_proj = pack_lin(layout.act_proj);
        let pol_o = pack_lin(layout.pol_o);
        let pol_fc1 = pack_lin(layout.pol_fc1);
        let zero_len = (3 * base.d_model).max(4 * base.d_pol);

        Ok(Self {
            config,
            trunk_weights,
            baked_pair_lut,
            enc_w,
            film_proj,
            layers,
            final_norm,
            val_fc1,
            val_fc2_w_pad,
            val_fc2_b_pad,
            val_out_pad,
            act_proj,
            pol_kvat_w,
            pol_o,
            pol_fc1,
            pol_fc2_w0,
            pol_fc2_w1,
            pol_fc2_b,
            zero_bias: AlignedBuf::zeros(zero_len),
            tier,
            model_gen: next_model_gen(),
        })
    }

    #[inline]
    pub const fn config(&self) -> &V4MoeConfig {
        &self.config
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.config.total_model_params()
    }

    #[inline]
    pub fn trunk_weights(&self) -> &[f32] {
        &self.trunk_weights
    }

    #[inline]
    pub fn layer_ffn(&self, layer: usize) -> &CpuV4MoeFfn {
        &self.layers[layer].ffn
    }

    #[inline]
    pub fn layer_ffn_mut(&mut self, layer: usize) -> &mut CpuV4MoeFfn {
        let ffn = &mut self.layers[layer].ffn;
        self.model_gen = next_model_gen();
        ffn
    }

    #[inline]
    pub const fn tier(&self) -> SimdTier {
        self.tier
    }

    #[inline]
    pub fn with_tier(mut self, tier: SimdTier) -> Self {
        tier.assert_supported();
        if self.tier != tier {
            self.tier = tier;
            for layer in &mut self.layers {
                layer.ffn.tier = tier;
            }
            self.model_gen = next_model_gen();
        }
        self
    }

    /// Fallibly quantizes this FP32 full-trunk MoE network into a single-representation `W8/u7`
    /// [`CpuV4VnniMoeNet`], returning `Err` on non-finite values or W8 scale/sum overflow.
    pub fn try_to_vnni(&self) -> Result<CpuV4VnniMoeNet, String> {
        CpuV4VnniMoeNet::try_from_fp32(self)
    }

    /// Quantizes this FP32 full-trunk MoE network into a single-representation `W8/u7`
    /// [`CpuV4VnniMoeNet`] (FP32 routers/norms/Smolgen/output heads, `W8/u7` trunk & experts).
    pub fn to_vnni(&self) -> CpuV4VnniMoeNet {
        CpuV4VnniMoeNet::from_fp32(self)
    }

    /// Fallibly quantizes this FP32 full-trunk MoE network into a native `W4Group32 / u7`
    /// [`CpuV4W4MoeNet`], returning `Err` on non-finite values or FP16 group-scale overflow.
    pub fn try_to_w4(&self) -> Result<CpuV4W4MoeNet, String> {
        CpuV4W4MoeNet::try_from_fp32(self)
    }

    /// Quantizes this FP32 full-trunk MoE network into a single-representation native `W4Group32 / u7`
    /// [`CpuV4W4MoeNet`] (FP32 routers/norms/Smolgen/output heads, native 4-bit trunk & experts).
    pub fn to_w4(&self) -> CpuV4W4MoeNet {
        CpuV4W4MoeNet::from_fp32(self)
    }

    pub fn save_cbin_v6(&self, path: impl AsRef<Path>) -> io::Result<()> {
        save_cbin_v6_moe_net(path, self)
    }

    pub fn load_cbin_v6(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        load_cbin_v6_moe_net(path, expected_schema_hash)
    }

    /// Monotonic generation ID uniquely identifying this model instance and weight/routing state.
    #[inline]
    pub const fn model_gen(&self) -> usize {
        self.model_gen
    }

    /// Seeds a keyed `TrunkCache` slot in `scratch` from precomputed final normalized trunk
    /// tokens (e.g. `CpuV4MoeNetBatchScratch::state_tokens(i)`), setting `active_slot` so
    /// subsequent `forward_value`, `forward_policy_q_into`, and `forward_trunk_cached` hits work
    /// with 0 allocs.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_keyed_trunk_slot(
        &self,
        scratch: &mut CpuV4MoeNetScratch,
        state_hash: u64,
        goal_hash: u64,
        n_entities: usize,
        h_normed: &[f32],
        entity_mask: &[f32],
    ) -> usize {
        scratch.v4.insert_keyed_trunk_slot(
            self.model_gen,
            state_hash,
            goal_hash,
            n_entities,
            h_normed,
            entity_mask,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_cached(
        &self,
        state_hash: u64,
        goal_hash: u64,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4MoeNetScratch,
    ) -> bool {
        let model_gen = self.model_gen;
        for (idx, key) in scratch.v4.slot_keys.iter().enumerate() {
            if key.valid
                && key.keyed
                && key.model_gen == model_gen
                && key.state_hash == state_hash
                && key.goal_hash == goal_hash
            {
                scratch.v4.active_slot = idx;
                return true;
            }
        }
        let slot_idx = scratch.v4.next_evict;
        let next = slot_idx + 1;
        scratch.v4.next_evict = if next == scratch.v4.slot_keys.len() { 0 } else { next };
        self.run_trunk_into_slot(
            slot_idx,
            true,
            state_hash,
            goal_hash,
            entities_flat,
            entity_mask,
            pair_codes,
            goal,
            scratch,
        );
        false
    }

    pub fn forward_trunk(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4MoeNetScratch,
    ) {
        self.run_trunk_into_slot(
            0,
            false,
            0,
            0,
            entities_flat,
            entity_mask,
            pair_codes,
            goal,
            scratch,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_into_slot(
        &self,
        slot_idx: usize,
        keyed: bool,
        state_hash: u64,
        goal_hash: u64,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4MoeNetScratch,
    ) {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.tier;

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);

        let v4 = &mut scratch.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[slot_idx].ensure_entities(n, d, base.d_pol);

        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(goal.len(), base.goal_dim);
            let film_dim = base.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            simd::gemm_packed64(
                tier,
                1,
                base.goal_dim,
                film_dim,
                goal,
                film_lin.w.as_slice(),
                film_lin.b.as_slice(),
                &mut v4.film[..film_dim],
            );
            true
        } else {
            false
        };

        let zero_b = self.zero_bias.as_slice();
        let h_buf = &mut v4.slots[slot_idx].h[..n * d];

        simd::gemm_packed64(
            tier,
            n,
            base.entity_dim,
            d,
            entities_flat,
            self.enc_w.as_slice(),
            zero_b,
            h_buf,
        );

        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();
        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            v4.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        v4.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let has_smolgen = if let Some(ref sg) = layer.smolgen {
                let h0 = &h_buf[..d];
                let wt = sg.w_t.as_slice();
                let sb = sg.b.as_slice();
                for head in 0..n_heads {
                    let (d0, d1) = simd::dot2_f32(
                        tier,
                        h0,
                        &wt[head * d..(head + 1) * d],
                        &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                    );
                    let alpha = d0 + sb[head];
                    let beta = d1 + sb[n_heads + head];
                    v4.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    v4.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            let n1_g = layer.norm1.as_slice();
            if has_film {
                let fg = &v4.film[film_base..film_base + d];
                let fb = &v4.film[film_base + d..film_base + 2 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..n * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..n * d],
                );
            }

            simd::gemm_packed64(
                tier,
                n,
                d,
                qkv_stride,
                &v4.normed[..n * d],
                layer.qkv_w.as_slice(),
                zero_b,
                &mut v4.qkv[..n * qkv_stride],
            );

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &self.baked_pair_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &self.baked_pair_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &v4.smolgen_g1[..n_heads],
                    &v4.smolgen_g2[..n_heads],
                ))
            } else {
                None
            };
            simd::self_attend_v4(
                tier,
                n,
                n_heads,
                head_dim,
                &v4.qkv[..n * qkv_stride],
                pair_codes,
                lut_layer1,
                lut_layer2,
                lut_entries,
                &v4.attn_mask_bias[..n_pad16],
                &mut v4.attn_kt,
                &mut v4.attn_vh,
                &mut v4.attn_probs,
                &mut v4.attn_ctx[..n * d],
            );

            simd::gemm_packed64(
                tier,
                n,
                d,
                d,
                &v4.attn_ctx[..n * d],
                layer.o_w.as_slice(),
                zero_b,
                &mut v4.attn_out[..n * d],
            );
            simd::add_inplace(tier, h_buf, &v4.attn_out[..n * d]);

            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &v4.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &v4.film[film_base + 3 * d..film_base + 4 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..n * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n2_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..n * d],
                );
            }

            layer.ffn.forward(
                &v4.normed[..n * d],
                Some(entity_mask),
                &mut v4.ffn_out[..n * d],
                None,
                &mut scratch.moe,
            );
            simd::add_inplace(tier, h_buf, &v4.ffn_out[..n * d]);
        }

        simd::rms_norm_batch_inplace(tier, n, d, h_buf, self.final_norm.as_slice(), RMS_NORM_EPS);

        let slot = &mut v4.slots[slot_idx];
        slot.entity_mask[..n].copy_from_slice(entity_mask);
        slot.n_entities = n;
        slot.kv_valid = false;
        slot.kv_model_gen = 0;
        let key = &mut v4.slot_keys[slot_idx];
        key.valid = true;
        key.keyed = keyed;
        key.model_gen = self.model_gen;
        key.state_hash = state_hash;
        key.goal_hash = goal_hash;
        v4.active_slot = slot_idx;
    }

    pub fn forward_value(&self, scratch: &mut CpuV4MoeNetScratch) -> CpuV4Value {
        let base = &self.config.base;
        let d = base.d_model;
        let tier = self.tier;
        let v4 = &mut scratch.v4;
        assert!(
            v4.slot_keys[v4.active_slot].valid,
            "forward_trunk must run before forward_value"
        );
        let h0 = &v4.slots[v4.active_slot].h[..d];
        let val_h = &mut v4.val_h[..d];
        simd::gemm_packed64(
            tier,
            1,
            d,
            d,
            h0,
            self.val_fc1.w.as_slice(),
            self.val_fc1.b.as_slice(),
            val_h,
        );
        simd::silu_inplace(tier, val_h);

        let val_out_pad = self.val_out_pad;
        let out_raw = &mut v4.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.val_fc2_w_pad.as_slice(),
            self.val_fc2_b_pad.as_slice(),
            out_raw,
        );
        decode_v4_value(base, out_raw)
    }

    /// Evaluates value + multi-task outputs with Wave 22 final-layer `H[0]` pruning:
    /// the final transformer layer runs `O(N)` `self_attend_v4_query0`, 1-row `o_proj`, and
    /// routes **only token 0** through the final layer's MoE FFN (**0 steady-state allocs**).
    pub fn eval_value_only(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4MoeNetScratch,
    ) -> CpuV4Value {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.tier;

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);

        let v4 = &mut scratch.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[0].ensure_entities(n, d, base.d_pol);
        v4.slot_keys[0].valid = false;
        v4.slot_keys[0].keyed = false;
        v4.slots[0].kv_valid = false;
        v4.slots[0].kv_model_gen = 0;

        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(goal.len(), base.goal_dim);
            let film_dim = base.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            simd::gemm_packed64(
                tier,
                1,
                base.goal_dim,
                film_dim,
                goal,
                film_lin.w.as_slice(),
                film_lin.b.as_slice(),
                &mut v4.film[..film_dim],
            );
            true
        } else {
            false
        };

        let zero_b = self.zero_bias.as_slice();
        let h_buf = &mut v4.slots[0].h[..n * d];

        simd::gemm_packed64(
            tier,
            n,
            base.entity_dim,
            d,
            entities_flat,
            self.enc_w.as_slice(),
            zero_b,
            h_buf,
        );

        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();
        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            v4.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        v4.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        let last_layer = self.layers.len() - 1;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let has_smolgen = if let Some(ref sg) = layer.smolgen {
                let h0 = &h_buf[..d];
                let wt = sg.w_t.as_slice();
                let sb = sg.b.as_slice();
                for head in 0..n_heads {
                    let (d0, d1) = simd::dot2_f32(
                        tier,
                        h0,
                        &wt[head * d..(head + 1) * d],
                        &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                    );
                    let alpha = d0 + sb[head];
                    let beta = d1 + sb[n_heads + head];
                    v4.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    v4.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            let n1_g = layer.norm1.as_slice();
            if has_film {
                let fg = &v4.film[film_base..film_base + d];
                let fb = &v4.film[film_base + d..film_base + 2 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..n * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..n * d],
                );
            }

            simd::gemm_packed64(
                tier,
                n,
                d,
                qkv_stride,
                &v4.normed[..n * d],
                layer.qkv_w.as_slice(),
                zero_b,
                &mut v4.qkv[..n * qkv_stride],
            );

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &self.baked_pair_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &self.baked_pair_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &v4.smolgen_g1[..n_heads],
                    &v4.smolgen_g2[..n_heads],
                ))
            } else {
                None
            };

            let m_out = if l_idx == last_layer {
                simd::self_attend_v4_query0(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    &v4.qkv[..n * qkv_stride],
                    &pair_codes[..n],
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..d],
                );
                1
            } else {
                simd::self_attend_v4(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    &v4.qkv[..n * qkv_stride],
                    pair_codes,
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_kt,
                    &mut v4.attn_vh,
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..n * d],
                );
                n
            };

            simd::gemm_packed64(
                tier,
                m_out,
                d,
                d,
                &v4.attn_ctx[..m_out * d],
                layer.o_w.as_slice(),
                zero_b,
                &mut v4.attn_out[..m_out * d],
            );
            simd::add_inplace(tier, &mut h_buf[..m_out * d], &v4.attn_out[..m_out * d]);

            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &v4.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &v4.film[film_base + 3 * d..film_base + 4 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    m_out,
                    d,
                    &h_buf[..m_out * d],
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    m_out,
                    d,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                );
            }

            layer.ffn.forward(
                &v4.normed[..m_out * d],
                Some(&entity_mask[..m_out]),
                &mut v4.ffn_out[..m_out * d],
                None,
                &mut scratch.moe,
            );
            simd::add_inplace(tier, &mut h_buf[..m_out * d], &v4.ffn_out[..m_out * d]);
        }

        simd::rms_norm_into(
            tier,
            &h_buf[..d],
            self.final_norm.as_slice(),
            RMS_NORM_EPS,
            &mut v4.normed[..d],
        );
        let val_h = &mut v4.val_h[..d];
        simd::gemm_packed64(
            tier,
            1,
            d,
            d,
            &v4.normed[..d],
            self.val_fc1.w.as_slice(),
            self.val_fc1.b.as_slice(),
            val_h,
        );
        simd::silu_inplace(tier, val_h);
        let val_out_pad = self.val_out_pad;
        let out_raw = &mut v4.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.val_fc2_w_pad.as_slice(),
            self.val_fc2_b_pad.as_slice(),
            out_raw,
        );
        decode_v4_value(base, out_raw)
    }

    /// Evaluates the FP32 Sparse MoE Transformer trunk into slot 0 using an NNUE-style
    /// [`Layer0DeltaCache`].
    ///
    /// When `(net_ptr, goal_hash, n_entities)` match and `k < n` entities changed signature,
    /// skips `film_proj` and recomputes `enc_w`, Layer-0 `norm1(±FiLM)`, and Layer-0 `qkv_w`
    /// ONLY on the `k` dirty entity rows while running Layer-0 self-attention, MoE FFNs, and
    /// Layers `1..L-1` identically (**0 steady-state heap allocations**).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_incremental<Sig: Copy + Eq>(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        goal_hash: u64,
        entity_sigs: &[Sig],
        delta: &mut Layer0DeltaCache<Sig>,
        scratch: &mut CpuV4MoeNetScratch,
    ) {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);
        assert_eq!(entity_sigs.len(), n);

        scratch.v4.ensure_trunk_capacity(n);
        scratch.v4.slots[0].ensure_entities(n, d, base.d_pol);

        let has_film = self.prepare_layer0_incremental(
            entities_flat,
            goal,
            goal_hash,
            n,
            entity_sigs,
            delta,
            scratch,
        );
        self.run_trunk_from_l0::<false>(
            n,
            has_film,
            entity_mask,
            pair_codes,
            &delta.film,
            &delta.h0_enc[..n * d],
            &delta.qkv0[..n * 3 * d],
            scratch,
        );

        let v4 = &mut scratch.v4;
        let h_buf = &mut v4.slots[0].h[..n * d];
        simd::rms_norm_batch_inplace(
            self.tier,
            n,
            d,
            h_buf,
            self.final_norm.as_slice(),
            RMS_NORM_EPS,
        );

        let slot = &mut v4.slots[0];
        slot.entity_mask[..n].copy_from_slice(entity_mask);
        slot.n_entities = n;
        slot.kv_valid = false;
        slot.kv_model_gen = 0;
        let key = &mut v4.slot_keys[0];
        key.valid = true;
        key.keyed = false;
        key.model_gen = self.model_gen;
        key.state_hash = 0;
        key.goal_hash = 0;
        v4.active_slot = 0;
    }

    /// Evaluates FP32 Sparse MoE value + multi-task outputs using BOTH [`Layer0DeltaCache`]
    /// (skipping `enc_w`, `film_proj`, Layer-0 `norm1`, and Layer-0 `qkv_w` on clean entities)
    /// AND Wave 22 final-layer `GlobalSummary` (`H[0]`) pruning (**0 steady-state heap allocs**).
    ///
    /// Invalidates slot 0 of `scratch`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_value_incremental<Sig: Copy + Eq>(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        goal_hash: u64,
        entity_sigs: &[Sig],
        delta: &mut Layer0DeltaCache<Sig>,
        scratch: &mut CpuV4MoeNetScratch,
    ) -> CpuV4Value {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        let tier = self.tier;
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);
        assert_eq!(entity_sigs.len(), n);

        scratch.v4.ensure_trunk_capacity(n);
        scratch.v4.slots[0].ensure_entities(n, d, base.d_pol);
        scratch.v4.slot_keys[0].valid = false;
        scratch.v4.slot_keys[0].keyed = false;
        scratch.v4.slots[0].kv_valid = false;
        scratch.v4.slots[0].kv_model_gen = 0;

        let has_film = self.prepare_layer0_incremental(
            entities_flat,
            goal,
            goal_hash,
            n,
            entity_sigs,
            delta,
            scratch,
        );
        self.run_trunk_from_l0::<true>(
            n,
            has_film,
            entity_mask,
            pair_codes,
            &delta.film,
            &delta.h0_enc[..n * d],
            &delta.qkv0[..n * 3 * d],
            scratch,
        );

        let v4 = &mut scratch.v4;
        simd::rms_norm_into(
            tier,
            &v4.slots[0].h[..d],
            self.final_norm.as_slice(),
            RMS_NORM_EPS,
            &mut v4.normed[..d],
        );
        let val_h = &mut v4.val_h[..d];
        simd::gemm_packed64(
            tier,
            1,
            d,
            d,
            &v4.normed[..d],
            self.val_fc1.w.as_slice(),
            self.val_fc1.b.as_slice(),
            val_h,
        );
        simd::silu_inplace(tier, val_h);
        let val_out_pad = self.val_out_pad;
        let out_raw = &mut v4.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.val_fc2_w_pad.as_slice(),
            self.val_fc2_b_pad.as_slice(),
            out_raw,
        );
        decode_v4_value(base, out_raw)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_layer0_incremental<Sig: Copy + Eq>(
        &self,
        entities_flat: &[f32],
        goal: &[f32],
        goal_hash: u64,
        n: usize,
        entity_sigs: &[Sig],
        delta: &mut Layer0DeltaCache<Sig>,
        scratch: &mut CpuV4MoeNetScratch,
    ) -> bool {
        let base = &self.config.base;
        let d = base.d_model;
        let ed = base.entity_dim;
        let qkv_stride = 3 * d;
        let film_dim = if base.goal_dim > 0 {
            base.film_out_dim()
        } else {
            0
        };
        let tier = self.tier;
        let zero_b = self.zero_bias.as_slice();
        let layer0 = &self.layers[0];
        let n1_g = layer0.norm1.as_slice();

        assert_eq!(delta.d_model, d, "Layer0DeltaCache d_model mismatch");
        assert_eq!(delta.entity_dim, ed, "Layer0DeltaCache entity_dim mismatch");
        assert_eq!(delta.film_dim, film_dim, "Layer0DeltaCache film_dim mismatch");
        if self.film_proj.is_some() {
            assert_eq!(goal.len(), base.goal_dim);
        }

        let has_film = self.film_proj.is_some();
        let hit = delta.prepare_dirty_rows(self.model_gen, goal_hash, n, entity_sigs);
        let v4 = &mut scratch.v4;

        if hit {
            let k = delta.dirty_idx.len();
            if k == 0 {
                return has_film;
            }
            if k == 1 {
                let row = delta.dirty_idx[0];
                let ent_row = &entities_flat[row * ed..(row + 1) * ed];
                let h0_row = &mut delta.h0_enc[row * d..(row + 1) * d];
                simd::gemm_packed64(tier, 1, ed, d, ent_row, self.enc_w.as_slice(), zero_b, h0_row);
                if has_film {
                    let fg = &delta.film[..d];
                    let fb = &delta.film[d..2 * d];
                    simd::rms_norm_film_batch_into(
                        tier,
                        1,
                        d,
                        h0_row,
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        &mut v4.normed[..d],
                    );
                } else {
                    simd::rms_norm_batch_into(
                        tier,
                        1,
                        d,
                        h0_row,
                        n1_g,
                        RMS_NORM_EPS,
                        &mut v4.normed[..d],
                    );
                }
                simd::gemm_packed64(
                    tier,
                    1,
                    d,
                    qkv_stride,
                    &v4.normed[..d],
                    layer0.qkv_w.as_slice(),
                    zero_b,
                    &mut delta.qkv0[row * qkv_stride..(row + 1) * qkv_stride],
                );
                return has_film;
            }

            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.dirty_ent[idx * ed..(idx + 1) * ed]
                    .copy_from_slice(&entities_flat[row * ed..(row + 1) * ed]);
            }
            simd::gemm_packed64(
                tier,
                k,
                ed,
                d,
                &delta.dirty_ent[..k * ed],
                self.enc_w.as_slice(),
                zero_b,
                &mut delta.dirty_h0[..k * d],
            );
            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.h0_enc[row * d..(row + 1) * d]
                    .copy_from_slice(&delta.dirty_h0[idx * d..(idx + 1) * d]);
            }
            if has_film {
                let fg = &delta.film[..d];
                let fb = &delta.film[d..2 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    k,
                    d,
                    &delta.dirty_h0[..k * d],
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..k * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    k,
                    d,
                    &delta.dirty_h0[..k * d],
                    n1_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..k * d],
                );
            }
            simd::gemm_packed64(
                tier,
                k,
                d,
                qkv_stride,
                &v4.normed[..k * d],
                layer0.qkv_w.as_slice(),
                zero_b,
                &mut delta.dirty_qkv0[..k * qkv_stride],
            );
            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.qkv0[row * qkv_stride..(row + 1) * qkv_stride]
                    .copy_from_slice(&delta.dirty_qkv0[idx * qkv_stride..(idx + 1) * qkv_stride]);
            }
            return has_film;
        }

        if let Some(ref film_lin) = self.film_proj {
            simd::gemm_packed64(
                tier,
                1,
                base.goal_dim,
                film_dim,
                goal,
                film_lin.w.as_slice(),
                film_lin.b.as_slice(),
                &mut delta.film[..film_dim],
            );
        }
        simd::gemm_packed64(
            tier,
            n,
            ed,
            d,
            entities_flat,
            self.enc_w.as_slice(),
            zero_b,
            &mut delta.h0_enc[..n * d],
        );
        if has_film {
            let fg = &delta.film[..d];
            let fb = &delta.film[d..2 * d];
            simd::rms_norm_film_batch_into(
                tier,
                n,
                d,
                &delta.h0_enc[..n * d],
                n1_g,
                fg,
                fb,
                RMS_NORM_EPS,
                &mut v4.normed[..n * d],
            );
        } else {
            simd::rms_norm_batch_into(
                tier,
                n,
                d,
                &delta.h0_enc[..n * d],
                n1_g,
                RMS_NORM_EPS,
                &mut v4.normed[..n * d],
            );
        }
        simd::gemm_packed64(
            tier,
            n,
            d,
            qkv_stride,
            &v4.normed[..n * d],
            layer0.qkv_w.as_slice(),
            zero_b,
            &mut delta.qkv0[..n * qkv_stride],
        );
        has_film
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_from_l0<const VALUE_ONLY: bool>(
        &self,
        n: usize,
        has_film: bool,
        entity_mask: &[f32],
        pair_codes: &[u32],
        film: &[f32],
        h0_enc: &[f32],
        qkv0: &[f32],
        scratch: &mut CpuV4MoeNetScratch,
    ) {
        let base = &self.config.base;
        let d = base.d_model;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.tier;
        let zero_b = self.zero_bias.as_slice();
        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();
        let last_layer = self.layers.len() - 1;

        let v4 = &mut scratch.v4;
        let h_copy_len = if VALUE_ONLY && last_layer == 0 {
            d
        } else {
            n * d
        };
        let h_buf = &mut v4.slots[0].h[..n * d];
        h_buf[..h_copy_len].copy_from_slice(&h0_enc[..h_copy_len]);

        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            v4.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        v4.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let has_smolgen = if let Some(ref sg) = layer.smolgen {
                let h0 = &h_buf[..d];
                let wt = sg.w_t.as_slice();
                let sb = sg.b.as_slice();
                for head in 0..n_heads {
                    let (d0, d1) = simd::dot2_f32(
                        tier,
                        h0,
                        &wt[head * d..(head + 1) * d],
                        &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                    );
                    let alpha = d0 + sb[head];
                    let beta = d1 + sb[n_heads + head];
                    v4.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    v4.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            let qkv_slice: &[f32] = if l_idx == 0 {
                qkv0
            } else {
                let n1_g = layer.norm1.as_slice();
                if has_film {
                    let fg = &film[film_base..film_base + d];
                    let fb = &film[film_base + d..film_base + 2 * d];
                    simd::rms_norm_film_batch_into(
                        tier,
                        n,
                        d,
                        h_buf,
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        &mut v4.normed[..n * d],
                    );
                } else {
                    simd::rms_norm_batch_into(
                        tier,
                        n,
                        d,
                        h_buf,
                        n1_g,
                        RMS_NORM_EPS,
                        &mut v4.normed[..n * d],
                    );
                }
                simd::gemm_packed64(
                    tier,
                    n,
                    d,
                    qkv_stride,
                    &v4.normed[..n * d],
                    layer.qkv_w.as_slice(),
                    zero_b,
                    &mut v4.qkv[..n * qkv_stride],
                );
                &v4.qkv[..n * qkv_stride]
            };

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &self.baked_pair_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &self.baked_pair_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &v4.smolgen_g1[..n_heads],
                    &v4.smolgen_g2[..n_heads],
                ))
            } else {
                None
            };

            let m_out = if VALUE_ONLY && l_idx == last_layer {
                simd::self_attend_v4_query0(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    qkv_slice,
                    &pair_codes[..n],
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..d],
                );
                1
            } else {
                simd::self_attend_v4(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    qkv_slice,
                    pair_codes,
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_kt,
                    &mut v4.attn_vh,
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..n * d],
                );
                n
            };

            simd::gemm_packed64(
                tier,
                m_out,
                d,
                d,
                &v4.attn_ctx[..m_out * d],
                layer.o_w.as_slice(),
                zero_b,
                &mut v4.attn_out[..m_out * d],
            );
            simd::add_inplace(tier, &mut h_buf[..m_out * d], &v4.attn_out[..m_out * d]);

            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &film[film_base + 2 * d..film_base + 3 * d];
                let fb = &film[film_base + 3 * d..film_base + 4 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    m_out,
                    d,
                    &h_buf[..m_out * d],
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    m_out,
                    d,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                );
            }

            layer.ffn.forward(
                &v4.normed[..m_out * d],
                Some(&entity_mask[..m_out]),
                &mut v4.ffn_out[..m_out * d],
                None,
                &mut scratch.moe,
            );
            simd::add_inplace(tier, &mut h_buf[..m_out * d], &v4.ffn_out[..m_out * d]);
        }
    }

    fn ensure_policy_kv(&self, scratch: &mut CpuV4MoeNetScratch) {
        let base = &self.config.base;
        let tier = self.tier;
        let v4 = &mut scratch.v4;
        let active = v4.active_slot;
        assert!(
            v4.slot_keys[active].valid,
            "forward_trunk must run before forward_policy_q"
        );
        if v4.slots[active].kv_valid
            && v4.slots[active].kv_tier == tier
            && v4.slots[active].kv_model_gen == self.model_gen
            && v4.slot_keys[active].model_gen == self.model_gen
        {
            return;
        }
        let n = v4.slots[active].n_entities;
        let d = base.d_model;
        let d_pol = base.d_pol;
        let n_pol_heads = base.n_pol_heads;
        let pol_head_dim = base.pol_head_dim();
        let zero_b = self.zero_bias.as_slice();

        v4.ensure_trunk_capacity(n);
        let slot = &mut v4.slots[active];
        slot.ensure_entities(n, d, d_pol);
        let h = &slot.h[..n * d];
        let kvat_stride = 4 * d_pol;
        let pol_kvat = &mut v4.pol_kvat_tmp[..n * kvat_stride];

        simd::gemm_packed64(
            tier,
            n,
            d,
            kvat_stride,
            h,
            self.pol_kvat_w.as_slice(),
            zero_b,
            pol_kvat,
        );
        simd::pack_kv_all_heads(
            tier,
            n,
            n_pol_heads,
            pol_head_dim,
            pol_kvat,
            kvat_stride,
            &pol_kvat[d_pol..],
            kvat_stride,
            &slot.entity_mask[..n],
            &mut slot.pol_mask_bias,
            &mut slot.pol_kt,
            &mut slot.pol_vh,
        );
        for i in 0..n {
            let src_a = i * kvat_stride + 2 * d_pol;
            let src_t = src_a + d_pol;
            let dst = i * d_pol;
            slot.pol_actor[dst..dst + d_pol].copy_from_slice(&pol_kvat[src_a..src_a + d_pol]);
            slot.pol_target[dst..dst + d_pol].copy_from_slice(&pol_kvat[src_t..src_t + d_pol]);
        }
        slot.kv_tier = tier;
        slot.kv_model_gen = self.model_gen;
        slot.kv_valid = true;
    }

    fn run_policy_q_hidden(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &mut CpuV4MoeNetScratch,
    ) {
        let base = &self.config.base;
        let n_act = actor_indices.len();
        assert_eq!(target_indices.len(), n_act, "target_indices length mismatch");
        assert_eq!(
            actions_flat.len(),
            n_act * base.action_dim,
            "actions_flat length mismatch"
        );

        self.ensure_policy_kv(scratch);
        let v4 = &mut scratch.v4;
        v4.ensure_action_capacity(n_act);

        let d_pol = base.d_pol;
        let n_pol_heads = base.n_pol_heads;
        let pol_head_dim = base.pol_head_dim();
        let tier = self.tier;

        simd::gemm_packed64(
            tier,
            n_act,
            base.action_dim,
            d_pol,
            actions_flat,
            self.act_proj.w.as_slice(),
            self.act_proj.b.as_slice(),
            &mut v4.q_act[..n_act * d_pol],
        );

        let slot = &v4.slots[v4.active_slot];
        let n_ent = slot.n_entities;
        let pol_actor = &slot.pol_actor[..n_ent * d_pol];
        let pol_target = &slot.pol_target[..n_ent * d_pol];

        for a in 0..n_act {
            let qa = &mut v4.q_act[a * d_pol..(a + 1) * d_pol];
            let a_idx = actor_indices[a];
            if a_idx >= 0 && (a_idx as usize) < n_ent {
                let off = (a_idx as usize) * d_pol;
                simd::add_inplace(tier, qa, &pol_actor[off..off + d_pol]);
            }
            let t_idx = target_indices[a];
            if t_idx >= 0 && (t_idx as usize) < n_ent {
                let off = (t_idx as usize) * d_pol;
                simd::add_inplace(tier, qa, &pol_target[off..off + d_pol]);
            }
        }

        simd::attend_shared_kv_prepacked(
            tier,
            n_act,
            n_ent,
            n_pol_heads,
            pol_head_dim,
            &v4.q_act[..n_act * d_pol],
            &slot.pol_kt,
            &slot.pol_vh,
            &slot.pol_mask_bias,
            &mut v4.attn_probs,
            &mut v4.pol_ctx[..n_act * d_pol],
        );

        simd::gemm_packed64(
            tier,
            n_act,
            d_pol,
            d_pol,
            &v4.pol_ctx[..n_act * d_pol],
            self.pol_o.w.as_slice(),
            self.pol_o.b.as_slice(),
            &mut v4.pol_o_out[..n_act * d_pol],
        );
        simd::add_inplace(tier, &mut v4.pol_o_out[..n_act * d_pol], &v4.q_act[..n_act * d_pol]);

        simd::gemm_packed64(
            tier,
            n_act,
            d_pol,
            d_pol,
            &v4.pol_o_out[..n_act * d_pol],
            self.pol_fc1.w.as_slice(),
            self.pol_fc1.b.as_slice(),
            &mut v4.pol_h[..n_act * d_pol],
        );
        simd::silu_inplace(tier, &mut v4.pol_h[..n_act * d_pol]);
    }

    pub fn forward_policy_q_into(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &mut CpuV4MoeNetScratch,
        out_policy: &mut [f32],
        out_q: &mut [f32],
    ) {
        let n_act = actor_indices.len();
        assert!(
            out_policy.len() >= n_act && out_q.len() >= n_act,
            "forward_policy_q_into output slice too short"
        );
        if n_act == 0 {
            return;
        }
        self.run_policy_q_hidden(actions_flat, actor_indices, target_indices, scratch);
        let d_pol = self.config.base.d_pol;
        let tier = self.tier;
        let w0 = &self.pol_fc2_w0.as_slice()[..d_pol];
        let w1 = &self.pol_fc2_w1.as_slice()[..d_pol];
        let [b0, b1] = self.pol_fc2_b;
        simd::dot2_batch_bias(
            tier,
            n_act,
            d_pol,
            &scratch.v4.pol_h[..n_act * d_pol],
            w0,
            w1,
            b0,
            b1,
            &mut out_policy[..n_act],
            &mut out_q[..n_act],
        );
    }

    pub fn forward_policy_q<'a>(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &'a mut CpuV4MoeNetScratch,
    ) -> (&'a [f32], &'a [f32]) {
        let n_act = actor_indices.len();
        if n_act == 0 {
            return (&[], &[]);
        }
        self.run_policy_q_hidden(actions_flat, actor_indices, target_indices, scratch);
        let d_pol = self.config.base.d_pol;
        let tier = self.tier;
        let w0 = &self.pol_fc2_w0.as_slice()[..d_pol];
        let w1 = &self.pol_fc2_w1.as_slice()[..d_pol];
        let [b0, b1] = self.pol_fc2_b;
        simd::dot2_batch_bias(
            tier,
            n_act,
            d_pol,
            &scratch.v4.pol_h[..n_act * d_pol],
            w0,
            w1,
            b0,
            b1,
            &mut scratch.v4.policy_logits[..n_act],
            &mut scratch.v4.sibling_q[..n_act],
        );
        (&scratch.v4.policy_logits[..n_act], &scratch.v4.sibling_q[..n_act])
    }

    /// Evaluates the FP32 Sparse MoE Transformer trunk across `inputs.len()` independent states
    /// (supporting mixed entity counts `N_i`) by concatenating token rows into batched GEMMs +
    /// one batched MoE FFN per layer and chunking internally for L2 locality. Populates
    /// `scratch.tokens()` / `scratch.state_tokens(i)`.
    pub fn forward_trunk_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4MoeNetBatchScratch,
    ) {
        let b_total = inputs.len();
        if b_total == 0 {
            scratch.batch_len = 0;
            scratch.total_tokens = 0;
            scratch.offsets[0] = 0;
            return;
        }
        let d = self.config.base.d_model;
        if scratch.offsets.len() < b_total + 1 {
            scratch.offsets.resize(b_total + 1, 0);
        }
        scratch.offsets[0] = 0;
        let mut total_m = 0usize;
        for (i, s) in inputs.iter().enumerate() {
            total_m += s.entity_mask.len();
            scratch.offsets[i + 1] = total_m;
        }
        if scratch.h.len() < total_m * d {
            scratch.h.resize(total_m * d, 0.0);
        }

        let max_b = scratch.max_batch;
        let max_tok = scratch.max_chunk_tokens;
        let mut start = 0usize;
        while start < b_total {
            let (end, chunk_m, max_n) = next_batch_chunk_end(inputs, start, max_b, max_tok);
            let tok_base = scratch.offsets[start];
            self.run_trunk_chunk_into_h(
                &inputs[start..end],
                tok_base,
                chunk_m,
                max_n,
                true,
                scratch,
            );
            start = end;
        }
        scratch.batch_len = b_total;
        scratch.total_tokens = total_m;
    }

    /// Evaluates FP32 Sparse MoE trunk + value head across `inputs.len()` independent states
    /// (supporting mixed entity counts `N_i`) into `out[..inputs.len()]` with **0 steady-state
    /// heap allocations**, compounding batched MoE expert routing with Wave 22 final-layer `H[0]`
    /// pruning and automatic chunk rollover when `inputs.len() > scratch.max_batch`.
    pub fn eval_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4MoeNetBatchScratch,
        out: &mut [CpuV4Value],
    ) {
        let b_total = inputs.len();
        assert!(
            out.len() >= b_total,
            "CpuV4MoeNet::eval_batch: output slice len {} < inputs len {}",
            out.len(),
            b_total
        );
        if b_total == 0 {
            return;
        }

        let base = &self.config.base;
        let d = base.d_model;
        let tier = self.tier;
        let val_out_pad = self.val_out_pad;
        let fn_g = self.final_norm.as_slice();
        let max_b = scratch.max_batch;
        let max_tok = scratch.max_chunk_tokens;

        let mut start = 0usize;
        while start < b_total {
            let (end, chunk_m, max_n) = next_batch_chunk_end(inputs, start, max_b, max_tok);
            let chunk_b = end - start;
            if scratch.h.len() < chunk_m * d {
                scratch.h.resize(chunk_m * d, 0.0);
            }
            self.run_trunk_chunk_into_h(
                &inputs[start..end],
                0,
                chunk_m,
                max_n,
                false,
                scratch,
            );

            simd::rms_norm_batch_inplace(
                tier,
                chunk_b,
                d,
                &mut scratch.val_h0_batch[..chunk_b * d],
                fn_g,
                RMS_NORM_EPS,
            );

            simd::gemm_packed64(
                tier,
                chunk_b,
                d,
                d,
                &scratch.val_h0_batch[..chunk_b * d],
                self.val_fc1.w.as_slice(),
                self.val_fc1.b.as_slice(),
                &mut scratch.val_h_batch[..chunk_b * d],
            );
            simd::silu_inplace(tier, &mut scratch.val_h_batch[..chunk_b * d]);
            simd::gemm_packed64(
                tier,
                chunk_b,
                d,
                val_out_pad,
                &scratch.val_h_batch[..chunk_b * d],
                self.val_fc2_w_pad.as_slice(),
                self.val_fc2_b_pad.as_slice(),
                &mut scratch.val_out_batch[..chunk_b * val_out_pad],
            );

            for b in 0..chunk_b {
                out[start + b] = decode_v4_value(
                    base,
                    &scratch.val_out_batch[b * val_out_pad..(b + 1) * val_out_pad],
                );
            }
            start = end;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_chunk_into_h(
        &self,
        chunk: &[V4StateRef<'_>],
        tok_base: usize,
        chunk_m: usize,
        max_n: usize,
        apply_final_norm: bool,
        scratch: &mut CpuV4MoeNetBatchScratch,
    ) {
        let base = &self.config.base;
        let chunk_b = chunk.len();
        let d = base.d_model;
        let entity_dim = base.entity_dim;
        let goal_dim = base.goal_dim;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.tier;

        scratch.ensure_chunk_capacity(chunk_b, chunk_m, max_n);

        // Validate inputs, build local token offsets [0..=chunk_b], and concatenate entity masks.
        scratch.chunk_offsets[0] = 0;
        let mut cursor = 0usize;
        for (b, s) in chunk.iter().enumerate() {
            let n_b = s.entity_mask.len();
            assert!(n_b >= 1, "at least GlobalSummary token 0 is required");
            assert_eq!(s.entities_flat.len(), n_b * entity_dim);
            assert_eq!(s.pair_codes.len(), n_b * n_b);
            if goal_dim > 0 {
                assert_eq!(s.goal.len(), goal_dim);
            }
            scratch.chunk_mask[cursor..cursor + n_b].copy_from_slice(s.entity_mask);
            scratch.chunk_tok0_mask[b] = s.entity_mask[0];
            cursor += n_b;
            scratch.chunk_offsets[b + 1] = cursor;
        }
        debug_assert_eq!(cursor, chunk_m);

        // 0. Batched Goal-FiLM: [chunk_b, goal_dim] -> [chunk_b, film_dim]
        let film_dim = if goal_dim > 0 { base.film_out_dim() } else { 0 };
        let has_film = if let Some(ref film_lin) = self.film_proj {
            let goals_src: &[f32] = if chunk_b == 1 {
                chunk[0].goal
            } else {
                for (b, s) in chunk.iter().enumerate() {
                    scratch.goals_batch[b * goal_dim..(b + 1) * goal_dim].copy_from_slice(s.goal);
                }
                &scratch.goals_batch[..chunk_b * goal_dim]
            };
            simd::gemm_packed64(
                tier,
                chunk_b,
                goal_dim,
                film_dim,
                goals_src,
                film_lin.w.as_slice(),
                film_lin.b.as_slice(),
                &mut scratch.film_batch[..chunk_b * film_dim],
            );
            true
        } else {
            false
        };

        let zero_b = self.zero_bias.as_slice();
        let h_buf = &mut scratch.h[tok_base * d..(tok_base + chunk_m) * d];

        // 1. Batched input projection: H = entities @ enc_w ([chunk_m, entity_dim] -> [chunk_m, d])
        let entities_src: &[f32] = if chunk_b == 1 {
            chunk[0].entities_flat
        } else {
            for (b, s) in chunk.iter().enumerate() {
                let off = scratch.chunk_offsets[b];
                let n_b = scratch.chunk_offsets[b + 1] - off;
                scratch.entities_batch[off * entity_dim..(off + n_b) * entity_dim]
                    .copy_from_slice(s.entities_flat);
            }
            &scratch.entities_batch[..chunk_m * entity_dim]
        };
        simd::gemm_packed64(
            tier,
            chunk_m,
            entity_dim,
            d,
            entities_src,
            self.enc_w.as_slice(),
            zero_b,
            h_buf,
        );

        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();

        // 2. Transformer layers: batched QKV/o_proj + per-state Self-Attn + ONE batched MoE FFN.
        let last_layer = self.layers.len() - 1;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let prune_to_tok0 = !apply_final_norm && l_idx == last_layer;

            // 2a. Pre-RMSNorm (+ per-state Goal-FiLM) for Self-Attention
            let n1_g = layer.norm1.as_slice();
            if has_film {
                for b in 0..chunk_b {
                    let off = scratch.chunk_offsets[b];
                    let end_off = scratch.chunk_offsets[b + 1];
                    let n_b = end_off - off;
                    let f_off = b * film_dim + film_base;
                    let fg = &scratch.film_batch[f_off..f_off + d];
                    let fb = &scratch.film_batch[f_off + d..f_off + 2 * d];
                    simd::rms_norm_film_batch_into(
                        tier,
                        n_b,
                        d,
                        &h_buf[off * d..end_off * d],
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        &mut scratch.buf_d0[off * d..end_off * d],
                    );
                }
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    chunk_m,
                    d,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    &mut scratch.buf_d0[..chunk_m * d],
                );
            }

            // Batched QKV projection: [chunk_m, d] -> [chunk_m, 3*d]
            simd::gemm_packed64(
                tier,
                chunk_m,
                d,
                qkv_stride,
                &scratch.buf_d0[..chunk_m * d],
                layer.qkv_w.as_slice(),
                zero_b,
                &mut scratch.qkv[..chunk_m * qkv_stride],
            );

            // Per-state Smolgen + 2D PairBias Self-Attention (h_buf still holds pre-layer tokens!)
            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &self.baked_pair_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut2_slice = layer.smolgen.as_ref().map(|_| {
                &self.baked_pair_lut
                    [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len]
            });

            for (b, s) in chunk.iter().enumerate() {
                let off = scratch.chunk_offsets[b];
                let n_b = scratch.chunk_offsets[b + 1] - off;
                let n_pad16 = n_b.div_ceil(16) * 16;

                let lut_layer2 = if let (Some(sg), Some(l2)) = (layer.smolgen.as_ref(), lut2_slice)
                {
                    let h0 = &h_buf[off * d..(off + 1) * d];
                    let wt = sg.w_t.as_slice();
                    let sb = sg.b.as_slice();
                    for head in 0..n_heads {
                        let (d0, d1) = simd::dot2_f32(
                            tier,
                            h0,
                            &wt[head * d..(head + 1) * d],
                            &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                        );
                        let alpha = d0 + sb[head];
                        let beta = d1 + sb[n_heads + head];
                        scratch.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                        scratch.smolgen_g2[head] = 0.5 * beta.tanh();
                    }
                    Some((
                        l2,
                        &scratch.smolgen_g1[..n_heads],
                        &scratch.smolgen_g2[..n_heads],
                    ))
                } else {
                    None
                };

                for j in 0..n_b {
                    scratch.attn_mask_bias[j] = (1.0 - s.entity_mask[j]) * (-1e9f32);
                }
                scratch.attn_mask_bias[n_b..n_pad16].fill(-1e9f32);

                if prune_to_tok0 {
                    simd::self_attend_v4_query0(
                        tier,
                        n_b,
                        n_heads,
                        head_dim,
                        &scratch.qkv[off * qkv_stride..(off + n_b) * qkv_stride],
                        &s.pair_codes[..n_b],
                        lut_layer1,
                        lut_layer2,
                        lut_entries,
                        &scratch.attn_mask_bias[..n_pad16],
                        &mut scratch.attn_probs,
                        &mut scratch.buf_d0[b * d..(b + 1) * d],
                    );
                    scratch.val_h0_batch[b * d..(b + 1) * d]
                        .copy_from_slice(&h_buf[off * d..(off + 1) * d]);
                } else {
                    simd::self_attend_v4(
                        tier,
                        n_b,
                        n_heads,
                        head_dim,
                        &scratch.qkv[off * qkv_stride..(off + n_b) * qkv_stride],
                        s.pair_codes,
                        lut_layer1,
                        lut_layer2,
                        lut_entries,
                        &scratch.attn_mask_bias[..n_pad16],
                        &mut scratch.attn_kt,
                        &mut scratch.attn_vh,
                        &mut scratch.attn_probs,
                        &mut scratch.buf_d0[off * d..(off + n_b) * d],
                    );
                }
            }

            if prune_to_tok0 {
                // Compacted final-layer o_proj + residual + norm2 + MoE FFN on ONLY chunk_b rows!
                let h0_out = &mut scratch.val_h0_batch[..chunk_b * d];
                simd::gemm_packed64(
                    tier,
                    chunk_b,
                    d,
                    d,
                    &scratch.buf_d0[..chunk_b * d],
                    layer.o_w.as_slice(),
                    zero_b,
                    &mut scratch.buf_d1[..chunk_b * d],
                );
                simd::add_inplace(tier, h0_out, &scratch.buf_d1[..chunk_b * d]);

                let n2_g = layer.norm2.as_slice();
                if has_film {
                    for b in 0..chunk_b {
                        let f_off = b * film_dim + film_base;
                        let fg = &scratch.film_batch[f_off + 2 * d..f_off + 3 * d];
                        let fb = &scratch.film_batch[f_off + 3 * d..f_off + 4 * d];
                        simd::rms_norm_film_batch_into(
                            tier,
                            1,
                            d,
                            &h0_out[b * d..(b + 1) * d],
                            n2_g,
                            fg,
                            fb,
                            RMS_NORM_EPS,
                            &mut scratch.buf_d0[b * d..(b + 1) * d],
                        );
                    }
                } else {
                    simd::rms_norm_batch_into(
                        tier,
                        chunk_b,
                        d,
                        h0_out,
                        n2_g,
                        RMS_NORM_EPS,
                        &mut scratch.buf_d0[..chunk_b * d],
                    );
                }

                layer.ffn.forward(
                    &scratch.buf_d0[..chunk_b * d],
                    Some(&scratch.chunk_tok0_mask[..chunk_b]),
                    &mut scratch.buf_d1[..chunk_b * d],
                    None,
                    &mut scratch.moe,
                );
                simd::add_inplace(tier, h0_out, &scratch.buf_d1[..chunk_b * d]);
            } else {
                // Batched output projection + residual
                simd::gemm_packed64(
                    tier,
                    chunk_m,
                    d,
                    d,
                    &scratch.buf_d0[..chunk_m * d],
                    layer.o_w.as_slice(),
                    zero_b,
                    &mut scratch.buf_d1[..chunk_m * d],
                );
                simd::add_inplace(tier, h_buf, &scratch.buf_d1[..chunk_m * d]);

                // 2b. Pre-RMSNorm (+ per-state Goal-FiLM) for MoE FFN
                let n2_g = layer.norm2.as_slice();
                if has_film {
                    for b in 0..chunk_b {
                        let off = scratch.chunk_offsets[b];
                        let end_off = scratch.chunk_offsets[b + 1];
                        let n_b = end_off - off;
                        let f_off = b * film_dim + film_base;
                        let fg = &scratch.film_batch[f_off + 2 * d..f_off + 3 * d];
                        let fb = &scratch.film_batch[f_off + 3 * d..f_off + 4 * d];
                        simd::rms_norm_film_batch_into(
                            tier,
                            n_b,
                            d,
                            &h_buf[off * d..end_off * d],
                            n2_g,
                            fg,
                            fb,
                            RMS_NORM_EPS,
                            &mut scratch.buf_d0[off * d..end_off * d],
                        );
                    }
                } else {
                    simd::rms_norm_batch_into(
                        tier,
                        chunk_m,
                        d,
                        h_buf,
                        n2_g,
                        RMS_NORM_EPS,
                        &mut scratch.buf_d0[..chunk_m * d],
                    );
                }

                // ONE single batched MoE FFN across ALL chunk_m tokens of the chunk!
                layer.ffn.forward(
                    &scratch.buf_d0[..chunk_m * d],
                    Some(&scratch.chunk_mask[..chunk_m]),
                    &mut scratch.buf_d1[..chunk_m * d],
                    None,
                    &mut scratch.moe,
                );
                simd::add_inplace(tier, h_buf, &scratch.buf_d1[..chunk_m * d]);
            }
        }

        if apply_final_norm {
            simd::rms_norm_batch_inplace(
                tier,
                chunk_m,
                d,
                h_buf,
                self.final_norm.as_slice(),
                RMS_NORM_EPS,
            );
        }
    }
}

#[derive(Debug, Clone)]
struct PackedMoeLayerVnni {
    norm1: AlignedBuf,
    qkv: PackedI8Matrix,
    o_proj: PackedI8Matrix,
    norm2: AlignedBuf,
    smolgen: Option<PackedSmolgen>,
    ffn: CpuV4VnniMoeFfn,
}

/// Zero-allocation universal `W8/u7` SIMD end-to-end Sparse MoE Transformer (`AVX-512 VNNI`,
/// `AVX-VNNI`, `AVX2`, `Scalar`) with **0 ULP bit-exact** parity across all 4 `VnniBackend`s.
#[derive(Debug)]
pub struct CpuV4VnniMoeNet {
    config: V4MoeConfig,
    baked_pair_lut: Vec<f32>,
    enc_proj: PackedI8Matrix,
    film_proj: Option<PackedI8Linear>,
    layers: Vec<PackedMoeLayerVnni>,
    final_norm: AlignedBuf,
    val_fc1: PackedI8Linear,
    val_fc2_w_pad: AlignedBuf,
    val_fc2_b_pad: AlignedBuf,
    val_out_pad: usize,
    act_proj: PackedI8Linear,
    pol_kvat: PackedI8Matrix,
    pol_o: PackedI8Linear,
    pol_fc1: PackedI8Linear,
    pol_fc2_w0: AlignedBuf,
    pol_fc2_w1: AlignedBuf,
    pol_fc2_b: [f32; 2],
    backend: VnniBackend,
    fp32_tier: SimdTier,
    model_gen: usize,
}

impl Clone for CpuV4VnniMoeNet {
    fn clone(&self) -> Self {
        Self {
            config: self.config,
            baked_pair_lut: self.baked_pair_lut.clone(),
            enc_proj: self.enc_proj.clone(),
            film_proj: self.film_proj.clone(),
            layers: self.layers.clone(),
            final_norm: self.final_norm.clone(),
            val_fc1: self.val_fc1.clone(),
            val_fc2_w_pad: self.val_fc2_w_pad.clone(),
            val_fc2_b_pad: self.val_fc2_b_pad.clone(),
            val_out_pad: self.val_out_pad,
            act_proj: self.act_proj.clone(),
            pol_kvat: self.pol_kvat.clone(),
            pol_o: self.pol_o.clone(),
            pol_fc1: self.pol_fc1.clone(),
            pol_fc2_w0: self.pol_fc2_w0.clone(),
            pol_fc2_w1: self.pol_fc2_w1.clone(),
            pol_fc2_b: self.pol_fc2_b,
            backend: self.backend,
            fp32_tier: self.fp32_tier,
            model_gen: next_model_gen(),
        }
    }
}

// Keep pub(crate) panicking W8 constructors in `v4_vnni.rs` (outside Wave 45C ownership) free of
// `-D dead_code` after migrating all MoE loaders and `from_parts` to fallible `try_from_*`.
const _: () = {
    let _ = (
        PackedI8Matrix::from_f32,
        PackedI8Matrix::from_concat4_f32,
        PackedI8Linear::from_f32,
    );
};

impl CpuV4VnniMoeNet {
    /// Quantizes an FP32 [`CpuV4MoeNet`] into a single-representation `W8/u7` `CpuV4VnniMoeNet`.
    /// Fallibly quantizes a `CpuV4MoeNet` into a single-representation `W8/u7` [`CpuV4VnniMoeNet`],
    /// returning `Err` on non-finite values or W8 quantization scale/sum overflow.
    pub fn try_from_fp32(src: &CpuV4MoeNet) -> Result<Self, String> {
        let layer_ffns = src
            .layers
            .iter()
            .map(|l| CpuV4VnniMoeFfn::try_from_fp32(&l.ffn))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::from_parts(src.config, &src.trunk_weights, layer_ffns)?.with_fp32_tier(src.tier))
    }

    pub fn from_fp32(src: &CpuV4MoeNet) -> Self {
        Self::try_from_fp32(src)
            .unwrap_or_else(|err| panic!("CpuV4VnniMoeNet::from_fp32: {err}"))
    }

    pub fn from_parts(
        config: V4MoeConfig,
        trunk_weights: &[f32],
        layer_ffns: Vec<CpuV4VnniMoeFfn>,
    ) -> Result<Self, String> {
        config.validate()?;
        let base = &config.base;
        let layout = V4MoeTrunkLayout::compute(base);
        if trunk_weights.len() != layout.total_trunk_params {
            return Err(format!(
                "v4 VNNI MoE trunk weight len {} != expected {}",
                trunk_weights.len(),
                layout.total_trunk_params
            ));
        }
        if let Some(idx) = trunk_weights.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "v4 VNNI MoE trunk weight at index {idx} is non-finite (NaN or Inf)"
            ));
        }
        if layer_ffns.len() != base.n_layers {
            return Err(format!(
                "v4 VNNI MoE layer_ffns count {} != n_layers ({})",
                layer_ffns.len(),
                base.n_layers
            ));
        }
        for (l, ffn) in layer_ffns.iter().enumerate() {
            if ffn.d_model != base.d_model
                || ffn.num_routed_experts != config.num_routed_experts
                || ffn.top_k != config.top_k
                || ffn.shared_d_ff != config.shared_d_ff
                || ffn.expert_d_ff != config.expert_d_ff
            {
                return Err(format!("v4 VNNI MoE layer {l} FFN dimensions mismatch config"));
            }
            check_finite_slice(&ffn.routing_bias, "v4 VNNI MoE layer FFN routing_bias")?;
        }

        let flat = trunk_weights;
        let baked_pair_lut = bake_moe_pair_luts(base, &layout, flat);
        let backend = active_vnni_backend();
        let fp32_tier = simd::active_tier();

        let q_mat = |sl: MatrixSlice| -> Result<PackedI8Matrix, String> {
            PackedI8Matrix::try_from_f32(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                sl.d_in,
                sl.d_out,
            )
            .map_err(String::from)
        };
        let q_lin = |sl: LinearSlice| -> Result<PackedI8Linear, String> {
            PackedI8Linear::try_from_f32(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                &flat[sl.b_off..sl.b_off + sl.d_out],
                sl.d_in,
                sl.d_out,
            )
            .map_err(String::from)
        };
        let pack_vec =
            |sl: VecSlice| AlignedBuf::from_slice_padded(&flat[sl.off..sl.off + sl.len]);

        let layers = layout
            .layers
            .iter()
            .zip(layer_ffns)
            .enumerate()
            .map(|(i, (l, ffn))| -> Result<PackedMoeLayerVnni, String> {
                Ok(PackedMoeLayerVnni {
                    norm1: pack_vec(l.norm1),
                    qkv: q_mat(l.qkv)?,
                    o_proj: q_mat(l.o_proj)?,
                    norm2: pack_vec(l.norm2),
                    smolgen: layout
                        .smolgen_projs
                        .get(i)
                        .map(|&sl| PackedSmolgen::from_flat(sl, flat)),
                    ffn: ffn.with_backend(backend).with_fp32_tier(fp32_tier),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let val_out = base.val_out_dim();
        let val_out_pad = val_out.div_ceil(16) * 16;
        let mut val_fc2_w_pad = AlignedBuf::zeros(simd::pack_o64_len(base.d_model, val_out_pad));
        let mut val_fc2_b_pad = AlignedBuf::zeros(val_out_pad);
        PackedV4Weights::pack_val_fc2(
            base,
            layout.val_fc2,
            flat,
            val_out_pad,
            &mut val_fc2_w_pad,
            &mut val_fc2_b_pad,
        );

        let mut pol_fc2_w0 = AlignedBuf::zeros(base.d_pol);
        let mut pol_fc2_w1 = AlignedBuf::zeros(base.d_pol);
        let pol_fc2_b = PackedV4Weights::pack_pol_fc2(
            base,
            layout.pol_fc2,
            flat,
            &mut pol_fc2_w0,
            &mut pol_fc2_w1,
        );

        Ok(Self {
            config,
            baked_pair_lut,
            enc_proj: q_mat(layout.enc_proj)?,
            film_proj: layout.film_proj.map(q_lin).transpose()?,
            layers,
            final_norm: pack_vec(layout.final_norm),
            val_fc1: q_lin(layout.val_fc1)?,
            val_fc2_w_pad,
            val_fc2_b_pad,
            val_out_pad,
            act_proj: q_lin(layout.act_proj)?,
            pol_kvat: PackedI8Matrix::try_from_concat4_f32(
                &flat[layout.pol_k.w_off..layout.pol_k.w_off + base.d_model * base.d_pol],
                &flat[layout.pol_v.w_off..layout.pol_v.w_off + base.d_model * base.d_pol],
                &flat[layout.actor_proj.w_off..layout.actor_proj.w_off + base.d_model * base.d_pol],
                &flat[layout.target_proj.w_off
                    ..layout.target_proj.w_off + base.d_model * base.d_pol],
                base.d_model,
                base.d_pol,
            )
            .map_err(String::from)?,
            pol_o: q_lin(layout.pol_o)?,
            pol_fc1: q_lin(layout.pol_fc1)?,
            pol_fc2_w0,
            pol_fc2_w1,
            pol_fc2_b,
            backend,
            fp32_tier,
            model_gen: next_model_gen(),
        })
    }

    pub fn load_cbin_v6(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        load_cbin_v6_vnni_moe_net(path, expected_schema_hash)
    }

    #[inline]
    pub const fn config(&self) -> &V4MoeConfig {
        &self.config
    }

    #[inline]
    pub const fn backend(&self) -> VnniBackend {
        self.backend
    }

    #[inline]
    pub fn with_backend(mut self, backend: VnniBackend) -> Self {
        backend.assert_supported();
        if self.backend != backend {
            self.backend = backend;
            for layer in &mut self.layers {
                layer.ffn.backend = backend;
            }
            self.model_gen = next_model_gen();
        }
        self
    }

    #[inline]
    pub const fn fp32_tier(&self) -> SimdTier {
        self.fp32_tier
    }

    #[inline]
    pub fn with_fp32_tier(mut self, tier: SimdTier) -> Self {
        tier.assert_supported();
        if self.fp32_tier != tier {
            self.fp32_tier = tier;
            for layer in &mut self.layers {
                layer.ffn.fp32_tier = tier;
            }
            self.model_gen = next_model_gen();
        }
        self
    }

    pub fn resident_bytes(&self) -> usize {
        let mut total = self.baked_pair_lut.len() * 4;
        total += self.enc_proj.resident_bytes();
        if let Some(ref fp) = self.film_proj {
            total += fp.resident_bytes();
        }
        for l in &self.layers {
            total += (l.norm1.as_slice().len() + l.norm2.as_slice().len()) * 4;
            total += l.qkv.resident_bytes() + l.o_proj.resident_bytes() + l.ffn.resident_bytes();
            if let Some(ref sg) = l.smolgen {
                total += (sg.w_t.as_slice().len() + sg.b.as_slice().len()) * 4;
            }
        }
        total += self.final_norm.as_slice().len() * 4;
        total += self.val_fc1.resident_bytes()
            + (self.val_fc2_w_pad.as_slice().len() + self.val_fc2_b_pad.as_slice().len()) * 4;
        total += self.act_proj.resident_bytes()
            + self.pol_kvat.resident_bytes()
            + self.pol_o.resident_bytes()
            + self.pol_fc1.resident_bytes()
            + (self.pol_fc2_w0.as_slice().len() + self.pol_fc2_w1.as_slice().len() + 2) * 4;
        total
    }

    /// Monotonic generation ID uniquely identifying this model instance and weight/routing state.
    #[inline]
    pub const fn model_gen(&self) -> usize {
        self.model_gen
    }

    /// Seeds a keyed `TrunkCache` slot in `scratch` from precomputed final normalized trunk
    /// tokens (e.g. `CpuV4VnniMoeNetBatchScratch::state_tokens(i)`), setting `active_slot` so
    /// subsequent `forward_value`, `forward_policy_q_into`, and `forward_trunk_cached` hits work
    /// with 0 allocs.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_keyed_trunk_slot(
        &self,
        scratch: &mut CpuV4VnniMoeNetScratch,
        state_hash: u64,
        goal_hash: u64,
        n_entities: usize,
        h_normed: &[f32],
        entity_mask: &[f32],
    ) -> usize {
        scratch.vnni.insert_keyed_trunk_slot(
            self.model_gen,
            state_hash,
            goal_hash,
            n_entities,
            h_normed,
            entity_mask,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_cached(
        &self,
        state_hash: u64,
        goal_hash: u64,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4VnniMoeNetScratch,
    ) -> bool {
        let model_gen = self.model_gen;
        for (idx, key) in scratch.vnni.v4.slot_keys.iter().enumerate() {
            if key.valid
                && key.keyed
                && key.model_gen == model_gen
                && key.state_hash == state_hash
                && key.goal_hash == goal_hash
            {
                scratch.vnni.v4.active_slot = idx;
                return true;
            }
        }
        let slot_idx = scratch.vnni.v4.next_evict;
        let next = slot_idx + 1;
        scratch.vnni.v4.next_evict = if next == scratch.vnni.v4.slot_keys.len() { 0 } else { next };
        self.run_trunk_into_slot(
            slot_idx,
            true,
            state_hash,
            goal_hash,
            entities_flat,
            entity_mask,
            pair_codes,
            goal,
            scratch,
        );
        false
    }

    pub fn forward_trunk(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4VnniMoeNetScratch,
    ) {
        self.run_trunk_into_slot(
            0,
            false,
            0,
            0,
            entities_flat,
            entity_mask,
            pair_codes,
            goal,
            scratch,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_into_slot(
        &self,
        slot_idx: usize,
        keyed: bool,
        state_hash: u64,
        goal_hash: u64,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4VnniMoeNetScratch,
    ) {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let baked_lut = self.baked_pair_lut.as_slice();

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);

        let max_k = d.max(base.entity_dim).max(base.goal_dim);
        scratch.vnni.ensure_vnni_capacity(n, max_k.div_ceil(4) * 4);
        let v4 = &mut scratch.vnni.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[slot_idx].ensure_entities(n, d, base.d_pol);
        let act_u7 = &mut scratch.vnni.act_u7;
        let act_scales = &mut scratch.vnni.act_scales;
        let act_mins = &mut scratch.vnni.act_mins;

        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(goal.len(), base.goal_dim);
            let film_dim = base.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            quantize_activations_u7(backend, 1, base.goal_dim, goal, act_u7, act_scales, act_mins);
            gemm_w8u7(
                backend,
                1,
                &film_lin.w,
                act_u7,
                act_scales,
                act_mins,
                Some(film_lin.b.as_slice()),
                &mut v4.film[..film_dim],
            );
            true
        } else {
            false
        };

        let h_buf = &mut v4.slots[slot_idx].h[..n * d];

        quantize_activations_u7(
            backend,
            n,
            base.entity_dim,
            entities_flat,
            act_u7,
            act_scales,
            act_mins,
        );
        gemm_w8u7(
            backend,
            n,
            &self.enc_proj,
            act_u7,
            act_scales,
            act_mins,
            None,
            h_buf,
        );

        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();
        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            v4.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        v4.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let has_smolgen = if let Some(ref sg) = layer.smolgen {
                let h0 = &h_buf[..d];
                let wt = sg.w_t.as_slice();
                let sb = sg.b.as_slice();
                for head in 0..n_heads {
                    let (d0, d1) = simd::dot2_f32(
                        tier,
                        h0,
                        &wt[head * d..(head + 1) * d],
                        &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                    );
                    let alpha = d0 + sb[head];
                    let beta = d1 + sb[n_heads + head];
                    v4.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    v4.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            let n1_g = layer.norm1.as_slice();
            let d_pad4 = layer.qkv.k_pad4;
            let row_buf = &mut v4.normed[..d];
            if has_film {
                let fg = &v4.film[film_base..film_base + d];
                let fb = &v4.film[film_base + d..film_base + 2 * d];
                rms_norm_film_batch_u7(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad4,
                    h_buf,
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..n * d_pad4],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                );
            } else {
                rms_norm_batch_u7(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad4,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..n * d_pad4],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                );
            }

            gemm_w8u7(
                backend,
                n,
                &layer.qkv,
                act_u7,
                act_scales,
                act_mins,
                None,
                &mut v4.qkv[..n * qkv_stride],
            );

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &baked_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &baked_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &v4.smolgen_g1[..n_heads],
                    &v4.smolgen_g2[..n_heads],
                ))
            } else {
                None
            };
            simd::self_attend_v4(
                tier,
                n,
                n_heads,
                head_dim,
                &v4.qkv[..n * qkv_stride],
                pair_codes,
                lut_layer1,
                lut_layer2,
                lut_entries,
                &v4.attn_mask_bias[..n_pad16],
                &mut v4.attn_kt,
                &mut v4.attn_vh,
                &mut v4.attn_probs,
                &mut v4.attn_ctx[..n * d],
            );

            quantize_activations_u7(backend, n, d, &v4.attn_ctx[..n * d], act_u7, act_scales, act_mins);
            gemm_w8u7_add_residual(
                backend,
                n,
                &layer.o_proj,
                act_u7,
                act_scales,
                act_mins,
                None,
                h_buf,
            );

            // Single-pass Pre-RMSNorm (+ optional FiLM) -> FP32 (router) + u7 (experts),
            // then fused residual-accumulating W8/u7 MoE FFN directly into `h_buf`.
            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &v4.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &v4.film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_fp32_and_u7(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad4,
                    h_buf,
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..n * d],
                    &mut act_u7[..n * d_pad4],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                );
            } else {
                rms_norm_batch_fp32_and_u7(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad4,
                    h_buf,
                    n2_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..n * d],
                    &mut act_u7[..n * d_pad4],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                );
            }

            layer.ffn.forward_add_residual_prequant(
                &v4.normed[..n * d],
                &act_u7[..n * d_pad4],
                &act_scales[..n],
                &act_mins[..n],
                Some(entity_mask),
                h_buf,
                None,
                &mut scratch.moe,
            );
        }

        simd::rms_norm_batch_inplace(tier, n, d, h_buf, self.final_norm.as_slice(), RMS_NORM_EPS);

        let slot = &mut v4.slots[slot_idx];
        slot.entity_mask[..n].copy_from_slice(entity_mask);
        slot.n_entities = n;
        slot.kv_valid = false;
        slot.kv_model_gen = 0;
        let key = &mut v4.slot_keys[slot_idx];
        key.valid = true;
        key.keyed = keyed;
        key.model_gen = self.model_gen;
        key.state_hash = state_hash;
        key.goal_hash = goal_hash;
        v4.active_slot = slot_idx;
    }

    pub fn forward_value(&self, scratch: &mut CpuV4VnniMoeNetScratch) -> CpuV4Value {
        let base = &self.config.base;
        let d = base.d_model;
        let tier = self.fp32_tier;
        let backend = self.backend;
        scratch.vnni.ensure_vnni_capacity(1, d.div_ceil(4) * 4);
        let v4 = &mut scratch.vnni.v4;
        assert!(
            v4.slot_keys[v4.active_slot].valid,
            "forward_trunk must run before forward_value"
        );
        let h0 = &v4.slots[v4.active_slot].h[..d];
        quantize_activations_u7(
            backend,
            1,
            d,
            h0,
            &mut scratch.vnni.act_u7,
            &mut scratch.vnni.act_scales,
            &mut scratch.vnni.act_mins,
        );
        let val_h = &mut v4.val_h[..d];
        gemm_w8u7(
            backend,
            1,
            &self.val_fc1.w,
            &scratch.vnni.act_u7,
            &scratch.vnni.act_scales,
            &scratch.vnni.act_mins,
            Some(self.val_fc1.b.as_slice()),
            val_h,
        );
        simd::silu_inplace(tier, val_h);

        let val_out_pad = self.val_out_pad;
        let out_raw = &mut v4.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.val_fc2_w_pad.as_slice(),
            self.val_fc2_b_pad.as_slice(),
            out_raw,
        );
        decode_v4_value(base, out_raw)
    }

    /// Evaluates `W8/u7` value + multi-task outputs with Wave 22 final-layer `H[0]` pruning:
    /// final layer computes Q only on token 0 (`gemm_w8u7_ob_range`), `O(N)` `self_attend_v4_query0`,
    /// 1-row `o_proj`, and routes **only token 0** through the final layer's `CpuV4VnniMoeFfn`
    /// (**0 ULP bit-exact** with `forward_trunk + forward_value` and **0 steady-state allocs**).
    pub fn eval_value_only(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4VnniMoeNetScratch,
    ) -> CpuV4Value {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let baked_lut = self.baked_pair_lut.as_slice();

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);

        let max_k = d.max(base.entity_dim).max(base.goal_dim);
        scratch.vnni.ensure_vnni_capacity(n, max_k.div_ceil(4) * 4);
        let v4 = &mut scratch.vnni.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[0].ensure_entities(n, d, base.d_pol);
        v4.slot_keys[0].valid = false;
        v4.slot_keys[0].keyed = false;
        v4.slots[0].kv_valid = false;
        v4.slots[0].kv_model_gen = 0;
        let act_u7 = &mut scratch.vnni.act_u7;
        let act_scales = &mut scratch.vnni.act_scales;
        let act_mins = &mut scratch.vnni.act_mins;

        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(goal.len(), base.goal_dim);
            let film_dim = base.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            quantize_activations_u7(backend, 1, base.goal_dim, goal, act_u7, act_scales, act_mins);
            gemm_w8u7(
                backend,
                1,
                &film_lin.w,
                act_u7,
                act_scales,
                act_mins,
                Some(film_lin.b.as_slice()),
                &mut v4.film[..film_dim],
            );
            true
        } else {
            false
        };

        let h_buf = &mut v4.slots[0].h[..n * d];

        quantize_activations_u7(
            backend,
            n,
            base.entity_dim,
            entities_flat,
            act_u7,
            act_scales,
            act_mins,
        );
        gemm_w8u7(
            backend,
            n,
            &self.enc_proj,
            act_u7,
            act_scales,
            act_mins,
            None,
            h_buf,
        );

        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();
        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            v4.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        v4.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        let last_layer = self.layers.len() - 1;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let has_smolgen = if let Some(ref sg) = layer.smolgen {
                let h0 = &h_buf[..d];
                let wt = sg.w_t.as_slice();
                let sb = sg.b.as_slice();
                for head in 0..n_heads {
                    let (d0, d1) = simd::dot2_f32(
                        tier,
                        h0,
                        &wt[head * d..(head + 1) * d],
                        &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                    );
                    let alpha = d0 + sb[head];
                    let beta = d1 + sb[n_heads + head];
                    v4.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    v4.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            let n1_g = layer.norm1.as_slice();
            let d_pad4 = layer.qkv.k_pad4;
            let row_buf = &mut v4.normed[..d];
            if has_film {
                let fg = &v4.film[film_base..film_base + d];
                let fb = &v4.film[film_base + d..film_base + 2 * d];
                rms_norm_film_batch_u7(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad4,
                    h_buf,
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..n * d_pad4],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                );
            } else {
                rms_norm_batch_u7(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad4,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..n * d_pad4],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                );
            }

            if l_idx == last_layer {
                let d_ob = d / 16;
                gemm_w8u7_ob_range(
                    backend,
                    n,
                    &layer.qkv,
                    d_ob,
                    3 * d_ob,
                    qkv_stride,
                    act_u7,
                    act_scales,
                    act_mins,
                    None,
                    &mut v4.qkv[..n * qkv_stride],
                );
                gemm_w8u7_ob_range(
                    backend,
                    1,
                    &layer.qkv,
                    0,
                    d_ob,
                    qkv_stride,
                    act_u7,
                    act_scales,
                    act_mins,
                    None,
                    &mut v4.qkv[..d],
                );
            } else {
                gemm_w8u7(
                    backend,
                    n,
                    &layer.qkv,
                    act_u7,
                    act_scales,
                    act_mins,
                    None,
                    &mut v4.qkv[..n * qkv_stride],
                );
            }

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &baked_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &baked_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &v4.smolgen_g1[..n_heads],
                    &v4.smolgen_g2[..n_heads],
                ))
            } else {
                None
            };

            let m_out = if l_idx == last_layer {
                simd::self_attend_v4_query0(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    &v4.qkv[..n * qkv_stride],
                    &pair_codes[..n],
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..d],
                );
                1
            } else {
                simd::self_attend_v4(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    &v4.qkv[..n * qkv_stride],
                    pair_codes,
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_kt,
                    &mut v4.attn_vh,
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..n * d],
                );
                n
            };

            quantize_activations_u7(
                backend,
                m_out,
                d,
                &v4.attn_ctx[..m_out * d],
                act_u7,
                act_scales,
                act_mins,
            );
            gemm_w8u7_add_residual(
                backend,
                m_out,
                &layer.o_proj,
                act_u7,
                act_scales,
                act_mins,
                None,
                &mut h_buf[..m_out * d],
            );

            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &v4.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &v4.film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_fp32_and_u7(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad4,
                    &h_buf[..m_out * d],
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                    &mut act_u7[..m_out * d_pad4],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                );
            } else {
                rms_norm_batch_fp32_and_u7(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad4,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                    &mut act_u7[..m_out * d_pad4],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                );
            }

            layer.ffn.forward_add_residual_prequant(
                &v4.normed[..m_out * d],
                &act_u7[..m_out * d_pad4],
                &act_scales[..m_out],
                &act_mins[..m_out],
                Some(&entity_mask[..m_out]),
                &mut h_buf[..m_out * d],
                None,
                &mut scratch.moe,
            );
        }

        let d_pad4 = self.val_fc1.w.k_pad4;
        rms_norm_batch_u7(
            tier,
            backend,
            1,
            d,
            d_pad4,
            &h_buf[..d],
            self.final_norm.as_slice(),
            RMS_NORM_EPS,
            &mut v4.normed[..d],
            &mut act_u7[..d_pad4],
            &mut act_scales[..1],
            &mut act_mins[..1],
        );
        let val_h = &mut v4.val_h[..d];
        gemm_w8u7(
            backend,
            1,
            &self.val_fc1.w,
            act_u7,
            act_scales,
            act_mins,
            Some(self.val_fc1.b.as_slice()),
            val_h,
        );
        simd::silu_inplace(tier, val_h);
        let val_out_pad = self.val_out_pad;
        let out_raw = &mut v4.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.val_fc2_w_pad.as_slice(),
            self.val_fc2_b_pad.as_slice(),
            out_raw,
        );
        decode_v4_value(base, out_raw)
    }

    /// Evaluates the `W8/u7` Sparse MoE Transformer trunk into slot 0 using an NNUE-style
    /// [`Layer0DeltaCache`].
    ///
    /// When `(net_ptr, goal_hash, n_entities)` match and `k < n` entities changed signature,
    /// skips `film_proj` and recomputes `enc_proj`, Layer-0 `norm1(±FiLM)->u7`, and Layer-0 `qkv`
    /// ONLY on the `k` dirty entity rows while running Layer-0 self-attention, MoE FFNs, and
    /// Layers `1..L-1` identically — **0 ULP bit-exact** with `forward_trunk` across all 4
    /// `VnniBackend`s and **0 steady-state heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_incremental<Sig: Copy + Eq>(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        goal_hash: u64,
        entity_sigs: &[Sig],
        delta: &mut Layer0DeltaCache<Sig>,
        scratch: &mut CpuV4VnniMoeNetScratch,
    ) {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);
        assert_eq!(entity_sigs.len(), n);

        let max_k = d.max(base.entity_dim).max(base.goal_dim);
        scratch.vnni.ensure_vnni_capacity(n, max_k.div_ceil(4) * 4);
        scratch.vnni.v4.ensure_trunk_capacity(n);
        scratch.vnni.v4.slots[0].ensure_entities(n, d, base.d_pol);

        let has_film = self.prepare_layer0_incremental(
            entities_flat,
            goal,
            goal_hash,
            n,
            entity_sigs,
            delta,
            scratch,
        );
        self.run_trunk_from_l0::<false>(
            n,
            has_film,
            entity_mask,
            pair_codes,
            &delta.film,
            &delta.h0_enc[..n * d],
            &delta.qkv0[..n * 3 * d],
            scratch,
        );

        let v4 = &mut scratch.vnni.v4;
        let h_buf = &mut v4.slots[0].h[..n * d];
        simd::rms_norm_batch_inplace(
            self.fp32_tier,
            n,
            d,
            h_buf,
            self.final_norm.as_slice(),
            RMS_NORM_EPS,
        );

        let slot = &mut v4.slots[0];
        slot.entity_mask[..n].copy_from_slice(entity_mask);
        slot.n_entities = n;
        slot.kv_valid = false;
        slot.kv_model_gen = 0;
        let key = &mut v4.slot_keys[0];
        key.valid = true;
        key.keyed = false;
        key.model_gen = self.model_gen;
        key.state_hash = 0;
        key.goal_hash = 0;
        v4.active_slot = 0;
    }

    /// Evaluates `W8/u7` Sparse MoE value + multi-task outputs using BOTH [`Layer0DeltaCache`]
    /// AND Wave 22 final-layer `GlobalSummary` (`H[0]`) pruning.
    ///
    /// **0 ULP bit-exact** with `eval_value_only` across all 4 `VnniBackend`s with the same
    /// `fp32_tier`, and **0 steady-state heap allocations**. Invalidates slot 0 of `scratch`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_value_incremental<Sig: Copy + Eq>(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        goal_hash: u64,
        entity_sigs: &[Sig],
        delta: &mut Layer0DeltaCache<Sig>,
        scratch: &mut CpuV4VnniMoeNetScratch,
    ) -> CpuV4Value {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        let tier = self.fp32_tier;
        let backend = self.backend;
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);
        assert_eq!(entity_sigs.len(), n);

        let max_k = d.max(base.entity_dim).max(base.goal_dim);
        scratch.vnni.ensure_vnni_capacity(n, max_k.div_ceil(4) * 4);
        scratch.vnni.v4.ensure_trunk_capacity(n);
        scratch.vnni.v4.slots[0].ensure_entities(n, d, base.d_pol);
        scratch.vnni.v4.slot_keys[0].valid = false;
        scratch.vnni.v4.slot_keys[0].keyed = false;
        scratch.vnni.v4.slots[0].kv_valid = false;
        scratch.vnni.v4.slots[0].kv_model_gen = 0;

        let has_film = self.prepare_layer0_incremental(
            entities_flat,
            goal,
            goal_hash,
            n,
            entity_sigs,
            delta,
            scratch,
        );
        self.run_trunk_from_l0::<true>(
            n,
            has_film,
            entity_mask,
            pair_codes,
            &delta.film,
            &delta.h0_enc[..n * d],
            &delta.qkv0[..n * 3 * d],
            scratch,
        );

        let v4 = &mut scratch.vnni.v4;
        let act_u7 = &mut scratch.vnni.act_u7;
        let act_scales = &mut scratch.vnni.act_scales;
        let act_mins = &mut scratch.vnni.act_mins;
        let d_pad4 = self.val_fc1.w.k_pad4;
        rms_norm_batch_u7(
            tier,
            backend,
            1,
            d,
            d_pad4,
            &v4.slots[0].h[..d],
            self.final_norm.as_slice(),
            RMS_NORM_EPS,
            &mut v4.normed[..d],
            &mut act_u7[..d_pad4],
            &mut act_scales[..1],
            &mut act_mins[..1],
        );
        let val_h = &mut v4.val_h[..d];
        gemm_w8u7(
            backend,
            1,
            &self.val_fc1.w,
            act_u7,
            act_scales,
            act_mins,
            Some(self.val_fc1.b.as_slice()),
            val_h,
        );
        simd::silu_inplace(tier, val_h);
        let val_out_pad = self.val_out_pad;
        let out_raw = &mut v4.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.val_fc2_w_pad.as_slice(),
            self.val_fc2_b_pad.as_slice(),
            out_raw,
        );
        decode_v4_value(base, out_raw)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_layer0_incremental<Sig: Copy + Eq>(
        &self,
        entities_flat: &[f32],
        goal: &[f32],
        goal_hash: u64,
        n: usize,
        entity_sigs: &[Sig],
        delta: &mut Layer0DeltaCache<Sig>,
        scratch: &mut CpuV4VnniMoeNetScratch,
    ) -> bool {
        let base = &self.config.base;
        let d = base.d_model;
        let ed = base.entity_dim;
        let qkv_stride = 3 * d;
        let film_dim = if base.goal_dim > 0 {
            base.film_out_dim()
        } else {
            0
        };
        let tier = self.fp32_tier;
        let backend = self.backend;
        let layer0 = &self.layers[0];
        let n1_g = layer0.norm1.as_slice();
        let d_pad4 = layer0.qkv.k_pad4;

        assert_eq!(delta.d_model, d, "Layer0DeltaCache d_model mismatch");
        assert_eq!(delta.entity_dim, ed, "Layer0DeltaCache entity_dim mismatch");
        assert_eq!(delta.film_dim, film_dim, "Layer0DeltaCache film_dim mismatch");
        if self.film_proj.is_some() {
            assert_eq!(goal.len(), base.goal_dim);
        }

        let has_film = self.film_proj.is_some();
        let hit = delta.prepare_dirty_rows(self.model_gen, goal_hash, n, entity_sigs);

        let act_u7 = &mut scratch.vnni.act_u7;
        let act_scales = &mut scratch.vnni.act_scales;
        let act_mins = &mut scratch.vnni.act_mins;
        let row_buf = &mut scratch.vnni.v4.normed[..d];

        if hit {
            let k = delta.dirty_idx.len();
            if k == 0 {
                return has_film;
            }
            if k == 1 {
                let row = delta.dirty_idx[0];
                let ent_row = &entities_flat[row * ed..(row + 1) * ed];
                let h0_row = &mut delta.h0_enc[row * d..(row + 1) * d];
                quantize_activations_u7(backend, 1, ed, ent_row, act_u7, act_scales, act_mins);
                gemm_w8u7(backend, 1, &self.enc_proj, act_u7, act_scales, act_mins, None, h0_row);
                if has_film {
                    let fg = &delta.film[..d];
                    let fb = &delta.film[d..2 * d];
                    rms_norm_film_batch_u7(
                        tier,
                        backend,
                        1,
                        d,
                        d_pad4,
                        h0_row,
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut act_u7[..d_pad4],
                        &mut act_scales[..1],
                        &mut act_mins[..1],
                    );
                } else {
                    rms_norm_batch_u7(
                        tier,
                        backend,
                        1,
                        d,
                        d_pad4,
                        h0_row,
                        n1_g,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut act_u7[..d_pad4],
                        &mut act_scales[..1],
                        &mut act_mins[..1],
                    );
                }
                gemm_w8u7(
                    backend,
                    1,
                    &layer0.qkv,
                    act_u7,
                    act_scales,
                    act_mins,
                    None,
                    &mut delta.qkv0[row * qkv_stride..(row + 1) * qkv_stride],
                );
                return has_film;
            }

            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.dirty_ent[idx * ed..(idx + 1) * ed]
                    .copy_from_slice(&entities_flat[row * ed..(row + 1) * ed]);
            }
            quantize_activations_u7(
                backend,
                k,
                ed,
                &delta.dirty_ent[..k * ed],
                act_u7,
                act_scales,
                act_mins,
            );
            gemm_w8u7(
                backend,
                k,
                &self.enc_proj,
                act_u7,
                act_scales,
                act_mins,
                None,
                &mut delta.dirty_h0[..k * d],
            );
            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.h0_enc[row * d..(row + 1) * d]
                    .copy_from_slice(&delta.dirty_h0[idx * d..(idx + 1) * d]);
            }
            if has_film {
                let fg = &delta.film[..d];
                let fb = &delta.film[d..2 * d];
                rms_norm_film_batch_u7(
                    tier,
                    backend,
                    k,
                    d,
                    d_pad4,
                    &delta.dirty_h0[..k * d],
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..k * d_pad4],
                    &mut act_scales[..k],
                    &mut act_mins[..k],
                );
            } else {
                rms_norm_batch_u7(
                    tier,
                    backend,
                    k,
                    d,
                    d_pad4,
                    &delta.dirty_h0[..k * d],
                    n1_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..k * d_pad4],
                    &mut act_scales[..k],
                    &mut act_mins[..k],
                );
            }
            gemm_w8u7(
                backend,
                k,
                &layer0.qkv,
                act_u7,
                act_scales,
                act_mins,
                None,
                &mut delta.dirty_qkv0[..k * qkv_stride],
            );
            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.qkv0[row * qkv_stride..(row + 1) * qkv_stride]
                    .copy_from_slice(&delta.dirty_qkv0[idx * qkv_stride..(idx + 1) * qkv_stride]);
            }
            return has_film;
        }

        if let Some(ref film_lin) = self.film_proj {
            quantize_activations_u7(backend, 1, base.goal_dim, goal, act_u7, act_scales, act_mins);
            gemm_w8u7(
                backend,
                1,
                &film_lin.w,
                act_u7,
                act_scales,
                act_mins,
                Some(film_lin.b.as_slice()),
                &mut delta.film[..film_dim],
            );
        }
        quantize_activations_u7(backend, n, ed, entities_flat, act_u7, act_scales, act_mins);
        gemm_w8u7(
            backend,
            n,
            &self.enc_proj,
            act_u7,
            act_scales,
            act_mins,
            None,
            &mut delta.h0_enc[..n * d],
        );
        if has_film {
            let fg = &delta.film[..d];
            let fb = &delta.film[d..2 * d];
            rms_norm_film_batch_u7(
                tier,
                backend,
                n,
                d,
                d_pad4,
                &delta.h0_enc[..n * d],
                n1_g,
                fg,
                fb,
                RMS_NORM_EPS,
                row_buf,
                &mut act_u7[..n * d_pad4],
                &mut act_scales[..n],
                &mut act_mins[..n],
            );
        } else {
            rms_norm_batch_u7(
                tier,
                backend,
                n,
                d,
                d_pad4,
                &delta.h0_enc[..n * d],
                n1_g,
                RMS_NORM_EPS,
                row_buf,
                &mut act_u7[..n * d_pad4],
                &mut act_scales[..n],
                &mut act_mins[..n],
            );
        }
        gemm_w8u7(
            backend,
            n,
            &layer0.qkv,
            act_u7,
            act_scales,
            act_mins,
            None,
            &mut delta.qkv0[..n * qkv_stride],
        );
        has_film
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_from_l0<const VALUE_ONLY: bool>(
        &self,
        n: usize,
        has_film: bool,
        entity_mask: &[f32],
        pair_codes: &[u32],
        film: &[f32],
        h0_enc: &[f32],
        qkv0: &[f32],
        scratch: &mut CpuV4VnniMoeNetScratch,
    ) {
        let base = &self.config.base;
        let d = base.d_model;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let baked_lut = self.baked_pair_lut.as_slice();
        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();
        let last_layer = self.layers.len() - 1;

        let v4 = &mut scratch.vnni.v4;
        let act_u7 = &mut scratch.vnni.act_u7;
        let act_scales = &mut scratch.vnni.act_scales;
        let act_mins = &mut scratch.vnni.act_mins;

        let h_copy_len = if VALUE_ONLY && last_layer == 0 {
            d
        } else {
            n * d
        };
        let h_buf = &mut v4.slots[0].h[..n * d];
        h_buf[..h_copy_len].copy_from_slice(&h0_enc[..h_copy_len]);

        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            v4.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        v4.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let d_pad4 = layer.qkv.k_pad4;

            let has_smolgen = if let Some(ref sg) = layer.smolgen {
                let h0 = &h_buf[..d];
                let wt = sg.w_t.as_slice();
                let sb = sg.b.as_slice();
                for head in 0..n_heads {
                    let (d0, d1) = simd::dot2_f32(
                        tier,
                        h0,
                        &wt[head * d..(head + 1) * d],
                        &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                    );
                    let alpha = d0 + sb[head];
                    let beta = d1 + sb[n_heads + head];
                    v4.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    v4.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            let qkv_slice: &[f32] = if l_idx == 0 {
                qkv0
            } else {
                let n1_g = layer.norm1.as_slice();
                let row_buf = &mut v4.normed[..d];
                if has_film {
                    let fg = &film[film_base..film_base + d];
                    let fb = &film[film_base + d..film_base + 2 * d];
                    rms_norm_film_batch_u7(
                        tier,
                        backend,
                        n,
                        d,
                        d_pad4,
                        h_buf,
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut act_u7[..n * d_pad4],
                        &mut act_scales[..n],
                        &mut act_mins[..n],
                    );
                } else {
                    rms_norm_batch_u7(
                        tier,
                        backend,
                        n,
                        d,
                        d_pad4,
                        h_buf,
                        n1_g,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut act_u7[..n * d_pad4],
                        &mut act_scales[..n],
                        &mut act_mins[..n],
                    );
                }

                if VALUE_ONLY && l_idx == last_layer {
                    let d_ob = d / 16;
                    gemm_w8u7_ob_range(
                        backend,
                        n,
                        &layer.qkv,
                        d_ob,
                        3 * d_ob,
                        qkv_stride,
                        act_u7,
                        act_scales,
                        act_mins,
                        None,
                        &mut v4.qkv[..n * qkv_stride],
                    );
                    gemm_w8u7_ob_range(
                        backend,
                        1,
                        &layer.qkv,
                        0,
                        d_ob,
                        qkv_stride,
                        act_u7,
                        act_scales,
                        act_mins,
                        None,
                        &mut v4.qkv[..d],
                    );
                } else {
                    gemm_w8u7(
                        backend,
                        n,
                        &layer.qkv,
                        act_u7,
                        act_scales,
                        act_mins,
                        None,
                        &mut v4.qkv[..n * qkv_stride],
                    );
                }
                &v4.qkv[..n * qkv_stride]
            };

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &baked_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &baked_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &v4.smolgen_g1[..n_heads],
                    &v4.smolgen_g2[..n_heads],
                ))
            } else {
                None
            };

            let m_out = if VALUE_ONLY && l_idx == last_layer {
                simd::self_attend_v4_query0(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    qkv_slice,
                    &pair_codes[..n],
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..d],
                );
                1
            } else {
                simd::self_attend_v4(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    qkv_slice,
                    pair_codes,
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_kt,
                    &mut v4.attn_vh,
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..n * d],
                );
                n
            };

            quantize_activations_u7(
                backend,
                m_out,
                d,
                &v4.attn_ctx[..m_out * d],
                act_u7,
                act_scales,
                act_mins,
            );
            gemm_w8u7_add_residual(
                backend,
                m_out,
                &layer.o_proj,
                act_u7,
                act_scales,
                act_mins,
                None,
                &mut h_buf[..m_out * d],
            );

            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &film[film_base + 2 * d..film_base + 3 * d];
                let fb = &film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_fp32_and_u7(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad4,
                    &h_buf[..m_out * d],
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                    &mut act_u7[..m_out * d_pad4],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                );
            } else {
                rms_norm_batch_fp32_and_u7(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad4,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                    &mut act_u7[..m_out * d_pad4],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                );
            }

            layer.ffn.forward_add_residual_prequant(
                &v4.normed[..m_out * d],
                &act_u7[..m_out * d_pad4],
                &act_scales[..m_out],
                &act_mins[..m_out],
                Some(&entity_mask[..m_out]),
                &mut h_buf[..m_out * d],
                None,
                &mut scratch.moe,
            );
        }
    }

    fn ensure_policy_kv(&self, scratch: &mut CpuV4VnniMoeNetScratch) {
        let base = &self.config.base;
        let d = base.d_model;
        let d_pol = base.d_pol;
        let n_pol_heads = base.n_pol_heads;
        let pol_head_dim = base.pol_head_dim();
        let tier = self.fp32_tier;
        let active = scratch.vnni.v4.active_slot;
        assert!(
            scratch.vnni.v4.slot_keys[active].valid,
            "forward_trunk must run before forward_policy_q"
        );
        if scratch.vnni.v4.slots[active].kv_valid
            && scratch.vnni.v4.slots[active].kv_tier == tier
            && scratch.vnni.v4.slots[active].kv_model_gen == self.model_gen
            && scratch.vnni.v4.slot_keys[active].model_gen == self.model_gen
        {
            return;
        }
        let n = scratch.vnni.v4.slots[active].n_entities;
        scratch.vnni.ensure_vnni_capacity(n, d.div_ceil(4) * 4);
        scratch.vnni.v4.ensure_trunk_capacity(n);

        let backend = self.backend;
        let slot = &mut scratch.vnni.v4.slots[active];
        slot.ensure_entities(n, d, d_pol);
        let h = &slot.h[..n * d];
        let kvat_stride = 4 * d_pol;
        let pol_kvat = &mut scratch.vnni.v4.pol_kvat_tmp[..n * kvat_stride];

        quantize_activations_u7(
            backend,
            n,
            d,
            h,
            &mut scratch.vnni.act_u7,
            &mut scratch.vnni.act_scales,
            &mut scratch.vnni.act_mins,
        );
        gemm_w8u7(
            backend,
            n,
            &self.pol_kvat,
            &scratch.vnni.act_u7,
            &scratch.vnni.act_scales,
            &scratch.vnni.act_mins,
            None,
            pol_kvat,
        );
        simd::pack_kv_all_heads(
            tier,
            n,
            n_pol_heads,
            pol_head_dim,
            pol_kvat,
            kvat_stride,
            &pol_kvat[d_pol..],
            kvat_stride,
            &slot.entity_mask[..n],
            &mut slot.pol_mask_bias,
            &mut slot.pol_kt,
            &mut slot.pol_vh,
        );
        for i in 0..n {
            let src_a = i * kvat_stride + 2 * d_pol;
            let src_t = src_a + d_pol;
            let dst = i * d_pol;
            slot.pol_actor[dst..dst + d_pol].copy_from_slice(&pol_kvat[src_a..src_a + d_pol]);
            slot.pol_target[dst..dst + d_pol].copy_from_slice(&pol_kvat[src_t..src_t + d_pol]);
        }
        slot.kv_tier = tier;
        slot.kv_model_gen = self.model_gen;
        slot.kv_valid = true;
    }

    fn run_policy_q_hidden(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &mut CpuV4VnniMoeNetScratch,
    ) {
        let base = &self.config.base;
        let n_act = actor_indices.len();
        assert_eq!(target_indices.len(), n_act, "target_indices length mismatch");
        assert_eq!(
            actions_flat.len(),
            n_act * base.action_dim,
            "actions_flat length mismatch"
        );

        self.ensure_policy_kv(scratch);
        let d_pol = base.d_pol;
        let k_max = base.action_dim.max(d_pol);
        scratch.vnni.ensure_vnni_capacity(n_act, k_max.div_ceil(4) * 4);
        scratch.vnni.v4.ensure_action_capacity(n_act);

        let n_pol_heads = base.n_pol_heads;
        let pol_head_dim = base.pol_head_dim();
        let tier = self.fp32_tier;
        let backend = self.backend;

        let v4 = &mut scratch.vnni.v4;
        let act_u7 = &mut scratch.vnni.act_u7;
        let act_scales = &mut scratch.vnni.act_scales;
        let act_mins = &mut scratch.vnni.act_mins;

        quantize_activations_u7(
            backend,
            n_act,
            base.action_dim,
            actions_flat,
            act_u7,
            act_scales,
            act_mins,
        );
        gemm_w8u7(
            backend,
            n_act,
            &self.act_proj.w,
            act_u7,
            act_scales,
            act_mins,
            Some(self.act_proj.b.as_slice()),
            &mut v4.q_act[..n_act * d_pol],
        );

        let slot = &v4.slots[v4.active_slot];
        let n_ent = slot.n_entities;
        let pol_actor = &slot.pol_actor[..n_ent * d_pol];
        let pol_target = &slot.pol_target[..n_ent * d_pol];

        for a in 0..n_act {
            let qa = &mut v4.q_act[a * d_pol..(a + 1) * d_pol];
            let a_idx = actor_indices[a];
            if a_idx >= 0 && (a_idx as usize) < n_ent {
                let off = (a_idx as usize) * d_pol;
                simd::add_inplace(tier, qa, &pol_actor[off..off + d_pol]);
            }
            let t_idx = target_indices[a];
            if t_idx >= 0 && (t_idx as usize) < n_ent {
                let off = (t_idx as usize) * d_pol;
                simd::add_inplace(tier, qa, &pol_target[off..off + d_pol]);
            }
        }

        simd::attend_shared_kv_prepacked(
            tier,
            n_act,
            n_ent,
            n_pol_heads,
            pol_head_dim,
            &v4.q_act[..n_act * d_pol],
            &slot.pol_kt,
            &slot.pol_vh,
            &slot.pol_mask_bias,
            &mut v4.attn_probs,
            &mut v4.pol_ctx[..n_act * d_pol],
        );

        quantize_activations_u7(
            backend,
            n_act,
            d_pol,
            &v4.pol_ctx[..n_act * d_pol],
            act_u7,
            act_scales,
            act_mins,
        );
        gemm_w8u7_add_residual(
            backend,
            n_act,
            &self.pol_o.w,
            act_u7,
            act_scales,
            act_mins,
            Some(self.pol_o.b.as_slice()),
            &mut v4.q_act[..n_act * d_pol],
        );

        quantize_activations_u7(
            backend,
            n_act,
            d_pol,
            &v4.q_act[..n_act * d_pol],
            act_u7,
            act_scales,
            act_mins,
        );
        gemm_w8u7(
            backend,
            n_act,
            &self.pol_fc1.w,
            act_u7,
            act_scales,
            act_mins,
            Some(self.pol_fc1.b.as_slice()),
            &mut v4.pol_h[..n_act * d_pol],
        );
        simd::silu_inplace(tier, &mut v4.pol_h[..n_act * d_pol]);
    }

    pub fn forward_policy_q_into(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &mut CpuV4VnniMoeNetScratch,
        out_policy: &mut [f32],
        out_q: &mut [f32],
    ) {
        let n_act = actor_indices.len();
        assert!(
            out_policy.len() >= n_act && out_q.len() >= n_act,
            "forward_policy_q_into output slice too short"
        );
        if n_act == 0 {
            return;
        }
        self.run_policy_q_hidden(actions_flat, actor_indices, target_indices, scratch);
        let d_pol = self.config.base.d_pol;
        let tier = self.fp32_tier;
        let w0 = &self.pol_fc2_w0.as_slice()[..d_pol];
        let w1 = &self.pol_fc2_w1.as_slice()[..d_pol];
        let [b0, b1] = self.pol_fc2_b;
        simd::dot2_batch_bias(
            tier,
            n_act,
            d_pol,
            &scratch.vnni.v4.pol_h[..n_act * d_pol],
            w0,
            w1,
            b0,
            b1,
            &mut out_policy[..n_act],
            &mut out_q[..n_act],
        );
    }

    pub fn forward_policy_q<'a>(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &'a mut CpuV4VnniMoeNetScratch,
    ) -> (&'a [f32], &'a [f32]) {
        let n_act = actor_indices.len();
        if n_act == 0 {
            return (&[], &[]);
        }
        self.run_policy_q_hidden(actions_flat, actor_indices, target_indices, scratch);
        let d_pol = self.config.base.d_pol;
        let tier = self.fp32_tier;
        let w0 = &self.pol_fc2_w0.as_slice()[..d_pol];
        let w1 = &self.pol_fc2_w1.as_slice()[..d_pol];
        let [b0, b1] = self.pol_fc2_b;
        simd::dot2_batch_bias(
            tier,
            n_act,
            d_pol,
            &scratch.vnni.v4.pol_h[..n_act * d_pol],
            w0,
            w1,
            b0,
            b1,
            &mut scratch.vnni.v4.policy_logits[..n_act],
            &mut scratch.vnni.v4.sibling_q[..n_act],
        );
        (
            &scratch.vnni.v4.policy_logits[..n_act],
            &scratch.vnni.v4.sibling_q[..n_act],
        )
    }

    /// Evaluates the `W8/u7` Sparse MoE Transformer trunk across `inputs.len()` independent states
    /// (supporting mixed entity counts `N_i`) using batched `W8/u7` GEMMs, L1-fused row-local u7
    /// quantization, and ONE batched `CpuV4VnniMoeFfn` per layer. Populates `scratch.tokens()` /
    /// `scratch.state_tokens(i)` **0 ULP bit-identically** to single-state `forward_trunk`.
    pub fn forward_trunk_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4VnniMoeNetBatchScratch,
    ) {
        let b_total = inputs.len();
        if b_total == 0 {
            scratch.batch_len = 0;
            scratch.total_tokens = 0;
            scratch.offsets[0] = 0;
            return;
        }
        let d = self.config.base.d_model;
        if scratch.offsets.len() < b_total + 1 {
            scratch.offsets.resize(b_total + 1, 0);
        }
        scratch.offsets[0] = 0;
        let mut total_m = 0usize;
        for (i, s) in inputs.iter().enumerate() {
            total_m += s.entity_mask.len();
            scratch.offsets[i + 1] = total_m;
        }
        if scratch.h.len() < total_m * d {
            scratch.h.resize(total_m * d, 0.0);
        }

        let max_b = scratch.max_batch;
        let max_tok = scratch.max_chunk_tokens;
        let mut start = 0usize;
        while start < b_total {
            let (end, chunk_m, max_n) = next_batch_chunk_end(inputs, start, max_b, max_tok);
            let tok_base = scratch.offsets[start];
            self.run_trunk_chunk_into_h(
                &inputs[start..end],
                tok_base,
                chunk_m,
                max_n,
                true,
                scratch,
            );
            start = end;
        }
        scratch.batch_len = b_total;
        scratch.total_tokens = total_m;
    }

    /// Evaluates `W8/u7` Sparse MoE trunk + value head (`val_fc1` in `W8/u7`, `val_fc2` in FP32)
    /// across `inputs.len()` independent states into `out[..inputs.len()]` with **0 steady-state
    /// heap allocations**, Wave 22 final-layer `H[0]` pruning (`gemm_w8u7_ob_range` Q-only on
    /// token 0), and **0 ULP bit-exact** parity with single-state `eval_value_only`.
    pub fn eval_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4VnniMoeNetBatchScratch,
        out: &mut [CpuV4Value],
    ) {
        let b_total = inputs.len();
        assert!(
            out.len() >= b_total,
            "CpuV4VnniMoeNet::eval_batch: output slice len {} < inputs len {}",
            out.len(),
            b_total
        );
        if b_total == 0 {
            return;
        }

        let base = &self.config.base;
        let d = base.d_model;
        let d_pad4 = self.val_fc1.w.k_pad4;
        let tier = self.fp32_tier;
        let backend = self.backend;
        let val_out_pad = self.val_out_pad;
        let fn_g = self.final_norm.as_slice();
        let max_b = scratch.max_batch;
        let max_tok = scratch.max_chunk_tokens;

        let mut start = 0usize;
        while start < b_total {
            let (end, chunk_m, max_n) = next_batch_chunk_end(inputs, start, max_b, max_tok);
            let chunk_b = end - start;
            if scratch.h.len() < chunk_m * d {
                scratch.h.resize(chunk_m * d, 0.0);
            }
            self.run_trunk_chunk_into_h(
                &inputs[start..end],
                0,
                chunk_m,
                max_n,
                false,
                scratch,
            );

            // L1-fused final RMSNorm -> u7 on the compacted post-layer-(L-1) token-0 rows.
            rms_norm_batch_u7(
                tier,
                backend,
                chunk_b,
                d,
                d_pad4,
                &scratch.val_h0_batch[..chunk_b * d],
                fn_g,
                RMS_NORM_EPS,
                &mut scratch.norm_row[..d],
                &mut scratch.act_u7[..chunk_b * d_pad4],
                &mut scratch.act_scales[..chunk_b],
                &mut scratch.act_mins[..chunk_b],
            );

            // Batched W8/u7 val_fc1 -> FP32 SiLU -> FP32 val_fc2
            gemm_w8u7(
                backend,
                chunk_b,
                &self.val_fc1.w,
                &scratch.act_u7,
                &scratch.act_scales,
                &scratch.act_mins,
                Some(self.val_fc1.b.as_slice()),
                &mut scratch.val_h_batch[..chunk_b * d],
            );
            simd::silu_inplace(tier, &mut scratch.val_h_batch[..chunk_b * d]);
            simd::gemm_packed64(
                tier,
                chunk_b,
                d,
                val_out_pad,
                &scratch.val_h_batch[..chunk_b * d],
                self.val_fc2_w_pad.as_slice(),
                self.val_fc2_b_pad.as_slice(),
                &mut scratch.val_out_batch[..chunk_b * val_out_pad],
            );

            for b in 0..chunk_b {
                out[start + b] = decode_v4_value(
                    base,
                    &scratch.val_out_batch[b * val_out_pad..(b + 1) * val_out_pad],
                );
            }
            start = end;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_chunk_into_h(
        &self,
        chunk: &[V4StateRef<'_>],
        tok_base: usize,
        chunk_m: usize,
        max_n: usize,
        apply_final_norm: bool,
        scratch: &mut CpuV4VnniMoeNetBatchScratch,
    ) {
        let base = &self.config.base;
        let chunk_b = chunk.len();
        let d = base.d_model;
        let entity_dim = base.entity_dim;
        let goal_dim = base.goal_dim;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let baked_lut = self.baked_pair_lut.as_slice();

        scratch.ensure_chunk_capacity(chunk_b, chunk_m, max_n);

        // Validate inputs, build local token offsets [0..=chunk_b], and concatenate entity masks.
        scratch.chunk_offsets[0] = 0;
        let mut cursor = 0usize;
        for (b, s) in chunk.iter().enumerate() {
            let n_b = s.entity_mask.len();
            assert!(n_b >= 1, "at least GlobalSummary token 0 is required");
            assert_eq!(s.entities_flat.len(), n_b * entity_dim);
            assert_eq!(s.pair_codes.len(), n_b * n_b);
            if goal_dim > 0 {
                assert_eq!(s.goal.len(), goal_dim);
            }
            scratch.chunk_mask[cursor..cursor + n_b].copy_from_slice(s.entity_mask);
            scratch.chunk_tok0_mask[b] = s.entity_mask[0];
            cursor += n_b;
            scratch.chunk_offsets[b + 1] = cursor;
        }
        debug_assert_eq!(cursor, chunk_m);

        // 0. Batched W8/u7 Goal-FiLM (exact FP32 bias)
        let film_dim = if goal_dim > 0 { base.film_out_dim() } else { 0 };
        let has_film = if let Some(ref film_lin) = self.film_proj {
            let goals_src: &[f32] = if chunk_b == 1 {
                chunk[0].goal
            } else {
                for (b, s) in chunk.iter().enumerate() {
                    scratch.goals_batch[b * goal_dim..(b + 1) * goal_dim].copy_from_slice(s.goal);
                }
                &scratch.goals_batch[..chunk_b * goal_dim]
            };
            quantize_activations_u7(
                backend,
                chunk_b,
                goal_dim,
                goals_src,
                &mut scratch.act_u7,
                &mut scratch.act_scales,
                &mut scratch.act_mins,
            );
            gemm_w8u7(
                backend,
                chunk_b,
                &film_lin.w,
                &scratch.act_u7,
                &scratch.act_scales,
                &scratch.act_mins,
                Some(film_lin.b.as_slice()),
                &mut scratch.film_batch[..chunk_b * film_dim],
            );
            true
        } else {
            false
        };

        let h_buf = &mut scratch.h[tok_base * d..(tok_base + chunk_m) * d];

        // 1. Direct per-state u7 quantization into contiguous act_u7 -> one batched enc_proj GEMM.
        let enc_k_pad4 = self.enc_proj.k_pad4;
        for (b, s) in chunk.iter().enumerate() {
            let off = scratch.chunk_offsets[b];
            let n_b = scratch.chunk_offsets[b + 1] - off;
            quantize_activations_u7(
                backend,
                n_b,
                entity_dim,
                s.entities_flat,
                &mut scratch.act_u7[off * enc_k_pad4..(off + n_b) * enc_k_pad4],
                &mut scratch.act_scales[off..off + n_b],
                &mut scratch.act_mins[off..off + n_b],
            );
        }
        gemm_w8u7(
            backend,
            chunk_m,
            &self.enc_proj,
            &scratch.act_u7,
            &scratch.act_scales,
            &scratch.act_mins,
            None,
            h_buf,
        );

        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();

        // 2. Transformer layers: batched W8/u7 QKV/o_proj + per-state Attn + ONE batched VNNI MoE FFN.
        let last_layer = self.layers.len() - 1;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let prune_to_tok0 = !apply_final_norm && l_idx == last_layer;

            // 2a. L1-fused exact FP32 Pre-RMSNorm (+ per-state FiLM) -> u7 quantize
            let n1_g = layer.norm1.as_slice();
            let d_pad4 = layer.qkv.k_pad4;
            let row_buf = &mut scratch.norm_row[..d];
            if has_film {
                for b in 0..chunk_b {
                    let off = scratch.chunk_offsets[b];
                    let end_off = scratch.chunk_offsets[b + 1];
                    let n_b = end_off - off;
                    let f_off = b * film_dim + film_base;
                    let fg = &scratch.film_batch[f_off..f_off + d];
                    let fb = &scratch.film_batch[f_off + d..f_off + 2 * d];
                    rms_norm_film_batch_u7(
                        tier,
                        backend,
                        n_b,
                        d,
                        d_pad4,
                        &h_buf[off * d..end_off * d],
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut scratch.act_u7[off * d_pad4..end_off * d_pad4],
                        &mut scratch.act_scales[off..end_off],
                        &mut scratch.act_mins[off..end_off],
                    );
                }
            } else {
                rms_norm_batch_u7(
                    tier,
                    backend,
                    chunk_m,
                    d,
                    d_pad4,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut scratch.act_u7[..chunk_m * d_pad4],
                    &mut scratch.act_scales[..chunk_m],
                    &mut scratch.act_mins[..chunk_m],
                );
            }

            // Batched W8/u7 QKV projection: in final-layer value-only mode, skip Q for non-0 tokens!
            if prune_to_tok0 {
                let d_ob = d / 16;
                gemm_w8u7_ob_range(
                    backend,
                    chunk_m,
                    &layer.qkv,
                    d_ob,
                    3 * d_ob,
                    qkv_stride,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    None,
                    &mut scratch.qkv[..chunk_m * qkv_stride],
                );
                if chunk_b == 1 {
                    gemm_w8u7_ob_range(
                        backend,
                        1,
                        &layer.qkv,
                        0,
                        d_ob,
                        qkv_stride,
                        &scratch.act_u7,
                        &scratch.act_scales,
                        &scratch.act_mins,
                        None,
                        &mut scratch.qkv[..d],
                    );
                } else {
                    // Compact token-0 rows in-place at front of act_u7 (off >= b always holds).
                    for b in 1..chunk_b {
                        let off = scratch.chunk_offsets[b];
                        scratch
                            .act_u7
                            .copy_within(off * d_pad4..(off + 1) * d_pad4, b * d_pad4);
                        scratch.act_scales[b] = scratch.act_scales[off];
                        scratch.act_mins[b] = scratch.act_mins[off];
                    }
                    gemm_w8u7_ob_range(
                        backend,
                        chunk_b,
                        &layer.qkv,
                        0,
                        d_ob,
                        d,
                        &scratch.act_u7,
                        &scratch.act_scales,
                        &scratch.act_mins,
                        None,
                        &mut scratch.buf_d0[..chunk_b * d],
                    );
                    for b in 0..chunk_b {
                        let off = scratch.chunk_offsets[b];
                        scratch.qkv[off * qkv_stride..off * qkv_stride + d]
                            .copy_from_slice(&scratch.buf_d0[b * d..(b + 1) * d]);
                    }
                }
            } else {
                gemm_w8u7(
                    backend,
                    chunk_m,
                    &layer.qkv,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    None,
                    &mut scratch.qkv[..chunk_m * qkv_stride],
                );
            }

            // Per-state exact FP32 Smolgen + 2D PairBias Self-Attention (h_buf is pre-layer!)
            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &baked_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut2_slice = layer.smolgen.as_ref().map(|_| {
                &baked_lut[lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len]
            });

            for (b, s) in chunk.iter().enumerate() {
                let off = scratch.chunk_offsets[b];
                let n_b = scratch.chunk_offsets[b + 1] - off;
                let n_pad16 = n_b.div_ceil(16) * 16;

                let lut_layer2 = if let (Some(sg), Some(l2)) = (layer.smolgen.as_ref(), lut2_slice)
                {
                    let h0 = &h_buf[off * d..(off + 1) * d];
                    let wt = sg.w_t.as_slice();
                    let sb = sg.b.as_slice();
                    for head in 0..n_heads {
                        let (d0, d1) = simd::dot2_f32(
                            tier,
                            h0,
                            &wt[head * d..(head + 1) * d],
                            &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                        );
                        let alpha = d0 + sb[head];
                        let beta = d1 + sb[n_heads + head];
                        scratch.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                        scratch.smolgen_g2[head] = 0.5 * beta.tanh();
                    }
                    Some((
                        l2,
                        &scratch.smolgen_g1[..n_heads],
                        &scratch.smolgen_g2[..n_heads],
                    ))
                } else {
                    None
                };

                for j in 0..n_b {
                    scratch.attn_mask_bias[j] = (1.0 - s.entity_mask[j]) * (-1e9f32);
                }
                scratch.attn_mask_bias[n_b..n_pad16].fill(-1e9f32);

                if prune_to_tok0 {
                    simd::self_attend_v4_query0(
                        tier,
                        n_b,
                        n_heads,
                        head_dim,
                        &scratch.qkv[off * qkv_stride..(off + n_b) * qkv_stride],
                        &s.pair_codes[..n_b],
                        lut_layer1,
                        lut_layer2,
                        lut_entries,
                        &scratch.attn_mask_bias[..n_pad16],
                        &mut scratch.attn_probs,
                        &mut scratch.buf_d0[b * d..(b + 1) * d],
                    );
                    scratch.val_h0_batch[b * d..(b + 1) * d]
                        .copy_from_slice(&h_buf[off * d..(off + 1) * d]);
                } else {
                    simd::self_attend_v4(
                        tier,
                        n_b,
                        n_heads,
                        head_dim,
                        &scratch.qkv[off * qkv_stride..(off + n_b) * qkv_stride],
                        s.pair_codes,
                        lut_layer1,
                        lut_layer2,
                        lut_entries,
                        &scratch.attn_mask_bias[..n_pad16],
                        &mut scratch.attn_kt,
                        &mut scratch.attn_vh,
                        &mut scratch.attn_probs,
                        &mut scratch.buf_d0[off * d..(off + n_b) * d],
                    );
                }
            }

            if prune_to_tok0 {
                // Compacted final-layer o_proj + residual + norm2 + MoE FFN on ONLY chunk_b rows!
                let h0_out = &mut scratch.val_h0_batch[..chunk_b * d];
                quantize_activations_u7(
                    backend,
                    chunk_b,
                    d,
                    &scratch.buf_d0[..chunk_b * d],
                    &mut scratch.act_u7,
                    &mut scratch.act_scales,
                    &mut scratch.act_mins,
                );
                gemm_w8u7_add_residual(
                    backend,
                    chunk_b,
                    &layer.o_proj,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    None,
                    h0_out,
                );

                // Single-pass Pre-RMSNorm (+ per-state FiLM) -> FP32 (router) + u7 (experts),
                // then fused residual-accumulating W8/u7 MoE FFN directly into `h0_out`.
                let n2_g = layer.norm2.as_slice();
                if has_film {
                    for b in 0..chunk_b {
                        let f_off = b * film_dim + film_base;
                        let fg = &scratch.film_batch[f_off + 2 * d..f_off + 3 * d];
                        let fb = &scratch.film_batch[f_off + 3 * d..f_off + 4 * d];
                        rms_norm_film_batch_fp32_and_u7(
                            tier,
                            backend,
                            1,
                            d,
                            d_pad4,
                            &h0_out[b * d..(b + 1) * d],
                            n2_g,
                            fg,
                            fb,
                            RMS_NORM_EPS,
                            &mut scratch.buf_d0[b * d..(b + 1) * d],
                            &mut scratch.act_u7[b * d_pad4..(b + 1) * d_pad4],
                            &mut scratch.act_scales[b..b + 1],
                            &mut scratch.act_mins[b..b + 1],
                        );
                    }
                } else {
                    rms_norm_batch_fp32_and_u7(
                        tier,
                        backend,
                        chunk_b,
                        d,
                        d_pad4,
                        h0_out,
                        n2_g,
                        RMS_NORM_EPS,
                        &mut scratch.buf_d0[..chunk_b * d],
                        &mut scratch.act_u7[..chunk_b * d_pad4],
                        &mut scratch.act_scales[..chunk_b],
                        &mut scratch.act_mins[..chunk_b],
                    );
                }

                layer.ffn.forward_add_residual_prequant(
                    &scratch.buf_d0[..chunk_b * d],
                    &scratch.act_u7[..chunk_b * d_pad4],
                    &scratch.act_scales[..chunk_b],
                    &scratch.act_mins[..chunk_b],
                    Some(&scratch.chunk_tok0_mask[..chunk_b]),
                    h0_out,
                    None,
                    &mut scratch.moe,
                );
            } else {
                // Batched W8/u7 output projection + fused FP32 residual directly into h_buf
                quantize_activations_u7(
                    backend,
                    chunk_m,
                    d,
                    &scratch.buf_d0[..chunk_m * d],
                    &mut scratch.act_u7,
                    &mut scratch.act_scales,
                    &mut scratch.act_mins,
                );
                gemm_w8u7_add_residual(
                    backend,
                    chunk_m,
                    &layer.o_proj,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    None,
                    h_buf,
                );

                // 2b. Single-pass Pre-RMSNorm (+ per-state FiLM) -> FP32 (router) + u7 (experts),
                // then ONE fused residual-accumulating batched VNNI MoE FFN directly into `h_buf`!
                let n2_g = layer.norm2.as_slice();
                if has_film {
                    for b in 0..chunk_b {
                        let off = scratch.chunk_offsets[b];
                        let end_off = scratch.chunk_offsets[b + 1];
                        let n_b = end_off - off;
                        let f_off = b * film_dim + film_base;
                        let fg = &scratch.film_batch[f_off + 2 * d..f_off + 3 * d];
                        let fb = &scratch.film_batch[f_off + 3 * d..f_off + 4 * d];
                        rms_norm_film_batch_fp32_and_u7(
                            tier,
                            backend,
                            n_b,
                            d,
                            d_pad4,
                            &h_buf[off * d..end_off * d],
                            n2_g,
                            fg,
                            fb,
                            RMS_NORM_EPS,
                            &mut scratch.buf_d0[off * d..end_off * d],
                            &mut scratch.act_u7[off * d_pad4..end_off * d_pad4],
                            &mut scratch.act_scales[off..end_off],
                            &mut scratch.act_mins[off..end_off],
                        );
                    }
                } else {
                    rms_norm_batch_fp32_and_u7(
                        tier,
                        backend,
                        chunk_m,
                        d,
                        d_pad4,
                        h_buf,
                        n2_g,
                        RMS_NORM_EPS,
                        &mut scratch.buf_d0[..chunk_m * d],
                        &mut scratch.act_u7[..chunk_m * d_pad4],
                        &mut scratch.act_scales[..chunk_m],
                        &mut scratch.act_mins[..chunk_m],
                    );
                }

                layer.ffn.forward_add_residual_prequant(
                    &scratch.buf_d0[..chunk_m * d],
                    &scratch.act_u7[..chunk_m * d_pad4],
                    &scratch.act_scales[..chunk_m],
                    &scratch.act_mins[..chunk_m],
                    Some(&scratch.chunk_mask[..chunk_m]),
                    h_buf,
                    None,
                    &mut scratch.moe,
                );
            }
        }

        if apply_final_norm {
            simd::rms_norm_batch_inplace(
                tier,
                chunk_m,
                d,
                h_buf,
                self.final_norm.as_slice(),
                RMS_NORM_EPS,
            );
        }
    }
}

#[derive(Debug, Clone)]
struct PackedMoeLayerW4 {
    norm1: AlignedBuf,
    qkv: PackedW4Group32Matrix,
    o_proj: PackedW4Group32Matrix,
    norm2: AlignedBuf,
    smolgen: Option<PackedSmolgen>,
    ffn: CpuV4W4MoeFfn,
}

/// Zero-allocation native `W4Group32 / u7` SIMD end-to-end Sparse MoE Transformer
/// (`AVX-512 VNNI`, `AVX-VNNI`, `AVX2`, `Scalar`) with **0 ULP bit-exact** parity across all 4
/// `VnniBackend`s, Wave 22 final-layer `H[0]` pruning, multi-state `eval_batch` /
/// `forward_trunk_batch`, NNUE-style `Layer0DeltaCache`, and native `.cbin` v6 W4 serialization.
///
/// Holds ONE single resident 4-bit weight representation (no FP32 or W8 duplicate): all heavy
/// trunk, head, and MoE expert matrices stay natively packed at 4 bits/weight with exact
/// per-32-element `f16` group scales, while routers, norms, biases, small output heads
/// (`val_fc2`, `pol_fc2`), optional `smolgen_proj`, and `pair_table` stay in exact FP32.
#[derive(Debug)]
pub struct CpuV4W4MoeNet {
    config: V4MoeConfig,
    pair_table: Vec<f32>,
    pair_table_dyn: Option<Vec<f32>>,
    baked_pair_lut: Vec<f32>,
    enc_proj: PackedW4Group32Matrix,
    film_proj: Option<PackedW4Linear>,
    layers: Vec<PackedMoeLayerW4>,
    final_norm: AlignedBuf,
    val_fc1: PackedW4Linear,
    val_fc2_w_pad: AlignedBuf,
    val_fc2_b_pad: AlignedBuf,
    val_out_pad: usize,
    act_proj: PackedW4Linear,
    pol_kvat: PackedW4Group32Matrix,
    pol_o: PackedW4Linear,
    pol_fc1: PackedW4Linear,
    pol_fc2_w0: AlignedBuf,
    pol_fc2_w1: AlignedBuf,
    pol_fc2_b: [f32; 2],
    backend: VnniBackend,
    fp32_tier: SimdTier,
    model_gen: usize,
}

impl Clone for CpuV4W4MoeNet {
    fn clone(&self) -> Self {
        Self {
            config: self.config,
            pair_table: self.pair_table.clone(),
            pair_table_dyn: self.pair_table_dyn.clone(),
            baked_pair_lut: self.baked_pair_lut.clone(),
            enc_proj: self.enc_proj.clone(),
            film_proj: self.film_proj.clone(),
            layers: self.layers.clone(),
            final_norm: self.final_norm.clone(),
            val_fc1: self.val_fc1.clone(),
            val_fc2_w_pad: self.val_fc2_w_pad.clone(),
            val_fc2_b_pad: self.val_fc2_b_pad.clone(),
            val_out_pad: self.val_out_pad,
            act_proj: self.act_proj.clone(),
            pol_kvat: self.pol_kvat.clone(),
            pol_o: self.pol_o.clone(),
            pol_fc1: self.pol_fc1.clone(),
            pol_fc2_w0: self.pol_fc2_w0.clone(),
            pol_fc2_w1: self.pol_fc2_w1.clone(),
            pol_fc2_b: self.pol_fc2_b,
            backend: self.backend,
            fp32_tier: self.fp32_tier,
            model_gen: next_model_gen(),
        }
    }
}

impl CpuV4W4MoeNet {
    /// Quantizes an FP32 [`CpuV4MoeNet`] into a single-representation native `W4Group32 / u7`
    /// `CpuV4W4MoeNet`.
    /// Fallibly quantizes an FP32 [`CpuV4MoeNet`] into a native `W4Group32 / u7` [`CpuV4W4MoeNet`],
    /// returning `Err` if any weight is non-finite or overflows the FP16 per-32-group scale.
    pub fn try_from_fp32(src: &CpuV4MoeNet) -> Result<Self, String> {
        let layer_ffns = src
            .layers
            .iter()
            .map(|l| l.ffn.try_to_w4())
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_parts(src.config, &src.trunk_weights, layer_ffns)
            .map(|net| net.with_fp32_tier(src.tier))
    }

    pub fn from_fp32(src: &CpuV4MoeNet) -> Self {
        Self::try_from_fp32(src).unwrap_or_else(|err| panic!("CpuV4W4MoeNet::from_fp32: {err}"))
    }

    pub fn from_parts(
        config: V4MoeConfig,
        trunk_weights: &[f32],
        layer_ffns: Vec<CpuV4W4MoeFfn>,
    ) -> Result<Self, String> {
        config.validate()?;
        let base = &config.base;
        let layout = V4MoeTrunkLayout::compute(base);
        if trunk_weights.len() != layout.total_trunk_params {
            return Err(format!(
                "v4 W4 MoE trunk weight len {} != expected {}",
                trunk_weights.len(),
                layout.total_trunk_params
            ));
        }
        if let Some(idx) = trunk_weights.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "v4 W4 MoE trunk weight at index {idx} is non-finite (NaN or Inf)"
            ));
        }
        if layer_ffns.len() != base.n_layers {
            return Err(format!(
                "v4 W4 MoE layer_ffns count {} != n_layers ({})",
                layer_ffns.len(),
                base.n_layers
            ));
        }
        for (l, ffn) in layer_ffns.iter().enumerate() {
            if ffn.d_model != base.d_model
                || ffn.num_routed_experts != config.num_routed_experts
                || ffn.top_k != config.top_k
                || ffn.shared_d_ff != config.shared_d_ff
                || ffn.expert_d_ff != config.expert_d_ff
            {
                return Err(format!("v4 W4 MoE layer {l} FFN dimensions mismatch config"));
            }
            check_finite_slice(&ffn.routing_bias, "v4 W4 MoE layer FFN routing_bias")?;
        }

        let flat = trunk_weights;
        let pair_table =
            flat[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len].to_vec();
        let pair_table_dyn = layout
            .pair_table_dyn
            .map(|ptd| flat[ptd.off..ptd.off + ptd.len].to_vec());
        let baked_pair_lut = bake_moe_pair_luts(base, &layout, flat);
        let backend = active_vnni_backend();
        let fp32_tier = simd::active_tier();

        let q_mat = |sl: MatrixSlice| -> Result<PackedW4Group32Matrix, String> {
            PackedW4Group32Matrix::try_from_f32(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                sl.d_in,
                sl.d_out,
            )
            .map_err(String::from)
        };
        let q_lin = |sl: LinearSlice| -> Result<PackedW4Linear, String> {
            PackedW4Linear::try_from_f32(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                &flat[sl.b_off..sl.b_off + sl.d_out],
                sl.d_in,
                sl.d_out,
            )
            .map_err(String::from)
        };
        let pack_vec =
            |sl: VecSlice| AlignedBuf::from_slice_padded(&flat[sl.off..sl.off + sl.len]);

        let layers = layout
            .layers
            .iter()
            .zip(layer_ffns)
            .enumerate()
            .map(|(i, (l, ffn))| -> Result<PackedMoeLayerW4, String> {
                Ok(PackedMoeLayerW4 {
                    norm1: pack_vec(l.norm1),
                    qkv: q_mat(l.qkv)?,
                    o_proj: q_mat(l.o_proj)?,
                    norm2: pack_vec(l.norm2),
                    smolgen: layout
                        .smolgen_projs
                        .get(i)
                        .map(|&sl| PackedSmolgen::from_flat(sl, flat)),
                    ffn: ffn.with_backend(backend).with_fp32_tier(fp32_tier),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let val_out = base.val_out_dim();
        let val_out_pad = val_out.div_ceil(16) * 16;
        let mut val_fc2_w_pad = AlignedBuf::zeros(simd::pack_o64_len(base.d_model, val_out_pad));
        let mut val_fc2_b_pad = AlignedBuf::zeros(val_out_pad);
        PackedV4Weights::pack_val_fc2(
            base,
            layout.val_fc2,
            flat,
            val_out_pad,
            &mut val_fc2_w_pad,
            &mut val_fc2_b_pad,
        );

        let mut pol_fc2_w0 = AlignedBuf::zeros(base.d_pol);
        let mut pol_fc2_w1 = AlignedBuf::zeros(base.d_pol);
        let pol_fc2_b = PackedV4Weights::pack_pol_fc2(
            base,
            layout.pol_fc2,
            flat,
            &mut pol_fc2_w0,
            &mut pol_fc2_w1,
        );

        Ok(Self {
            config,
            pair_table,
            pair_table_dyn,
            baked_pair_lut,
            enc_proj: q_mat(layout.enc_proj)?,
            film_proj: layout.film_proj.map(q_lin).transpose()?,
            layers,
            final_norm: pack_vec(layout.final_norm),
            val_fc1: q_lin(layout.val_fc1)?,
            val_fc2_w_pad,
            val_fc2_b_pad,
            val_out_pad,
            act_proj: q_lin(layout.act_proj)?,
            pol_kvat: PackedW4Group32Matrix::try_from_concat4_f32(
                &flat[layout.pol_k.w_off..layout.pol_k.w_off + base.d_model * base.d_pol],
                &flat[layout.pol_v.w_off..layout.pol_v.w_off + base.d_model * base.d_pol],
                &flat[layout.actor_proj.w_off..layout.actor_proj.w_off + base.d_model * base.d_pol],
                &flat[layout.target_proj.w_off
                    ..layout.target_proj.w_off + base.d_model * base.d_pol],
                base.d_model,
                base.d_pol,
            )
            .map_err(String::from)?,
            pol_o: q_lin(layout.pol_o)?,
            pol_fc1: q_lin(layout.pol_fc1)?,
            pol_fc2_w0,
            pol_fc2_w1,
            pol_fc2_b,
            backend,
            fp32_tier,
            model_gen: next_model_gen(),
        })
    }

    /// Saves this native `W4Group32` MoE network to a self-validating `.cbin` v6 (`CORTEXM6`,
    /// `CBIN_V6_MOE_NET_FLAG_W4G32`) checkpoint with byte-identical roundtrip.
    pub fn save_cbin_v6_w4(&self, path: impl AsRef<Path>) -> io::Result<()> {
        save_cbin_v6_w4_moe_net(path, self)
    }

    /// Loads a native `W4Group32` `.cbin` v6 (`CORTEXM6` with `CBIN_V6_MOE_NET_FLAG_W4G32`)
    /// checkpoint directly with zero double quantization.
    pub fn load_cbin_v6_w4(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        load_cbin_v6_w4_moe_net(path, expected_schema_hash)
    }

    /// Loads either a native W4 `CORTEXM6` checkpoint directly or an FP32 `CORTEXM6` checkpoint
    /// (quantizing straight into native `W4Group32` panels).
    pub fn load_cbin_v6(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        let hdr = read_cbin_v6_moe_net_header(&path)?;
        if hdr.is_w4_group32() {
            load_cbin_v6_w4_moe_net(path, expected_schema_hash)
        } else {
            let fp32 = load_cbin_v6_moe_net(path, expected_schema_hash)?;
            Self::try_from_fp32(&fp32).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
        }
    }

    #[inline]
    pub const fn config(&self) -> &V4MoeConfig {
        &self.config
    }

    #[inline]
    pub const fn backend(&self) -> VnniBackend {
        self.backend
    }

    #[inline]
    pub fn with_backend(mut self, backend: VnniBackend) -> Self {
        backend.assert_supported();
        if self.backend != backend {
            self.backend = backend;
            for layer in &mut self.layers {
                layer.ffn.backend = backend;
            }
            self.model_gen = next_model_gen();
        }
        self
    }

    #[inline]
    pub const fn fp32_tier(&self) -> SimdTier {
        self.fp32_tier
    }

    #[inline]
    pub fn with_fp32_tier(mut self, tier: SimdTier) -> Self {
        tier.assert_supported();
        if self.fp32_tier != tier {
            self.fp32_tier = tier;
            for layer in &mut self.layers {
                layer.ffn.fp32_tier = tier;
            }
            self.model_gen = next_model_gen();
        }
        self
    }

    #[inline]
    pub fn layer_ffn(&self, layer: usize) -> &CpuV4W4MoeFfn {
        &self.layers[layer].ffn
    }

    #[inline]
    pub fn layer_ffn_mut(&mut self, layer: usize) -> &mut CpuV4W4MoeFfn {
        let ffn = &mut self.layers[layer].ffn;
        self.model_gen = next_model_gen();
        ffn
    }

    /// Resident heap bytes held by all quantized W4 weight matrices across trunk, experts, and heads.
    pub fn weight_matrix_bytes(&self) -> usize {
        let mut total = self.enc_proj.resident_bytes();
        if let Some(ref fp) = self.film_proj {
            total += fp.w.resident_bytes();
        }
        for l in &self.layers {
            total += l.qkv.resident_bytes() + l.o_proj.resident_bytes() + l.ffn.weight_matrix_bytes();
        }
        total += self.val_fc1.w.resident_bytes()
            + self.act_proj.w.resident_bytes()
            + self.pol_kvat.resident_bytes()
            + self.pol_o.w.resident_bytes()
            + self.pol_fc1.w.resident_bytes();
        total
    }

    /// Total resident heap bytes held by this native W4 MoE network (W4 panels + FP32 routers,
    /// norms, biases, small heads, pair tables, and baked pair LUT).
    pub fn resident_bytes(&self) -> usize {
        let mut total = (self.pair_table.len()
            + self.pair_table_dyn.as_ref().map_or(0, Vec::len)
            + self.baked_pair_lut.len())
            * 4;
        total += self.enc_proj.resident_bytes();
        if let Some(ref fp) = self.film_proj {
            total += fp.resident_bytes();
        }
        for l in &self.layers {
            total += (l.norm1.as_slice().len() + l.norm2.as_slice().len()) * 4;
            total += l.qkv.resident_bytes() + l.o_proj.resident_bytes() + l.ffn.resident_bytes();
            if let Some(ref sg) = l.smolgen {
                total += (sg.w_t.as_slice().len() + sg.b.as_slice().len()) * 4;
            }
        }
        total += self.final_norm.as_slice().len() * 4;
        total += self.val_fc1.resident_bytes()
            + (self.val_fc2_w_pad.as_slice().len() + self.val_fc2_b_pad.as_slice().len()) * 4;
        total += self.act_proj.resident_bytes()
            + self.pol_kvat.resident_bytes()
            + self.pol_o.resident_bytes()
            + self.pol_fc1.resident_bytes()
            + (self.pol_fc2_w0.as_slice().len() + self.pol_fc2_w1.as_slice().len() + 2) * 4;
        total
    }

    /// Monotonic generation ID uniquely identifying this model instance and weight/routing state.
    #[inline]
    pub const fn model_gen(&self) -> usize {
        self.model_gen
    }

    /// Seeds a keyed `TrunkCache` slot in `scratch` from precomputed final normalized trunk
    /// tokens (e.g. `CpuV4W4MoeNetBatchScratch::state_tokens(i)`), setting `active_slot` so
    /// subsequent `forward_value`, `forward_policy_q_into`, and `forward_trunk_cached` hits work
    /// with 0 allocs.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_keyed_trunk_slot(
        &self,
        scratch: &mut CpuV4W4MoeNetScratch,
        state_hash: u64,
        goal_hash: u64,
        n_entities: usize,
        h_normed: &[f32],
        entity_mask: &[f32],
    ) -> usize {
        scratch.w4.insert_keyed_trunk_slot(
            self.model_gen,
            state_hash,
            goal_hash,
            n_entities,
            h_normed,
            entity_mask,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_cached(
        &self,
        state_hash: u64,
        goal_hash: u64,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4W4MoeNetScratch,
    ) -> bool {
        let model_gen = self.model_gen;
        for (idx, key) in scratch.w4.v4.slot_keys.iter().enumerate() {
            if key.valid
                && key.keyed
                && key.model_gen == model_gen
                && key.state_hash == state_hash
                && key.goal_hash == goal_hash
            {
                scratch.w4.v4.active_slot = idx;
                return true;
            }
        }
        let slot_idx = scratch.w4.v4.next_evict;
        let next = slot_idx + 1;
        scratch.w4.v4.next_evict = if next == scratch.w4.v4.slot_keys.len() {
            0
        } else {
            next
        };
        self.run_trunk_into_slot(
            slot_idx,
            true,
            state_hash,
            goal_hash,
            entities_flat,
            entity_mask,
            pair_codes,
            goal,
            scratch,
        );
        false
    }

    pub fn forward_trunk(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4W4MoeNetScratch,
    ) {
        self.run_trunk_into_slot(
            0,
            false,
            0,
            0,
            entities_flat,
            entity_mask,
            pair_codes,
            goal,
            scratch,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_into_slot(
        &self,
        slot_idx: usize,
        keyed: bool,
        state_hash: u64,
        goal_hash: u64,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4W4MoeNetScratch,
    ) {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let baked_lut = self.baked_pair_lut.as_slice();

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);

        let max_k = d.max(base.entity_dim).max(base.goal_dim);
        scratch.w4.ensure_w4_capacity(n, max_k.div_ceil(32) * 32);
        let v4 = &mut scratch.w4.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[slot_idx].ensure_entities(n, d, base.d_pol);
        let act_u7 = &mut scratch.w4.act_u7;
        let act_scales = &mut scratch.w4.act_scales;
        let act_mins = &mut scratch.w4.act_mins;
        let act_neg_gsum = &mut scratch.w4.act_neg_gsum;

        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(goal.len(), base.goal_dim);
            let film_dim = base.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            quantize_activations_u7_gsum(
                backend,
                1,
                base.goal_dim,
                goal,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
            );
            gemm_w4u7_gsum(
                backend,
                1,
                &film_lin.w,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                Some(film_lin.b.as_slice()),
                &mut v4.film[..film_dim],
            );
            true
        } else {
            false
        };

        let h_buf = &mut v4.slots[slot_idx].h[..n * d];

        quantize_activations_u7_gsum(
            backend,
            n,
            base.entity_dim,
            entities_flat,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
        );
        gemm_w4u7_gsum(
            backend,
            n,
            &self.enc_proj,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
            None,
            h_buf,
        );

        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();
        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            v4.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        v4.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let has_smolgen = if let Some(ref sg) = layer.smolgen {
                let h0 = &h_buf[..d];
                let wt = sg.w_t.as_slice();
                let sb = sg.b.as_slice();
                for head in 0..n_heads {
                    let (d0, d1) = simd::dot2_f32(
                        tier,
                        h0,
                        &wt[head * d..(head + 1) * d],
                        &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                    );
                    let alpha = d0 + sb[head];
                    let beta = d1 + sb[n_heads + head];
                    v4.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    v4.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            let n1_g = layer.norm1.as_slice();
            let d_pad32 = layer.qkv.k_pad32();
            let d_groups = layer.qkv.n_groups();
            let row_buf = &mut v4.normed[..d];
            if has_film {
                let fg = &v4.film[film_base..film_base + d];
                let fb = &v4.film[film_base + d..film_base + 2 * d];
                rms_norm_film_batch_u7_gsum(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad32,
                    h_buf,
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..n * d_pad32],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                    &mut act_neg_gsum[..n * d_groups],
                );
            } else {
                rms_norm_batch_u7_gsum(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad32,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..n * d_pad32],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                    &mut act_neg_gsum[..n * d_groups],
                );
            }

            gemm_w4u7_gsum(
                backend,
                n,
                &layer.qkv,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                &mut v4.qkv[..n * qkv_stride],
            );

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &baked_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &baked_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &v4.smolgen_g1[..n_heads],
                    &v4.smolgen_g2[..n_heads],
                ))
            } else {
                None
            };
            simd::self_attend_v4(
                tier,
                n,
                n_heads,
                head_dim,
                &v4.qkv[..n * qkv_stride],
                pair_codes,
                lut_layer1,
                lut_layer2,
                lut_entries,
                &v4.attn_mask_bias[..n_pad16],
                &mut v4.attn_kt,
                &mut v4.attn_vh,
                &mut v4.attn_probs,
                &mut v4.attn_ctx[..n * d],
            );

            quantize_activations_u7_gsum(
                backend,
                n,
                d,
                &v4.attn_ctx[..n * d],
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
            );
            gemm_w4u7_add_residual_gsum(
                backend,
                n,
                &layer.o_proj,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                h_buf,
            );

            // Single-pass Pre-RMSNorm (+ optional FiLM) -> FP32 (router) + (u7, gsum) (experts),
            // then fused residual-accumulating W4 MoE FFN directly into `h_buf`.
            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &v4.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &v4.film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_fp32_and_u7_gsum(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad32,
                    h_buf,
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..n * d],
                    &mut act_u7[..n * d_pad32],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                    &mut act_neg_gsum[..n * d_groups],
                );
            } else {
                rms_norm_batch_fp32_and_u7_gsum(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad32,
                    h_buf,
                    n2_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..n * d],
                    &mut act_u7[..n * d_pad32],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                    &mut act_neg_gsum[..n * d_groups],
                );
            }

            layer.ffn.forward_add_residual_prequant(
                &v4.normed[..n * d],
                &act_u7[..n * d_pad32],
                &act_scales[..n],
                &act_mins[..n],
                &act_neg_gsum[..n * d_groups],
                Some(entity_mask),
                h_buf,
                None,
                &mut scratch.moe,
            );
        }

        simd::rms_norm_batch_inplace(tier, n, d, h_buf, self.final_norm.as_slice(), RMS_NORM_EPS);

        let slot = &mut v4.slots[slot_idx];
        slot.entity_mask[..n].copy_from_slice(entity_mask);
        slot.n_entities = n;
        slot.kv_valid = false;
        slot.kv_model_gen = 0;
        let key = &mut v4.slot_keys[slot_idx];
        key.valid = true;
        key.keyed = keyed;
        key.model_gen = self.model_gen;
        key.state_hash = state_hash;
        key.goal_hash = goal_hash;
        v4.active_slot = slot_idx;
    }

    pub fn forward_value(&self, scratch: &mut CpuV4W4MoeNetScratch) -> CpuV4Value {
        let base = &self.config.base;
        let d = base.d_model;
        let tier = self.fp32_tier;
        let backend = self.backend;
        scratch.w4.ensure_w4_capacity(1, d.div_ceil(32) * 32);
        let v4 = &mut scratch.w4.v4;
        assert!(
            v4.slot_keys[v4.active_slot].valid,
            "forward_trunk must run before forward_value"
        );
        let h0 = &v4.slots[v4.active_slot].h[..d];
        quantize_activations_u7_gsum(
            backend,
            1,
            d,
            h0,
            &mut scratch.w4.act_u7,
            &mut scratch.w4.act_scales,
            &mut scratch.w4.act_mins,
            &mut scratch.w4.act_neg_gsum,
        );
        let val_h = &mut v4.val_h[..d];
        gemm_w4u7_gsum(
            backend,
            1,
            &self.val_fc1.w,
            &scratch.w4.act_u7,
            &scratch.w4.act_scales,
            &scratch.w4.act_mins,
            &scratch.w4.act_neg_gsum,
            Some(self.val_fc1.b.as_slice()),
            val_h,
        );
        simd::silu_inplace(tier, val_h);

        let val_out_pad = self.val_out_pad;
        let out_raw = &mut v4.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.val_fc2_w_pad.as_slice(),
            self.val_fc2_b_pad.as_slice(),
            out_raw,
        );
        decode_v4_value(base, out_raw)
    }

    /// Evaluates native `W4Group32 / u7` value + multi-task outputs with Wave 22 final-layer `H[0]`
    /// pruning: final layer computes Q only on token 0 (`gemm_w4u7_ob_range_gsum`), `O(N)`
    /// `self_attend_v4_query0`, 1-row `o_proj`, and routes **only token 0** through the final
    /// layer's `CpuV4W4MoeFfn` (**0 ULP bit-exact** with `forward_trunk + forward_value` and
    /// **0 steady-state allocs**).
    pub fn eval_value_only(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4W4MoeNetScratch,
    ) -> CpuV4Value {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let baked_lut = self.baked_pair_lut.as_slice();

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);

        let max_k = d.max(base.entity_dim).max(base.goal_dim);
        scratch.w4.ensure_w4_capacity(n, max_k.div_ceil(32) * 32);
        let v4 = &mut scratch.w4.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[0].ensure_entities(n, d, base.d_pol);
        v4.slot_keys[0].valid = false;
        v4.slot_keys[0].keyed = false;
        v4.slots[0].kv_valid = false;
        v4.slots[0].kv_model_gen = 0;
        let act_u7 = &mut scratch.w4.act_u7;
        let act_scales = &mut scratch.w4.act_scales;
        let act_mins = &mut scratch.w4.act_mins;
        let act_neg_gsum = &mut scratch.w4.act_neg_gsum;

        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(goal.len(), base.goal_dim);
            let film_dim = base.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            quantize_activations_u7_gsum(
                backend,
                1,
                base.goal_dim,
                goal,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
            );
            gemm_w4u7_gsum(
                backend,
                1,
                &film_lin.w,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                Some(film_lin.b.as_slice()),
                &mut v4.film[..film_dim],
            );
            true
        } else {
            false
        };

        let h_buf = &mut v4.slots[0].h[..n * d];

        quantize_activations_u7_gsum(
            backend,
            n,
            base.entity_dim,
            entities_flat,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
        );
        gemm_w4u7_gsum(
            backend,
            n,
            &self.enc_proj,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
            None,
            h_buf,
        );

        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();
        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            v4.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        v4.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        let last_layer = self.layers.len() - 1;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let has_smolgen = if let Some(ref sg) = layer.smolgen {
                let h0 = &h_buf[..d];
                let wt = sg.w_t.as_slice();
                let sb = sg.b.as_slice();
                for head in 0..n_heads {
                    let (d0, d1) = simd::dot2_f32(
                        tier,
                        h0,
                        &wt[head * d..(head + 1) * d],
                        &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                    );
                    let alpha = d0 + sb[head];
                    let beta = d1 + sb[n_heads + head];
                    v4.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    v4.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            let n1_g = layer.norm1.as_slice();
            let d_pad32 = layer.qkv.k_pad32();
            let d_groups = layer.qkv.n_groups();
            let row_buf = &mut v4.normed[..d];
            if has_film {
                let fg = &v4.film[film_base..film_base + d];
                let fb = &v4.film[film_base + d..film_base + 2 * d];
                rms_norm_film_batch_u7_gsum(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad32,
                    h_buf,
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..n * d_pad32],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                    &mut act_neg_gsum[..n * d_groups],
                );
            } else {
                rms_norm_batch_u7_gsum(
                    tier,
                    backend,
                    n,
                    d,
                    d_pad32,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..n * d_pad32],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                    &mut act_neg_gsum[..n * d_groups],
                );
            }

            if l_idx == last_layer {
                let d_ob = d / 16;
                gemm_w4u7_ob_range_gsum(
                    backend,
                    n,
                    &layer.qkv,
                    d_ob,
                    3 * d_ob,
                    qkv_stride,
                    act_u7,
                    act_scales,
                    act_mins,
                    act_neg_gsum,
                    None,
                    &mut v4.qkv[..n * qkv_stride],
                );
                gemm_w4u7_ob_range_gsum(
                    backend,
                    1,
                    &layer.qkv,
                    0,
                    d_ob,
                    qkv_stride,
                    act_u7,
                    act_scales,
                    act_mins,
                    act_neg_gsum,
                    None,
                    &mut v4.qkv[..d],
                );
            } else {
                gemm_w4u7_gsum(
                    backend,
                    n,
                    &layer.qkv,
                    act_u7,
                    act_scales,
                    act_mins,
                    act_neg_gsum,
                    None,
                    &mut v4.qkv[..n * qkv_stride],
                );
            }

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &baked_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &baked_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &v4.smolgen_g1[..n_heads],
                    &v4.smolgen_g2[..n_heads],
                ))
            } else {
                None
            };

            let m_out = if l_idx == last_layer {
                simd::self_attend_v4_query0(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    &v4.qkv[..n * qkv_stride],
                    &pair_codes[..n],
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..d],
                );
                1
            } else {
                simd::self_attend_v4(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    &v4.qkv[..n * qkv_stride],
                    pair_codes,
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_kt,
                    &mut v4.attn_vh,
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..n * d],
                );
                n
            };

            quantize_activations_u7_gsum(
                backend,
                m_out,
                d,
                &v4.attn_ctx[..m_out * d],
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
            );
            gemm_w4u7_add_residual_gsum(
                backend,
                m_out,
                &layer.o_proj,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                &mut h_buf[..m_out * d],
            );

            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &v4.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &v4.film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_fp32_and_u7_gsum(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad32,
                    &h_buf[..m_out * d],
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                    &mut act_u7[..m_out * d_pad32],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                    &mut act_neg_gsum[..m_out * d_groups],
                );
            } else {
                rms_norm_batch_fp32_and_u7_gsum(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad32,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                    &mut act_u7[..m_out * d_pad32],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                    &mut act_neg_gsum[..m_out * d_groups],
                );
            }

            layer.ffn.forward_add_residual_prequant(
                &v4.normed[..m_out * d],
                &act_u7[..m_out * d_pad32],
                &act_scales[..m_out],
                &act_mins[..m_out],
                &act_neg_gsum[..m_out * d_groups],
                Some(&entity_mask[..m_out]),
                &mut h_buf[..m_out * d],
                None,
                &mut scratch.moe,
            );
        }

        let d_pad32 = self.val_fc1.w.k_pad32();
        let d_groups = self.val_fc1.w.n_groups();
        rms_norm_batch_u7_gsum(
            tier,
            backend,
            1,
            d,
            d_pad32,
            &h_buf[..d],
            self.final_norm.as_slice(),
            RMS_NORM_EPS,
            &mut v4.normed[..d],
            &mut act_u7[..d_pad32],
            &mut act_scales[..1],
            &mut act_mins[..1],
            &mut act_neg_gsum[..d_groups],
        );
        let val_h = &mut v4.val_h[..d];
        gemm_w4u7_gsum(
            backend,
            1,
            &self.val_fc1.w,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
            Some(self.val_fc1.b.as_slice()),
            val_h,
        );
        simd::silu_inplace(tier, val_h);
        let val_out_pad = self.val_out_pad;
        let out_raw = &mut v4.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.val_fc2_w_pad.as_slice(),
            self.val_fc2_b_pad.as_slice(),
            out_raw,
        );
        decode_v4_value(base, out_raw)
    }

    /// Evaluates the native `W4Group32 / u7` Sparse MoE Transformer trunk into slot 0 using an
    /// NNUE-style [`Layer0DeltaCache`].
    ///
    /// **0 ULP bit-exact** with `forward_trunk` across all 4 `VnniBackend`s and **0 steady-state
    /// heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_incremental<Sig: Copy + Eq>(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        goal_hash: u64,
        entity_sigs: &[Sig],
        delta: &mut Layer0DeltaCache<Sig>,
        scratch: &mut CpuV4W4MoeNetScratch,
    ) {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);
        assert_eq!(entity_sigs.len(), n);

        let max_k = d.max(base.entity_dim).max(base.goal_dim);
        scratch.w4.ensure_w4_capacity(n, max_k.div_ceil(32) * 32);
        scratch.w4.v4.ensure_trunk_capacity(n);
        scratch.w4.v4.slots[0].ensure_entities(n, d, base.d_pol);

        let has_film = self.prepare_layer0_incremental(
            entities_flat,
            goal,
            goal_hash,
            n,
            entity_sigs,
            delta,
            scratch,
        );
        self.run_trunk_from_l0::<false>(
            n,
            has_film,
            entity_mask,
            pair_codes,
            &delta.film,
            &delta.h0_enc[..n * d],
            &delta.qkv0[..n * 3 * d],
            scratch,
        );

        let v4 = &mut scratch.w4.v4;
        let h_buf = &mut v4.slots[0].h[..n * d];
        simd::rms_norm_batch_inplace(
            self.fp32_tier,
            n,
            d,
            h_buf,
            self.final_norm.as_slice(),
            RMS_NORM_EPS,
        );

        let slot = &mut v4.slots[0];
        slot.entity_mask[..n].copy_from_slice(entity_mask);
        slot.n_entities = n;
        slot.kv_valid = false;
        slot.kv_model_gen = 0;
        let key = &mut v4.slot_keys[0];
        key.valid = true;
        key.keyed = false;
        key.model_gen = self.model_gen;
        key.state_hash = 0;
        key.goal_hash = 0;
        v4.active_slot = 0;
    }

    /// Evaluates native `W4Group32 / u7` Sparse MoE value + multi-task outputs using BOTH
    /// [`Layer0DeltaCache`] AND Wave 22 final-layer `GlobalSummary` (`H[0]`) pruning.
    ///
    /// **0 ULP bit-exact** with `eval_value_only` across all 4 `VnniBackend`s with the same
    /// `fp32_tier`, and **0 steady-state heap allocations**. Invalidates slot 0 of `scratch`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_value_incremental<Sig: Copy + Eq>(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        goal_hash: u64,
        entity_sigs: &[Sig],
        delta: &mut Layer0DeltaCache<Sig>,
        scratch: &mut CpuV4W4MoeNetScratch,
    ) -> CpuV4Value {
        let base = &self.config.base;
        let n = entity_mask.len();
        let d = base.d_model;
        let tier = self.fp32_tier;
        let backend = self.backend;
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * base.entity_dim);
        assert_eq!(pair_codes.len(), n * n);
        assert_eq!(entity_sigs.len(), n);

        let max_k = d.max(base.entity_dim).max(base.goal_dim);
        scratch.w4.ensure_w4_capacity(n, max_k.div_ceil(32) * 32);
        scratch.w4.v4.ensure_trunk_capacity(n);
        scratch.w4.v4.slots[0].ensure_entities(n, d, base.d_pol);
        scratch.w4.v4.slot_keys[0].valid = false;
        scratch.w4.v4.slot_keys[0].keyed = false;
        scratch.w4.v4.slots[0].kv_valid = false;
        scratch.w4.v4.slots[0].kv_model_gen = 0;

        let has_film = self.prepare_layer0_incremental(
            entities_flat,
            goal,
            goal_hash,
            n,
            entity_sigs,
            delta,
            scratch,
        );
        self.run_trunk_from_l0::<true>(
            n,
            has_film,
            entity_mask,
            pair_codes,
            &delta.film,
            &delta.h0_enc[..n * d],
            &delta.qkv0[..n * 3 * d],
            scratch,
        );

        let v4 = &mut scratch.w4.v4;
        let act_u7 = &mut scratch.w4.act_u7;
        let act_scales = &mut scratch.w4.act_scales;
        let act_mins = &mut scratch.w4.act_mins;
        let act_neg_gsum = &mut scratch.w4.act_neg_gsum;
        let d_pad32 = self.val_fc1.w.k_pad32();
        let d_groups = self.val_fc1.w.n_groups();
        rms_norm_batch_u7_gsum(
            tier,
            backend,
            1,
            d,
            d_pad32,
            &v4.slots[0].h[..d],
            self.final_norm.as_slice(),
            RMS_NORM_EPS,
            &mut v4.normed[..d],
            &mut act_u7[..d_pad32],
            &mut act_scales[..1],
            &mut act_mins[..1],
            &mut act_neg_gsum[..d_groups],
        );
        let val_h = &mut v4.val_h[..d];
        gemm_w4u7_gsum(
            backend,
            1,
            &self.val_fc1.w,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
            Some(self.val_fc1.b.as_slice()),
            val_h,
        );
        simd::silu_inplace(tier, val_h);
        let val_out_pad = self.val_out_pad;
        let out_raw = &mut v4.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.val_fc2_w_pad.as_slice(),
            self.val_fc2_b_pad.as_slice(),
            out_raw,
        );
        decode_v4_value(base, out_raw)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_layer0_incremental<Sig: Copy + Eq>(
        &self,
        entities_flat: &[f32],
        goal: &[f32],
        goal_hash: u64,
        n: usize,
        entity_sigs: &[Sig],
        delta: &mut Layer0DeltaCache<Sig>,
        scratch: &mut CpuV4W4MoeNetScratch,
    ) -> bool {
        let base = &self.config.base;
        let d = base.d_model;
        let ed = base.entity_dim;
        let qkv_stride = 3 * d;
        let film_dim = if base.goal_dim > 0 {
            base.film_out_dim()
        } else {
            0
        };
        let tier = self.fp32_tier;
        let backend = self.backend;
        let layer0 = &self.layers[0];
        let n1_g = layer0.norm1.as_slice();
        let d_pad32 = layer0.qkv.k_pad32();
        let d_groups = layer0.qkv.n_groups();

        assert_eq!(delta.d_model, d, "Layer0DeltaCache d_model mismatch");
        assert_eq!(delta.entity_dim, ed, "Layer0DeltaCache entity_dim mismatch");
        assert_eq!(delta.film_dim, film_dim, "Layer0DeltaCache film_dim mismatch");
        if self.film_proj.is_some() {
            assert_eq!(goal.len(), base.goal_dim);
        }

        let has_film = self.film_proj.is_some();
        let hit = delta.prepare_dirty_rows(self.model_gen, goal_hash, n, entity_sigs);

        let act_u7 = &mut scratch.w4.act_u7;
        let act_scales = &mut scratch.w4.act_scales;
        let act_mins = &mut scratch.w4.act_mins;
        let act_neg_gsum = &mut scratch.w4.act_neg_gsum;
        let row_buf = &mut scratch.w4.v4.normed[..d];

        if hit {
            let k = delta.dirty_idx.len();
            if k == 0 {
                return has_film;
            }
            if k == 1 {
                let row = delta.dirty_idx[0];
                let ent_row = &entities_flat[row * ed..(row + 1) * ed];
                let h0_row = &mut delta.h0_enc[row * d..(row + 1) * d];
                quantize_activations_u7_gsum(
                    backend,
                    1,
                    ed,
                    ent_row,
                    act_u7,
                    act_scales,
                    act_mins,
                    act_neg_gsum,
                );
                gemm_w4u7_gsum(
                    backend,
                    1,
                    &self.enc_proj,
                    act_u7,
                    act_scales,
                    act_mins,
                    act_neg_gsum,
                    None,
                    h0_row,
                );
                if has_film {
                    let fg = &delta.film[..d];
                    let fb = &delta.film[d..2 * d];
                    rms_norm_film_batch_u7_gsum(
                        tier,
                        backend,
                        1,
                        d,
                        d_pad32,
                        h0_row,
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut act_u7[..d_pad32],
                        &mut act_scales[..1],
                        &mut act_mins[..1],
                        &mut act_neg_gsum[..d_groups],
                    );
                } else {
                    rms_norm_batch_u7_gsum(
                        tier,
                        backend,
                        1,
                        d,
                        d_pad32,
                        h0_row,
                        n1_g,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut act_u7[..d_pad32],
                        &mut act_scales[..1],
                        &mut act_mins[..1],
                        &mut act_neg_gsum[..d_groups],
                    );
                }
                gemm_w4u7_gsum(
                    backend,
                    1,
                    &layer0.qkv,
                    act_u7,
                    act_scales,
                    act_mins,
                    act_neg_gsum,
                    None,
                    &mut delta.qkv0[row * qkv_stride..(row + 1) * qkv_stride],
                );
                return has_film;
            }

            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.dirty_ent[idx * ed..(idx + 1) * ed]
                    .copy_from_slice(&entities_flat[row * ed..(row + 1) * ed]);
            }
            quantize_activations_u7_gsum(
                backend,
                k,
                ed,
                &delta.dirty_ent[..k * ed],
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
            );
            gemm_w4u7_gsum(
                backend,
                k,
                &self.enc_proj,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                &mut delta.dirty_h0[..k * d],
            );
            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.h0_enc[row * d..(row + 1) * d]
                    .copy_from_slice(&delta.dirty_h0[idx * d..(idx + 1) * d]);
            }
            if has_film {
                let fg = &delta.film[..d];
                let fb = &delta.film[d..2 * d];
                rms_norm_film_batch_u7_gsum(
                    tier,
                    backend,
                    k,
                    d,
                    d_pad32,
                    &delta.dirty_h0[..k * d],
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..k * d_pad32],
                    &mut act_scales[..k],
                    &mut act_mins[..k],
                    &mut act_neg_gsum[..k * d_groups],
                );
            } else {
                rms_norm_batch_u7_gsum(
                    tier,
                    backend,
                    k,
                    d,
                    d_pad32,
                    &delta.dirty_h0[..k * d],
                    n1_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..k * d_pad32],
                    &mut act_scales[..k],
                    &mut act_mins[..k],
                    &mut act_neg_gsum[..k * d_groups],
                );
            }
            gemm_w4u7_gsum(
                backend,
                k,
                &layer0.qkv,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                &mut delta.dirty_qkv0[..k * qkv_stride],
            );
            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.qkv0[row * qkv_stride..(row + 1) * qkv_stride]
                    .copy_from_slice(&delta.dirty_qkv0[idx * qkv_stride..(idx + 1) * qkv_stride]);
            }
            return has_film;
        }

        if let Some(ref film_lin) = self.film_proj {
            quantize_activations_u7_gsum(
                backend,
                1,
                base.goal_dim,
                goal,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
            );
            gemm_w4u7_gsum(
                backend,
                1,
                &film_lin.w,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                Some(film_lin.b.as_slice()),
                &mut delta.film[..film_dim],
            );
        }
        quantize_activations_u7_gsum(
            backend,
            n,
            ed,
            entities_flat,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
        );
        gemm_w4u7_gsum(
            backend,
            n,
            &self.enc_proj,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
            None,
            &mut delta.h0_enc[..n * d],
        );
        if has_film {
            let fg = &delta.film[..d];
            let fb = &delta.film[d..2 * d];
            rms_norm_film_batch_u7_gsum(
                tier,
                backend,
                n,
                d,
                d_pad32,
                &delta.h0_enc[..n * d],
                n1_g,
                fg,
                fb,
                RMS_NORM_EPS,
                row_buf,
                &mut act_u7[..n * d_pad32],
                &mut act_scales[..n],
                &mut act_mins[..n],
                &mut act_neg_gsum[..n * d_groups],
            );
        } else {
            rms_norm_batch_u7_gsum(
                tier,
                backend,
                n,
                d,
                d_pad32,
                &delta.h0_enc[..n * d],
                n1_g,
                RMS_NORM_EPS,
                row_buf,
                &mut act_u7[..n * d_pad32],
                &mut act_scales[..n],
                &mut act_mins[..n],
                &mut act_neg_gsum[..n * d_groups],
            );
        }
        gemm_w4u7_gsum(
            backend,
            n,
            &layer0.qkv,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
            None,
            &mut delta.qkv0[..n * qkv_stride],
        );
        has_film
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_from_l0<const VALUE_ONLY: bool>(
        &self,
        n: usize,
        has_film: bool,
        entity_mask: &[f32],
        pair_codes: &[u32],
        film: &[f32],
        h0_enc: &[f32],
        qkv0: &[f32],
        scratch: &mut CpuV4W4MoeNetScratch,
    ) {
        let base = &self.config.base;
        let d = base.d_model;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let baked_lut = self.baked_pair_lut.as_slice();
        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();
        let last_layer = self.layers.len() - 1;

        let v4 = &mut scratch.w4.v4;
        let act_u7 = &mut scratch.w4.act_u7;
        let act_scales = &mut scratch.w4.act_scales;
        let act_mins = &mut scratch.w4.act_mins;
        let act_neg_gsum = &mut scratch.w4.act_neg_gsum;

        let h_copy_len = if VALUE_ONLY && last_layer == 0 {
            d
        } else {
            n * d
        };
        let h_buf = &mut v4.slots[0].h[..n * d];
        h_buf[..h_copy_len].copy_from_slice(&h0_enc[..h_copy_len]);

        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            v4.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        v4.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let d_pad32 = layer.qkv.k_pad32();
            let d_groups = layer.qkv.n_groups();

            let has_smolgen = if let Some(ref sg) = layer.smolgen {
                let h0 = &h_buf[..d];
                let wt = sg.w_t.as_slice();
                let sb = sg.b.as_slice();
                for head in 0..n_heads {
                    let (d0, d1) = simd::dot2_f32(
                        tier,
                        h0,
                        &wt[head * d..(head + 1) * d],
                        &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                    );
                    let alpha = d0 + sb[head];
                    let beta = d1 + sb[n_heads + head];
                    v4.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    v4.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            let qkv_slice: &[f32] = if l_idx == 0 {
                qkv0
            } else {
                let n1_g = layer.norm1.as_slice();
                let row_buf = &mut v4.normed[..d];
                if has_film {
                    let fg = &film[film_base..film_base + d];
                    let fb = &film[film_base + d..film_base + 2 * d];
                    rms_norm_film_batch_u7_gsum(
                        tier,
                        backend,
                        n,
                        d,
                        d_pad32,
                        h_buf,
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut act_u7[..n * d_pad32],
                        &mut act_scales[..n],
                        &mut act_mins[..n],
                        &mut act_neg_gsum[..n * d_groups],
                    );
                } else {
                    rms_norm_batch_u7_gsum(
                        tier,
                        backend,
                        n,
                        d,
                        d_pad32,
                        h_buf,
                        n1_g,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut act_u7[..n * d_pad32],
                        &mut act_scales[..n],
                        &mut act_mins[..n],
                        &mut act_neg_gsum[..n * d_groups],
                    );
                }

                if VALUE_ONLY && l_idx == last_layer {
                    let d_ob = d / 16;
                    gemm_w4u7_ob_range_gsum(
                        backend,
                        n,
                        &layer.qkv,
                        d_ob,
                        3 * d_ob,
                        qkv_stride,
                        act_u7,
                        act_scales,
                        act_mins,
                        act_neg_gsum,
                        None,
                        &mut v4.qkv[..n * qkv_stride],
                    );
                    gemm_w4u7_ob_range_gsum(
                        backend,
                        1,
                        &layer.qkv,
                        0,
                        d_ob,
                        qkv_stride,
                        act_u7,
                        act_scales,
                        act_mins,
                        act_neg_gsum,
                        None,
                        &mut v4.qkv[..d],
                    );
                } else {
                    gemm_w4u7_gsum(
                        backend,
                        n,
                        &layer.qkv,
                        act_u7,
                        act_scales,
                        act_mins,
                        act_neg_gsum,
                        None,
                        &mut v4.qkv[..n * qkv_stride],
                    );
                }
                &v4.qkv[..n * qkv_stride]
            };

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &baked_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &baked_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &v4.smolgen_g1[..n_heads],
                    &v4.smolgen_g2[..n_heads],
                ))
            } else {
                None
            };

            let m_out = if VALUE_ONLY && l_idx == last_layer {
                simd::self_attend_v4_query0(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    qkv_slice,
                    &pair_codes[..n],
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..d],
                );
                1
            } else {
                simd::self_attend_v4(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    qkv_slice,
                    pair_codes,
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &v4.attn_mask_bias[..n_pad16],
                    &mut v4.attn_kt,
                    &mut v4.attn_vh,
                    &mut v4.attn_probs,
                    &mut v4.attn_ctx[..n * d],
                );
                n
            };

            quantize_activations_u7_gsum(
                backend,
                m_out,
                d,
                &v4.attn_ctx[..m_out * d],
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
            );
            gemm_w4u7_add_residual_gsum(
                backend,
                m_out,
                &layer.o_proj,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                &mut h_buf[..m_out * d],
            );

            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &film[film_base + 2 * d..film_base + 3 * d];
                let fb = &film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_fp32_and_u7_gsum(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad32,
                    &h_buf[..m_out * d],
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                    &mut act_u7[..m_out * d_pad32],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                    &mut act_neg_gsum[..m_out * d_groups],
                );
            } else {
                rms_norm_batch_fp32_and_u7_gsum(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad32,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    &mut v4.normed[..m_out * d],
                    &mut act_u7[..m_out * d_pad32],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                    &mut act_neg_gsum[..m_out * d_groups],
                );
            }

            layer.ffn.forward_add_residual_prequant(
                &v4.normed[..m_out * d],
                &act_u7[..m_out * d_pad32],
                &act_scales[..m_out],
                &act_mins[..m_out],
                &act_neg_gsum[..m_out * d_groups],
                Some(&entity_mask[..m_out]),
                &mut h_buf[..m_out * d],
                None,
                &mut scratch.moe,
            );
        }
    }

    fn ensure_policy_kv(&self, scratch: &mut CpuV4W4MoeNetScratch) {
        let base = &self.config.base;
        let d = base.d_model;
        let d_pol = base.d_pol;
        let n_pol_heads = base.n_pol_heads;
        let pol_head_dim = base.pol_head_dim();
        let tier = self.fp32_tier;
        let active = scratch.w4.v4.active_slot;
        assert!(
            scratch.w4.v4.slot_keys[active].valid,
            "forward_trunk must run before forward_policy_q"
        );
        if scratch.w4.v4.slots[active].kv_valid
            && scratch.w4.v4.slots[active].kv_tier == tier
            && scratch.w4.v4.slots[active].kv_model_gen == self.model_gen
            && scratch.w4.v4.slot_keys[active].model_gen == self.model_gen
        {
            return;
        }
        let n = scratch.w4.v4.slots[active].n_entities;
        scratch.w4.ensure_w4_capacity(n, d.div_ceil(32) * 32);
        scratch.w4.v4.ensure_trunk_capacity(n);

        let backend = self.backend;
        let slot = &mut scratch.w4.v4.slots[active];
        slot.ensure_entities(n, d, d_pol);
        let h = &slot.h[..n * d];
        let kvat_stride = 4 * d_pol;
        let pol_kvat = &mut scratch.w4.v4.pol_kvat_tmp[..n * kvat_stride];

        quantize_activations_u7_gsum(
            backend,
            n,
            d,
            h,
            &mut scratch.w4.act_u7,
            &mut scratch.w4.act_scales,
            &mut scratch.w4.act_mins,
            &mut scratch.w4.act_neg_gsum,
        );
        gemm_w4u7_gsum(
            backend,
            n,
            &self.pol_kvat,
            &scratch.w4.act_u7,
            &scratch.w4.act_scales,
            &scratch.w4.act_mins,
            &scratch.w4.act_neg_gsum,
            None,
            pol_kvat,
        );
        simd::pack_kv_all_heads(
            tier,
            n,
            n_pol_heads,
            pol_head_dim,
            pol_kvat,
            kvat_stride,
            &pol_kvat[d_pol..],
            kvat_stride,
            &slot.entity_mask[..n],
            &mut slot.pol_mask_bias,
            &mut slot.pol_kt,
            &mut slot.pol_vh,
        );
        for i in 0..n {
            let src_a = i * kvat_stride + 2 * d_pol;
            let src_t = src_a + d_pol;
            let dst = i * d_pol;
            slot.pol_actor[dst..dst + d_pol].copy_from_slice(&pol_kvat[src_a..src_a + d_pol]);
            slot.pol_target[dst..dst + d_pol].copy_from_slice(&pol_kvat[src_t..src_t + d_pol]);
        }
        slot.kv_tier = tier;
        slot.kv_model_gen = self.model_gen;
        slot.kv_valid = true;
    }

    fn run_policy_q_hidden(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &mut CpuV4W4MoeNetScratch,
    ) {
        let base = &self.config.base;
        let n_act = actor_indices.len();
        assert_eq!(target_indices.len(), n_act, "target_indices length mismatch");
        assert_eq!(
            actions_flat.len(),
            n_act * base.action_dim,
            "actions_flat length mismatch"
        );

        self.ensure_policy_kv(scratch);
        let d_pol = base.d_pol;
        let k_max = base.action_dim.max(d_pol);
        scratch.w4.ensure_w4_capacity(n_act, k_max.div_ceil(32) * 32);
        scratch.w4.v4.ensure_action_capacity(n_act);

        let n_pol_heads = base.n_pol_heads;
        let pol_head_dim = base.pol_head_dim();
        let tier = self.fp32_tier;
        let backend = self.backend;

        let v4 = &mut scratch.w4.v4;
        let act_u7 = &mut scratch.w4.act_u7;
        let act_scales = &mut scratch.w4.act_scales;
        let act_mins = &mut scratch.w4.act_mins;
        let act_neg_gsum = &mut scratch.w4.act_neg_gsum;

        quantize_activations_u7_gsum(
            backend,
            n_act,
            base.action_dim,
            actions_flat,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
        );
        gemm_w4u7_gsum(
            backend,
            n_act,
            &self.act_proj.w,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
            Some(self.act_proj.b.as_slice()),
            &mut v4.q_act[..n_act * d_pol],
        );

        let slot = &v4.slots[v4.active_slot];
        let n_ent = slot.n_entities;
        let pol_actor = &slot.pol_actor[..n_ent * d_pol];
        let pol_target = &slot.pol_target[..n_ent * d_pol];

        for a in 0..n_act {
            let qa = &mut v4.q_act[a * d_pol..(a + 1) * d_pol];
            let a_idx = actor_indices[a];
            if a_idx >= 0 && (a_idx as usize) < n_ent {
                let off = (a_idx as usize) * d_pol;
                simd::add_inplace(tier, qa, &pol_actor[off..off + d_pol]);
            }
            let t_idx = target_indices[a];
            if t_idx >= 0 && (t_idx as usize) < n_ent {
                let off = (t_idx as usize) * d_pol;
                simd::add_inplace(tier, qa, &pol_target[off..off + d_pol]);
            }
        }

        simd::attend_shared_kv_prepacked(
            tier,
            n_act,
            n_ent,
            n_pol_heads,
            pol_head_dim,
            &v4.q_act[..n_act * d_pol],
            &slot.pol_kt,
            &slot.pol_vh,
            &slot.pol_mask_bias,
            &mut v4.attn_probs,
            &mut v4.pol_ctx[..n_act * d_pol],
        );

        quantize_activations_u7_gsum(
            backend,
            n_act,
            d_pol,
            &v4.pol_ctx[..n_act * d_pol],
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
        );
        gemm_w4u7_add_residual_gsum(
            backend,
            n_act,
            &self.pol_o.w,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
            Some(self.pol_o.b.as_slice()),
            &mut v4.q_act[..n_act * d_pol],
        );

        quantize_activations_u7_gsum(
            backend,
            n_act,
            d_pol,
            &v4.q_act[..n_act * d_pol],
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
        );
        gemm_w4u7_gsum(
            backend,
            n_act,
            &self.pol_fc1.w,
            act_u7,
            act_scales,
            act_mins,
            act_neg_gsum,
            Some(self.pol_fc1.b.as_slice()),
            &mut v4.pol_h[..n_act * d_pol],
        );
        simd::silu_inplace(tier, &mut v4.pol_h[..n_act * d_pol]);
    }

    pub fn forward_policy_q_into(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &mut CpuV4W4MoeNetScratch,
        out_policy: &mut [f32],
        out_q: &mut [f32],
    ) {
        let n_act = actor_indices.len();
        assert!(
            out_policy.len() >= n_act && out_q.len() >= n_act,
            "forward_policy_q_into output slice too short"
        );
        if n_act == 0 {
            return;
        }
        self.run_policy_q_hidden(actions_flat, actor_indices, target_indices, scratch);
        let d_pol = self.config.base.d_pol;
        let tier = self.fp32_tier;
        let w0 = &self.pol_fc2_w0.as_slice()[..d_pol];
        let w1 = &self.pol_fc2_w1.as_slice()[..d_pol];
        let [b0, b1] = self.pol_fc2_b;
        simd::dot2_batch_bias(
            tier,
            n_act,
            d_pol,
            &scratch.w4.v4.pol_h[..n_act * d_pol],
            w0,
            w1,
            b0,
            b1,
            &mut out_policy[..n_act],
            &mut out_q[..n_act],
        );
    }

    pub fn forward_policy_q<'a>(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &'a mut CpuV4W4MoeNetScratch,
    ) -> (&'a [f32], &'a [f32]) {
        let n_act = actor_indices.len();
        if n_act == 0 {
            return (&[], &[]);
        }
        self.run_policy_q_hidden(actions_flat, actor_indices, target_indices, scratch);
        let d_pol = self.config.base.d_pol;
        let tier = self.fp32_tier;
        let w0 = &self.pol_fc2_w0.as_slice()[..d_pol];
        let w1 = &self.pol_fc2_w1.as_slice()[..d_pol];
        let [b0, b1] = self.pol_fc2_b;
        simd::dot2_batch_bias(
            tier,
            n_act,
            d_pol,
            &scratch.w4.v4.pol_h[..n_act * d_pol],
            w0,
            w1,
            b0,
            b1,
            &mut scratch.w4.v4.policy_logits[..n_act],
            &mut scratch.w4.v4.sibling_q[..n_act],
        );
        (
            &scratch.w4.v4.policy_logits[..n_act],
            &scratch.w4.v4.sibling_q[..n_act],
        )
    }

    /// Evaluates the native `W4Group32 / u7` Sparse MoE Transformer trunk across `inputs.len()`
    /// independent states (supporting mixed entity counts `N_i`) with **0 ULP bit-exact** parity
    /// vs single-state `forward_trunk` and **0 steady-state heap allocations**.
    pub fn forward_trunk_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4W4MoeNetBatchScratch,
    ) {
        let b_total = inputs.len();
        if b_total == 0 {
            scratch.batch_len = 0;
            scratch.total_tokens = 0;
            scratch.offsets[0] = 0;
            return;
        }
        let d = self.config.base.d_model;
        if scratch.offsets.len() < b_total + 1 {
            scratch.offsets.resize(b_total + 1, 0);
        }
        scratch.offsets[0] = 0;
        let mut total_m = 0usize;
        for (i, s) in inputs.iter().enumerate() {
            total_m += s.entity_mask.len();
            scratch.offsets[i + 1] = total_m;
        }
        if scratch.h.len() < total_m * d {
            scratch.h.resize(total_m * d, 0.0);
        }

        let max_b = scratch.max_batch;
        let max_tok = scratch.max_chunk_tokens;
        let mut start = 0usize;
        while start < b_total {
            let (end, chunk_m, max_n) = next_batch_chunk_end(inputs, start, max_b, max_tok);
            let tok_base = scratch.offsets[start];
            self.run_trunk_chunk_into_h(
                &inputs[start..end],
                tok_base,
                chunk_m,
                max_n,
                true,
                scratch,
            );
            start = end;
        }
        scratch.batch_len = b_total;
        scratch.total_tokens = total_m;
    }

    /// Evaluates native `W4Group32 / u7` Sparse MoE trunk + value head across `inputs.len()`
    /// independent states into `out[..inputs.len()]` with **0 steady-state heap allocations**,
    /// Wave 22 final-layer `H[0]` pruning (`gemm_w4u7_ob_range_gsum` Q-only on token 0), and
    /// **0 ULP bit-exact** parity with single-state `eval_value_only`.
    pub fn eval_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4W4MoeNetBatchScratch,
        out: &mut [CpuV4Value],
    ) {
        let b_total = inputs.len();
        assert!(
            out.len() >= b_total,
            "CpuV4W4MoeNet::eval_batch: output slice len {} < inputs len {}",
            out.len(),
            b_total
        );
        if b_total == 0 {
            return;
        }

        let base = &self.config.base;
        let d = base.d_model;
        let d_pad32 = self.val_fc1.w.k_pad32();
        let d_groups = self.val_fc1.w.n_groups();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let val_out_pad = self.val_out_pad;
        let fn_g = self.final_norm.as_slice();
        let max_b = scratch.max_batch;
        let max_tok = scratch.max_chunk_tokens;

        let mut start = 0usize;
        while start < b_total {
            let (end, chunk_m, max_n) = next_batch_chunk_end(inputs, start, max_b, max_tok);
            let chunk_b = end - start;
            if scratch.h.len() < chunk_m * d {
                scratch.h.resize(chunk_m * d, 0.0);
            }
            self.run_trunk_chunk_into_h(
                &inputs[start..end],
                0,
                chunk_m,
                max_n,
                false,
                scratch,
            );

            rms_norm_batch_u7_gsum(
                tier,
                backend,
                chunk_b,
                d,
                d_pad32,
                &scratch.val_h0_batch[..chunk_b * d],
                fn_g,
                RMS_NORM_EPS,
                &mut scratch.norm_row[..d],
                &mut scratch.act_u7[..chunk_b * d_pad32],
                &mut scratch.act_scales[..chunk_b],
                &mut scratch.act_mins[..chunk_b],
                &mut scratch.act_neg_gsum[..chunk_b * d_groups],
            );

            gemm_w4u7_gsum(
                backend,
                chunk_b,
                &self.val_fc1.w,
                &scratch.act_u7,
                &scratch.act_scales,
                &scratch.act_mins,
                &scratch.act_neg_gsum,
                Some(self.val_fc1.b.as_slice()),
                &mut scratch.val_h_batch[..chunk_b * d],
            );
            simd::silu_inplace(tier, &mut scratch.val_h_batch[..chunk_b * d]);
            simd::gemm_packed64(
                tier,
                chunk_b,
                d,
                val_out_pad,
                &scratch.val_h_batch[..chunk_b * d],
                self.val_fc2_w_pad.as_slice(),
                self.val_fc2_b_pad.as_slice(),
                &mut scratch.val_out_batch[..chunk_b * val_out_pad],
            );

            for b in 0..chunk_b {
                out[start + b] = decode_v4_value(
                    base,
                    &scratch.val_out_batch[b * val_out_pad..(b + 1) * val_out_pad],
                );
            }
            start = end;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_chunk_into_h(
        &self,
        chunk: &[V4StateRef<'_>],
        tok_base: usize,
        chunk_m: usize,
        max_n: usize,
        apply_final_norm: bool,
        scratch: &mut CpuV4W4MoeNetBatchScratch,
    ) {
        let base = &self.config.base;
        let chunk_b = chunk.len();
        let d = base.d_model;
        let entity_dim = base.entity_dim;
        let goal_dim = base.goal_dim;
        let n_heads = base.n_heads;
        let head_dim = base.head_dim();
        let lut_entries = base.pair_lut_entries();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let baked_lut = self.baked_pair_lut.as_slice();

        scratch.ensure_chunk_capacity(chunk_b, chunk_m, max_n);

        scratch.chunk_offsets[0] = 0;
        let mut cursor = 0usize;
        for (b, s) in chunk.iter().enumerate() {
            let n_b = s.entity_mask.len();
            assert!(n_b >= 1, "at least GlobalSummary token 0 is required");
            assert_eq!(s.entities_flat.len(), n_b * entity_dim);
            assert_eq!(s.pair_codes.len(), n_b * n_b);
            if goal_dim > 0 {
                assert_eq!(s.goal.len(), goal_dim);
            }
            scratch.chunk_mask[cursor..cursor + n_b].copy_from_slice(s.entity_mask);
            scratch.chunk_tok0_mask[b] = s.entity_mask[0];
            cursor += n_b;
            scratch.chunk_offsets[b + 1] = cursor;
        }
        debug_assert_eq!(cursor, chunk_m);

        let film_dim = if goal_dim > 0 { base.film_out_dim() } else { 0 };
        let has_film = if let Some(ref film_lin) = self.film_proj {
            let goals_src: &[f32] = if chunk_b == 1 {
                chunk[0].goal
            } else {
                for (b, s) in chunk.iter().enumerate() {
                    scratch.goals_batch[b * goal_dim..(b + 1) * goal_dim].copy_from_slice(s.goal);
                }
                &scratch.goals_batch[..chunk_b * goal_dim]
            };
            quantize_activations_u7_gsum(
                backend,
                chunk_b,
                goal_dim,
                goals_src,
                &mut scratch.act_u7,
                &mut scratch.act_scales,
                &mut scratch.act_mins,
                &mut scratch.act_neg_gsum,
            );
            gemm_w4u7_gsum(
                backend,
                chunk_b,
                &film_lin.w,
                &scratch.act_u7,
                &scratch.act_scales,
                &scratch.act_mins,
                &scratch.act_neg_gsum,
                Some(film_lin.b.as_slice()),
                &mut scratch.film_batch[..chunk_b * film_dim],
            );
            true
        } else {
            false
        };

        let h_buf = &mut scratch.h[tok_base * d..(tok_base + chunk_m) * d];

        let enc_k_pad32 = self.enc_proj.k_pad32();
        let enc_groups = self.enc_proj.n_groups();
        for (b, s) in chunk.iter().enumerate() {
            let off = scratch.chunk_offsets[b];
            let n_b = scratch.chunk_offsets[b + 1] - off;
            quantize_activations_u7_gsum(
                backend,
                n_b,
                entity_dim,
                s.entities_flat,
                &mut scratch.act_u7[off * enc_k_pad32..(off + n_b) * enc_k_pad32],
                &mut scratch.act_scales[off..off + n_b],
                &mut scratch.act_mins[off..off + n_b],
                &mut scratch.act_neg_gsum[off * enc_groups..(off + n_b) * enc_groups],
            );
        }
        gemm_w4u7_gsum(
            backend,
            chunk_m,
            &self.enc_proj,
            &scratch.act_u7,
            &scratch.act_scales,
            &scratch.act_mins,
            &scratch.act_neg_gsum,
            None,
            h_buf,
        );

        let qkv_stride = 3 * d;
        let lut1_total = base.baked_pair_lut_single_len();

        let last_layer = self.layers.len() - 1;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let prune_to_tok0 = !apply_final_norm && l_idx == last_layer;

            let n1_g = layer.norm1.as_slice();
            let d_pad32 = layer.qkv.k_pad32();
            let d_groups = layer.qkv.n_groups();
            let row_buf = &mut scratch.norm_row[..d];
            if has_film {
                for b in 0..chunk_b {
                    let off = scratch.chunk_offsets[b];
                    let end_off = scratch.chunk_offsets[b + 1];
                    let n_b = end_off - off;
                    let f_off = b * film_dim + film_base;
                    let fg = &scratch.film_batch[f_off..f_off + d];
                    let fb = &scratch.film_batch[f_off + d..f_off + 2 * d];
                    rms_norm_film_batch_u7_gsum(
                        tier,
                        backend,
                        n_b,
                        d,
                        d_pad32,
                        &h_buf[off * d..end_off * d],
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut scratch.act_u7[off * d_pad32..end_off * d_pad32],
                        &mut scratch.act_scales[off..end_off],
                        &mut scratch.act_mins[off..end_off],
                        &mut scratch.act_neg_gsum[off * d_groups..end_off * d_groups],
                    );
                }
            } else {
                rms_norm_batch_u7_gsum(
                    tier,
                    backend,
                    chunk_m,
                    d,
                    d_pad32,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut scratch.act_u7[..chunk_m * d_pad32],
                    &mut scratch.act_scales[..chunk_m],
                    &mut scratch.act_mins[..chunk_m],
                    &mut scratch.act_neg_gsum[..chunk_m * d_groups],
                );
            }

            if prune_to_tok0 {
                let d_ob = d / 16;
                gemm_w4u7_ob_range_gsum(
                    backend,
                    chunk_m,
                    &layer.qkv,
                    d_ob,
                    3 * d_ob,
                    qkv_stride,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    &scratch.act_neg_gsum,
                    None,
                    &mut scratch.qkv[..chunk_m * qkv_stride],
                );
                if chunk_b == 1 {
                    gemm_w4u7_ob_range_gsum(
                        backend,
                        1,
                        &layer.qkv,
                        0,
                        d_ob,
                        qkv_stride,
                        &scratch.act_u7,
                        &scratch.act_scales,
                        &scratch.act_mins,
                        &scratch.act_neg_gsum,
                        None,
                        &mut scratch.qkv[..d],
                    );
                } else {
                    for b in 1..chunk_b {
                        let off = scratch.chunk_offsets[b];
                        scratch
                            .act_u7
                            .copy_within(off * d_pad32..(off + 1) * d_pad32, b * d_pad32);
                        scratch.act_scales[b] = scratch.act_scales[off];
                        scratch.act_mins[b] = scratch.act_mins[off];
                        scratch.act_neg_gsum.copy_within(
                            off * d_groups..(off + 1) * d_groups,
                            b * d_groups,
                        );
                    }
                    gemm_w4u7_ob_range_gsum(
                        backend,
                        chunk_b,
                        &layer.qkv,
                        0,
                        d_ob,
                        d,
                        &scratch.act_u7,
                        &scratch.act_scales,
                        &scratch.act_mins,
                        &scratch.act_neg_gsum,
                        None,
                        &mut scratch.buf_d0[..chunk_b * d],
                    );
                    for b in 0..chunk_b {
                        let off = scratch.chunk_offsets[b];
                        scratch.qkv[off * qkv_stride..off * qkv_stride + d]
                            .copy_from_slice(&scratch.buf_d0[b * d..(b + 1) * d]);
                    }
                }
            } else {
                gemm_w4u7_gsum(
                    backend,
                    chunk_m,
                    &layer.qkv,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    &scratch.act_neg_gsum,
                    None,
                    &mut scratch.qkv[..chunk_m * qkv_stride],
                );
            }

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &baked_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut2_slice = layer.smolgen.as_ref().map(|_| {
                &baked_lut[lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len]
            });

            for (b, s) in chunk.iter().enumerate() {
                let off = scratch.chunk_offsets[b];
                let n_b = scratch.chunk_offsets[b + 1] - off;
                let n_pad16 = n_b.div_ceil(16) * 16;

                let lut_layer2 = if let (Some(sg), Some(l2)) = (layer.smolgen.as_ref(), lut2_slice)
                {
                    let h0 = &h_buf[off * d..(off + 1) * d];
                    let wt = sg.w_t.as_slice();
                    let sb = sg.b.as_slice();
                    for head in 0..n_heads {
                        let (d0, d1) = simd::dot2_f32(
                            tier,
                            h0,
                            &wt[head * d..(head + 1) * d],
                            &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                        );
                        let alpha = d0 + sb[head];
                        let beta = d1 + sb[n_heads + head];
                        scratch.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                        scratch.smolgen_g2[head] = 0.5 * beta.tanh();
                    }
                    Some((
                        l2,
                        &scratch.smolgen_g1[..n_heads],
                        &scratch.smolgen_g2[..n_heads],
                    ))
                } else {
                    None
                };

                for j in 0..n_b {
                    scratch.attn_mask_bias[j] = (1.0 - s.entity_mask[j]) * (-1e9f32);
                }
                scratch.attn_mask_bias[n_b..n_pad16].fill(-1e9f32);

                if prune_to_tok0 {
                    simd::self_attend_v4_query0(
                        tier,
                        n_b,
                        n_heads,
                        head_dim,
                        &scratch.qkv[off * qkv_stride..(off + n_b) * qkv_stride],
                        &s.pair_codes[..n_b],
                        lut_layer1,
                        lut_layer2,
                        lut_entries,
                        &scratch.attn_mask_bias[..n_pad16],
                        &mut scratch.attn_probs,
                        &mut scratch.buf_d0[b * d..(b + 1) * d],
                    );
                    scratch.val_h0_batch[b * d..(b + 1) * d]
                        .copy_from_slice(&h_buf[off * d..(off + 1) * d]);
                } else {
                    simd::self_attend_v4(
                        tier,
                        n_b,
                        n_heads,
                        head_dim,
                        &scratch.qkv[off * qkv_stride..(off + n_b) * qkv_stride],
                        s.pair_codes,
                        lut_layer1,
                        lut_layer2,
                        lut_entries,
                        &scratch.attn_mask_bias[..n_pad16],
                        &mut scratch.attn_kt,
                        &mut scratch.attn_vh,
                        &mut scratch.attn_probs,
                        &mut scratch.buf_d0[off * d..(off + n_b) * d],
                    );
                }
            }

            if prune_to_tok0 {
                let h0_out = &mut scratch.val_h0_batch[..chunk_b * d];
                quantize_activations_u7_gsum(
                    backend,
                    chunk_b,
                    d,
                    &scratch.buf_d0[..chunk_b * d],
                    &mut scratch.act_u7,
                    &mut scratch.act_scales,
                    &mut scratch.act_mins,
                    &mut scratch.act_neg_gsum,
                );
                gemm_w4u7_add_residual_gsum(
                    backend,
                    chunk_b,
                    &layer.o_proj,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    &scratch.act_neg_gsum,
                    None,
                    h0_out,
                );

                let n2_g = layer.norm2.as_slice();
                if has_film {
                    for b in 0..chunk_b {
                        let f_off = b * film_dim + film_base;
                        let fg = &scratch.film_batch[f_off + 2 * d..f_off + 3 * d];
                        let fb = &scratch.film_batch[f_off + 3 * d..f_off + 4 * d];
                        rms_norm_film_batch_fp32_and_u7_gsum(
                            tier,
                            backend,
                            1,
                            d,
                            d_pad32,
                            &h0_out[b * d..(b + 1) * d],
                            n2_g,
                            fg,
                            fb,
                            RMS_NORM_EPS,
                            &mut scratch.buf_d0[b * d..(b + 1) * d],
                            &mut scratch.act_u7[b * d_pad32..(b + 1) * d_pad32],
                            &mut scratch.act_scales[b..b + 1],
                            &mut scratch.act_mins[b..b + 1],
                            &mut scratch.act_neg_gsum[b * d_groups..(b + 1) * d_groups],
                        );
                    }
                } else {
                    rms_norm_batch_fp32_and_u7_gsum(
                        tier,
                        backend,
                        chunk_b,
                        d,
                        d_pad32,
                        h0_out,
                        n2_g,
                        RMS_NORM_EPS,
                        &mut scratch.buf_d0[..chunk_b * d],
                        &mut scratch.act_u7[..chunk_b * d_pad32],
                        &mut scratch.act_scales[..chunk_b],
                        &mut scratch.act_mins[..chunk_b],
                        &mut scratch.act_neg_gsum[..chunk_b * d_groups],
                    );
                }

                layer.ffn.forward_add_residual_prequant(
                    &scratch.buf_d0[..chunk_b * d],
                    &scratch.act_u7[..chunk_b * d_pad32],
                    &scratch.act_scales[..chunk_b],
                    &scratch.act_mins[..chunk_b],
                    &scratch.act_neg_gsum[..chunk_b * d_groups],
                    Some(&scratch.chunk_tok0_mask[..chunk_b]),
                    h0_out,
                    None,
                    &mut scratch.moe,
                );
            } else {
                quantize_activations_u7_gsum(
                    backend,
                    chunk_m,
                    d,
                    &scratch.buf_d0[..chunk_m * d],
                    &mut scratch.act_u7,
                    &mut scratch.act_scales,
                    &mut scratch.act_mins,
                    &mut scratch.act_neg_gsum,
                );
                gemm_w4u7_add_residual_gsum(
                    backend,
                    chunk_m,
                    &layer.o_proj,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    &scratch.act_neg_gsum,
                    None,
                    h_buf,
                );

                let n2_g = layer.norm2.as_slice();
                if has_film {
                    for b in 0..chunk_b {
                        let off = scratch.chunk_offsets[b];
                        let end_off = scratch.chunk_offsets[b + 1];
                        let n_b = end_off - off;
                        let f_off = b * film_dim + film_base;
                        let fg = &scratch.film_batch[f_off + 2 * d..f_off + 3 * d];
                        let fb = &scratch.film_batch[f_off + 3 * d..f_off + 4 * d];
                        rms_norm_film_batch_fp32_and_u7_gsum(
                            tier,
                            backend,
                            n_b,
                            d,
                            d_pad32,
                            &h_buf[off * d..end_off * d],
                            n2_g,
                            fg,
                            fb,
                            RMS_NORM_EPS,
                            &mut scratch.buf_d0[off * d..end_off * d],
                            &mut scratch.act_u7[off * d_pad32..end_off * d_pad32],
                            &mut scratch.act_scales[off..end_off],
                            &mut scratch.act_mins[off..end_off],
                            &mut scratch.act_neg_gsum[off * d_groups..end_off * d_groups],
                        );
                    }
                } else {
                    rms_norm_batch_fp32_and_u7_gsum(
                        tier,
                        backend,
                        chunk_m,
                        d,
                        d_pad32,
                        h_buf,
                        n2_g,
                        RMS_NORM_EPS,
                        &mut scratch.buf_d0[..chunk_m * d],
                        &mut scratch.act_u7[..chunk_m * d_pad32],
                        &mut scratch.act_scales[..chunk_m],
                        &mut scratch.act_mins[..chunk_m],
                        &mut scratch.act_neg_gsum[..chunk_m * d_groups],
                    );
                }

                layer.ffn.forward_add_residual_prequant(
                    &scratch.buf_d0[..chunk_m * d],
                    &scratch.act_u7[..chunk_m * d_pad32],
                    &scratch.act_scales[..chunk_m],
                    &scratch.act_mins[..chunk_m],
                    &scratch.act_neg_gsum[..chunk_m * d_groups],
                    Some(&scratch.chunk_mask[..chunk_m]),
                    h_buf,
                    None,
                    &mut scratch.moe,
                );
            }
        }

        if apply_final_norm {
            simd::rms_norm_batch_inplace(
                tier,
                chunk_m,
                d,
                h_buf,
                self.final_norm.as_slice(),
                RMS_NORM_EPS,
            );
        }
    }
}

/// Parsed `.cbin` v6 full-model Sparse MoE checkpoint header (`CBIN_V6_MOE_NET_MAGIC = b"CORTEXM6"`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbinV6MoeNetHeader {
    pub version: u32,
    pub routing_version: u32,
    pub flags: u32,
    pub config: V4MoeConfig,
    pub trunk_param_count: u64,
    pub payload_bytes: u64,
}

impl CbinV6MoeNetHeader {
    /// Returns `true` if this `CORTEXM6` checkpoint stores native `W4Group32` quantized weights.
    #[inline]
    pub const fn is_w4_group32(&self) -> bool {
        (self.flags & CBIN_V6_MOE_NET_FLAG_W4G32) != 0
    }
}

/// Exact on-disk byte length of one `W4Group32` matrix (`f16` per-32-group scales + 4-bit nibbles).
fn w4_matrix_wire_bytes(d_in: usize, d_out: usize) -> Option<u64> {
    let n_groups = d_in.div_ceil(32) as u64;
    let packed_col_bytes = d_in.div_ceil(2) as u64;
    let per_col = n_groups.checked_mul(2)?.checked_add(packed_col_bytes)?;
    (d_out as u64).checked_mul(per_col)
}

/// Writes a [`PackedW4Group32Matrix`] in `.cbin` v5/v6 `W4Group32` wire format (exact `f16` scales
/// and `q + 7 in 0..=14` nibbles) so `PackedW4Group32Matrix::read_cbin_v5_w4_group32` reloads it
/// bit-identically with zero double quantization.
fn write_w4_group32_matrix<W: Write>(w: &mut W, mat: &PackedW4Group32Matrix) -> io::Result<()> {
    let d_in = mat.d_in();
    let d_out = mat.d_out();
    let n_groups = mat.n_groups();
    let packed_col_bytes = d_in.div_ceil(2);
    let src_nib = mat.nibbles.as_slice();
    let src_sc = mat.group_scales_f16.as_slice();

    let mut raw_scales = vec![0u8; d_out * n_groups * 2];
    let mut raw_packed = vec![0u8; d_out * packed_col_bytes];

    for o in 0..d_out {
        let ob = o / 16;
        let lane = o % 16;
        let s_off = o * n_groups * 2;
        let p_row = &mut raw_packed[o * packed_col_bytes..(o + 1) * packed_col_bytes];

        for g in 0..n_groups {
            let ob_g = ob * n_groups + g;
            let sh = src_sc[ob_g * 16 + lane];
            raw_scales[s_off + g * 2..s_off + g * 2 + 2].copy_from_slice(&sh.to_le_bytes());

            let k0 = g * 32;
            let base = ob_g * 256;
            for p in 0..4 {
                let p_base = base + p * 64 + lane * 4;
                for kb in 0..4 {
                    let byte = src_nib[p_base + kb];
                    let k_lo = k0 + p * 8 + kb;
                    let k_hi = k_lo + 4;
                    if k_lo < d_in {
                        let n_lo = byte & 0x0F;
                        debug_assert!((1..=15).contains(&n_lo));
                        let w_lo = n_lo - 1;
                        if (k_lo & 1) == 0 {
                            p_row[k_lo / 2] |= w_lo;
                        } else {
                            p_row[k_lo / 2] |= w_lo << 4;
                        }
                    }
                    if k_hi < d_in {
                        let n_hi = byte >> 4;
                        debug_assert!((1..=15).contains(&n_hi));
                        let w_hi = n_hi - 1;
                        if (k_hi & 1) == 0 {
                            p_row[k_hi / 2] |= w_hi;
                        } else {
                            p_row[k_hi / 2] |= w_hi << 4;
                        }
                    }
                }
            }
        }
    }

    w.write_all(&raw_scales)?;
    w.write_all(&raw_packed)
}

fn cbin_v6_w4_moe_net_fp32_remainder_len(cfg: &V4MoeConfig) -> Option<usize> {
    let base = &cfg.base;
    let d = base.d_model;
    let d_pol = base.d_pol;
    let val_out = base.val_out_dim();
    let lh_pb = base
        .n_layers
        .checked_mul(base.n_heads)?
        .checked_mul(base.pair_buckets)?;

    let mut n = lh_pb; // pair_table
    if base.has_smolgen {
        n = n.checked_add(lh_pb)?; // pair_table_dyn
    }
    if base.goal_dim > 0 {
        n = n.checked_add(base.film_out_dim())?; // film_b
    }
    let smolgen_per_layer = if base.has_smolgen {
        d.checked_mul(2 * base.n_heads)?
            .checked_add(2 * base.n_heads)?
    } else {
        0
    };
    let per_layer_fp32 = d.checked_mul(2)?.checked_add(smolgen_per_layer)?;
    n = n.checked_add(base.n_layers.checked_mul(per_layer_fp32)?)?;
    n = n.checked_add(d)?; // final_norm
    n = n.checked_add(d)?; // val_fc1_b
    n = n.checked_add(d.checked_mul(val_out)?)?.checked_add(val_out)?; // val_fc2_w + val_fc2_b
    n = n.checked_add(d_pol)?; // act_b
    n = n.checked_add(d_pol)?; // pol_o_b
    n = n.checked_add(d_pol)?; // pol_fc1_b
    n = n.checked_add(d_pol.checked_mul(2)?)?.checked_add(2)?; // pol_fc2_w + pol_fc2_b
    Some(n)
}

fn cbin_v6_w4_moe_net_payload_bytes(cfg: &V4MoeConfig) -> Option<u64> {
    let base = &cfg.base;
    let d = base.d_model;
    let d_pol = base.d_pol;
    let k = cfg.num_routed_experts;

    let mut total = (cbin_v6_w4_moe_net_fp32_remainder_len(cfg)? as u64).checked_mul(4)?;
    total = total.checked_add(w4_matrix_wire_bytes(base.entity_dim, d)?)?; // enc_proj
    if base.goal_dim > 0 {
        total = total.checked_add(w4_matrix_wire_bytes(base.goal_dim, base.film_out_dim())?)?;
    }
    total = total.checked_add(w4_matrix_wire_bytes(d, d)?)?; // val_fc1
    total = total.checked_add(w4_matrix_wire_bytes(base.action_dim, d_pol)?)?; // act_proj
    total = total.checked_add(w4_matrix_wire_bytes(d, 4 * d_pol)?)?; // pol_kvat
    total = total.checked_add(w4_matrix_wire_bytes(d_pol, d_pol)?)?; // pol_o
    total = total.checked_add(w4_matrix_wire_bytes(d_pol, d_pol)?)?; // pol_fc1

    // Per-layer: u32 layer_idx + qkv + o_proj + router FP32 (W, b, routing_bias) + shared + K routed
    let router_fp32_bytes = (d.checked_mul(k)?.checked_add(k)?.checked_add(k)? as u64).checked_mul(4)?;
    let shared_w4 = w4_matrix_wire_bytes(d, 2 * cfg.shared_d_ff)?
        .checked_add(w4_matrix_wire_bytes(cfg.shared_d_ff, d)?)?;
    let one_routed_w4 = w4_matrix_wire_bytes(d, 2 * cfg.expert_d_ff)?
        .checked_add(w4_matrix_wire_bytes(cfg.expert_d_ff, d)?)?;
    let routed_w4 = one_routed_w4.checked_mul(k as u64)?;
    let per_layer = 4u64
        .checked_add(w4_matrix_wire_bytes(d, 3 * d)?)?
        .checked_add(w4_matrix_wire_bytes(d, d)?)?
        .checked_add(router_fp32_bytes)?
        .checked_add(shared_w4)?
        .checked_add(routed_w4)?;
    total.checked_add(per_layer.checked_mul(base.n_layers as u64)?)
}

fn cbin_v6_moe_net_payload_bytes(cfg: &V4MoeConfig, trunk_params: usize) -> Option<u64> {
    let base = &cfg.base;
    let ffn_bytes = cbin_v6_moe_payload_bytes(
        base.d_model,
        cfg.num_routed_experts,
        cfg.shared_d_ff,
        cfg.expert_d_ff,
    )?;
    let layer_bytes = ffn_bytes.checked_add(4)?;
    let all_layers_bytes = layer_bytes.checked_mul(base.n_layers as u64)?;
    let trunk_bytes = (trunk_params as u64).checked_mul(4)?;
    trunk_bytes.checked_add(all_layers_bytes)
}

fn read_v6_moe_net_header_from<R: Read>(r: &mut R) -> io::Result<CbinV6MoeNetHeader> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if magic != CBIN_V6_MOE_NET_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid .cbin v6 full-model MoE magic header (expected CORTEXM6)",
        ));
    }
    let read_u32 = |r: &mut R| -> io::Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    let read_u64 = |r: &mut R| -> io::Result<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    };
    let read_f32 = |r: &mut R| -> io::Result<f32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(f32::from_le_bytes(b))
    };

    let version = read_u32(r)?;
    if version != CBIN_V6_MOE_NET_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported .cbin v6 full-model MoE version {version}"),
        ));
    }
    let routing_version = read_u32(r)?;
    if routing_version != CBIN_V6_MOE_ROUTING_DSV3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported .cbin v6 full-model MoE routing_version {routing_version}"),
        ));
    }
    let flags = read_u32(r)?;
    let allowed_flags = CBIN_V6_MOE_NET_FLAG_SMOLGEN | CBIN_V6_MOE_NET_FLAG_W4G32;
    if (flags & !allowed_flags) != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported .cbin v6 full-model MoE flags {flags:#x}"),
        ));
    }

    let base = V4Config {
        entity_dim: read_u32(r)? as usize,
        action_dim: read_u32(r)? as usize,
        goal_dim: read_u32(r)? as usize,
        d_model: read_u32(r)? as usize,
        n_heads: read_u32(r)? as usize,
        n_layers: read_u32(r)? as usize,
        d_ff: read_u32(r)? as usize,
        d_pol: read_u32(r)? as usize,
        n_pol_heads: read_u32(r)? as usize,
        pair_buckets: read_u32(r)? as usize,
        hl_bins: read_u32(r)? as usize,
        aux_probs: read_u32(r)? as usize,
        aux_scalars: read_u32(r)? as usize,
        schema_hash: read_u64(r)?,
        has_smolgen: (flags & CBIN_V6_MOE_NET_FLAG_SMOLGEN) != 0,
    };
    let config = V4MoeConfig {
        base,
        num_routed_experts: read_u32(r)? as usize,
        top_k: read_u32(r)? as usize,
        shared_d_ff: read_u32(r)? as usize,
        expert_d_ff: read_u32(r)? as usize,
        bias_update_rate: read_f32(r)?,
    };
    config
        .validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let trunk_param_count = read_u64(r)?;
    let payload_bytes = read_u64(r)?;
    let expected_trunk = V4MoeTrunkLayout::compute(&config.base).total_trunk_params as u64;
    if trunk_param_count != expected_trunk {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "v6 full-model MoE trunk_param_count mismatch: header={trunk_param_count}, expected={expected_trunk}"
            ),
        ));
    }
    let is_w4 = (flags & CBIN_V6_MOE_NET_FLAG_W4G32) != 0;
    let expected_payload = if is_w4 {
        cbin_v6_w4_moe_net_payload_bytes(&config)
    } else {
        cbin_v6_moe_net_payload_bytes(&config, expected_trunk as usize)
    }
    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "v6 payload size overflow"))?;
    if payload_bytes != expected_payload {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "v6 full-model MoE payload_bytes mismatch: header={payload_bytes}, expected={expected_payload}"
            ),
        ));
    }

    Ok(CbinV6MoeNetHeader {
        version,
        routing_version,
        flags,
        config,
        trunk_param_count,
        payload_bytes,
    })
}

/// Inspects a full-model `.cbin` v6 MoE (`CORTEXM6`, FP32 or native W4Group32) header without reading weights.
pub fn read_cbin_v6_moe_net_header(path: impl AsRef<Path>) -> io::Result<CbinV6MoeNetHeader> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    read_v6_moe_net_header_from(&mut r)
}

fn write_v6_moe_net_header<W: Write>(
    w: &mut W,
    cfg: &V4MoeConfig,
    flags: u32,
    trunk_params: usize,
    payload_bytes: u64,
) -> io::Result<()> {
    let base = &cfg.base;
    w.write_all(&CBIN_V6_MOE_NET_MAGIC)?;
    w.write_all(&CBIN_V6_MOE_NET_VERSION.to_le_bytes())?;
    w.write_all(&CBIN_V6_MOE_ROUTING_DSV3.to_le_bytes())?;
    w.write_all(&flags.to_le_bytes())?;
    w.write_all(&(base.entity_dim as u32).to_le_bytes())?;
    w.write_all(&(base.action_dim as u32).to_le_bytes())?;
    w.write_all(&(base.goal_dim as u32).to_le_bytes())?;
    w.write_all(&(base.d_model as u32).to_le_bytes())?;
    w.write_all(&(base.n_heads as u32).to_le_bytes())?;
    w.write_all(&(base.n_layers as u32).to_le_bytes())?;
    w.write_all(&(base.d_ff as u32).to_le_bytes())?;
    w.write_all(&(base.d_pol as u32).to_le_bytes())?;
    w.write_all(&(base.n_pol_heads as u32).to_le_bytes())?;
    w.write_all(&(base.pair_buckets as u32).to_le_bytes())?;
    w.write_all(&(base.hl_bins as u32).to_le_bytes())?;
    w.write_all(&(base.aux_probs as u32).to_le_bytes())?;
    w.write_all(&(base.aux_scalars as u32).to_le_bytes())?;
    w.write_all(&base.schema_hash.to_le_bytes())?;
    w.write_all(&(cfg.num_routed_experts as u32).to_le_bytes())?;
    w.write_all(&(cfg.top_k as u32).to_le_bytes())?;
    w.write_all(&(cfg.shared_d_ff as u32).to_le_bytes())?;
    w.write_all(&(cfg.expert_d_ff as u32).to_le_bytes())?;
    w.write_all(&cfg.bias_update_rate.to_le_bytes())?;
    w.write_all(&(trunk_params as u64).to_le_bytes())?;
    w.write_all(&payload_bytes.to_le_bytes())
}

/// Saves a full-trunk [`CpuV4MoeNet`] to a self-validating `.cbin` v6 (`CORTEXM6`) checkpoint
/// with byte-identical roundtrip and schema hash validation.
pub fn save_cbin_v6_moe_net(path: impl AsRef<Path>, net: &CpuV4MoeNet) -> io::Result<()> {
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let cfg = &net.config;
    let trunk_params = net.trunk_weights.len();
    let payload_bytes = cbin_v6_moe_net_payload_bytes(cfg, trunk_params)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "v6 payload size overflow"))?;
    let flags = if cfg.base.has_smolgen {
        CBIN_V6_MOE_NET_FLAG_SMOLGEN
    } else {
        0
    };

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    write_v6_moe_net_header(&mut w, cfg, flags, trunk_params, payload_bytes)?;

    for &v in &net.trunk_weights {
        w.write_all(&v.to_le_bytes())?;
    }
    for (l, layer) in net.layers.iter().enumerate() {
        w.write_all(&(l as u32).to_le_bytes())?;
        layer.ffn.write_payload_to(&mut w)?;
    }
    w.flush()
}

/// Loads and validates an FP32 full-trunk `.cbin` v6 (`CORTEXM6`) checkpoint into [`CpuV4MoeNet`].
pub fn load_cbin_v6_moe_net(
    path: impl AsRef<Path>,
    expected_schema_hash: Option<u64>,
) -> io::Result<CpuV4MoeNet> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let hdr = read_v6_moe_net_header_from(&mut r)?;

    if hdr.is_w4_group32() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "checkpoint is native W4Group32 (CBIN_V6_MOE_NET_FLAG_W4G32); use load_cbin_v6_w4_moe_net",
        ));
    }

    if let Some(exp) = expected_schema_hash
        && hdr.config.base.schema_hash != exp
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "v6 full-model MoE schema_hash mismatch: checkpoint={:#018x}, expected={exp:#018x}",
                hdr.config.base.schema_hash
            ),
        ));
    }

    let trunk_len = hdr.trunk_param_count as usize;
    let trunk_weights = read_finite_f32_vec(&mut r, trunk_len, "v6 FP32 MoE trunk weights")?;

    let cfg = hdr.config;
    let mut layer_ffns = Vec::with_capacity(cfg.base.n_layers);
    for l in 0..cfg.base.n_layers {
        let mut idx_b = [0u8; 4];
        r.read_exact(&mut idx_b)?;
        let idx = u32::from_le_bytes(idx_b) as usize;
        if idx != l {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("v6 full-model MoE layer index mismatch: got {idx}, expected {l}"),
            ));
        }
        layer_ffns.push(CpuV4MoeFfn::read_payload_from(
            &mut r,
            cfg.base.d_model,
            cfg.num_routed_experts,
            cfg.top_k,
            cfg.shared_d_ff,
            cfg.expert_d_ff,
            cfg.bias_update_rate,
        )?);
    }

    let mut extra = [0u8; 1];
    if r.read(&mut extra)? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected trailing bytes after .cbin v6 full-model MoE payload",
        ));
    }

    CpuV4MoeNet::from_parts(cfg, trunk_weights, layer_ffns)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Loads an FP32 full-trunk `.cbin` v6 (`CORTEXM6`) checkpoint and quantizes directly into
/// single-representation `W8/u7` [`CpuV4VnniMoeNet`].
pub fn load_cbin_v6_vnni_moe_net(
    path: impl AsRef<Path>,
    expected_schema_hash: Option<u64>,
) -> io::Result<CpuV4VnniMoeNet> {
    let fp32 = load_cbin_v6_moe_net(path, expected_schema_hash)?;
    CpuV4VnniMoeNet::try_from_fp32(&fp32)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Saves a native `W4Group32` full-trunk [`CpuV4W4MoeNet`] to a self-validating `.cbin` v6
/// (`CORTEXM6` with `CBIN_V6_MOE_NET_FLAG_W4G32`) checkpoint (~6.8× smaller than FP32) with
/// byte-identical roundtrip and schema hash validation.
pub fn save_cbin_v6_w4_moe_net(path: impl AsRef<Path>, net: &CpuV4W4MoeNet) -> io::Result<()> {
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let cfg = &net.config;
    let base = &cfg.base;
    let d = base.d_model;
    let d_pol = base.d_pol;
    let val_out = base.val_out_dim();
    let trunk_params = V4MoeTrunkLayout::compute(base).total_trunk_params;
    let payload_bytes = cbin_v6_w4_moe_net_payload_bytes(cfg)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "v6 W4 payload size overflow"))?;
    let flags = CBIN_V6_MOE_NET_FLAG_W4G32
        | if base.has_smolgen {
            CBIN_V6_MOE_NET_FLAG_SMOLGEN
        } else {
            0
        };

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    write_v6_moe_net_header(&mut w, cfg, flags, trunk_params, payload_bytes)?;

    let write_f32s = |w: &mut BufWriter<File>, sl: &[f32]| -> io::Result<()> {
        for &v in sl {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    };

    // 1. Exact FP32 remainder block
    write_f32s(&mut w, &net.pair_table)?;
    if let Some(ref ptd) = net.pair_table_dyn {
        write_f32s(&mut w, ptd)?;
    }
    if let Some(ref fl) = net.film_proj {
        write_f32s(&mut w, &fl.b.as_slice()[..base.film_out_dim()])?;
    }
    for layer in &net.layers {
        write_f32s(&mut w, &layer.norm1.as_slice()[..d])?;
        write_f32s(&mut w, &layer.norm2.as_slice()[..d])?;
        if let Some(ref sg) = layer.smolgen {
            let sg_out = 2 * base.n_heads;
            let wt = sg.w_t.as_slice();
            for k in 0..d {
                for o in 0..sg_out {
                    w.write_all(&wt[o * d + k].to_le_bytes())?;
                }
            }
            write_f32s(&mut w, &sg.b.as_slice()[..sg_out])?;
        }
    }
    write_f32s(&mut w, &net.final_norm.as_slice()[..d])?;
    write_f32s(&mut w, &net.val_fc1.b.as_slice()[..d])?;

    let val_fc2_w_padded = unpack_matrix_o64(net.val_fc2_w_pad.as_slice(), d, net.val_out_pad);
    for k in 0..d {
        write_f32s(
            &mut w,
            &val_fc2_w_padded[k * net.val_out_pad..k * net.val_out_pad + val_out],
        )?;
    }
    write_f32s(&mut w, &net.val_fc2_b_pad.as_slice()[..val_out])?;

    write_f32s(&mut w, &net.act_proj.b.as_slice()[..d_pol])?;
    write_f32s(&mut w, &net.pol_o.b.as_slice()[..d_pol])?;
    write_f32s(&mut w, &net.pol_fc1.b.as_slice()[..d_pol])?;
    let w0 = net.pol_fc2_w0.as_slice();
    let w1 = net.pol_fc2_w1.as_slice();
    for k in 0..d_pol {
        w.write_all(&w0[k].to_le_bytes())?;
        w.write_all(&w1[k].to_le_bytes())?;
    }
    write_f32s(&mut w, &net.pol_fc2_b)?;

    // 2. Trunk & head W4Group32 matrices
    write_w4_group32_matrix(&mut w, &net.enc_proj)?;
    if let Some(ref fl) = net.film_proj {
        write_w4_group32_matrix(&mut w, &fl.w)?;
    }
    write_w4_group32_matrix(&mut w, &net.val_fc1.w)?;
    write_w4_group32_matrix(&mut w, &net.act_proj.w)?;
    write_w4_group32_matrix(&mut w, &net.pol_kvat)?;
    write_w4_group32_matrix(&mut w, &net.pol_o.w)?;
    write_w4_group32_matrix(&mut w, &net.pol_fc1.w)?;

    // 3. Per-layer W4 attention + W4 MoE FFN
    for (l, layer) in net.layers.iter().enumerate() {
        w.write_all(&(l as u32).to_le_bytes())?;
        write_w4_group32_matrix(&mut w, &layer.qkv)?;
        write_w4_group32_matrix(&mut w, &layer.o_proj)?;
        layer.ffn.write_w4_payload_to(&mut w)?;
    }

    w.flush()
}

/// Loads and validates a native `W4Group32` full-trunk `.cbin` v6 (`CORTEXM6` with
/// `CBIN_V6_MOE_NET_FLAG_W4G32`) checkpoint directly into [`CpuV4W4MoeNet`] with zero double
/// quantization, schema hash validation, and strict trailing-byte rejection.
pub fn load_cbin_v6_w4_moe_net(
    path: impl AsRef<Path>,
    expected_schema_hash: Option<u64>,
) -> io::Result<CpuV4W4MoeNet> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let hdr = read_v6_moe_net_header_from(&mut r)?;

    if !hdr.is_w4_group32() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "checkpoint is FP32 (missing CBIN_V6_MOE_NET_FLAG_W4G32); use load_cbin_v6_moe_net or CpuV4W4MoeNet::load_cbin_v6",
        ));
    }

    if let Some(exp) = expected_schema_hash
        && hdr.config.base.schema_hash != exp
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "v6 W4 MoE schema_hash mismatch: checkpoint={:#018x}, expected={exp:#018x}",
                hdr.config.base.schema_hash
            ),
        ));
    }

    let cfg = hdr.config;
    let base = &cfg.base;
    let d = base.d_model;
    let d_pol = base.d_pol;
    let val_out = base.val_out_dim();
    let lh_pb = base.n_layers * base.n_heads * base.pair_buckets;

    let fp32_len = cbin_v6_w4_moe_net_fp32_remainder_len(&cfg).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "v6 W4 FP32 remainder len overflow")
    })?;
    let fp32 = read_finite_f32_vec(&mut r, fp32_len, "v6 W4 MoE FP32 remainder")?;

    let mut cur = 0usize;
    let take = |cur: &mut usize, len: usize| -> &[f32] {
        let sl = &fp32[*cur..*cur + len];
        *cur += len;
        sl
    };

    let pair_table = take(&mut cur, lh_pb).to_vec();
    let pair_table_dyn = if base.has_smolgen {
        Some(take(&mut cur, lh_pb).to_vec())
    } else {
        None
    };
    let mut baked_pair_lut =
        PairBiasSpec::bake_lut(&pair_table, base.n_layers, base.n_heads, base.pair_buckets);
    if let Some(ref ptd) = pair_table_dyn {
        let lut2 = PairBiasSpec::bake_lut(ptd, base.n_layers, base.n_heads, base.pair_buckets);
        baked_pair_lut.extend_from_slice(&lut2);
    }

    let film_b = if base.goal_dim > 0 {
        Some(AlignedBuf::from_slice_padded(take(
            &mut cur,
            base.film_out_dim(),
        )))
    } else {
        None
    };

    let mut layer_fp32 = Vec::with_capacity(base.n_layers);
    for _ in 0..base.n_layers {
        let norm1 = AlignedBuf::from_slice_padded(take(&mut cur, d));
        let norm2 = AlignedBuf::from_slice_padded(take(&mut cur, d));
        let smolgen = if base.has_smolgen {
            let sg_out = 2 * base.n_heads;
            let sg_w = take(&mut cur, d * sg_out);
            let sg_b = take(&mut cur, sg_out);
            Some(PackedSmolgen::from_slices(sg_w, sg_b, d, sg_out))
        } else {
            None
        };
        layer_fp32.push((norm1, norm2, smolgen));
    }

    let final_norm = AlignedBuf::from_slice_padded(take(&mut cur, d));
    let val_fc1_b = AlignedBuf::from_slice_padded(take(&mut cur, d));

    let val_fc2_w = take(&mut cur, d * val_out);
    let val_fc2_b = take(&mut cur, val_out);
    let val_out_pad = val_out.div_ceil(16) * 16;
    let mut val_fc2_w_pad = AlignedBuf::zeros(simd::pack_o64_len(d, val_out_pad));
    let mut val_fc2_b_pad = AlignedBuf::zeros(val_out_pad);
    PackedV4Weights::pack_val_fc2_slices(
        base,
        val_fc2_w,
        val_fc2_b,
        val_out_pad,
        &mut val_fc2_w_pad,
        &mut val_fc2_b_pad,
    );

    let act_b = AlignedBuf::from_slice_padded(take(&mut cur, d_pol));
    let pol_o_b = AlignedBuf::from_slice_padded(take(&mut cur, d_pol));
    let pol_fc1_b = AlignedBuf::from_slice_padded(take(&mut cur, d_pol));

    let pol_fc2_w = take(&mut cur, d_pol * 2);
    let pol_fc2_b_sl = take(&mut cur, 2);
    let mut pol_fc2_w0 = AlignedBuf::zeros(d_pol);
    let mut pol_fc2_w1 = AlignedBuf::zeros(d_pol);
    let pol_fc2_b = PackedV4Weights::pack_pol_fc2_slices(
        base,
        pol_fc2_w,
        [pol_fc2_b_sl[0], pol_fc2_b_sl[1]],
        &mut pol_fc2_w0,
        &mut pol_fc2_w1,
    );
    debug_assert_eq!(cur, fp32_len);

    let enc_proj = PackedW4Group32Matrix::read_cbin_v5_w4_group32(&mut r, base.entity_dim, d)?;
    let film_proj = match film_b {
        Some(b) => Some(PackedW4Linear {
            w: PackedW4Group32Matrix::read_cbin_v5_w4_group32(
                &mut r,
                base.goal_dim,
                base.film_out_dim(),
            )?,
            b,
        }),
        None => None,
    };
    let val_fc1 = PackedW4Linear {
        w: PackedW4Group32Matrix::read_cbin_v5_w4_group32(&mut r, d, d)?,
        b: val_fc1_b,
    };
    let act_proj = PackedW4Linear {
        w: PackedW4Group32Matrix::read_cbin_v5_w4_group32(&mut r, base.action_dim, d_pol)?,
        b: act_b,
    };
    let pol_kvat = PackedW4Group32Matrix::read_cbin_v5_w4_group32(&mut r, d, 4 * d_pol)?;
    let pol_o = PackedW4Linear {
        w: PackedW4Group32Matrix::read_cbin_v5_w4_group32(&mut r, d_pol, d_pol)?,
        b: pol_o_b,
    };
    let pol_fc1 = PackedW4Linear {
        w: PackedW4Group32Matrix::read_cbin_v5_w4_group32(&mut r, d_pol, d_pol)?,
        b: pol_fc1_b,
    };

    let backend = active_vnni_backend();
    let fp32_tier = simd::active_tier();
    let mut layers = Vec::with_capacity(base.n_layers);
    for (l, (norm1, norm2, smolgen)) in layer_fp32.into_iter().enumerate() {
        let mut idx_b = [0u8; 4];
        r.read_exact(&mut idx_b)?;
        let idx = u32::from_le_bytes(idx_b) as usize;
        if idx != l {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("v6 W4 MoE layer index mismatch: got {idx}, expected {l}"),
            ));
        }
        let qkv = PackedW4Group32Matrix::read_cbin_v5_w4_group32(&mut r, d, 3 * d)?;
        let o_proj = PackedW4Group32Matrix::read_cbin_v5_w4_group32(&mut r, d, d)?;
        let ffn = CpuV4W4MoeFfn::read_w4_payload_from(
            &mut r,
            d,
            cfg.num_routed_experts,
            cfg.top_k,
            cfg.shared_d_ff,
            cfg.expert_d_ff,
            cfg.bias_update_rate,
        )?
        .with_backend(backend)
        .with_fp32_tier(fp32_tier);
        layers.push(PackedMoeLayerW4 {
            norm1,
            qkv,
            o_proj,
            norm2,
            smolgen,
            ffn,
        });
    }

    let mut extra = [0u8; 1];
    if r.read(&mut extra)? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected trailing bytes after .cbin v6 W4 full-model MoE payload",
        ));
    }

    Ok(CpuV4W4MoeNet {
        config: cfg,
        pair_table,
        pair_table_dyn,
        baked_pair_lut,
        enc_proj,
        film_proj,
        layers,
        final_norm,
        val_fc1,
        val_fc2_w_pad,
        val_fc2_b_pad,
        val_out_pad,
        act_proj,
        pol_kvat,
        pol_o,
        pol_fc1,
        pol_fc2_w0,
        pol_fc2_w1,
        pol_fc2_b,
        backend,
        fp32_tier,
        model_gen: next_model_gen(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn supported_tiers() -> Vec<SimdTier> {
        let mut tiers = vec![SimdTier::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                tiers.push(SimdTier::Avx2);
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("fma")
            {
                tiers.push(SimdTier::Avx512);
            }
        }
        tiers
    }

    fn supported_vnni_backends() -> Vec<VnniBackend> {
        let mut b = vec![VnniBackend::Scalar];
        if crate::has_avx2_u7() {
            b.push(VnniBackend::Avx2);
        }
        if crate::has_avx_vnni() {
            b.push(VnniBackend::AvxVnni);
        }
        if crate::has_avx512_vnni() {
            b.push(VnniBackend::Avx512Vnni);
        }
        b
    }

    #[test]
    fn moe_config_validation_and_param_mac_accounting() {
        let dense = V4Config::tactical_192x3();
        let moe = dense.with_moe(8, 2, 128, 128);
        moe.validate().expect("valid 8x128 + 128 shared MoE");

        // 2.25x expert capacity, 75% active expert width relative to dense d_ff=512.
        assert!((moe.capacity_ratio() - 2.25).abs() < 1e-6);
        assert!((moe.active_width_ratio() - 0.75).abs() < 1e-6);
        assert_eq!(moe.dense_layer_macs(), 3 * 192 * 512);
        assert_eq!(moe.layer_active_macs(), 192 * 8 + 3 * 192 * (128 + 2 * 128));
        assert_eq!(moe.total_ffn_params(), 3 * (192 * 8 + 8 + 3 * 192 * 128 + 8 * 3 * 192 * 128));
        assert_eq!(moe.active_ffn_params(), 3 * (192 * 8 + 8 + 3 * 192 * 128 + 2 * 3 * 192 * 128));

        assert!(dense.with_moe(1, 1, 128, 128).validate().is_err());
        assert!(dense.with_moe(8, 0, 128, 128).validate().is_err());
        assert!(dense.with_moe(8, 9, 128, 128).validate().is_err());
        assert!(dense.with_moe(8, 2, 120, 128).validate().is_err());
        assert!(dense.with_moe(8, 2, 128, 130).validate().is_err());
        assert!(moe.with_bias_update_rate(-1e-3).validate().is_err());
    }

    #[test]
    fn routing_tie_break_and_unbiased_combine_weights() {
        // Equal biased scores (exact IEEE-754 binary fractions) must tie-break by smaller
        // expert index, and combine weights must normalize UNBIASED scores only (never routing_bias).
        let scores = [0.25f32, 0.875, 0.5, 0.75];
        // Biased keys: [0.25+1.75=2.0, 0.875+0.0=0.875, 0.5+1.5=2.0, 0.75+1.25=2.0]
        // Exact tie at 2.0 between experts 0, 2, 3 -> must select [0, 2]!
        let routing_bias = [1.75f32, 0.0, 1.5, 1.25];
        let mut sel_idx = [0usize; 2];
        let mut sel_key = [0.0f32; 2];
        let mut out_e = [0u32; 2];
        let mut out_w = [0.0f32; 2];
        select_top_k_row(
            &scores,
            &routing_bias,
            2,
            &mut sel_idx,
            &mut sel_key,
            &mut out_e,
            &mut out_w,
        );
        assert_eq!(out_e, [0, 2]);
        let expected_w0 = 0.25 / (0.25 + 0.5);
        let expected_w1 = 0.5 / (0.25 + 0.5);
        assert!((out_w[0] - expected_w0).abs() < 1e-6);
        assert!((out_w[1] - expected_w1).abs() < 1e-6);

        // Also verify general top_k = 3 tie-break -> [0, 2, 3].
        let mut sel_idx3 = [0usize; 3];
        let mut sel_key3 = [0.0f32; 3];
        let mut out_e3 = [0u32; 3];
        let mut out_w3 = [0.0f32; 3];
        select_top_k_row(
            &scores,
            &routing_bias,
            3,
            &mut sel_idx3,
            &mut sel_key3,
            &mut out_e3,
            &mut out_w3,
        );
        assert_eq!(out_e3, [0, 2, 3]);
        let sum3 = 0.25 + 0.5 + 0.75;
        assert!((out_w3[0] - 0.25 / sum3).abs() < 1e-6);
        assert!((out_w3[1] - 0.5 / sum3).abs() < 1e-6);
        assert!((out_w3[2] - 0.75 / sum3).abs() < 1e-6);
    }

    #[test]
    fn cpu_moe_fp32_simd_tiers_and_vnni_bit_exact_parity() {
        let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
        let mut fp32 = CpuV4MoeFfn::deterministic_init(&cfg, 2501).expect("init");
        // Non-zero routing bias to exercise biased selection + unbiased combine weights.
        for (i, b) in fp32.routing_bias_mut().iter_mut().enumerate() {
            *b = (i as f32 - 3.5) * 0.08;
        }

        let t = 37usize;
        let d = cfg.base.d_model;
        let mut rng = SplitMix64::new(9025);
        let x: Vec<f32> = (0..t * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let mut mask = vec![1.0f32; t];
        mask[t - 1] = 0.0;
        mask[t - 2] = 0.0;
        mask[5] = 0.0;
        let valid_tokens = mask.iter().filter(|&&m| m > 0.0).count() as u64;

        let mut sc = CpuV4MoeScratch::for_config(&cfg, t);

        // 1. FP32 SIMD tiers vs Scalar (< 1e-4)
        let ref_scalar = fp32.clone().with_tier(SimdTier::Scalar);
        let mut out_ref = vec![0.0f32; t * d];
        let mut counts_ref = vec![0u64; 8];
        ref_scalar.forward(&x, Some(&mask), &mut out_ref, Some(&mut counts_ref), &mut sc);
        assert_eq!(counts_ref.iter().sum::<u64>(), valid_tokens * 2);

        for tier in supported_tiers() {
            let net = fp32.clone().with_tier(tier);
            let mut out = vec![0.0f32; t * d];
            let mut counts = vec![0u64; 8];
            net.forward(&x, Some(&mask), &mut out, Some(&mut counts), &mut sc);
            assert_eq!(counts, counts_ref, "routing counts differed on tier {tier:?}");
            let max_err = out
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "FP32 MoE tier {tier:?} vs Scalar max_err={max_err}"
            );
        }

        // 2. VNNI W8/u7 0 ULP bit-exact across ALL supported VnniBackends!
        let vnni_base = fp32.to_vnni().with_fp32_tier(simd::active_tier());
        let vnni_scalar = vnni_base.clone().with_backend(VnniBackend::Scalar);
        let mut v_ref = vec![0.0f32; t * d];
        let mut vc_ref = vec![0u64; 8];
        vnni_scalar.forward(&x, Some(&mask), &mut v_ref, Some(&mut vc_ref), &mut sc);
        assert_eq!(vc_ref.iter().sum::<u64>(), valid_tokens * 2);

        for backend in supported_vnni_backends() {
            let vnni = vnni_base.clone().with_backend(backend);
            let mut v_out = vec![0.0f32; t * d];
            let mut vc = vec![0u64; 8];
            vnni.forward(&x, Some(&mask), &mut v_out, Some(&mut vc), &mut sc);
            assert_eq!(vc, vc_ref, "VNNI counts mismatch for {backend:?}");
            for (idx, (&a, &b)) in v_out.iter().zip(v_ref.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "VNNI MoE bit mismatch at {idx} for {backend:?}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn cbin_v6_moe_roundtrip_bit_exact_and_validation() {
        let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
        let mut moe = CpuV4MoeFfn::deterministic_init(&cfg, 6006).expect("init");
        for (i, b) in moe.routing_bias_mut().iter_mut().enumerate() {
            *b = (i as f32 - 4.0) * 0.125;
        }

        let schema_hash = 0x25B0_6006_CAFE_1234u64;
        let path1 = std::env::temp_dir().join("cortex_core_wave25b_v6_1.cbin");
        let path2 = std::env::temp_dir().join("cortex_core_wave25b_v6_2.cbin");
        moe.save_cbin_v6(&path1, schema_hash).expect("save v6");

        let hdr = read_cbin_v6_moe_header(&path1).expect("read v6 hdr");
        assert_eq!(hdr.version, CBIN_V6_MOE_VERSION);
        assert_eq!(hdr.routing_version, CBIN_V6_MOE_ROUTING_DSV3);
        assert_eq!(hdr.d_model, 192);
        assert_eq!(hdr.num_routed_experts, 8);
        assert_eq!(hdr.top_k, 2);
        assert_eq!(hdr.shared_d_ff, 128);
        assert_eq!(hdr.expert_d_ff, 128);
        assert_eq!(hdr.schema_hash, schema_hash);

        // Schema mismatch rejected.
        assert!(CpuV4MoeFfn::load_cbin_v6(&path1, Some(schema_hash ^ 1)).is_err());

        // Byte-identical re-save + bit-exact output parity on both FP32 and VNNI.
        let loaded = CpuV4MoeFfn::load_cbin_v6(&path1, Some(schema_hash)).expect("load v6");
        loaded.save_cbin_v6(&path2, schema_hash).expect("resave v6");
        let bytes1 = std::fs::read(&path1).expect("read bytes1");
        let bytes2 = std::fs::read(&path2).expect("read bytes2");
        assert_eq!(bytes1, bytes2, ".cbin v6 roundtrip must be byte-identical");

        let t = 24usize;
        let d = cfg.base.d_model;
        let mut rng = SplitMix64::new(6600);
        let x: Vec<f32> = (0..t * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let mut sc = CpuV4MoeScratch::for_config(&cfg, t);
        let mut out_a = vec![0.0f32; t * d];
        let mut out_b = vec![0.0f32; t * d];
        moe.forward(&x, None, &mut out_a, None, &mut sc);
        loaded.forward(&x, None, &mut out_b, None, &mut sc);
        for (i, (&a, &b)) in out_a.iter().zip(out_b.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "FP32 roundtrip mismatch at {i}");
        }

        let vnni_a = moe.to_vnni();
        let vnni_b = CpuV4VnniMoeFfn::load_cbin_v6(&path1, Some(schema_hash)).expect("load vnni v6");
        vnni_a.forward(&x, None, &mut out_a, None, &mut sc);
        vnni_b.forward(&x, None, &mut out_b, None, &mut sc);
        for (i, (&a, &b)) in out_a.iter().zip(out_b.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "VNNI roundtrip mismatch at {i}");
        }

        // Corrupt trailing byte must fail validation.
        let mut corrupt = bytes1.clone();
        corrupt.push(0xAA);
        let path_bad = std::env::temp_dir().join("cortex_core_wave25b_v6_bad.cbin");
        std::fs::write(&path_bad, &corrupt).expect("write bad");
        assert!(CpuV4MoeFfn::load_cbin_v6(&path_bad, Some(schema_hash)).is_err());

        let _ = std::fs::remove_file(&path1);
        let _ = std::fs::remove_file(&path2);
        let _ = std::fs::remove_file(&path_bad);
    }

    #[test]
    fn aux_loss_free_routing_bias_balances_skewed_load() {
        let cfg = V4Config::tactical_192x3()
            .with_moe(8, 2, 128, 128)
            .with_bias_update_rate(0.002);
        let mut moe = CpuV4MoeFfn::deterministic_init(&cfg, 7777).expect("init");
        // Induce extreme initial skew toward experts 0 and 1 via router bias.
        for k in 0..8 {
            moe.router_bias.as_mut_slice()[k] = if k < 2 { 2.5 } else { -1.5 };
        }

        let t = 64usize;
        let d = cfg.base.d_model;
        let mut rng = SplitMix64::new(8888);
        let x: Vec<f32> = (0..t * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let mut sc = CpuV4MoeScratch::for_config(&cfg, t);
        let mut out = vec![0.0f32; t * d];
        let mut counts = vec![0u64; 8];

        moe.forward(&x, None, &mut out, Some(&mut counts), &mut sc);
        let initial_max = *counts.iter().max().unwrap();
        let initial_min = *counts.iter().min().unwrap();
        assert!(
            initial_max >= 50 && initial_min == 0,
            "expected skewed initial counts, got {counts:?}"
        );

        // Apply aux-loss-free bias updates (gamma=0.002) over 300 training steps.
        for _ in 0..300 {
            moe.forward(&x, None, &mut out, Some(&mut counts), &mut sc);
            moe.apply_routing_bias_update(&counts);
        }
        moe.forward(&x, None, &mut out, Some(&mut counts), &mut sc);
        let target = (t * 2 / 8) as i64; // 16 per expert
        let final_max_dev = counts
            .iter()
            .map(|&c| (c as i64 - target).abs())
            .max()
            .unwrap();
        assert!(
            final_max_dev <= 3,
            "expected near-uniform load around {target}, got {counts:?} (max_dev={final_max_dev})"
        );
    }

    #[test]
    #[ignore = "Release Zen-5 benchmark: run with RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn v4_wave25b_moe_bench -- --ignored --nocapture"]
    fn v4_wave25b_moe_bench() {
        let dense_cfg = V4Config::tactical_192x3();
        let moe_cfg = dense_cfg.with_moe(8, 2, 128, 128);
        let d = dense_cfg.d_model;
        let d_ff_dense = dense_cfg.d_ff; // 512

        // Build Dense d=192, d_ff=512 FP32 + VNNI FFN weights
        let mut rng = SplitMix64::new(25_25_25);
        let fill = |rng: &mut SplitMix64, d_in: usize, d_out: usize| -> Vec<f32> {
            let s = (2.0 / (d_in + d_out) as f32).sqrt();
            (0..d_in * d_out).map(|_| (rng.next_f32() * 2.0 - 1.0) * s).collect()
        };
        let dense_gu_raw = fill(&mut rng, d, 2 * d_ff_dense);
        let dense_dn_raw = fill(&mut rng, d_ff_dense, d);
        let dense_gu_fp32 = simd::pack_matrix_o64(&dense_gu_raw, d, 2 * d_ff_dense);
        let dense_dn_fp32 = simd::pack_matrix_o64(&dense_dn_raw, d_ff_dense, d);
        let dense_gu_vnni = PackedI8Matrix::from_f32(&dense_gu_raw, d, 2 * d_ff_dense);
        let dense_dn_vnni = PackedI8Matrix::from_f32(&dense_dn_raw, d_ff_dense, d);
        let zero_b = AlignedBuf::zeros(2 * d_ff_dense);

        let mut moe_fp32 = CpuV4MoeFfn::deterministic_init(&moe_cfg, 25_25_26).expect("init moe");
        // Balance router bias gently so benchmark reflects realistic trained uniform routing.
        let max_m = 256usize;
        let x_all: Vec<f32> = (0..max_m * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let mut moe_sc = CpuV4MoeScratch::for_config(&moe_cfg, max_m);
        let mut tmp_out = vec![0.0f32; max_m * d];
        let mut counts = vec![0u64; 8];
        for _ in 0..80 {
            moe_fp32.forward(&x_all, None, &mut tmp_out, Some(&mut counts), &mut moe_sc);
            update_routing_bias(moe_fp32.routing_bias_mut(), &counts, 0.005);
        }
        let moe_vnni = moe_fp32.to_vnni();

        // Check .cbin v6 size
        let v6_path = std::env::temp_dir().join("cortex_wave25b_bench_v6.cbin");
        moe_fp32.save_cbin_v6(&v6_path, 0x25B).expect("save v6");
        let v6_bytes = std::fs::metadata(&v6_path).expect("meta").len();
        let _ = std::fs::remove_file(&v6_path);

        let tier = simd::active_tier();
        let backend = active_vnni_backend();
        eprintln!(
            "[Wave 25B MoE Bench] tier={:?} vnni={:?} | Dense d={d}, d_ff={d_ff_dense} ({} params/layer) vs MoE K=8 top2 shared=128 expert=128 ({} params/layer = {:.2}x cap, {} active = {:.2}x MACs) | .cbin v6={} B",
            tier,
            backend,
            moe_cfg.dense_layer_macs(),
            moe_cfg.layer_total_ffn_params(),
            moe_cfg.capacity_ratio(),
            moe_cfg.layer_active_macs(),
            moe_cfg.active_width_ratio(),
            v6_bytes
        );

        let mut dense_gu_buf = vec![0.0f32; max_m * 2 * d_ff_dense];
        let mut dense_act_buf = vec![0.0f32; max_m * d_ff_dense];
        let mut dense_out = vec![0.0f32; max_m * d];
        let mut dense_x_u7 = vec![0u8; max_m * d];
        let mut dense_x_sc = vec![0.0f32; max_m];
        let mut dense_x_mn = vec![0.0f32; max_m];
        let mut dense_act_u7 = vec![0u8; max_m * d_ff_dense];
        let mut dense_act_sc = vec![0.0f32; max_m];
        let mut dense_act_mn = vec![0.0f32; max_m];
        let mut dense_swiglu_row = vec![0.0f32; d_ff_dense];

        for &(label, m, iters) in &[
            ("N=16 (1T)", 16usize, 4000usize),
            ("N=32 (1T)", 32, 2500),
            ("N=64 (1T)", 64, 1500),
            ("B=8xN=16 (M=128)", 128, 800),
            ("B=8xN=32 (M=256)", 256, 400),
        ] {
            let x = &x_all[..m * d];
            let rounds = 7usize;

            let mut best_df = f64::INFINITY;
            let mut best_mf = f64::INFINITY;
            let mut best_dv = f64::INFINITY;
            let mut best_mv = f64::INFINITY;

            for _ in 0..rounds {
                // Warmup + Dense FP32
                let t0 = Instant::now();
                for _ in 0..iters {
                    simd::gemm_packed64(
                        tier,
                        m,
                        d,
                        2 * d_ff_dense,
                        black_box(x),
                        dense_gu_fp32.as_slice(),
                        zero_b.as_slice(),
                        &mut dense_gu_buf[..m * 2 * d_ff_dense],
                    );
                    simd::swiglu_batch_into(
                        tier,
                        m,
                        d_ff_dense,
                        &dense_gu_buf[..m * 2 * d_ff_dense],
                        &mut dense_act_buf[..m * d_ff_dense],
                    );
                    simd::gemm_packed64(
                        tier,
                        m,
                        d_ff_dense,
                        d,
                        &dense_act_buf[..m * d_ff_dense],
                        dense_dn_fp32.as_slice(),
                        zero_b.as_slice(),
                        &mut dense_out[..m * d],
                    );
                    black_box(&dense_out[..m * d]);
                }
                best_df = best_df.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);

                // MoE FP32
                let t1 = Instant::now();
                for _ in 0..iters {
                    moe_fp32.forward(
                        black_box(x),
                        None,
                        &mut tmp_out[..m * d],
                        None,
                        &mut moe_sc,
                    );
                    black_box(&tmp_out[..m * d]);
                }
                best_mf = best_mf.min(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);

                // Dense VNNI
                let t2 = Instant::now();
                for _ in 0..iters {
                    quantize_activations_u7(
                        backend,
                        m,
                        d,
                        black_box(x),
                        &mut dense_x_u7[..m * d],
                        &mut dense_x_sc[..m],
                        &mut dense_x_mn[..m],
                    );
                    gemm_w8u7(
                        backend,
                        m,
                        &dense_gu_vnni,
                        &dense_x_u7[..m * d],
                        &dense_x_sc[..m],
                        &dense_x_mn[..m],
                        None,
                        &mut dense_gu_buf[..m * 2 * d_ff_dense],
                    );
                    swiglu_batch_u7(
                        tier,
                        backend,
                        m,
                        d_ff_dense,
                        d_ff_dense,
                        &dense_gu_buf[..m * 2 * d_ff_dense],
                        &mut dense_swiglu_row,
                        &mut dense_act_u7[..m * d_ff_dense],
                        &mut dense_act_sc[..m],
                        &mut dense_act_mn[..m],
                    );
                    gemm_w8u7(
                        backend,
                        m,
                        &dense_dn_vnni,
                        &dense_act_u7[..m * d_ff_dense],
                        &dense_act_sc[..m],
                        &dense_act_mn[..m],
                        None,
                        &mut dense_out[..m * d],
                    );
                    black_box(&dense_out[..m * d]);
                }
                best_dv = best_dv.min(t2.elapsed().as_secs_f64() * 1e6 / iters as f64);

                // MoE VNNI
                let t3 = Instant::now();
                for _ in 0..iters {
                    moe_vnni.forward(
                        black_box(x),
                        None,
                        &mut tmp_out[..m * d],
                        None,
                        &mut moe_sc,
                    );
                    black_box(&tmp_out[..m * d]);
                }
                best_mv = best_mv.min(t3.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }

            eprintln!(
                "  {label:<17} | FP32 dense={best_df:6.2} us  MoE={best_mf:6.2} us ({:4.2}x) | VNNI dense={best_dv:5.2} us  MoE={best_mv:5.2} us ({:4.2}x)",
                best_df / best_mf,
                best_dv / best_mv,
            );
        }
    }

    fn make_nonzero_moe_net(cfg: V4MoeConfig, seed: u64) -> CpuV4MoeNet {
        let base_net = CpuV4MoeNet::deterministic_init(cfg, seed).expect("init moe net");
        let layout = V4MoeTrunkLayout::compute(&cfg.base);
        let mut w = base_net.trunk_weights().to_vec();
        let mut rng = SplitMix64::new(seed ^ 0xA5A5_1234);
        if let Some(fp) = layout.film_proj {
            for v in &mut w[fp.w_off..fp.w_off + fp.d_in * fp.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.05;
            }
            for v in &mut w[fp.b_off..fp.b_off + fp.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.05;
            }
        }
        if let Some(ptd) = layout.pair_table_dyn {
            for v in &mut w[ptd.off..ptd.off + ptd.len] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.15;
            }
        }
        for sl in &layout.smolgen_projs {
            for v in &mut w[sl.w_off..sl.w_off + sl.d_in * sl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.05;
            }
            for v in &mut w[sl.b_off..sl.b_off + sl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.1;
            }
        }
        let mut ffns: Vec<CpuV4MoeFfn> = (0..cfg.base.n_layers)
            .map(|l| base_net.layer_ffn(l).clone())
            .collect();
        for (l, ffn) in ffns.iter_mut().enumerate() {
            for (k, b) in ffn.routing_bias_mut().iter_mut().enumerate() {
                *b = ((k as f32 - 3.5) + (l as f32) * 0.3) * 0.05;
            }
        }
        CpuV4MoeNet::from_parts(cfg, w, ffns).expect("from_parts")
    }

    #[test]
    fn cpu_v4_moe_net_and_vnni_parity_and_eval_value_only() {
        let dense = V4Config::tactical_192x3();
        let moe_std = dense.with_moe(8, 2, 128, 128);
        assert_eq!(dense.param_count(), 1_572_287);
        assert_eq!(moe_std.total_model_params(), 2_682_839);
        assert!((moe_std.total_model_capacity_ratio() - 1.7063).abs() < 1e-3);

        let configs = [
            ("static_192x3_moe", moe_std),
            (
                "smolgen_192x3_moe",
                V4Config::tactical_192x3()
                    .with_smolgen(true)
                    .with_moe(8, 2, 128, 128),
            ),
            (
                "no_film_96x2_moe",
                V4Config::for_domain(32, 24, 0, 16, 96, 2, 3, 256, 64).with_moe(4, 2, 64, 64),
            ),
        ];

        for (label, cfg) in configs {
            let base = &cfg.base;
            let net = make_nonzero_moe_net(cfg, 30_001);

            let n = 24usize;
            let a = 12usize;
            let mut rng = SplitMix64::new(30_099);
            let entities: Vec<f32> = (0..n * base.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mut mask = vec![1.0f32; n];
            mask[n - 1] = 0.0;
            mask[n - 2] = 0.0;
            let pair_codes: Vec<u32> = (0..n * n)
                .map(|k| (k % base.pair_lut_entries()) as u32)
                .collect();
            let goal: Vec<f32> = (0..base.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
            let actions: Vec<f32> = (0..a * base.action_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let actor_idx: Vec<i16> = (0..a)
                .map(|i| if i % 5 == 0 { -1 } else { (i % (n - 2)) as i16 })
                .collect();
            let target_idx: Vec<i16> = (0..a)
                .map(|i| if i % 4 == 0 { -1 } else { ((i * 3 + 1) % (n - 2)) as i16 })
                .collect();

            // 1. FP32 SIMD tiers vs Scalar (< 1e-4) + eval_value_only parity (< 1e-5)
            let net_scalar = net.clone().with_tier(SimdTier::Scalar);
            let mut sc = CpuV4MoeNetScratch::for_config(&cfg, n, a, 4);
            net_scalar.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc);
            let v_ref = net_scalar.forward_value(&mut sc);
            let hl_ref = sc.hl_logits().to_vec();
            let mut p_ref = vec![0.0f32; a];
            let mut q_ref = vec![0.0f32; a];
            net_scalar.forward_policy_q_into(
                &actions,
                &actor_idx,
                &target_idx,
                &mut sc,
                &mut p_ref,
                &mut q_ref,
            );

            for tier in supported_tiers() {
                let nt = net.clone().with_tier(tier);
                nt.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc);
                let v = nt.forward_value(&mut sc);
                let hl = sc.hl_logits().to_vec();
                let mut p = vec![0.0f32; a];
                let mut q = vec![0.0f32; a];
                nt.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut p, &mut q);
                let vo = nt.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut sc);
                let hl_vo = sc.hl_logits().to_vec();

                assert!(
                    (v.value_unit - v_ref.value_unit).abs() < 1e-4,
                    "{label} {tier:?} value mismatch: {} vs {}",
                    v.value_unit,
                    v_ref.value_unit
                );
                let hl_err = hl
                    .iter()
                    .zip(hl_ref.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let p_err = p
                    .iter()
                    .zip(p_ref.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let q_err = q
                    .iter()
                    .zip(q_ref.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    hl_err < 1e-4 && p_err < 1e-4 && q_err < 1e-4,
                    "{label} {tier:?} tier err hl={hl_err} p={p_err} q={q_err}"
                );

                // eval_value_only matches forward_trunk + forward_value (< 1e-5 FP32)
                let vo_hl_err = hl_vo
                    .iter()
                    .zip(hl.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    (vo.value_unit - v.value_unit).abs() < 1e-5 && vo_hl_err < 1e-5,
                    "{label} {tier:?} FP32 eval_value_only mismatch: val={} hl={vo_hl_err}",
                    (vo.value_unit - v.value_unit).abs()
                );
            }

            // 2. VNNI 0 ULP bit-exact across ALL 4 VnniBackends + eval_value_only 0 ULP bit-exact!
            let vnni_base = net.to_vnni().with_fp32_tier(simd::active_tier());
            let vnni_scalar = vnni_base.clone().with_backend(VnniBackend::Scalar);
            let mut vsc = CpuV4VnniMoeNetScratch::for_config(&cfg, n, a, 4);

            vnni_scalar.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut vsc);
            let tok_ref = vsc.active_tokens().to_vec();
            let vv_ref = vnni_scalar.forward_value(&mut vsc);
            let vhl_ref = vsc.hl_logits().to_vec();
            let mut vp_ref = vec![0.0f32; a];
            let mut vq_ref = vec![0.0f32; a];
            vnni_scalar.forward_policy_q_into(
                &actions,
                &actor_idx,
                &target_idx,
                &mut vsc,
                &mut vp_ref,
                &mut vq_ref,
            );
            let vvo_ref = vnni_scalar.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut vsc);
            let vhl_vo_ref = vsc.hl_logits().to_vec();
            assert!(vnni_base.resident_bytes() > 0);

            for backend in supported_vnni_backends() {
                let vn = vnni_base.clone().with_backend(backend);
                vn.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut vsc);
                let tok = vsc.active_tokens().to_vec();
                let vv = vn.forward_value(&mut vsc);
                let vhl = vsc.hl_logits().to_vec();
                let mut vp = vec![0.0f32; a];
                let mut vq = vec![0.0f32; a];
                vn.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut vsc, &mut vp, &mut vq);

                assert_eq!(
                    vv.value_unit.to_bits(),
                    vv_ref.value_unit.to_bits(),
                    "{label} {backend:?} value_unit bit mismatch"
                );
                for (i, (&x, &y)) in tok.iter().zip(tok_ref.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} {backend:?} tok[{i}] bit mismatch");
                }
                for (i, (&x, &y)) in vhl.iter().zip(vhl_ref.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} {backend:?} hl[{i}] bit mismatch");
                }
                for (i, (&x, &y)) in vp.iter().zip(vp_ref.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} {backend:?} pol[{i}] bit mismatch");
                }
                for (i, (&x, &y)) in vq.iter().zip(vq_ref.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} {backend:?} q[{i}] bit mismatch");
                }

                // eval_value_only MUST be 0 ULP bit-exact across ALL 4 VnniBackends,
                // 0 ULP bit-exact vs forward_trunk+forward_value on static, and < 1e-5 on Smolgen.
                let vvo = vn.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut vsc);
                let vhl_vo = vsc.hl_logits().to_vec();
                assert_eq!(
                    vvo.value_unit.to_bits(),
                    vvo_ref.value_unit.to_bits(),
                    "{label} {backend:?} eval_value_only cross-backend value_unit bit mismatch"
                );
                for (i, (&x, &y)) in vhl_vo.iter().zip(vhl_vo_ref.iter()).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{label} {backend:?} eval_value_only cross-backend hl[{i}] bit mismatch"
                    );
                }
                for i in 0..base.aux_probs {
                    assert_eq!(vvo.aux_probs[i].to_bits(), vvo_ref.aux_probs[i].to_bits());
                }
                for i in 0..base.aux_scalars {
                    assert_eq!(vvo.aux_scalars[i].to_bits(), vvo_ref.aux_scalars[i].to_bits());
                }

                if !base.has_smolgen {
                    assert_eq!(
                        vvo.value_unit.to_bits(),
                        vv_ref.value_unit.to_bits(),
                        "{label} {backend:?} static eval_value_only vs full trunk bit mismatch"
                    );
                    for (i, (&x, &y)) in vhl_vo.iter().zip(vhl_ref.iter()).enumerate() {
                        assert_eq!(x.to_bits(), y.to_bits(), "{label} {backend:?} static hl[{i}] mismatch");
                    }
                } else {
                    let hl_diff = vhl_vo
                        .iter()
                        .zip(vhl_ref.iter())
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        (vvo.value_unit - vv_ref.value_unit).abs() < 1e-5 && hl_diff < 1e-5,
                        "{label} {backend:?} smolgen eval_value_only vs full trunk err: val={} hl={hl_diff}",
                        (vvo.value_unit - vv_ref.value_unit).abs()
                    );
                }
            }
        }
    }

    #[test]
    fn cbin_v6_moe_net_roundtrip_bit_exact_and_validation() {
        for &(tag, smolgen) in &[("static", false), ("smolgen", true)] {
            let mut base = V4Config::tactical_192x3().with_smolgen(smolgen);
            base.schema_hash = 0x3030_CAFE_BABE_0001u64 ^ if smolgen { 0xFF } else { 0 };
            let cfg = base.with_moe(8, 2, 128, 128);
            let net = make_nonzero_moe_net(cfg, 30_777);

            let p1 = std::env::temp_dir().join(format!("cortex_w30_moe_net_{tag}_1.cbin"));
            let p2 = std::env::temp_dir().join(format!("cortex_w30_moe_net_{tag}_2.cbin"));
            let p_bad = std::env::temp_dir().join(format!("cortex_w30_moe_net_{tag}_bad.cbin"));
            let p_ffn = std::env::temp_dir().join(format!("cortex_w30_moe_ffn_{tag}.cbin"));

            save_cbin_v6_moe_net(&p1, &net).expect("save full moe net");
            let hdr = read_cbin_v6_moe_net_header(&p1).expect("read full moe header");
            assert_eq!(hdr.version, CBIN_V6_MOE_NET_VERSION);
            assert_eq!(hdr.routing_version, CBIN_V6_MOE_ROUTING_DSV3);
            assert_eq!(hdr.config, cfg);
            assert_eq!(
                hdr.flags,
                if smolgen { CBIN_V6_MOE_NET_FLAG_SMOLGEN } else { 0 }
            );

            // Schema hash mismatch rejected.
            assert!(load_cbin_v6_moe_net(&p1, Some(base.schema_hash ^ 1)).is_err());

            // Byte-identical roundtrip.
            let loaded = load_cbin_v6_moe_net(&p1, Some(base.schema_hash)).expect("load full moe");
            save_cbin_v6_moe_net(&p2, &loaded).expect("resave full moe");
            let b1 = std::fs::read(&p1).expect("read b1");
            let b2 = std::fs::read(&p2).expect("read b2");
            assert_eq!(b1, b2, ".cbin v6 full-model roundtrip must be byte-identical");

            // Bit-exact inference on both FP32 & VNNI.
            let n = 16usize;
            let a = 8usize;
            let mut rng = SplitMix64::new(30_888);
            let entities: Vec<f32> = (0..n * base.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mask = vec![1.0f32; n];
            let pair_codes: Vec<u32> = (0..n * n).map(|k| (k % 2304) as u32).collect();
            let goal: Vec<f32> = (0..base.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
            let actions: Vec<f32> = (0..a * base.action_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let actor_idx: Vec<i16> = (0..a).map(|i| (i % n) as i16).collect();
            let target_idx: Vec<i16> = (0..a).map(|i| ((i + 2) % n) as i16).collect();

            let mut sc = CpuV4MoeNetScratch::for_config(&cfg, n, a, 2);
            net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc);
            let v1 = net.forward_value(&mut sc);
            let mut pol1 = vec![0.0f32; a];
            let mut q1 = vec![0.0f32; a];
            net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut pol1, &mut q1);

            loaded.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc);
            let v2 = loaded.forward_value(&mut sc);
            let mut pol2 = vec![0.0f32; a];
            let mut q2 = vec![0.0f32; a];
            loaded.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut pol2, &mut q2);
            assert_eq!(v1.value_unit.to_bits(), v2.value_unit.to_bits());
            assert_eq!(pol1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), pol2.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            assert_eq!(q1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), q2.iter().map(|x| x.to_bits()).collect::<Vec<_>>());

            let vnni_a = net.to_vnni();
            let vnni_b = load_cbin_v6_vnni_moe_net(&p1, Some(base.schema_hash)).expect("load vnni moe");
            let mut vsc = CpuV4VnniMoeNetScratch::for_config(&cfg, n, a, 2);
            let vv1 = vnni_a.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut vsc);
            let vv2 = vnni_b.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut vsc);
            assert_eq!(vv1.value_unit.to_bits(), vv2.value_unit.to_bits());

            // Trailing byte rejected.
            let mut bad = b1;
            bad.push(0x42);
            std::fs::write(&p_bad, &bad).expect("write bad");
            assert!(load_cbin_v6_moe_net(&p_bad, Some(base.schema_hash)).is_err());

            // Backwards compatibility: FFN-only .cbin v6 and full-model .cbin v6 do not confuse each other.
            net.layer_ffn(0)
                .save_cbin_v6(&p_ffn, base.schema_hash)
                .expect("save ffn v6");
            assert!(read_cbin_v6_moe_header(&p1).is_err());
            assert!(read_cbin_v6_moe_net_header(&p_ffn).is_err());
            let _ = CpuV4MoeFfn::load_cbin_v6(&p_ffn, Some(base.schema_hash)).expect("load ffn v6");

            let _ = std::fs::remove_file(&p1);
            let _ = std::fs::remove_file(&p2);
            let _ = std::fs::remove_file(&p_bad);
            let _ = std::fs::remove_file(&p_ffn);
        }
    }

    #[test]
    #[ignore = "Wave 30 Zen-5 CPU full-model dense vs MoE benchmark: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn v4_wave30_moe_trunk_cpu_bench -- --ignored --nocapture"]
    fn v4_wave30_moe_trunk_cpu_bench() {
        use crate::v4_cpu::CpuV4Net;
        use crate::v4_vnni::CpuV4VnniNet;

        let dense_cfg = V4Config::tactical_192x3();
        let moe_cfg = dense_cfg.with_moe(8, 2, 128, 128);

        let dense_fp32 = CpuV4Net::deterministic_init(dense_cfg, 30_100).expect("dense init");
        let dense_vnni = CpuV4VnniNet::from_cpu_v4(dense_fp32.clone());

        let mut moe_fp32 = CpuV4MoeNet::deterministic_init(moe_cfg, 30_101).expect("moe init");
        // Gently balance per-layer routing biases to reflect trained uniform expert routing.
        let mut rng = SplitMix64::new(30_200);
        let cal_x: Vec<f32> = (0..128 * dense_cfg.d_model)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut cal_out = vec![0.0f32; cal_x.len()];
        let mut cal_sc = CpuV4MoeScratch::for_config(&moe_cfg, 128);
        let mut cal_cnt = vec![0u64; moe_cfg.num_routed_experts];
        for l in 0..dense_cfg.n_layers {
            for _ in 0..60 {
                moe_fp32
                    .layer_ffn(l)
                    .forward(&cal_x, None, &mut cal_out, Some(&mut cal_cnt), &mut cal_sc);
                update_routing_bias(moe_fp32.layer_ffn_mut(l).routing_bias_mut(), &cal_cnt, 0.005);
            }
        }
        let moe_vnni = moe_fp32.to_vnni();

        eprintln!(
            "[Wave 30 Full-Trunk CPU Bench] tier={:?} vnni={:?} | Dense 192x3={} params (VNNI {} B) vs MoE K=8 top2 128/128={} params ({:.2}x total cap, {:.2}x active FFN MACs, VNNI {} B)",
            simd::active_tier(),
            active_vnni_backend(),
            dense_cfg.param_count(),
            dense_vnni.resident_bytes(),
            moe_cfg.total_model_params(),
            moe_cfg.total_model_capacity_ratio(),
            moe_cfg.active_width_ratio(),
            moe_vnni.resident_bytes(),
        );

        let a = 16usize;
        let mut out_pol = vec![0.0f32; a];
        let mut out_q = vec![0.0f32; a];

        for &(n, iters) in &[(16usize, 800usize), (32, 450), (64, 220)] {
            let entities: Vec<f32> = (0..n * dense_cfg.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mask = vec![1.0f32; n];
            let pair_codes: Vec<u32> = (0..n * n).map(|k| (k % 2304) as u32).collect();
            let goal: Vec<f32> = (0..dense_cfg.goal_dim)
                .map(|_| rng.next_f32() - 0.5)
                .collect();
            let actions: Vec<f32> = (0..a * dense_cfg.action_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let actor_idx: Vec<i16> = (0..a).map(|i| (i % n) as i16).collect();
            let target_idx: Vec<i16> = (0..a).map(|i| ((i + 3) % n) as i16).collect();

            let mut sc_df = CpuV4Scratch::for_config(&dense_cfg, n, a, 2);
            let mut sc_dv = CpuV4VnniScratch::for_config(&dense_cfg, n, a, 2);
            let mut sc_mf = CpuV4MoeNetScratch::for_config(&moe_cfg, n, a, 2);
            let mut sc_mv = CpuV4VnniMoeNetScratch::for_config(&moe_cfg, n, a, 2);

            let rounds = 7usize;
            let mut best_df_full = f64::INFINITY;
            let mut best_mf_full = f64::INFINITY;
            let mut best_dv_full = f64::INFINITY;
            let mut best_mv_full = f64::INFINITY;
            let mut best_df_val = f64::INFINITY;
            let mut best_mf_val = f64::INFINITY;
            let mut best_dv_val = f64::INFINITY;
            let mut best_mv_val = f64::INFINITY;

            for _ in 0..rounds {
                let t0 = Instant::now();
                for _ in 0..iters {
                    dense_fp32.forward_trunk(black_box(&entities), &mask, &pair_codes, &goal, &mut sc_df);
                    let v = dense_fp32.forward_value(&mut sc_df);
                    dense_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_df, &mut out_pol, &mut out_q);
                    black_box((v.value_unit, out_pol[0], out_q[0]));
                }
                best_df_full = best_df_full.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t1 = Instant::now();
                for _ in 0..iters {
                    moe_fp32.forward_trunk(black_box(&entities), &mask, &pair_codes, &goal, &mut sc_mf);
                    let v = moe_fp32.forward_value(&mut sc_mf);
                    moe_fp32.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_mf, &mut out_pol, &mut out_q);
                    black_box((v.value_unit, out_pol[0], out_q[0]));
                }
                best_mf_full = best_mf_full.min(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t2 = Instant::now();
                for _ in 0..iters {
                    dense_vnni.forward_trunk(black_box(&entities), &mask, &pair_codes, &goal, &mut sc_dv);
                    let v = dense_vnni.forward_value(&mut sc_dv);
                    dense_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_dv, &mut out_pol, &mut out_q);
                    black_box((v.value_unit, out_pol[0], out_q[0]));
                }
                best_dv_full = best_dv_full.min(t2.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t3 = Instant::now();
                for _ in 0..iters {
                    moe_vnni.forward_trunk(black_box(&entities), &mask, &pair_codes, &goal, &mut sc_mv);
                    let v = moe_vnni.forward_value(&mut sc_mv);
                    moe_vnni.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_mv, &mut out_pol, &mut out_q);
                    black_box((v.value_unit, out_pol[0], out_q[0]));
                }
                best_mv_full = best_mv_full.min(t3.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t4 = Instant::now();
                for _ in 0..iters {
                    let v = dense_fp32.eval_value_only(black_box(&entities), &mask, &pair_codes, &goal, &mut sc_df);
                    black_box(v.value_unit);
                }
                best_df_val = best_df_val.min(t4.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t5 = Instant::now();
                for _ in 0..iters {
                    let v = moe_fp32.eval_value_only(black_box(&entities), &mask, &pair_codes, &goal, &mut sc_mf);
                    black_box(v.value_unit);
                }
                best_mf_val = best_mf_val.min(t5.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t6 = Instant::now();
                for _ in 0..iters {
                    let v = dense_vnni.eval_value_only(black_box(&entities), &mask, &pair_codes, &goal, &mut sc_dv);
                    black_box(v.value_unit);
                }
                best_dv_val = best_dv_val.min(t6.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t7 = Instant::now();
                for _ in 0..iters {
                    let v = moe_vnni.eval_value_only(black_box(&entities), &mask, &pair_codes, &goal, &mut sc_mv);
                    black_box(v.value_unit);
                }
                best_mv_val = best_mv_val.min(t7.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }

            eprintln!(
                "  N={n:2} A={a} FULL | FP32 dense={best_df_full:6.2} us  MoE={best_mf_full:6.2} us ({:4.2}x) | VNNI dense={best_dv_full:6.2} us  MoE={best_mv_full:6.2} us ({:4.2}x)",
                best_df_full / best_mf_full,
                best_dv_full / best_mv_full,
            );
            eprintln!(
                "  N={n:2} A={a} VAL0 | FP32 dense={best_df_val:6.2} us  MoE={best_mf_val:6.2} us ({:4.2}x) | VNNI dense={best_dv_val:6.2} us  MoE={best_mv_val:6.2} us ({:4.2}x)",
                best_df_val / best_mf_val,
                best_dv_val / best_mv_val,
            );
        }
    }

    #[test]
    fn cpu_v4_moe_net_and_vnni_batch_parity() {
        use crate::v4_config::{MAX_V4_AUX_PROBS, MAX_V4_AUX_SCALARS};

        let configs = [
            ("L3_static_film", V4Config::tactical_192x3().with_moe(8, 2, 128, 128)),
            (
                "L3_smolgen_film",
                V4Config::tactical_192x3()
                    .with_smolgen(true)
                    .with_moe(8, 2, 128, 128),
            ),
            (
                "L2_static_nofilm",
                V4Config::for_domain(32, 24, 0, 16, 96, 2, 3, 256, 64).with_moe(4, 2, 64, 64),
            ),
            (
                "L1_static_film",
                V4Config::for_domain(32, 24, 8, 16, 96, 1, 3, 256, 64).with_moe(4, 2, 64, 64),
            ),
            (
                "L1_smolgen_nofilm",
                V4Config::for_domain(32, 24, 0, 16, 96, 1, 3, 256, 64)
                    .with_smolgen(true)
                    .with_moe(4, 2, 64, 64),
            ),
        ];

        let ns = [16usize, 24, 32, 7, 19, 12, 32, 16];
        let zero_val = CpuV4Value {
            value_unit: 0.0,
            aux_probs: [0.0; MAX_V4_AUX_PROBS],
            aux_probs_len: 0,
            aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
            aux_scalars_len: 0,
        };

        for (cfg_idx, (label, cfg)) in configs.into_iter().enumerate() {
            let base = &cfg.base;
            let net = make_nonzero_moe_net(cfg, 30_800 + cfg_idx as u64);

            let mut rng = SplitMix64::new(30_900 + cfg_idx as u64);
            type OwnedState = (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>);
            let owned: Vec<OwnedState> = ns
                .iter()
                .map(|&n| {
                    let ent = (0..n * base.entity_dim)
                        .map(|_| rng.next_f32() * 2.0 - 1.0)
                        .collect();
                    let mut mask = vec![1.0f32; n];
                    if n >= 4 {
                        mask[n - 1] = 0.0;
                        if n >= 12 {
                            mask[n - 2] = 0.0;
                        }
                    }
                    let pairs = (0..n * n)
                        .map(|k| (k % base.pair_lut_entries()) as u32)
                        .collect();
                    let goal = (0..base.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
                    (ent, mask, pairs, goal)
                })
                .collect();
            let refs: Vec<V4StateRef<'_>> = owned
                .iter()
                .map(|(ent, mask, pairs, goal)| V4StateRef {
                    entities_flat: ent,
                    entity_mask: mask,
                    pair_codes: pairs,
                    goal,
                })
                .collect();

            // 1. FP32 across ALL SimdTiers (< 1e-5 vs single-state forward_trunk / eval_value_only)
            for tier in supported_tiers() {
                let nt = net.clone().with_tier(tier);
                let mut sc1 = CpuV4MoeNetScratch::for_config(&cfg, 32, 8, 4);
                let mut ref_vals = Vec::with_capacity(refs.len());
                let mut ref_toks = Vec::with_capacity(refs.len());
                for s in &refs {
                    nt.forward_trunk(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc1);
                    ref_toks.push(sc1.active_tokens().to_vec());
                    ref_vals.push(nt.eval_value_only(
                        s.entities_flat,
                        s.entity_mask,
                        s.pair_codes,
                        s.goal,
                        &mut sc1,
                    ));
                }

                // Test BOTH normal chunking and forced rollover (max_batch=3 < 8, chunk_cap=48)
                for &(max_b, cap) in &[(refs.len(), DEFAULT_MOE_FP32_BATCH_CHUNK_TOKENS), (3, 48)] {
                    let mut bsc = CpuV4MoeNetBatchScratch::for_net(&nt, max_b, 32)
                        .with_max_chunk_tokens(cap);
                    // Empty batch smoke check
                    nt.forward_trunk_batch(&[], &mut bsc);
                    assert_eq!(bsc.batch_len(), 0);
                    let mut out = vec![zero_val; refs.len()];
                    nt.eval_batch(&[], &mut bsc, &mut out);

                    nt.eval_batch(&refs, &mut bsc, &mut out);
                    for (i, (got, exp)) in out.iter().zip(ref_vals.iter()).enumerate() {
                        assert!(
                            (got.value_unit - exp.value_unit).abs() < 1e-5,
                            "{label} FP32 {tier:?} max_b={max_b} cap={cap} state {i} val diff: {} vs {}",
                            got.value_unit,
                            exp.value_unit
                        );
                        for k in 0..base.aux_probs {
                            assert!((got.aux_probs[k] - exp.aux_probs[k]).abs() < 1e-5);
                        }
                        for k in 0..base.aux_scalars {
                            assert!((got.aux_scalars[k] - exp.aux_scalars[k]).abs() < 1e-5);
                        }
                    }

                    nt.forward_trunk_batch(&refs, &mut bsc);
                    assert_eq!(bsc.batch_len(), refs.len());
                    for (i, exp_tok) in ref_toks.iter().enumerate() {
                        let got_tok = bsc.state_tokens(i);
                        assert_eq!(got_tok.len(), exp_tok.len());
                        let max_err = got_tok
                            .iter()
                            .zip(exp_tok.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_err < 1e-5,
                            "{label} FP32 {tier:?} max_b={max_b} cap={cap} state {i} trunk max_err={max_err}"
                        );
                    }
                }

                // Verify seed_keyed_trunk_slot roundtrip
                let mut bsc = CpuV4MoeNetBatchScratch::for_net(&nt, refs.len(), 32);
                nt.forward_trunk_batch(&refs, &mut bsc);
                nt.seed_keyed_trunk_slot(
                    &mut sc1,
                    777,
                    888,
                    refs[2].entity_mask.len(),
                    bsc.state_tokens(2),
                    refs[2].entity_mask,
                );
                let hit = nt.forward_trunk_cached(
                    777,
                    888,
                    refs[2].entities_flat,
                    refs[2].entity_mask,
                    refs[2].pair_codes,
                    refs[2].goal,
                    &mut sc1,
                );
                assert!(hit, "{label} FP32 seed_keyed_trunk_slot must hit cache");
                let v_seeded = nt.forward_value(&mut sc1);
                assert!((v_seeded.value_unit - ref_vals[2].value_unit).abs() < 1e-5);
            }

            // 2. VNNI 0 ULP bit-exact vs Scalar single-state across ALL 4 VnniBackends!
            let vnni_base = net.to_vnni().with_fp32_tier(simd::active_tier());
            let vnni_scalar = vnni_base.clone().with_backend(VnniBackend::Scalar);
            let mut vsc1 = CpuV4VnniMoeNetScratch::for_config(&cfg, 32, 8, 4);
            let mut vref_vals = Vec::with_capacity(refs.len());
            let mut vref_toks = Vec::with_capacity(refs.len());
            for s in &refs {
                vnni_scalar.forward_trunk(
                    s.entities_flat,
                    s.entity_mask,
                    s.pair_codes,
                    s.goal,
                    &mut vsc1,
                );
                vref_toks.push(vsc1.active_tokens().to_vec());
                vref_vals.push(vnni_scalar.eval_value_only(
                    s.entities_flat,
                    s.entity_mask,
                    s.pair_codes,
                    s.goal,
                    &mut vsc1,
                ));
            }

            for backend in supported_vnni_backends() {
                let vn = vnni_base.clone().with_backend(backend);
                for &(max_b, cap) in &[(refs.len(), DEFAULT_MOE_VNNI_BATCH_CHUNK_TOKENS), (3, 48)] {
                    let mut vbsc = CpuV4VnniMoeNetBatchScratch::for_net(&vn, max_b, 32)
                        .with_max_chunk_tokens(cap);
                    let mut out = vec![zero_val; refs.len()];
                    vn.eval_batch(&refs, &mut vbsc, &mut out);
                    for (i, (got, exp)) in out.iter().zip(vref_vals.iter()).enumerate() {
                        assert_eq!(
                            got.value_unit.to_bits(),
                            exp.value_unit.to_bits(),
                            "{label} VNNI {backend:?} max_b={max_b} cap={cap} state {i} value_unit bit mismatch: {} vs {}",
                            got.value_unit,
                            exp.value_unit
                        );
                        for k in 0..base.aux_probs {
                            assert_eq!(
                                got.aux_probs[k].to_bits(),
                                exp.aux_probs[k].to_bits(),
                                "{label} VNNI {backend:?} state {i} aux_probs[{k}] bit mismatch"
                            );
                        }
                        for k in 0..base.aux_scalars {
                            assert_eq!(
                                got.aux_scalars[k].to_bits(),
                                exp.aux_scalars[k].to_bits(),
                                "{label} VNNI {backend:?} state {i} aux_scalars[{k}] bit mismatch"
                            );
                        }
                    }

                    vn.forward_trunk_batch(&refs, &mut vbsc);
                    assert_eq!(vbsc.batch_len(), refs.len());
                    for (i, exp_tok) in vref_toks.iter().enumerate() {
                        let got_tok = vbsc.state_tokens(i);
                        assert_eq!(got_tok.len(), exp_tok.len());
                        for (j, (&a, &b)) in got_tok.iter().zip(exp_tok.iter()).enumerate() {
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "{label} VNNI {backend:?} max_b={max_b} cap={cap} state {i} tok[{j}] bit mismatch: {a} vs {b}"
                            );
                        }
                    }
                }

                // Verify seed_keyed_trunk_slot 0 ULP bit-exact on VNNI
                let mut vbsc = CpuV4VnniMoeNetBatchScratch::for_net(&vn, refs.len(), 32);
                vn.forward_trunk_batch(&refs, &mut vbsc);
                vn.seed_keyed_trunk_slot(
                    &mut vsc1,
                    999,
                    555,
                    refs[3].entity_mask.len(),
                    vbsc.state_tokens(3),
                    refs[3].entity_mask,
                );
                let hit = vn.forward_trunk_cached(
                    999,
                    555,
                    refs[3].entities_flat,
                    refs[3].entity_mask,
                    refs[3].pair_codes,
                    refs[3].goal,
                    &mut vsc1,
                );
                assert!(hit, "{label} VNNI seed_keyed_trunk_slot must hit cache");
                let v_seeded = vn.forward_value(&mut vsc1);
                vnni_scalar.forward_trunk(
                    refs[3].entities_flat,
                    refs[3].entity_mask,
                    refs[3].pair_codes,
                    refs[3].goal,
                    &mut vsc1,
                );
                let v_full = vnni_scalar.forward_value(&mut vsc1);
                assert_eq!(
                    v_seeded.value_unit.to_bits(),
                    v_full.value_unit.to_bits(),
                    "{label} VNNI {backend:?} seed_keyed_trunk_slot value bit mismatch"
                );
            }
        }
    }

    #[test]
    #[ignore = "Wave 30B Zen-5 1T+16T Dense vs Sparse MoE eval_batch benchmark: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn v4_wave30b_moe_batch_cpu_bench -- --ignored --nocapture"]
    fn v4_wave30b_moe_batch_cpu_bench() {
        use crate::v4_config::{MAX_V4_AUX_PROBS, MAX_V4_AUX_SCALARS};
        use crate::v4_cpu::{CpuV4BatchScratch, CpuV4Net};
        use crate::v4_vnni::{CpuV4VnniBatchScratch, CpuV4VnniNet};
        use std::sync::Barrier;

        let dense_cfg = V4Config::tactical_192x3();
        let moe_cfg = dense_cfg.with_moe(8, 2, 128, 128);

        let dense_fp32 = CpuV4Net::deterministic_init(dense_cfg, 30_200).expect("dense init");
        let dense_vnni = CpuV4VnniNet::from_cpu_v4(dense_fp32.clone());

        let mut moe_fp32 = CpuV4MoeNet::deterministic_init(moe_cfg, 30_201).expect("moe init");
        // Gently balance per-layer routing biases to reflect trained uniform expert routing.
        let mut rng = SplitMix64::new(30_202);
        let cal_x: Vec<f32> = (0..128 * dense_cfg.d_model)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut cal_out = vec![0.0f32; cal_x.len()];
        let mut cal_sc = CpuV4MoeScratch::for_config(&moe_cfg, 128);
        let mut cal_cnt = vec![0u64; moe_cfg.num_routed_experts];
        for l in 0..dense_cfg.n_layers {
            for _ in 0..60 {
                moe_fp32
                    .layer_ffn(l)
                    .forward(&cal_x, None, &mut cal_out, Some(&mut cal_cnt), &mut cal_sc);
                update_routing_bias(moe_fp32.layer_ffn_mut(l).routing_bias_mut(), &cal_cnt, 0.005);
            }
        }
        let moe_vnni = moe_fp32.to_vnni();

        eprintln!(
            "[Wave 30B Batched MoE CPU Bench] tier={:?} vnni={:?} | Dense 192x3={} params ({} B VNNI) vs MoE K=8 top2 128/128={} params ({:.2}x cap, {} B VNNI) | default caps FP32={} VNNI={}",
            simd::active_tier(),
            active_vnni_backend(),
            dense_cfg.param_count(),
            dense_vnni.resident_bytes(),
            moe_cfg.total_model_params(),
            moe_cfg.total_model_capacity_ratio(),
            moe_vnni.resident_bytes(),
            DEFAULT_MOE_FP32_BATCH_CHUNK_TOKENS,
            DEFAULT_MOE_VNNI_BATCH_CHUNK_TOKENS,
        );

        let zero_val = CpuV4Value {
            value_unit: 0.0,
            aux_probs: [0.0; MAX_V4_AUX_PROBS],
            aux_probs_len: 0,
            aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
            aux_scalars_len: 0,
        };

        type OwnedState = (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>);
        let make_states = |n: usize, b: usize, seed: u64| -> Vec<OwnedState> {
            let mut r = SplitMix64::new(seed);
            (0..b)
                .map(|_| {
                    let ent = (0..n * dense_cfg.entity_dim)
                        .map(|_| r.next_f32() * 2.0 - 1.0)
                        .collect();
                    let mask = vec![1.0f32; n];
                    let pairs = (0..n * n).map(|k| (k % 2304) as u32).collect();
                    let goal = (0..dense_cfg.goal_dim).map(|_| r.next_f32() - 0.5).collect();
                    (ent, mask, pairs, goal)
                })
                .collect()
        };

        // 1. Interleaved chunk-cap sweep (128 vs 192 vs 256) on N=16xB=16 (M=256) and N=32xB=8 (M=256)
        eprintln!("\n--- Interleaved Chunk-Cap Sweep (1T & 16T, us/state) ---");
        let sweep_caps = [128usize, 192, 256];
        for &(n, b, iters_1t, iters_16t) in &[(16usize, 16usize, 120usize, 80usize), (32, 8, 120, 80)]
        {
            let owned = make_states(n, b, 30_300 + n as u64);
            let refs: Vec<V4StateRef<'_>> = owned
                .iter()
                .map(|(ent, mask, pairs, goal)| V4StateRef {
                    entities_flat: ent,
                    entity_mask: mask,
                    pair_codes: pairs,
                    goal,
                })
                .collect();

            let mut sc_mfs: Vec<_> = sweep_caps
                .iter()
                .map(|&cap| {
                    CpuV4MoeNetBatchScratch::for_net(&moe_fp32, b, n).with_max_chunk_tokens(cap)
                })
                .collect();
            let mut sc_mvs: Vec<_> = sweep_caps
                .iter()
                .map(|&cap| {
                    CpuV4VnniMoeNetBatchScratch::for_net(&moe_vnni, b, n).with_max_chunk_tokens(cap)
                })
                .collect();
            let mut out = vec![zero_val; b];
            let mut best_fp_1t = [f64::INFINITY; 3];
            let mut best_vn_1t = [f64::INFINITY; 3];
            for _ in 0..7 {
                for ci in 0..sweep_caps.len() {
                    let t0 = Instant::now();
                    for _ in 0..iters_1t {
                        moe_fp32.eval_batch(black_box(&refs), &mut sc_mfs[ci], &mut out);
                        black_box(out[0].value_unit);
                    }
                    best_fp_1t[ci] =
                        best_fp_1t[ci].min(t0.elapsed().as_secs_f64() * 1e6 / (iters_1t * b) as f64);

                    let t1 = Instant::now();
                    for _ in 0..iters_1t {
                        moe_vnni.eval_batch(black_box(&refs), &mut sc_mvs[ci], &mut out);
                        black_box(out[0].value_unit);
                    }
                    best_vn_1t[ci] =
                        best_vn_1t[ci].min(t1.elapsed().as_secs_f64() * 1e6 / (iters_1t * b) as f64);
                }
            }
            eprint!("  N={n:2}xB={b:2} (M={:3}) 1T : ", n * b);
            for (ci, &cap) in sweep_caps.iter().enumerate() {
                eprint!("cap={cap}:(FP={:5.2},VN={:5.2}) ", best_fp_1t[ci], best_vn_1t[ci]);
            }
            eprintln!();

            let threads = 16usize;
            let mut best_fp_16t = [f64::INFINITY; 3];
            let mut best_vn_16t = [f64::INFINITY; 3];
            for _ in 0..5 {
                for (ci, &cap) in sweep_caps.iter().enumerate() {
                    let bar = Barrier::new(threads);
                    let elapsed_fp = std::thread::scope(|s| {
                        let handles: Vec<_> = (0..threads)
                            .map(|_| {
                                s.spawn(|| {
                                    let mut sc = CpuV4MoeNetBatchScratch::for_net(&moe_fp32, b, n)
                                        .with_max_chunk_tokens(cap);
                                    let mut out = vec![zero_val; b];
                                    moe_fp32.eval_batch(&refs, &mut sc, &mut out);
                                    bar.wait();
                                    let t0 = Instant::now();
                                    for _ in 0..iters_16t {
                                        moe_fp32.eval_batch(black_box(&refs), &mut sc, &mut out);
                                        black_box(out[0].value_unit);
                                    }
                                    t0.elapsed().as_secs_f64()
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap())
                            .fold(0.0f64, f64::max)
                    });
                    best_fp_16t[ci] = best_fp_16t[ci]
                        .min(elapsed_fp * 1e6 / (threads * iters_16t * b) as f64);

                    let bar2 = Barrier::new(threads);
                    let elapsed_vn = std::thread::scope(|s| {
                        let handles: Vec<_> = (0..threads)
                            .map(|_| {
                                s.spawn(|| {
                                    let mut sc =
                                        CpuV4VnniMoeNetBatchScratch::for_net(&moe_vnni, b, n)
                                            .with_max_chunk_tokens(cap);
                                    let mut out = vec![zero_val; b];
                                    moe_vnni.eval_batch(&refs, &mut sc, &mut out);
                                    bar2.wait();
                                    let t0 = Instant::now();
                                    for _ in 0..iters_16t {
                                        moe_vnni.eval_batch(black_box(&refs), &mut sc, &mut out);
                                        black_box(out[0].value_unit);
                                    }
                                    t0.elapsed().as_secs_f64()
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap())
                            .fold(0.0f64, f64::max)
                    });
                    best_vn_16t[ci] = best_vn_16t[ci]
                        .min(elapsed_vn * 1e6 / (threads * iters_16t * b) as f64);
                }
            }
            eprint!("  N={n:2}xB={b:2} (M={:3}) 16T: ", n * b);
            for (ci, &cap) in sweep_caps.iter().enumerate() {
                eprint!("cap={cap}:(FP={:5.2},VN={:4.2}) ", best_fp_16t[ci], best_vn_16t[ci]);
            }
            eprintln!();
        }

        // 2. Interleaved A/B Dense vs Sparse MoE (1T & 16T) across all 5 target shapes
        let shapes = [
            (16usize, 8usize, 200usize, 120usize),
            (16, 16, 120, 80),
            (32, 4, 200, 120),
            (32, 8, 120, 80),
            (64, 2, 200, 120),
        ];

        eprintln!("\n--- 1T Interleaved A/B eval_batch (Dense 1.57M vs Sparse MoE 2.68M = 1.71x cap) ---");
        for &(n, b, iters_1t, _) in &shapes {
            let owned = make_states(n, b, 30_400 + (n * 31 + b) as u64);
            let refs: Vec<V4StateRef<'_>> = owned
                .iter()
                .map(|(ent, mask, pairs, goal)| V4StateRef {
                    entities_flat: ent,
                    entity_mask: mask,
                    pair_codes: pairs,
                    goal,
                })
                .collect();

            let mut sc_df = CpuV4BatchScratch::for_net(&dense_fp32, b, n);
            let mut sc_mf = CpuV4MoeNetBatchScratch::for_net(&moe_fp32, b, n);
            let mut sc_dv = CpuV4VnniBatchScratch::for_net(&dense_vnni, b, n);
            let mut sc_mv = CpuV4VnniMoeNetBatchScratch::for_net(&moe_vnni, b, n);
            let mut out = vec![zero_val; b];

            let mut best_df = f64::INFINITY;
            let mut best_mf = f64::INFINITY;
            let mut best_dv = f64::INFINITY;
            let mut best_mv = f64::INFINITY;

            for _ in 0..7 {
                let t0 = Instant::now();
                for _ in 0..iters_1t {
                    dense_fp32.eval_batch(black_box(&refs), &mut sc_df, &mut out);
                    black_box(out[0].value_unit);
                }
                best_df = best_df.min(t0.elapsed().as_secs_f64() * 1e6 / (iters_1t * b) as f64);

                let t1 = Instant::now();
                for _ in 0..iters_1t {
                    moe_fp32.eval_batch(black_box(&refs), &mut sc_mf, &mut out);
                    black_box(out[0].value_unit);
                }
                best_mf = best_mf.min(t1.elapsed().as_secs_f64() * 1e6 / (iters_1t * b) as f64);

                let t2 = Instant::now();
                for _ in 0..iters_1t {
                    dense_vnni.eval_batch(black_box(&refs), &mut sc_dv, &mut out);
                    black_box(out[0].value_unit);
                }
                best_dv = best_dv.min(t2.elapsed().as_secs_f64() * 1e6 / (iters_1t * b) as f64);

                let t3 = Instant::now();
                for _ in 0..iters_1t {
                    moe_vnni.eval_batch(black_box(&refs), &mut sc_mv, &mut out);
                    black_box(out[0].value_unit);
                }
                best_mv = best_mv.min(t3.elapsed().as_secs_f64() * 1e6 / (iters_1t * b) as f64);
            }

            eprintln!(
                "  N={n:2}xB={b:2} (M={:3}) | FP32 dense={best_df:6.2} us ({:6.0}/s)  MoE={best_mf:6.2} us ({:6.0}/s, {:4.2}x) | VNNI dense={best_dv:5.2} us ({:6.0}/s)  MoE={best_mv:5.2} us ({:6.0}/s, {:4.2}x)",
                n * b,
                1e6 / best_df,
                1e6 / best_mf,
                best_df / best_mf,
                1e6 / best_dv,
                1e6 / best_mv,
                best_dv / best_mv,
            );
        }

        eprintln!("\n--- 16T Interleaved A/B eval_batch (Dense 1.57M vs Sparse MoE 2.68M = 1.71x cap) ---");
        let threads = 16usize;
        for &(n, b, _, iters_16t) in &shapes {
            let owned = make_states(n, b, 30_500 + (n * 31 + b) as u64);
            let refs: Vec<V4StateRef<'_>> = owned
                .iter()
                .map(|(ent, mask, pairs, goal)| V4StateRef {
                    entities_flat: ent,
                    entity_mask: mask,
                    pair_codes: pairs,
                    goal,
                })
                .collect();

            let mut best_df = f64::INFINITY;
            let mut best_mf = f64::INFINITY;
            let mut best_dv = f64::INFINITY;
            let mut best_mv = f64::INFINITY;

            for _ in 0..5 {
                // Run each variant with per-thread scratch cleanly inside scope
                let el_df = {
                    let bar = Barrier::new(threads);
                    std::thread::scope(|s| {
                        let handles: Vec<_> = (0..threads)
                            .map(|_| {
                                s.spawn(|| {
                                    let mut sc = CpuV4BatchScratch::for_net(&dense_fp32, b, n);
                                    let mut out = vec![zero_val; b];
                                    dense_fp32.eval_batch(&refs, &mut sc, &mut out);
                                    bar.wait();
                                    let t0 = Instant::now();
                                    for _ in 0..iters_16t {
                                        dense_fp32.eval_batch(black_box(&refs), &mut sc, &mut out);
                                        black_box(out[0].value_unit);
                                    }
                                    t0.elapsed().as_secs_f64()
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap())
                            .fold(0.0f64, f64::max)
                    })
                };
                best_df = best_df.min(el_df * 1e6 / (threads * iters_16t * b) as f64);

                let el_mf = {
                    let bar = Barrier::new(threads);
                    std::thread::scope(|s| {
                        let handles: Vec<_> = (0..threads)
                            .map(|_| {
                                s.spawn(|| {
                                    let mut sc = CpuV4MoeNetBatchScratch::for_net(&moe_fp32, b, n);
                                    let mut out = vec![zero_val; b];
                                    moe_fp32.eval_batch(&refs, &mut sc, &mut out);
                                    bar.wait();
                                    let t0 = Instant::now();
                                    for _ in 0..iters_16t {
                                        moe_fp32.eval_batch(black_box(&refs), &mut sc, &mut out);
                                        black_box(out[0].value_unit);
                                    }
                                    t0.elapsed().as_secs_f64()
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap())
                            .fold(0.0f64, f64::max)
                    })
                };
                best_mf = best_mf.min(el_mf * 1e6 / (threads * iters_16t * b) as f64);

                let el_dv = {
                    let bar = Barrier::new(threads);
                    std::thread::scope(|s| {
                        let handles: Vec<_> = (0..threads)
                            .map(|_| {
                                s.spawn(|| {
                                    let mut sc = CpuV4VnniBatchScratch::for_net(&dense_vnni, b, n);
                                    let mut out = vec![zero_val; b];
                                    dense_vnni.eval_batch(&refs, &mut sc, &mut out);
                                    bar.wait();
                                    let t0 = Instant::now();
                                    for _ in 0..iters_16t {
                                        dense_vnni.eval_batch(black_box(&refs), &mut sc, &mut out);
                                        black_box(out[0].value_unit);
                                    }
                                    t0.elapsed().as_secs_f64()
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap())
                            .fold(0.0f64, f64::max)
                    })
                };
                best_dv = best_dv.min(el_dv * 1e6 / (threads * iters_16t * b) as f64);

                let el_mv = {
                    let bar = Barrier::new(threads);
                    std::thread::scope(|s| {
                        let handles: Vec<_> = (0..threads)
                            .map(|_| {
                                s.spawn(|| {
                                    let mut sc =
                                        CpuV4VnniMoeNetBatchScratch::for_net(&moe_vnni, b, n);
                                    let mut out = vec![zero_val; b];
                                    moe_vnni.eval_batch(&refs, &mut sc, &mut out);
                                    bar.wait();
                                    let t0 = Instant::now();
                                    for _ in 0..iters_16t {
                                        moe_vnni.eval_batch(black_box(&refs), &mut sc, &mut out);
                                        black_box(out[0].value_unit);
                                    }
                                    t0.elapsed().as_secs_f64()
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap())
                            .fold(0.0f64, f64::max)
                    })
                };
                best_mv = best_mv.min(el_mv * 1e6 / (threads * iters_16t * b) as f64);
            }

            eprintln!(
                "  N={n:2}xB={b:2} (M={:3}) | FP32 dense={best_df:5.2} us ({:7.0}/s)  MoE={best_mf:5.2} us ({:7.0}/s, {:4.2}x) | VNNI dense={best_dv:4.2} us ({:7.0}/s)  MoE={best_mv:4.2} us ({:7.0}/s, {:4.2}x)",
                n * b,
                1e6 / best_df,
                1e6 / best_mf,
                best_df / best_mf,
                1e6 / best_dv,
                1e6 / best_mv,
                best_dv / best_mv,
            );
        }
    }

    #[test]
    fn cpu_v4_w4_moe_ffn_bit_exact_parity_all_backends() {
        let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
        let fp32 = CpuV4MoeFfn::deterministic_init(&cfg, 32_101).expect("init moe ffn");
        let w4_base = fp32.to_w4().with_fp32_tier(simd::active_tier());
        let w4_scalar = w4_base.clone().with_backend(VnniBackend::Scalar);

        assert!(
            w4_base.resident_bytes() < fp32.to_vnni().resident_bytes(),
            "W4 MoE FFN resident bytes ({}) must be < W8 VNNI ({})",
            w4_base.resident_bytes(),
            fp32.to_vnni().resident_bytes()
        );

        let d = cfg.base.d_model;
        let mut rng = SplitMix64::new(32_102);
        for &t in &[1usize, 7, 16, 32, 64] {
            let x: Vec<f32> = (0..t * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mut mask = vec![1.0f32; t];
            if t >= 4 {
                mask[t - 1] = 0.0;
                mask[t - 2] = 0.0;
            }
            let mut sc = CpuV4W4MoeScratch::for_config(&cfg, t);
            let mut ref_out = vec![0.0f32; t * d];
            let mut ref_cnt = vec![0u64; cfg.num_routed_experts];
            w4_scalar.forward(&x, Some(&mask), &mut ref_out, Some(&mut ref_cnt), &mut sc);
            assert!(ref_out.iter().all(|v| v.is_finite()));

            for backend in supported_vnni_backends() {
                let w4_b = w4_base.clone().with_backend(backend);
                let mut got = vec![0.0f32; t * d];
                let mut cnt = vec![0u64; cfg.num_routed_experts];
                w4_b.forward(&x, Some(&mask), &mut got, Some(&mut cnt), &mut sc);
                assert_eq!(cnt, ref_cnt, "W4 MoE FFN {backend:?} t={t} expert counts mismatch");
                for (i, (&a, &b)) in got.iter().zip(ref_out.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "W4 MoE FFN {backend:?} t={t} elem {i} bit mismatch: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn cpu_v4_w4_moe_net_parity_cbin_roundtrip_and_batch() {
        use crate::v4_config::{MAX_V4_AUX_PROBS, MAX_V4_AUX_SCALARS};

        let configs = [
            ("L3_static_film", V4Config::tactical_192x3().with_moe(8, 2, 128, 128)),
            (
                "L3_smolgen_film",
                V4Config::tactical_192x3()
                    .with_smolgen(true)
                    .with_moe(8, 2, 128, 128),
            ),
            (
                "L2_static_nofilm",
                V4Config::for_domain(32, 24, 0, 16, 96, 2, 3, 256, 64).with_moe(4, 2, 64, 64),
            ),
            (
                "L1_static_film",
                V4Config::for_domain(32, 24, 8, 16, 96, 1, 3, 256, 64).with_moe(4, 2, 64, 64),
            ),
            (
                "L1_smolgen_nofilm",
                V4Config::for_domain(32, 24, 0, 16, 96, 1, 3, 256, 64)
                    .with_smolgen(true)
                    .with_moe(4, 2, 64, 64),
            ),
        ];

        let ns = [16usize, 24, 32, 7, 19, 12, 32, 16];
        let a = 12usize;
        let zero_val = CpuV4Value {
            value_unit: 0.0,
            aux_probs: [0.0; MAX_V4_AUX_PROBS],
            aux_probs_len: 0,
            aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
            aux_scalars_len: 0,
        };

        for (cfg_idx, (label, mut cfg)) in configs.into_iter().enumerate() {
            cfg.base.schema_hash = 0x32A0_0000_0000_0000u64 ^ (cfg_idx as u64 + 1);
            let base = &cfg.base;
            let fp32 = make_nonzero_moe_net(cfg, 32_200 + cfg_idx as u64);
            let w4_base = fp32.to_w4().with_fp32_tier(simd::active_tier());
            let w4_scalar = w4_base.clone().with_backend(VnniBackend::Scalar);

            // Verify native W4 weight RAM is strictly smaller than W8 VNNI.
            let vnni = fp32.to_vnni();
            assert!(
                w4_base.resident_bytes() < vnni.resident_bytes(),
                "{label}: W4 resident_bytes ({}) must be < W8 ({})",
                w4_base.resident_bytes(),
                vnni.resident_bytes()
            );

            // 1. .cbin v6 W4 serialization: byte-identical roundtrip, schema_hash & trailing-byte
            //    rejection, and cross-rejection with FP32 loader.
            let p1 = std::env::temp_dir().join(format!("cortex_w32a_w4_moe_{label}_1.cbin"));
            let p2 = std::env::temp_dir().join(format!("cortex_w32a_w4_moe_{label}_2.cbin"));
            let p_fp = std::env::temp_dir().join(format!("cortex_w32a_fp_moe_{label}.cbin"));
            let p_tr = std::env::temp_dir().join(format!("cortex_w32a_w4_moe_{label}_trail.cbin"));

            w4_base.save_cbin_v6_w4(&p1).expect("save w4 cbin");
            let hdr = read_cbin_v6_moe_net_header(&p1).expect("read w4 header");
            assert!(hdr.is_w4_group32());
            assert_eq!(hdr.config, cfg);
            assert!(
                load_cbin_v6_moe_net(&p1, Some(base.schema_hash)).is_err(),
                "{label}: FP32 loader must reject W4 checkpoint"
            );
            assert!(
                load_cbin_v6_w4_moe_net(&p1, Some(base.schema_hash ^ 1)).is_err(),
                "{label}: W4 loader must reject mismatched schema_hash"
            );

            let reloaded = load_cbin_v6_w4_moe_net(&p1, Some(base.schema_hash))
                .expect("reload w4 cbin")
                .with_fp32_tier(simd::active_tier())
                .with_backend(VnniBackend::Scalar);
            reloaded.save_cbin_v6_w4(&p2).expect("resave w4 cbin");
            let b1 = std::fs::read(&p1).expect("read p1");
            let b2 = std::fs::read(&p2).expect("read p2");
            assert_eq!(b1, b2, "{label}: W4 .cbin v6 roundtrip must be byte-identical");

            let mut trailed = b1;
            trailed.push(0xAA);
            std::fs::write(&p_tr, &trailed).expect("write trailed");
            assert!(
                load_cbin_v6_w4_moe_net(&p_tr, Some(base.schema_hash)).is_err(),
                "{label}: W4 loader must reject trailing bytes"
            );

            // Auto-detect load_cbin_v6 works on BOTH W4 and FP32 checkpoints; W4-only rejects FP32.
            fp32.save_cbin_v6(&p_fp).expect("save fp32 cbin");
            assert!(
                load_cbin_v6_w4_moe_net(&p_fp, Some(base.schema_hash)).is_err(),
                "{label}: W4-only loader must reject FP32 checkpoint"
            );
            let auto_from_fp = CpuV4W4MoeNet::load_cbin_v6(&p_fp, Some(base.schema_hash))
                .expect("auto-load FP32 -> W4")
                .with_fp32_tier(simd::active_tier())
                .with_backend(VnniBackend::Scalar);
            let auto_from_w4 = CpuV4W4MoeNet::load_cbin_v6(&p1, Some(base.schema_hash))
                .expect("auto-load W4")
                .with_fp32_tier(simd::active_tier())
                .with_backend(VnniBackend::Scalar);

            let _ = std::fs::remove_file(&p1);
            let _ = std::fs::remove_file(&p2);
            let _ = std::fs::remove_file(&p_fp);
            let _ = std::fs::remove_file(&p_tr);

            // 2. Build synthetic mixed-N inputs + actions
            let mut rng = SplitMix64::new(32_300 + cfg_idx as u64);
            type OwnedState = (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>);
            let owned: Vec<OwnedState> = ns
                .iter()
                .map(|&n| {
                    let ent = (0..n * base.entity_dim)
                        .map(|_| rng.next_f32() * 2.0 - 1.0)
                        .collect();
                    let mut mask = vec![1.0f32; n];
                    if n >= 4 {
                        mask[n - 1] = 0.0;
                        if n >= 12 {
                            mask[n - 2] = 0.0;
                        }
                    }
                    let pairs = (0..n * n)
                        .map(|k| (k % base.pair_lut_entries()) as u32)
                        .collect();
                    let goal = (0..base.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
                    (ent, mask, pairs, goal)
                })
                .collect();
            let refs: Vec<V4StateRef<'_>> = owned
                .iter()
                .map(|(ent, mask, pairs, goal)| V4StateRef {
                    entities_flat: ent,
                    entity_mask: mask,
                    pair_codes: pairs,
                    goal,
                })
                .collect();
            let actions: Vec<f32> = (0..a * base.action_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let actor_idx: Vec<i16> = (0..a)
                .map(|i| if i % 5 == 0 { -1 } else { (i % 6) as i16 })
                .collect();
            let target_idx: Vec<i16> = (0..a)
                .map(|i| if i % 4 == 0 { -1 } else { ((i + 2) % 6) as i16 })
                .collect();

            // Scalar reference outputs
            let mut sc_ref = CpuV4W4MoeNetScratch::for_config(&cfg, 32, a, 4);
            let mut ref_toks = Vec::with_capacity(refs.len());
            let mut ref_vals = Vec::with_capacity(refs.len());
            let mut ref_vo = Vec::with_capacity(refs.len());
            let mut ref_pols = Vec::with_capacity(refs.len());
            let mut ref_qs = Vec::with_capacity(refs.len());
            for (si, s) in refs.iter().enumerate() {
                w4_scalar.forward_trunk(
                    s.entities_flat,
                    s.entity_mask,
                    s.pair_codes,
                    s.goal,
                    &mut sc_ref,
                );
                ref_toks.push(sc_ref.active_tokens().to_vec());
                let v_full = w4_scalar.forward_value(&mut sc_ref);
                let mut pol = vec![0.0f32; a];
                let mut q = vec![0.0f32; a];
                w4_scalar.forward_policy_q_into(
                    &actions,
                    &actor_idx,
                    &target_idx,
                    &mut sc_ref,
                    &mut pol,
                    &mut q,
                );
                let v_only = w4_scalar.eval_value_only(
                    s.entities_flat,
                    s.entity_mask,
                    s.pair_codes,
                    s.goal,
                    &mut sc_ref,
                );
                let tol = if base.has_smolgen { 1e-4 } else { 1e-5 };
                assert!(
                    (v_only.value_unit - v_full.value_unit).abs() < tol,
                    "{label} state {si}: eval_value_only vs forward_value diff: {} vs {}",
                    v_only.value_unit,
                    v_full.value_unit
                );
                if si == 0 {
                    // Under Scalar FP32 tier, eval_value_only is 0 ULP bit-exact with forward_trunk + forward_value!
                    let w4_s_s = w4_scalar.clone().with_fp32_tier(SimdTier::Scalar);
                    let mut sc_ss = CpuV4W4MoeNetScratch::for_config(&cfg, 32, a, 2);
                    w4_s_s.forward_trunk(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc_ss);
                    let v_ss_full = w4_s_s.forward_value(&mut sc_ss);
                    let v_ss_only = w4_s_s.eval_value_only(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc_ss);
                    assert_eq!(
                        v_ss_only.value_unit.to_bits(),
                        v_ss_full.value_unit.to_bits(),
                        "{label}: Scalar+Scalar eval_value_only vs forward_value must be 0 ULP bit-exact"
                    );
                }
                ref_vals.push(v_full);
                ref_vo.push(v_only);
                ref_pols.push(pol);
                ref_qs.push(q);
            }

            // Reloaded & auto-loaded W4 checkpoints must match Scalar reference 0 ULP!
            for (tag, other) in [
                ("reloaded", &reloaded),
                ("auto_from_fp", &auto_from_fp),
                ("auto_from_w4", &auto_from_w4),
            ] {
                let s = &refs[0];
                let mut sc_o = CpuV4W4MoeNetScratch::for_config(&cfg, 32, a, 4);
                other.forward_trunk(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc_o);
                let vo = other.forward_value(&mut sc_o);
                let mut po = vec![0.0f32; a];
                let mut qo = vec![0.0f32; a];
                other.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc_o, &mut po, &mut qo);
                assert_eq!(vo.value_unit.to_bits(), ref_vals[0].value_unit.to_bits(), "{label} {tag} val mismatch");
                let v_only_o = other.eval_value_only(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc_o);
                assert_eq!(v_only_o.value_unit.to_bits(), ref_vo[0].value_unit.to_bits(), "{label} {tag} eval_value_only mismatch");
                for j in 0..a {
                    assert_eq!(po[j].to_bits(), ref_pols[0][j].to_bits(), "{label} {tag} pol[{j}] mismatch");
                    assert_eq!(qo[j].to_bits(), ref_qs[0][j].to_bits(), "{label} {tag} q[{j}] mismatch");
                }
            }

            // 3. 0 ULP bit-exact parity across ALL 4 VnniBackends (single + batch + rollover + seed)
            for backend in supported_vnni_backends() {
                let wn = w4_base.clone().with_backend(backend);
                let mut sc = CpuV4W4MoeNetScratch::for_config(&cfg, 32, a, 4);
                for (i, s) in refs.iter().enumerate() {
                    wn.forward_trunk(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc);
                    for (j, (&x, &y)) in sc.active_tokens().iter().zip(ref_toks[i].iter()).enumerate() {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "{label} W4 {backend:?} single state {i} tok[{j}] bit mismatch"
                        );
                    }
                    let v = wn.forward_value(&mut sc);
                    assert_eq!(v.value_unit.to_bits(), ref_vals[i].value_unit.to_bits());
                    let mut pol = vec![0.0f32; a];
                    let mut q = vec![0.0f32; a];
                    wn.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut pol, &mut q);
                    for j in 0..a {
                        assert_eq!(pol[j].to_bits(), ref_pols[i][j].to_bits());
                        assert_eq!(q[j].to_bits(), ref_qs[i][j].to_bits());
                    }
                    let vo = wn.eval_value_only(s.entities_flat, s.entity_mask, s.pair_codes, s.goal, &mut sc);
                    assert_eq!(vo.value_unit.to_bits(), ref_vo[i].value_unit.to_bits());
                }

                for &(max_b, cap) in &[(refs.len(), DEFAULT_MOE_W4_BATCH_CHUNK_TOKENS), (3, 48)] {
                    let mut bsc = CpuV4W4MoeNetBatchScratch::for_net(&wn, max_b, 32)
                        .with_max_chunk_tokens(cap);
                    wn.forward_trunk_batch(&[], &mut bsc);
                    assert_eq!(bsc.batch_len(), 0);
                    let mut out = vec![zero_val; refs.len()];
                    wn.eval_batch(&[], &mut bsc, &mut out);

                    wn.eval_batch(&refs, &mut bsc, &mut out);
                    for (i, (got, exp)) in out.iter().zip(ref_vo.iter()).enumerate() {
                        assert_eq!(
                            got.value_unit.to_bits(),
                            exp.value_unit.to_bits(),
                            "{label} W4 {backend:?} batch max_b={max_b} cap={cap} state {i} val mismatch"
                        );
                        for k in 0..base.aux_probs {
                            assert_eq!(got.aux_probs[k].to_bits(), exp.aux_probs[k].to_bits());
                        }
                        for k in 0..base.aux_scalars {
                            assert_eq!(got.aux_scalars[k].to_bits(), exp.aux_scalars[k].to_bits());
                        }
                    }

                    wn.forward_trunk_batch(&refs, &mut bsc);
                    assert_eq!(bsc.batch_len(), refs.len());
                    for (i, exp_tok) in ref_toks.iter().enumerate() {
                        let got_tok = bsc.state_tokens(i);
                        assert_eq!(got_tok.len(), exp_tok.len());
                        for (j, (&x, &y)) in got_tok.iter().zip(exp_tok.iter()).enumerate() {
                            assert_eq!(
                                x.to_bits(),
                                y.to_bits(),
                                "{label} W4 {backend:?} batch max_b={max_b} cap={cap} state {i} tok[{j}] mismatch"
                            );
                        }
                    }
                }

                // Verify seed_keyed_trunk_slot 0 ULP bit-exact on W4
                let mut bsc = CpuV4W4MoeNetBatchScratch::for_net(&wn, refs.len(), 32);
                wn.forward_trunk_batch(&refs, &mut bsc);
                wn.seed_keyed_trunk_slot(
                    &mut sc,
                    999,
                    555,
                    refs[3].entity_mask.len(),
                    bsc.state_tokens(3),
                    refs[3].entity_mask,
                );
                let hit = wn.forward_trunk_cached(
                    999,
                    555,
                    refs[3].entities_flat,
                    refs[3].entity_mask,
                    refs[3].pair_codes,
                    refs[3].goal,
                    &mut sc,
                );
                assert!(hit, "{label} W4 seed_keyed_trunk_slot must hit cache");
                let v_seeded = wn.forward_value(&mut sc);
                assert_eq!(
                    v_seeded.value_unit.to_bits(),
                    ref_vals[3].value_unit.to_bits(),
                    "{label} W4 {backend:?} seed_keyed_trunk_slot value mismatch"
                );
            }
        }
    }

    #[test]
    fn cpu_v4_moe_all_three_l0_delta_cache_parity() {
        let configs = [
            ("L3_static_film", V4Config::tactical_192x3().with_moe(8, 2, 128, 128)),
            (
                "L3_smolgen_film",
                V4Config::tactical_192x3()
                    .with_smolgen(true)
                    .with_moe(8, 2, 128, 128),
            ),
            (
                "L2_static_nofilm",
                V4Config::for_domain(32, 24, 0, 16, 96, 2, 3, 256, 64).with_moe(4, 2, 64, 64),
            ),
            (
                "L1_static_film",
                V4Config::for_domain(32, 24, 8, 16, 96, 1, 3, 256, 64).with_moe(4, 2, 64, 64),
            ),
            (
                "L1_smolgen_nofilm",
                V4Config::for_domain(32, 24, 0, 16, 96, 1, 3, 256, 64)
                    .with_smolgen(true)
                    .with_moe(4, 2, 64, 64),
            ),
        ];

        for (cfg_idx, (label, cfg)) in configs.into_iter().enumerate() {
            let base = &cfg.base;
            let fp32_base = make_nonzero_moe_net(cfg, 32_400 + cfg_idx as u64);
            let vnni_base = fp32_base.to_vnni().with_fp32_tier(simd::active_tier());
            let w4_base = fp32_base.to_w4().with_fp32_tier(simd::active_tier());

            let n = 16usize;
            let mut rng = SplitMix64::new(32_500 + cfg_idx as u64);
            let mut entities: Vec<f32> = (0..n * base.entity_dim)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let mut mask = vec![1.0f32; n];
            mask[n - 1] = 0.0;
            let pair_codes: Vec<u32> = (0..n * n)
                .map(|k| (k % base.pair_lut_entries()) as u32)
                .collect();
            let mut goal: Vec<f32> = (0..base.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
            let mut sigs: Vec<u64> = (0..n as u64).collect();

            // Sequence of state transitions: cold, 0-dirty, 1-dirty, 1-dirty(tok0), 2-dirty,
            // 4-dirty, goal change, full-dirty, invalidate, and n-size change.
            let mutate_step = |step: usize,
                               ent: &mut Vec<f32>,
                               g: &mut Vec<f32>,
                               s: &mut Vec<u64>,
                               gh: &mut u64| {
                match step {
                    0 => {} // cold
                    1 => {} // 0 dirty
                    2 => {
                        // k = 1 dirty (interior)
                        s[5] = s[5].wrapping_add(1);
                        ent[5 * base.entity_dim] += 0.37;
                    }
                    3 => {
                        // k = 1 dirty (token 0 -> Smolgen + H[0])
                        s[0] = s[0].wrapping_add(1);
                        ent[0] -= 0.41;
                    }
                    4 => {
                        // k = 2 dirty
                        s[2] = s[2].wrapping_add(1);
                        s[9] = s[9].wrapping_add(1);
                        ent[2 * base.entity_dim + 1] += 0.25;
                        ent[9 * base.entity_dim + 2] -= 0.33;
                    }
                    5 => {
                        // k = 4 dirty
                        for &r in &[0usize, 3, 7, 11] {
                            s[r] = s[r].wrapping_add(1);
                            ent[r * base.entity_dim] += 0.19;
                        }
                    }
                    6 => {
                        // goal change -> full recompute
                        *gh = 2;
                        if !g.is_empty() {
                            g[0] += 0.5;
                        }
                    }
                    _ => {
                        // all dirty -> full recompute
                        for r in 0..s.len() {
                            s[r] = s[r].wrapping_add(100);
                            ent[r * base.entity_dim] -= 0.13;
                        }
                    }
                }
            };

            // 1. FP32 across all SimdTiers (< 1e-5 vs full eval)
            for tier in supported_tiers() {
                let net = fp32_base.clone().with_tier(tier);
                let mut sc_full = CpuV4MoeNetScratch::for_config(&cfg, n, 4, 2);
                let mut sc_inc = CpuV4MoeNetScratch::for_config(&cfg, n, 4, 2);
                let mut delta: Layer0DeltaCache<u64> = Layer0DeltaCache::new(base, n);
                let mut ent = entities.clone();
                let mut g = goal.clone();
                let mut s = sigs.clone();
                let mut gh = 1u64;

                for step in 0..8 {
                    mutate_step(step, &mut ent, &mut g, &mut s, &mut gh);
                    if step == 7 {
                        delta.invalidate();
                    }
                    net.forward_trunk(&ent, &mask, &pair_codes, &g, &mut sc_full);
                    let ref_tok = sc_full.active_tokens().to_vec();
                    let ref_val = net.eval_value_only(&ent, &mask, &pair_codes, &g, &mut sc_full);

                    net.forward_trunk_incremental(
                        &ent,
                        &mask,
                        &pair_codes,
                        &g,
                        gh,
                        &s,
                        &mut delta,
                        &mut sc_inc,
                    );
                    let max_tok_err = sc_inc
                        .active_tokens()
                        .iter()
                        .zip(ref_tok.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_tok_err < 1e-5,
                        "{label} FP32 {tier:?} step {step} trunk delta max_err={max_tok_err}"
                    );

                    let inc_val = net.eval_value_incremental(
                        &ent,
                        &mask,
                        &pair_codes,
                        &g,
                        gh,
                        &s,
                        &mut delta,
                        &mut sc_inc,
                    );
                    assert!(
                        (inc_val.value_unit - ref_val.value_unit).abs() < 1e-5,
                        "{label} FP32 {tier:?} step {step} val delta diff: {} vs {}",
                        inc_val.value_unit,
                        ref_val.value_unit
                    );
                }
            }

            // 2. VNNI (W8/u7) 0 ULP bit-exact across all 4 VnniBackends
            for backend in supported_vnni_backends() {
                let net = vnni_base.clone().with_backend(backend);
                let mut sc_full = CpuV4VnniMoeNetScratch::for_config(&cfg, n, 4, 2);
                let mut sc_inc = CpuV4VnniMoeNetScratch::for_config(&cfg, n, 4, 2);
                let mut delta: Layer0DeltaCache<u64> = Layer0DeltaCache::new(base, n);
                let mut ent = entities.clone();
                let mut g = goal.clone();
                let mut s = sigs.clone();
                let mut gh = 1u64;

                for step in 0..8 {
                    mutate_step(step, &mut ent, &mut g, &mut s, &mut gh);
                    if step == 7 {
                        delta.invalidate();
                    }
                    net.forward_trunk(&ent, &mask, &pair_codes, &g, &mut sc_full);
                    let ref_tok = sc_full.active_tokens().to_vec();
                    let ref_val = net.eval_value_only(&ent, &mask, &pair_codes, &g, &mut sc_full);

                    net.forward_trunk_incremental(
                        &ent,
                        &mask,
                        &pair_codes,
                        &g,
                        gh,
                        &s,
                        &mut delta,
                        &mut sc_inc,
                    );
                    for (j, (&a, &b)) in sc_inc.active_tokens().iter().zip(ref_tok.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{label} VNNI {backend:?} step {step} tok[{j}] bit mismatch: {a} vs {b}"
                        );
                    }
                    let inc_val = net.eval_value_incremental(
                        &ent,
                        &mask,
                        &pair_codes,
                        &g,
                        gh,
                        &s,
                        &mut delta,
                        &mut sc_inc,
                    );
                    assert_eq!(
                        inc_val.value_unit.to_bits(),
                        ref_val.value_unit.to_bits(),
                        "{label} VNNI {backend:?} step {step} val bit mismatch: {} vs {}",
                        inc_val.value_unit,
                        ref_val.value_unit
                    );
                }
            }

            // 3. W4Group32 0 ULP bit-exact across all 4 VnniBackends
            for backend in supported_vnni_backends() {
                let net = w4_base.clone().with_backend(backend);
                let mut sc_full = CpuV4W4MoeNetScratch::for_config(&cfg, n, 4, 2);
                let mut sc_inc = CpuV4W4MoeNetScratch::for_config(&cfg, n, 4, 2);
                let mut delta: Layer0DeltaCache<u64> = Layer0DeltaCache::new(base, n);
                let mut ent = entities.clone();
                let mut g = goal.clone();
                let mut s = sigs.clone();
                let mut gh = 1u64;

                for step in 0..8 {
                    mutate_step(step, &mut ent, &mut g, &mut s, &mut gh);
                    if step == 7 {
                        delta.invalidate();
                    }
                    net.forward_trunk(&ent, &mask, &pair_codes, &g, &mut sc_full);
                    let ref_tok = sc_full.active_tokens().to_vec();
                    let ref_val = net.eval_value_only(&ent, &mask, &pair_codes, &g, &mut sc_full);

                    net.forward_trunk_incremental(
                        &ent,
                        &mask,
                        &pair_codes,
                        &g,
                        gh,
                        &s,
                        &mut delta,
                        &mut sc_inc,
                    );
                    for (j, (&a, &b)) in sc_inc.active_tokens().iter().zip(ref_tok.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{label} W4 {backend:?} step {step} tok[{j}] bit mismatch: {a} vs {b}"
                        );
                    }
                    let inc_val = net.eval_value_incremental(
                        &ent,
                        &mask,
                        &pair_codes,
                        &g,
                        gh,
                        &s,
                        &mut delta,
                        &mut sc_inc,
                    );
                    assert_eq!(
                        inc_val.value_unit.to_bits(),
                        ref_val.value_unit.to_bits(),
                        "{label} W4 {backend:?} step {step} val bit mismatch: {} vs {}",
                        inc_val.value_unit,
                        ref_val.value_unit
                    );
                }
            }

            // Silence unused mut warning if needed
            let _ = (&mut entities, &mut goal, &mut sigs);
        }
    }

    #[test]
    #[ignore = "Wave 32A Zen-5 W4 MoE + Layer0DeltaCache benchmark: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn v4_wave32a_w4_moe_and_delta_bench -- --ignored --nocapture"]
    fn v4_wave32a_w4_moe_and_delta_bench() {
        use crate::v4_config::{MAX_V4_AUX_PROBS, MAX_V4_AUX_SCALARS};
        use crate::v4_cpu::CpuV4Net;
        use crate::v4_vnni::{CpuV4VnniBatchScratch, CpuV4VnniNet, CpuV4VnniScratch};
        use std::sync::Barrier;

        let dense_cfg = V4Config::tactical_192x3();
        let moe_cfg = dense_cfg.with_moe(8, 2, 128, 128);

        let dense_fp32 = CpuV4Net::deterministic_init(dense_cfg, 32_600).expect("dense init");
        let dense_vnni = CpuV4VnniNet::from_cpu_v4(dense_fp32);

        let mut moe_fp32 = CpuV4MoeNet::deterministic_init(moe_cfg, 32_601).expect("moe init");
        // Balance per-layer routing biases to mirror trained uniform expert load.
        let mut rng = SplitMix64::new(32_602);
        let cal_x: Vec<f32> = (0..128 * dense_cfg.d_model)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut cal_out = vec![0.0f32; cal_x.len()];
        let mut cal_sc = CpuV4MoeScratch::for_config(&moe_cfg, 128);
        let mut cal_cnt = vec![0u64; moe_cfg.num_routed_experts];
        for l in 0..dense_cfg.n_layers {
            for _ in 0..60 {
                moe_fp32
                    .layer_ffn(l)
                    .forward(&cal_x, None, &mut cal_out, Some(&mut cal_cnt), &mut cal_sc);
                update_routing_bias(moe_fp32.layer_ffn_mut(l).routing_bias_mut(), &cal_cnt, 0.005);
            }
        }
        let moe_vnni = moe_fp32.to_vnni();
        let moe_w4 = moe_fp32.to_w4();

        // Measure on-disk .cbin sizes
        let p_fp = std::env::temp_dir().join("cortex_w32a_bench_fp32.cbin");
        let p_w4 = std::env::temp_dir().join("cortex_w32a_bench_w4.cbin");
        moe_fp32.save_cbin_v6(&p_fp).expect("save fp32");
        moe_w4.save_cbin_v6_w4(&p_w4).expect("save w4");
        let disk_fp_b = std::fs::metadata(&p_fp).unwrap().len();
        let disk_w4_b = std::fs::metadata(&p_w4).unwrap().len();
        let _ = std::fs::remove_file(&p_fp);
        let _ = std::fs::remove_file(&p_w4);

        eprintln!(
            "[Wave 32A W4 MoE + Layer0DeltaCache Bench] tier={:?} vnni={:?}",
            simd::active_tier(),
            active_vnni_backend()
        );
        eprintln!(
            "  Footprint (192x3 MoE K=8 top-2 128/128, {} params = {:.2}x dense {}):",
            moe_cfg.total_model_params(),
            moe_cfg.total_model_capacity_ratio(),
            dense_cfg.param_count(),
        );
        eprintln!(
            "    RAM : Dense VNNI={} B | MoE VNNI={} B | MoE W4={} B (matrices={} B, {:.2}x smaller RAM vs MoE VNNI, {:.2}x vs Dense VNNI)",
            dense_vnni.resident_bytes(),
            moe_vnni.resident_bytes(),
            moe_w4.resident_bytes(),
            moe_w4.weight_matrix_bytes(),
            moe_vnni.resident_bytes() as f64 / moe_w4.resident_bytes() as f64,
            moe_w4.resident_bytes() as f64 / dense_vnni.resident_bytes() as f64,
        );
        eprintln!(
            "    Disk: FP32 CORTEXM6={} B | W4 CORTEXM6={} B ({:.2}x compression)",
            disk_fp_b,
            disk_w4_b,
            disk_fp_b as f64 / disk_w4_b as f64,
        );

        // Quantization accuracy MAE vs FP32 CpuV4MoeNet across 64 states (N=32, A=16)
        {
            let n = 32usize;
            let a = 16usize;
            let n_eval = 64usize;
            let mut arng = SplitMix64::new(32_610);
            let mut sc_f = CpuV4MoeNetScratch::for_config(&moe_cfg, n, a, 2);
            let mut sc_v = CpuV4VnniMoeNetScratch::for_config(&moe_cfg, n, a, 2);
            let mut sc_w = CpuV4W4MoeNetScratch::for_config(&moe_cfg, n, a, 2);
            let mut pol_f = vec![0.0f32; a];
            let mut q_f = vec![0.0f32; a];
            let mut pol_v = vec![0.0f32; a];
            let mut q_v = vec![0.0f32; a];
            let mut pol_w = vec![0.0f32; a];
            let mut q_w = vec![0.0f32; a];

            let mut w8_val_mae = 0.0f64;
            let mut w4_val_mae = 0.0f64;
            let mut w8_pol_cos_sum = 0.0f64;
            let mut w4_pol_cos_sum = 0.0f64;
            let mut w8_tok_mae = 0.0f64;
            let mut w4_tok_mae = 0.0f64;

            let cos_sim = |u: &[f32], v: &[f32]| -> f64 {
                let mut dot = 0.0f64;
                let mut nu = 0.0f64;
                let mut nv = 0.0f64;
                for (&a, &b) in u.iter().zip(v.iter()) {
                    dot += a as f64 * b as f64;
                    nu += a as f64 * a as f64;
                    nv += b as f64 * b as f64;
                }
                dot / (nu.sqrt() * nv.sqrt()).max(1e-12)
            };

            for _ in 0..n_eval {
                let ent: Vec<f32> = (0..n * dense_cfg.entity_dim)
                    .map(|_| arng.next_f32() * 2.0 - 1.0)
                    .collect();
                let mask = vec![1.0f32; n];
                let pairs: Vec<u32> = (0..n * n).map(|k| (k % 2304) as u32).collect();
                let goal: Vec<f32> = (0..dense_cfg.goal_dim)
                    .map(|_| arng.next_f32() - 0.5)
                    .collect();
                let acts: Vec<f32> = (0..a * dense_cfg.action_dim)
                    .map(|_| arng.next_f32() * 2.0 - 1.0)
                    .collect();
                let aidx: Vec<i16> = (0..a).map(|i| (i % n) as i16).collect();
                let tidx: Vec<i16> = (0..a).map(|i| ((i + 3) % n) as i16).collect();

                moe_fp32.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_f);
                let vf = moe_fp32.forward_value(&mut sc_f);
                moe_fp32.forward_policy_q_into(&acts, &aidx, &tidx, &mut sc_f, &mut pol_f, &mut q_f);

                moe_vnni.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_v);
                let vv = moe_vnni.forward_value(&mut sc_v);
                moe_vnni.forward_policy_q_into(&acts, &aidx, &tidx, &mut sc_v, &mut pol_v, &mut q_v);

                moe_w4.forward_trunk(&ent, &mask, &pairs, &goal, &mut sc_w);
                let vw = moe_w4.forward_value(&mut sc_w);
                moe_w4.forward_policy_q_into(&acts, &aidx, &tidx, &mut sc_w, &mut pol_w, &mut q_w);

                w8_val_mae += (vv.value_unit - vf.value_unit).abs() as f64;
                w4_val_mae += (vw.value_unit - vf.value_unit).abs() as f64;
                w8_pol_cos_sum += cos_sim(&pol_f, &pol_v);
                w4_pol_cos_sum += cos_sim(&pol_f, &pol_w);
                let tf = sc_f.active_tokens();
                let tv = sc_v.active_tokens();
                let tw = sc_w.active_tokens();
                w8_tok_mae += tf
                    .iter()
                    .zip(tv.iter())
                    .map(|(x, y)| (x - y).abs() as f64)
                    .sum::<f64>()
                    / tf.len() as f64;
                w4_tok_mae += tf
                    .iter()
                    .zip(tw.iter())
                    .map(|(x, y)| (x - y).abs() as f64)
                    .sum::<f64>()
                    / tf.len() as f64;
            }
            eprintln!(
                "  Accuracy vs FP32 CpuV4MoeNet (64 states, N=32, A=16): W8 val_mae={:.5} pol_cos={:.5} tok_mae={:.5} | W4 val_mae={:.5} pol_cos={:.5} tok_mae={:.5}",
                w8_val_mae / n_eval as f64,
                w8_pol_cos_sum / n_eval as f64,
                w8_tok_mae / n_eval as f64,
                w4_val_mae / n_eval as f64,
                w4_pol_cos_sum / n_eval as f64,
                w4_tok_mae / n_eval as f64,
            );
        }

        let zero_val = CpuV4Value {
            value_unit: 0.0,
            aux_probs: [0.0; MAX_V4_AUX_PROBS],
            aux_probs_len: 0,
            aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
            aux_scalars_len: 0,
        };

        type OwnedState = (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>);
        let make_states = |n: usize, b: usize, seed: u64| -> Vec<OwnedState> {
            let mut r = SplitMix64::new(seed);
            (0..b)
                .map(|_| {
                    let ent = (0..n * dense_cfg.entity_dim)
                        .map(|_| r.next_f32() * 2.0 - 1.0)
                        .collect();
                    let mask = vec![1.0f32; n];
                    let pairs = (0..n * n).map(|k| (k % 2304) as u32).collect();
                    let goal = (0..dense_cfg.goal_dim).map(|_| r.next_f32() - 0.5).collect();
                    (ent, mask, pairs, goal)
                })
                .collect()
        };

        // (a) Part 1: 1T Single-State (full trunk+val+pol and eval_value_only) for N=16,32,64
        eprintln!("\n--- (a1) 1T Single-State (Dense VNNI vs MoE VNNI vs MoE W4, A=16, us/state) ---");
        let a = 16usize;
        for &(n, iters) in &[(16usize, 400usize), (32, 250), (64, 120)] {
            let owned = make_states(n, 1, 32_620 + n as u64);
            let (ent, mask, pairs, goal) = &owned[0];
            let mut arng = SplitMix64::new(32_630 + n as u64);
            let acts: Vec<f32> = (0..a * dense_cfg.action_dim)
                .map(|_| arng.next_f32() * 2.0 - 1.0)
                .collect();
            let aidx: Vec<i16> = (0..a).map(|i| (i % n) as i16).collect();
            let tidx: Vec<i16> = (0..a).map(|i| ((i + 3) % n) as i16).collect();
            let mut pol = vec![0.0f32; a];
            let mut q = vec![0.0f32; a];

            let mut sc_dv = CpuV4VnniScratch::for_config(&dense_cfg, n, a, 2);
            let mut sc_mv = CpuV4VnniMoeNetScratch::for_config(&moe_cfg, n, a, 2);
            let mut sc_mw = CpuV4W4MoeNetScratch::for_config(&moe_cfg, n, a, 2);

            let mut best_dv_full = f64::INFINITY;
            let mut best_mv_full = f64::INFINITY;
            let mut best_mw_full = f64::INFINITY;
            let mut best_dv_val = f64::INFINITY;
            let mut best_mv_val = f64::INFINITY;
            let mut best_mw_val = f64::INFINITY;

            for _ in 0..7 {
                let t0 = Instant::now();
                for _ in 0..iters {
                    dense_vnni.forward_trunk(black_box(ent), mask, pairs, goal, &mut sc_dv);
                    let v = dense_vnni.forward_value(&mut sc_dv);
                    dense_vnni.forward_policy_q_into(&acts, &aidx, &tidx, &mut sc_dv, &mut pol, &mut q);
                    black_box(v.value_unit + pol[0]);
                }
                best_dv_full = best_dv_full.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t1 = Instant::now();
                for _ in 0..iters {
                    moe_vnni.forward_trunk(black_box(ent), mask, pairs, goal, &mut sc_mv);
                    let v = moe_vnni.forward_value(&mut sc_mv);
                    moe_vnni.forward_policy_q_into(&acts, &aidx, &tidx, &mut sc_mv, &mut pol, &mut q);
                    black_box(v.value_unit + pol[0]);
                }
                best_mv_full = best_mv_full.min(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t2 = Instant::now();
                for _ in 0..iters {
                    moe_w4.forward_trunk(black_box(ent), mask, pairs, goal, &mut sc_mw);
                    let v = moe_w4.forward_value(&mut sc_mw);
                    moe_w4.forward_policy_q_into(&acts, &aidx, &tidx, &mut sc_mw, &mut pol, &mut q);
                    black_box(v.value_unit + pol[0]);
                }
                best_mw_full = best_mw_full.min(t2.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t3 = Instant::now();
                for _ in 0..iters {
                    let v = dense_vnni.eval_value_only(black_box(ent), mask, pairs, goal, &mut sc_dv);
                    black_box(v.value_unit);
                }
                best_dv_val = best_dv_val.min(t3.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t4 = Instant::now();
                for _ in 0..iters {
                    let v = moe_vnni.eval_value_only(black_box(ent), mask, pairs, goal, &mut sc_mv);
                    black_box(v.value_unit);
                }
                best_mv_val = best_mv_val.min(t4.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t5 = Instant::now();
                for _ in 0..iters {
                    let v = moe_w4.eval_value_only(black_box(ent), mask, pairs, goal, &mut sc_mw);
                    black_box(v.value_unit);
                }
                best_mw_val = best_mw_val.min(t5.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            eprintln!(
                "  N={n:2} FULL | DenseW8={best_dv_full:6.2} us | MoE-W8={best_mv_full:6.2} us | MoE-W4={best_mw_full:6.2} us (W4/MoEW8={:.2}x, W4/DenseW8={:.2}x)",
                best_mv_full / best_mw_full,
                best_dv_full / best_mw_full,
            );
            eprintln!(
                "  N={n:2} VAL0 | DenseW8={best_dv_val:6.2} us | MoE-W8={best_mv_val:6.2} us | MoE-W4={best_mw_val:6.2} us (W4/MoEW8={:.2}x, W4/DenseW8={:.2}x)",
                best_mv_val / best_mw_val,
                best_dv_val / best_mw_val,
            );
        }

        // (a) Part 2: 1T & 16T Batched eval_batch (N=16xB=16, N=32xB=8, N=64xB=4)
        let shapes = [
            (16usize, 16usize, 120usize, 80usize),
            (32, 8, 120, 80),
            (64, 4, 80, 60),
        ];

        eprintln!("\n--- (a2) 1T Interleaved eval_batch (Dense W8 vs MoE W8 vs MoE W4, us/state) ---");
        for &(n, b, iters_1t, _) in &shapes {
            let owned = make_states(n, b, 32_640 + (n * 31 + b) as u64);
            let refs: Vec<V4StateRef<'_>> = owned
                .iter()
                .map(|(ent, mask, pairs, goal)| V4StateRef {
                    entities_flat: ent,
                    entity_mask: mask,
                    pair_codes: pairs,
                    goal,
                })
                .collect();
            let mut sc_dv = CpuV4VnniBatchScratch::for_net(&dense_vnni, b, n);
            let mut sc_mv = CpuV4VnniMoeNetBatchScratch::for_net(&moe_vnni, b, n);
            let mut sc_mw = CpuV4W4MoeNetBatchScratch::for_net(&moe_w4, b, n);
            let mut out = vec![zero_val; b];

            let mut best_dv = f64::INFINITY;
            let mut best_mv = f64::INFINITY;
            let mut best_mw = f64::INFINITY;

            for _ in 0..7 {
                let t0 = Instant::now();
                for _ in 0..iters_1t {
                    dense_vnni.eval_batch(black_box(&refs), &mut sc_dv, &mut out);
                    black_box(out[0].value_unit);
                }
                best_dv = best_dv.min(t0.elapsed().as_secs_f64() * 1e6 / (iters_1t * b) as f64);

                let t1 = Instant::now();
                for _ in 0..iters_1t {
                    moe_vnni.eval_batch(black_box(&refs), &mut sc_mv, &mut out);
                    black_box(out[0].value_unit);
                }
                best_mv = best_mv.min(t1.elapsed().as_secs_f64() * 1e6 / (iters_1t * b) as f64);

                let t2 = Instant::now();
                for _ in 0..iters_1t {
                    moe_w4.eval_batch(black_box(&refs), &mut sc_mw, &mut out);
                    black_box(out[0].value_unit);
                }
                best_mw = best_mw.min(t2.elapsed().as_secs_f64() * 1e6 / (iters_1t * b) as f64);
            }
            eprintln!(
                "  N={n:2}xB={b:2} (M={:3}) 1T  | DenseW8={best_dv:6.2} us | MoE-W8={best_mv:6.2} us | MoE-W4={best_mw:6.2} us ({:6.0}/s, W4/MoEW8={:.2}x, W4/DenseW8={:.2}x)",
                n * b,
                1e6 / best_mw,
                best_mv / best_mw,
                best_dv / best_mw,
            );
        }

        eprintln!("\n--- (a3) 16T Interleaved eval_batch (Dense W8 vs MoE W8 vs MoE W4, us/state) ---");
        let threads = 16usize;
        for &(n, b, _, iters_16t) in &shapes {
            let owned = make_states(n, b, 32_650 + (n * 31 + b) as u64);
            let refs: Vec<V4StateRef<'_>> = owned
                .iter()
                .map(|(ent, mask, pairs, goal)| V4StateRef {
                    entities_flat: ent,
                    entity_mask: mask,
                    pair_codes: pairs,
                    goal,
                })
                .collect();

            let mut best_dv = f64::INFINITY;
            let mut best_mv = f64::INFINITY;
            let mut best_mw = f64::INFINITY;

            for _ in 0..5 {
                let el_dv = {
                    let bar = Barrier::new(threads);
                    std::thread::scope(|s| {
                        let hs: Vec<_> = (0..threads)
                            .map(|_| {
                                s.spawn(|| {
                                    let mut sc = CpuV4VnniBatchScratch::for_net(&dense_vnni, b, n);
                                    let mut out = vec![zero_val; b];
                                    dense_vnni.eval_batch(&refs, &mut sc, &mut out);
                                    bar.wait();
                                    let t0 = Instant::now();
                                    for _ in 0..iters_16t {
                                        dense_vnni.eval_batch(black_box(&refs), &mut sc, &mut out);
                                        black_box(out[0].value_unit);
                                    }
                                    t0.elapsed().as_secs_f64()
                                })
                            })
                            .collect();
                        hs.into_iter().map(|h| h.join().unwrap()).fold(0.0f64, f64::max)
                    })
                };
                best_dv = best_dv.min(el_dv * 1e6 / (threads * iters_16t * b) as f64);

                let el_mv = {
                    let bar = Barrier::new(threads);
                    std::thread::scope(|s| {
                        let hs: Vec<_> = (0..threads)
                            .map(|_| {
                                s.spawn(|| {
                                    let mut sc = CpuV4VnniMoeNetBatchScratch::for_net(&moe_vnni, b, n);
                                    let mut out = vec![zero_val; b];
                                    moe_vnni.eval_batch(&refs, &mut sc, &mut out);
                                    bar.wait();
                                    let t0 = Instant::now();
                                    for _ in 0..iters_16t {
                                        moe_vnni.eval_batch(black_box(&refs), &mut sc, &mut out);
                                        black_box(out[0].value_unit);
                                    }
                                    t0.elapsed().as_secs_f64()
                                })
                            })
                            .collect();
                        hs.into_iter().map(|h| h.join().unwrap()).fold(0.0f64, f64::max)
                    })
                };
                best_mv = best_mv.min(el_mv * 1e6 / (threads * iters_16t * b) as f64);

                let el_mw = {
                    let bar = Barrier::new(threads);
                    std::thread::scope(|s| {
                        let hs: Vec<_> = (0..threads)
                            .map(|_| {
                                s.spawn(|| {
                                    let mut sc = CpuV4W4MoeNetBatchScratch::for_net(&moe_w4, b, n);
                                    let mut out = vec![zero_val; b];
                                    moe_w4.eval_batch(&refs, &mut sc, &mut out);
                                    bar.wait();
                                    let t0 = Instant::now();
                                    for _ in 0..iters_16t {
                                        moe_w4.eval_batch(black_box(&refs), &mut sc, &mut out);
                                        black_box(out[0].value_unit);
                                    }
                                    t0.elapsed().as_secs_f64()
                                })
                            })
                            .collect();
                        hs.into_iter().map(|h| h.join().unwrap()).fold(0.0f64, f64::max)
                    })
                };
                best_mw = best_mw.min(el_mw * 1e6 / (threads * iters_16t * b) as f64);
            }
            eprintln!(
                "  N={n:2}xB={b:2} (M={:3}) 16T | DenseW8={best_dv:5.2} us ({:7.0}/s) | MoE-W8={best_mv:5.2} us ({:7.0}/s) | MoE-W4={best_mw:5.2} us ({:7.0}/s, W4/MoEW8={:.2}x, W4/DenseW8={:.2}x)",
                n * b,
                1e6 / best_dv,
                1e6 / best_mv,
                1e6 / best_mw,
                best_mv / best_mw,
                best_dv / best_mw,
            );
        }

        // (b) Layer0DeltaCache incremental eval (k=1,2,4 dirty of N=16,32,64) on ALL 3 MoE nets
        eprintln!("\n--- (b) Layer0DeltaCache Incremental Eval (eval_value_incremental vs eval_value_only, us/state) ---");
        for &(n, iters) in &[(16usize, 400usize), (32, 250), (64, 120)] {
            let owned = make_states(n, 1, 32_660 + n as u64);
            let (mut ent, mask, pairs, goal) = owned[0].clone();
            let mut sigs: Vec<u64> = (0..n as u64).collect();

            let mut sc_f = CpuV4MoeNetScratch::for_config(&moe_cfg, n, 4, 2);
            let mut sc_v = CpuV4VnniMoeNetScratch::for_config(&moe_cfg, n, 4, 2);
            let mut sc_w = CpuV4W4MoeNetScratch::for_config(&moe_cfg, n, 4, 2);
            let mut df: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&dense_cfg, n);
            let mut dv: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&dense_cfg, n);
            let mut dw: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&dense_cfg, n);

            // Warm caches
            moe_fp32.eval_value_incremental(&ent, &mask, &pairs, &goal, 1, &sigs, &mut df, &mut sc_f);
            moe_vnni.eval_value_incremental(&ent, &mask, &pairs, &goal, 1, &sigs, &mut dv, &mut sc_v);
            moe_w4.eval_value_incremental(&ent, &mask, &pairs, &goal, 1, &sigs, &mut dw, &mut sc_w);

            let mut best_f = [f64::INFINITY; 4]; // full, k=1, k=2, k=4
            let mut best_v = [f64::INFINITY; 4];
            let mut best_w = [f64::INFINITY; 4];

            for _ in 0..9 {
                // Full
                let t0 = Instant::now();
                for _ in 0..iters {
                    let v = moe_fp32.eval_value_only(black_box(&ent), &mask, &pairs, &goal, &mut sc_f);
                    black_box(v.value_unit);
                }
                best_f[0] = best_f[0].min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t1 = Instant::now();
                for _ in 0..iters {
                    let v = moe_vnni.eval_value_only(black_box(&ent), &mask, &pairs, &goal, &mut sc_v);
                    black_box(v.value_unit);
                }
                best_v[0] = best_v[0].min(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t2 = Instant::now();
                for _ in 0..iters {
                    let v = moe_w4.eval_value_only(black_box(&ent), &mask, &pairs, &goal, &mut sc_w);
                    black_box(v.value_unit);
                }
                best_w[0] = best_w[0].min(t2.elapsed().as_secs_f64() * 1e6 / iters as f64);

                for (ki, &k_dirty) in [1usize, 2, 4].iter().enumerate() {
                    let slot = ki + 1;
                    let tf = Instant::now();
                    for iter in 0..iters {
                        for j in 0..k_dirty {
                            let row = (iter + j * 3) % n;
                            sigs[row] = sigs[row].wrapping_add(1);
                            ent[row * dense_cfg.entity_dim] = ((iter + j) as f32) * 0.001;
                        }
                        let v = moe_fp32.eval_value_incremental(
                            black_box(&ent),
                            &mask,
                            &pairs,
                            &goal,
                            1,
                            &sigs,
                            &mut df,
                            &mut sc_f,
                        );
                        black_box(v.value_unit);
                    }
                    best_f[slot] = best_f[slot].min(tf.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let tv = Instant::now();
                    for iter in 0..iters {
                        for j in 0..k_dirty {
                            let row = (iter + j * 3) % n;
                            sigs[row] = sigs[row].wrapping_add(1);
                            ent[row * dense_cfg.entity_dim] = ((iter + j) as f32) * 0.001;
                        }
                        let v = moe_vnni.eval_value_incremental(
                            black_box(&ent),
                            &mask,
                            &pairs,
                            &goal,
                            1,
                            &sigs,
                            &mut dv,
                            &mut sc_v,
                        );
                        black_box(v.value_unit);
                    }
                    best_v[slot] = best_v[slot].min(tv.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let tw = Instant::now();
                    for iter in 0..iters {
                        for j in 0..k_dirty {
                            let row = (iter + j * 3) % n;
                            sigs[row] = sigs[row].wrapping_add(1);
                            ent[row * dense_cfg.entity_dim] = ((iter + j) as f32) * 0.001;
                        }
                        let v = moe_w4.eval_value_incremental(
                            black_box(&ent),
                            &mask,
                            &pairs,
                            &goal,
                            1,
                            &sigs,
                            &mut dw,
                            &mut sc_w,
                        );
                        black_box(v.value_unit);
                    }
                    best_w[slot] = best_w[slot].min(tw.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }
            }

            eprintln!(
                "  N={n:2} FP32-MoE | full={:6.2} us | k=1:{:6.2} ({:.2}x) | k=2:{:6.2} ({:.2}x) | k=4:{:6.2} ({:.2}x)",
                best_f[0],
                best_f[1],
                best_f[0] / best_f[1],
                best_f[2],
                best_f[0] / best_f[2],
                best_f[3],
                best_f[0] / best_f[3],
            );
            eprintln!(
                "  N={n:2} W8-MoE   | full={:6.2} us | k=1:{:6.2} ({:.2}x) | k=2:{:6.2} ({:.2}x) | k=4:{:6.2} ({:.2}x)",
                best_v[0],
                best_v[1],
                best_v[0] / best_v[1],
                best_v[2],
                best_v[0] / best_v[2],
                best_v[3],
                best_v[0] / best_v[3],
            );
            eprintln!(
                "  N={n:2} W4-MoE   | full={:6.2} us | k=1:{:6.2} ({:.2}x) | k=2:{:6.2} ({:.2}x) | k=4:{:6.2} ({:.2}x)",
                best_w[0],
                best_w[1],
                best_w[0] / best_w[1],
                best_w[2],
                best_w[0] / best_w[2],
                best_w[3],
                best_w[0] / best_w[3],
            );
        }
    }

    #[test]
    fn wave32c_moe_prequant_residual_parity() {
        let tier = simd::active_tier();
        let backends = supported_vnni_backends();
        let mut rng = SplitMix64::new(0x32C0_1111);

        for &d in &[96usize, 128, 192] {
            let base = V4Config::for_domain(80, 64, 16, 16, d, 2, d / 32, 256, 64);
            let cfg = base.with_moe(8, 2, 128, 128);
            let fp32 = CpuV4MoeFfn::deterministic_init(&cfg, 32_900 + d as u64).expect("moe init");
            let w8_base = fp32.to_vnni();
            let w4_base = fp32.to_w4();

            let gamma: Vec<f32> = (0..d).map(|_| rng.next_f32() * 1.5 + 0.25).collect();
            let fg: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();
            let fb: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();

            for &t in &[1usize, 7, 32] {
                for &use_film in &[false, true] {
                    let h_init: Vec<f32> = (0..t * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                    let mut mask = vec![1.0f32; t];
                    if t > 3 {
                        mask[t - 1] = 0.0;
                    }

                    // Reference unfused FP32 norm2
                    let mut norm_ref = vec![0.0f32; t * d];
                    if use_film {
                        simd::rms_norm_film_batch_into(
                            tier, t, d, &h_init, &gamma, &fg, &fb, RMS_NORM_EPS, &mut norm_ref,
                        );
                    } else {
                        simd::rms_norm_batch_into(
                            tier, t, d, &h_init, &gamma, RMS_NORM_EPS, &mut norm_ref,
                        );
                    }

                    // --- W8 MoE FFN ---
                    let mut w8_unfused_h = h_init.clone();
                    let mut w8_ffn_out = vec![0.0f32; t * d];
                    let mut w8_sc = CpuV4MoeScratch::for_config(&cfg, t);
                    let w8_scalar = w8_base.clone().with_backend(VnniBackend::Scalar);
                    w8_scalar.forward(
                        &norm_ref,
                        Some(&mask),
                        &mut w8_ffn_out,
                        None,
                        &mut w8_sc,
                    );
                    simd::add_inplace(tier, &mut w8_unfused_h, &w8_ffn_out);

                    let d_pad4 = d.div_ceil(4) * 4;
                    let mut w8_ref_fused_h = Vec::new();
                    for &bk in &backends {
                        let net = w8_base.clone().with_backend(bk);
                        let mut h = h_init.clone();
                        let mut n2 = vec![0.0f32; t * d];
                        let mut u7 = vec![0u8; t * d_pad4];
                        let mut sc = vec![0.0f32; t];
                        let mut mn = vec![0.0f32; t];
                        if use_film {
                            rms_norm_film_batch_fp32_and_u7(
                                tier, bk, t, d, d_pad4, &h, &gamma, &fg, &fb, RMS_NORM_EPS,
                                &mut n2, &mut u7, &mut sc, &mut mn,
                            );
                        } else {
                            rms_norm_batch_fp32_and_u7(
                                tier, bk, t, d, d_pad4, &h, &gamma, RMS_NORM_EPS,
                                &mut n2, &mut u7, &mut sc, &mut mn,
                            );
                        }
                        net.forward_add_residual_prequant(
                            &n2,
                            &u7,
                            &sc,
                            &mn,
                            Some(&mask),
                            &mut h,
                            None,
                            &mut w8_sc,
                        );
                        if w8_ref_fused_h.is_empty() {
                            let max_diff = h
                                .iter()
                                .zip(w8_unfused_h.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert!(
                                max_diff <= 1e-5,
                                "W8 fused vs unfused max_diff={max_diff} (d={d}, t={t}, film={use_film})"
                            );
                            w8_ref_fused_h = h;
                        } else {
                            for (i, (&a, &b)) in h.iter().zip(w8_ref_fused_h.iter()).enumerate() {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "W8 cross-backend bit mismatch bk={bk:?} d={d} t={t} film={use_film} i={i}"
                                );
                            }
                        }
                    }

                    // --- W4 MoE FFN ---
                    let mut w4_unfused_h = h_init.clone();
                    let mut w4_ffn_out = vec![0.0f32; t * d];
                    let mut w4_sc = CpuV4W4MoeScratch::for_config(&cfg, t);
                    let w4_scalar = w4_base.clone().with_backend(VnniBackend::Scalar);
                    w4_scalar.forward(
                        &norm_ref,
                        Some(&mask),
                        &mut w4_ffn_out,
                        None,
                        &mut w4_sc,
                    );
                    simd::add_inplace(tier, &mut w4_unfused_h, &w4_ffn_out);

                    let d_pad32 = d.div_ceil(32) * 32;
                    let d_groups = d_pad32 / 32;
                    let mut w4_ref_fused_h = Vec::new();
                    for &bk in &backends {
                        let net = w4_base.clone().with_backend(bk);
                        let mut h = h_init.clone();
                        let mut n2 = vec![0.0f32; t * d];
                        let mut u7 = vec![0u8; t * d_pad32];
                        let mut sc = vec![0.0f32; t];
                        let mut mn = vec![0.0f32; t];
                        let mut gs = vec![0i32; t * d_groups];
                        if use_film {
                            rms_norm_film_batch_fp32_and_u7_gsum(
                                tier, bk, t, d, d_pad32, &h, &gamma, &fg, &fb, RMS_NORM_EPS,
                                &mut n2, &mut u7, &mut sc, &mut mn, &mut gs,
                            );
                        } else {
                            rms_norm_batch_fp32_and_u7_gsum(
                                tier, bk, t, d, d_pad32, &h, &gamma, RMS_NORM_EPS,
                                &mut n2, &mut u7, &mut sc, &mut mn, &mut gs,
                            );
                        }
                        net.forward_add_residual_prequant(
                            &n2,
                            &u7,
                            &sc,
                            &mn,
                            &gs,
                            Some(&mask),
                            &mut h,
                            None,
                            &mut w4_sc,
                        );
                        if w4_ref_fused_h.is_empty() {
                            let max_diff = h
                                .iter()
                                .zip(w4_unfused_h.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert!(
                                max_diff <= 1e-5,
                                "W4 fused vs unfused max_diff={max_diff} (d={d}, t={t}, film={use_film})"
                            );
                            w4_ref_fused_h = h;
                        } else {
                            for (i, (&a, &b)) in h.iter().zip(w4_ref_fused_h.iter()).enumerate() {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "W4 cross-backend bit mismatch bk={bk:?} d={d} t={t} film={use_film} i={i}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "Wave 32C isolated MoE layer fusion interleaved A/B bench: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn v4_wave32c_moe_layer_ab_bench -- --ignored --nocapture"]
    fn v4_wave32c_moe_layer_ab_bench() {
        let tier = simd::active_tier();
        let bk = active_vnni_backend();
        let dense_cfg = V4Config::tactical_192x3();
        let moe_cfg = dense_cfg.with_moe(8, 2, 128, 128);
        let d = dense_cfg.d_model;
        let d_pad4 = d.div_ceil(4) * 4;
        let d_pad32 = d.div_ceil(32) * 32;
        let d_groups = d_pad32 / 32;

        let mut fp32 = CpuV4MoeFfn::deterministic_init(&moe_cfg, 32_950).expect("moe init");
        let mut rng = SplitMix64::new(32_951);
        let cal_x: Vec<f32> = (0..128 * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let mut cal_out = vec![0.0f32; cal_x.len()];
        let mut cal_sc = CpuV4MoeScratch::for_config(&moe_cfg, 128);
        let mut cal_cnt = vec![0u64; moe_cfg.num_routed_experts];
        for _ in 0..60 {
            fp32.forward(&cal_x, None, &mut cal_out, Some(&mut cal_cnt), &mut cal_sc);
            update_routing_bias(fp32.routing_bias_mut(), &cal_cnt, 0.005);
        }
        let w8 = fp32.to_vnni();
        let w4 = fp32.to_w4();
        let gamma: Vec<f32> = (0..d).map(|_| rng.next_f32() + 0.5).collect();
        let fg: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();
        let fb: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();

        eprintln!("\n=== Wave 32C Interleaved A/B: Single MoE Layer (norm2+FiLM + MoE FFN + residual, d=192 K=8 top2 128/128) ===");
        let rounds = 11usize;
        for &(t, iters) in &[(16usize, 800usize), (32, 500), (64, 300), (256, 100)] {
            let h_init: Vec<f32> = (0..t * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mask = vec![1.0f32; t];
            let mut h_buf = vec![0.0f32; t * d];
            let mut norm2 = vec![0.0f32; t * d];
            let mut ffn_out = vec![0.0f32; t * d];
            let mut u7_w8 = vec![0u8; t * d_pad4];
            let mut u7_w4 = vec![0u8; t * d_pad32];
            let mut sc = vec![0.0f32; t];
            let mut mn = vec![0.0f32; t];
            let mut gs = vec![0i32; t * d_groups];
            let mut sc_w8 = CpuV4MoeScratch::for_config(&moe_cfg, t);
            let mut sc_w4 = CpuV4W4MoeScratch::for_config(&moe_cfg, t);

            let (mut w8_old, mut w8_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
            let (mut w4_old, mut w4_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
            for _ in 0..rounds {
                let ta = Instant::now();
                for _ in 0..iters {
                    h_buf.copy_from_slice(black_box(&h_init));
                    simd::rms_norm_film_batch_into(tier, t, d, &h_buf, &gamma, &fg, &fb, RMS_NORM_EPS, &mut norm2);
                    w8.forward(&norm2, Some(&mask), &mut ffn_out, None, &mut sc_w8);
                    simd::add_inplace(tier, &mut h_buf, &ffn_out);
                    black_box(h_buf[0]);
                }
                w8_old.push(ta.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let tb = Instant::now();
                for _ in 0..iters {
                    h_buf.copy_from_slice(black_box(&h_init));
                    rms_norm_film_batch_fp32_and_u7(
                        tier, bk, t, d, d_pad4, &h_buf, &gamma, &fg, &fb, RMS_NORM_EPS,
                        &mut norm2, &mut u7_w8, &mut sc, &mut mn,
                    );
                    w8.forward_add_residual_prequant(
                        &norm2, &u7_w8, &sc, &mn, Some(&mask), &mut h_buf, None, &mut sc_w8,
                    );
                    black_box(h_buf[0]);
                }
                w8_new.push(tb.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let tc = Instant::now();
                for _ in 0..iters {
                    h_buf.copy_from_slice(black_box(&h_init));
                    simd::rms_norm_film_batch_into(tier, t, d, &h_buf, &gamma, &fg, &fb, RMS_NORM_EPS, &mut norm2);
                    w4.forward(&norm2, Some(&mask), &mut ffn_out, None, &mut sc_w4);
                    simd::add_inplace(tier, &mut h_buf, &ffn_out);
                    black_box(h_buf[0]);
                }
                w4_old.push(tc.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let td = Instant::now();
                for _ in 0..iters {
                    h_buf.copy_from_slice(black_box(&h_init));
                    rms_norm_film_batch_fp32_and_u7_gsum(
                        tier, bk, t, d, d_pad32, &h_buf, &gamma, &fg, &fb, RMS_NORM_EPS,
                        &mut norm2, &mut u7_w4, &mut sc, &mut mn, &mut gs,
                    );
                    w4.forward_add_residual_prequant(
                        &norm2, &u7_w4, &sc, &mn, &gs, Some(&mask), &mut h_buf, None, &mut sc_w4,
                    );
                    black_box(h_buf[0]);
                }
                w4_new.push(td.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            for v in [&mut w8_old, &mut w8_new, &mut w4_old, &mut w4_new] {
                v.sort_by(|a, b| a.total_cmp(b));
            }
            eprintln!(
                "  T={t:3} W8 MoE: old={:6.2} (med {:6.2}) -> new={:6.2} (med {:6.2}) us | {:.2}x (med {:.2}x)",
                w8_old[0], w8_old[rounds / 2], w8_new[0], w8_new[rounds / 2],
                w8_old[0] / w8_new[0], w8_old[rounds / 2] / w8_new[rounds / 2],
            );
            eprintln!(
                "  T={t:3} W4 MoE: old={:6.2} (med {:6.2}) -> new={:6.2} (med {:6.2}) us | {:.2}x (med {:.2}x)",
                w4_old[0], w4_old[rounds / 2], w4_new[0], w4_new[rounds / 2],
                w4_old[0] / w4_new[0], w4_old[rounds / 2] / w4_new[rounds / 2],
            );
        }
    }

    #[test]
    fn wave40a_moe_routing_bias_flip_same_addr_clone_and_bounds() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let cfg = V4Config::student_96x2()
            .with_moe(4, 1, 64, 64)
            .with_bias_update_rate(0.01);
        let base = &cfg.base;
        let n = 8usize;
        let a = 5usize;
        let mut rng = SplitMix64::new(40_801);
        let entities: Vec<f32> = (0..n * base.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut mask = vec![1.0f32; n];
        mask[n - 1] = 0.0;
        let pair_codes: Vec<u32> = (0..n * n)
            .map(|k| (k % base.pair_lut_entries()) as u32)
            .collect();
        let goal: Vec<f32> = (0..base.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
        let actions: Vec<f32> = (0..a * base.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actor_idx: Vec<i16> = (0..a).map(|i| (i % (n - 1)) as i16).collect();
        let target_idx: Vec<i16> = (0..a).map(|i| ((i + 2) % (n - 1)) as i16).collect();
        let sigs: Vec<u64> = (0..n as u64).map(|i| 800 + i).collect();

        // --- 1. CpuV4MoeNet: routing_bias winner flip + Clone + same-address Box replacement + bounds ---
        {
            let mut net = CpuV4MoeNet::deterministic_init(cfg, 40_810).expect("moe fp32");
            let mut sc = CpuV4MoeNetScratch::for_config(&cfg, n, a, 4);
            let mut delta: Layer0DeltaCache<u64> = Layer0DeltaCache::new(base, n);
            let mut pol = vec![0.0f32; a];
            let mut q = vec![0.0f32; a];

            assert!(!net.forward_trunk_cached(10, 20, &entities, &mask, &pair_codes, &goal, &mut sc));
            assert!(net.forward_trunk_cached(10, 20, &entities, &mask, &pair_codes, &goal, &mut sc));
            let v_before = net.forward_value(&mut sc);
            net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut pol, &mut q);
            net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 20, &sigs, &mut delta, &mut sc);
            let _ = net.forward_trunk_cached(10, 20, &entities, &mask, &pair_codes, &goal, &mut sc);
            assert!(net.forward_trunk_cached(10, 20, &entities, &mask, &pair_codes, &goal, &mut sc));

            // Flip routing winners by forcing expert 3 strongly positive & others strongly negative.
            let gen_before = net.model_gen();
            let bias = net.layer_ffn_mut(0).routing_bias_mut();
            bias[0] = -50.0;
            bias[1] = -50.0;
            bias[2] = -50.0;
            bias[3] = 50.0;
            assert_ne!(net.model_gen(), gen_before);

            let mut fresh = CpuV4MoeNetScratch::for_config(&cfg, n, a, 2);
            let mut pol_ref = vec![0.0f32; a];
            let mut q_ref = vec![0.0f32; a];
            net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut fresh);
            let v_ref = net.forward_value(&mut fresh);
            net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut fresh, &mut pol_ref, &mut q_ref);
            let h_ref = fresh.v4.active_tokens().to_vec();
            assert_ne!(v_ref.value_unit.to_bits(), v_before.value_unit.to_bits());

            assert!(
                !net.forward_trunk_cached(10, 20, &entities, &mask, &pair_codes, &goal, &mut sc),
                "MoE FP32 routing_bias flip must miss TrunkCache"
            );
            assert_eq!(
                sc.v4.active_tokens().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                h_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(net.forward_value(&mut sc).value_unit.to_bits(), v_ref.value_unit.to_bits());
            net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut pol, &mut q);
            assert_eq!(
                pol.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                pol_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                q.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                q_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 20, &sigs, &mut delta, &mut sc);
            assert_eq!(
                sc.v4.active_tokens().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                h_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            // Clone & same-address replacement.
            let cloned = net.clone();
            assert_ne!(cloned.model_gen(), net.model_gen());
            let _ = net.forward_trunk_cached(10, 20, &entities, &mask, &pair_codes, &goal, &mut sc);
            assert!(!cloned.forward_trunk_cached(10, 20, &entities, &mask, &pair_codes, &goal, &mut sc));

            let mut boxed = Box::new(net);
            let addr = (&*boxed as *const CpuV4MoeNet) as usize;
            let _ = boxed.forward_trunk_cached(30, 40, &entities, &mask, &pair_codes, &goal, &mut sc);
            *boxed = CpuV4MoeNet::deterministic_init(cfg, 40_820).expect("moe fp32 b");
            assert_eq!((&*boxed as *const CpuV4MoeNet) as usize, addr);
            assert!(!boxed.forward_trunk_cached(30, 40, &entities, &mask, &pair_codes, &goal, &mut sc));

            // Malformed action length panics cleanly.
            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    boxed.forward_policy_q_into(
                        &actions[..actions.len() - 1],
                        &actor_idx,
                        &target_idx,
                        &mut sc,
                        &mut pol,
                        &mut q,
                    );
                }))
                .is_err()
            );
        }

        // --- 2. CpuV4VnniMoeNet: Clone + same-address Box replacement + bounds ---
        {
            let a_net = CpuV4MoeNet::deterministic_init(cfg, 40_830).expect("a").to_vnni();
            let b_net = CpuV4MoeNet::deterministic_init(cfg, 40_840).expect("b").to_vnni();
            let mut boxed = Box::new(a_net);
            let addr = (&*boxed as *const CpuV4VnniMoeNet) as usize;
            let mut sc = CpuV4VnniMoeNetScratch::for_config(&cfg, n, a, 4);
            let mut delta: Layer0DeltaCache<u64> = Layer0DeltaCache::new(base, n);
            let mut pol = vec![0.0f32; a];
            let mut q = vec![0.0f32; a];

            assert!(!boxed.forward_trunk_cached(50, 60, &entities, &mask, &pair_codes, &goal, &mut sc));
            let v_a = boxed.forward_value(&mut sc);
            boxed.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 60, &sigs, &mut delta, &mut sc);
            let cloned = boxed.as_ref().clone();
            assert_ne!(cloned.model_gen(), boxed.model_gen());
            let _ = boxed.forward_trunk_cached(50, 60, &entities, &mask, &pair_codes, &goal, &mut sc);
            assert!(!cloned.forward_trunk_cached(50, 60, &entities, &mask, &pair_codes, &goal, &mut sc));

            *boxed = b_net;
            assert_eq!((&*boxed as *const CpuV4VnniMoeNet) as usize, addr);

            let mut fresh = CpuV4VnniMoeNetScratch::for_config(&cfg, n, a, 2);
            boxed.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut fresh);
            let v_b = boxed.forward_value(&mut fresh);
            let h_b = fresh.vnni.v4.active_tokens().to_vec();
            assert_ne!(v_b.value_unit.to_bits(), v_a.value_unit.to_bits());

            assert!(!boxed.forward_trunk_cached(50, 60, &entities, &mask, &pair_codes, &goal, &mut sc));
            assert_eq!(boxed.forward_value(&mut sc).value_unit.to_bits(), v_b.value_unit.to_bits());
            boxed.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 60, &sigs, &mut delta, &mut sc);
            assert_eq!(
                sc.vnni.v4.active_tokens().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                h_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    boxed.forward_policy_q_into(
                        &actions[..actions.len() - 1],
                        &actor_idx,
                        &target_idx,
                        &mut sc,
                        &mut pol,
                        &mut q,
                    );
                }))
                .is_err()
            );
        }

        // --- 3. CpuV4W4MoeNet: routing_bias winner flip + Clone + same-address Box replacement + bounds ---
        {
            let mut net = CpuV4MoeNet::deterministic_init(cfg, 40_850).expect("a").to_w4();
            let mut sc = CpuV4W4MoeNetScratch::for_config(&cfg, n, a, 4);
            let mut delta: Layer0DeltaCache<u64> = Layer0DeltaCache::new(base, n);
            let mut pol = vec![0.0f32; a];
            let mut q = vec![0.0f32; a];

            assert!(!net.forward_trunk_cached(70, 80, &entities, &mask, &pair_codes, &goal, &mut sc));
            assert!(net.forward_trunk_cached(70, 80, &entities, &mask, &pair_codes, &goal, &mut sc));
            let v_before = net.forward_value(&mut sc);
            net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut pol, &mut q);
            net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 80, &sigs, &mut delta, &mut sc);
            let _ = net.forward_trunk_cached(70, 80, &entities, &mask, &pair_codes, &goal, &mut sc);
            assert!(net.forward_trunk_cached(70, 80, &entities, &mask, &pair_codes, &goal, &mut sc));

            let gen_before = net.model_gen();
            let bias = net.layer_ffn_mut(0).routing_bias_mut();
            bias[0] = -50.0;
            bias[1] = -50.0;
            bias[2] = -50.0;
            bias[3] = 50.0;
            assert_ne!(net.model_gen(), gen_before);

            let mut fresh = CpuV4W4MoeNetScratch::for_config(&cfg, n, a, 2);
            let mut pol_ref = vec![0.0f32; a];
            let mut q_ref = vec![0.0f32; a];
            net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut fresh);
            let v_ref = net.forward_value(&mut fresh);
            net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut fresh, &mut pol_ref, &mut q_ref);
            let h_ref = fresh.w4.v4.active_tokens().to_vec();
            assert_ne!(v_ref.value_unit.to_bits(), v_before.value_unit.to_bits());

            assert!(
                !net.forward_trunk_cached(70, 80, &entities, &mask, &pair_codes, &goal, &mut sc),
                "MoE W4 routing_bias flip must miss TrunkCache"
            );
            assert_eq!(
                sc.w4.v4.active_tokens().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                h_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(net.forward_value(&mut sc).value_unit.to_bits(), v_ref.value_unit.to_bits());
            net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut pol, &mut q);
            assert_eq!(
                pol.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                pol_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                q.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                q_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 80, &sigs, &mut delta, &mut sc);
            assert_eq!(
                sc.w4.v4.active_tokens().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                h_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            // Clone & same-address replacement.
            let cloned = net.clone();
            assert_ne!(cloned.model_gen(), net.model_gen());
            let _ = net.forward_trunk_cached(70, 80, &entities, &mask, &pair_codes, &goal, &mut sc);
            assert!(!cloned.forward_trunk_cached(70, 80, &entities, &mask, &pair_codes, &goal, &mut sc));

            let mut boxed = Box::new(net);
            let addr = (&*boxed as *const CpuV4W4MoeNet) as usize;
            let _ = boxed.forward_trunk_cached(90, 91, &entities, &mask, &pair_codes, &goal, &mut sc);
            *boxed = CpuV4MoeNet::deterministic_init(cfg, 40_860).expect("b").to_w4();
            assert_eq!((&*boxed as *const CpuV4W4MoeNet) as usize, addr);
            assert!(!boxed.forward_trunk_cached(90, 91, &entities, &mask, &pair_codes, &goal, &mut sc));

            assert!(
                catch_unwind(AssertUnwindSafe(|| {
                    boxed.forward_policy_q_into(
                        &actions[..actions.len() - 1],
                        &actor_idx,
                        &target_idx,
                        &mut sc,
                        &mut pol,
                        &mut q,
                    );
                }))
                .is_err()
            );
        }
    }

    #[test]
    fn wave41a_moe_ffn_and_net_reject_non_finite_and_w4_f16_scale_overflow() {
        let d = 32usize;
        let k = 4usize;
        let top_k = 2usize;
        let shared_ff = 32usize;
        let expert_ff = 32usize;
        let gamma = 0.001f32;
        let schema = 0x4141_u64;

        let tmp = std::env::temp_dir().join(format!(
            "cortex_w41a_moe_val_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);

        // 1. CpuV4MoeFfn::from_parts rejects NaN / +Inf / -Inf in router, biases, shared & routed experts.
        let rw_ok = vec![0.1f32; d * k];
        let rb_ok = vec![0.05f32; k];
        let rbias_ok = vec![0.0f32; k];
        let sh_gu_ok = vec![0.1f32; d * 2 * shared_ff];
        let sh_dn_ok = vec![0.1f32; shared_ff * d];
        let rt_gu_ok: Vec<Vec<f32>> = (0..k).map(|_| vec![0.1f32; d * 2 * expert_ff]).collect();
        let rt_dn_ok: Vec<Vec<f32>> = (0..k).map(|_| vec![0.1f32; expert_ff * d]).collect();

        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for field in 0..7 {
                let mut rw = rw_ok.clone();
                let mut rb = rb_ok.clone();
                let mut rbias = rbias_ok.clone();
                let mut sh_gu = sh_gu_ok.clone();
                let mut sh_dn = sh_dn_ok.clone();
                let mut rt_gu = rt_gu_ok.clone();
                let mut rt_dn = rt_dn_ok.clone();
                match field {
                    0 => rw[3] = bad_val,
                    1 => rb[1] = bad_val,
                    2 => rbias[2] = bad_val,
                    3 => sh_gu[7] = bad_val,
                    4 => sh_dn[5] = bad_val,
                    5 => rt_gu[2][11] = bad_val,
                    _ => rt_dn[3][9] = bad_val,
                }
                let refs: Vec<(&[f32], &[f32])> = rt_gu
                    .iter()
                    .zip(rt_dn.iter())
                    .map(|(g, dn)| (g.as_slice(), dn.as_slice()))
                    .collect();
                assert!(
                    CpuV4MoeFfn::from_parts(
                        d, k, top_k, shared_ff, expert_ff, gamma, &rw, &rb, &rbias,
                        (&sh_gu, &sh_dn), &refs,
                    )
                    .is_err(),
                    "CpuV4MoeFfn::from_parts must reject {bad_val:?} in field {field}"
                );
            }
        }

        // 2. FP32 .cbin v6 FFN loader rejects NaN/±Inf AND finite 1e6f32 W4 FP16 scale overflow without panic.
        let rt_refs_ok: Vec<(&[f32], &[f32])> = rt_gu_ok
            .iter()
            .zip(rt_dn_ok.iter())
            .map(|(g, dn)| (g.as_slice(), dn.as_slice()))
            .collect();
        let valid_ffn = CpuV4MoeFfn::from_parts(
            d, k, top_k, shared_ff, expert_ff, gamma, &rw_ok, &rb_ok, &rbias_ok,
            (&sh_gu_ok, &sh_dn_ok), &rt_refs_ok,
        )
        .expect("valid ffn");
        let ffn_path = tmp.join("valid_ffn.cbin");
        valid_ffn.save_cbin_v6(&ffn_path, schema).expect("save ffn");
        let ffn_bytes = std::fs::read(&ffn_path).expect("read ffn bytes");
        let mut cur = std::io::Cursor::new(ffn_bytes.as_slice());
        let _hdr = read_v6_moe_header_from(&mut cur).expect("ffn hdr");
        let ffn_pay_off = cur.position() as usize;

        let ffn_corrupt_path = tmp.join("corrupt_ffn.cbin");
        let ffn_f32_offsets = [
            0usize,                                                     // router_w
            d * k * 4,                                                  // router_bias
            (d * k + k) * 4,                                            // routing_bias
            (d * k + 2 * k) * 4,                                        // shared.gate_up
            (d * k + 2 * k + d * 2 * shared_ff) * 4,                    // shared.down
            (d * k + 2 * k + d * 2 * shared_ff + shared_ff * d) * 4 + 4, // routed[0].gate_up
        ];
        for &rel_off in &ffn_f32_offsets {
            for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut bytes = ffn_bytes.clone();
                let off = ffn_pay_off + rel_off;
                bytes[off..off + 4].copy_from_slice(&bad_val.to_le_bytes());
                std::fs::write(&ffn_corrupt_path, &bytes).expect("write corrupt ffn");
                assert_eq!(
                    CpuV4MoeFfn::load_cbin_v6(&ffn_corrupt_path, Some(schema))
                        .expect_err("CpuV4MoeFfn::load_cbin_v6 must reject non-finite")
                        .kind(),
                    io::ErrorKind::InvalidData
                );
                assert_eq!(
                    CpuV4VnniMoeFfn::load_cbin_v6(&ffn_corrupt_path, Some(schema))
                        .expect_err("CpuV4VnniMoeFfn::load_cbin_v6 must reject non-finite")
                        .kind(),
                    io::ErrorKind::InvalidData
                );
                assert_eq!(
                    CpuV4W4MoeFfn::load_cbin_v6(&ffn_corrupt_path, Some(schema))
                        .expect_err("CpuV4W4MoeFfn::load_cbin_v6 must reject non-finite")
                        .kind(),
                    io::ErrorKind::InvalidData
                );
            }
        }

        // Finite 1e6f32 expert weight -> valid FP32 FFN, but fallible W4 conversion & load return Err with 0 panic.
        for expert_case in 0..2 {
            let mut sh_gu = sh_gu_ok.clone();
            let mut rt_gu = rt_gu_ok.clone();
            if expert_case == 0 {
                sh_gu[3] = 1e6f32;
            } else {
                rt_gu[1][9] = 1e6f32;
            }
            let refs: Vec<(&[f32], &[f32])> = rt_gu
                .iter()
                .zip(rt_dn_ok.iter())
                .map(|(g, dn)| (g.as_slice(), dn.as_slice()))
                .collect();
            let big_ffn = CpuV4MoeFfn::from_parts(
                d, k, top_k, shared_ff, expert_ff, gamma, &rw_ok, &rb_ok, &rbias_ok,
                (&sh_gu, &sh_dn_ok), &refs,
            )
            .expect("finite 1e6 FP32 FFN is valid");
            assert!(CpuV4W4MoeFfn::try_from_fp32(&big_ffn).is_err());
            assert!(big_ffn.try_to_w4().is_err());
            let big_ffn_path = tmp.join(format!("big_ffn_{expert_case}.cbin"));
            big_ffn.save_cbin_v6(&big_ffn_path, schema).expect("save big ffn");
            let err = CpuV4W4MoeFfn::load_cbin_v6(&big_ffn_path, Some(schema))
                .expect_err("CpuV4W4MoeFfn::load_cbin_v6 must reject FP16 scale overflow");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }

        // 3. Full-model v6 native W4 .cbin: valid roundtrip stays bit-identical, while corrupting any
        //    FP32 remainder or per-layer router/bias field with NaN/±Inf returns Err(InvalidData).
        let base_cfg = V4Config::student_96x2().with_smolgen(true);
        let cfg = base_cfg.with_moe(4, 2, 64, 48);
        let fp_net = CpuV4MoeNet::deterministic_init(cfg, 41_310).expect("fp moe net");
        let w4_net = fp_net.try_to_w4().expect("valid try_to_w4");
        let w4_path = tmp.join("valid_w4_moe_net.cbin");
        w4_net.save_cbin_v6_w4(&w4_path).expect("save valid w4 moe net");
        let w4_bytes = std::fs::read(&w4_path).expect("read valid w4 moe bytes");

        let reloaded = CpuV4W4MoeNet::load_cbin_v6(&w4_path, Some(base_cfg.schema_hash))
            .expect("reload valid w4 moe net");
        let mut sc_a = CpuV4W4MoeNetScratch::for_config(&cfg, 4, 2, 2);
        let mut sc_b = CpuV4W4MoeNetScratch::for_config(&cfg, 4, 2, 2);
        let entities = vec![0.25f32; 4 * base_cfg.entity_dim];
        let mask = vec![1.0f32; 4];
        let pair_codes = vec![0u32; 16];
        let goal = vec![0.1f32; base_cfg.goal_dim];
        w4_net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_a);
        reloaded.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_b);
        assert_eq!(
            w4_net.forward_value(&mut sc_a).value_unit.to_bits(),
            reloaded.forward_value(&mut sc_b).value_unit.to_bits()
        );
        let resave_path = tmp.join("resave_w4_moe_net.cbin");
        reloaded.save_cbin_v6_w4(&resave_path).expect("resave");
        assert_eq!(std::fs::read(&resave_path).expect("read resave"), w4_bytes);

        // Locate FP32 remainder & layer-0 router FP32 offsets dynamically from the header.
        let mut cur = std::io::Cursor::new(w4_bytes.as_slice());
        let _mhdr = read_v6_moe_net_header_from(&mut cur).expect("v6 w4 moe hdr");
        let rem_off = cur.position() as usize;
        let md = base_cfg.d_model;
        let d_pol = base_cfg.d_pol;
        let val_out = base_cfg.val_out_dim();
        let lh_pb = base_cfg.n_layers * base_cfg.n_heads * base_cfg.pair_buckets;
        let sg_out = 2 * base_cfg.n_heads;
        let rem_f32_len = cbin_v6_w4_moe_net_fp32_remainder_len(&cfg).expect("rem len");
        let idx_film_b = 2 * lh_pb;
        let idx_l0_norm1 = idx_film_b + base_cfg.film_out_dim();
        let idx_l0_sg_w = idx_l0_norm1 + 2 * md;
        let idx_final_norm = idx_l0_norm1 + base_cfg.n_layers * (2 * md + md * sg_out + sg_out);
        let idx_val_fc2_w = idx_final_norm + 2 * md;
        let idx_pol_fc2_b = idx_val_fc2_w + md * val_out + val_out + 3 * d_pol + 2 * d_pol;
        assert_eq!(idx_pol_fc2_b + 2, rem_f32_len);

        // Compute exact byte offset of layer 0's W4 FFN router_w / router_bias / routing_bias.
        let trunk_w4_bytes = w4_matrix_wire_bytes(base_cfg.entity_dim, md).unwrap()
            + w4_matrix_wire_bytes(base_cfg.goal_dim, base_cfg.film_out_dim()).unwrap()
            + w4_matrix_wire_bytes(md, md).unwrap()
            + w4_matrix_wire_bytes(base_cfg.action_dim, d_pol).unwrap()
            + w4_matrix_wire_bytes(md, 4 * d_pol).unwrap()
            + w4_matrix_wire_bytes(d_pol, d_pol).unwrap()
            + w4_matrix_wire_bytes(d_pol, d_pol).unwrap();
        let layer0_router_off = rem_off
            + rem_f32_len * 4
            + trunk_w4_bytes as usize
            + 4
            + w4_matrix_wire_bytes(md, 3 * md).unwrap() as usize
            + w4_matrix_wire_bytes(md, md).unwrap() as usize;
        let mk = cfg.num_routed_experts;
        let corrupt_byte_offsets = [
            rem_off,                                        // pair_table
            rem_off + lh_pb * 4,                            // pair_table_dyn
            rem_off + idx_film_b * 4,                       // film_b
            rem_off + idx_l0_norm1 * 4,                     // norm1
            rem_off + idx_l0_sg_w * 4,                      // smolgen_w
            rem_off + idx_final_norm * 4,                   // final_norm
            rem_off + idx_val_fc2_w * 4,                    // val_fc2_w
            rem_off + idx_pol_fc2_b * 4,                    // pol_fc2_b[0]
            rem_off + (idx_pol_fc2_b + 1) * 4,              // pol_fc2_b[1]
            layer0_router_off,                              // layer0 router_w
            layer0_router_off + md * mk * 4,                // layer0 router_bias
            layer0_router_off + (md * mk + mk) * 4,         // layer0 routing_bias
        ];

        let bad_w4_moe_path = tmp.join("corrupt_w4_moe_net.cbin");
        for &off in &corrupt_byte_offsets {
            for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut bytes = w4_bytes.clone();
                bytes[off..off + 4].copy_from_slice(&bad_val.to_le_bytes());
                std::fs::write(&bad_w4_moe_path, &bytes).expect("write corrupt w4 moe");
                let err = load_cbin_v6_w4_moe_net(&bad_w4_moe_path, Some(base_cfg.schema_hash))
                    .expect_err("load_cbin_v6_w4_moe_net must reject non-finite FP32");
                assert_eq!(err.kind(), io::ErrorKind::InvalidData);
                let err2 = CpuV4W4MoeNet::load_cbin_v6(&bad_w4_moe_path, Some(base_cfg.schema_hash))
                    .expect_err("CpuV4W4MoeNet::load_cbin_v6 must reject non-finite FP32");
                assert_eq!(err2.kind(), io::ErrorKind::InvalidData);
            }
        }

        // 4. Finite 1e6f32 FP16 scale overflow in full-model W4 MoE trunk OR expert -> Err / InvalidData, 0 panic!
        let trunk_layout = V4MoeTrunkLayout::compute(&base_cfg);
        for &(tag, off) in &[
            ("enc_proj", trunk_layout.enc_proj.w_off),
            ("qkv", trunk_layout.layers[0].qkv.w_off),
            ("pol_k", trunk_layout.pol_k.w_off),
            ("val_fc1", trunk_layout.val_fc1.w_off),
        ] {
            let mut bad_trunk = fp_net.trunk_weights.clone();
            bad_trunk[off + 3] = 1e6f32;
            let w4_ffns: Vec<CpuV4W4MoeFfn> = fp_net
                .layers
                .iter()
                .map(|l| l.ffn.try_to_w4().expect("ffn w4"))
                .collect();
            assert!(
                CpuV4W4MoeNet::from_parts(cfg, &bad_trunk, w4_ffns).is_err(),
                "CpuV4W4MoeNet::from_parts must reject FP16 scale overflow in {tag}"
            );

            let fp_ffns: Vec<CpuV4MoeFfn> = fp_net.layers.iter().map(|l| l.ffn.clone()).collect();
            let big_fp_net = CpuV4MoeNet::from_parts(cfg, bad_trunk, fp_ffns)
                .expect("finite 1e6 FP32 MoE net is valid");
            assert!(CpuV4W4MoeNet::try_from_fp32(&big_fp_net).is_err());
            assert!(big_fp_net.try_to_w4().is_err());

            if tag == "pol_k" {
                let fp32_moe_path = tmp.join("overflow_fp32_moe.cbin");
                big_fp_net.save_cbin_v6(&fp32_moe_path).expect("save big fp32 moe");
                let err = CpuV4W4MoeNet::load_cbin_v6(&fp32_moe_path, Some(base_cfg.schema_hash))
                    .expect_err("CpuV4W4MoeNet::load_cbin_v6 must reject FP16 scale overflow from FP32 v6");
                assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            }
        }

        // Also test finite 1e6f32 FP16 scale overflow inside a layer FFN expert of a full-model FP32 .cbin v6.
        {
            let mut big_ffns: Vec<CpuV4MoeFfn> = fp_net.layers.iter().map(|l| l.ffn.clone()).collect();
            let rw = vec![0.1f32; md * mk];
            let rb = vec![0.05f32; mk];
            let rbias = vec![0.0f32; mk];
            let mut sh_gu = vec![0.1f32; md * 2 * cfg.shared_d_ff];
            let sh_dn = vec![0.1f32; cfg.shared_d_ff * md];
            let rt_gu: Vec<Vec<f32>> = (0..mk).map(|_| vec![0.1f32; md * 2 * cfg.expert_d_ff]).collect();
            let rt_dn: Vec<Vec<f32>> = (0..mk).map(|_| vec![0.1f32; cfg.expert_d_ff * md]).collect();
            sh_gu[1] = 1e6f32;
            let refs: Vec<(&[f32], &[f32])> = rt_gu
                .iter()
                .zip(rt_dn.iter())
                .map(|(g, dn)| (g.as_slice(), dn.as_slice()))
                .collect();
            big_ffns[0] = CpuV4MoeFfn::from_parts(
                md, mk, cfg.top_k, cfg.shared_d_ff, cfg.expert_d_ff, cfg.bias_update_rate,
                &rw, &rb, &rbias, (&sh_gu, &sh_dn), &refs,
            )
            .expect("valid FP32 FFN with 1e6");
            let big_expert_net = CpuV4MoeNet::from_parts(cfg, fp_net.trunk_weights.clone(), big_ffns)
                .expect("valid FP32 MoE net with 1e6 expert");
            assert!(CpuV4W4MoeNet::try_from_fp32(&big_expert_net).is_err());
            let fp32_exp_path = tmp.join("overflow_fp32_moe_expert.cbin");
            big_expert_net.save_cbin_v6(&fp32_exp_path).expect("save big expert moe");
            let err = CpuV4W4MoeNet::load_cbin_v6(&fp32_exp_path, Some(base_cfg.schema_hash))
                .expect_err("CpuV4W4MoeNet::load_cbin_v6 must reject expert FP16 scale overflow");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn wave45c_moe_isa_setters_validate_supported_and_reject_unsupported() {
        let base_cfg =
            V4Config::for_domain(8, 6, 4, crate::PAIR_BUCKETS_TACTICAL, 32, 1, 2, 32, 16);
        let cfg = base_cfg.with_moe(4, 2, 32, 32);
        let fp_net = CpuV4MoeNet::deterministic_init(cfg, 45_101).expect("init fp32 moe net");
        let w8_net = fp_net.to_vnni();
        let w4_net = fp_net.to_w4();
        let fp_ffn = fp_net.layer_ffn(0).clone();
        let w8_ffn = fp_ffn.to_vnni();
        let w4_ffn = fp_ffn.to_w4();

        // 1. Every SimdTier: supported passes on all 6 fp32_tier/tier setters; unsupported panics.
        for tier in [SimdTier::Scalar, SimdTier::Avx2, SimdTier::Avx512] {
            let ok = tier.is_supported_on_host();
            let check = |res: std::thread::Result<SimdTier>, label: &str| {
                if ok {
                    assert_eq!(res.expect(label), tier, "{label}");
                } else {
                    assert!(res.is_err(), "{label} must panic on unsupported {tier:?}");
                }
            };
            check(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    fp_ffn.clone().with_tier(tier).tier()
                })),
                "CpuV4MoeFfn::with_tier",
            );
            check(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    w8_ffn.clone().with_fp32_tier(tier).fp32_tier()
                })),
                "CpuV4VnniMoeFfn::with_fp32_tier",
            );
            check(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    w4_ffn.clone().with_fp32_tier(tier).fp32_tier()
                })),
                "CpuV4W4MoeFfn::with_fp32_tier",
            );
            check(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    fp_net.clone().with_tier(tier).tier()
                })),
                "CpuV4MoeNet::with_tier",
            );
            check(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    w8_net.clone().with_fp32_tier(tier).fp32_tier()
                })),
                "CpuV4VnniMoeNet::with_fp32_tier",
            );
            check(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    w4_net.clone().with_fp32_tier(tier).fp32_tier()
                })),
                "CpuV4W4MoeNet::with_fp32_tier",
            );
        }

        // 2. Every VnniBackend: supported passes on all 4 backend setters; unsupported panics.
        for backend in [
            VnniBackend::Scalar,
            VnniBackend::Avx2,
            VnniBackend::AvxVnni,
            VnniBackend::Avx512Vnni,
        ] {
            let ok = backend.is_supported_on_host();
            let check = |res: std::thread::Result<VnniBackend>, label: &str| {
                if ok {
                    assert_eq!(res.expect(label), backend, "{label}");
                } else {
                    assert!(res.is_err(), "{label} must panic on unsupported {backend:?}");
                }
            };
            check(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    w8_ffn.clone().with_backend(backend).backend()
                })),
                "CpuV4VnniMoeFfn::with_backend",
            );
            check(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    w4_ffn.clone().with_backend(backend).backend()
                })),
                "CpuV4W4MoeFfn::with_backend",
            );
            check(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    w8_net.clone().with_backend(backend).backend()
                })),
                "CpuV4VnniMoeNet::with_backend",
            );
            check(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    w4_net.clone().with_backend(backend).backend()
                })),
                "CpuV4W4MoeNet::with_backend",
            );
        }
    }

    #[test]
    fn wave45c_moe_w8_fallible_quantization_rejects_overflow_2e38() {
        let base_cfg =
            V4Config::for_domain(8, 6, 4, crate::PAIR_BUCKETS_TACTICAL, 32, 1, 2, 32, 16);
        let cfg = base_cfg.with_moe(4, 2, 32, 32);
        let d = base_cfg.d_model;
        let k = cfg.num_routed_experts;
        let fp_net = CpuV4MoeNet::deterministic_init(cfg, 45_202).expect("init fp32 moe net");

        let tmp = std::env::temp_dir().join(format!(
            "cortex_wave45c_w8_overflow_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);

        // 1. Finite 2e38 weights inside an expert column cause W8 `w_sum_scaled` FP32 overflow:
        //    must return clean Err(InvalidData) instead of panicking in FFN & full-net loaders!
        let rw = vec![0.1f32; d * k];
        let rb = vec![0.05f32; k];
        let rbias = vec![0.0f32; k];
        let mut sh_gu = vec![0.1f32; d * 2 * cfg.shared_d_ff];
        for row in 0..4 {
            sh_gu[row * (2 * cfg.shared_d_ff)] = 2e38f32;
        }
        let sh_dn = vec![0.1f32; cfg.shared_d_ff * d];
        let rt_gu: Vec<Vec<f32>> = (0..k).map(|_| vec![0.1f32; d * 2 * cfg.expert_d_ff]).collect();
        let rt_dn: Vec<Vec<f32>> = (0..k).map(|_| vec![0.1f32; cfg.expert_d_ff * d]).collect();
        let refs: Vec<(&[f32], &[f32])> = rt_gu
            .iter()
            .zip(rt_dn.iter())
            .map(|(g, dn)| (g.as_slice(), dn.as_slice()))
            .collect();
        let big_ffn = CpuV4MoeFfn::from_parts(
            d,
            k,
            cfg.top_k,
            cfg.shared_d_ff,
            cfg.expert_d_ff,
            cfg.bias_update_rate,
            &rw,
            &rb,
            &rbias,
            (&sh_gu, &sh_dn),
            &refs,
        )
        .expect("valid FP32 FFN with finite 2e38");

        assert!(
            CpuV4VnniMoeFfn::try_from_fp32(&big_ffn).is_err(),
            "CpuV4VnniMoeFfn::try_from_fp32 must reject finite 2e38 W8 overflow"
        );
        let ffn_path = tmp.join("overflow_w8_ffn.cbin");
        big_ffn
            .save_cbin_v6(&ffn_path, base_cfg.schema_hash)
            .expect("save big ffn");
        let err_ffn = CpuV4VnniMoeFfn::load_cbin_v6(&ffn_path, Some(base_cfg.schema_hash))
            .expect_err("CpuV4VnniMoeFfn::load_cbin_v6 must return Err(InvalidData) on 2e38");
        assert_eq!(err_ffn.kind(), io::ErrorKind::InvalidData);

        let big_exp_net = CpuV4MoeNet::from_parts(cfg, fp_net.trunk_weights.clone(), vec![big_ffn])
            .expect("valid FP32 MoE net with 2e38 expert");
        assert!(CpuV4VnniMoeNet::try_from_fp32(&big_exp_net).is_err());
        let exp_net_path = tmp.join("overflow_w8_exp_net.cbin");
        big_exp_net
            .save_cbin_v6(&exp_net_path)
            .expect("save big exp net");
        let err_exp_net = CpuV4VnniMoeNet::load_cbin_v6(&exp_net_path, Some(base_cfg.schema_hash))
            .expect_err("load_cbin_v6_vnni_moe_net must return Err(InvalidData) on 2e38 expert");
        assert_eq!(err_exp_net.kind(), io::ErrorKind::InvalidData);

        // 2. Finite 2e38 weights inside trunk (enc_proj & pol_k concat4) in from_parts & loader!
        let layout = V4MoeTrunkLayout::compute(&base_cfg);
        for (tag, off, stride) in [
            ("enc_proj", layout.enc_proj.w_off, layout.enc_proj.d_out),
            ("pol_k", layout.pol_k.w_off, base_cfg.d_pol),
        ] {
            let mut big_trunk = fp_net.trunk_weights.clone();
            for row in 0..4 {
                big_trunk[off + row * stride] = 2e38f32;
            }
            let clean_vnni_ffns: Vec<CpuV4VnniMoeFfn> =
                fp_net.layers.iter().map(|l| l.ffn.to_vnni()).collect();
            assert!(
                CpuV4VnniMoeNet::from_parts(cfg, &big_trunk, clean_vnni_ffns).is_err(),
                "CpuV4VnniMoeNet::from_parts must reject finite 2e38 W8 overflow in {tag}"
            );
            let big_trunk_net = CpuV4MoeNet::from_parts(
                cfg,
                big_trunk,
                fp_net.layers.iter().map(|l| l.ffn.clone()).collect(),
            )
            .expect("valid FP32 MoE net with 2e38 trunk");
            let trunk_net_path = tmp.join(format!("overflow_w8_trunk_{tag}.cbin"));
            big_trunk_net
                .save_cbin_v6(&trunk_net_path)
                .expect("save big trunk net");
            let err_trunk =
                CpuV4VnniMoeNet::load_cbin_v6(&trunk_net_path, Some(base_cfg.schema_hash))
                    .expect_err("load_cbin_v6_vnni_moe_net must return Err(InvalidData) on 2e38 trunk");
            assert_eq!(err_trunk.kind(), io::ErrorKind::InvalidData);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
