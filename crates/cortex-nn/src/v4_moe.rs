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

use crate::math::sigmoid_f32;
use crate::simd::{self, AlignedBuf, SimdTier};
use crate::v4_config::V4Config;
use crate::v4_vnni::{
    PackedI8Matrix, VnniBackend, active_vnni_backend, gemm_w8u7, quantize_activations_u7,
    swiglu_batch_u7,
};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub const CBIN_V6_MOE_MAGIC: [u8; 4] = *b"CBIN";
pub const CBIN_V6_MOE_VERSION: u32 = 6;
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

    /// Quantizes this FP32 MoE FFN into a single-representation `CpuV4VnniMoeFfn` (`W8/u7` experts + FP32 router).
    pub fn to_vnni(&self) -> CpuV4VnniMoeFfn {
        CpuV4VnniMoeFfn::from_fp32(self)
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

            // Gather assigned tokens into contiguous `expert_in[cnt, d]`
            let ein = &mut scratch.expert_in[..cnt * d];
            for (i, &tok) in toks.iter().enumerate() {
                let s = (tok as usize) * d;
                ein[i * d..(i + 1) * d].copy_from_slice(&x[s..s + d]);
            }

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

        let write_f32s = |w: &mut BufWriter<File>, vals: &[f32]| -> io::Result<()> {
            for &v in vals {
                w.write_all(&v.to_le_bytes())?;
            }
            Ok(())
        };

        let router_w = unpack_router_w(self.router_w.as_slice(), d, k, self.k_pad16);
        write_f32s(&mut w, &router_w)?;
        write_f32s(&mut w, &self.router_bias.as_slice()[..k])?;
        write_f32s(&mut w, &self.routing_bias)?;

        let shared_gu = unpack_matrix_o64(self.shared.gate_up_w.as_slice(), d, 2 * self.shared_d_ff);
        let shared_dn = unpack_matrix_o64(self.shared.down_w.as_slice(), self.shared_d_ff, d);
        write_f32s(&mut w, &shared_gu)?;
        write_f32s(&mut w, &shared_dn)?;

        for (e, expert) in self.routed.iter().enumerate() {
            w.write_all(&(e as u32).to_le_bytes())?;
            let gu = unpack_matrix_o64(expert.gate_up_w.as_slice(), d, 2 * self.expert_d_ff);
            let dn = unpack_matrix_o64(expert.down_w.as_slice(), self.expert_d_ff, d);
            write_f32s(&mut w, &gu)?;
            write_f32s(&mut w, &dn)?;
        }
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

        let read_f32s = |r: &mut BufReader<File>, count: usize| -> io::Result<Vec<f32>> {
            let mut raw = vec![0u8; count * 4];
            r.read_exact(&mut raw)?;
            let mut out = Vec::with_capacity(count);
            for &chunk in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
            Ok(out)
        };

        let d = hdr.d_model as usize;
        let k = hdr.num_routed_experts as usize;
        let top_k = hdr.top_k as usize;
        let shared_d_ff = hdr.shared_d_ff as usize;
        let expert_d_ff = hdr.expert_d_ff as usize;

        let router_w = read_f32s(&mut r, d * k)?;
        let router_bias = read_f32s(&mut r, k)?;
        let routing_bias = read_f32s(&mut r, k)?;
        let shared_gu = read_f32s(&mut r, d * 2 * shared_d_ff)?;
        let shared_dn = read_f32s(&mut r, shared_d_ff * d)?;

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
            let gu = read_f32s(&mut r, d * 2 * expert_d_ff)?;
            let dn = read_f32s(&mut r, expert_d_ff * d)?;
            routed_vecs.push((gu, dn));
        }

        let mut extra = [0u8; 1];
        if r.read(&mut extra)? != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected trailing bytes after .cbin v6 MoE payload",
            ));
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
            hdr.bias_update_rate,
            &router_w,
            &router_bias,
            &routing_bias,
            (&shared_gu, &shared_dn),
            &routed_refs,
        )
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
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
    /// Quantizes a `CpuV4MoeFfn` into `W8/u7` packed expert panels while keeping the router FP32.
    pub fn from_fp32(src: &CpuV4MoeFfn) -> Self {
        let d = src.d_model;
        let shared_gu = unpack_matrix_o64(src.shared.gate_up_w.as_slice(), d, 2 * src.shared_d_ff);
        let shared_dn = unpack_matrix_o64(src.shared.down_w.as_slice(), src.shared_d_ff, d);
        let shared = PackedVnniExpert {
            gate_up: PackedI8Matrix::from_f32(&shared_gu, d, 2 * src.shared_d_ff),
            down: PackedI8Matrix::from_f32(&shared_dn, src.shared_d_ff, d),
        };
        let routed = src
            .routed
            .iter()
            .map(|e| {
                let gu = unpack_matrix_o64(e.gate_up_w.as_slice(), d, 2 * src.expert_d_ff);
                let dn = unpack_matrix_o64(e.down_w.as_slice(), src.expert_d_ff, d);
                PackedVnniExpert {
                    gate_up: PackedI8Matrix::from_f32(&gu, d, 2 * src.expert_d_ff),
                    down: PackedI8Matrix::from_f32(&dn, src.expert_d_ff, d),
                }
            })
            .collect();

        Self {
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
        }
    }

    /// Loads a `.cbin` v6 MoE checkpoint and quantizes expert weights straight to `W8/u7`.
    pub fn load_cbin_v6(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        let fp32 = CpuV4MoeFfn::load_cbin_v6(path, expected_schema_hash)?;
        Ok(Self::from_fp32(&fp32))
    }

    #[inline]
    pub fn with_backend(mut self, backend: VnniBackend) -> Self {
        self.backend = backend;
        self
    }

    #[inline]
    pub const fn backend(&self) -> VnniBackend {
        self.backend
    }

    #[inline]
    pub fn with_fp32_tier(mut self, tier: SimdTier) -> Self {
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

            // Gather pre-quantized u7 rows + (scale, min) into contiguous buffers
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
}
