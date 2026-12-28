//! Architecture-tuned SIMD kernels (Zen-5 AVX-512F+FMA, AVX2+FMA, portable scalar fallback)
//! supporting arbitrary `ModelConfig` dimensions where `d_out_pad % 16 == 0`.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::config::LAYER_NORM_EPS;
use crate::math::{gelu_f32, silu_f32};

/// 64-byte aligned f32 storage (cache-line & AVX-512 aligned) with zero unsafe allocation.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Align64(pub [f32; 16]);

#[derive(Debug, Clone)]
pub(crate) struct AlignedBuf {
    blocks: Vec<Align64>,
}

impl AlignedBuf {
    pub(crate) fn from_slice_padded(src: &[f32]) -> Self {
        let n_blocks = src.len().div_ceil(16);
        let mut blocks = vec![Align64([0.0; 16]); n_blocks];
        let dst = Self::blocks_as_mut_slice(&mut blocks);
        dst[..src.len()].copy_from_slice(src);
        Self { blocks }
    }

    pub(crate) fn zeros(len: usize) -> Self {
        let n_blocks = len.div_ceil(16);
        Self {
            blocks: vec![Align64([0.0; 16]); n_blocks],
        }
    }

    pub(crate) fn copy_from_slice_padded(&mut self, src: &[f32]) {
        let dst = self.as_mut_slice();
        debug_assert!(src.len() <= dst.len());
        dst[..src.len()].copy_from_slice(src);
        dst[src.len()..].fill(0.0);
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[f32] {
        // SAFETY: Align64 is #[repr(C, align(64))] wrapping [f32; 16] with no padding.
        unsafe {
            core::slice::from_raw_parts(
                self.blocks.as_ptr().cast::<f32>(),
                self.blocks.len() * 16,
            )
        }
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [f32] {
        Self::blocks_as_mut_slice(&mut self.blocks)
    }

    #[inline]
    fn blocks_as_mut_slice(blocks: &mut [Align64]) -> &mut [f32] {
        // SAFETY: Align64 is #[repr(C, align(64))] wrapping [f32; 16] with no padding.
        unsafe {
            core::slice::from_raw_parts_mut(
                blocks.as_mut_ptr().cast::<f32>(),
                blocks.len() * 16,
            )
        }
    }
}

/// Number of `f32` elements required to store a `[d_in, d_out]` matrix packed as `[O/64, K, 64]`.
#[inline]
pub(crate) const fn pack_o64_len(d_in: usize, d_out: usize) -> usize {
    d_out.div_ceil(64) * 64 * d_in
}

/// Repacks a row-major `[d_in, d_out]` matrix into contiguous `[O/64, K, 64]` panels in-place
/// (zero-padding trailing columns when `d_out % 64 != 0`).
pub(crate) fn pack_matrix_o64_into(src: &[f32], d_in: usize, d_out: usize, dst: &mut [f32]) {
    let n_panels = d_out.div_ceil(64);
    let panel_elems = d_in * 64;
    debug_assert_eq!(src.len(), d_in * d_out);
    debug_assert!(dst.len() >= n_panels * panel_elems);
    for p in 0..n_panels {
        let col = p * 64;
        let valid = (d_out - col).min(64);
        let p_dst = &mut dst[p * panel_elems..(p + 1) * panel_elems];
        if valid == 64 {
            for k in 0..d_in {
                let s = k * d_out + col;
                let d = k * 64;
                p_dst[d..d + 64].copy_from_slice(&src[s..s + 64]);
            }
        } else {
            for k in 0..d_in {
                let s = k * d_out + col;
                let d = k * 64;
                p_dst[d..d + valid].copy_from_slice(&src[s..s + valid]);
                p_dst[d + valid..d + 64].fill(0.0);
            }
        }
    }
}

/// Packs a row-major `[d_in, d_out]` matrix into a 64-byte aligned `[O/64, K, 64]` buffer.
pub(crate) fn pack_matrix_o64(src: &[f32], d_in: usize, d_out: usize) -> AlignedBuf {
    let mut dst = AlignedBuf::zeros(pack_o64_len(d_in, d_out));
    pack_matrix_o64_into(src, d_in, d_out, dst.as_mut_slice());
    dst
}

/// Active CPU SIMD tier detected at compile time (`-C target-cpu=native`) or runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdTier {
    Avx512,
    Avx2,
    Scalar,
}

impl SimdTier {
    pub const fn name(self) -> &'static str {
        match self {
            SimdTier::Avx512 => "AVX-512F+FMA",
            SimdTier::Avx2 => "AVX2+FMA",
            SimdTier::Scalar => "Scalar",
        }
    }
}

#[inline]
pub fn active_tier() -> SimdTier {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "fma"
    ))]
    {
        SimdTier::Avx512
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx512f", target_feature = "fma"))
    ))]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            SimdTier::Avx512
        } else if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            SimdTier::Avx2
        } else {
            SimdTier::Scalar
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        SimdTier::Scalar
    }
}

// ---------------------------------------------------------------------------
// Public dispatch entrypoints (all require d_out % 16 == 0)
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn gemv_pad16(
    tier: SimdTier,
    input: &[f32],
    w: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    let d_out = out.len();
    debug_assert_eq!(d_out % 16, 0);
    debug_assert!(w.len() >= input.len() * d_out && b.len() >= d_out);
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::gemv_pad16(input, w, b, out) },
        SimdTier::Avx2 => unsafe { avx2::gemv_pad16(input, w, b, out) },
        SimdTier::Scalar => scalar::gemv_pad16(input, w, b, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::gemv_pad16(input, w, b, out);
    }
}

#[inline]
pub(crate) fn gemv_add_scaled_pad16(
    tier: SimdTier,
    input: &[f32],
    w: &[f32],
    b: &[f32],
    scale: f32,
    acc_out: &mut [f32],
) {
    let d_out = acc_out.len();
    debug_assert_eq!(d_out % 16, 0);
    debug_assert!(w.len() >= input.len() * d_out && b.len() >= d_out);
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::gemv_add_scaled_pad16(input, w, b, scale, acc_out)
        },
        SimdTier::Avx2 => unsafe { avx2::gemv_add_scaled_pad16(input, w, b, scale, acc_out) },
        SimdTier::Scalar => scalar::gemv_add_scaled_pad16(input, w, b, scale, acc_out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::gemv_add_scaled_pad16(input, w, b, scale, acc_out);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_tiled_pad16(
    tier: SimdTier,
    n: usize,
    d_in: usize,
    d_out: usize,
    inputs: &[f32],
    w: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    debug_assert!(inputs.len() >= n * d_in && w.len() >= d_in * d_out && b.len() >= d_out);
    debug_assert!(out.len() >= n * d_out);
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::gemm_tiled_pad16(n, d_in, d_out, inputs, w, b, out)
        },
        SimdTier::Avx2 => unsafe { avx2::gemm_tiled_pad16(n, d_in, d_out, inputs, w, b, out) },
        SimdTier::Scalar => scalar::gemm_tiled_pad16(n, d_in, d_out, inputs, w, b, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::gemm_tiled_pad16(n, d_in, d_out, inputs, w, b, out);
    }
}

/// Contiguous packed `[O/64, K, 64]` GEMM: `out[n, d_out] = inputs[n, d_in] @ w_packed + b[d_out]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_packed64(
    tier: SimdTier,
    n: usize,
    d_in: usize,
    d_out: usize,
    inputs: &[f32],
    w_packed: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    debug_assert!(inputs.len() >= n * d_in && b.len() >= d_out && out.len() >= n * d_out);
    debug_assert!(w_packed.len() >= pack_o64_len(d_in, d_out));
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::gemm_packed64(n, d_in, d_out, inputs, w_packed, b, out)
        },
        SimdTier::Avx2 => unsafe {
            avx2::gemm_packed64(n, d_in, d_out, inputs, w_packed, b, out)
        },
        SimdTier::Scalar => scalar::gemm_packed64(n, d_in, d_out, inputs, w_packed, b, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::gemm_packed64(n, d_in, d_out, inputs, w_packed, b, out);
    }
}

/// Fused batched action prior scoring:
/// `out[a] = b2 + dot(gelu(prior_base + actions[a] @ w_act), w2)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn score_priors_batch(
    tier: SimdTier,
    n_actions: usize,
    action_dim: usize,
    d_model: usize,
    actions_flat: &[f32],
    w_act: &[f32],
    prior_base: &[f32],
    w2: &[f32],
    b2: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(d_model % 16, 0);
    debug_assert!(actions_flat.len() >= n_actions * action_dim);
    debug_assert!(w_act.len() >= action_dim * d_model);
    debug_assert!(prior_base.len() >= d_model && w2.len() >= d_model && out.len() >= n_actions);
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::score_priors_batch(
                n_actions,
                action_dim,
                d_model,
                actions_flat,
                w_act,
                prior_base,
                w2,
                b2,
                out,
            )
        },
        SimdTier::Avx2 => unsafe {
            avx2::score_priors_batch(
                n_actions,
                action_dim,
                d_model,
                actions_flat,
                w_act,
                prior_base,
                w2,
                b2,
                out,
            )
        },
        SimdTier::Scalar => scalar::score_priors_batch(
            n_actions,
            action_dim,
            d_model,
            actions_flat,
            w_act,
            prior_base,
            w2,
            b2,
            out,
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::score_priors_batch(
            n_actions,
            action_dim,
            d_model,
            actions_flat,
            w_act,
            prior_base,
            w2,
            b2,
            out,
        );
    }
}

#[inline]
pub(crate) fn dot_f32(tier: SimdTier, a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::dot_f32(a, b) },
        SimdTier::Avx2 => unsafe { avx2::dot_f32(a, b) },
        SimdTier::Scalar => scalar::dot_f32(a, b),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::dot_f32(a, b)
    }
}

#[inline]
pub(crate) fn gelu_inplace(tier: SimdTier, buf: &mut [f32]) {
    debug_assert_eq!(buf.len() % 16, 0);
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::gelu_inplace(buf) },
        SimdTier::Avx2 => unsafe { avx2::gelu_inplace(buf) },
        SimdTier::Scalar => scalar::gelu_inplace(buf),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::gelu_inplace(buf);
    }
}

#[inline]
pub(crate) fn standardize(tier: SimdTier, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    debug_assert_eq!(x.len() % 16, 0);
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::standardize(x, out) },
        SimdTier::Avx2 => unsafe { avx2::standardize(x, out) },
        SimdTier::Scalar => scalar::standardize(x, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::standardize(x, out);
    }
}

#[inline]
pub(crate) fn affine(tier: SimdTier, x: &[f32], g: &[f32], b: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), out.len());
    debug_assert_eq!(x.len() % 16, 0);
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::affine(x, g, b, out) },
        SimdTier::Avx2 => unsafe { avx2::affine(x, g, b, out) },
        SimdTier::Scalar => scalar::affine(x, g, b, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::affine(x, g, b, out);
    }
}

#[inline]
pub(crate) fn layer_norm_inplace(tier: SimdTier, buf: &mut [f32], g: &[f32], b: &[f32]) {
    debug_assert_eq!(buf.len() % 16, 0);
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::layer_norm_inplace(buf, g, b, false) },
        SimdTier::Avx2 => unsafe { avx2::layer_norm_inplace(buf, g, b, false) },
        SimdTier::Scalar => scalar::layer_norm_inplace(buf, g, b, false),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::layer_norm_inplace(buf, g, b, false);
    }
}

/// Fused LayerNorm + exact GELU + masked pool accumulation (`pool += buf * mask`) in one pass.
#[inline]
pub(crate) fn layer_norm_gelu_pool_inplace(
    tier: SimdTier,
    buf: &mut [f32],
    g: &[f32],
    b: &[f32],
    mask: f32,
    pool: &mut [f32],
) {
    debug_assert_eq!(buf.len() % 16, 0);
    debug_assert_eq!(buf.len(), pool.len());
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::layer_norm_gelu_pool_inplace(buf, g, b, mask, pool)
        },
        SimdTier::Avx2 => unsafe { avx2::layer_norm_gelu_pool_inplace(buf, g, b, mask, pool) },
        SimdTier::Scalar => scalar::layer_norm_gelu_pool_inplace(buf, g, b, mask, pool),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::layer_norm_gelu_pool_inplace(buf, g, b, mask, pool);
    }
}

/// Vectorized FiLM modulation: `h[j] = (1.0 + film[j]) * h[j] + film[d + j]`.
#[inline]
pub(crate) fn film_apply(tier: SimdTier, h: &mut [f32], film: &[f32]) {
    debug_assert_eq!(h.len() % 16, 0);
    debug_assert!(film.len() >= h.len() * 2);
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::film_apply(h, film) },
        SimdTier::Avx2 => unsafe { avx2::film_apply(h, film) },
        SimdTier::Scalar => scalar::film_apply(h, film),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::film_apply(h, film);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn attend_shared_kv(
    tier: SimdTier,
    num_heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    entity_mask: &[f32],
    scores: &mut [f32],
    ctx: &mut [f32],
) {
    let d_model = num_heads * head_dim;
    let n = entity_mask.len();
    debug_assert_eq!(q.len(), d_model);
    debug_assert_eq!(ctx.len(), d_model);
    debug_assert!(k.len() >= n * d_model && v.len() >= n * d_model && scores.len() >= n);
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    for head in 0..num_heads {
        let h_off = head * head_dim;
        let qh = &q[h_off..h_off + head_dim];
        let mut max_s = f32::NEG_INFINITY;
        for i in 0..n {
            let kh = &k[i * d_model + h_off..i * d_model + h_off + head_dim];
            let s = dot_f32(tier, qh, kh) * scale + (1.0 - entity_mask[i]) * (-1e9f32);
            scores[i] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_exp = 0.0f32;
        for s in &mut scores[..n] {
            let w = (*s - max_s).exp();
            *s = w;
            sum_exp += w;
        }
        let inv_sum = 1.0 / sum_exp.max(1e-20);
        let ch = &mut ctx[h_off..h_off + head_dim];
        ch.fill(0.0);
        for i in 0..n {
            let w = scores[i] * inv_sum;
            let vh = &v[i * d_model + h_off..i * d_model + h_off + head_dim];
            axpy_f32(tier, w, vh, ch);
        }
    }
}

#[inline]
pub(crate) fn axpy_f32(tier: SimdTier, scale: f32, x: &[f32], acc: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::axpy_f32(scale, x, acc) },
        SimdTier::Avx2 => unsafe { avx2::axpy_f32(scale, x, acc) },
        SimdTier::Scalar => scalar::axpy_f32(scale, x, acc),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::axpy_f32(scale, x, acc);
    }
}

/// Elementwise `acc[i] += delta[i]`.
#[inline]
pub(crate) fn add_inplace(tier: SimdTier, acc: &mut [f32], delta: &[f32]) {
    debug_assert_eq!(acc.len(), delta.len());
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::add_inplace(acc, delta) },
        SimdTier::Avx2 => unsafe { avx2::add_inplace(acc, delta) },
        SimdTier::Scalar => scalar::add_inplace(acc, delta),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::add_inplace(acc, delta);
    }
}

/// RMSNorm: `out[j] = x[j] * inv_rms * gamma[j]` (`len % 16 == 0`).
#[inline]
pub(crate) fn rms_norm_into(
    tier: SimdTier,
    x: &[f32],
    gamma: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), out.len());
    debug_assert_eq!(x.len() % 16, 0);
    debug_assert!(gamma.len() >= x.len());
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::rms_norm_into(x, gamma, eps, out) },
        SimdTier::Avx2 => unsafe { avx2::rms_norm_into(x, gamma, eps, out) },
        SimdTier::Scalar => scalar::rms_norm_into(x, gamma, eps, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::rms_norm_into(x, gamma, eps, out);
    }
}

/// Fused RMSNorm + FiLM: `out[j] = (1.0 + film_g[j]) * (x[j] * inv_rms * gamma[j]) + film_b[j]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rms_norm_film_into(
    tier: SimdTier,
    x: &[f32],
    gamma: &[f32],
    film_g: &[f32],
    film_b: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), out.len());
    debug_assert_eq!(x.len() % 16, 0);
    debug_assert!(gamma.len() >= x.len() && film_g.len() >= x.len() && film_b.len() >= x.len());
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::rms_norm_film_into(x, gamma, film_g, film_b, eps, out)
        },
        SimdTier::Avx2 => unsafe { avx2::rms_norm_film_into(x, gamma, film_g, film_b, eps, out) },
        SimdTier::Scalar => scalar::rms_norm_film_into(x, gamma, film_g, film_b, eps, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::rms_norm_film_into(x, gamma, film_g, film_b, eps, out);
    }
}

/// Exact SiLU activation in-place (`len % 16 == 0`).
#[inline]
pub(crate) fn silu_inplace(tier: SimdTier, buf: &mut [f32]) {
    debug_assert_eq!(buf.len() % 16, 0);
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::silu_inplace(buf) },
        SimdTier::Avx2 => unsafe { avx2::silu_inplace(buf) },
        SimdTier::Scalar => scalar::silu_inplace(buf),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::silu_inplace(buf);
    }
}

/// SwiGLU activation: `out[j] = silu(gate_up[j]) * gate_up[d_ff + j]` (`d_ff % 16 == 0`).
#[inline]
pub(crate) fn swiglu_into(tier: SimdTier, gate_up: &[f32], out: &mut [f32]) {
    let d_ff = out.len();
    debug_assert_eq!(d_ff % 16, 0);
    debug_assert!(gate_up.len() >= 2 * d_ff);
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::swiglu_into(gate_up, out) },
        SimdTier::Avx2 => unsafe { avx2::swiglu_into(gate_up, out) },
        SimdTier::Scalar => scalar::swiglu_into(gate_up, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::swiglu_into(gate_up, out);
    }
}

// ---------------------------------------------------------------------------
// AVX-512F + FMA kernels (16-wide f32, 32 ZMM registers — Zen 5 peak path)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512 {
    use super::*;

    /// Exact GELU(x) in 16-wide AVX-512F (A&S 7.1.26 + Cody-Waite expf, max err < 5e-7).
    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn gelu_zmm(x: __m512) -> __m512 {
        let inv_sqrt_2 = _mm512_set1_ps(core::f32::consts::FRAC_1_SQRT_2);
        let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
        let sign_mask = _mm512_set1_epi32(0x8000_0000u32 as i32);
        let one = _mm512_set1_ps(1.0);

        let x_scaled = _mm512_mul_ps(x, inv_sqrt_2);
        let ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x_scaled), abs_mask));
        let sign_bits = _mm512_and_si512(_mm512_castps_si512(x_scaled), sign_mask);

        let denom = _mm512_fmadd_ps(_mm512_set1_ps(0.3275911), ax, one);
        let r0 = _mm512_rcp14_ps(denom);
        let t = _mm512_fmadd_ps(r0, _mm512_fnmadd_ps(denom, r0, one), r0);

        let mut poly = _mm512_set1_ps(1.061405429);
        poly = _mm512_fmadd_ps(poly, t, _mm512_set1_ps(-1.453152027));
        poly = _mm512_fmadd_ps(poly, t, _mm512_set1_ps(1.421413741));
        poly = _mm512_fmadd_ps(poly, t, _mm512_set1_ps(-0.284496736));
        poly = _mm512_fmadd_ps(poly, t, _mm512_set1_ps(0.254829592));
        poly = _mm512_mul_ps(poly, t);

        let z = _mm512_max_ps(
            _mm512_fnmadd_ps(ax, ax, _mm512_setzero_ps()),
            _mm512_set1_ps(-87.0),
        );
        let k = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(
            z,
            _mm512_set1_ps(core::f32::consts::LOG2_E),
        ));
        let r = _mm512_fmadd_ps(k, _mm512_set1_ps(-0.693145751953125), z);
        let r = _mm512_fmadd_ps(k, _mm512_set1_ps(-1.428606765330187e-6), r);

        let mut e = _mm512_set1_ps(1.0 / 120.0);
        e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0 / 24.0));
        e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0 / 6.0));
        e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(0.5));
        e = _mm512_fmadd_ps(e, r, one);
        e = _mm512_fmadd_ps(e, r, one);
        let exp_neg_ax2 = _mm512_scalef_ps(e, k);

        let erf_abs = _mm512_fnmadd_ps(poly, exp_neg_ax2, one);
        let erf = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(erf_abs), sign_bits));
        _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5), x), _mm512_add_ps(one, erf))
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn gelu_inplace(buf: &mut [f32]) {
        let ptr = buf.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= buf.len() {
            unsafe {
                let v = _mm512_loadu_ps(ptr.add(i));
                _mm512_storeu_ps(ptr.add(i), gelu_zmm(v));
            }
            i += 16;
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut i = 0usize;
        let mut acc = _mm512_setzero_ps();
        unsafe {
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            while i + 16 <= n {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc);
                i += 16;
            }
        }
        let mut sum = _mm512_reduce_add_ps(acc);
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn axpy_f32(scale: f32, x: &[f32], acc: &mut [f32]) {
        let n = x.len();
        let sv = _mm512_set1_ps(scale);
        let mut i = 0usize;
        unsafe {
            let xp = x.as_ptr();
            let op = acc.as_mut_ptr();
            while i + 16 <= n {
                let v = _mm512_fmadd_ps(sv, _mm512_loadu_ps(xp.add(i)), _mm512_loadu_ps(op.add(i)));
                _mm512_storeu_ps(op.add(i), v);
                i += 16;
            }
        }
        while i < n {
            acc[i] += scale * x[i];
            i += 1;
        }
    }

    /// 2x K-unrolled AVX-512 GEMV breaking FMA latency chains on Zen-5 (exact f32).
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn gemv_pad16(input: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
        let d_out = out.len();
        let (pairs, rem) = input.as_chunks::<2>();
        let stride2 = d_out * 2;
        unsafe {
            let mut col = 0usize;
            while col + 64 <= d_out {
                let bp = b.as_ptr().add(col);
                let mut a0 = _mm512_loadu_ps(bp);
                let mut a1 = _mm512_loadu_ps(bp.add(16));
                let mut a2 = _mm512_loadu_ps(bp.add(32));
                let mut a3 = _mm512_loadu_ps(bp.add(48));
                let mut b0 = _mm512_setzero_ps();
                let mut b1 = _mm512_setzero_ps();
                let mut b2 = _mm512_setzero_ps();
                let mut b3 = _mm512_setzero_ps();
                let mut wp = w.as_ptr().add(col);
                for &[x0, x1] in pairs {
                    let xv0 = _mm512_set1_ps(x0);
                    let xv1 = _mm512_set1_ps(x1);
                    let wp1 = wp.add(d_out);
                    a0 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(wp), a0);
                    b0 = _mm512_fmadd_ps(xv1, _mm512_loadu_ps(wp1), b0);
                    a1 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(wp.add(16)), a1);
                    b1 = _mm512_fmadd_ps(xv1, _mm512_loadu_ps(wp1.add(16)), b1);
                    a2 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(wp.add(32)), a2);
                    b2 = _mm512_fmadd_ps(xv1, _mm512_loadu_ps(wp1.add(32)), b2);
                    a3 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(wp.add(48)), a3);
                    b3 = _mm512_fmadd_ps(xv1, _mm512_loadu_ps(wp1.add(48)), b3);
                    wp = wp.add(stride2);
                }
                if let Some(&xr) = rem.first() {
                    let xv = _mm512_set1_ps(xr);
                    a0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), a0);
                    a1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(16)), a1);
                    a2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(32)), a2);
                    a3 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(48)), a3);
                }
                let op = out.as_mut_ptr().add(col);
                _mm512_storeu_ps(op, _mm512_add_ps(a0, b0));
                _mm512_storeu_ps(op.add(16), _mm512_add_ps(a1, b1));
                _mm512_storeu_ps(op.add(32), _mm512_add_ps(a2, b2));
                _mm512_storeu_ps(op.add(48), _mm512_add_ps(a3, b3));
                col += 64;
            }
            while col < d_out {
                let mut a0 = _mm512_loadu_ps(b.as_ptr().add(col));
                let mut b0 = _mm512_setzero_ps();
                let mut wp = w.as_ptr().add(col);
                for &[x0, x1] in pairs {
                    let xv0 = _mm512_set1_ps(x0);
                    let xv1 = _mm512_set1_ps(x1);
                    a0 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(wp), a0);
                    b0 = _mm512_fmadd_ps(xv1, _mm512_loadu_ps(wp.add(d_out)), b0);
                    wp = wp.add(stride2);
                }
                if let Some(&xr) = rem.first() {
                    let xv = _mm512_set1_ps(xr);
                    a0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), a0);
                }
                _mm512_storeu_ps(out.as_mut_ptr().add(col), _mm512_add_ps(a0, b0));
                col += 16;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn gemv_add_scaled_pad16(
        input: &[f32],
        w: &[f32],
        b: &[f32],
        scale: f32,
        acc_out: &mut [f32],
    ) {
        let d_out = acc_out.len();
        let sv = _mm512_set1_ps(scale);
        unsafe {
            let mut col = 0usize;
            while col + 64 <= d_out {
                let bp = b.as_ptr().add(col);
                let mut a0 = _mm512_loadu_ps(bp);
                let mut a1 = _mm512_loadu_ps(bp.add(16));
                let mut a2 = _mm512_loadu_ps(bp.add(32));
                let mut a3 = _mm512_loadu_ps(bp.add(48));
                let mut wp = w.as_ptr().add(col);
                for &xi in input {
                    let xv = _mm512_set1_ps(xi);
                    a0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), a0);
                    a1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(16)), a1);
                    a2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(32)), a2);
                    a3 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(48)), a3);
                    wp = wp.add(d_out);
                }
                let op = acc_out.as_mut_ptr().add(col);
                _mm512_storeu_ps(op, _mm512_fmadd_ps(sv, a0, _mm512_loadu_ps(op)));
                _mm512_storeu_ps(
                    op.add(16),
                    _mm512_fmadd_ps(sv, a1, _mm512_loadu_ps(op.add(16))),
                );
                _mm512_storeu_ps(
                    op.add(32),
                    _mm512_fmadd_ps(sv, a2, _mm512_loadu_ps(op.add(32))),
                );
                _mm512_storeu_ps(
                    op.add(48),
                    _mm512_fmadd_ps(sv, a3, _mm512_loadu_ps(op.add(48))),
                );
                col += 64;
            }
            while col < d_out {
                let mut a0 = _mm512_loadu_ps(b.as_ptr().add(col));
                let mut wp = w.as_ptr().add(col);
                for &xi in input {
                    let xv = _mm512_set1_ps(xi);
                    a0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), a0);
                    wp = wp.add(d_out);
                }
                let op = acc_out.as_mut_ptr().add(col);
                _mm512_storeu_ps(op, _mm512_fmadd_ps(sv, a0, _mm512_loadu_ps(op)));
                col += 16;
            }
        }
    }

    /// 4-row x 64-col tiled GEMM (16 ZMM accumulators, zero spills, 4x weight reuse).
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn gemm_tiled_pad16(
        n: usize,
        d_in: usize,
        d_out: usize,
        inputs: &[f32],
        w: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        unsafe {
            let mut col = 0usize;
            while col + 64 <= d_out {
                let bp = b.as_ptr().add(col);
                let b0 = _mm512_loadu_ps(bp);
                let b1 = _mm512_loadu_ps(bp.add(16));
                let b2 = _mm512_loadu_ps(bp.add(32));
                let b3 = _mm512_loadu_ps(bp.add(48));

                let mut row = 0usize;
                while row + 4 <= n {
                    let (mut c00, mut c01, mut c02, mut c03) = (b0, b1, b2, b3);
                    let (mut c10, mut c11, mut c12, mut c13) = (b0, b1, b2, b3);
                    let (mut c20, mut c21, mut c22, mut c23) = (b0, b1, b2, b3);
                    let (mut c30, mut c31, mut c32, mut c33) = (b0, b1, b2, b3);

                    let x0p = inputs.as_ptr().add(row * d_in);
                    let x1p = x0p.add(d_in);
                    let x2p = x1p.add(d_in);
                    let x3p = x2p.add(d_in);
                    let mut wp = w.as_ptr().add(col);

                    for i in 0..d_in {
                        let x0 = _mm512_set1_ps(*x0p.add(i));
                        let x1 = _mm512_set1_ps(*x1p.add(i));
                        let x2 = _mm512_set1_ps(*x2p.add(i));
                        let x3 = _mm512_set1_ps(*x3p.add(i));

                        let w0 = _mm512_loadu_ps(wp);
                        c00 = _mm512_fmadd_ps(x0, w0, c00);
                        c10 = _mm512_fmadd_ps(x1, w0, c10);
                        c20 = _mm512_fmadd_ps(x2, w0, c20);
                        c30 = _mm512_fmadd_ps(x3, w0, c30);

                        let w1 = _mm512_loadu_ps(wp.add(16));
                        c01 = _mm512_fmadd_ps(x0, w1, c01);
                        c11 = _mm512_fmadd_ps(x1, w1, c11);
                        c21 = _mm512_fmadd_ps(x2, w1, c21);
                        c31 = _mm512_fmadd_ps(x3, w1, c31);

                        let w2 = _mm512_loadu_ps(wp.add(32));
                        c02 = _mm512_fmadd_ps(x0, w2, c02);
                        c12 = _mm512_fmadd_ps(x1, w2, c12);
                        c22 = _mm512_fmadd_ps(x2, w2, c22);
                        c32 = _mm512_fmadd_ps(x3, w2, c32);

                        let w3 = _mm512_loadu_ps(wp.add(48));
                        c03 = _mm512_fmadd_ps(x0, w3, c03);
                        c13 = _mm512_fmadd_ps(x1, w3, c13);
                        c23 = _mm512_fmadd_ps(x2, w3, c23);
                        c33 = _mm512_fmadd_ps(x3, w3, c33);

                        wp = wp.add(d_out);
                    }

                    let o0 = out.as_mut_ptr().add(row * d_out + col);
                    _mm512_storeu_ps(o0, c00);
                    _mm512_storeu_ps(o0.add(16), c01);
                    _mm512_storeu_ps(o0.add(32), c02);
                    _mm512_storeu_ps(o0.add(48), c03);
                    let o1 = o0.add(d_out);
                    _mm512_storeu_ps(o1, c10);
                    _mm512_storeu_ps(o1.add(16), c11);
                    _mm512_storeu_ps(o1.add(32), c12);
                    _mm512_storeu_ps(o1.add(48), c13);
                    let o2 = o1.add(d_out);
                    _mm512_storeu_ps(o2, c20);
                    _mm512_storeu_ps(o2.add(16), c21);
                    _mm512_storeu_ps(o2.add(32), c22);
                    _mm512_storeu_ps(o2.add(48), c23);
                    let o3 = o2.add(d_out);
                    _mm512_storeu_ps(o3, c30);
                    _mm512_storeu_ps(o3.add(16), c31);
                    _mm512_storeu_ps(o3.add(32), c32);
                    _mm512_storeu_ps(o3.add(48), c33);
                    row += 4;
                }
                while row < n {
                    let (mut c0, mut c1, mut c2, mut c3) = (b0, b1, b2, b3);
                    let xp = inputs.as_ptr().add(row * d_in);
                    let mut wp = w.as_ptr().add(col);
                    for i in 0..d_in {
                        let xv = _mm512_set1_ps(*xp.add(i));
                        c0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), c0);
                        c1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(16)), c1);
                        c2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(32)), c2);
                        c3 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(48)), c3);
                        wp = wp.add(d_out);
                    }
                    let op = out.as_mut_ptr().add(row * d_out + col);
                    _mm512_storeu_ps(op, c0);
                    _mm512_storeu_ps(op.add(16), c1);
                    _mm512_storeu_ps(op.add(32), c2);
                    _mm512_storeu_ps(op.add(48), c3);
                    row += 1;
                }
                col += 64;
            }
            while col + 16 <= d_out {
                let b0 = _mm512_loadu_ps(b.as_ptr().add(col));
                for row in 0..n {
                    let mut c0 = b0;
                    let xp = inputs.as_ptr().add(row * d_in);
                    let mut wp = w.as_ptr().add(col);
                    for i in 0..d_in {
                        let xv = _mm512_set1_ps(*xp.add(i));
                        c0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), c0);
                        wp = wp.add(d_out);
                    }
                    _mm512_storeu_ps(out.as_mut_ptr().add(row * d_out + col), c0);
                }
                col += 16;
            }
            if col < d_out {
                for row in 0..n {
                    let x_row = &inputs[row * d_in..(row + 1) * d_in];
                    let o_row = &mut out[row * d_out..(row + 1) * d_out];
                    o_row[col..d_out].copy_from_slice(&b[col..d_out]);
                    for (i, &xi) in x_row.iter().enumerate() {
                        let w_row = &w[i * d_out..];
                        for c in col..d_out {
                            o_row[c] = xi.mul_add(w_row[c], o_row[c]);
                        }
                    }
                }
            }
        }
    }

    /// 4x64 register-blocked AVX-512 GEMM over contiguous `[O/64, K, 64]` weight panels
    /// (16 ZMM accumulators, zero spills, +64 sequential weight stride eliminating 4KB misses).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn gemm_packed64(
        n: usize,
        d_in: usize,
        d_out: usize,
        inputs: &[f32],
        w_packed: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        let panel_elems = d_in * 64;
        unsafe {
            let mut panel = 0usize;
            let mut col = 0usize;
            while col + 64 <= d_out {
                let panel_ptr = w_packed.as_ptr().add(panel * panel_elems);
                let bp = b.as_ptr().add(col);
                let b0 = _mm512_loadu_ps(bp);
                let b1 = _mm512_loadu_ps(bp.add(16));
                let b2 = _mm512_loadu_ps(bp.add(32));
                let b3 = _mm512_loadu_ps(bp.add(48));

                let mut row = 0usize;
                while row + 4 <= n {
                    let (mut c00, mut c01, mut c02, mut c03) = (b0, b1, b2, b3);
                    let (mut c10, mut c11, mut c12, mut c13) = (b0, b1, b2, b3);
                    let (mut c20, mut c21, mut c22, mut c23) = (b0, b1, b2, b3);
                    let (mut c30, mut c31, mut c32, mut c33) = (b0, b1, b2, b3);

                    let x0p = inputs.as_ptr().add(row * d_in);
                    let x1p = x0p.add(d_in);
                    let x2p = x1p.add(d_in);
                    let x3p = x2p.add(d_in);
                    let mut wp = panel_ptr;

                    for i in 0..d_in {
                        let x0 = _mm512_set1_ps(*x0p.add(i));
                        let x1 = _mm512_set1_ps(*x1p.add(i));
                        let x2 = _mm512_set1_ps(*x2p.add(i));
                        let x3 = _mm512_set1_ps(*x3p.add(i));

                        let w0 = _mm512_loadu_ps(wp);
                        c00 = _mm512_fmadd_ps(x0, w0, c00);
                        c10 = _mm512_fmadd_ps(x1, w0, c10);
                        c20 = _mm512_fmadd_ps(x2, w0, c20);
                        c30 = _mm512_fmadd_ps(x3, w0, c30);

                        let w1 = _mm512_loadu_ps(wp.add(16));
                        c01 = _mm512_fmadd_ps(x0, w1, c01);
                        c11 = _mm512_fmadd_ps(x1, w1, c11);
                        c21 = _mm512_fmadd_ps(x2, w1, c21);
                        c31 = _mm512_fmadd_ps(x3, w1, c31);

                        let w2 = _mm512_loadu_ps(wp.add(32));
                        c02 = _mm512_fmadd_ps(x0, w2, c02);
                        c12 = _mm512_fmadd_ps(x1, w2, c12);
                        c22 = _mm512_fmadd_ps(x2, w2, c22);
                        c32 = _mm512_fmadd_ps(x3, w2, c32);

                        let w3 = _mm512_loadu_ps(wp.add(48));
                        c03 = _mm512_fmadd_ps(x0, w3, c03);
                        c13 = _mm512_fmadd_ps(x1, w3, c13);
                        c23 = _mm512_fmadd_ps(x2, w3, c23);
                        c33 = _mm512_fmadd_ps(x3, w3, c33);

                        wp = wp.add(64);
                    }

                    let o0 = out.as_mut_ptr().add(row * d_out + col);
                    _mm512_storeu_ps(o0, c00);
                    _mm512_storeu_ps(o0.add(16), c01);
                    _mm512_storeu_ps(o0.add(32), c02);
                    _mm512_storeu_ps(o0.add(48), c03);
                    let o1 = o0.add(d_out);
                    _mm512_storeu_ps(o1, c10);
                    _mm512_storeu_ps(o1.add(16), c11);
                    _mm512_storeu_ps(o1.add(32), c12);
                    _mm512_storeu_ps(o1.add(48), c13);
                    let o2 = o1.add(d_out);
                    _mm512_storeu_ps(o2, c20);
                    _mm512_storeu_ps(o2.add(16), c21);
                    _mm512_storeu_ps(o2.add(32), c22);
                    _mm512_storeu_ps(o2.add(48), c23);
                    let o3 = o2.add(d_out);
                    _mm512_storeu_ps(o3, c30);
                    _mm512_storeu_ps(o3.add(16), c31);
                    _mm512_storeu_ps(o3.add(32), c32);
                    _mm512_storeu_ps(o3.add(48), c33);
                    row += 4;
                }
                while row < n {
                    let (mut c0, mut c1, mut c2, mut c3) = (b0, b1, b2, b3);
                    let xp = inputs.as_ptr().add(row * d_in);
                    let mut wp = panel_ptr;
                    for i in 0..d_in {
                        let xv = _mm512_set1_ps(*xp.add(i));
                        c0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), c0);
                        c1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(16)), c1);
                        c2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(32)), c2);
                        c3 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(48)), c3);
                        wp = wp.add(64);
                    }
                    let op = out.as_mut_ptr().add(row * d_out + col);
                    _mm512_storeu_ps(op, c0);
                    _mm512_storeu_ps(op.add(16), c1);
                    _mm512_storeu_ps(op.add(32), c2);
                    _mm512_storeu_ps(op.add(48), c3);
                    row += 1;
                }
                col += 64;
                panel += 1;
            }

            if col < d_out {
                let rem = d_out - col;
                let panel_base = panel * panel_elems;
                let panel_ptr = w_packed.as_ptr().add(panel_base);
                let mut sub = 0usize;
                while sub + 16 <= rem {
                    let b0 = _mm512_loadu_ps(b.as_ptr().add(col + sub));
                    let mut row = 0usize;
                    while row + 4 <= n {
                        let (mut c0, mut c1, mut c2, mut c3) = (b0, b0, b0, b0);
                        let x0p = inputs.as_ptr().add(row * d_in);
                        let x1p = x0p.add(d_in);
                        let x2p = x1p.add(d_in);
                        let x3p = x2p.add(d_in);
                        let mut wp = panel_ptr.add(sub);
                        for i in 0..d_in {
                            let w0 = _mm512_loadu_ps(wp);
                            c0 = _mm512_fmadd_ps(_mm512_set1_ps(*x0p.add(i)), w0, c0);
                            c1 = _mm512_fmadd_ps(_mm512_set1_ps(*x1p.add(i)), w0, c1);
                            c2 = _mm512_fmadd_ps(_mm512_set1_ps(*x2p.add(i)), w0, c2);
                            c3 = _mm512_fmadd_ps(_mm512_set1_ps(*x3p.add(i)), w0, c3);
                            wp = wp.add(64);
                        }
                        let o0 = out.as_mut_ptr().add(row * d_out + col + sub);
                        _mm512_storeu_ps(o0, c0);
                        _mm512_storeu_ps(o0.add(d_out), c1);
                        _mm512_storeu_ps(o0.add(2 * d_out), c2);
                        _mm512_storeu_ps(o0.add(3 * d_out), c3);
                        row += 4;
                    }
                    while row < n {
                        let mut c0 = b0;
                        let xp = inputs.as_ptr().add(row * d_in);
                        let mut wp = panel_ptr.add(sub);
                        for i in 0..d_in {
                            c0 = _mm512_fmadd_ps(
                                _mm512_set1_ps(*xp.add(i)),
                                _mm512_loadu_ps(wp),
                                c0,
                            );
                            wp = wp.add(64);
                        }
                        _mm512_storeu_ps(out.as_mut_ptr().add(row * d_out + col + sub), c0);
                        row += 1;
                    }
                    sub += 16;
                }
                if sub < rem {
                    for row in 0..n {
                        let x_row = &inputs[row * d_in..(row + 1) * d_in];
                        let o_row = &mut out[row * d_out + col..row * d_out + d_out];
                        o_row[sub..rem].copy_from_slice(&b[col + sub..d_out]);
                        for (i, &xi) in x_row.iter().enumerate() {
                            let wp = &w_packed[panel_base + i * 64..];
                            for j in sub..rem {
                                o_row[j] = xi.mul_add(wp[j], o_row[j]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Fused 4-action x 64-col prior scoring with in-register GELU + dot(w2).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn score_priors_batch(
        n_actions: usize,
        action_dim: usize,
        d_model: usize,
        actions_flat: &[f32],
        w_act: &[f32],
        prior_base: &[f32],
        w2: &[f32],
        b2: f32,
        out: &mut [f32],
    ) {
        unsafe {
            let bp = prior_base.as_ptr();
            let w2p = w2.as_ptr();
            let mut idx = 0usize;

            while idx + 4 <= n_actions {
                let a0p = actions_flat.as_ptr().add(idx * action_dim);
                let a1p = a0p.add(action_dim);
                let a2p = a1p.add(action_dim);
                let a3p = a2p.add(action_dim);

                let mut d0 = _mm512_setzero_ps();
                let mut d1 = _mm512_setzero_ps();
                let mut d2 = _mm512_setzero_ps();
                let mut d3 = _mm512_setzero_ps();

                let mut col = 0usize;
                while col + 64 <= d_model {
                    let b0 = _mm512_loadu_ps(bp.add(col));
                    let b1 = _mm512_loadu_ps(bp.add(col + 16));
                    let b2v = _mm512_loadu_ps(bp.add(col + 32));
                    let b3 = _mm512_loadu_ps(bp.add(col + 48));

                    let (mut c00, mut c01, mut c02, mut c03) = (b0, b1, b2v, b3);
                    let (mut c10, mut c11, mut c12, mut c13) = (b0, b1, b2v, b3);
                    let (mut c20, mut c21, mut c22, mut c23) = (b0, b1, b2v, b3);
                    let (mut c30, mut c31, mut c32, mut c33) = (b0, b1, b2v, b3);

                    let mut wp = w_act.as_ptr().add(col);
                    for i in 0..action_dim {
                        let x0 = _mm512_set1_ps(*a0p.add(i));
                        let x1 = _mm512_set1_ps(*a1p.add(i));
                        let x2 = _mm512_set1_ps(*a2p.add(i));
                        let x3 = _mm512_set1_ps(*a3p.add(i));

                        let w0 = _mm512_loadu_ps(wp);
                        c00 = _mm512_fmadd_ps(x0, w0, c00);
                        c10 = _mm512_fmadd_ps(x1, w0, c10);
                        c20 = _mm512_fmadd_ps(x2, w0, c20);
                        c30 = _mm512_fmadd_ps(x3, w0, c30);

                        let w1 = _mm512_loadu_ps(wp.add(16));
                        c01 = _mm512_fmadd_ps(x0, w1, c01);
                        c11 = _mm512_fmadd_ps(x1, w1, c11);
                        c21 = _mm512_fmadd_ps(x2, w1, c21);
                        c31 = _mm512_fmadd_ps(x3, w1, c31);

                        let w2v = _mm512_loadu_ps(wp.add(32));
                        c02 = _mm512_fmadd_ps(x0, w2v, c02);
                        c12 = _mm512_fmadd_ps(x1, w2v, c12);
                        c22 = _mm512_fmadd_ps(x2, w2v, c22);
                        c32 = _mm512_fmadd_ps(x3, w2v, c32);

                        let w3 = _mm512_loadu_ps(wp.add(48));
                        c03 = _mm512_fmadd_ps(x0, w3, c03);
                        c13 = _mm512_fmadd_ps(x1, w3, c13);
                        c23 = _mm512_fmadd_ps(x2, w3, c23);
                        c33 = _mm512_fmadd_ps(x3, w3, c33);

                        wp = wp.add(d_model);
                    }

                    let u0 = _mm512_loadu_ps(w2p.add(col));
                    d0 = _mm512_fmadd_ps(gelu_zmm(c00), u0, d0);
                    d1 = _mm512_fmadd_ps(gelu_zmm(c10), u0, d1);
                    d2 = _mm512_fmadd_ps(gelu_zmm(c20), u0, d2);
                    d3 = _mm512_fmadd_ps(gelu_zmm(c30), u0, d3);

                    let u1 = _mm512_loadu_ps(w2p.add(col + 16));
                    d0 = _mm512_fmadd_ps(gelu_zmm(c01), u1, d0);
                    d1 = _mm512_fmadd_ps(gelu_zmm(c11), u1, d1);
                    d2 = _mm512_fmadd_ps(gelu_zmm(c21), u1, d2);
                    d3 = _mm512_fmadd_ps(gelu_zmm(c31), u1, d3);

                    let u2 = _mm512_loadu_ps(w2p.add(col + 32));
                    d0 = _mm512_fmadd_ps(gelu_zmm(c02), u2, d0);
                    d1 = _mm512_fmadd_ps(gelu_zmm(c12), u2, d1);
                    d2 = _mm512_fmadd_ps(gelu_zmm(c22), u2, d2);
                    d3 = _mm512_fmadd_ps(gelu_zmm(c32), u2, d3);

                    let u3 = _mm512_loadu_ps(w2p.add(col + 48));
                    d0 = _mm512_fmadd_ps(gelu_zmm(c03), u3, d0);
                    d1 = _mm512_fmadd_ps(gelu_zmm(c13), u3, d1);
                    d2 = _mm512_fmadd_ps(gelu_zmm(c23), u3, d2);
                    d3 = _mm512_fmadd_ps(gelu_zmm(c33), u3, d3);

                    col += 64;
                }
                while col < d_model {
                    let b0 = _mm512_loadu_ps(bp.add(col));
                    let (mut c0, mut c1, mut c2, mut c3) = (b0, b0, b0, b0);
                    let mut wp = w_act.as_ptr().add(col);
                    for i in 0..action_dim {
                        let w0 = _mm512_loadu_ps(wp);
                        c0 = _mm512_fmadd_ps(_mm512_set1_ps(*a0p.add(i)), w0, c0);
                        c1 = _mm512_fmadd_ps(_mm512_set1_ps(*a1p.add(i)), w0, c1);
                        c2 = _mm512_fmadd_ps(_mm512_set1_ps(*a2p.add(i)), w0, c2);
                        c3 = _mm512_fmadd_ps(_mm512_set1_ps(*a3p.add(i)), w0, c3);
                        wp = wp.add(d_model);
                    }
                    let u0 = _mm512_loadu_ps(w2p.add(col));
                    d0 = _mm512_fmadd_ps(gelu_zmm(c0), u0, d0);
                    d1 = _mm512_fmadd_ps(gelu_zmm(c1), u0, d1);
                    d2 = _mm512_fmadd_ps(gelu_zmm(c2), u0, d2);
                    d3 = _mm512_fmadd_ps(gelu_zmm(c3), u0, d3);
                    col += 16;
                }

                out[idx] = b2 + _mm512_reduce_add_ps(d0);
                out[idx + 1] = b2 + _mm512_reduce_add_ps(d1);
                out[idx + 2] = b2 + _mm512_reduce_add_ps(d2);
                out[idx + 3] = b2 + _mm512_reduce_add_ps(d3);
                idx += 4;
            }

            while idx < n_actions {
                let ap = actions_flat.as_ptr().add(idx * action_dim);
                let mut d = _mm512_setzero_ps();
                let mut col = 0usize;
                while col < d_model {
                    let mut c = _mm512_loadu_ps(bp.add(col));
                    let mut wp = w_act.as_ptr().add(col);
                    for i in 0..action_dim {
                        c = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(i)), _mm512_loadu_ps(wp), c);
                        wp = wp.add(d_model);
                    }
                    d = _mm512_fmadd_ps(gelu_zmm(c), _mm512_loadu_ps(w2p.add(col)), d);
                    col += 16;
                }
                out[idx] = b2 + _mm512_reduce_add_ps(d);
                idx += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn standardize(x: &[f32], out: &mut [f32]) {
        let d = x.len();
        let inv_d = 1.0 / d as f32;
        unsafe {
            let xp = x.as_ptr();
            let mut sum = _mm512_setzero_ps();
            for off in (0..d).step_by(16) {
                sum = _mm512_add_ps(sum, _mm512_loadu_ps(xp.add(off)));
            }
            let mv = _mm512_set1_ps(_mm512_reduce_add_ps(sum) * inv_d);
            let mut sq = _mm512_setzero_ps();
            for off in (0..d).step_by(16) {
                let diff = _mm512_sub_ps(_mm512_loadu_ps(xp.add(off)), mv);
                sq = _mm512_fmadd_ps(diff, diff, sq);
            }
            let inv_std = _mm512_set1_ps(1.0 / (_mm512_reduce_add_ps(sq) * inv_d + LAYER_NORM_EPS).sqrt());
            let op = out.as_mut_ptr();
            for off in (0..d).step_by(16) {
                let diff = _mm512_sub_ps(_mm512_loadu_ps(xp.add(off)), mv);
                _mm512_storeu_ps(op.add(off), _mm512_mul_ps(diff, inv_std));
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn affine(x: &[f32], g: &[f32], b: &[f32], out: &mut [f32]) {
        let d = x.len();
        unsafe {
            let xp = x.as_ptr();
            let gp = g.as_ptr();
            let bp = b.as_ptr();
            let op = out.as_mut_ptr();
            for off in (0..d).step_by(16) {
                let v = _mm512_fmadd_ps(
                    _mm512_loadu_ps(xp.add(off)),
                    _mm512_loadu_ps(gp.add(off)),
                    _mm512_loadu_ps(bp.add(off)),
                );
                _mm512_storeu_ps(op.add(off), v);
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn layer_norm_inplace(
        buf: &mut [f32],
        g: &[f32],
        b: &[f32],
        apply_gelu: bool,
    ) {
        let d = buf.len();
        let inv_d = 1.0 / d as f32;
        unsafe {
            let p = buf.as_mut_ptr();
            let mut sum = _mm512_setzero_ps();
            for off in (0..d).step_by(16) {
                sum = _mm512_add_ps(sum, _mm512_loadu_ps(p.add(off)));
            }
            let mv = _mm512_set1_ps(_mm512_reduce_add_ps(sum) * inv_d);
            let mut sq = _mm512_setzero_ps();
            for off in (0..d).step_by(16) {
                let diff = _mm512_sub_ps(_mm512_loadu_ps(p.add(off)), mv);
                sq = _mm512_fmadd_ps(diff, diff, sq);
            }
            let inv_std = _mm512_set1_ps(1.0 / (_mm512_reduce_add_ps(sq) * inv_d + LAYER_NORM_EPS).sqrt());
            let gp = g.as_ptr();
            let bp = b.as_ptr();
            for off in (0..d).step_by(16) {
                let norm = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(p.add(off)), mv), inv_std);
                let mut v = _mm512_fmadd_ps(norm, _mm512_loadu_ps(gp.add(off)), _mm512_loadu_ps(bp.add(off)));
                if apply_gelu {
                    v = gelu_zmm(v);
                }
                _mm512_storeu_ps(p.add(off), v);
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn layer_norm_gelu_pool_inplace(
        buf: &mut [f32],
        g: &[f32],
        b: &[f32],
        mask: f32,
        pool: &mut [f32],
    ) {
        let d = buf.len();
        let inv_d = 1.0 / d as f32;
        unsafe {
            let p = buf.as_mut_ptr();
            let mut sum = _mm512_setzero_ps();
            for off in (0..d).step_by(16) {
                sum = _mm512_add_ps(sum, _mm512_loadu_ps(p.add(off)));
            }
            let mv = _mm512_set1_ps(_mm512_reduce_add_ps(sum) * inv_d);
            let mut sq = _mm512_setzero_ps();
            for off in (0..d).step_by(16) {
                let diff = _mm512_sub_ps(_mm512_loadu_ps(p.add(off)), mv);
                sq = _mm512_fmadd_ps(diff, diff, sq);
            }
            let inv_std =
                _mm512_set1_ps(1.0 / (_mm512_reduce_add_ps(sq) * inv_d + LAYER_NORM_EPS).sqrt());
            let gp = g.as_ptr();
            let bp = b.as_ptr();
            let pp = pool.as_mut_ptr();
            let do_pool = mask != 0.0;
            let mask_v = _mm512_set1_ps(mask);
            for off in (0..d).step_by(16) {
                let norm = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(p.add(off)), mv), inv_std);
                let v = gelu_zmm(_mm512_fmadd_ps(
                    norm,
                    _mm512_loadu_ps(gp.add(off)),
                    _mm512_loadu_ps(bp.add(off)),
                ));
                _mm512_storeu_ps(p.add(off), v);
                if do_pool {
                    let pv = _mm512_fmadd_ps(v, mask_v, _mm512_loadu_ps(pp.add(off)));
                    _mm512_storeu_ps(pp.add(off), pv);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn film_apply(h: &mut [f32], film: &[f32]) {
        let d = h.len();
        unsafe {
            let hp = h.as_mut_ptr();
            let gp = film.as_ptr();
            let bp = gp.add(d);
            let one = _mm512_set1_ps(1.0);
            for off in (0..d).step_by(16) {
                let scale = _mm512_add_ps(one, _mm512_loadu_ps(gp.add(off)));
                let v = _mm512_fmadd_ps(
                    scale,
                    _mm512_loadu_ps(hp.add(off)),
                    _mm512_loadu_ps(bp.add(off)),
                );
                _mm512_storeu_ps(hp.add(off), v);
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn add_inplace(acc: &mut [f32], delta: &[f32]) {
        let n = acc.len();
        let mut i = 0usize;
        unsafe {
            let ap = acc.as_mut_ptr();
            let dp = delta.as_ptr();
            while i + 16 <= n {
                let v = _mm512_add_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(dp.add(i)));
                _mm512_storeu_ps(ap.add(i), v);
                i += 16;
            }
        }
        while i < n {
            acc[i] += delta[i];
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn silu_zmm(x: __m512) -> __m512 {
        let one = _mm512_set1_ps(1.0);
        let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
        let ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), abs_mask));
        let z = _mm512_max_ps(_mm512_sub_ps(_mm512_setzero_ps(), ax), _mm512_set1_ps(-86.0));
        let k = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(
            z,
            _mm512_set1_ps(core::f32::consts::LOG2_E),
        ));
        let r = _mm512_fmadd_ps(k, _mm512_set1_ps(-0.693145751953125), z);
        let r = _mm512_fmadd_ps(k, _mm512_set1_ps(-1.428606765330187e-6), r);

        let mut e = _mm512_set1_ps(1.0 / 120.0);
        e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0 / 24.0));
        e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0 / 6.0));
        e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(0.5));
        e = _mm512_fmadd_ps(e, r, one);
        e = _mm512_fmadd_ps(e, r, one);
        let exp_neg_ax = _mm512_scalef_ps(e, k);

        let neg_mask = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, _mm512_setzero_ps());
        let num = _mm512_mask_blend_ps(neg_mask, one, exp_neg_ax);
        _mm512_div_ps(_mm512_mul_ps(x, num), _mm512_add_ps(one, exp_neg_ax))
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn silu_inplace(buf: &mut [f32]) {
        let ptr = buf.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= buf.len() {
            unsafe {
                let v = _mm512_loadu_ps(ptr.add(i));
                _mm512_storeu_ps(ptr.add(i), silu_zmm(v));
            }
            i += 16;
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn swiglu_into(gate_up: &[f32], out: &mut [f32]) {
        let d_ff = out.len();
        unsafe {
            let gp = gate_up.as_ptr();
            let up = gp.add(d_ff);
            let op = out.as_mut_ptr();
            for off in (0..d_ff).step_by(16) {
                let g = silu_zmm(_mm512_loadu_ps(gp.add(off)));
                let u = _mm512_loadu_ps(up.add(off));
                _mm512_storeu_ps(op.add(off), _mm512_mul_ps(g, u));
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_into(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
        let d = x.len();
        unsafe {
            let xp = x.as_ptr();
            let mut sq = _mm512_setzero_ps();
            for off in (0..d).step_by(16) {
                let v = _mm512_loadu_ps(xp.add(off));
                sq = _mm512_fmadd_ps(v, v, sq);
            }
            let inv_rms = _mm512_set1_ps(1.0 / (_mm512_reduce_add_ps(sq) / d as f32 + eps).sqrt());
            let gp = gamma.as_ptr();
            let op = out.as_mut_ptr();
            for off in (0..d).step_by(16) {
                let v = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), inv_rms),
                    _mm512_loadu_ps(gp.add(off)),
                );
                _mm512_storeu_ps(op.add(off), v);
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_film_into(
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        let d = x.len();
        unsafe {
            let xp = x.as_ptr();
            let mut sq = _mm512_setzero_ps();
            for off in (0..d).step_by(16) {
                let v = _mm512_loadu_ps(xp.add(off));
                sq = _mm512_fmadd_ps(v, v, sq);
            }
            let inv_rms = _mm512_set1_ps(1.0 / (_mm512_reduce_add_ps(sq) / d as f32 + eps).sqrt());
            let gp = gamma.as_ptr();
            let fgp = film_g.as_ptr();
            let fbp = film_b.as_ptr();
            let op = out.as_mut_ptr();
            let one = _mm512_set1_ps(1.0);
            for off in (0..d).step_by(16) {
                let norm = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), inv_rms),
                    _mm512_loadu_ps(gp.add(off)),
                );
                let scale = _mm512_add_ps(one, _mm512_loadu_ps(fgp.add(off)));
                let v = _mm512_fmadd_ps(scale, norm, _mm512_loadu_ps(fbp.add(off)));
                _mm512_storeu_ps(op.add(off), v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 + FMA kernels (8-wide f32, 16 YMM registers — portable fast path)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
pub(crate) mod avx2 {
    use super::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, sh);
        let s1 = _mm_add_ss(s2, _mm_movehl_ps(sh, s2));
        _mm_cvtss_f32(s1)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn gelu_ymm(x: __m256) -> __m256 {
        let inv_sqrt_2 = _mm256_set1_ps(core::f32::consts::FRAC_1_SQRT_2);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
        let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x8000_0000u32 as i32));
        let one = _mm256_set1_ps(1.0);

        let x_scaled = _mm256_mul_ps(x, inv_sqrt_2);
        let ax = _mm256_and_ps(x_scaled, abs_mask);
        let sign_bits = _mm256_and_ps(x_scaled, sign_mask);

        let denom = _mm256_fmadd_ps(_mm256_set1_ps(0.3275911), ax, one);
        let t = _mm256_div_ps(one, denom);

        let mut poly = _mm256_set1_ps(1.061405429);
        poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-1.453152027));
        poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(1.421413741));
        poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-0.284496736));
        poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(0.254829592));
        poly = _mm256_mul_ps(poly, t);

        let z = _mm256_max_ps(
            _mm256_fnmadd_ps(ax, ax, _mm256_setzero_ps()),
            _mm256_set1_ps(-86.0),
        );
        let k = _mm256_round_ps::<0x08>(_mm256_mul_ps(
            z,
            _mm256_set1_ps(core::f32::consts::LOG2_E),
        ));
        let r = _mm256_fmadd_ps(k, _mm256_set1_ps(-0.693145751953125), z);
        let r = _mm256_fmadd_ps(k, _mm256_set1_ps(-1.428606765330187e-6), r);

        let mut e = _mm256_set1_ps(1.0 / 120.0);
        e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0 / 24.0));
        e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0 / 6.0));
        e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(0.5));
        e = _mm256_fmadd_ps(e, r, one);
        e = _mm256_fmadd_ps(e, r, one);

        let ki = _mm256_cvtps_epi32(k);
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(ki, _mm256_set1_epi32(127)),
            23,
        ));
        let exp_neg_ax2 = _mm256_mul_ps(e, pow2);

        let erf_abs = _mm256_fnmadd_ps(poly, exp_neg_ax2, one);
        let erf = _mm256_xor_ps(erf_abs, sign_bits);
        _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5), x), _mm256_add_ps(one, erf))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn gelu_inplace(buf: &mut [f32]) {
        let ptr = buf.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= buf.len() {
            unsafe {
                let v = _mm256_loadu_ps(ptr.add(i));
                _mm256_storeu_ps(ptr.add(i), gelu_ymm(v));
            }
            i += 8;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut i = 0usize;
        let mut acc = _mm256_setzero_ps();
        unsafe {
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            while i + 8 <= n {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc);
                i += 8;
            }
        }
        let mut sum = unsafe { hsum256(acc) };
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn axpy_f32(scale: f32, x: &[f32], acc: &mut [f32]) {
        let n = x.len();
        let sv = _mm256_set1_ps(scale);
        let mut i = 0usize;
        unsafe {
            let xp = x.as_ptr();
            let op = acc.as_mut_ptr();
            while i + 8 <= n {
                let v = _mm256_fmadd_ps(sv, _mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(op.add(i)));
                _mm256_storeu_ps(op.add(i), v);
                i += 8;
            }
        }
        while i < n {
            acc[i] += scale * x[i];
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn gemv_pad16(input: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
        let d_out = out.len();
        unsafe {
            let mut col = 0usize;
            while col + 32 <= d_out {
                let bp = b.as_ptr().add(col);
                let mut a0 = _mm256_loadu_ps(bp);
                let mut a1 = _mm256_loadu_ps(bp.add(8));
                let mut a2 = _mm256_loadu_ps(bp.add(16));
                let mut a3 = _mm256_loadu_ps(bp.add(24));
                let mut wp = w.as_ptr().add(col);
                for &xi in input {
                    let xv = _mm256_set1_ps(xi);
                    a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), a0);
                    a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), a1);
                    a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(16)), a2);
                    a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(24)), a3);
                    wp = wp.add(d_out);
                }
                let op = out.as_mut_ptr().add(col);
                _mm256_storeu_ps(op, a0);
                _mm256_storeu_ps(op.add(8), a1);
                _mm256_storeu_ps(op.add(16), a2);
                _mm256_storeu_ps(op.add(24), a3);
                col += 32;
            }
            while col < d_out {
                let bp = b.as_ptr().add(col);
                let mut a0 = _mm256_loadu_ps(bp);
                let mut a1 = _mm256_loadu_ps(bp.add(8));
                let mut wp = w.as_ptr().add(col);
                for &xi in input {
                    let xv = _mm256_set1_ps(xi);
                    a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), a0);
                    a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), a1);
                    wp = wp.add(d_out);
                }
                let op = out.as_mut_ptr().add(col);
                _mm256_storeu_ps(op, a0);
                _mm256_storeu_ps(op.add(8), a1);
                col += 16;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn gemv_add_scaled_pad16(
        input: &[f32],
        w: &[f32],
        b: &[f32],
        scale: f32,
        acc_out: &mut [f32],
    ) {
        let d_out = acc_out.len();
        let sv = _mm256_set1_ps(scale);
        unsafe {
            let mut col = 0usize;
            while col + 16 <= d_out {
                let bp = b.as_ptr().add(col);
                let mut a0 = _mm256_loadu_ps(bp);
                let mut a1 = _mm256_loadu_ps(bp.add(8));
                let mut wp = w.as_ptr().add(col);
                for &xi in input {
                    let xv = _mm256_set1_ps(xi);
                    a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), a0);
                    a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), a1);
                    wp = wp.add(d_out);
                }
                let op = acc_out.as_mut_ptr().add(col);
                _mm256_storeu_ps(op, _mm256_fmadd_ps(sv, a0, _mm256_loadu_ps(op)));
                _mm256_storeu_ps(
                    op.add(8),
                    _mm256_fmadd_ps(sv, a1, _mm256_loadu_ps(op.add(8))),
                );
                col += 16;
            }
        }
    }

    /// 4x16 register-blocked AVX2+FMA GEMM (8 YMM accumulators, zero spills, 4x weight reuse).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn gemm_tiled_pad16(
        n: usize,
        d_in: usize,
        d_out: usize,
        inputs: &[f32],
        w: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        unsafe {
            let mut col = 0usize;
            while col + 16 <= d_out {
                let bp = b.as_ptr().add(col);
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));

                let mut row = 0usize;
                while row + 4 <= n {
                    let (mut c00, mut c01) = (b0, b1);
                    let (mut c10, mut c11) = (b0, b1);
                    let (mut c20, mut c21) = (b0, b1);
                    let (mut c30, mut c31) = (b0, b1);

                    let x0p = inputs.as_ptr().add(row * d_in);
                    let x1p = x0p.add(d_in);
                    let x2p = x1p.add(d_in);
                    let x3p = x2p.add(d_in);
                    let mut wp = w.as_ptr().add(col);

                    for i in 0..d_in {
                        let x0 = _mm256_set1_ps(*x0p.add(i));
                        let x1 = _mm256_set1_ps(*x1p.add(i));
                        let x2 = _mm256_set1_ps(*x2p.add(i));
                        let x3 = _mm256_set1_ps(*x3p.add(i));

                        let w0 = _mm256_loadu_ps(wp);
                        c00 = _mm256_fmadd_ps(x0, w0, c00);
                        c10 = _mm256_fmadd_ps(x1, w0, c10);
                        c20 = _mm256_fmadd_ps(x2, w0, c20);
                        c30 = _mm256_fmadd_ps(x3, w0, c30);

                        let w1 = _mm256_loadu_ps(wp.add(8));
                        c01 = _mm256_fmadd_ps(x0, w1, c01);
                        c11 = _mm256_fmadd_ps(x1, w1, c11);
                        c21 = _mm256_fmadd_ps(x2, w1, c21);
                        c31 = _mm256_fmadd_ps(x3, w1, c31);

                        wp = wp.add(d_out);
                    }

                    let o0 = out.as_mut_ptr().add(row * d_out + col);
                    _mm256_storeu_ps(o0, c00);
                    _mm256_storeu_ps(o0.add(8), c01);
                    let o1 = o0.add(d_out);
                    _mm256_storeu_ps(o1, c10);
                    _mm256_storeu_ps(o1.add(8), c11);
                    let o2 = o1.add(d_out);
                    _mm256_storeu_ps(o2, c20);
                    _mm256_storeu_ps(o2.add(8), c21);
                    let o3 = o2.add(d_out);
                    _mm256_storeu_ps(o3, c30);
                    _mm256_storeu_ps(o3.add(8), c31);
                    row += 4;
                }
                while row < n {
                    let (mut c0, mut c1) = (b0, b1);
                    let xp = inputs.as_ptr().add(row * d_in);
                    let mut wp = w.as_ptr().add(col);
                    for i in 0..d_in {
                        let xv = _mm256_set1_ps(*xp.add(i));
                        c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), c0);
                        c1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), c1);
                        wp = wp.add(d_out);
                    }
                    let op = out.as_mut_ptr().add(row * d_out + col);
                    _mm256_storeu_ps(op, c0);
                    _mm256_storeu_ps(op.add(8), c1);
                    row += 1;
                }
                col += 16;
            }
            if col + 8 <= d_out {
                let b0 = _mm256_loadu_ps(b.as_ptr().add(col));
                let mut row = 0usize;
                while row + 4 <= n {
                    let (mut c0, mut c1, mut c2, mut c3) = (b0, b0, b0, b0);
                    let x0p = inputs.as_ptr().add(row * d_in);
                    let x1p = x0p.add(d_in);
                    let x2p = x1p.add(d_in);
                    let x3p = x2p.add(d_in);
                    let mut wp = w.as_ptr().add(col);
                    for i in 0..d_in {
                        let w0 = _mm256_loadu_ps(wp);
                        c0 = _mm256_fmadd_ps(_mm256_set1_ps(*x0p.add(i)), w0, c0);
                        c1 = _mm256_fmadd_ps(_mm256_set1_ps(*x1p.add(i)), w0, c1);
                        c2 = _mm256_fmadd_ps(_mm256_set1_ps(*x2p.add(i)), w0, c2);
                        c3 = _mm256_fmadd_ps(_mm256_set1_ps(*x3p.add(i)), w0, c3);
                        wp = wp.add(d_out);
                    }
                    let o0 = out.as_mut_ptr().add(row * d_out + col);
                    _mm256_storeu_ps(o0, c0);
                    _mm256_storeu_ps(o0.add(d_out), c1);
                    _mm256_storeu_ps(o0.add(2 * d_out), c2);
                    _mm256_storeu_ps(o0.add(3 * d_out), c3);
                    row += 4;
                }
                while row < n {
                    let mut c0 = b0;
                    let xp = inputs.as_ptr().add(row * d_in);
                    let mut wp = w.as_ptr().add(col);
                    for i in 0..d_in {
                        c0 = _mm256_fmadd_ps(_mm256_set1_ps(*xp.add(i)), _mm256_loadu_ps(wp), c0);
                        wp = wp.add(d_out);
                    }
                    _mm256_storeu_ps(out.as_mut_ptr().add(row * d_out + col), c0);
                    row += 1;
                }
                col += 8;
            }
            if col < d_out {
                for row in 0..n {
                    let x_row = &inputs[row * d_in..(row + 1) * d_in];
                    let o_row = &mut out[row * d_out..(row + 1) * d_out];
                    o_row[col..d_out].copy_from_slice(&b[col..d_out]);
                    for (i, &xi) in x_row.iter().enumerate() {
                        let w_row = &w[i * d_out..];
                        for c in col..d_out {
                            o_row[c] = xi.mul_add(w_row[c], o_row[c]);
                        }
                    }
                }
            }
        }
    }

    /// 4x16 register-blocked AVX2+FMA GEMM over contiguous `[O/64, K, 64]` weight panels.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn gemm_packed64(
        n: usize,
        d_in: usize,
        d_out: usize,
        inputs: &[f32],
        w_packed: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        let panel_elems = d_in * 64;
        let n_panels = d_out.div_ceil(64);
        unsafe {
            for panel in 0..n_panels {
                let col = panel * 64;
                let rem = (d_out - col).min(64);
                let panel_base = panel * panel_elems;
                let panel_ptr = w_packed.as_ptr().add(panel_base);

                let mut sub = 0usize;
                while sub + 16 <= rem {
                    let bp = b.as_ptr().add(col + sub);
                    let b0 = _mm256_loadu_ps(bp);
                    let b1 = _mm256_loadu_ps(bp.add(8));

                    let mut row = 0usize;
                    while row + 4 <= n {
                        let (mut c00, mut c01) = (b0, b1);
                        let (mut c10, mut c11) = (b0, b1);
                        let (mut c20, mut c21) = (b0, b1);
                        let (mut c30, mut c31) = (b0, b1);

                        let x0p = inputs.as_ptr().add(row * d_in);
                        let x1p = x0p.add(d_in);
                        let x2p = x1p.add(d_in);
                        let x3p = x2p.add(d_in);
                        let mut wp = panel_ptr.add(sub);

                        for i in 0..d_in {
                            let x0 = _mm256_set1_ps(*x0p.add(i));
                            let x1 = _mm256_set1_ps(*x1p.add(i));
                            let x2 = _mm256_set1_ps(*x2p.add(i));
                            let x3 = _mm256_set1_ps(*x3p.add(i));

                            let w0 = _mm256_loadu_ps(wp);
                            c00 = _mm256_fmadd_ps(x0, w0, c00);
                            c10 = _mm256_fmadd_ps(x1, w0, c10);
                            c20 = _mm256_fmadd_ps(x2, w0, c20);
                            c30 = _mm256_fmadd_ps(x3, w0, c30);

                            let w1 = _mm256_loadu_ps(wp.add(8));
                            c01 = _mm256_fmadd_ps(x0, w1, c01);
                            c11 = _mm256_fmadd_ps(x1, w1, c11);
                            c21 = _mm256_fmadd_ps(x2, w1, c21);
                            c31 = _mm256_fmadd_ps(x3, w1, c31);

                            wp = wp.add(64);
                        }

                        let o0 = out.as_mut_ptr().add(row * d_out + col + sub);
                        _mm256_storeu_ps(o0, c00);
                        _mm256_storeu_ps(o0.add(8), c01);
                        let o1 = o0.add(d_out);
                        _mm256_storeu_ps(o1, c10);
                        _mm256_storeu_ps(o1.add(8), c11);
                        let o2 = o1.add(d_out);
                        _mm256_storeu_ps(o2, c20);
                        _mm256_storeu_ps(o2.add(8), c21);
                        let o3 = o2.add(d_out);
                        _mm256_storeu_ps(o3, c30);
                        _mm256_storeu_ps(o3.add(8), c31);
                        row += 4;
                    }
                    while row < n {
                        let (mut c0, mut c1) = (b0, b1);
                        let xp = inputs.as_ptr().add(row * d_in);
                        let mut wp = panel_ptr.add(sub);
                        for i in 0..d_in {
                            let xv = _mm256_set1_ps(*xp.add(i));
                            c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), c0);
                            c1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), c1);
                            wp = wp.add(64);
                        }
                        let op = out.as_mut_ptr().add(row * d_out + col + sub);
                        _mm256_storeu_ps(op, c0);
                        _mm256_storeu_ps(op.add(8), c1);
                        row += 1;
                    }
                    sub += 16;
                }
                if sub + 8 <= rem {
                    let b0 = _mm256_loadu_ps(b.as_ptr().add(col + sub));
                    let mut row = 0usize;
                    while row + 4 <= n {
                        let (mut c0, mut c1, mut c2, mut c3) = (b0, b0, b0, b0);
                        let x0p = inputs.as_ptr().add(row * d_in);
                        let x1p = x0p.add(d_in);
                        let x2p = x1p.add(d_in);
                        let x3p = x2p.add(d_in);
                        let mut wp = panel_ptr.add(sub);
                        for i in 0..d_in {
                            let w0 = _mm256_loadu_ps(wp);
                            c0 = _mm256_fmadd_ps(_mm256_set1_ps(*x0p.add(i)), w0, c0);
                            c1 = _mm256_fmadd_ps(_mm256_set1_ps(*x1p.add(i)), w0, c1);
                            c2 = _mm256_fmadd_ps(_mm256_set1_ps(*x2p.add(i)), w0, c2);
                            c3 = _mm256_fmadd_ps(_mm256_set1_ps(*x3p.add(i)), w0, c3);
                            wp = wp.add(64);
                        }
                        let o0 = out.as_mut_ptr().add(row * d_out + col + sub);
                        _mm256_storeu_ps(o0, c0);
                        _mm256_storeu_ps(o0.add(d_out), c1);
                        _mm256_storeu_ps(o0.add(2 * d_out), c2);
                        _mm256_storeu_ps(o0.add(3 * d_out), c3);
                        row += 4;
                    }
                    while row < n {
                        let mut c0 = b0;
                        let xp = inputs.as_ptr().add(row * d_in);
                        let mut wp = panel_ptr.add(sub);
                        for i in 0..d_in {
                            c0 = _mm256_fmadd_ps(
                                _mm256_set1_ps(*xp.add(i)),
                                _mm256_loadu_ps(wp),
                                c0,
                            );
                            wp = wp.add(64);
                        }
                        _mm256_storeu_ps(out.as_mut_ptr().add(row * d_out + col + sub), c0);
                        row += 1;
                    }
                    sub += 8;
                }
                if sub < rem {
                    for row in 0..n {
                        let x_row = &inputs[row * d_in..(row + 1) * d_in];
                        let o_row = &mut out[row * d_out + col..row * d_out + col + rem];
                        o_row[sub..rem].copy_from_slice(&b[col + sub..col + rem]);
                        for (i, &xi) in x_row.iter().enumerate() {
                            let wp = &w_packed[panel_base + i * 64..];
                            for j in sub..rem {
                                o_row[j] = xi.mul_add(wp[j], o_row[j]);
                            }
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn score_priors_batch(
        n_actions: usize,
        action_dim: usize,
        d_model: usize,
        actions_flat: &[f32],
        w_act: &[f32],
        prior_base: &[f32],
        w2: &[f32],
        b2: f32,
        out: &mut [f32],
    ) {
        unsafe {
            let bp = prior_base.as_ptr();
            let w2p = w2.as_ptr();
            for idx in 0..n_actions {
                let ap = actions_flat.as_ptr().add(idx * action_dim);
                let mut d = _mm256_setzero_ps();
                let mut col = 0usize;
                while col < d_model {
                    let mut c0 = _mm256_loadu_ps(bp.add(col));
                    let mut c1 = _mm256_loadu_ps(bp.add(col + 8));
                    let mut wp = w_act.as_ptr().add(col);
                    for i in 0..action_dim {
                        let xv = _mm256_set1_ps(*ap.add(i));
                        c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), c0);
                        c1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), c1);
                        wp = wp.add(d_model);
                    }
                    d = _mm256_fmadd_ps(gelu_ymm(c0), _mm256_loadu_ps(w2p.add(col)), d);
                    d = _mm256_fmadd_ps(gelu_ymm(c1), _mm256_loadu_ps(w2p.add(col + 8)), d);
                    col += 16;
                }
                out[idx] = b2 + hsum256(d);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn standardize(x: &[f32], out: &mut [f32]) {
        let d = x.len();
        let inv_d = 1.0 / d as f32;
        unsafe {
            let xp = x.as_ptr();
            let mut sum = _mm256_setzero_ps();
            for off in (0..d).step_by(8) {
                sum = _mm256_add_ps(sum, _mm256_loadu_ps(xp.add(off)));
            }
            let mv = _mm256_set1_ps(hsum256(sum) * inv_d);
            let mut sq = _mm256_setzero_ps();
            for off in (0..d).step_by(8) {
                let diff = _mm256_sub_ps(_mm256_loadu_ps(xp.add(off)), mv);
                sq = _mm256_fmadd_ps(diff, diff, sq);
            }
            let inv_std = _mm256_set1_ps(1.0 / (hsum256(sq) * inv_d + LAYER_NORM_EPS).sqrt());
            let op = out.as_mut_ptr();
            for off in (0..d).step_by(8) {
                let diff = _mm256_sub_ps(_mm256_loadu_ps(xp.add(off)), mv);
                _mm256_storeu_ps(op.add(off), _mm256_mul_ps(diff, inv_std));
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn affine(x: &[f32], g: &[f32], b: &[f32], out: &mut [f32]) {
        let d = x.len();
        unsafe {
            let xp = x.as_ptr();
            let gp = g.as_ptr();
            let bp = b.as_ptr();
            let op = out.as_mut_ptr();
            for off in (0..d).step_by(8) {
                let v = _mm256_fmadd_ps(
                    _mm256_loadu_ps(xp.add(off)),
                    _mm256_loadu_ps(gp.add(off)),
                    _mm256_loadu_ps(bp.add(off)),
                );
                _mm256_storeu_ps(op.add(off), v);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn layer_norm_inplace(
        buf: &mut [f32],
        g: &[f32],
        b: &[f32],
        apply_gelu: bool,
    ) {
        let d = buf.len();
        let inv_d = 1.0 / d as f32;
        unsafe {
            let p = buf.as_mut_ptr();
            let mut sum = _mm256_setzero_ps();
            for off in (0..d).step_by(8) {
                sum = _mm256_add_ps(sum, _mm256_loadu_ps(p.add(off)));
            }
            let mv = _mm256_set1_ps(hsum256(sum) * inv_d);
            let mut sq = _mm256_setzero_ps();
            for off in (0..d).step_by(8) {
                let diff = _mm256_sub_ps(_mm256_loadu_ps(p.add(off)), mv);
                sq = _mm256_fmadd_ps(diff, diff, sq);
            }
            let inv_std = _mm256_set1_ps(1.0 / (hsum256(sq) * inv_d + LAYER_NORM_EPS).sqrt());
            let gp = g.as_ptr();
            let bp = b.as_ptr();
            for off in (0..d).step_by(8) {
                let norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p.add(off)), mv), inv_std);
                let mut v = _mm256_fmadd_ps(
                    norm,
                    _mm256_loadu_ps(gp.add(off)),
                    _mm256_loadu_ps(bp.add(off)),
                );
                if apply_gelu {
                    v = gelu_ymm(v);
                }
                _mm256_storeu_ps(p.add(off), v);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn layer_norm_gelu_pool_inplace(
        buf: &mut [f32],
        g: &[f32],
        b: &[f32],
        mask: f32,
        pool: &mut [f32],
    ) {
        let d = buf.len();
        let inv_d = 1.0 / d as f32;
        unsafe {
            let p = buf.as_mut_ptr();
            let mut sum = _mm256_setzero_ps();
            for off in (0..d).step_by(8) {
                sum = _mm256_add_ps(sum, _mm256_loadu_ps(p.add(off)));
            }
            let mv = _mm256_set1_ps(hsum256(sum) * inv_d);
            let mut sq = _mm256_setzero_ps();
            for off in (0..d).step_by(8) {
                let diff = _mm256_sub_ps(_mm256_loadu_ps(p.add(off)), mv);
                sq = _mm256_fmadd_ps(diff, diff, sq);
            }
            let inv_std = _mm256_set1_ps(1.0 / (hsum256(sq) * inv_d + LAYER_NORM_EPS).sqrt());
            let gp = g.as_ptr();
            let bp = b.as_ptr();
            let pp = pool.as_mut_ptr();
            let do_pool = mask != 0.0;
            let mask_v = _mm256_set1_ps(mask);
            for off in (0..d).step_by(8) {
                let norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p.add(off)), mv), inv_std);
                let v = gelu_ymm(_mm256_fmadd_ps(
                    norm,
                    _mm256_loadu_ps(gp.add(off)),
                    _mm256_loadu_ps(bp.add(off)),
                ));
                _mm256_storeu_ps(p.add(off), v);
                if do_pool {
                    let pv = _mm256_fmadd_ps(v, mask_v, _mm256_loadu_ps(pp.add(off)));
                    _mm256_storeu_ps(pp.add(off), pv);
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn film_apply(h: &mut [f32], film: &[f32]) {
        let d = h.len();
        unsafe {
            let hp = h.as_mut_ptr();
            let gp = film.as_ptr();
            let bp = gp.add(d);
            let one = _mm256_set1_ps(1.0);
            for off in (0..d).step_by(8) {
                let scale = _mm256_add_ps(one, _mm256_loadu_ps(gp.add(off)));
                let v = _mm256_fmadd_ps(
                    scale,
                    _mm256_loadu_ps(hp.add(off)),
                    _mm256_loadu_ps(bp.add(off)),
                );
                _mm256_storeu_ps(hp.add(off), v);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn add_inplace(acc: &mut [f32], delta: &[f32]) {
        let n = acc.len();
        let mut i = 0usize;
        unsafe {
            let ap = acc.as_mut_ptr();
            let dp = delta.as_ptr();
            while i + 8 <= n {
                let v = _mm256_add_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(dp.add(i)));
                _mm256_storeu_ps(ap.add(i), v);
                i += 8;
            }
        }
        while i < n {
            acc[i] += delta[i];
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn silu_ymm(x: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
        let ax = _mm256_and_ps(x, abs_mask);
        let z = _mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), ax), _mm256_set1_ps(-86.0));
        let k = _mm256_round_ps::<0x08>(_mm256_mul_ps(
            z,
            _mm256_set1_ps(core::f32::consts::LOG2_E),
        ));
        let r = _mm256_fmadd_ps(k, _mm256_set1_ps(-0.693145751953125), z);
        let r = _mm256_fmadd_ps(k, _mm256_set1_ps(-1.428606765330187e-6), r);

        let mut e = _mm256_set1_ps(1.0 / 120.0);
        e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0 / 24.0));
        e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0 / 6.0));
        e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(0.5));
        e = _mm256_fmadd_ps(e, r, one);
        e = _mm256_fmadd_ps(e, r, one);

        let ki = _mm256_cvtps_epi32(k);
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(ki, _mm256_set1_epi32(127)),
            23,
        ));
        let exp_neg_ax = _mm256_mul_ps(e, pow2);

        let num = _mm256_blendv_ps(one, exp_neg_ax, x);
        _mm256_div_ps(_mm256_mul_ps(x, num), _mm256_add_ps(one, exp_neg_ax))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn silu_inplace(buf: &mut [f32]) {
        let ptr = buf.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= buf.len() {
            unsafe {
                let v = _mm256_loadu_ps(ptr.add(i));
                _mm256_storeu_ps(ptr.add(i), silu_ymm(v));
            }
            i += 8;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn swiglu_into(gate_up: &[f32], out: &mut [f32]) {
        let d_ff = out.len();
        unsafe {
            let gp = gate_up.as_ptr();
            let up = gp.add(d_ff);
            let op = out.as_mut_ptr();
            for off in (0..d_ff).step_by(8) {
                let g = silu_ymm(_mm256_loadu_ps(gp.add(off)));
                let u = _mm256_loadu_ps(up.add(off));
                _mm256_storeu_ps(op.add(off), _mm256_mul_ps(g, u));
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_into(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
        let d = x.len();
        unsafe {
            let xp = x.as_ptr();
            let mut sq = _mm256_setzero_ps();
            for off in (0..d).step_by(8) {
                let v = _mm256_loadu_ps(xp.add(off));
                sq = _mm256_fmadd_ps(v, v, sq);
            }
            let inv_rms = _mm256_set1_ps(1.0 / (hsum256(sq) / d as f32 + eps).sqrt());
            let gp = gamma.as_ptr();
            let op = out.as_mut_ptr();
            for off in (0..d).step_by(8) {
                let v = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(xp.add(off)), inv_rms),
                    _mm256_loadu_ps(gp.add(off)),
                );
                _mm256_storeu_ps(op.add(off), v);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_film_into(
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        let d = x.len();
        unsafe {
            let xp = x.as_ptr();
            let mut sq = _mm256_setzero_ps();
            for off in (0..d).step_by(8) {
                let v = _mm256_loadu_ps(xp.add(off));
                sq = _mm256_fmadd_ps(v, v, sq);
            }
            let inv_rms = _mm256_set1_ps(1.0 / (hsum256(sq) / d as f32 + eps).sqrt());
            let gp = gamma.as_ptr();
            let fgp = film_g.as_ptr();
            let fbp = film_b.as_ptr();
            let op = out.as_mut_ptr();
            let one = _mm256_set1_ps(1.0);
            for off in (0..d).step_by(8) {
                let norm = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(xp.add(off)), inv_rms),
                    _mm256_loadu_ps(gp.add(off)),
                );
                let scale = _mm256_add_ps(one, _mm256_loadu_ps(fgp.add(off)));
                let v = _mm256_fmadd_ps(scale, norm, _mm256_loadu_ps(fbp.add(off)));
                _mm256_storeu_ps(op.add(off), v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Portable scalar fallback (also used as ground-truth reference in SIMD tests)
// ---------------------------------------------------------------------------

pub(crate) mod scalar {
    use super::*;

    pub(crate) fn gelu_inplace(buf: &mut [f32]) {
        for v in buf.iter_mut() {
            *v = gelu_f32(*v);
        }
    }

    pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    pub(crate) fn axpy_f32(scale: f32, x: &[f32], acc: &mut [f32]) {
        for (o, &xi) in acc.iter_mut().zip(x.iter()) {
            *o += scale * xi;
        }
    }

    pub(crate) fn gemv_pad16(input: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
        let d_out = out.len();
        out.copy_from_slice(&b[..d_out]);
        for (i, &xi) in input.iter().enumerate() {
            let row = &w[i * d_out..(i + 1) * d_out];
            for (o, &wij) in out.iter_mut().zip(row.iter()) {
                *o += xi * wij;
            }
        }
    }

    pub(crate) fn gemv_add_scaled_pad16(
        input: &[f32],
        w: &[f32],
        b: &[f32],
        scale: f32,
        acc_out: &mut [f32],
    ) {
        let d_out = acc_out.len();
        let mut tmp = vec![0.0f32; d_out];
        gemv_pad16(input, w, b, &mut tmp);
        for (a, &t) in acc_out.iter_mut().zip(tmp.iter()) {
            *a += scale * t;
        }
    }

    pub(crate) fn gemm_tiled_pad16(
        n: usize,
        d_in: usize,
        d_out: usize,
        inputs: &[f32],
        w: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        for row in 0..n {
            gemv_pad16(
                &inputs[row * d_in..(row + 1) * d_in],
                w,
                b,
                &mut out[row * d_out..(row + 1) * d_out],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_packed64(
        n: usize,
        d_in: usize,
        d_out: usize,
        inputs: &[f32],
        w_packed: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        let panel_elems = d_in * 64;
        let n_panels = d_out.div_ceil(64);
        for panel in 0..n_panels {
            let col = panel * 64;
            let rem = (d_out - col).min(64);
            let panel_base = panel * panel_elems;
            for row in 0..n {
                let x_row = &inputs[row * d_in..(row + 1) * d_in];
                let o_row = &mut out[row * d_out + col..row * d_out + col + rem];
                o_row.copy_from_slice(&b[col..col + rem]);
                for (i, &xi) in x_row.iter().enumerate() {
                    let wp = &w_packed[panel_base + i * 64..panel_base + i * 64 + rem];
                    for (o, &wij) in o_row.iter_mut().zip(wp.iter()) {
                        *o += xi * wij;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_priors_batch(
        n_actions: usize,
        action_dim: usize,
        d_model: usize,
        actions_flat: &[f32],
        w_act: &[f32],
        prior_base: &[f32],
        w2: &[f32],
        b2: f32,
        out: &mut [f32],
    ) {
        let mut h = vec![0.0f32; d_model];
        for idx in 0..n_actions {
            let act = &actions_flat[idx * action_dim..(idx + 1) * action_dim];
            gemv_pad16(act, w_act, prior_base, &mut h);
            let mut acc = b2;
            for j in 0..d_model {
                acc += gelu_f32(h[j]) * w2[j];
            }
            out[idx] = acc;
        }
    }

    pub(crate) fn standardize(x: &[f32], out: &mut [f32]) {
        let d = x.len() as f32;
        let mean = x.iter().sum::<f32>() / d;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d;
        let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();
        for (o, &v) in out.iter_mut().zip(x.iter()) {
            *o = (v - mean) * inv_std;
        }
    }

    pub(crate) fn affine(x: &[f32], g: &[f32], b: &[f32], out: &mut [f32]) {
        for i in 0..x.len() {
            out[i] = x[i] * g[i] + b[i];
        }
    }

    pub(crate) fn layer_norm_inplace(
        buf: &mut [f32],
        g: &[f32],
        b: &[f32],
        apply_gelu: bool,
    ) {
        let d = buf.len() as f32;
        let mean = buf.iter().sum::<f32>() / d;
        let var = buf.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d;
        let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();
        for i in 0..buf.len() {
            let mut v = (buf[i] - mean) * inv_std * g[i] + b[i];
            if apply_gelu {
                v = gelu_f32(v);
            }
            buf[i] = v;
        }
    }

    pub(crate) fn layer_norm_gelu_pool_inplace(
        buf: &mut [f32],
        g: &[f32],
        b: &[f32],
        mask: f32,
        pool: &mut [f32],
    ) {
        layer_norm_inplace(buf, g, b, true);
        if mask != 0.0 {
            for (po, &ev) in pool.iter_mut().zip(buf.iter()) {
                *po += ev * mask;
            }
        }
    }

    pub(crate) fn film_apply(h: &mut [f32], film: &[f32]) {
        let d = h.len();
        for j in 0..d {
            h[j] = (1.0 + film[j]) * h[j] + film[d + j];
        }
    }

    pub(crate) fn add_inplace(acc: &mut [f32], delta: &[f32]) {
        for (a, &d) in acc.iter_mut().zip(delta.iter()) {
            *a += d;
        }
    }

    pub(crate) fn silu_inplace(buf: &mut [f32]) {
        for v in buf.iter_mut() {
            *v = silu_f32(*v);
        }
    }

    pub(crate) fn swiglu_into(gate_up: &[f32], out: &mut [f32]) {
        let d_ff = out.len();
        for j in 0..d_ff {
            out[j] = silu_f32(gate_up[j]) * gate_up[d_ff + j];
        }
    }

    pub(crate) fn rms_norm_into(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
        let d = x.len();
        let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / d as f32 + eps).sqrt();
        for j in 0..d {
            out[j] = x[j] * inv_rms * gamma[j];
        }
    }

    pub(crate) fn rms_norm_film_into(
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        let d = x.len();
        let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / d as f32 + eps).sqrt();
        for j in 0..d {
            let norm = x[j] * inv_rms * gamma[j];
            out[j] = (1.0 + film_g[j]) * norm + film_b[j];
        }
    }
}
