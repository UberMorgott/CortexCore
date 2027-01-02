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

    /// Returns `true` if this SIMD tier's required CPU instructions are supported on the host.
    #[inline]
    pub fn is_supported_on_host(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        match self {
            SimdTier::Scalar => true,
            SimdTier::Avx2 => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            }
            SimdTier::Avx512 => {
                std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("fma")
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            matches!(self, SimdTier::Scalar)
        }
    }

    #[inline]
    pub(crate) fn assert_supported(self) {
        assert!(
            self.is_supported_on_host(),
            "requested SimdTier::{self:?} is not supported on this CPU"
        );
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
    assert!(
        d_out.is_multiple_of(16)
            && w.len() >= input.len().checked_mul(d_out).expect("gemv_pad16: overflow")
            && b.len() >= d_out,
        "gemv_pad16: invalid dimensions or buffer length"
    );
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
    assert!(
        d_out.is_multiple_of(16)
            && w.len() >= input.len().checked_mul(d_out).expect("gemv_add_scaled_pad16: overflow")
            && b.len() >= d_out,
        "gemv_add_scaled_pad16: invalid dimensions or buffer length"
    );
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
    let in_needed = n.checked_mul(d_in).expect("gemm_tiled_pad16: n * d_in overflow");
    let w_needed = d_in.checked_mul(d_out).expect("gemm_tiled_pad16: d_in * d_out overflow");
    let out_needed = n.checked_mul(d_out).expect("gemm_tiled_pad16: n * d_out overflow");
    assert!(
        inputs.len() >= in_needed && w.len() >= w_needed && b.len() >= d_out && out.len() >= out_needed,
        "gemm_tiled_pad16: buffer too short"
    );
    if n == 0 || d_out == 0 {
        return;
    }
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
    gemm_packed64_dispatch::<false>(tier, n, d_in, d_out, inputs, w_packed, b, out);
}

/// Fused residual packed `[O/64, K, 64]` GEMM:
/// `out[n, d_out] += inputs[n, d_in] @ w_packed + b[d_out]` (0-ULP bit-exact with
/// `gemm_packed64` + `add_inplace`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gemm_packed64_add(
    tier: SimdTier,
    n: usize,
    d_in: usize,
    d_out: usize,
    inputs: &[f32],
    w_packed: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    gemm_packed64_dispatch::<true>(tier, n, d_in, d_out, inputs, w_packed, b, out);
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn gemm_packed64_dispatch<const ADD_RESIDUAL: bool>(
    tier: SimdTier,
    n: usize,
    d_in: usize,
    d_out: usize,
    inputs: &[f32],
    w_packed: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    let in_needed = n.checked_mul(d_in).expect("gemm_packed64: n * d_in overflow");
    let out_needed = n.checked_mul(d_out).expect("gemm_packed64: n * d_out overflow");
    assert!(
        inputs.len() >= in_needed
            && b.len() >= d_out
            && out.len() >= out_needed
            && w_packed.len() >= pack_o64_len(d_in, d_out),
        "gemm_packed64: buffer too short (n={n}, d_in={d_in}, d_out={d_out}, inputs={}, w={}, b={}, out={})",
        inputs.len(),
        w_packed.len(),
        b.len(),
        out.len()
    );
    if n == 0 || d_out == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::gemm_packed64_impl::<ADD_RESIDUAL>(n, d_in, d_out, inputs, w_packed, b, out)
        },
        SimdTier::Avx2 => unsafe {
            avx2::gemm_packed64_impl::<ADD_RESIDUAL>(n, d_in, d_out, inputs, w_packed, b, out)
        },
        SimdTier::Scalar => {
            scalar::gemm_packed64_impl::<ADD_RESIDUAL>(n, d_in, d_out, inputs, w_packed, b, out)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::gemm_packed64_impl::<ADD_RESIDUAL>(n, d_in, d_out, inputs, w_packed, b, out);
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
    let act_needed = n_actions
        .checked_mul(action_dim)
        .expect("score_priors_batch: n_actions * action_dim overflow");
    let w_needed = action_dim
        .checked_mul(d_model)
        .expect("score_priors_batch: action_dim * d_model overflow");
    assert!(
        d_model.is_multiple_of(16)
            && actions_flat.len() >= act_needed
            && w_act.len() >= w_needed
            && prior_base.len() >= d_model
            && w2.len() >= d_model
            && out.len() >= n_actions,
        "score_priors_batch: invalid dimensions or buffer too short"
    );
    if n_actions == 0 {
        return;
    }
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
    assert_eq!(a.len(), b.len(), "dot_f32: slice length mismatch");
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

/// Fused 2-output dot product `(dot(x, w0), dot(x, w1))` loading `x` once.
#[inline]
pub(crate) fn dot2_f32(tier: SimdTier, x: &[f32], w0: &[f32], w1: &[f32]) -> (f32, f32) {
    assert_eq!(x.len(), w0.len(), "dot2_f32: w0 length mismatch");
    assert_eq!(x.len(), w1.len(), "dot2_f32: w1 length mismatch");
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::dot2_f32(x, w0, w1) },
        SimdTier::Avx2 => unsafe { avx2::dot2_f32(x, w0, w1) },
        SimdTier::Scalar => scalar::dot2_f32(x, w0, w1),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::dot2_f32(x, w0, w1)
    }
}

#[inline]
pub(crate) fn gelu_inplace(tier: SimdTier, buf: &mut [f32]) {
    assert!(buf.len().is_multiple_of(16), "gelu_inplace: len must be multiple of 16");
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
    assert!(
        x.len() == out.len() && x.len().is_multiple_of(16),
        "standardize: invalid lengths"
    );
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
    assert!(
        x.len() == out.len()
            && x.len().is_multiple_of(16)
            && g.len() >= x.len()
            && b.len() >= x.len(),
        "affine: invalid lengths"
    );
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
    assert!(
        buf.len().is_multiple_of(16) && g.len() >= buf.len() && b.len() >= buf.len(),
        "layer_norm_inplace: invalid lengths"
    );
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
    assert!(
        buf.len().is_multiple_of(16)
            && buf.len() == pool.len()
            && g.len() >= buf.len()
            && b.len() >= buf.len(),
        "layer_norm_gelu_pool_inplace: invalid lengths"
    );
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
    assert!(
        h.len().is_multiple_of(16) && film.len() >= h.len() * 2,
        "film_apply: invalid lengths"
    );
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

/// Multi-head self-attention for V4/V5 trunk with 1-lookup baked 2D PairBias (+ optional Smolgen).
///
/// Expects `mask_bias` precomputed as `(1.0 - entity_mask[j]) * -1e9` for `j < n` and `-1e9` for
/// `n <= j < n_pad16`. Scratch buffers must satisfy (`n_pad16 = n.div_ceil(16) * 16`):
/// - `kt_buf.len() >= head_dim * n_pad16`
/// - `vh_buf.len() >= n * head_dim`
/// - `probs_buf.len() >= 4 * n_pad16`
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn self_attend_v4(
    tier: SimdTier,
    n: usize,
    n_heads: usize,
    head_dim: usize,
    qkv: &[f32],
    pair_codes: &[u32],
    lut_layer1: &[f32],
    lut_layer2: Option<(&[f32], &[f32], &[f32])>,
    lut_entries: usize,
    mask_bias: &[f32],
    kt_buf: &mut [f32],
    vh_buf: &mut [f32],
    probs_buf: &mut [f32],
    attn_ctx: &mut [f32],
) {
    let d = n_heads * head_dim;
    let n_pad16 = n.div_ceil(16) * 16;
    assert!(qkv.len() >= n * 3 * d, "self_attend_v4: qkv buffer too short");
    assert!(pair_codes.len() >= n * n, "self_attend_v4: pair_codes buffer too short");
    assert!(
        lut_layer1.len() >= n_heads * lut_entries,
        "self_attend_v4: lut_layer1 buffer too short"
    );
    if let Some((l2, g1s, g2s)) = lut_layer2 {
        assert!(
            l2.len() >= n_heads * lut_entries,
            "self_attend_v4: lut_layer2 buffer too short"
        );
        assert!(
            g1s.len() >= n_heads && g2s.len() >= n_heads,
            "self_attend_v4: smolgen gate buffers too short"
        );
    }
    assert!(mask_bias.len() >= n_pad16, "self_attend_v4: mask_bias buffer too short");
    assert!(
        kt_buf.len() >= head_dim * n_pad16,
        "self_attend_v4: kt_buf buffer too short"
    );
    assert!(vh_buf.len() >= n * head_dim, "self_attend_v4: vh_buf buffer too short");
    assert!(
        probs_buf.len() >= 4 * n_pad16,
        "self_attend_v4: probs_buf buffer too short"
    );
    assert!(attn_ctx.len() >= n * d, "self_attend_v4: attn_ctx buffer too short");
    if n == 0 {
        return;
    }
    assert!(lut_entries > 0, "self_attend_v4: lut_entries must be > 0");
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::self_attend_v4(
                n,
                n_heads,
                head_dim,
                qkv,
                pair_codes,
                lut_layer1,
                lut_layer2,
                lut_entries,
                mask_bias,
                kt_buf,
                vh_buf,
                probs_buf,
                attn_ctx,
            )
        },
        SimdTier::Avx2 => unsafe {
            avx2::self_attend_v4(
                n,
                n_heads,
                head_dim,
                qkv,
                pair_codes,
                lut_layer1,
                lut_layer2,
                lut_entries,
                mask_bias,
                kt_buf,
                vh_buf,
                probs_buf,
                attn_ctx,
            )
        },
        SimdTier::Scalar => scalar::self_attend_v4(
            n,
            n_heads,
            head_dim,
            qkv,
            pair_codes,
            lut_layer1,
            lut_layer2,
            lut_entries,
            mask_bias,
            probs_buf,
            attn_ctx,
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (tier, kt_buf, vh_buf);
        scalar::self_attend_v4(
            n,
            n_heads,
            head_dim,
            qkv,
            pair_codes,
            lut_layer1,
            lut_layer2,
            lut_entries,
            mask_bias,
            probs_buf,
            attn_ctx,
        );
    }
}

/// Single-query (GlobalSummary token `0` only) multi-head self-attention for final-layer
/// value-only inference (`O(N)` instead of `O(N^2)`, zero `K_t`/`V_h` packing).
///
/// Expects `mask_bias` precomputed as `(1.0 - entity_mask[j]) * -1e9` for `j < n` and `-1e9` for
/// `n <= j < n_pad16`, `pair_codes_row0.len() >= n`, and `probs_buf.len() >= n_pad16`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn self_attend_v4_query0(
    tier: SimdTier,
    n: usize,
    n_heads: usize,
    head_dim: usize,
    qkv: &[f32],
    pair_codes_row0: &[u32],
    lut_layer1: &[f32],
    lut_layer2: Option<(&[f32], &[f32], &[f32])>,
    lut_entries: usize,
    mask_bias: &[f32],
    probs_buf: &mut [f32],
    attn_ctx_row0: &mut [f32],
) {
    let d = n_heads * head_dim;
    let n_pad16 = n.div_ceil(16) * 16;
    assert!(qkv.len() >= n * 3 * d, "self_attend_v4_query0: qkv buffer too short");
    assert!(
        pair_codes_row0.len() >= n,
        "self_attend_v4_query0: pair_codes_row0 buffer too short"
    );
    assert!(
        lut_layer1.len() >= n_heads * lut_entries,
        "self_attend_v4_query0: lut_layer1 buffer too short"
    );
    if let Some((l2, g1s, g2s)) = lut_layer2 {
        assert!(
            l2.len() >= n_heads * lut_entries,
            "self_attend_v4_query0: lut_layer2 buffer too short"
        );
        assert!(
            g1s.len() >= n_heads && g2s.len() >= n_heads,
            "self_attend_v4_query0: smolgen gate buffers too short"
        );
    }
    assert!(
        mask_bias.len() >= n_pad16,
        "self_attend_v4_query0: mask_bias buffer too short"
    );
    assert!(
        probs_buf.len() >= n_pad16,
        "self_attend_v4_query0: probs_buf buffer too short"
    );
    assert!(
        attn_ctx_row0.len() >= d,
        "self_attend_v4_query0: attn_ctx_row0 buffer too short"
    );
    if n == 0 {
        return;
    }
    assert!(lut_entries > 0, "self_attend_v4_query0: lut_entries must be > 0");
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::self_attend_v4_query0(
                n,
                n_heads,
                head_dim,
                qkv,
                pair_codes_row0,
                lut_layer1,
                lut_layer2,
                lut_entries,
                mask_bias,
                probs_buf,
                attn_ctx_row0,
            )
        },
        SimdTier::Avx2 => unsafe {
            avx2::self_attend_v4_query0(
                n,
                n_heads,
                head_dim,
                qkv,
                pair_codes_row0,
                lut_layer1,
                lut_layer2,
                lut_entries,
                mask_bias,
                probs_buf,
                attn_ctx_row0,
            )
        },
        SimdTier::Scalar => scalar::self_attend_v4_query0(
            n,
            n_heads,
            head_dim,
            qkv,
            pair_codes_row0,
            lut_layer1,
            lut_layer2,
            lut_entries,
            mask_bias,
            probs_buf,
            attn_ctx_row0,
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::self_attend_v4_query0(
            n,
            n_heads,
            head_dim,
            qkv,
            pair_codes_row0,
            lut_layer1,
            lut_layer2,
            lut_entries,
            mask_bias,
            probs_buf,
            attn_ctx_row0,
        );
    }
}

/// Batched multi-head cross-attention over shared entity K/V (`n_queries` queries × `n_keys` keys).
///
/// Scratch buffers must satisfy (`n_pad16 = n_keys.div_ceil(16) * 16`):
/// - `mask_bias.len() >= n_pad16`
/// - `kt_buf.len() >= head_dim * n_pad16`
/// - `vh_buf.len() >= n_keys * head_dim`
/// - `probs_buf.len() >= 4 * n_pad16`
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn attend_shared_kv_batch(
    tier: SimdTier,
    n_queries: usize,
    n_keys: usize,
    num_heads: usize,
    head_dim: usize,
    q_batch: &[f32],
    k: &[f32],
    v: &[f32],
    entity_mask: &[f32],
    mask_bias: &mut [f32],
    kt_buf: &mut [f32],
    vh_buf: &mut [f32],
    probs_buf: &mut [f32],
    ctx_batch: &mut [f32],
) {
    let d_model = num_heads * head_dim;
    if n_queries == 0 {
        return;
    }
    assert!(
        ctx_batch.len() >= n_queries * d_model,
        "attend_shared_kv_batch: ctx_batch buffer too short"
    );
    if n_keys == 0 {
        ctx_batch[..n_queries * d_model].fill(0.0);
        return;
    }
    let n_pad16 = n_keys.div_ceil(16) * 16;
    assert!(
        q_batch.len() >= n_queries * d_model,
        "attend_shared_kv_batch: q_batch buffer too short"
    );
    assert!(
        k.len() >= n_keys * d_model && v.len() >= n_keys * d_model,
        "attend_shared_kv_batch: k/v buffers too short"
    );
    assert!(
        entity_mask.len() >= n_keys,
        "attend_shared_kv_batch: entity_mask buffer too short"
    );
    assert!(
        mask_bias.len() >= n_pad16,
        "attend_shared_kv_batch: mask_bias buffer too short"
    );
    assert!(
        kt_buf.len() >= head_dim * n_pad16,
        "attend_shared_kv_batch: kt_buf buffer too short"
    );
    assert!(
        vh_buf.len() >= n_keys * head_dim,
        "attend_shared_kv_batch: vh_buf buffer too short"
    );
    assert!(
        probs_buf.len() >= 4 * n_pad16,
        "attend_shared_kv_batch: probs_buf buffer too short"
    );

    for j in 0..n_keys {
        mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
    }
    mask_bias[n_keys..n_pad16].fill(-1e9f32);

    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::attend_shared_kv_batch(
                n_queries,
                n_keys,
                num_heads,
                head_dim,
                q_batch,
                k,
                v,
                &mask_bias[..n_pad16],
                kt_buf,
                vh_buf,
                probs_buf,
                ctx_batch,
            )
        },
        SimdTier::Avx2 => unsafe {
            avx2::attend_shared_kv_batch(
                n_queries,
                n_keys,
                num_heads,
                head_dim,
                q_batch,
                k,
                v,
                &mask_bias[..n_pad16],
                kt_buf,
                vh_buf,
                probs_buf,
                ctx_batch,
            )
        },
        SimdTier::Scalar => scalar::attend_shared_kv_batch(
            n_queries,
            n_keys,
            num_heads,
            head_dim,
            q_batch,
            k,
            v,
            &mask_bias[..n_keys],
            probs_buf,
            ctx_batch,
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (tier, kt_buf, vh_buf);
        scalar::attend_shared_kv_batch(
            n_queries,
            n_keys,
            num_heads,
            head_dim,
            q_batch,
            k,
            v,
            &mask_bias[..n_keys],
            probs_buf,
            ctx_batch,
        );
    }
}

/// Padded key-column stride used by `pack_kv_all_heads` / `attend_shared_kv_prepacked` for `tier`.
#[inline]
pub(crate) const fn kv_kt_pad(tier: SimdTier, n_keys: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        match tier {
            SimdTier::Avx512 => n_keys.div_ceil(16) * 16,
            SimdTier::Avx2 => n_keys.div_ceil(8) * 8,
            SimdTier::Scalar => n_keys,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        n_keys
    }
}

/// Prepacks all heads' `K` -> `kt_all` (`[num_heads, head_dim, kv_kt_pad(tier, n_keys)]`),
/// `V` -> `vh_all` (`[num_heads, n_keys, head_dim]`), and `entity_mask` -> `mask_bias_out`
/// (`[n_keys.div_ceil(16) * 16]`) once per cached trunk slot.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn pack_kv_all_heads(
    tier: SimdTier,
    n_keys: usize,
    num_heads: usize,
    head_dim: usize,
    k: &[f32],
    k_stride: usize,
    v: &[f32],
    v_stride: usize,
    entity_mask: &[f32],
    mask_bias_out: &mut [f32],
    kt_all: &mut [f32],
    vh_all: &mut [f32],
) {
    if n_keys == 0 {
        return;
    }
    let d_model = num_heads * head_dim;
    let n_pad16 = n_keys.div_ceil(16) * 16;
    let n_pad = kv_kt_pad(tier, n_keys);
    assert!(
        k_stride >= d_model && v_stride >= d_model,
        "pack_kv_all_heads: stride smaller than d_model"
    );
    assert!(
        k.len() >= (n_keys - 1) * k_stride + d_model
            && v.len() >= (n_keys - 1) * v_stride + d_model,
        "pack_kv_all_heads: k/v buffers too short"
    );
    assert!(
        entity_mask.len() >= n_keys && mask_bias_out.len() >= n_pad16,
        "pack_kv_all_heads: mask buffers too short"
    );
    assert!(
        kt_all.len() >= d_model * n_pad && vh_all.len() >= n_keys * d_model,
        "pack_kv_all_heads: kt_all/vh_all buffers too short"
    );

    for j in 0..n_keys {
        mask_bias_out[j] = (1.0 - entity_mask[j]) * (-1e9f32);
    }
    mask_bias_out[n_keys..n_pad16].fill(-1e9f32);

    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::pack_kv_all_heads(
                n_keys, num_heads, head_dim, k, k_stride, v, v_stride, kt_all, vh_all,
            )
        },
        SimdTier::Avx2 => unsafe {
            avx2::pack_kv_all_heads(
                n_keys, num_heads, head_dim, k, k_stride, v, v_stride, kt_all, vh_all,
            )
        },
        SimdTier::Scalar => scalar::pack_kv_all_heads(
            n_keys, num_heads, head_dim, k, k_stride, v, v_stride, kt_all, vh_all,
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::pack_kv_all_heads(
            n_keys, num_heads, head_dim, k, k_stride, v, v_stride, kt_all, vh_all,
        );
    }
}

/// Batched multi-head cross-attention over prepacked `(kt_all, vh_all, mask_bias)` produced by
/// `pack_kv_all_heads` for the same `tier` and `n_keys`. Skips `pack_kt_vh` and mask setup.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn attend_shared_kv_prepacked(
    tier: SimdTier,
    n_queries: usize,
    n_keys: usize,
    num_heads: usize,
    head_dim: usize,
    q_batch: &[f32],
    kt_all: &[f32],
    vh_all: &[f32],
    mask_bias: &[f32],
    probs_buf: &mut [f32],
    ctx_batch: &mut [f32],
) {
    let d_model = num_heads * head_dim;
    if n_queries == 0 {
        return;
    }
    assert!(
        ctx_batch.len() >= n_queries * d_model,
        "attend_shared_kv_prepacked: ctx_batch buffer too short"
    );
    if n_keys == 0 {
        ctx_batch[..n_queries * d_model].fill(0.0);
        return;
    }
    let n_pad16 = n_keys.div_ceil(16) * 16;
    let n_pad = kv_kt_pad(tier, n_keys);
    assert!(
        q_batch.len() >= n_queries * d_model,
        "attend_shared_kv_prepacked: q_batch buffer too short"
    );
    assert!(
        kt_all.len() >= d_model * n_pad && vh_all.len() >= n_keys * d_model,
        "attend_shared_kv_prepacked: kt_all/vh_all buffers too short"
    );
    assert!(
        mask_bias.len() >= n_pad16,
        "attend_shared_kv_prepacked: mask_bias buffer too short"
    );
    assert!(
        probs_buf.len() >= 4 * n_pad16,
        "attend_shared_kv_prepacked: probs_buf buffer too short"
    );

    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::attend_shared_kv_prepacked(
                n_queries,
                n_keys,
                num_heads,
                head_dim,
                q_batch,
                kt_all,
                vh_all,
                &mask_bias[..n_pad16],
                probs_buf,
                ctx_batch,
            )
        },
        SimdTier::Avx2 => unsafe {
            avx2::attend_shared_kv_prepacked(
                n_queries,
                n_keys,
                num_heads,
                head_dim,
                q_batch,
                kt_all,
                vh_all,
                &mask_bias[..n_pad],
                probs_buf,
                ctx_batch,
            )
        },
        SimdTier::Scalar => scalar::attend_shared_kv_prepacked(
            n_queries,
            n_keys,
            num_heads,
            head_dim,
            q_batch,
            kt_all,
            vh_all,
            &mask_bias[..n_keys],
            probs_buf,
            ctx_batch,
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::attend_shared_kv_prepacked(
            n_queries,
            n_keys,
            num_heads,
            head_dim,
            q_batch,
            kt_all,
            vh_all,
            &mask_bias[..n_keys],
            probs_buf,
            ctx_batch,
        );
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
    assert_eq!(x.len(), acc.len(), "axpy_f32: slice length mismatch");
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
    assert_eq!(acc.len(), delta.len(), "add_inplace: slice length mismatch");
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
    assert!(
        x.len() == out.len() && x.len().is_multiple_of(16) && gamma.len() >= x.len(),
        "rms_norm_into: invalid lengths"
    );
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

/// In-place RMSNorm: `buf[j] = buf[j] * inv_rms * gamma[j]` (`len % 16 == 0`).
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn rms_norm_inplace(tier: SimdTier, buf: &mut [f32], gamma: &[f32], eps: f32) {
    assert!(
        buf.len().is_multiple_of(16) && gamma.len() >= buf.len(),
        "rms_norm_inplace: invalid lengths"
    );
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::rms_norm_inplace(buf, gamma, eps) },
        SimdTier::Avx2 => unsafe { avx2::rms_norm_inplace(buf, gamma, eps) },
        SimdTier::Scalar => scalar::rms_norm_inplace(buf, gamma, eps),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::rms_norm_inplace(buf, gamma, eps);
    }
}

/// Fused RMSNorm + FiLM: `out[j] = (1.0 + film_g[j]) * (x[j] * inv_rms * gamma[j]) + film_b[j]`.
#[cfg_attr(not(test), allow(dead_code))]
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
    assert!(
        x.len() == out.len()
            && x.len().is_multiple_of(16)
            && gamma.len() >= x.len()
            && film_g.len() >= x.len()
            && film_b.len() >= x.len(),
        "rms_norm_film_into: invalid lengths"
    );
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

/// Exact SiLU activation in-place (supports arbitrary length).
#[inline]
pub(crate) fn silu_inplace(tier: SimdTier, buf: &mut [f32]) {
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
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn swiglu_into(tier: SimdTier, gate_up: &[f32], out: &mut [f32]) {
    let d_ff = out.len();
    assert!(
        d_ff.is_multiple_of(16) && gate_up.len() >= 2 * d_ff,
        "swiglu_into: invalid lengths"
    );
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

/// Batched RMSNorm over `n` contiguous rows of width `d` (`d % 16 == 0`), dispatching once.
#[inline]
pub(crate) fn rms_norm_batch_into(
    tier: SimdTier,
    n: usize,
    d: usize,
    x: &[f32],
    gamma: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let total = n.checked_mul(d).expect("rms_norm_batch_into: n * d overflow");
    assert!(
        d.is_multiple_of(16) && x.len() >= total && out.len() >= total && gamma.len() >= d,
        "rms_norm_batch_into: invalid lengths"
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::rms_norm_batch_into(n, d, x, gamma, eps, out) },
        SimdTier::Avx2 => unsafe { avx2::rms_norm_batch_into(n, d, x, gamma, eps, out) },
        SimdTier::Scalar => scalar::rms_norm_batch_into(n, d, x, gamma, eps, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::rms_norm_batch_into(n, d, x, gamma, eps, out);
    }
}

/// Batched in-place RMSNorm over `n` contiguous rows of width `d` (`d % 16 == 0`), dispatching once.
#[inline]
pub(crate) fn rms_norm_batch_inplace(
    tier: SimdTier,
    n: usize,
    d: usize,
    buf: &mut [f32],
    gamma: &[f32],
    eps: f32,
) {
    let total = n.checked_mul(d).expect("rms_norm_batch_inplace: n * d overflow");
    assert!(
        d.is_multiple_of(16) && buf.len() >= total && gamma.len() >= d,
        "rms_norm_batch_inplace: invalid lengths"
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::rms_norm_batch_inplace(n, d, buf, gamma, eps) },
        SimdTier::Avx2 => unsafe { avx2::rms_norm_batch_inplace(n, d, buf, gamma, eps) },
        SimdTier::Scalar => scalar::rms_norm_batch_inplace(n, d, buf, gamma, eps),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::rms_norm_batch_inplace(n, d, buf, gamma, eps);
    }
}

/// Batched fused RMSNorm + FiLM over `n` contiguous rows of width `d` (`d % 16 == 0`), dispatching once.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rms_norm_film_batch_into(
    tier: SimdTier,
    n: usize,
    d: usize,
    x: &[f32],
    gamma: &[f32],
    film_g: &[f32],
    film_b: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let total = n.checked_mul(d).expect("rms_norm_film_batch_into: n * d overflow");
    assert!(
        d.is_multiple_of(16)
            && x.len() >= total
            && out.len() >= total
            && gamma.len() >= d
            && film_g.len() >= d
            && film_b.len() >= d,
        "rms_norm_film_batch_into: invalid lengths"
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::rms_norm_film_batch_into(n, d, x, gamma, film_g, film_b, eps, out)
        },
        SimdTier::Avx2 => unsafe {
            avx2::rms_norm_film_batch_into(n, d, x, gamma, film_g, film_b, eps, out)
        },
        SimdTier::Scalar => {
            scalar::rms_norm_film_batch_into(n, d, x, gamma, film_g, film_b, eps, out)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::rms_norm_film_batch_into(n, d, x, gamma, film_g, film_b, eps, out);
    }
}

/// Batched SwiGLU over `n` rows (`gate_up[n, 2*d_ff] -> out[n, d_ff]`, `d_ff % 16 == 0`), dispatching once.
#[inline]
pub(crate) fn swiglu_batch_into(
    tier: SimdTier,
    n: usize,
    d_ff: usize,
    gate_up: &[f32],
    out: &mut [f32],
) {
    let out_needed = n.checked_mul(d_ff).expect("swiglu_batch_into: n * d_ff overflow");
    let in_needed = out_needed.checked_mul(2).expect("swiglu_batch_into: n * 2 * d_ff overflow");
    assert!(
        d_ff.is_multiple_of(16) && gate_up.len() >= in_needed && out.len() >= out_needed,
        "swiglu_batch_into: invalid lengths"
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::swiglu_batch_into(n, d_ff, gate_up, out) },
        SimdTier::Avx2 => unsafe { avx2::swiglu_batch_into(n, d_ff, gate_up, out) },
        SimdTier::Scalar => scalar::swiglu_batch_into(n, d_ff, gate_up, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::swiglu_batch_into(n, d_ff, gate_up, out);
    }
}

/// Batched 2-output dot product + bias over `n` rows of width `d`, dispatching once.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dot2_batch_bias(
    tier: SimdTier,
    n: usize,
    d: usize,
    x: &[f32],
    w0: &[f32],
    w1: &[f32],
    b0: f32,
    b1: f32,
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let x_needed = n.checked_mul(d).expect("dot2_batch_bias: n * d overflow");
    assert!(
        x.len() >= x_needed && w0.len() >= d && w1.len() >= d && out0.len() >= n && out1.len() >= n,
        "dot2_batch_bias: buffer too short"
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::dot2_batch_bias(n, d, x, w0, w1, b0, b1, out0, out1)
        },
        SimdTier::Avx2 => unsafe { avx2::dot2_batch_bias(n, d, x, w0, w1, b0, b1, out0, out1) },
        SimdTier::Scalar => scalar::dot2_batch_bias(n, d, x, w0, w1, b0, b1, out0, out1),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::dot2_batch_bias(n, d, x, w0, w1, b0, b1, out0, out1);
    }
}

/// Row RMSNorm returning `(min, max)` of `out` in the same pass (`len % 16 == 0`).
#[inline]
pub(crate) fn rms_norm_row_with_minmax(
    tier: SimdTier,
    x: &[f32],
    gamma: &[f32],
    eps: f32,
    out: &mut [f32],
) -> (f32, f32) {
    assert!(
        x.len() == out.len() && x.len().is_multiple_of(16) && gamma.len() >= x.len(),
        "rms_norm_row_with_minmax: invalid lengths"
    );
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::rms_norm_row_with_minmax(x, gamma, eps, out) },
        SimdTier::Avx2 => unsafe { avx2::rms_norm_row_with_minmax(x, gamma, eps, out) },
        SimdTier::Scalar => scalar::rms_norm_row_with_minmax(x, gamma, eps, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::rms_norm_row_with_minmax(x, gamma, eps, out)
    }
}

/// Row RMSNorm + FiLM returning `(min, max)` of `out` in the same pass (`len % 16 == 0`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rms_norm_film_row_with_minmax(
    tier: SimdTier,
    x: &[f32],
    gamma: &[f32],
    film_g: &[f32],
    film_b: &[f32],
    eps: f32,
    out: &mut [f32],
) -> (f32, f32) {
    assert!(
        x.len() == out.len()
            && x.len().is_multiple_of(16)
            && gamma.len() >= x.len()
            && film_g.len() >= x.len()
            && film_b.len() >= x.len(),
        "rms_norm_film_row_with_minmax: invalid lengths"
    );
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::rms_norm_film_row_with_minmax(x, gamma, film_g, film_b, eps, out)
        },
        SimdTier::Avx2 => unsafe {
            avx2::rms_norm_film_row_with_minmax(x, gamma, film_g, film_b, eps, out)
        },
        SimdTier::Scalar => {
            scalar::rms_norm_film_row_with_minmax(x, gamma, film_g, film_b, eps, out)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::rms_norm_film_row_with_minmax(x, gamma, film_g, film_b, eps, out)
    }
}

/// Out-of-place batched LayerNorm (`out[r] = LayerNorm(x[r], g, b)`) over `rows` rows of width
/// `d` (`d % 16 == 0`), dispatching once on `tier` and preserving exact `layer_norm_inplace` math.
#[inline]
pub(crate) fn layer_norm_batch_out(
    tier: SimdTier,
    rows: usize,
    d: usize,
    x: &[f32],
    g: &[f32],
    b: &[f32],
    out: &mut [f32],
) {
    let total = rows.checked_mul(d).expect("layer_norm_batch_out: rows * d overflow");
    assert!(
        d.is_multiple_of(16)
            && x.len() >= total
            && out.len() >= total
            && g.len() >= d
            && b.len() >= d,
        "layer_norm_batch_out: invalid lengths"
    );
    if rows == 0 || d == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::layer_norm_batch_out(rows, d, x, g, b, out) },
        SimdTier::Avx2 => unsafe { avx2::layer_norm_batch_out(rows, d, x, g, b, out) },
        SimdTier::Scalar => scalar::layer_norm_batch_out(rows, d, x, g, b, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::layer_norm_batch_out(rows, d, x, g, b, out);
    }
}

/// Out-of-place batched LayerNorm writing normalized rows into `out[..rows * d]` AND per-row
/// `(min, max)` extrema into `out_mins[..rows]` / `out_maxs[..rows]` (`d % 16 == 0`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn layer_norm_batch_out_with_minmax(
    tier: SimdTier,
    rows: usize,
    d: usize,
    x: &[f32],
    g: &[f32],
    b: &[f32],
    out: &mut [f32],
    out_mins: &mut [f32],
    out_maxs: &mut [f32],
) {
    let total = rows
        .checked_mul(d)
        .expect("layer_norm_batch_out_with_minmax: rows * d overflow");
    assert!(
        d.is_multiple_of(16)
            && x.len() >= total
            && out.len() >= total
            && g.len() >= d
            && b.len() >= d
            && out_mins.len() >= rows
            && out_maxs.len() >= rows,
        "layer_norm_batch_out_with_minmax: invalid lengths"
    );
    if rows == 0 || d == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe {
            avx512::layer_norm_batch_out_with_minmax(rows, d, x, g, b, out, out_mins, out_maxs)
        },
        SimdTier::Avx2 => unsafe {
            avx2::layer_norm_batch_out_with_minmax(rows, d, x, g, b, out, out_mins, out_maxs)
        },
        SimdTier::Scalar => {
            scalar::layer_norm_batch_out_with_minmax(rows, d, x, g, b, out, out_mins, out_maxs)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::layer_norm_batch_out_with_minmax(rows, d, x, g, b, out, out_mins, out_maxs);
    }
}

/// Row SwiGLU returning `(min, max)` of `out` in the same pass (`d_ff % 16 == 0`).
#[inline]
pub(crate) fn swiglu_row_with_minmax(tier: SimdTier, gate_up: &[f32], out: &mut [f32]) -> (f32, f32) {
    let d_ff = out.len();
    assert!(
        d_ff.is_multiple_of(16) && gate_up.len() >= 2 * d_ff,
        "swiglu_row_with_minmax: invalid lengths"
    );
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { avx512::swiglu_row_with_minmax(gate_up, out) },
        SimdTier::Avx2 => unsafe { avx2::swiglu_row_with_minmax(gate_up, out) },
        SimdTier::Scalar => scalar::swiglu_row_with_minmax(gate_up, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        scalar::swiglu_row_with_minmax(gate_up, out)
    }
}

// ---------------------------------------------------------------------------
// AVX-512F + FMA kernels (16-wide f32, 32 ZMM registers — Zen 5 peak path)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
const BIAS_NONE: u8 = 0;
#[cfg(target_arch = "x86_64")]
const BIAS_STATIC: u8 = 1;
#[cfg(target_arch = "x86_64")]
const BIAS_SMOLGEN: u8 = 2;

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512 {
    use super::*;

    /// Exact GELU(x) in 16-wide AVX-512F (A&S 7.1.26 + Cody-Waite expf, max err < 5e-7).
    #[allow(clippy::excessive_precision)]
    #[inline(always)]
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

    /// 2-wide exact GELU(x) in 16-wide AVX-512F (bit-identical to two `gelu_zmm` calls, saturating
    /// both Zen-5 512-bit FMA pipes).
    #[allow(clippy::excessive_precision)]
    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn gelu_zmm_x2(x0: __m512, x1: __m512) -> (__m512, __m512) {
        let inv_sqrt_2 = _mm512_set1_ps(core::f32::consts::FRAC_1_SQRT_2);
        let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
        let sign_mask = _mm512_set1_epi32(0x8000_0000u32 as i32);
        let one = _mm512_set1_ps(1.0);
        let zero = _mm512_setzero_ps();
        let p = _mm512_set1_ps(0.3275911);
        let a5 = _mm512_set1_ps(1.061405429);
        let a4 = _mm512_set1_ps(-1.453152027);
        let a3 = _mm512_set1_ps(1.421413741);
        let a2 = _mm512_set1_ps(-0.284496736);
        let a1 = _mm512_set1_ps(0.254829592);
        let floor = _mm512_set1_ps(-87.0);
        let log2e = _mm512_set1_ps(core::f32::consts::LOG2_E);
        let ln2_hi = _mm512_set1_ps(-0.693145751953125);
        let ln2_lo = _mm512_set1_ps(-1.428606765330187e-6);
        let c5 = _mm512_set1_ps(1.0 / 120.0);
        let c4 = _mm512_set1_ps(1.0 / 24.0);
        let c3 = _mm512_set1_ps(1.0 / 6.0);
        let half = _mm512_set1_ps(0.5);

        let xs0 = _mm512_mul_ps(x0, inv_sqrt_2);
        let xs1 = _mm512_mul_ps(x1, inv_sqrt_2);
        let ax0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(xs0), abs_mask));
        let ax1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(xs1), abs_mask));
        let sgn0 = _mm512_and_si512(_mm512_castps_si512(xs0), sign_mask);
        let sgn1 = _mm512_and_si512(_mm512_castps_si512(xs1), sign_mask);

        let den0 = _mm512_fmadd_ps(p, ax0, one);
        let den1 = _mm512_fmadd_ps(p, ax1, one);
        let r0 = _mm512_rcp14_ps(den0);
        let r1 = _mm512_rcp14_ps(den1);
        let t0 = _mm512_fmadd_ps(r0, _mm512_fnmadd_ps(den0, r0, one), r0);
        let t1 = _mm512_fmadd_ps(r1, _mm512_fnmadd_ps(den1, r1, one), r1);

        let mut poly0 = _mm512_fmadd_ps(a5, t0, a4);
        let mut poly1 = _mm512_fmadd_ps(a5, t1, a4);
        poly0 = _mm512_fmadd_ps(poly0, t0, a3);
        poly1 = _mm512_fmadd_ps(poly1, t1, a3);
        poly0 = _mm512_fmadd_ps(poly0, t0, a2);
        poly1 = _mm512_fmadd_ps(poly1, t1, a2);
        poly0 = _mm512_fmadd_ps(poly0, t0, a1);
        poly1 = _mm512_fmadd_ps(poly1, t1, a1);
        poly0 = _mm512_mul_ps(poly0, t0);
        poly1 = _mm512_mul_ps(poly1, t1);

        let z0 = _mm512_max_ps(_mm512_fnmadd_ps(ax0, ax0, zero), floor);
        let z1 = _mm512_max_ps(_mm512_fnmadd_ps(ax1, ax1, zero), floor);
        let k0 = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(z0, log2e));
        let k1 = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(z1, log2e));
        let rem0 = _mm512_fmadd_ps(k0, ln2_lo, _mm512_fmadd_ps(k0, ln2_hi, z0));
        let rem1 = _mm512_fmadd_ps(k1, ln2_lo, _mm512_fmadd_ps(k1, ln2_hi, z1));

        let mut e0 = _mm512_fmadd_ps(c5, rem0, c4);
        let mut e1 = _mm512_fmadd_ps(c5, rem1, c4);
        e0 = _mm512_fmadd_ps(e0, rem0, c3);
        e1 = _mm512_fmadd_ps(e1, rem1, c3);
        e0 = _mm512_fmadd_ps(e0, rem0, half);
        e1 = _mm512_fmadd_ps(e1, rem1, half);
        e0 = _mm512_fmadd_ps(e0, rem0, one);
        e1 = _mm512_fmadd_ps(e1, rem1, one);
        e0 = _mm512_fmadd_ps(e0, rem0, one);
        e1 = _mm512_fmadd_ps(e1, rem1, one);
        let exp0 = _mm512_scalef_ps(e0, k0);
        let exp1 = _mm512_scalef_ps(e1, k1);

        let erf0 = _mm512_castsi512_ps(_mm512_xor_si512(
            _mm512_castps_si512(_mm512_fnmadd_ps(poly0, exp0, one)),
            sgn0,
        ));
        let erf1 = _mm512_castsi512_ps(_mm512_xor_si512(
            _mm512_castps_si512(_mm512_fnmadd_ps(poly1, exp1, one)),
            sgn1,
        ));
        (
            _mm512_mul_ps(_mm512_mul_ps(half, x0), _mm512_add_ps(one, erf0)),
            _mm512_mul_ps(_mm512_mul_ps(half, x1), _mm512_add_ps(one, erf1)),
        )
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn gelu_inplace(buf: &mut [f32]) {
        let ptr = buf.as_mut_ptr();
        let len = buf.len();
        let mut i = 0;
        while i + 32 <= len {
            unsafe {
                let (v0, v1) = gelu_zmm_x2(_mm512_loadu_ps(ptr.add(i)), _mm512_loadu_ps(ptr.add(i + 16)));
                _mm512_storeu_ps(ptr.add(i), v0);
                _mm512_storeu_ps(ptr.add(i + 16), v1);
            }
            i += 32;
        }
        while i + 16 <= len {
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

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn dot2_row_inline(x: &[f32], w0: &[f32], w1: &[f32]) -> (f32, f32) {
        let n = x.len();
        let mut i = 0usize;
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        unsafe {
            let xp = x.as_ptr();
            let p0 = w0.as_ptr();
            let p1 = w1.as_ptr();
            while i + 16 <= n {
                let vx = _mm512_loadu_ps(xp.add(i));
                acc0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(p0.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(p1.add(i)), acc1);
                i += 16;
            }
        }
        let mut s0 = _mm512_reduce_add_ps(acc0);
        let mut s1 = _mm512_reduce_add_ps(acc1);
        while i < n {
            let xv = x[i];
            s0 += xv * w0[i];
            s1 += xv * w1[i];
            i += 1;
        }
        (s0, s1)
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn dot2_f32(x: &[f32], w0: &[f32], w1: &[f32]) -> (f32, f32) {
        unsafe { dot2_row_inline(x, w0, w1) }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn dot2_batch_bias(
        n: usize,
        d: usize,
        x: &[f32],
        w0: &[f32],
        w1: &[f32],
        b0: f32,
        b1: f32,
        out0: &mut [f32],
        out1: &mut [f32],
    ) {
        let w0 = &w0[..d];
        let w1 = &w1[..d];
        for i in 0..n {
            let (d0, d1) = unsafe { dot2_row_inline(&x[i * d..(i + 1) * d], w0, w1) };
            out0[i] = d0 + b0;
            out1[i] = d1 + b1;
        }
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

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn store_ps_512<const ADD_RESIDUAL: bool>(dst: *mut f32, v: __m512) {
        unsafe {
            let out = if ADD_RESIDUAL {
                _mm512_add_ps(_mm512_loadu_ps(dst), v)
            } else {
                v
            };
            _mm512_storeu_ps(dst, out);
        }
    }

    /// Specialized narrow-head 48-col AVX-512 microkernel (`8x48`, `4x48`, `2x48`, `1x48`).
    /// Single K-pass reusing each input broadcast across all 3 ZMM output vectors (`<= 28` ZMMs,
    /// zero spills), preserving ascending K order and bias initialization (0-ULP bit-exact).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn gemm_packed_tail48<const ADD_RESIDUAL: bool>(
        n: usize,
        d_in: usize,
        d_out: usize,
        inputs: *const f32,
        panel_ptr: *const f32,
        bp: *const f32,
        out_col: *mut f32,
    ) {
        unsafe {
            if n == 1 {
                let mut c0 = _mm512_loadu_ps(bp);
                let mut c1 = _mm512_loadu_ps(bp.add(16));
                let mut c2 = _mm512_loadu_ps(bp.add(32));
                let mut wp = panel_ptr;
                for i in 0..d_in {
                    let xv = _mm512_set1_ps(*inputs.add(i));
                    c0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), c0);
                    c1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(16)), c1);
                    c2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(32)), c2);
                    wp = wp.add(64);
                }
                store_ps_512::<ADD_RESIDUAL>(out_col, c0);
                store_ps_512::<ADD_RESIDUAL>(out_col.add(16), c1);
                store_ps_512::<ADD_RESIDUAL>(out_col.add(32), c2);
                return;
            }
            let mut row = 0usize;
            while row + 8 <= n {
                let b0 = _mm512_loadu_ps(bp);
                let b1 = _mm512_loadu_ps(bp.add(16));
                let b2 = _mm512_loadu_ps(bp.add(32));
                let (mut c00, mut c01, mut c02) = (b0, b1, b2);
                let (mut c10, mut c11, mut c12) = (b0, b1, b2);
                let (mut c20, mut c21, mut c22) = (b0, b1, b2);
                let (mut c30, mut c31, mut c32) = (b0, b1, b2);
                let (mut c40, mut c41, mut c42) = (b0, b1, b2);
                let (mut c50, mut c51, mut c52) = (b0, b1, b2);
                let (mut c60, mut c61, mut c62) = (b0, b1, b2);
                let (mut c70, mut c71, mut c72) = (b0, b1, b2);

                let x0p = inputs.add(row * d_in);
                let x1p = x0p.add(d_in);
                let x2p = x1p.add(d_in);
                let x3p = x2p.add(d_in);
                let x4p = x3p.add(d_in);
                let x5p = x4p.add(d_in);
                let x6p = x5p.add(d_in);
                let x7p = x6p.add(d_in);
                let mut wp = panel_ptr;

                for i in 0..d_in {
                    let w0 = _mm512_loadu_ps(wp);
                    let w1 = _mm512_loadu_ps(wp.add(16));
                    let w2 = _mm512_loadu_ps(wp.add(32));

                    let x0 = _mm512_set1_ps(*x0p.add(i));
                    c00 = _mm512_fmadd_ps(x0, w0, c00);
                    c01 = _mm512_fmadd_ps(x0, w1, c01);
                    c02 = _mm512_fmadd_ps(x0, w2, c02);

                    let x1 = _mm512_set1_ps(*x1p.add(i));
                    c10 = _mm512_fmadd_ps(x1, w0, c10);
                    c11 = _mm512_fmadd_ps(x1, w1, c11);
                    c12 = _mm512_fmadd_ps(x1, w2, c12);

                    let x2 = _mm512_set1_ps(*x2p.add(i));
                    c20 = _mm512_fmadd_ps(x2, w0, c20);
                    c21 = _mm512_fmadd_ps(x2, w1, c21);
                    c22 = _mm512_fmadd_ps(x2, w2, c22);

                    let x3 = _mm512_set1_ps(*x3p.add(i));
                    c30 = _mm512_fmadd_ps(x3, w0, c30);
                    c31 = _mm512_fmadd_ps(x3, w1, c31);
                    c32 = _mm512_fmadd_ps(x3, w2, c32);

                    let x4 = _mm512_set1_ps(*x4p.add(i));
                    c40 = _mm512_fmadd_ps(x4, w0, c40);
                    c41 = _mm512_fmadd_ps(x4, w1, c41);
                    c42 = _mm512_fmadd_ps(x4, w2, c42);

                    let x5 = _mm512_set1_ps(*x5p.add(i));
                    c50 = _mm512_fmadd_ps(x5, w0, c50);
                    c51 = _mm512_fmadd_ps(x5, w1, c51);
                    c52 = _mm512_fmadd_ps(x5, w2, c52);

                    let x6 = _mm512_set1_ps(*x6p.add(i));
                    c60 = _mm512_fmadd_ps(x6, w0, c60);
                    c61 = _mm512_fmadd_ps(x6, w1, c61);
                    c62 = _mm512_fmadd_ps(x6, w2, c62);

                    let x7 = _mm512_set1_ps(*x7p.add(i));
                    c70 = _mm512_fmadd_ps(x7, w0, c70);
                    c71 = _mm512_fmadd_ps(x7, w1, c71);
                    c72 = _mm512_fmadd_ps(x7, w2, c72);

                    wp = wp.add(64);
                }

                let o0 = out_col.add(row * d_out);
                store_ps_512::<ADD_RESIDUAL>(o0, c00);
                store_ps_512::<ADD_RESIDUAL>(o0.add(16), c01);
                store_ps_512::<ADD_RESIDUAL>(o0.add(32), c02);
                let o1 = o0.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o1, c10);
                store_ps_512::<ADD_RESIDUAL>(o1.add(16), c11);
                store_ps_512::<ADD_RESIDUAL>(o1.add(32), c12);
                let o2 = o1.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o2, c20);
                store_ps_512::<ADD_RESIDUAL>(o2.add(16), c21);
                store_ps_512::<ADD_RESIDUAL>(o2.add(32), c22);
                let o3 = o2.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o3, c30);
                store_ps_512::<ADD_RESIDUAL>(o3.add(16), c31);
                store_ps_512::<ADD_RESIDUAL>(o3.add(32), c32);
                let o4 = o3.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o4, c40);
                store_ps_512::<ADD_RESIDUAL>(o4.add(16), c41);
                store_ps_512::<ADD_RESIDUAL>(o4.add(32), c42);
                let o5 = o4.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o5, c50);
                store_ps_512::<ADD_RESIDUAL>(o5.add(16), c51);
                store_ps_512::<ADD_RESIDUAL>(o5.add(32), c52);
                let o6 = o5.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o6, c60);
                store_ps_512::<ADD_RESIDUAL>(o6.add(16), c61);
                store_ps_512::<ADD_RESIDUAL>(o6.add(32), c62);
                let o7 = o6.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o7, c70);
                store_ps_512::<ADD_RESIDUAL>(o7.add(16), c71);
                store_ps_512::<ADD_RESIDUAL>(o7.add(32), c72);
                row += 8;
            }
            let b0 = _mm512_loadu_ps(bp);
            let b1 = _mm512_loadu_ps(bp.add(16));
            let b2 = _mm512_loadu_ps(bp.add(32));
            if row + 4 <= n {
                let (mut c00, mut c01, mut c02) = (b0, b1, b2);
                let (mut c10, mut c11, mut c12) = (b0, b1, b2);
                let (mut c20, mut c21, mut c22) = (b0, b1, b2);
                let (mut c30, mut c31, mut c32) = (b0, b1, b2);

                let x0p = inputs.add(row * d_in);
                let x1p = x0p.add(d_in);
                let x2p = x1p.add(d_in);
                let x3p = x2p.add(d_in);
                let mut wp = panel_ptr;

                for i in 0..d_in {
                    let w0 = _mm512_loadu_ps(wp);
                    let w1 = _mm512_loadu_ps(wp.add(16));
                    let w2 = _mm512_loadu_ps(wp.add(32));

                    let x0 = _mm512_set1_ps(*x0p.add(i));
                    c00 = _mm512_fmadd_ps(x0, w0, c00);
                    c01 = _mm512_fmadd_ps(x0, w1, c01);
                    c02 = _mm512_fmadd_ps(x0, w2, c02);

                    let x1 = _mm512_set1_ps(*x1p.add(i));
                    c10 = _mm512_fmadd_ps(x1, w0, c10);
                    c11 = _mm512_fmadd_ps(x1, w1, c11);
                    c12 = _mm512_fmadd_ps(x1, w2, c12);

                    let x2 = _mm512_set1_ps(*x2p.add(i));
                    c20 = _mm512_fmadd_ps(x2, w0, c20);
                    c21 = _mm512_fmadd_ps(x2, w1, c21);
                    c22 = _mm512_fmadd_ps(x2, w2, c22);

                    let x3 = _mm512_set1_ps(*x3p.add(i));
                    c30 = _mm512_fmadd_ps(x3, w0, c30);
                    c31 = _mm512_fmadd_ps(x3, w1, c31);
                    c32 = _mm512_fmadd_ps(x3, w2, c32);

                    wp = wp.add(64);
                }

                let o0 = out_col.add(row * d_out);
                store_ps_512::<ADD_RESIDUAL>(o0, c00);
                store_ps_512::<ADD_RESIDUAL>(o0.add(16), c01);
                store_ps_512::<ADD_RESIDUAL>(o0.add(32), c02);
                let o1 = o0.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o1, c10);
                store_ps_512::<ADD_RESIDUAL>(o1.add(16), c11);
                store_ps_512::<ADD_RESIDUAL>(o1.add(32), c12);
                let o2 = o1.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o2, c20);
                store_ps_512::<ADD_RESIDUAL>(o2.add(16), c21);
                store_ps_512::<ADD_RESIDUAL>(o2.add(32), c22);
                let o3 = o2.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o3, c30);
                store_ps_512::<ADD_RESIDUAL>(o3.add(16), c31);
                store_ps_512::<ADD_RESIDUAL>(o3.add(32), c32);
                row += 4;
            }
            if row + 2 <= n {
                let (mut c00, mut c01, mut c02) = (b0, b1, b2);
                let (mut c10, mut c11, mut c12) = (b0, b1, b2);

                let x0p = inputs.add(row * d_in);
                let x1p = x0p.add(d_in);
                let mut wp = panel_ptr;

                for i in 0..d_in {
                    let w0 = _mm512_loadu_ps(wp);
                    let w1 = _mm512_loadu_ps(wp.add(16));
                    let w2 = _mm512_loadu_ps(wp.add(32));

                    let x0 = _mm512_set1_ps(*x0p.add(i));
                    c00 = _mm512_fmadd_ps(x0, w0, c00);
                    c01 = _mm512_fmadd_ps(x0, w1, c01);
                    c02 = _mm512_fmadd_ps(x0, w2, c02);

                    let x1 = _mm512_set1_ps(*x1p.add(i));
                    c10 = _mm512_fmadd_ps(x1, w0, c10);
                    c11 = _mm512_fmadd_ps(x1, w1, c11);
                    c12 = _mm512_fmadd_ps(x1, w2, c12);

                    wp = wp.add(64);
                }

                let o0 = out_col.add(row * d_out);
                store_ps_512::<ADD_RESIDUAL>(o0, c00);
                store_ps_512::<ADD_RESIDUAL>(o0.add(16), c01);
                store_ps_512::<ADD_RESIDUAL>(o0.add(32), c02);
                let o1 = o0.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o1, c10);
                store_ps_512::<ADD_RESIDUAL>(o1.add(16), c11);
                store_ps_512::<ADD_RESIDUAL>(o1.add(32), c12);
                row += 2;
            }
            if row < n {
                let (mut c0, mut c1, mut c2) = (b0, b1, b2);
                let xp = inputs.add(row * d_in);
                let mut wp = panel_ptr;
                for i in 0..d_in {
                    let xv = _mm512_set1_ps(*xp.add(i));
                    c0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), c0);
                    c1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(16)), c1);
                    c2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(32)), c2);
                    wp = wp.add(64);
                }
                let op = out_col.add(row * d_out);
                store_ps_512::<ADD_RESIDUAL>(op, c0);
                store_ps_512::<ADD_RESIDUAL>(op.add(16), c1);
                store_ps_512::<ADD_RESIDUAL>(op.add(32), c2);
            }
        }
    }

    /// Specialized narrow-head 32-col AVX-512 microkernel (`8x32`, `4x32`, `2x32`, `1x32`).
    /// Single K-pass reusing each input broadcast across both ZMM output vectors (`<= 19` ZMMs,
    /// zero spills), preserving ascending K order and bias initialization (0-ULP bit-exact).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn gemm_packed_tail32<const ADD_RESIDUAL: bool>(
        n: usize,
        d_in: usize,
        d_out: usize,
        inputs: *const f32,
        panel_ptr: *const f32,
        bp: *const f32,
        out_col: *mut f32,
    ) {
        unsafe {
            let b0 = _mm512_loadu_ps(bp);
            let b1 = _mm512_loadu_ps(bp.add(16));
            if n == 1 {
                let (mut c0, mut c1) = (b0, b1);
                let mut wp = panel_ptr;
                for i in 0..d_in {
                    let xv = _mm512_set1_ps(*inputs.add(i));
                    c0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), c0);
                    c1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(16)), c1);
                    wp = wp.add(64);
                }
                store_ps_512::<ADD_RESIDUAL>(out_col, c0);
                store_ps_512::<ADD_RESIDUAL>(out_col.add(16), c1);
                return;
            }
            let mut row = 0usize;
            while row + 8 <= n {
                let (mut c00, mut c01) = (b0, b1);
                let (mut c10, mut c11) = (b0, b1);
                let (mut c20, mut c21) = (b0, b1);
                let (mut c30, mut c31) = (b0, b1);
                let (mut c40, mut c41) = (b0, b1);
                let (mut c50, mut c51) = (b0, b1);
                let (mut c60, mut c61) = (b0, b1);
                let (mut c70, mut c71) = (b0, b1);

                let x0p = inputs.add(row * d_in);
                let x1p = x0p.add(d_in);
                let x2p = x1p.add(d_in);
                let x3p = x2p.add(d_in);
                let x4p = x3p.add(d_in);
                let x5p = x4p.add(d_in);
                let x6p = x5p.add(d_in);
                let x7p = x6p.add(d_in);
                let mut wp = panel_ptr;

                for i in 0..d_in {
                    let w0 = _mm512_loadu_ps(wp);
                    let w1 = _mm512_loadu_ps(wp.add(16));

                    let x0 = _mm512_set1_ps(*x0p.add(i));
                    c00 = _mm512_fmadd_ps(x0, w0, c00);
                    c01 = _mm512_fmadd_ps(x0, w1, c01);

                    let x1 = _mm512_set1_ps(*x1p.add(i));
                    c10 = _mm512_fmadd_ps(x1, w0, c10);
                    c11 = _mm512_fmadd_ps(x1, w1, c11);

                    let x2 = _mm512_set1_ps(*x2p.add(i));
                    c20 = _mm512_fmadd_ps(x2, w0, c20);
                    c21 = _mm512_fmadd_ps(x2, w1, c21);

                    let x3 = _mm512_set1_ps(*x3p.add(i));
                    c30 = _mm512_fmadd_ps(x3, w0, c30);
                    c31 = _mm512_fmadd_ps(x3, w1, c31);

                    let x4 = _mm512_set1_ps(*x4p.add(i));
                    c40 = _mm512_fmadd_ps(x4, w0, c40);
                    c41 = _mm512_fmadd_ps(x4, w1, c41);

                    let x5 = _mm512_set1_ps(*x5p.add(i));
                    c50 = _mm512_fmadd_ps(x5, w0, c50);
                    c51 = _mm512_fmadd_ps(x5, w1, c51);

                    let x6 = _mm512_set1_ps(*x6p.add(i));
                    c60 = _mm512_fmadd_ps(x6, w0, c60);
                    c61 = _mm512_fmadd_ps(x6, w1, c61);

                    let x7 = _mm512_set1_ps(*x7p.add(i));
                    c70 = _mm512_fmadd_ps(x7, w0, c70);
                    c71 = _mm512_fmadd_ps(x7, w1, c71);

                    wp = wp.add(64);
                }

                let o0 = out_col.add(row * d_out);
                store_ps_512::<ADD_RESIDUAL>(o0, c00);
                store_ps_512::<ADD_RESIDUAL>(o0.add(16), c01);
                let o1 = o0.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o1, c10);
                store_ps_512::<ADD_RESIDUAL>(o1.add(16), c11);
                let o2 = o1.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o2, c20);
                store_ps_512::<ADD_RESIDUAL>(o2.add(16), c21);
                let o3 = o2.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o3, c30);
                store_ps_512::<ADD_RESIDUAL>(o3.add(16), c31);
                let o4 = o3.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o4, c40);
                store_ps_512::<ADD_RESIDUAL>(o4.add(16), c41);
                let o5 = o4.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o5, c50);
                store_ps_512::<ADD_RESIDUAL>(o5.add(16), c51);
                let o6 = o5.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o6, c60);
                store_ps_512::<ADD_RESIDUAL>(o6.add(16), c61);
                let o7 = o6.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o7, c70);
                store_ps_512::<ADD_RESIDUAL>(o7.add(16), c71);
                row += 8;
            }
            if row + 4 <= n {
                let (mut c00, mut c01) = (b0, b1);
                let (mut c10, mut c11) = (b0, b1);
                let (mut c20, mut c21) = (b0, b1);
                let (mut c30, mut c31) = (b0, b1);

                let x0p = inputs.add(row * d_in);
                let x1p = x0p.add(d_in);
                let x2p = x1p.add(d_in);
                let x3p = x2p.add(d_in);
                let mut wp = panel_ptr;

                for i in 0..d_in {
                    let w0 = _mm512_loadu_ps(wp);
                    let w1 = _mm512_loadu_ps(wp.add(16));

                    let x0 = _mm512_set1_ps(*x0p.add(i));
                    c00 = _mm512_fmadd_ps(x0, w0, c00);
                    c01 = _mm512_fmadd_ps(x0, w1, c01);

                    let x1 = _mm512_set1_ps(*x1p.add(i));
                    c10 = _mm512_fmadd_ps(x1, w0, c10);
                    c11 = _mm512_fmadd_ps(x1, w1, c11);

                    let x2 = _mm512_set1_ps(*x2p.add(i));
                    c20 = _mm512_fmadd_ps(x2, w0, c20);
                    c21 = _mm512_fmadd_ps(x2, w1, c21);

                    let x3 = _mm512_set1_ps(*x3p.add(i));
                    c30 = _mm512_fmadd_ps(x3, w0, c30);
                    c31 = _mm512_fmadd_ps(x3, w1, c31);

                    wp = wp.add(64);
                }

                let o0 = out_col.add(row * d_out);
                store_ps_512::<ADD_RESIDUAL>(o0, c00);
                store_ps_512::<ADD_RESIDUAL>(o0.add(16), c01);
                let o1 = o0.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o1, c10);
                store_ps_512::<ADD_RESIDUAL>(o1.add(16), c11);
                let o2 = o1.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o2, c20);
                store_ps_512::<ADD_RESIDUAL>(o2.add(16), c21);
                let o3 = o2.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o3, c30);
                store_ps_512::<ADD_RESIDUAL>(o3.add(16), c31);
                row += 4;
            }
            if row + 2 <= n {
                let (mut c00, mut c01) = (b0, b1);
                let (mut c10, mut c11) = (b0, b1);

                let x0p = inputs.add(row * d_in);
                let x1p = x0p.add(d_in);
                let mut wp = panel_ptr;

                for i in 0..d_in {
                    let w0 = _mm512_loadu_ps(wp);
                    let w1 = _mm512_loadu_ps(wp.add(16));

                    let x0 = _mm512_set1_ps(*x0p.add(i));
                    c00 = _mm512_fmadd_ps(x0, w0, c00);
                    c01 = _mm512_fmadd_ps(x0, w1, c01);

                    let x1 = _mm512_set1_ps(*x1p.add(i));
                    c10 = _mm512_fmadd_ps(x1, w0, c10);
                    c11 = _mm512_fmadd_ps(x1, w1, c11);

                    wp = wp.add(64);
                }

                let o0 = out_col.add(row * d_out);
                store_ps_512::<ADD_RESIDUAL>(o0, c00);
                store_ps_512::<ADD_RESIDUAL>(o0.add(16), c01);
                let o1 = o0.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o1, c10);
                store_ps_512::<ADD_RESIDUAL>(o1.add(16), c11);
                row += 2;
            }
            if row < n {
                let (mut c0, mut c1) = (b0, b1);
                let xp = inputs.add(row * d_in);
                let mut wp = panel_ptr;
                for i in 0..d_in {
                    let xv = _mm512_set1_ps(*xp.add(i));
                    c0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp), c0);
                    c1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp.add(16)), c1);
                    wp = wp.add(64);
                }
                let op = out_col.add(row * d_out);
                store_ps_512::<ADD_RESIDUAL>(op, c0);
                store_ps_512::<ADD_RESIDUAL>(op.add(16), c1);
            }
        }
    }

    /// Specialized narrow-head 16-col AVX-512 microkernel (`8x16`, `4x16`, `2x16`, `1x16`).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn gemm_packed_tail16<const ADD_RESIDUAL: bool>(
        n: usize,
        d_in: usize,
        d_out: usize,
        inputs: *const f32,
        panel_ptr: *const f32,
        bp: *const f32,
        out_col: *mut f32,
    ) {
        unsafe {
            let b0 = _mm512_loadu_ps(bp);
            if n == 1 {
                let mut c0 = b0;
                let mut wp = panel_ptr;
                for i in 0..d_in {
                    c0 = _mm512_fmadd_ps(_mm512_set1_ps(*inputs.add(i)), _mm512_loadu_ps(wp), c0);
                    wp = wp.add(64);
                }
                store_ps_512::<ADD_RESIDUAL>(out_col, c0);
                return;
            }
            let mut row = 0usize;
            while row + 8 <= n {
                let (mut c0, mut c1, mut c2, mut c3) = (b0, b0, b0, b0);
                let (mut c4, mut c5, mut c6, mut c7) = (b0, b0, b0, b0);
                let x0p = inputs.add(row * d_in);
                let x1p = x0p.add(d_in);
                let x2p = x1p.add(d_in);
                let x3p = x2p.add(d_in);
                let x4p = x3p.add(d_in);
                let x5p = x4p.add(d_in);
                let x6p = x5p.add(d_in);
                let x7p = x6p.add(d_in);
                let mut wp = panel_ptr;
                for i in 0..d_in {
                    let w0 = _mm512_loadu_ps(wp);
                    c0 = _mm512_fmadd_ps(_mm512_set1_ps(*x0p.add(i)), w0, c0);
                    c1 = _mm512_fmadd_ps(_mm512_set1_ps(*x1p.add(i)), w0, c1);
                    c2 = _mm512_fmadd_ps(_mm512_set1_ps(*x2p.add(i)), w0, c2);
                    c3 = _mm512_fmadd_ps(_mm512_set1_ps(*x3p.add(i)), w0, c3);
                    c4 = _mm512_fmadd_ps(_mm512_set1_ps(*x4p.add(i)), w0, c4);
                    c5 = _mm512_fmadd_ps(_mm512_set1_ps(*x5p.add(i)), w0, c5);
                    c6 = _mm512_fmadd_ps(_mm512_set1_ps(*x6p.add(i)), w0, c6);
                    c7 = _mm512_fmadd_ps(_mm512_set1_ps(*x7p.add(i)), w0, c7);
                    wp = wp.add(64);
                }
                let o0 = out_col.add(row * d_out);
                store_ps_512::<ADD_RESIDUAL>(o0, c0);
                let o1 = o0.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o1, c1);
                let o2 = o1.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o2, c2);
                let o3 = o2.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o3, c3);
                let o4 = o3.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o4, c4);
                let o5 = o4.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o5, c5);
                let o6 = o5.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o6, c6);
                let o7 = o6.add(d_out);
                store_ps_512::<ADD_RESIDUAL>(o7, c7);
                row += 8;
            }
            if row + 4 <= n {
                let (mut c0, mut c1, mut c2, mut c3) = (b0, b0, b0, b0);
                let x0p = inputs.add(row * d_in);
                let x1p = x0p.add(d_in);
                let x2p = x1p.add(d_in);
                let x3p = x2p.add(d_in);
                let mut wp = panel_ptr;
                for i in 0..d_in {
                    let w0 = _mm512_loadu_ps(wp);
                    c0 = _mm512_fmadd_ps(_mm512_set1_ps(*x0p.add(i)), w0, c0);
                    c1 = _mm512_fmadd_ps(_mm512_set1_ps(*x1p.add(i)), w0, c1);
                    c2 = _mm512_fmadd_ps(_mm512_set1_ps(*x2p.add(i)), w0, c2);
                    c3 = _mm512_fmadd_ps(_mm512_set1_ps(*x3p.add(i)), w0, c3);
                    wp = wp.add(64);
                }
                let o0 = out_col.add(row * d_out);
                store_ps_512::<ADD_RESIDUAL>(o0, c0);
                store_ps_512::<ADD_RESIDUAL>(o0.add(d_out), c1);
                store_ps_512::<ADD_RESIDUAL>(o0.add(2 * d_out), c2);
                store_ps_512::<ADD_RESIDUAL>(o0.add(3 * d_out), c3);
                row += 4;
            }
            if row + 2 <= n {
                let (mut c0, mut c1) = (b0, b0);
                let x0p = inputs.add(row * d_in);
                let x1p = x0p.add(d_in);
                let mut wp = panel_ptr;
                for i in 0..d_in {
                    let w0 = _mm512_loadu_ps(wp);
                    c0 = _mm512_fmadd_ps(_mm512_set1_ps(*x0p.add(i)), w0, c0);
                    c1 = _mm512_fmadd_ps(_mm512_set1_ps(*x1p.add(i)), w0, c1);
                    wp = wp.add(64);
                }
                let o0 = out_col.add(row * d_out);
                store_ps_512::<ADD_RESIDUAL>(o0, c0);
                store_ps_512::<ADD_RESIDUAL>(o0.add(d_out), c1);
                row += 2;
            }
            if row < n {
                let mut c0 = b0;
                let xp = inputs.add(row * d_in);
                let mut wp = panel_ptr;
                for i in 0..d_in {
                    c0 = _mm512_fmadd_ps(_mm512_set1_ps(*xp.add(i)), _mm512_loadu_ps(wp), c0);
                    wp = wp.add(64);
                }
                store_ps_512::<ADD_RESIDUAL>(out_col.add(row * d_out), c0);
            }
        }
    }

    /// 6x64 register-blocked AVX-512 GEMM over contiguous `[O/64, K, 64]` weight panels
    /// (24 ZMM accumulators + 4 weight + 1 broadcast = 29 ZMMs, zero spills, +64 sequential
    /// weight stride, with 4x64 / 2x64 / 1x64 row tails, n==1 1x128 GEMV fast path, and
    /// specialized single-K-pass 48/32/16 narrow-head microkernels).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn gemm_packed64_impl<const ADD_RESIDUAL: bool>(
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
            // Specialized 1x128 GEMV fast path (2 adjacent panels, 8 ZMM accumulators,
            // preserving ascending K order and bias initialization).
            if n == 1 {
                let xp = inputs.as_ptr();
                let op_base = out.as_mut_ptr();
                while col + 128 <= d_out {
                    let bp = b.as_ptr().add(col);
                    let mut c0 = _mm512_loadu_ps(bp);
                    let mut c1 = _mm512_loadu_ps(bp.add(16));
                    let mut c2 = _mm512_loadu_ps(bp.add(32));
                    let mut c3 = _mm512_loadu_ps(bp.add(48));
                    let mut c4 = _mm512_loadu_ps(bp.add(64));
                    let mut c5 = _mm512_loadu_ps(bp.add(80));
                    let mut c6 = _mm512_loadu_ps(bp.add(96));
                    let mut c7 = _mm512_loadu_ps(bp.add(112));

                    let mut wp0 = w_packed.as_ptr().add(panel * panel_elems);
                    let mut wp1 = wp0.add(panel_elems);
                    for i in 0..d_in {
                        let xv = _mm512_set1_ps(*xp.add(i));
                        c0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp0), c0);
                        c1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp0.add(16)), c1);
                        c2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp0.add(32)), c2);
                        c3 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp0.add(48)), c3);
                        c4 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp1), c4);
                        c5 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp1.add(16)), c5);
                        c6 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp1.add(32)), c6);
                        c7 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp1.add(48)), c7);
                        wp0 = wp0.add(64);
                        wp1 = wp1.add(64);
                    }

                    let op = op_base.add(col);
                    store_ps_512::<ADD_RESIDUAL>(op, c0);
                    store_ps_512::<ADD_RESIDUAL>(op.add(16), c1);
                    store_ps_512::<ADD_RESIDUAL>(op.add(32), c2);
                    store_ps_512::<ADD_RESIDUAL>(op.add(48), c3);
                    store_ps_512::<ADD_RESIDUAL>(op.add(64), c4);
                    store_ps_512::<ADD_RESIDUAL>(op.add(80), c5);
                    store_ps_512::<ADD_RESIDUAL>(op.add(96), c6);
                    store_ps_512::<ADD_RESIDUAL>(op.add(112), c7);
                    col += 128;
                    panel += 2;
                }
            }
            while col + 64 <= d_out {
                let panel_ptr = w_packed.as_ptr().add(panel * panel_elems);
                let bp = b.as_ptr().add(col);

                let mut row = 0usize;
                while row + 6 <= n {
                    let b0 = _mm512_loadu_ps(bp);
                    let b1 = _mm512_loadu_ps(bp.add(16));
                    let b2 = _mm512_loadu_ps(bp.add(32));
                    let b3 = _mm512_loadu_ps(bp.add(48));
                    let (mut c00, mut c01, mut c02, mut c03) = (b0, b1, b2, b3);
                    let (mut c10, mut c11, mut c12, mut c13) = (b0, b1, b2, b3);
                    let (mut c20, mut c21, mut c22, mut c23) = (b0, b1, b2, b3);
                    let (mut c30, mut c31, mut c32, mut c33) = (b0, b1, b2, b3);
                    let (mut c40, mut c41, mut c42, mut c43) = (b0, b1, b2, b3);
                    let (mut c50, mut c51, mut c52, mut c53) = (b0, b1, b2, b3);

                    let x0p = inputs.as_ptr().add(row * d_in);
                    let x1p = x0p.add(d_in);
                    let x2p = x1p.add(d_in);
                    let x3p = x2p.add(d_in);
                    let x4p = x3p.add(d_in);
                    let x5p = x4p.add(d_in);
                    let mut wp = panel_ptr;

                    for i in 0..d_in {
                        let w0 = _mm512_loadu_ps(wp);
                        let w1 = _mm512_loadu_ps(wp.add(16));
                        let w2 = _mm512_loadu_ps(wp.add(32));
                        let w3 = _mm512_loadu_ps(wp.add(48));

                        let x0 = _mm512_set1_ps(*x0p.add(i));
                        c00 = _mm512_fmadd_ps(x0, w0, c00);
                        c01 = _mm512_fmadd_ps(x0, w1, c01);
                        c02 = _mm512_fmadd_ps(x0, w2, c02);
                        c03 = _mm512_fmadd_ps(x0, w3, c03);

                        let x1 = _mm512_set1_ps(*x1p.add(i));
                        c10 = _mm512_fmadd_ps(x1, w0, c10);
                        c11 = _mm512_fmadd_ps(x1, w1, c11);
                        c12 = _mm512_fmadd_ps(x1, w2, c12);
                        c13 = _mm512_fmadd_ps(x1, w3, c13);

                        let x2 = _mm512_set1_ps(*x2p.add(i));
                        c20 = _mm512_fmadd_ps(x2, w0, c20);
                        c21 = _mm512_fmadd_ps(x2, w1, c21);
                        c22 = _mm512_fmadd_ps(x2, w2, c22);
                        c23 = _mm512_fmadd_ps(x2, w3, c23);

                        let x3 = _mm512_set1_ps(*x3p.add(i));
                        c30 = _mm512_fmadd_ps(x3, w0, c30);
                        c31 = _mm512_fmadd_ps(x3, w1, c31);
                        c32 = _mm512_fmadd_ps(x3, w2, c32);
                        c33 = _mm512_fmadd_ps(x3, w3, c33);

                        let x4 = _mm512_set1_ps(*x4p.add(i));
                        c40 = _mm512_fmadd_ps(x4, w0, c40);
                        c41 = _mm512_fmadd_ps(x4, w1, c41);
                        c42 = _mm512_fmadd_ps(x4, w2, c42);
                        c43 = _mm512_fmadd_ps(x4, w3, c43);

                        let x5 = _mm512_set1_ps(*x5p.add(i));
                        c50 = _mm512_fmadd_ps(x5, w0, c50);
                        c51 = _mm512_fmadd_ps(x5, w1, c51);
                        c52 = _mm512_fmadd_ps(x5, w2, c52);
                        c53 = _mm512_fmadd_ps(x5, w3, c53);

                        wp = wp.add(64);
                    }

                    let o0 = out.as_mut_ptr().add(row * d_out + col);
                    store_ps_512::<ADD_RESIDUAL>(o0, c00);
                    store_ps_512::<ADD_RESIDUAL>(o0.add(16), c01);
                    store_ps_512::<ADD_RESIDUAL>(o0.add(32), c02);
                    store_ps_512::<ADD_RESIDUAL>(o0.add(48), c03);
                    let o1 = o0.add(d_out);
                    store_ps_512::<ADD_RESIDUAL>(o1, c10);
                    store_ps_512::<ADD_RESIDUAL>(o1.add(16), c11);
                    store_ps_512::<ADD_RESIDUAL>(o1.add(32), c12);
                    store_ps_512::<ADD_RESIDUAL>(o1.add(48), c13);
                    let o2 = o1.add(d_out);
                    store_ps_512::<ADD_RESIDUAL>(o2, c20);
                    store_ps_512::<ADD_RESIDUAL>(o2.add(16), c21);
                    store_ps_512::<ADD_RESIDUAL>(o2.add(32), c22);
                    store_ps_512::<ADD_RESIDUAL>(o2.add(48), c23);
                    let o3 = o2.add(d_out);
                    store_ps_512::<ADD_RESIDUAL>(o3, c30);
                    store_ps_512::<ADD_RESIDUAL>(o3.add(16), c31);
                    store_ps_512::<ADD_RESIDUAL>(o3.add(32), c32);
                    store_ps_512::<ADD_RESIDUAL>(o3.add(48), c33);
                    let o4 = o3.add(d_out);
                    store_ps_512::<ADD_RESIDUAL>(o4, c40);
                    store_ps_512::<ADD_RESIDUAL>(o4.add(16), c41);
                    store_ps_512::<ADD_RESIDUAL>(o4.add(32), c42);
                    store_ps_512::<ADD_RESIDUAL>(o4.add(48), c43);
                    let o5 = o4.add(d_out);
                    store_ps_512::<ADD_RESIDUAL>(o5, c50);
                    store_ps_512::<ADD_RESIDUAL>(o5.add(16), c51);
                    store_ps_512::<ADD_RESIDUAL>(o5.add(32), c52);
                    store_ps_512::<ADD_RESIDUAL>(o5.add(48), c53);
                    row += 6;
                }
                let b0 = _mm512_loadu_ps(bp);
                let b1 = _mm512_loadu_ps(bp.add(16));
                let b2 = _mm512_loadu_ps(bp.add(32));
                let b3 = _mm512_loadu_ps(bp.add(48));
                if row + 4 <= n {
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
                    store_ps_512::<ADD_RESIDUAL>(o0, c00);
                    store_ps_512::<ADD_RESIDUAL>(o0.add(16), c01);
                    store_ps_512::<ADD_RESIDUAL>(o0.add(32), c02);
                    store_ps_512::<ADD_RESIDUAL>(o0.add(48), c03);
                    let o1 = o0.add(d_out);
                    store_ps_512::<ADD_RESIDUAL>(o1, c10);
                    store_ps_512::<ADD_RESIDUAL>(o1.add(16), c11);
                    store_ps_512::<ADD_RESIDUAL>(o1.add(32), c12);
                    store_ps_512::<ADD_RESIDUAL>(o1.add(48), c13);
                    let o2 = o1.add(d_out);
                    store_ps_512::<ADD_RESIDUAL>(o2, c20);
                    store_ps_512::<ADD_RESIDUAL>(o2.add(16), c21);
                    store_ps_512::<ADD_RESIDUAL>(o2.add(32), c22);
                    store_ps_512::<ADD_RESIDUAL>(o2.add(48), c23);
                    let o3 = o2.add(d_out);
                    store_ps_512::<ADD_RESIDUAL>(o3, c30);
                    store_ps_512::<ADD_RESIDUAL>(o3.add(16), c31);
                    store_ps_512::<ADD_RESIDUAL>(o3.add(32), c32);
                    store_ps_512::<ADD_RESIDUAL>(o3.add(48), c33);
                    row += 4;
                }
                if row + 2 <= n {
                    let (mut c00, mut c01, mut c02, mut c03) = (b0, b1, b2, b3);
                    let (mut c10, mut c11, mut c12, mut c13) = (b0, b1, b2, b3);
                    let x0p = inputs.as_ptr().add(row * d_in);
                    let x1p = x0p.add(d_in);
                    let mut wp = panel_ptr;
                    for i in 0..d_in {
                        let x0 = _mm512_set1_ps(*x0p.add(i));
                        let x1 = _mm512_set1_ps(*x1p.add(i));
                        let w0 = _mm512_loadu_ps(wp);
                        c00 = _mm512_fmadd_ps(x0, w0, c00);
                        c10 = _mm512_fmadd_ps(x1, w0, c10);
                        let w1 = _mm512_loadu_ps(wp.add(16));
                        c01 = _mm512_fmadd_ps(x0, w1, c01);
                        c11 = _mm512_fmadd_ps(x1, w1, c11);
                        let w2 = _mm512_loadu_ps(wp.add(32));
                        c02 = _mm512_fmadd_ps(x0, w2, c02);
                        c12 = _mm512_fmadd_ps(x1, w2, c12);
                        let w3 = _mm512_loadu_ps(wp.add(48));
                        c03 = _mm512_fmadd_ps(x0, w3, c03);
                        c13 = _mm512_fmadd_ps(x1, w3, c13);
                        wp = wp.add(64);
                    }
                    let o0 = out.as_mut_ptr().add(row * d_out + col);
                    store_ps_512::<ADD_RESIDUAL>(o0, c00);
                    store_ps_512::<ADD_RESIDUAL>(o0.add(16), c01);
                    store_ps_512::<ADD_RESIDUAL>(o0.add(32), c02);
                    store_ps_512::<ADD_RESIDUAL>(o0.add(48), c03);
                    let o1 = o0.add(d_out);
                    store_ps_512::<ADD_RESIDUAL>(o1, c10);
                    store_ps_512::<ADD_RESIDUAL>(o1.add(16), c11);
                    store_ps_512::<ADD_RESIDUAL>(o1.add(32), c12);
                    store_ps_512::<ADD_RESIDUAL>(o1.add(48), c13);
                    row += 2;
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
                    store_ps_512::<ADD_RESIDUAL>(op, c0);
                    store_ps_512::<ADD_RESIDUAL>(op.add(16), c1);
                    store_ps_512::<ADD_RESIDUAL>(op.add(32), c2);
                    store_ps_512::<ADD_RESIDUAL>(op.add(48), c3);
                    row += 1;
                }
                col += 64;
                panel += 1;
            }

            if col < d_out {
                let rem = d_out - col;
                let panel_base = panel * panel_elems;
                let panel_ptr = w_packed.as_ptr().add(panel_base);
                let bp = b.as_ptr().add(col);
                let out_col = out.as_mut_ptr().add(col);
                let sub = if rem >= 48 {
                    gemm_packed_tail48::<ADD_RESIDUAL>(
                        n,
                        d_in,
                        d_out,
                        inputs.as_ptr(),
                        panel_ptr,
                        bp,
                        out_col,
                    );
                    48
                } else if rem >= 32 {
                    gemm_packed_tail32::<ADD_RESIDUAL>(
                        n,
                        d_in,
                        d_out,
                        inputs.as_ptr(),
                        panel_ptr,
                        bp,
                        out_col,
                    );
                    32
                } else if rem >= 16 {
                    gemm_packed_tail16::<ADD_RESIDUAL>(
                        n,
                        d_in,
                        d_out,
                        inputs.as_ptr(),
                        panel_ptr,
                        bp,
                        out_col,
                    );
                    16
                } else {
                    0
                };
                if sub < rem {
                    for row in 0..n {
                        let x_row = &inputs[row * d_in..(row + 1) * d_in];
                        let o_row = &mut out[row * d_out + col..row * d_out + d_out];
                        if ADD_RESIDUAL {
                            let mut acc = [0.0f32; 64];
                            acc[sub..rem].copy_from_slice(&b[col + sub..d_out]);
                            for (i, &xi) in x_row.iter().enumerate() {
                                let wp = &w_packed[panel_base + i * 64..];
                                for j in sub..rem {
                                    acc[j] = xi.mul_add(wp[j], acc[j]);
                                }
                            }
                            for j in sub..rem {
                                o_row[j] += acc[j];
                            }
                        } else {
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

    /// Vectorized Cody-Waite degree-5 `exp(z)` for `z <= 0` (exact `0.0` for `z < -88.0`,
    /// preserves `NaN`, max err < 5e-7).
    #[allow(clippy::excessive_precision)]
    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn exp_neg_zmm(z: __m512) -> __m512 {
        let one = _mm512_set1_ps(1.0);
        let floor = _mm512_set1_ps(-88.0);
        // `!(z < -88.0)`: 1 for `z >= -88.0` and for `NaN`, 0 for `z < -88.0`.
        let keep = _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(z, floor);
        let zc = _mm512_mask_blend_ps(keep, floor, z);
        let k = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(
            zc,
            _mm512_set1_ps(core::f32::consts::LOG2_E),
        ));
        let r = _mm512_fmadd_ps(k, _mm512_set1_ps(-0.693145751953125), zc);
        let r = _mm512_fmadd_ps(k, _mm512_set1_ps(-1.428606765330187e-6), r);

        let mut e = _mm512_set1_ps(1.0 / 120.0);
        e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0 / 24.0));
        e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0 / 6.0));
        e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(0.5));
        e = _mm512_fmadd_ps(e, r, one);
        e = _mm512_fmadd_ps(e, r, one);
        _mm512_maskz_mov_ps(keep, _mm512_scalef_ps(e, k))
    }

    #[allow(clippy::excessive_precision)]
    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn silu_zmm_x2(x0: __m512, x1: __m512) -> (__m512, __m512) {
        let one = _mm512_set1_ps(1.0);
        let zero = _mm512_setzero_ps();
        let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
        let floor = _mm512_set1_ps(-88.0);
        let log2e = _mm512_set1_ps(core::f32::consts::LOG2_E);
        let ln2_hi = _mm512_set1_ps(-0.693145751953125);
        let ln2_lo = _mm512_set1_ps(-1.428606765330187e-6);
        let c5 = _mm512_set1_ps(1.0 / 120.0);
        let c4 = _mm512_set1_ps(1.0 / 24.0);
        let c3 = _mm512_set1_ps(1.0 / 6.0);
        let c2 = _mm512_set1_ps(0.5);

        let ax0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x0), abs_mask));
        let ax1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x1), abs_mask));
        let z0 = _mm512_sub_ps(zero, ax0);
        let z1 = _mm512_sub_ps(zero, ax1);

        let keep0 = _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(z0, floor);
        let keep1 = _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(z1, floor);
        let zc0 = _mm512_mask_blend_ps(keep0, floor, z0);
        let zc1 = _mm512_mask_blend_ps(keep1, floor, z1);

        let k0 = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(zc0, log2e));
        let k1 = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(zc1, log2e));
        let r0 = _mm512_fmadd_ps(k0, ln2_lo, _mm512_fmadd_ps(k0, ln2_hi, zc0));
        let r1 = _mm512_fmadd_ps(k1, ln2_lo, _mm512_fmadd_ps(k1, ln2_hi, zc1));

        let mut e0 = _mm512_fmadd_ps(c5, r0, c4);
        let mut e1 = _mm512_fmadd_ps(c5, r1, c4);
        e0 = _mm512_fmadd_ps(e0, r0, c3);
        e1 = _mm512_fmadd_ps(e1, r1, c3);
        e0 = _mm512_fmadd_ps(e0, r0, c2);
        e1 = _mm512_fmadd_ps(e1, r1, c2);
        e0 = _mm512_fmadd_ps(e0, r0, one);
        e1 = _mm512_fmadd_ps(e1, r1, one);
        e0 = _mm512_fmadd_ps(e0, r0, one);
        e1 = _mm512_fmadd_ps(e1, r1, one);
        let exp0 = _mm512_maskz_mov_ps(keep0, _mm512_scalef_ps(e0, k0));
        let exp1 = _mm512_maskz_mov_ps(keep1, _mm512_scalef_ps(e1, k1));

        let neg0 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x0, zero);
        let neg1 = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x1, zero);
        let num0 = _mm512_mask_blend_ps(neg0, one, exp0);
        let num1 = _mm512_mask_blend_ps(neg1, one, exp1);
        let den0 = _mm512_add_ps(one, exp0);
        let den1 = _mm512_add_ps(one, exp1);
        let rp0 = _mm512_rcp14_ps(den0);
        let rp1 = _mm512_rcp14_ps(den1);
        let inv0 = _mm512_fmadd_ps(rp0, _mm512_fnmadd_ps(den0, rp0, one), rp0);
        let inv1 = _mm512_fmadd_ps(rp1, _mm512_fnmadd_ps(den1, rp1, one), rp1);
        (
            _mm512_mul_ps(_mm512_mul_ps(x0, num0), inv0),
            _mm512_mul_ps(_mm512_mul_ps(x1, num1), inv1),
        )
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn silu_zmm(x: __m512) -> __m512 {
        let one = _mm512_set1_ps(1.0);
        let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
        let ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), abs_mask));
        let exp_neg_ax = unsafe { exp_neg_zmm(_mm512_sub_ps(_mm512_setzero_ps(), ax)) };

        let neg_mask = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(x, _mm512_setzero_ps());
        let num = _mm512_mask_blend_ps(neg_mask, one, exp_neg_ax);
        let denom = _mm512_add_ps(one, exp_neg_ax);
        let r0 = _mm512_rcp14_ps(denom);
        let inv_d = _mm512_fmadd_ps(r0, _mm512_fnmadd_ps(denom, r0, one), r0);
        _mm512_mul_ps(_mm512_mul_ps(x, num), inv_d)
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
        while i < buf.len() {
            buf[i] = silu_f32(buf[i]);
            i += 1;
        }
    }

    /// 4x unrolled sum-of-squares breaking Zen-5's 4-cycle FMA chain (shared by all AVX-512
    /// RMSNorm entrypoints so `*_into` and `*_row_with_minmax` stay bit-for-bit identical).
    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn sum_sq_zmm(xp: *const f32, d: usize) -> f32 {
        unsafe {
            let z = _mm512_setzero_ps();
            let (mut sq0, mut sq1, mut sq2, mut sq3) = (z, z, z, z);
            let mut off = 0usize;
            while off + 64 <= d {
                let v0 = _mm512_loadu_ps(xp.add(off));
                let v1 = _mm512_loadu_ps(xp.add(off + 16));
                let v2 = _mm512_loadu_ps(xp.add(off + 32));
                let v3 = _mm512_loadu_ps(xp.add(off + 48));
                sq0 = _mm512_fmadd_ps(v0, v0, sq0);
                sq1 = _mm512_fmadd_ps(v1, v1, sq1);
                sq2 = _mm512_fmadd_ps(v2, v2, sq2);
                sq3 = _mm512_fmadd_ps(v3, v3, sq3);
                off += 64;
            }
            while off < d {
                let v = _mm512_loadu_ps(xp.add(off));
                sq0 = _mm512_fmadd_ps(v, v, sq0);
                off += 16;
            }
            _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(sq0, sq1), _mm512_add_ps(sq2, sq3)))
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn swiglu_row_inline(gate_up: &[f32], out: &mut [f32]) {
        let d_ff = out.len();
        unsafe {
            let gp = gate_up.as_ptr();
            let up = gp.add(d_ff);
            let op = out.as_mut_ptr();
            let mut off = 0usize;
            while off + 64 <= d_ff {
                let (g0, g1) = silu_zmm_x2(_mm512_loadu_ps(gp.add(off)), _mm512_loadu_ps(gp.add(off + 16)));
                let (g2, g3) = silu_zmm_x2(_mm512_loadu_ps(gp.add(off + 32)), _mm512_loadu_ps(gp.add(off + 48)));
                _mm512_storeu_ps(op.add(off), _mm512_mul_ps(g0, _mm512_loadu_ps(up.add(off))));
                _mm512_storeu_ps(op.add(off + 16), _mm512_mul_ps(g1, _mm512_loadu_ps(up.add(off + 16))));
                _mm512_storeu_ps(op.add(off + 32), _mm512_mul_ps(g2, _mm512_loadu_ps(up.add(off + 32))));
                _mm512_storeu_ps(op.add(off + 48), _mm512_mul_ps(g3, _mm512_loadu_ps(up.add(off + 48))));
                off += 64;
            }
            while off < d_ff {
                let g = silu_zmm(_mm512_loadu_ps(gp.add(off)));
                _mm512_storeu_ps(op.add(off), _mm512_mul_ps(g, _mm512_loadu_ps(up.add(off))));
                off += 16;
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn swiglu_into(gate_up: &[f32], out: &mut [f32]) {
        unsafe { swiglu_row_inline(gate_up, out) }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn swiglu_batch_into(n: usize, d_ff: usize, gate_up: &[f32], out: &mut [f32]) {
        for i in 0..n {
            unsafe {
                swiglu_row_inline(
                    &gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                    &mut out[i * d_ff..(i + 1) * d_ff],
                );
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn rms_norm_row_inline(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
        let d = x.len();
        unsafe {
            let xp = x.as_ptr();
            let inv_rms = _mm512_set1_ps(1.0 / (sum_sq_zmm(xp, d) / d as f32 + eps).sqrt());
            let gp = gamma.as_ptr();
            let op = out.as_mut_ptr();
            let mut off = 0usize;
            while off + 64 <= d {
                _mm512_storeu_ps(op.add(off), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), inv_rms), _mm512_loadu_ps(gp.add(off))));
                _mm512_storeu_ps(op.add(off + 16), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 16)), inv_rms), _mm512_loadu_ps(gp.add(off + 16))));
                _mm512_storeu_ps(op.add(off + 32), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 32)), inv_rms), _mm512_loadu_ps(gp.add(off + 32))));
                _mm512_storeu_ps(op.add(off + 48), _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 48)), inv_rms), _mm512_loadu_ps(gp.add(off + 48))));
                off += 64;
            }
            while off < d {
                let v = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), inv_rms),
                    _mm512_loadu_ps(gp.add(off)),
                );
                _mm512_storeu_ps(op.add(off), v);
                off += 16;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_into(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
        unsafe { rms_norm_row_inline(x, gamma, eps, out) }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_batch_into(
        n: usize,
        d: usize,
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        for i in 0..n {
            unsafe {
                rms_norm_row_inline(
                    &x[i * d..(i + 1) * d],
                    gamma,
                    eps,
                    &mut out[i * d..(i + 1) * d],
                );
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn rms_norm_inplace_row_inline(buf: &mut [f32], gamma: &[f32], eps: f32) {
        let d = buf.len();
        unsafe {
            let bp = buf.as_mut_ptr();
            let inv_rms = _mm512_set1_ps(1.0 / (sum_sq_zmm(bp, d) / d as f32 + eps).sqrt());
            let gp = gamma.as_ptr();
            for off in (0..d).step_by(16) {
                let v = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_loadu_ps(bp.add(off)), inv_rms),
                    _mm512_loadu_ps(gp.add(off)),
                );
                _mm512_storeu_ps(bp.add(off), v);
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_inplace(buf: &mut [f32], gamma: &[f32], eps: f32) {
        unsafe { rms_norm_inplace_row_inline(buf, gamma, eps) }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_batch_inplace(
        n: usize,
        d: usize,
        buf: &mut [f32],
        gamma: &[f32],
        eps: f32,
    ) {
        for i in 0..n {
            unsafe {
                rms_norm_inplace_row_inline(&mut buf[i * d..(i + 1) * d], gamma, eps);
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn rms_norm_film_row_inline(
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
            let inv_rms = _mm512_set1_ps(1.0 / (sum_sq_zmm(xp, d) / d as f32 + eps).sqrt());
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

    #[cfg_attr(not(test), allow(dead_code))]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_film_into(
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        unsafe { rms_norm_film_row_inline(x, gamma, film_g, film_b, eps, out) }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_film_batch_into(
        n: usize,
        d: usize,
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        for i in 0..n {
            unsafe {
                rms_norm_film_row_inline(
                    &x[i * d..(i + 1) * d],
                    gamma,
                    film_g,
                    film_b,
                    eps,
                    &mut out[i * d..(i + 1) * d],
                );
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_row_with_minmax_inline(
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> (f32, f32) {
        let d = x.len();
        if d == 0 {
            return (0.0, 0.0);
        }
        unsafe {
            let xp = x.as_ptr();
            let inv_rms = _mm512_set1_ps(1.0 / (sum_sq_zmm(xp, d) / d as f32 + eps).sqrt());
            let gp = gamma.as_ptr();
            let op = out.as_mut_ptr();
            let inf = _mm512_set1_ps(f32::INFINITY);
            let ninf = _mm512_set1_ps(f32::NEG_INFINITY);
            let (mut vmin0, mut vmax0, mut nan0) = (inf, ninf, 0u16);
            let (mut vmin1, mut vmax1, mut nan1) = (inf, ninf, 0u16);
            let (mut vmin2, mut vmax2, mut nan2) = (inf, ninf, 0u16);
            let (mut vmin3, mut vmax3, mut nan3) = (inf, ninf, 0u16);
            let mut off = 0usize;
            while off + 64 <= d {
                let v0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), inv_rms), _mm512_loadu_ps(gp.add(off)));
                let v1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 16)), inv_rms), _mm512_loadu_ps(gp.add(off + 16)));
                let v2 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 32)), inv_rms), _mm512_loadu_ps(gp.add(off + 32)));
                let v3 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 48)), inv_rms), _mm512_loadu_ps(gp.add(off + 48)));
                _mm512_storeu_ps(op.add(off), v0);
                _mm512_storeu_ps(op.add(off + 16), v1);
                _mm512_storeu_ps(op.add(off + 32), v2);
                _mm512_storeu_ps(op.add(off + 48), v3);
                vmin0 = _mm512_min_ps(vmin0, v0);
                vmax0 = _mm512_max_ps(vmax0, v0);
                nan0 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v0, v0);
                vmin1 = _mm512_min_ps(vmin1, v1);
                vmax1 = _mm512_max_ps(vmax1, v1);
                nan1 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v1, v1);
                vmin2 = _mm512_min_ps(vmin2, v2);
                vmax2 = _mm512_max_ps(vmax2, v2);
                nan2 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v2, v2);
                vmin3 = _mm512_min_ps(vmin3, v3);
                vmax3 = _mm512_max_ps(vmax3, v3);
                nan3 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v3, v3);
                off += 64;
            }
            while off < d {
                let v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), inv_rms), _mm512_loadu_ps(gp.add(off)));
                _mm512_storeu_ps(op.add(off), v);
                vmin0 = _mm512_min_ps(vmin0, v);
                vmax0 = _mm512_max_ps(vmax0, v);
                nan0 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
                off += 16;
            }
            if (nan0 | nan1 | nan2 | nan3) != 0 {
                return (f32::NAN, f32::NAN);
            }
            vmin0 = _mm512_min_ps(_mm512_min_ps(vmin0, vmin1), _mm512_min_ps(vmin2, vmin3));
            vmax0 = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));
            (_mm512_reduce_min_ps(vmin0), _mm512_reduce_max_ps(vmax0))
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_row_with_minmax(
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> (f32, f32) {
        unsafe { rms_norm_row_with_minmax_inline(x, gamma, eps, out) }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_film_row_with_minmax_inline(
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> (f32, f32) {
        let d = x.len();
        if d == 0 {
            return (0.0, 0.0);
        }
        unsafe {
            let xp = x.as_ptr();
            let inv_rms = _mm512_set1_ps(1.0 / (sum_sq_zmm(xp, d) / d as f32 + eps).sqrt());
            let gp = gamma.as_ptr();
            let fgp = film_g.as_ptr();
            let fbp = film_b.as_ptr();
            let op = out.as_mut_ptr();
            let one = _mm512_set1_ps(1.0);
            let inf = _mm512_set1_ps(f32::INFINITY);
            let ninf = _mm512_set1_ps(f32::NEG_INFINITY);
            let (mut vmin0, mut vmax0, mut nan0) = (inf, ninf, 0u16);
            let (mut vmin1, mut vmax1, mut nan1) = (inf, ninf, 0u16);
            let (mut vmin2, mut vmax2, mut nan2) = (inf, ninf, 0u16);
            let (mut vmin3, mut vmax3, mut nan3) = (inf, ninf, 0u16);
            let mut off = 0usize;
            while off + 64 <= d {
                let n0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), inv_rms), _mm512_loadu_ps(gp.add(off)));
                let n1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 16)), inv_rms), _mm512_loadu_ps(gp.add(off + 16)));
                let n2 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 32)), inv_rms), _mm512_loadu_ps(gp.add(off + 32)));
                let n3 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xp.add(off + 48)), inv_rms), _mm512_loadu_ps(gp.add(off + 48)));
                let v0 = _mm512_fmadd_ps(_mm512_add_ps(one, _mm512_loadu_ps(fgp.add(off))), n0, _mm512_loadu_ps(fbp.add(off)));
                let v1 = _mm512_fmadd_ps(_mm512_add_ps(one, _mm512_loadu_ps(fgp.add(off + 16))), n1, _mm512_loadu_ps(fbp.add(off + 16)));
                let v2 = _mm512_fmadd_ps(_mm512_add_ps(one, _mm512_loadu_ps(fgp.add(off + 32))), n2, _mm512_loadu_ps(fbp.add(off + 32)));
                let v3 = _mm512_fmadd_ps(_mm512_add_ps(one, _mm512_loadu_ps(fgp.add(off + 48))), n3, _mm512_loadu_ps(fbp.add(off + 48)));
                _mm512_storeu_ps(op.add(off), v0);
                _mm512_storeu_ps(op.add(off + 16), v1);
                _mm512_storeu_ps(op.add(off + 32), v2);
                _mm512_storeu_ps(op.add(off + 48), v3);
                vmin0 = _mm512_min_ps(vmin0, v0);
                vmax0 = _mm512_max_ps(vmax0, v0);
                nan0 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v0, v0);
                vmin1 = _mm512_min_ps(vmin1, v1);
                vmax1 = _mm512_max_ps(vmax1, v1);
                nan1 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v1, v1);
                vmin2 = _mm512_min_ps(vmin2, v2);
                vmax2 = _mm512_max_ps(vmax2, v2);
                nan2 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v2, v2);
                vmin3 = _mm512_min_ps(vmin3, v3);
                vmax3 = _mm512_max_ps(vmax3, v3);
                nan3 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v3, v3);
                off += 64;
            }
            while off < d {
                let norm = _mm512_mul_ps(
                    _mm512_mul_ps(_mm512_loadu_ps(xp.add(off)), inv_rms),
                    _mm512_loadu_ps(gp.add(off)),
                );
                let scale = _mm512_add_ps(one, _mm512_loadu_ps(fgp.add(off)));
                let v = _mm512_fmadd_ps(scale, norm, _mm512_loadu_ps(fbp.add(off)));
                _mm512_storeu_ps(op.add(off), v);
                vmin0 = _mm512_min_ps(vmin0, v);
                vmax0 = _mm512_max_ps(vmax0, v);
                nan0 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
                off += 16;
            }
            if (nan0 | nan1 | nan2 | nan3) != 0 {
                return (f32::NAN, f32::NAN);
            }
            vmin0 = _mm512_min_ps(_mm512_min_ps(vmin0, vmin1), _mm512_min_ps(vmin2, vmin3));
            vmax0 = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));
            (_mm512_reduce_min_ps(vmin0), _mm512_reduce_max_ps(vmax0))
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn rms_norm_film_row_with_minmax(
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> (f32, f32) {
        unsafe { rms_norm_film_row_with_minmax_inline(x, gamma, film_g, film_b, eps, out) }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn swiglu_row_with_minmax_inline(gate_up: &[f32], out: &mut [f32]) -> (f32, f32) {
        let d_ff = out.len();
        if d_ff == 0 {
            return (0.0, 0.0);
        }
        unsafe {
            let gp = gate_up.as_ptr();
            let up = gp.add(d_ff);
            let op = out.as_mut_ptr();
            let inf = _mm512_set1_ps(f32::INFINITY);
            let ninf = _mm512_set1_ps(f32::NEG_INFINITY);
            let (mut vmin0, mut vmax0, mut nan0) = (inf, ninf, 0u16);
            let (mut vmin1, mut vmax1, mut nan1) = (inf, ninf, 0u16);
            let (mut vmin2, mut vmax2, mut nan2) = (inf, ninf, 0u16);
            let (mut vmin3, mut vmax3, mut nan3) = (inf, ninf, 0u16);
            let mut off = 0usize;
            while off + 64 <= d_ff {
                let (g0, g1) = silu_zmm_x2(_mm512_loadu_ps(gp.add(off)), _mm512_loadu_ps(gp.add(off + 16)));
                let (g2, g3) = silu_zmm_x2(_mm512_loadu_ps(gp.add(off + 32)), _mm512_loadu_ps(gp.add(off + 48)));
                let v0 = _mm512_mul_ps(g0, _mm512_loadu_ps(up.add(off)));
                let v1 = _mm512_mul_ps(g1, _mm512_loadu_ps(up.add(off + 16)));
                let v2 = _mm512_mul_ps(g2, _mm512_loadu_ps(up.add(off + 32)));
                let v3 = _mm512_mul_ps(g3, _mm512_loadu_ps(up.add(off + 48)));
                _mm512_storeu_ps(op.add(off), v0);
                _mm512_storeu_ps(op.add(off + 16), v1);
                _mm512_storeu_ps(op.add(off + 32), v2);
                _mm512_storeu_ps(op.add(off + 48), v3);
                vmin0 = _mm512_min_ps(vmin0, v0);
                vmax0 = _mm512_max_ps(vmax0, v0);
                nan0 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v0, v0);
                vmin1 = _mm512_min_ps(vmin1, v1);
                vmax1 = _mm512_max_ps(vmax1, v1);
                nan1 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v1, v1);
                vmin2 = _mm512_min_ps(vmin2, v2);
                vmax2 = _mm512_max_ps(vmax2, v2);
                nan2 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v2, v2);
                vmin3 = _mm512_min_ps(vmin3, v3);
                vmax3 = _mm512_max_ps(vmax3, v3);
                nan3 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v3, v3);
                off += 64;
            }
            while off < d_ff {
                let v = _mm512_mul_ps(silu_zmm(_mm512_loadu_ps(gp.add(off))), _mm512_loadu_ps(up.add(off)));
                _mm512_storeu_ps(op.add(off), v);
                vmin0 = _mm512_min_ps(vmin0, v);
                vmax0 = _mm512_max_ps(vmax0, v);
                nan0 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
                off += 16;
            }
            if (nan0 | nan1 | nan2 | nan3) != 0 {
                return (f32::NAN, f32::NAN);
            }
            vmin0 = _mm512_min_ps(_mm512_min_ps(vmin0, vmin1), _mm512_min_ps(vmin2, vmin3));
            vmax0 = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));
            (_mm512_reduce_min_ps(vmin0), _mm512_reduce_max_ps(vmax0))
        }
    }

    #[allow(clippy::needless_range_loop)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn layer_norm_batch_out_reg<const N_ZMM: usize>(
        rows: usize,
        x: &[f32],
        g: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        const { assert!(N_ZMM >= 4 && N_ZMM <= 12) };
        let d = N_ZMM * 16;
        let inv_d = 1.0 / d as f32;
        let gp = g.as_ptr();
        let bp = b.as_ptr();
        let z = _mm512_setzero_ps();
        unsafe {
            for row in 0..rows {
                let xp = x.as_ptr().add(row * d);
                let op = out.as_mut_ptr().add(row * d);
                let mut r = [z; N_ZMM];
                let mut sum = z;
                for k in 0..N_ZMM {
                    let v = _mm512_loadu_ps(xp.add(k * 16));
                    r[k] = v;
                    sum = _mm512_add_ps(sum, v);
                }
                let mv = _mm512_set1_ps(_mm512_reduce_add_ps(sum) * inv_d);
                let mut sq = z;
                for k in 0..N_ZMM {
                    let diff = _mm512_sub_ps(r[k], mv);
                    r[k] = diff;
                    sq = _mm512_fmadd_ps(diff, diff, sq);
                }
                let inv_std = _mm512_set1_ps(1.0 / (_mm512_reduce_add_ps(sq) * inv_d + LAYER_NORM_EPS).sqrt());
                for k in 0..N_ZMM {
                    let off = k * 16;
                    let norm = _mm512_mul_ps(r[k], inv_std);
                    let v = _mm512_fmadd_ps(norm, _mm512_loadu_ps(gp.add(off)), _mm512_loadu_ps(bp.add(off)));
                    _mm512_storeu_ps(op.add(off), v);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn layer_norm_batch_out(
        rows: usize,
        d: usize,
        x: &[f32],
        g: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        match d {
            64 => unsafe { layer_norm_batch_out_reg::<4>(rows, x, g, b, out) },
            96 => unsafe { layer_norm_batch_out_reg::<6>(rows, x, g, b, out) },
            128 => unsafe { layer_norm_batch_out_reg::<8>(rows, x, g, b, out) },
            192 => unsafe { layer_norm_batch_out_reg::<12>(rows, x, g, b, out) },
            _ => {
                let inv_d = 1.0 / d as f32;
                let gp = g.as_ptr();
                let bp = b.as_ptr();
                unsafe {
                    for row in 0..rows {
                        let xp = x.as_ptr().add(row * d);
                        let op = out.as_mut_ptr().add(row * d);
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
                        let inv_std = _mm512_set1_ps(
                            1.0 / (_mm512_reduce_add_ps(sq) * inv_d + LAYER_NORM_EPS).sqrt(),
                        );
                        for off in (0..d).step_by(16) {
                            let norm = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(off)), mv), inv_std);
                            let v = _mm512_fmadd_ps(
                                norm,
                                _mm512_loadu_ps(gp.add(off)),
                                _mm512_loadu_ps(bp.add(off)),
                            );
                            _mm512_storeu_ps(op.add(off), v);
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn layer_norm_batch_out_reg_minmax<const N_ZMM: usize>(
        rows: usize,
        x: &[f32],
        g: &[f32],
        b: &[f32],
        out: &mut [f32],
        out_mins: &mut [f32],
        out_maxs: &mut [f32],
    ) {
        const { assert!(N_ZMM == 4 || N_ZMM == 6 || N_ZMM == 8) };
        let d = N_ZMM * 16;
        assert!(
            x.len() >= rows * d
                && out.len() >= rows * d
                && g.len() >= d
                && b.len() >= d
                && out_mins.len() >= rows
                && out_maxs.len() >= rows
        );
        let inv_d = 1.0 / d as f32;
        let gp = g.as_ptr();
        let bp = b.as_ptr();
        let mins_p = out_mins.as_mut_ptr();
        let maxs_p = out_maxs.as_mut_ptr();
        let z = _mm512_setzero_ps();
        unsafe {
            for row in 0..rows {
                let xp = x.as_ptr().add(row * d);
                let op = out.as_mut_ptr().add(row * d);
                let mut r = [z; N_ZMM];
                let mut sum = z;
                for k in 0..N_ZMM {
                    let v = _mm512_loadu_ps(xp.add(k * 16));
                    r[k] = v;
                    sum = _mm512_add_ps(sum, v);
                }
                let mv = _mm512_set1_ps(_mm512_reduce_add_ps(sum) * inv_d);
                let mut sq = z;
                for k in 0..N_ZMM {
                    let diff = _mm512_sub_ps(r[k], mv);
                    r[k] = diff;
                    sq = _mm512_fmadd_ps(diff, diff, sq);
                }
                let inv_std = _mm512_set1_ps(1.0 / (_mm512_reduce_add_ps(sq) * inv_d + LAYER_NORM_EPS).sqrt());
                let mut nan_mask: u16 = 0;
                for k in 0..N_ZMM {
                    let off = k * 16;
                    let norm = _mm512_mul_ps(r[k], inv_std);
                    let v = _mm512_fmadd_ps(norm, _mm512_loadu_ps(gp.add(off)), _mm512_loadu_ps(bp.add(off)));
                    _mm512_storeu_ps(op.add(off), v);
                    r[k] = v;
                    nan_mask |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
                }
                let (mn, mx) = if nan_mask != 0 {
                    (f32::NAN, f32::NAN)
                } else {
                    let (mut vmin0, mut vmin1, mut vmin2, mut vmin3) = (r[0], r[1], r[2], r[3]);
                    let (mut vmax0, mut vmax1, mut vmax2, mut vmax3) = (r[0], r[1], r[2], r[3]);
                    let mut k = 4usize;
                    while k + 4 <= N_ZMM {
                        vmin0 = _mm512_min_ps(vmin0, r[k]);
                        vmax0 = _mm512_max_ps(vmax0, r[k]);
                        vmin1 = _mm512_min_ps(vmin1, r[k + 1]);
                        vmax1 = _mm512_max_ps(vmax1, r[k + 1]);
                        vmin2 = _mm512_min_ps(vmin2, r[k + 2]);
                        vmax2 = _mm512_max_ps(vmax2, r[k + 2]);
                        vmin3 = _mm512_min_ps(vmin3, r[k + 3]);
                        vmax3 = _mm512_max_ps(vmax3, r[k + 3]);
                        k += 4;
                    }
                    while k < N_ZMM {
                        vmin0 = _mm512_min_ps(vmin0, r[k]);
                        vmax0 = _mm512_max_ps(vmax0, r[k]);
                        k += 1;
                    }
                    let vmin = _mm512_min_ps(_mm512_min_ps(vmin0, vmin1), _mm512_min_ps(vmin2, vmin3));
                    let vmax = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));
                    (_mm512_reduce_min_ps(vmin), _mm512_reduce_max_ps(vmax))
                };
                *mins_p.add(row) = mn;
                *maxs_p.add(row) = mx;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn layer_norm_batch_out_with_minmax(
        rows: usize,
        d: usize,
        x: &[f32],
        g: &[f32],
        b: &[f32],
        out: &mut [f32],
        out_mins: &mut [f32],
        out_maxs: &mut [f32],
    ) {
        match d {
            64 => unsafe { layer_norm_batch_out_reg_minmax::<4>(rows, x, g, b, out, out_mins, out_maxs) },
            96 => unsafe { layer_norm_batch_out_reg_minmax::<6>(rows, x, g, b, out, out_mins, out_maxs) },
            128 => unsafe { layer_norm_batch_out_reg_minmax::<8>(rows, x, g, b, out, out_mins, out_maxs) },
            _ => {
                assert!(
                    x.len() >= rows * d
                        && out.len() >= rows * d
                        && g.len() >= d
                        && b.len() >= d
                        && out_mins.len() >= rows
                        && out_maxs.len() >= rows
                );
                let inv_d = 1.0 / d as f32;
                let gp = g.as_ptr();
                let bp = b.as_ptr();
                let mins_p = out_mins.as_mut_ptr();
                let maxs_p = out_maxs.as_mut_ptr();
                let inf = _mm512_set1_ps(f32::INFINITY);
                let ninf = _mm512_set1_ps(f32::NEG_INFINITY);
                unsafe {
                    for row in 0..rows {
                        let xp = x.as_ptr().add(row * d);
                        let op = out.as_mut_ptr().add(row * d);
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
                        let inv_std = _mm512_set1_ps(
                            1.0 / (_mm512_reduce_add_ps(sq) * inv_d + LAYER_NORM_EPS).sqrt(),
                        );
                        let (mut vmin0, mut vmax0, mut nan0) = (inf, ninf, 0u16);
                        let (mut vmin1, mut vmax1, mut nan1) = (inf, ninf, 0u16);
                        let mut off = 0usize;
                        while off + 32 <= d {
                            let n0 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(off)), mv), inv_std);
                            let n1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(off + 16)), mv), inv_std);
                            let v0 = _mm512_fmadd_ps(n0, _mm512_loadu_ps(gp.add(off)), _mm512_loadu_ps(bp.add(off)));
                            let v1 = _mm512_fmadd_ps(n1, _mm512_loadu_ps(gp.add(off + 16)), _mm512_loadu_ps(bp.add(off + 16)));
                            _mm512_storeu_ps(op.add(off), v0);
                            _mm512_storeu_ps(op.add(off + 16), v1);
                            vmin0 = _mm512_min_ps(vmin0, v0);
                            vmax0 = _mm512_max_ps(vmax0, v0);
                            nan0 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v0, v0);
                            vmin1 = _mm512_min_ps(vmin1, v1);
                            vmax1 = _mm512_max_ps(vmax1, v1);
                            nan1 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v1, v1);
                            off += 32;
                        }
                        while off < d {
                            let norm = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(off)), mv), inv_std);
                            let v = _mm512_fmadd_ps(norm, _mm512_loadu_ps(gp.add(off)), _mm512_loadu_ps(bp.add(off)));
                            _mm512_storeu_ps(op.add(off), v);
                            vmin0 = _mm512_min_ps(vmin0, v);
                            vmax0 = _mm512_max_ps(vmax0, v);
                            nan0 |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
                            off += 16;
                        }
                        let (mn, mx) = if (nan0 | nan1) != 0 {
                            (f32::NAN, f32::NAN)
                        } else {
                            (
                                _mm512_reduce_min_ps(_mm512_min_ps(vmin0, vmin1)),
                                _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1)),
                            )
                        };
                        *mins_p.add(row) = mn;
                        *maxs_p.add(row) = mx;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn swiglu_row_with_minmax(gate_up: &[f32], out: &mut [f32]) -> (f32, f32) {
        unsafe { swiglu_row_with_minmax_inline(gate_up, out) }
    }

    /// Packs one head's `K[n_k, hd]` transposed into `kt[hd, n_pad]` (zero-padded to `n_pad`)
    /// and `V[n_k, hd]` contiguous into `vh[n_k, hd]`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_kt_vh(
        n_k: usize,
        hd: usize,
        k_base: *const f32,
        k_stride: usize,
        v_base: *const f32,
        v_stride: usize,
        n_pad: usize,
        kt: *mut f32,
        vh: *mut f32,
    ) {
        unsafe {
            // Pack V contiguous: [n_k, hd]
            if hd == 32 {
                for j in 0..n_k {
                    let vp = v_base.add(j * v_stride);
                    let dp = vh.add(j * 32);
                    _mm512_storeu_ps(dp, _mm512_loadu_ps(vp));
                    _mm512_storeu_ps(dp.add(16), _mm512_loadu_ps(vp.add(16)));
                }
            } else {
                for j in 0..n_k {
                    core::ptr::copy_nonoverlapping(v_base.add(j * v_stride), vh.add(j * hd), hd);
                }
            }

            // Pack K transposed via 8x8 AVX in-register transpose + scalar tail.
            let mut j = 0usize;
            while j + 8 <= n_k {
                let mut c = 0usize;
                while c + 8 <= hd {
                    let r0 = _mm256_loadu_ps(k_base.add(j * k_stride + c));
                    let r1 = _mm256_loadu_ps(k_base.add((j + 1) * k_stride + c));
                    let r2 = _mm256_loadu_ps(k_base.add((j + 2) * k_stride + c));
                    let r3 = _mm256_loadu_ps(k_base.add((j + 3) * k_stride + c));
                    let r4 = _mm256_loadu_ps(k_base.add((j + 4) * k_stride + c));
                    let r5 = _mm256_loadu_ps(k_base.add((j + 5) * k_stride + c));
                    let r6 = _mm256_loadu_ps(k_base.add((j + 6) * k_stride + c));
                    let r7 = _mm256_loadu_ps(k_base.add((j + 7) * k_stride + c));

                    let t0 = _mm256_unpacklo_ps(r0, r1);
                    let t1 = _mm256_unpackhi_ps(r0, r1);
                    let t2 = _mm256_unpacklo_ps(r2, r3);
                    let t3 = _mm256_unpackhi_ps(r2, r3);
                    let t4 = _mm256_unpacklo_ps(r4, r5);
                    let t5 = _mm256_unpackhi_ps(r4, r5);
                    let t6 = _mm256_unpacklo_ps(r6, r7);
                    let t7 = _mm256_unpackhi_ps(r6, r7);

                    let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                    let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
                    let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                    let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
                    let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
                    let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
                    let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
                    let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

                    _mm256_storeu_ps(kt.add(c * n_pad + j), _mm256_permute2f128_ps::<0x20>(s0, s4));
                    _mm256_storeu_ps(kt.add((c + 1) * n_pad + j), _mm256_permute2f128_ps::<0x20>(s1, s5));
                    _mm256_storeu_ps(kt.add((c + 2) * n_pad + j), _mm256_permute2f128_ps::<0x20>(s2, s6));
                    _mm256_storeu_ps(kt.add((c + 3) * n_pad + j), _mm256_permute2f128_ps::<0x20>(s3, s7));
                    _mm256_storeu_ps(kt.add((c + 4) * n_pad + j), _mm256_permute2f128_ps::<0x31>(s0, s4));
                    _mm256_storeu_ps(kt.add((c + 5) * n_pad + j), _mm256_permute2f128_ps::<0x31>(s1, s5));
                    _mm256_storeu_ps(kt.add((c + 6) * n_pad + j), _mm256_permute2f128_ps::<0x31>(s2, s6));
                    _mm256_storeu_ps(kt.add((c + 7) * n_pad + j), _mm256_permute2f128_ps::<0x31>(s3, s7));
                    c += 8;
                }
                while c < hd {
                    for jj in 0..8 {
                        *kt.add(c * n_pad + j + jj) = *k_base.add((j + jj) * k_stride + c);
                    }
                    c += 1;
                }
                j += 8;
            }
            while j < n_k {
                let kp = k_base.add(j * k_stride);
                for c in 0..hd {
                    *kt.add(c * n_pad + j) = *kp.add(c);
                }
                j += 1;
            }
            if n_pad > n_k {
                for c in 0..hd {
                    for jj in n_k..n_pad {
                        *kt.add(c * n_pad + jj) = 0.0;
                    }
                }
            }
        }
    }

    /// Preloads a `<= 16`-entry per-head PairBias LUT (or Smolgen-blended `g1*lut1 + g2*lut2`)
    /// into one ZMM register with fault-suppressing `_mm512_maskz_loadu_ps`, enabling 1-instruction
    /// `vpermps` (`_mm512_permutexvar_ps`) lookups inside `load_bias_16`.
    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn preload_small_lut<const BIAS_MODE: u8>(
        lut1: *const f32,
        lut2: *const f32,
        max_code: usize,
        g1: f32,
        g2: f32,
    ) -> __m512 {
        if BIAS_MODE == BIAS_NONE {
            return _mm512_setzero_ps();
        }
        debug_assert!(max_code < 16);
        let lut_mask: __mmask16 = u16::MAX >> (15 - max_code);
        unsafe {
            let v1 = _mm512_maskz_loadu_ps(lut_mask, lut1);
            if BIAS_MODE == BIAS_STATIC {
                v1
            } else {
                let v2 = _mm512_maskz_loadu_ps(lut_mask, lut2);
                _mm512_fmadd_ps(_mm512_set1_ps(g1), v1, _mm512_mul_ps(_mm512_set1_ps(g2), v2))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn load_bias_16<const BIAS_MODE: u8, const SMALL_LUT: bool>(
        pair_row: *const u32,
        jb: usize,
        valid: usize,
        lut1: *const f32,
        lut2: *const f32,
        lut_eff: __m512,
        max_code: usize,
        g1: f32,
        g2: f32,
    ) -> __m512 {
        if BIAS_MODE == BIAS_NONE {
            return _mm512_setzero_ps();
        }
        unsafe {
            let p = pair_row.add(jb);
            if SMALL_LUT {
                let vmax = _mm512_set1_epi32(max_code as i32);
                if valid == 16 {
                    let codes = _mm512_loadu_si512(p.cast::<__m512i>());
                    let clamped = _mm512_min_epu32(codes, vmax);
                    _mm512_permutexvar_ps(clamped, lut_eff)
                } else {
                    let m: __mmask16 = (1u16 << valid) - 1;
                    let codes = _mm512_maskz_loadu_epi32(m, p.cast::<i32>());
                    let clamped = _mm512_min_epu32(codes, vmax);
                    _mm512_maskz_permutexvar_ps(m, clamped, lut_eff)
                }
            } else if max_code <= i32::MAX as usize {
                let vmax = _mm512_set1_epi32(max_code as i32);
                let (clamped, kmask) = if valid == 16 {
                    let codes = _mm512_loadu_si512(p.cast::<__m512i>());
                    (_mm512_min_epu32(codes, vmax), 0xFFFFu16)
                } else {
                    let m: __mmask16 = (1u16 << valid) - 1;
                    let codes = _mm512_maskz_loadu_epi32(m, p.cast::<i32>());
                    (_mm512_min_epu32(codes, vmax), m)
                };
                if BIAS_MODE == BIAS_STATIC {
                    if valid == 16 {
                        _mm512_i32gather_ps::<4>(clamped, lut1)
                    } else {
                        _mm512_mask_i32gather_ps::<4>(_mm512_setzero_ps(), kmask, clamped, lut1)
                    }
                } else {
                    let (b1, b2) = if valid == 16 {
                        (
                            _mm512_i32gather_ps::<4>(clamped, lut1),
                            _mm512_i32gather_ps::<4>(clamped, lut2),
                        )
                    } else {
                        let z = _mm512_setzero_ps();
                        (
                            _mm512_mask_i32gather_ps::<4>(z, kmask, clamped, lut1),
                            _mm512_mask_i32gather_ps::<4>(z, kmask, clamped, lut2),
                        )
                    };
                    _mm512_fmadd_ps(_mm512_set1_ps(g1), b1, _mm512_mul_ps(_mm512_set1_ps(g2), b2))
                }
            } else {
                let mut tmp1 = [0.0f32; 16];
                if BIAS_MODE == BIAS_STATIC {
                    for k in 0..valid {
                        let code = (*p.add(k) as usize).min(max_code);
                        *tmp1.get_unchecked_mut(k) = *lut1.add(code);
                    }
                    _mm512_loadu_ps(tmp1.as_ptr())
                } else {
                    let mut tmp2 = [0.0f32; 16];
                    for k in 0..valid {
                        let code = (*p.add(k) as usize).min(max_code);
                        *tmp1.get_unchecked_mut(k) = *lut1.add(code);
                        *tmp2.get_unchecked_mut(k) = *lut2.add(code);
                    }
                    let b1 = _mm512_loadu_ps(tmp1.as_ptr());
                    let b2 = _mm512_loadu_ps(tmp2.as_ptr());
                    _mm512_fmadd_ps(_mm512_set1_ps(g1), b1, _mm512_mul_ps(_mm512_set1_ps(g2), b2))
                }
            }
        }
    }

    /// Register-resident 4-query tiled AVX-512 attention core for `n_k <= 64` (`N_CHUNKS in 1..=4`):
    /// computes Q@K^T, max, exp_neg, sum, and normalization in ZMM registers, storing normalized `P`
    /// to `probs_ptr` ONCE before `P@V` (eliminating 2 full scratch round-trips).
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn attend_head_core_reg<const BIAS_MODE: u8, const SMALL_LUT: bool, const N_CHUNKS: usize>(
        n_q: usize,
        n_k: usize,
        hd: usize,
        q_base: *const f32,
        q_stride: usize,
        out_base: *mut f32,
        out_stride: usize,
        kt_ptr: *const f32,
        vh_ptr: *const f32,
        mask_bias: *const f32,
        probs_ptr: *mut f32,
        pair_codes: *const u32,
        lut1: *const f32,
        lut2: *const f32,
        max_code: usize,
        g1: f32,
        g2: f32,
    ) {
        let n_pad = N_CHUNKS * 16;
        let tail_valid = n_k - (N_CHUNKS - 1) * 16;
        let tail_mask: __mmask16 = if tail_valid < 16 { (1u16 << tail_valid) - 1 } else { 0xFFFF };
        let v_scale = _mm512_set1_ps(1.0f32 / (hd as f32).sqrt());
        let v_neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
        let lut_eff = if SMALL_LUT {
            unsafe { preload_small_lut::<BIAS_MODE>(lut1, lut2, max_code, g1, g2) }
        } else {
            _mm512_setzero_ps()
        };

        unsafe {
            let p0_ptr = probs_ptr;
            let p1_ptr = probs_ptr.add(n_pad);
            let p2_ptr = probs_ptr.add(2 * n_pad);
            let p3_ptr = probs_ptr.add(3 * n_pad);

            let mut i = 0usize;
            while i + 4 <= n_q {
                let q0 = q_base.add(i * q_stride);
                let q1 = q_base.add((i + 1) * q_stride);
                let q2 = q_base.add((i + 2) * q_stride);
                let q3 = q_base.add((i + 3) * q_stride);

                let z = _mm512_setzero_ps();
                let mut s0 = [z; N_CHUNKS];
                let mut s1 = [z; N_CHUNKS];
                let mut s2 = [z; N_CHUNKS];
                let mut s3 = [z; N_CHUNKS];

                if N_CHUNKS == 1 {
                    let (mut s0a, mut s1a, mut s2a, mut s3a) = (z, z, z, z);
                    let (mut s0b, mut s1b, mut s2b, mut s3b) = (z, z, z, z);
                    let mut c = 0usize;
                    while c + 2 <= hd {
                        let kv0 = _mm512_loadu_ps(kt_ptr.add(c * n_pad));
                        let kv1 = _mm512_loadu_ps(kt_ptr.add((c + 1) * n_pad));
                        s0a = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c)), kv0, s0a);
                        s1a = _mm512_fmadd_ps(_mm512_set1_ps(*q1.add(c)), kv0, s1a);
                        s2a = _mm512_fmadd_ps(_mm512_set1_ps(*q2.add(c)), kv0, s2a);
                        s3a = _mm512_fmadd_ps(_mm512_set1_ps(*q3.add(c)), kv0, s3a);
                        s0b = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c + 1)), kv1, s0b);
                        s1b = _mm512_fmadd_ps(_mm512_set1_ps(*q1.add(c + 1)), kv1, s1b);
                        s2b = _mm512_fmadd_ps(_mm512_set1_ps(*q2.add(c + 1)), kv1, s2b);
                        s3b = _mm512_fmadd_ps(_mm512_set1_ps(*q3.add(c + 1)), kv1, s3b);
                        c += 2;
                    }
                    if c < hd {
                        let kv = _mm512_loadu_ps(kt_ptr.add(c * n_pad));
                        s0a = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c)), kv, s0a);
                        s1a = _mm512_fmadd_ps(_mm512_set1_ps(*q1.add(c)), kv, s1a);
                        s2a = _mm512_fmadd_ps(_mm512_set1_ps(*q2.add(c)), kv, s2a);
                        s3a = _mm512_fmadd_ps(_mm512_set1_ps(*q3.add(c)), kv, s3a);
                    }
                    let mut v0 = _mm512_add_ps(s0a, s0b);
                    let mut v1 = _mm512_add_ps(s1a, s1b);
                    let mut v2 = _mm512_add_ps(s2a, s2b);
                    let mut v3 = _mm512_add_ps(s3a, s3b);
                    let mb = _mm512_loadu_ps(mask_bias);
                    if BIAS_MODE == BIAS_NONE {
                        v0 = _mm512_fmadd_ps(v0, v_scale, mb);
                        v1 = _mm512_fmadd_ps(v1, v_scale, mb);
                        v2 = _mm512_fmadd_ps(v2, v_scale, mb);
                        v3 = _mm512_fmadd_ps(v3, v_scale, mb);
                    } else {
                        let b0 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add(i * n_k), 0, tail_valid, lut1, lut2, lut_eff, max_code, g1, g2);
                        let b1 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add((i + 1) * n_k), 0, tail_valid, lut1, lut2, lut_eff, max_code, g1, g2);
                        let b2 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add((i + 2) * n_k), 0, tail_valid, lut1, lut2, lut_eff, max_code, g1, g2);
                        let b3 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add((i + 3) * n_k), 0, tail_valid, lut1, lut2, lut_eff, max_code, g1, g2);
                        v0 = _mm512_add_ps(_mm512_fmadd_ps(v0, v_scale, b0), mb);
                        v1 = _mm512_add_ps(_mm512_fmadd_ps(v1, v_scale, b1), mb);
                        v2 = _mm512_add_ps(_mm512_fmadd_ps(v2, v_scale, b2), mb);
                        v3 = _mm512_add_ps(_mm512_fmadd_ps(v3, v_scale, b3), mb);
                    }
                    if tail_valid < 16 {
                        v0 = _mm512_mask_blend_ps(tail_mask, v_neg_inf, v0);
                        v1 = _mm512_mask_blend_ps(tail_mask, v_neg_inf, v1);
                        v2 = _mm512_mask_blend_ps(tail_mask, v_neg_inf, v2);
                        v3 = _mm512_mask_blend_ps(tail_mask, v_neg_inf, v3);
                    }
                    let vm0 = _mm512_set1_ps(_mm512_reduce_max_ps(v0));
                    let vm1 = _mm512_set1_ps(_mm512_reduce_max_ps(v1));
                    let vm2 = _mm512_set1_ps(_mm512_reduce_max_ps(v2));
                    let vm3 = _mm512_set1_ps(_mm512_reduce_max_ps(v3));
                    let mut e0 = exp_neg_zmm(_mm512_sub_ps(v0, vm0));
                    let mut e1 = exp_neg_zmm(_mm512_sub_ps(v1, vm1));
                    let mut e2 = exp_neg_zmm(_mm512_sub_ps(v2, vm2));
                    let mut e3 = exp_neg_zmm(_mm512_sub_ps(v3, vm3));
                    if tail_valid < 16 {
                        e0 = _mm512_maskz_mov_ps(tail_mask, e0);
                        e1 = _mm512_maskz_mov_ps(tail_mask, e1);
                        e2 = _mm512_maskz_mov_ps(tail_mask, e2);
                        e3 = _mm512_maskz_mov_ps(tail_mask, e3);
                    }
                    let sum0 = _mm512_reduce_add_ps(e0);
                    let sum1 = _mm512_reduce_add_ps(e1);
                    let sum2 = _mm512_reduce_add_ps(e2);
                    let sum3 = _mm512_reduce_add_ps(e3);
                    let inv0 = _mm512_set1_ps(1.0 / if sum0 < 1e-20 { 1e-20 } else { sum0 });
                    let inv1 = _mm512_set1_ps(1.0 / if sum1 < 1e-20 { 1e-20 } else { sum1 });
                    let inv2 = _mm512_set1_ps(1.0 / if sum2 < 1e-20 { 1e-20 } else { sum2 });
                    let inv3 = _mm512_set1_ps(1.0 / if sum3 < 1e-20 { 1e-20 } else { sum3 });
                    _mm512_storeu_ps(p0_ptr, _mm512_mul_ps(e0, inv0));
                    _mm512_storeu_ps(p1_ptr, _mm512_mul_ps(e1, inv1));
                    _mm512_storeu_ps(p2_ptr, _mm512_mul_ps(e2, inv2));
                    _mm512_storeu_ps(p3_ptr, _mm512_mul_ps(e3, inv3));
                } else {
                    for c in 0..hd {
                        let qv0 = _mm512_set1_ps(*q0.add(c));
                        let qv1 = _mm512_set1_ps(*q1.add(c));
                        let qv2 = _mm512_set1_ps(*q2.add(c));
                        let qv3 = _mm512_set1_ps(*q3.add(c));
                        let kt_row = kt_ptr.add(c * n_pad);
                        for ch in 0..N_CHUNKS {
                            let kv = _mm512_loadu_ps(kt_row.add(ch * 16));
                            s0[ch] = _mm512_fmadd_ps(qv0, kv, s0[ch]);
                            s1[ch] = _mm512_fmadd_ps(qv1, kv, s1[ch]);
                            s2[ch] = _mm512_fmadd_ps(qv2, kv, s2[ch]);
                            s3[ch] = _mm512_fmadd_ps(qv3, kv, s3[ch]);
                        }
                    }

                    // Scale + pair bias + mask bias + tail mask, all in registers.
                    for ch in 0..N_CHUNKS {
                        let jb = ch * 16;
                        let valid = if ch + 1 == N_CHUNKS { tail_valid } else { 16 };
                        let mb = _mm512_loadu_ps(mask_bias.add(jb));
                        if BIAS_MODE == BIAS_NONE {
                            s0[ch] = _mm512_fmadd_ps(s0[ch], v_scale, mb);
                            s1[ch] = _mm512_fmadd_ps(s1[ch], v_scale, mb);
                            s2[ch] = _mm512_fmadd_ps(s2[ch], v_scale, mb);
                            s3[ch] = _mm512_fmadd_ps(s3[ch], v_scale, mb);
                        } else {
                            let b0 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add(i * n_k), jb, valid, lut1, lut2, lut_eff, max_code, g1, g2);
                            let b1 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add((i + 1) * n_k), jb, valid, lut1, lut2, lut_eff, max_code, g1, g2);
                            let b2 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add((i + 2) * n_k), jb, valid, lut1, lut2, lut_eff, max_code, g1, g2);
                            let b3 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add((i + 3) * n_k), jb, valid, lut1, lut2, lut_eff, max_code, g1, g2);
                            s0[ch] = _mm512_add_ps(_mm512_fmadd_ps(s0[ch], v_scale, b0), mb);
                            s1[ch] = _mm512_add_ps(_mm512_fmadd_ps(s1[ch], v_scale, b1), mb);
                            s2[ch] = _mm512_add_ps(_mm512_fmadd_ps(s2[ch], v_scale, b2), mb);
                            s3[ch] = _mm512_add_ps(_mm512_fmadd_ps(s3[ch], v_scale, b3), mb);
                        }
                        if ch + 1 == N_CHUNKS && tail_valid < 16 {
                            s0[ch] = _mm512_mask_blend_ps(tail_mask, v_neg_inf, s0[ch]);
                            s1[ch] = _mm512_mask_blend_ps(tail_mask, v_neg_inf, s1[ch]);
                            s2[ch] = _mm512_mask_blend_ps(tail_mask, v_neg_inf, s2[ch]);
                            s3[ch] = _mm512_mask_blend_ps(tail_mask, v_neg_inf, s3[ch]);
                        }
                    }

                    // In-register softmax per row (2..4 independent exp_neg_zmm per row, 0 spills).
                    macro_rules! softmax_row_store {
                        ($srow:ident, $pptr:ident) => {{
                            let mut mx = $srow[0];
                            for ch in 1..N_CHUNKS {
                                mx = _mm512_max_ps(mx, $srow[ch]);
                            }
                            let vm = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
                            let mut vsum = z;
                            for ch in 0..N_CHUNKS {
                                let mut ev = exp_neg_zmm(_mm512_sub_ps($srow[ch], vm));
                                if ch + 1 == N_CHUNKS && tail_valid < 16 {
                                    ev = _mm512_maskz_mov_ps(tail_mask, ev);
                                }
                                $srow[ch] = ev;
                                vsum = _mm512_add_ps(vsum, ev);
                            }
                            let sum = _mm512_reduce_add_ps(vsum);
                            let inv = _mm512_set1_ps(1.0 / if sum < 1e-20 { 1e-20 } else { sum });
                            for ch in 0..N_CHUNKS {
                                _mm512_storeu_ps($pptr.add(ch * 16), _mm512_mul_ps($srow[ch], inv));
                            }
                        }};
                    }
                    softmax_row_store!(s0, p0_ptr);
                    softmax_row_store!(s1, p1_ptr);
                    softmax_row_store!(s2, p2_ptr);
                    softmax_row_store!(s3, p3_ptr);
                }

                let out0 = out_base.add(i * out_stride);
                let out1 = out_base.add((i + 1) * out_stride);
                let out2 = out_base.add((i + 2) * out_stride);
                let out3 = out_base.add((i + 3) * out_stride);

                if hd == 32 {
                    let mut o0l = _mm512_setzero_ps();
                    let mut o0h = _mm512_setzero_ps();
                    let mut o1l = _mm512_setzero_ps();
                    let mut o1h = _mm512_setzero_ps();
                    let mut o2l = _mm512_setzero_ps();
                    let mut o2h = _mm512_setzero_ps();
                    let mut o3l = _mm512_setzero_ps();
                    let mut o3h = _mm512_setzero_ps();
                    for j in 0..n_k {
                        let vp = vh_ptr.add(j * 32);
                        let vl = _mm512_loadu_ps(vp);
                        let vh = _mm512_loadu_ps(vp.add(16));
                        let w0 = _mm512_set1_ps(*p0_ptr.add(j));
                        let w1 = _mm512_set1_ps(*p1_ptr.add(j));
                        let w2 = _mm512_set1_ps(*p2_ptr.add(j));
                        let w3 = _mm512_set1_ps(*p3_ptr.add(j));
                        o0l = _mm512_fmadd_ps(w0, vl, o0l);
                        o0h = _mm512_fmadd_ps(w0, vh, o0h);
                        o1l = _mm512_fmadd_ps(w1, vl, o1l);
                        o1h = _mm512_fmadd_ps(w1, vh, o1h);
                        o2l = _mm512_fmadd_ps(w2, vl, o2l);
                        o2h = _mm512_fmadd_ps(w2, vh, o2h);
                        o3l = _mm512_fmadd_ps(w3, vl, o3l);
                        o3h = _mm512_fmadd_ps(w3, vh, o3h);
                    }
                    _mm512_storeu_ps(out0, o0l);
                    _mm512_storeu_ps(out0.add(16), o0h);
                    _mm512_storeu_ps(out1, o1l);
                    _mm512_storeu_ps(out1.add(16), o1h);
                    _mm512_storeu_ps(out2, o2l);
                    _mm512_storeu_ps(out2.add(16), o2h);
                    _mm512_storeu_ps(out3, o3l);
                    _mm512_storeu_ps(out3.add(16), o3h);
                } else {
                    let mut c = 0usize;
                    while c + 16 <= hd {
                        let mut o0 = _mm512_setzero_ps();
                        let mut o1 = _mm512_setzero_ps();
                        let mut o2 = _mm512_setzero_ps();
                        let mut o3 = _mm512_setzero_ps();
                        for j in 0..n_k {
                            let v = _mm512_loadu_ps(vh_ptr.add(j * hd + c));
                            o0 = _mm512_fmadd_ps(_mm512_set1_ps(*p0_ptr.add(j)), v, o0);
                            o1 = _mm512_fmadd_ps(_mm512_set1_ps(*p1_ptr.add(j)), v, o1);
                            o2 = _mm512_fmadd_ps(_mm512_set1_ps(*p2_ptr.add(j)), v, o2);
                            o3 = _mm512_fmadd_ps(_mm512_set1_ps(*p3_ptr.add(j)), v, o3);
                        }
                        _mm512_storeu_ps(out0.add(c), o0);
                        _mm512_storeu_ps(out1.add(c), o1);
                        _mm512_storeu_ps(out2.add(c), o2);
                        _mm512_storeu_ps(out3.add(c), o3);
                        c += 16;
                    }
                    while c < hd {
                        let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for j in 0..n_k {
                            let v = *vh_ptr.add(j * hd + c);
                            o0 += *p0_ptr.add(j) * v;
                            o1 += *p1_ptr.add(j) * v;
                            o2 += *p2_ptr.add(j) * v;
                            o3 += *p3_ptr.add(j) * v;
                        }
                        *out0.add(c) = o0;
                        *out1.add(c) = o1;
                        *out2.add(c) = o2;
                        *out3.add(c) = o3;
                        c += 1;
                    }
                }
                i += 4;
            }

            // 1-query tail (also register-resident)
            while i < n_q {
                let q0 = q_base.add(i * q_stride);
                let z = _mm512_setzero_ps();
                let mut s = [z; N_CHUNKS];
                if N_CHUNKS == 1 {
                    let (mut sa, mut sb) = (z, z);
                    let mut c = 0usize;
                    while c + 2 <= hd {
                        sa = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c)), _mm512_loadu_ps(kt_ptr.add(c * n_pad)), sa);
                        sb = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c + 1)), _mm512_loadu_ps(kt_ptr.add((c + 1) * n_pad)), sb);
                        c += 2;
                    }
                    if c < hd {
                        sa = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c)), _mm512_loadu_ps(kt_ptr.add(c * n_pad)), sa);
                    }
                    s[0] = _mm512_add_ps(sa, sb);
                } else {
                    for c in 0..hd {
                        let qv = _mm512_set1_ps(*q0.add(c));
                        let kt_row = kt_ptr.add(c * n_pad);
                        for ch in 0..N_CHUNKS {
                            s[ch] = _mm512_fmadd_ps(qv, _mm512_loadu_ps(kt_row.add(ch * 16)), s[ch]);
                        }
                    }
                }
                for ch in 0..N_CHUNKS {
                    let jb = ch * 16;
                    let valid = if ch + 1 == N_CHUNKS { tail_valid } else { 16 };
                    let mb = _mm512_loadu_ps(mask_bias.add(jb));
                    if BIAS_MODE == BIAS_NONE {
                        s[ch] = _mm512_fmadd_ps(s[ch], v_scale, mb);
                    } else {
                        let b = load_bias_16::<BIAS_MODE, SMALL_LUT>(
                            pair_codes.add(i * n_k),
                            jb,
                            valid,
                            lut1,
                            lut2,
                            lut_eff,
                            max_code,
                            g1,
                            g2,
                        );
                        s[ch] = _mm512_add_ps(_mm512_fmadd_ps(s[ch], v_scale, b), mb);
                    }
                    if ch + 1 == N_CHUNKS && tail_valid < 16 {
                        s[ch] = _mm512_mask_blend_ps(tail_mask, v_neg_inf, s[ch]);
                    }
                }
                let mut mx = s[0];
                for ch in 1..N_CHUNKS {
                    mx = _mm512_max_ps(mx, s[ch]);
                }
                let vm = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
                let mut vsum = z;
                for ch in 0..N_CHUNKS {
                    let mut ev = exp_neg_zmm(_mm512_sub_ps(s[ch], vm));
                    if ch + 1 == N_CHUNKS && tail_valid < 16 {
                        ev = _mm512_maskz_mov_ps(tail_mask, ev);
                    }
                    s[ch] = ev;
                    vsum = _mm512_add_ps(vsum, ev);
                }
                let sum = _mm512_reduce_add_ps(vsum);
                let inv = _mm512_set1_ps(1.0 / if sum < 1e-20 { 1e-20 } else { sum });
                for ch in 0..N_CHUNKS {
                    _mm512_storeu_ps(p0_ptr.add(ch * 16), _mm512_mul_ps(s[ch], inv));
                }

                let out0 = out_base.add(i * out_stride);
                if hd == 32 {
                    let mut o0l = _mm512_setzero_ps();
                    let mut o0h = _mm512_setzero_ps();
                    for j in 0..n_k {
                        let vp = vh_ptr.add(j * 32);
                        let w0 = _mm512_set1_ps(*p0_ptr.add(j));
                        o0l = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vp), o0l);
                        o0h = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vp.add(16)), o0h);
                    }
                    _mm512_storeu_ps(out0, o0l);
                    _mm512_storeu_ps(out0.add(16), o0h);
                } else {
                    let mut c = 0usize;
                    while c + 16 <= hd {
                        let mut o0 = _mm512_setzero_ps();
                        for j in 0..n_k {
                            let w0 = _mm512_set1_ps(*p0_ptr.add(j));
                            o0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vh_ptr.add(j * hd + c)), o0);
                        }
                        _mm512_storeu_ps(out0.add(c), o0);
                        c += 16;
                    }
                    while c < hd {
                        let mut o0 = 0.0f32;
                        for j in 0..n_k {
                            o0 += *p0_ptr.add(j) * *vh_ptr.add(j * hd + c);
                        }
                        *out0.add(c) = o0;
                        c += 1;
                    }
                }
                i += 1;
            }
        }
    }

    /// 4-query tiled AVX-512 attention core for one head (shared by self-attn & cross-attn).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn attend_head_core<const BIAS_MODE: u8, const SMALL_LUT: bool>(
        n_q: usize,
        n_k: usize,
        hd: usize,
        q_base: *const f32,
        q_stride: usize,
        out_base: *mut f32,
        out_stride: usize,
        kt_ptr: *const f32,
        vh_ptr: *const f32,
        mask_bias: *const f32,
        probs_ptr: *mut f32,
        pair_codes: *const u32,
        lut1: *const f32,
        lut2: *const f32,
        max_code: usize,
        g1: f32,
        g2: f32,
    ) {
        if n_k <= 64 {
            let n_chunks = n_k.div_ceil(16);
            unsafe {
                match n_chunks {
                    1 => attend_head_core_reg::<BIAS_MODE, SMALL_LUT, 1>(
                        n_q, n_k, hd, q_base, q_stride, out_base, out_stride, kt_ptr, vh_ptr,
                        mask_bias, probs_ptr, pair_codes, lut1, lut2, max_code, g1, g2,
                    ),
                    2 => attend_head_core_reg::<BIAS_MODE, SMALL_LUT, 2>(
                        n_q, n_k, hd, q_base, q_stride, out_base, out_stride, kt_ptr, vh_ptr,
                        mask_bias, probs_ptr, pair_codes, lut1, lut2, max_code, g1, g2,
                    ),
                    3 => attend_head_core_reg::<BIAS_MODE, SMALL_LUT, 3>(
                        n_q, n_k, hd, q_base, q_stride, out_base, out_stride, kt_ptr, vh_ptr,
                        mask_bias, probs_ptr, pair_codes, lut1, lut2, max_code, g1, g2,
                    ),
                    4 => attend_head_core_reg::<BIAS_MODE, SMALL_LUT, 4>(
                        n_q, n_k, hd, q_base, q_stride, out_base, out_stride, kt_ptr, vh_ptr,
                        mask_bias, probs_ptr, pair_codes, lut1, lut2, max_code, g1, g2,
                    ),
                    _ => unreachable!(),
                }
            }
            return;
        }
        let n_pad = n_k.div_ceil(16) * 16;
        let v_scale = _mm512_set1_ps(1.0f32 / (hd as f32).sqrt());
        let v_neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
        let lut_eff = if SMALL_LUT {
            unsafe { preload_small_lut::<BIAS_MODE>(lut1, lut2, max_code, g1, g2) }
        } else {
            _mm512_setzero_ps()
        };

        unsafe {
            let p0_ptr = probs_ptr;
            let p1_ptr = probs_ptr.add(n_pad);
            let p2_ptr = probs_ptr.add(2 * n_pad);
            let p3_ptr = probs_ptr.add(3 * n_pad);

            let mut i = 0usize;
            while i + 4 <= n_q {
                let q0 = q_base.add(i * q_stride);
                let q1 = q_base.add((i + 1) * q_stride);
                let q2 = q_base.add((i + 2) * q_stride);
                let q3 = q_base.add((i + 3) * q_stride);

                let mut vmax0 = v_neg_inf;
                let mut vmax1 = v_neg_inf;
                let mut vmax2 = v_neg_inf;
                let mut vmax3 = v_neg_inf;

                let mut jb = 0usize;
                while jb < n_pad {
                    let valid = (n_k - jb).min(16);
                    let mut s0a = _mm512_setzero_ps();
                    let mut s1a = _mm512_setzero_ps();
                    let mut s2a = _mm512_setzero_ps();
                    let mut s3a = _mm512_setzero_ps();
                    let mut s0b = _mm512_setzero_ps();
                    let mut s1b = _mm512_setzero_ps();
                    let mut s2b = _mm512_setzero_ps();
                    let mut s3b = _mm512_setzero_ps();

                    let mut c = 0usize;
                    while c + 2 <= hd {
                        let kv0 = _mm512_loadu_ps(kt_ptr.add(c * n_pad + jb));
                        let kv1 = _mm512_loadu_ps(kt_ptr.add((c + 1) * n_pad + jb));
                        s0a = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c)), kv0, s0a);
                        s1a = _mm512_fmadd_ps(_mm512_set1_ps(*q1.add(c)), kv0, s1a);
                        s2a = _mm512_fmadd_ps(_mm512_set1_ps(*q2.add(c)), kv0, s2a);
                        s3a = _mm512_fmadd_ps(_mm512_set1_ps(*q3.add(c)), kv0, s3a);
                        s0b = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c + 1)), kv1, s0b);
                        s1b = _mm512_fmadd_ps(_mm512_set1_ps(*q1.add(c + 1)), kv1, s1b);
                        s2b = _mm512_fmadd_ps(_mm512_set1_ps(*q2.add(c + 1)), kv1, s2b);
                        s3b = _mm512_fmadd_ps(_mm512_set1_ps(*q3.add(c + 1)), kv1, s3b);
                        c += 2;
                    }
                    if c < hd {
                        let kv = _mm512_loadu_ps(kt_ptr.add(c * n_pad + jb));
                        s0a = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c)), kv, s0a);
                        s1a = _mm512_fmadd_ps(_mm512_set1_ps(*q1.add(c)), kv, s1a);
                        s2a = _mm512_fmadd_ps(_mm512_set1_ps(*q2.add(c)), kv, s2a);
                        s3a = _mm512_fmadd_ps(_mm512_set1_ps(*q3.add(c)), kv, s3a);
                    }
                    let mut s0 = _mm512_add_ps(s0a, s0b);
                    let mut s1 = _mm512_add_ps(s1a, s1b);
                    let mut s2 = _mm512_add_ps(s2a, s2b);
                    let mut s3 = _mm512_add_ps(s3a, s3b);

                    let mb = _mm512_loadu_ps(mask_bias.add(jb));
                    if BIAS_MODE == BIAS_NONE {
                        s0 = _mm512_fmadd_ps(s0, v_scale, mb);
                        s1 = _mm512_fmadd_ps(s1, v_scale, mb);
                        s2 = _mm512_fmadd_ps(s2, v_scale, mb);
                        s3 = _mm512_fmadd_ps(s3, v_scale, mb);
                    } else {
                        let b0 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add(i * n_k), jb, valid, lut1, lut2, lut_eff, max_code, g1, g2);
                        let b1 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add((i + 1) * n_k), jb, valid, lut1, lut2, lut_eff, max_code, g1, g2);
                        let b2 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add((i + 2) * n_k), jb, valid, lut1, lut2, lut_eff, max_code, g1, g2);
                        let b3 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add((i + 3) * n_k), jb, valid, lut1, lut2, lut_eff, max_code, g1, g2);
                        s0 = _mm512_add_ps(_mm512_fmadd_ps(s0, v_scale, b0), mb);
                        s1 = _mm512_add_ps(_mm512_fmadd_ps(s1, v_scale, b1), mb);
                        s2 = _mm512_add_ps(_mm512_fmadd_ps(s2, v_scale, b2), mb);
                        s3 = _mm512_add_ps(_mm512_fmadd_ps(s3, v_scale, b3), mb);
                    }

                    if valid < 16 {
                        let kmask: __mmask16 = (1u16 << valid) - 1;
                        s0 = _mm512_mask_blend_ps(kmask, v_neg_inf, s0);
                        s1 = _mm512_mask_blend_ps(kmask, v_neg_inf, s1);
                        s2 = _mm512_mask_blend_ps(kmask, v_neg_inf, s2);
                        s3 = _mm512_mask_blend_ps(kmask, v_neg_inf, s3);
                    }

                    _mm512_storeu_ps(p0_ptr.add(jb), s0);
                    _mm512_storeu_ps(p1_ptr.add(jb), s1);
                    _mm512_storeu_ps(p2_ptr.add(jb), s2);
                    _mm512_storeu_ps(p3_ptr.add(jb), s3);

                    vmax0 = _mm512_max_ps(vmax0, s0);
                    vmax1 = _mm512_max_ps(vmax1, s1);
                    vmax2 = _mm512_max_ps(vmax2, s2);
                    vmax3 = _mm512_max_ps(vmax3, s3);
                    jb += 16;
                }

                let vm0 = _mm512_set1_ps(_mm512_reduce_max_ps(vmax0));
                let vm1 = _mm512_set1_ps(_mm512_reduce_max_ps(vmax1));
                let vm2 = _mm512_set1_ps(_mm512_reduce_max_ps(vmax2));
                let vm3 = _mm512_set1_ps(_mm512_reduce_max_ps(vmax3));

                let mut vsum0 = _mm512_setzero_ps();
                let mut vsum1 = _mm512_setzero_ps();
                let mut vsum2 = _mm512_setzero_ps();
                let mut vsum3 = _mm512_setzero_ps();

                jb = 0;
                while jb < n_pad {
                    let valid = (n_k - jb).min(16);
                    let mut e0 = exp_neg_zmm(_mm512_sub_ps(_mm512_loadu_ps(p0_ptr.add(jb)), vm0));
                    let mut e1 = exp_neg_zmm(_mm512_sub_ps(_mm512_loadu_ps(p1_ptr.add(jb)), vm1));
                    let mut e2 = exp_neg_zmm(_mm512_sub_ps(_mm512_loadu_ps(p2_ptr.add(jb)), vm2));
                    let mut e3 = exp_neg_zmm(_mm512_sub_ps(_mm512_loadu_ps(p3_ptr.add(jb)), vm3));
                    if valid < 16 {
                        let kmask: __mmask16 = (1u16 << valid) - 1;
                        e0 = _mm512_maskz_mov_ps(kmask, e0);
                        e1 = _mm512_maskz_mov_ps(kmask, e1);
                        e2 = _mm512_maskz_mov_ps(kmask, e2);
                        e3 = _mm512_maskz_mov_ps(kmask, e3);
                    }
                    vsum0 = _mm512_add_ps(vsum0, e0);
                    vsum1 = _mm512_add_ps(vsum1, e1);
                    vsum2 = _mm512_add_ps(vsum2, e2);
                    vsum3 = _mm512_add_ps(vsum3, e3);
                    _mm512_storeu_ps(p0_ptr.add(jb), e0);
                    _mm512_storeu_ps(p1_ptr.add(jb), e1);
                    _mm512_storeu_ps(p2_ptr.add(jb), e2);
                    _mm512_storeu_ps(p3_ptr.add(jb), e3);
                    jb += 16;
                }

                let sum0 = _mm512_reduce_add_ps(vsum0);
                let sum1 = _mm512_reduce_add_ps(vsum1);
                let sum2 = _mm512_reduce_add_ps(vsum2);
                let sum3 = _mm512_reduce_add_ps(vsum3);
                let inv0 = 1.0 / if sum0 < 1e-20 { 1e-20 } else { sum0 };
                let inv1 = 1.0 / if sum1 < 1e-20 { 1e-20 } else { sum1 };
                let inv2 = 1.0 / if sum2 < 1e-20 { 1e-20 } else { sum2 };
                let inv3 = 1.0 / if sum3 < 1e-20 { 1e-20 } else { sum3 };

                // Normalize softmax weights before P*V to prevent large-V accumulation overflow.
                let vinv0 = _mm512_set1_ps(inv0);
                let vinv1 = _mm512_set1_ps(inv1);
                let vinv2 = _mm512_set1_ps(inv2);
                let vinv3 = _mm512_set1_ps(inv3);
                jb = 0;
                while jb < n_pad {
                    _mm512_storeu_ps(p0_ptr.add(jb), _mm512_mul_ps(_mm512_loadu_ps(p0_ptr.add(jb)), vinv0));
                    _mm512_storeu_ps(p1_ptr.add(jb), _mm512_mul_ps(_mm512_loadu_ps(p1_ptr.add(jb)), vinv1));
                    _mm512_storeu_ps(p2_ptr.add(jb), _mm512_mul_ps(_mm512_loadu_ps(p2_ptr.add(jb)), vinv2));
                    _mm512_storeu_ps(p3_ptr.add(jb), _mm512_mul_ps(_mm512_loadu_ps(p3_ptr.add(jb)), vinv3));
                    jb += 16;
                }

                let out0 = out_base.add(i * out_stride);
                let out1 = out_base.add((i + 1) * out_stride);
                let out2 = out_base.add((i + 2) * out_stride);
                let out3 = out_base.add((i + 3) * out_stride);

                if hd == 32 {
                    let mut o0l = _mm512_setzero_ps();
                    let mut o0h = _mm512_setzero_ps();
                    let mut o1l = _mm512_setzero_ps();
                    let mut o1h = _mm512_setzero_ps();
                    let mut o2l = _mm512_setzero_ps();
                    let mut o2h = _mm512_setzero_ps();
                    let mut o3l = _mm512_setzero_ps();
                    let mut o3h = _mm512_setzero_ps();
                    for j in 0..n_k {
                        let vp = vh_ptr.add(j * 32);
                        let vl = _mm512_loadu_ps(vp);
                        let vh = _mm512_loadu_ps(vp.add(16));
                        let w0 = _mm512_set1_ps(*p0_ptr.add(j));
                        let w1 = _mm512_set1_ps(*p1_ptr.add(j));
                        let w2 = _mm512_set1_ps(*p2_ptr.add(j));
                        let w3 = _mm512_set1_ps(*p3_ptr.add(j));
                        o0l = _mm512_fmadd_ps(w0, vl, o0l);
                        o0h = _mm512_fmadd_ps(w0, vh, o0h);
                        o1l = _mm512_fmadd_ps(w1, vl, o1l);
                        o1h = _mm512_fmadd_ps(w1, vh, o1h);
                        o2l = _mm512_fmadd_ps(w2, vl, o2l);
                        o2h = _mm512_fmadd_ps(w2, vh, o2h);
                        o3l = _mm512_fmadd_ps(w3, vl, o3l);
                        o3h = _mm512_fmadd_ps(w3, vh, o3h);
                    }
                    _mm512_storeu_ps(out0, o0l);
                    _mm512_storeu_ps(out0.add(16), o0h);
                    _mm512_storeu_ps(out1, o1l);
                    _mm512_storeu_ps(out1.add(16), o1h);
                    _mm512_storeu_ps(out2, o2l);
                    _mm512_storeu_ps(out2.add(16), o2h);
                    _mm512_storeu_ps(out3, o3l);
                    _mm512_storeu_ps(out3.add(16), o3h);
                } else {
                    let mut c = 0usize;
                    while c + 16 <= hd {
                        let mut o0 = _mm512_setzero_ps();
                        let mut o1 = _mm512_setzero_ps();
                        let mut o2 = _mm512_setzero_ps();
                        let mut o3 = _mm512_setzero_ps();
                        for j in 0..n_k {
                            let v = _mm512_loadu_ps(vh_ptr.add(j * hd + c));
                            o0 = _mm512_fmadd_ps(_mm512_set1_ps(*p0_ptr.add(j)), v, o0);
                            o1 = _mm512_fmadd_ps(_mm512_set1_ps(*p1_ptr.add(j)), v, o1);
                            o2 = _mm512_fmadd_ps(_mm512_set1_ps(*p2_ptr.add(j)), v, o2);
                            o3 = _mm512_fmadd_ps(_mm512_set1_ps(*p3_ptr.add(j)), v, o3);
                        }
                        _mm512_storeu_ps(out0.add(c), o0);
                        _mm512_storeu_ps(out1.add(c), o1);
                        _mm512_storeu_ps(out2.add(c), o2);
                        _mm512_storeu_ps(out3.add(c), o3);
                        c += 16;
                    }
                    while c < hd {
                        let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for j in 0..n_k {
                            let v = *vh_ptr.add(j * hd + c);
                            o0 += *p0_ptr.add(j) * v;
                            o1 += *p1_ptr.add(j) * v;
                            o2 += *p2_ptr.add(j) * v;
                            o3 += *p3_ptr.add(j) * v;
                        }
                        *out0.add(c) = o0;
                        *out1.add(c) = o1;
                        *out2.add(c) = o2;
                        *out3.add(c) = o3;
                        c += 1;
                    }
                }
                i += 4;
            }

            // 1-query tail
            while i < n_q {
                let q0 = q_base.add(i * q_stride);
                let mut vmax0 = v_neg_inf;
                let mut jb = 0usize;
                while jb < n_pad {
                    let valid = (n_k - jb).min(16);
                    let mut s0a = _mm512_setzero_ps();
                    let mut s0b = _mm512_setzero_ps();
                    let mut c = 0usize;
                    while c + 2 <= hd {
                        let kv0 = _mm512_loadu_ps(kt_ptr.add(c * n_pad + jb));
                        let kv1 = _mm512_loadu_ps(kt_ptr.add((c + 1) * n_pad + jb));
                        s0a = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c)), kv0, s0a);
                        s0b = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c + 1)), kv1, s0b);
                        c += 2;
                    }
                    if c < hd {
                        let kv = _mm512_loadu_ps(kt_ptr.add(c * n_pad + jb));
                        s0a = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(c)), kv, s0a);
                    }
                    let mut s0 = _mm512_add_ps(s0a, s0b);
                    let mb = _mm512_loadu_ps(mask_bias.add(jb));
                    if BIAS_MODE == BIAS_NONE {
                        s0 = _mm512_fmadd_ps(s0, v_scale, mb);
                    } else {
                        let b0 = load_bias_16::<BIAS_MODE, SMALL_LUT>(pair_codes.add(i * n_k), jb, valid, lut1, lut2, lut_eff, max_code, g1, g2);
                        s0 = _mm512_add_ps(_mm512_fmadd_ps(s0, v_scale, b0), mb);
                    }
                    if valid < 16 {
                        let kmask: __mmask16 = (1u16 << valid) - 1;
                        s0 = _mm512_mask_blend_ps(kmask, v_neg_inf, s0);
                    }
                    _mm512_storeu_ps(p0_ptr.add(jb), s0);
                    vmax0 = _mm512_max_ps(vmax0, s0);
                    jb += 16;
                }

                let vm0 = _mm512_set1_ps(_mm512_reduce_max_ps(vmax0));
                let mut vsum0 = _mm512_setzero_ps();
                jb = 0;
                while jb < n_pad {
                    let valid = (n_k - jb).min(16);
                    let mut e0 = exp_neg_zmm(_mm512_sub_ps(_mm512_loadu_ps(p0_ptr.add(jb)), vm0));
                    if valid < 16 {
                        let kmask: __mmask16 = (1u16 << valid) - 1;
                        e0 = _mm512_maskz_mov_ps(kmask, e0);
                    }
                    vsum0 = _mm512_add_ps(vsum0, e0);
                    _mm512_storeu_ps(p0_ptr.add(jb), e0);
                    jb += 16;
                }
                let sum0 = _mm512_reduce_add_ps(vsum0);
                let inv0 = 1.0 / if sum0 < 1e-20 { 1e-20 } else { sum0 };
                let vinv0 = _mm512_set1_ps(inv0);
                jb = 0;
                while jb < n_pad {
                    _mm512_storeu_ps(p0_ptr.add(jb), _mm512_mul_ps(_mm512_loadu_ps(p0_ptr.add(jb)), vinv0));
                    jb += 16;
                }
                let out0 = out_base.add(i * out_stride);

                if hd == 32 {
                    let mut o0l = _mm512_setzero_ps();
                    let mut o0h = _mm512_setzero_ps();
                    for j in 0..n_k {
                        let vp = vh_ptr.add(j * 32);
                        let w0 = _mm512_set1_ps(*p0_ptr.add(j));
                        o0l = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vp), o0l);
                        o0h = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vp.add(16)), o0h);
                    }
                    _mm512_storeu_ps(out0, o0l);
                    _mm512_storeu_ps(out0.add(16), o0h);
                } else {
                    let mut c = 0usize;
                    while c + 16 <= hd {
                        let mut o0 = _mm512_setzero_ps();
                        for j in 0..n_k {
                            let w0 = _mm512_set1_ps(*p0_ptr.add(j));
                            o0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vh_ptr.add(j * hd + c)), o0);
                        }
                        _mm512_storeu_ps(out0.add(c), o0);
                        c += 16;
                    }
                    while c < hd {
                        let mut o0 = 0.0f32;
                        for j in 0..n_k {
                            o0 += *p0_ptr.add(j) * *vh_ptr.add(j * hd + c);
                        }
                        *out0.add(c) = o0;
                        c += 1;
                    }
                }
                i += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn self_attend_v4(
        n: usize,
        n_heads: usize,
        head_dim: usize,
        qkv: &[f32],
        pair_codes: &[u32],
        lut_layer1: &[f32],
        lut_layer2: Option<(&[f32], &[f32], &[f32])>,
        lut_entries: usize,
        mask_bias: &[f32],
        kt_buf: &mut [f32],
        vh_buf: &mut [f32],
        probs_buf: &mut [f32],
        attn_ctx: &mut [f32],
    ) {
        let d = n_heads * head_dim;
        let qkv_stride = 3 * d;
        let n_pad = n.div_ceil(16) * 16;
        let max_code = lut_entries - 1;
        unsafe {
            for head in 0..n_heads {
                let h_off = head * head_dim;
                pack_kt_vh(
                    n,
                    head_dim,
                    qkv.as_ptr().add(d + h_off),
                    qkv_stride,
                    qkv.as_ptr().add(2 * d + h_off),
                    qkv_stride,
                    n_pad,
                    kt_buf.as_mut_ptr(),
                    vh_buf.as_mut_ptr(),
                );
                let lut1 = lut_layer1.as_ptr().add(head * lut_entries);
                let small_lut = lut_entries <= 16;
                if let Some((l2, g1s, g2s)) = lut_layer2 {
                    if small_lut {
                        attend_head_core::<BIAS_SMOLGEN, true>(
                            n,
                            n,
                            head_dim,
                            qkv.as_ptr().add(h_off),
                            qkv_stride,
                            attn_ctx.as_mut_ptr().add(h_off),
                            d,
                            kt_buf.as_ptr(),
                            vh_buf.as_ptr(),
                            mask_bias.as_ptr(),
                            probs_buf.as_mut_ptr(),
                            pair_codes.as_ptr(),
                            lut1,
                            l2.as_ptr().add(head * lut_entries),
                            max_code,
                            g1s[head],
                            g2s[head],
                        );
                    } else {
                        attend_head_core::<BIAS_SMOLGEN, false>(
                            n,
                            n,
                            head_dim,
                            qkv.as_ptr().add(h_off),
                            qkv_stride,
                            attn_ctx.as_mut_ptr().add(h_off),
                            d,
                            kt_buf.as_ptr(),
                            vh_buf.as_ptr(),
                            mask_bias.as_ptr(),
                            probs_buf.as_mut_ptr(),
                            pair_codes.as_ptr(),
                            lut1,
                            l2.as_ptr().add(head * lut_entries),
                            max_code,
                            g1s[head],
                            g2s[head],
                        );
                    }
                } else if small_lut {
                    attend_head_core::<BIAS_STATIC, true>(
                        n,
                        n,
                        head_dim,
                        qkv.as_ptr().add(h_off),
                        qkv_stride,
                        attn_ctx.as_mut_ptr().add(h_off),
                        d,
                        kt_buf.as_ptr(),
                        vh_buf.as_ptr(),
                        mask_bias.as_ptr(),
                        probs_buf.as_mut_ptr(),
                        pair_codes.as_ptr(),
                        lut1,
                        lut1,
                        max_code,
                        1.0,
                        0.0,
                    );
                } else {
                    attend_head_core::<BIAS_STATIC, false>(
                        n,
                        n,
                        head_dim,
                        qkv.as_ptr().add(h_off),
                        qkv_stride,
                        attn_ctx.as_mut_ptr().add(h_off),
                        d,
                        kt_buf.as_ptr(),
                        vh_buf.as_ptr(),
                        mask_bias.as_ptr(),
                        probs_buf.as_mut_ptr(),
                        pair_codes.as_ptr(),
                        lut1,
                        lut1,
                        max_code,
                        1.0,
                        0.0,
                    );
                }
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn fold512_to_128(v: __m512) -> __m128 {
        let a0 = _mm512_castps512_ps128(v);
        let a1 = _mm512_extractf32x4_ps::<1>(v);
        let a2 = _mm512_extractf32x4_ps::<2>(v);
        let a3 = _mm512_extractf32x4_ps::<3>(v);
        _mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3))
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn dot4_hd32_zmm(
        q_lo: __m512,
        q_hi: __m512,
        k0: *const f32,
        k1: *const f32,
        k2: *const f32,
        k3: *const f32,
    ) -> __m128 {
        unsafe {
            let p0 = _mm512_fmadd_ps(
                q_hi,
                _mm512_loadu_ps(k0.add(16)),
                _mm512_mul_ps(q_lo, _mm512_loadu_ps(k0)),
            );
            let p1 = _mm512_fmadd_ps(
                q_hi,
                _mm512_loadu_ps(k1.add(16)),
                _mm512_mul_ps(q_lo, _mm512_loadu_ps(k1)),
            );
            let p2 = _mm512_fmadd_ps(
                q_hi,
                _mm512_loadu_ps(k2.add(16)),
                _mm512_mul_ps(q_lo, _mm512_loadu_ps(k2)),
            );
            let p3 = _mm512_fmadd_ps(
                q_hi,
                _mm512_loadu_ps(k3.add(16)),
                _mm512_mul_ps(q_lo, _mm512_loadu_ps(k3)),
            );
            let x0 = fold512_to_128(p0);
            let x1 = fold512_to_128(p1);
            let x2 = fold512_to_128(p2);
            let x3 = fold512_to_128(p3);
            let t0 = _mm_unpacklo_ps(x0, x1);
            let t1 = _mm_unpackhi_ps(x0, x1);
            let t2 = _mm_unpacklo_ps(x2, x3);
            let t3 = _mm_unpackhi_ps(x2, x3);
            let r0 = _mm_movelh_ps(t0, t2);
            let r1 = _mm_movehl_ps(t2, t0);
            let r2 = _mm_movelh_ps(t1, t3);
            let r3 = _mm_movehl_ps(t3, t1);
            _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3))
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn attend_query0_head<const BIAS_MODE: u8, const SMALL_LUT: bool>(
        n: usize,
        hd: usize,
        q0: *const f32,
        k_base: *const f32,
        v_base: *const f32,
        qkv_stride: usize,
        pair_row0: *const u32,
        lut1: *const f32,
        lut2: *const f32,
        max_code: usize,
        g1: f32,
        g2: f32,
        mask_bias: *const f32,
        probs_ptr: *mut f32,
        out0: *mut f32,
    ) {
        let n_pad = n.div_ceil(16) * 16;
        let v_scale = _mm512_set1_ps(1.0f32 / (hd as f32).sqrt());
        let v_neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
        let lut_eff = if SMALL_LUT {
            unsafe { preload_small_lut::<BIAS_MODE>(lut1, lut2, max_code, g1, g2) }
        } else {
            _mm512_setzero_ps()
        };

        unsafe {
            let mut vmax0 = v_neg_inf;
            if hd == 32 {
                let q_lo = _mm512_loadu_ps(q0);
                let q_hi = _mm512_loadu_ps(q0.add(16));
                let mut jb = 0usize;
                while jb < n_pad {
                    let valid = (n - jb).min(16);
                    let mut s0 = if valid == 16 {
                        let kb = k_base.add(jb * qkv_stride);
                        let d0 = dot4_hd32_zmm(
                            q_lo,
                            q_hi,
                            kb,
                            kb.add(qkv_stride),
                            kb.add(2 * qkv_stride),
                            kb.add(3 * qkv_stride),
                        );
                        let kb4 = kb.add(4 * qkv_stride);
                        let d1 = dot4_hd32_zmm(
                            q_lo,
                            q_hi,
                            kb4,
                            kb4.add(qkv_stride),
                            kb4.add(2 * qkv_stride),
                            kb4.add(3 * qkv_stride),
                        );
                        let kb8 = kb.add(8 * qkv_stride);
                        let d2 = dot4_hd32_zmm(
                            q_lo,
                            q_hi,
                            kb8,
                            kb8.add(qkv_stride),
                            kb8.add(2 * qkv_stride),
                            kb8.add(3 * qkv_stride),
                        );
                        let kb12 = kb.add(12 * qkv_stride);
                        let d3 = dot4_hd32_zmm(
                            q_lo,
                            q_hi,
                            kb12,
                            kb12.add(qkv_stride),
                            kb12.add(2 * qkv_stride),
                            kb12.add(3 * qkv_stride),
                        );
                        let v = _mm512_castps128_ps512(d0);
                        let v = _mm512_insertf32x4::<1>(v, d1);
                        let v = _mm512_insertf32x4::<2>(v, d2);
                        _mm512_insertf32x4::<3>(v, d3)
                    } else {
                        let mut tmp = [0.0f32; 16];
                        let mut jj = 0usize;
                        while jj + 4 <= valid {
                            let kb = k_base.add((jb + jj) * qkv_stride);
                            let d4 = dot4_hd32_zmm(
                                q_lo,
                                q_hi,
                                kb,
                                kb.add(qkv_stride),
                                kb.add(2 * qkv_stride),
                                kb.add(3 * qkv_stride),
                            );
                            _mm_storeu_ps(tmp.as_mut_ptr().add(jj), d4);
                            jj += 4;
                        }
                        while jj < valid {
                            let kj = k_base.add((jb + jj) * qkv_stride);
                            let p = _mm512_fmadd_ps(
                                q_hi,
                                _mm512_loadu_ps(kj.add(16)),
                                _mm512_mul_ps(q_lo, _mm512_loadu_ps(kj)),
                            );
                            *tmp.get_unchecked_mut(jj) = _mm512_reduce_add_ps(p);
                            jj += 1;
                        }
                        _mm512_loadu_ps(tmp.as_ptr())
                    };
                    let b0 = load_bias_16::<BIAS_MODE, SMALL_LUT>(
                        pair_row0, jb, valid, lut1, lut2, lut_eff, max_code, g1, g2,
                    );
                    let mb = _mm512_loadu_ps(mask_bias.add(jb));
                    s0 = _mm512_add_ps(_mm512_fmadd_ps(s0, v_scale, b0), mb);
                    if valid < 16 {
                        let kmask: __mmask16 = (1u16 << valid) - 1;
                        s0 = _mm512_mask_blend_ps(kmask, v_neg_inf, s0);
                    }
                    _mm512_storeu_ps(probs_ptr.add(jb), s0);
                    vmax0 = _mm512_max_ps(vmax0, s0);
                    jb += 16;
                }
            } else {
                let mut jb = 0usize;
                while jb < n_pad {
                    let valid = (n - jb).min(16);
                    let mut tmp = [0.0f32; 16];
                    for jj in 0..valid {
                        let kj = k_base.add((jb + jj) * qkv_stride);
                        let mut acc = _mm512_setzero_ps();
                        let mut c = 0usize;
                        while c + 16 <= hd {
                            acc = _mm512_fmadd_ps(
                                _mm512_loadu_ps(q0.add(c)),
                                _mm512_loadu_ps(kj.add(c)),
                                acc,
                            );
                            c += 16;
                        }
                        let mut dot = _mm512_reduce_add_ps(acc);
                        while c < hd {
                            dot += *q0.add(c) * *kj.add(c);
                            c += 1;
                        }
                        *tmp.get_unchecked_mut(jj) = dot;
                    }
                    let mut s0 = _mm512_loadu_ps(tmp.as_ptr());
                    let b0 = load_bias_16::<BIAS_MODE, SMALL_LUT>(
                        pair_row0, jb, valid, lut1, lut2, lut_eff, max_code, g1, g2,
                    );
                    let mb = _mm512_loadu_ps(mask_bias.add(jb));
                    s0 = _mm512_add_ps(_mm512_fmadd_ps(s0, v_scale, b0), mb);
                    if valid < 16 {
                        let kmask: __mmask16 = (1u16 << valid) - 1;
                        s0 = _mm512_mask_blend_ps(kmask, v_neg_inf, s0);
                    }
                    _mm512_storeu_ps(probs_ptr.add(jb), s0);
                    vmax0 = _mm512_max_ps(vmax0, s0);
                    jb += 16;
                }
            }

            let vm0 = _mm512_set1_ps(_mm512_reduce_max_ps(vmax0));
            let mut vsum0 = _mm512_setzero_ps();
            let mut jb = 0usize;
            while jb < n_pad {
                let valid = (n - jb).min(16);
                let mut e0 = exp_neg_zmm(_mm512_sub_ps(_mm512_loadu_ps(probs_ptr.add(jb)), vm0));
                if valid < 16 {
                    let kmask: __mmask16 = (1u16 << valid) - 1;
                    e0 = _mm512_maskz_mov_ps(kmask, e0);
                }
                vsum0 = _mm512_add_ps(vsum0, e0);
                _mm512_storeu_ps(probs_ptr.add(jb), e0);
                jb += 16;
            }
            let sum0 = _mm512_reduce_add_ps(vsum0);
            let inv0 = 1.0 / if sum0 < 1e-20 { 1e-20 } else { sum0 };
            let vinv0 = _mm512_set1_ps(inv0);
            jb = 0;
            while jb < n_pad {
                _mm512_storeu_ps(
                    probs_ptr.add(jb),
                    _mm512_mul_ps(_mm512_loadu_ps(probs_ptr.add(jb)), vinv0),
                );
                jb += 16;
            }

            if hd == 32 {
                let mut o0l = _mm512_setzero_ps();
                let mut o0h = _mm512_setzero_ps();
                let mut o1l = _mm512_setzero_ps();
                let mut o1h = _mm512_setzero_ps();
                let mut j = 0usize;
                while j + 2 <= n {
                    let vp0 = v_base.add(j * qkv_stride);
                    let vp1 = vp0.add(qkv_stride);
                    let w0 = _mm512_set1_ps(*probs_ptr.add(j));
                    let w1 = _mm512_set1_ps(*probs_ptr.add(j + 1));
                    o0l = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vp0), o0l);
                    o0h = _mm512_fmadd_ps(w0, _mm512_loadu_ps(vp0.add(16)), o0h);
                    o1l = _mm512_fmadd_ps(w1, _mm512_loadu_ps(vp1), o1l);
                    o1h = _mm512_fmadd_ps(w1, _mm512_loadu_ps(vp1.add(16)), o1h);
                    j += 2;
                }
                if j < n {
                    let vp = v_base.add(j * qkv_stride);
                    let w = _mm512_set1_ps(*probs_ptr.add(j));
                    o0l = _mm512_fmadd_ps(w, _mm512_loadu_ps(vp), o0l);
                    o0h = _mm512_fmadd_ps(w, _mm512_loadu_ps(vp.add(16)), o0h);
                }
                _mm512_storeu_ps(out0, _mm512_add_ps(o0l, o1l));
                _mm512_storeu_ps(out0.add(16), _mm512_add_ps(o0h, o1h));
            } else {
                let mut c = 0usize;
                while c + 16 <= hd {
                    let mut o0 = _mm512_setzero_ps();
                    for j in 0..n {
                        let w0 = _mm512_set1_ps(*probs_ptr.add(j));
                        o0 = _mm512_fmadd_ps(
                            w0,
                            _mm512_loadu_ps(v_base.add(j * qkv_stride + c)),
                            o0,
                        );
                    }
                    _mm512_storeu_ps(out0.add(c), o0);
                    c += 16;
                }
                while c < hd {
                    let mut o0 = 0.0f32;
                    for j in 0..n {
                        o0 += *probs_ptr.add(j) * *v_base.add(j * qkv_stride + c);
                    }
                    *out0.add(c) = o0;
                    c += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn self_attend_v4_query0(
        n: usize,
        n_heads: usize,
        head_dim: usize,
        qkv: &[f32],
        pair_codes_row0: &[u32],
        lut_layer1: &[f32],
        lut_layer2: Option<(&[f32], &[f32], &[f32])>,
        lut_entries: usize,
        mask_bias: &[f32],
        probs_buf: &mut [f32],
        attn_ctx_row0: &mut [f32],
    ) {
        let d = n_heads * head_dim;
        let qkv_stride = 3 * d;
        let max_code = lut_entries - 1;
        let small_lut = lut_entries <= 16;
        unsafe {
            for head in 0..n_heads {
                let h_off = head * head_dim;
                let lut1 = lut_layer1.as_ptr().add(head * lut_entries);
                if let Some((l2, g1s, g2s)) = lut_layer2 {
                    if small_lut {
                        attend_query0_head::<BIAS_SMOLGEN, true>(
                            n,
                            head_dim,
                            qkv.as_ptr().add(h_off),
                            qkv.as_ptr().add(d + h_off),
                            qkv.as_ptr().add(2 * d + h_off),
                            qkv_stride,
                            pair_codes_row0.as_ptr(),
                            lut1,
                            l2.as_ptr().add(head * lut_entries),
                            max_code,
                            g1s[head],
                            g2s[head],
                            mask_bias.as_ptr(),
                            probs_buf.as_mut_ptr(),
                            attn_ctx_row0.as_mut_ptr().add(h_off),
                        );
                    } else {
                        attend_query0_head::<BIAS_SMOLGEN, false>(
                            n,
                            head_dim,
                            qkv.as_ptr().add(h_off),
                            qkv.as_ptr().add(d + h_off),
                            qkv.as_ptr().add(2 * d + h_off),
                            qkv_stride,
                            pair_codes_row0.as_ptr(),
                            lut1,
                            l2.as_ptr().add(head * lut_entries),
                            max_code,
                            g1s[head],
                            g2s[head],
                            mask_bias.as_ptr(),
                            probs_buf.as_mut_ptr(),
                            attn_ctx_row0.as_mut_ptr().add(h_off),
                        );
                    }
                } else if small_lut {
                    attend_query0_head::<BIAS_STATIC, true>(
                        n,
                        head_dim,
                        qkv.as_ptr().add(h_off),
                        qkv.as_ptr().add(d + h_off),
                        qkv.as_ptr().add(2 * d + h_off),
                        qkv_stride,
                        pair_codes_row0.as_ptr(),
                        lut1,
                        lut1,
                        max_code,
                        1.0,
                        0.0,
                        mask_bias.as_ptr(),
                        probs_buf.as_mut_ptr(),
                        attn_ctx_row0.as_mut_ptr().add(h_off),
                    );
                } else {
                    attend_query0_head::<BIAS_STATIC, false>(
                        n,
                        head_dim,
                        qkv.as_ptr().add(h_off),
                        qkv.as_ptr().add(d + h_off),
                        qkv.as_ptr().add(2 * d + h_off),
                        qkv_stride,
                        pair_codes_row0.as_ptr(),
                        lut1,
                        lut1,
                        max_code,
                        1.0,
                        0.0,
                        mask_bias.as_ptr(),
                        probs_buf.as_mut_ptr(),
                        attn_ctx_row0.as_mut_ptr().add(h_off),
                    );
                }
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn attend_shared_kv_batch(
        n_queries: usize,
        n_keys: usize,
        num_heads: usize,
        head_dim: usize,
        q_batch: &[f32],
        k: &[f32],
        v: &[f32],
        mask_bias: &[f32],
        kt_buf: &mut [f32],
        vh_buf: &mut [f32],
        probs_buf: &mut [f32],
        ctx_batch: &mut [f32],
    ) {
        let d_model = num_heads * head_dim;
        let n_pad = n_keys.div_ceil(16) * 16;
        unsafe {
            for head in 0..num_heads {
                let h_off = head * head_dim;
                pack_kt_vh(
                    n_keys,
                    head_dim,
                    k.as_ptr().add(h_off),
                    d_model,
                    v.as_ptr().add(h_off),
                    d_model,
                    n_pad,
                    kt_buf.as_mut_ptr(),
                    vh_buf.as_mut_ptr(),
                );
                attend_head_core::<BIAS_NONE, false>(
                    n_queries,
                    n_keys,
                    head_dim,
                    q_batch.as_ptr().add(h_off),
                    d_model,
                    ctx_batch.as_mut_ptr().add(h_off),
                    d_model,
                    kt_buf.as_ptr(),
                    vh_buf.as_ptr(),
                    mask_bias.as_ptr(),
                    probs_buf.as_mut_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    0,
                    1.0,
                    0.0,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn pack_kv_all_heads(
        n_keys: usize,
        num_heads: usize,
        head_dim: usize,
        k: &[f32],
        k_stride: usize,
        v: &[f32],
        v_stride: usize,
        kt_all: &mut [f32],
        vh_all: &mut [f32],
    ) {
        let n_pad = n_keys.div_ceil(16) * 16;
        let kt_head = head_dim * n_pad;
        let vh_head = n_keys * head_dim;
        unsafe {
            for head in 0..num_heads {
                let h_off = head * head_dim;
                pack_kt_vh(
                    n_keys,
                    head_dim,
                    k.as_ptr().add(h_off),
                    k_stride,
                    v.as_ptr().add(h_off),
                    v_stride,
                    n_pad,
                    kt_all.as_mut_ptr().add(head * kt_head),
                    vh_all.as_mut_ptr().add(head * vh_head),
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(crate) unsafe fn attend_shared_kv_prepacked(
        n_queries: usize,
        n_keys: usize,
        num_heads: usize,
        head_dim: usize,
        q_batch: &[f32],
        kt_all: &[f32],
        vh_all: &[f32],
        mask_bias: &[f32],
        probs_buf: &mut [f32],
        ctx_batch: &mut [f32],
    ) {
        let d_model = num_heads * head_dim;
        let n_pad = n_keys.div_ceil(16) * 16;
        let kt_head = head_dim * n_pad;
        let vh_head = n_keys * head_dim;
        unsafe {
            for head in 0..num_heads {
                let h_off = head * head_dim;
                attend_head_core::<BIAS_NONE, false>(
                    n_queries,
                    n_keys,
                    head_dim,
                    q_batch.as_ptr().add(h_off),
                    d_model,
                    ctx_batch.as_mut_ptr().add(h_off),
                    d_model,
                    kt_all.as_ptr().add(head * kt_head),
                    vh_all.as_ptr().add(head * vh_head),
                    mask_bias.as_ptr(),
                    probs_buf.as_mut_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    0,
                    1.0,
                    0.0,
                );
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

    #[inline(always)]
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

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hmax256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let m4 = _mm_max_ps(lo, hi);
        let sh = _mm_movehdup_ps(m4);
        let m2 = _mm_max_ps(m4, sh);
        let m1 = _mm_max_ss(m2, _mm_movehl_ps(sh, m2));
        _mm_cvtss_f32(m1)
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hmin256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let m4 = _mm_min_ps(lo, hi);
        let sh = _mm_movehdup_ps(m4);
        let m2 = _mm_min_ps(m4, sh);
        let m1 = _mm_min_ss(m2, _mm_movehl_ps(sh, m2));
        _mm_cvtss_f32(m1)
    }

    #[allow(clippy::excessive_precision)]
    #[inline(always)]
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

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot2_row_inline(x: &[f32], w0: &[f32], w1: &[f32]) -> (f32, f32) {
        let n = x.len();
        let mut i = 0usize;
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        unsafe {
            let xp = x.as_ptr();
            let p0 = w0.as_ptr();
            let p1 = w1.as_ptr();
            while i + 8 <= n {
                let vx = _mm256_loadu_ps(xp.add(i));
                acc0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(p0.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(p1.add(i)), acc1);
                i += 8;
            }
        }
        let mut s0 = unsafe { hsum256(acc0) };
        let mut s1 = unsafe { hsum256(acc1) };
        while i < n {
            let xv = x[i];
            s0 += xv * w0[i];
            s1 += xv * w1[i];
            i += 1;
        }
        (s0, s1)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn dot2_f32(x: &[f32], w0: &[f32], w1: &[f32]) -> (f32, f32) {
        unsafe { dot2_row_inline(x, w0, w1) }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn dot2_batch_bias(
        n: usize,
        d: usize,
        x: &[f32],
        w0: &[f32],
        w1: &[f32],
        b0: f32,
        b1: f32,
        out0: &mut [f32],
        out1: &mut [f32],
    ) {
        let w0 = &w0[..d];
        let w1 = &w1[..d];
        for i in 0..n {
            let (d0, d1) = unsafe { dot2_row_inline(&x[i * d..(i + 1) * d], w0, w1) };
            out0[i] = d0 + b0;
            out1[i] = d1 + b1;
        }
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

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn store_ps_256<const ADD_RESIDUAL: bool>(dst: *mut f32, v: __m256) {
        unsafe {
            let out = if ADD_RESIDUAL {
                _mm256_add_ps(_mm256_loadu_ps(dst), v)
            } else {
                v
            };
            _mm256_storeu_ps(dst, out);
        }
    }

    /// 4x16 register-blocked AVX2+FMA GEMM over contiguous `[O/64, K, 64]` weight panels,
    /// with a specialized `n == 1` multi-accumulator GEMV fast path (8/6/4 YMM accumulators,
    /// zero spills, single K-pass per 64/48/32-col slice, exact ascending K FMA order).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn gemm_packed64_impl<const ADD_RESIDUAL: bool>(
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
            if n == 1 {
                let xp = inputs.as_ptr();
                let op_base = out.as_mut_ptr();
                for panel in 0..n_panels {
                    let col = panel * 64;
                    let rem = (d_out - col).min(64);
                    let panel_base = panel * panel_elems;
                    let panel_ptr = w_packed.as_ptr().add(panel_base);

                    if rem == 64 {
                        let bp = b.as_ptr().add(col);
                        let mut c0 = _mm256_loadu_ps(bp);
                        let mut c1 = _mm256_loadu_ps(bp.add(8));
                        let mut c2 = _mm256_loadu_ps(bp.add(16));
                        let mut c3 = _mm256_loadu_ps(bp.add(24));
                        let mut c4 = _mm256_loadu_ps(bp.add(32));
                        let mut c5 = _mm256_loadu_ps(bp.add(40));
                        let mut c6 = _mm256_loadu_ps(bp.add(48));
                        let mut c7 = _mm256_loadu_ps(bp.add(56));
                        for i in 0..d_in {
                            let xv = _mm256_set1_ps(*xp.add(i));
                            let wp = panel_ptr.add(i * 64);
                            c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), c0);
                            c1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), c1);
                            c2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(16)), c2);
                            c3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(24)), c3);
                            c4 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(32)), c4);
                            c5 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(40)), c5);
                            c6 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(48)), c6);
                            c7 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(56)), c7);
                        }
                        let op = op_base.add(col);
                        store_ps_256::<ADD_RESIDUAL>(op, c0);
                        store_ps_256::<ADD_RESIDUAL>(op.add(8), c1);
                        store_ps_256::<ADD_RESIDUAL>(op.add(16), c2);
                        store_ps_256::<ADD_RESIDUAL>(op.add(24), c3);
                        store_ps_256::<ADD_RESIDUAL>(op.add(32), c4);
                        store_ps_256::<ADD_RESIDUAL>(op.add(40), c5);
                        store_ps_256::<ADD_RESIDUAL>(op.add(48), c6);
                        store_ps_256::<ADD_RESIDUAL>(op.add(56), c7);
                        continue;
                    }

                    let mut sub = 0usize;
                    if rem >= 48 {
                        let bp = b.as_ptr().add(col);
                        let mut c0 = _mm256_loadu_ps(bp);
                        let mut c1 = _mm256_loadu_ps(bp.add(8));
                        let mut c2 = _mm256_loadu_ps(bp.add(16));
                        let mut c3 = _mm256_loadu_ps(bp.add(24));
                        let mut c4 = _mm256_loadu_ps(bp.add(32));
                        let mut c5 = _mm256_loadu_ps(bp.add(40));
                        for i in 0..d_in {
                            let xv = _mm256_set1_ps(*xp.add(i));
                            let wp = panel_ptr.add(i * 64);
                            c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), c0);
                            c1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), c1);
                            c2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(16)), c2);
                            c3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(24)), c3);
                            c4 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(32)), c4);
                            c5 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(40)), c5);
                        }
                        let op = op_base.add(col);
                        store_ps_256::<ADD_RESIDUAL>(op, c0);
                        store_ps_256::<ADD_RESIDUAL>(op.add(8), c1);
                        store_ps_256::<ADD_RESIDUAL>(op.add(16), c2);
                        store_ps_256::<ADD_RESIDUAL>(op.add(24), c3);
                        store_ps_256::<ADD_RESIDUAL>(op.add(32), c4);
                        store_ps_256::<ADD_RESIDUAL>(op.add(40), c5);
                        sub = 48;
                    } else if rem >= 32 {
                        let bp = b.as_ptr().add(col);
                        let mut c0 = _mm256_loadu_ps(bp);
                        let mut c1 = _mm256_loadu_ps(bp.add(8));
                        let mut c2 = _mm256_loadu_ps(bp.add(16));
                        let mut c3 = _mm256_loadu_ps(bp.add(24));
                        for i in 0..d_in {
                            let xv = _mm256_set1_ps(*xp.add(i));
                            let wp = panel_ptr.add(i * 64);
                            c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), c0);
                            c1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), c1);
                            c2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(16)), c2);
                            c3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(24)), c3);
                        }
                        let op = op_base.add(col);
                        store_ps_256::<ADD_RESIDUAL>(op, c0);
                        store_ps_256::<ADD_RESIDUAL>(op.add(8), c1);
                        store_ps_256::<ADD_RESIDUAL>(op.add(16), c2);
                        store_ps_256::<ADD_RESIDUAL>(op.add(24), c3);
                        sub = 32;
                    }
                    if sub + 16 <= rem {
                        let bp = b.as_ptr().add(col + sub);
                        let mut c0 = _mm256_loadu_ps(bp);
                        let mut c1 = _mm256_loadu_ps(bp.add(8));
                        for i in 0..d_in {
                            let xv = _mm256_set1_ps(*xp.add(i));
                            let wp = panel_ptr.add(i * 64 + sub);
                            c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), c0);
                            c1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), c1);
                        }
                        let op = op_base.add(col + sub);
                        store_ps_256::<ADD_RESIDUAL>(op, c0);
                        store_ps_256::<ADD_RESIDUAL>(op.add(8), c1);
                        sub += 16;
                    }
                    if sub + 8 <= rem {
                        let mut c0 = _mm256_loadu_ps(b.as_ptr().add(col + sub));
                        for i in 0..d_in {
                            let wp = panel_ptr.add(i * 64 + sub);
                            c0 = _mm256_fmadd_ps(
                                _mm256_set1_ps(*xp.add(i)),
                                _mm256_loadu_ps(wp),
                                c0,
                            );
                        }
                        store_ps_256::<ADD_RESIDUAL>(op_base.add(col + sub), c0);
                        sub += 8;
                    }
                    if sub < rem {
                        let x_row = &inputs[..d_in];
                        let o_row = &mut out[col..col + rem];
                        if ADD_RESIDUAL {
                            let mut acc = [0.0f32; 64];
                            acc[sub..rem].copy_from_slice(&b[col + sub..col + rem]);
                            for (i, &xi) in x_row.iter().enumerate() {
                                let wp = &w_packed[panel_base + i * 64..];
                                for j in sub..rem {
                                    acc[j] = xi.mul_add(wp[j], acc[j]);
                                }
                            }
                            for j in sub..rem {
                                o_row[j] += acc[j];
                            }
                        } else {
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
                return;
            }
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

                        for i in 0..d_in {
                            let x0 = _mm256_set1_ps(*x0p.add(i));
                            let x1 = _mm256_set1_ps(*x1p.add(i));
                            let x2 = _mm256_set1_ps(*x2p.add(i));
                            let x3 = _mm256_set1_ps(*x3p.add(i));

                            let wp = panel_ptr.add(i * 64 + sub);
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
                        }

                        let o0 = out.as_mut_ptr().add(row * d_out + col + sub);
                        store_ps_256::<ADD_RESIDUAL>(o0, c00);
                        store_ps_256::<ADD_RESIDUAL>(o0.add(8), c01);
                        let o1 = o0.add(d_out);
                        store_ps_256::<ADD_RESIDUAL>(o1, c10);
                        store_ps_256::<ADD_RESIDUAL>(o1.add(8), c11);
                        let o2 = o1.add(d_out);
                        store_ps_256::<ADD_RESIDUAL>(o2, c20);
                        store_ps_256::<ADD_RESIDUAL>(o2.add(8), c21);
                        let o3 = o2.add(d_out);
                        store_ps_256::<ADD_RESIDUAL>(o3, c30);
                        store_ps_256::<ADD_RESIDUAL>(o3.add(8), c31);
                        row += 4;
                    }
                    while row < n {
                        let (mut c0, mut c1) = (b0, b1);
                        let xp = inputs.as_ptr().add(row * d_in);
                        for i in 0..d_in {
                            let xv = _mm256_set1_ps(*xp.add(i));
                            let wp = panel_ptr.add(i * 64 + sub);
                            c0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp), c0);
                            c1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(wp.add(8)), c1);
                        }
                        let op = out.as_mut_ptr().add(row * d_out + col + sub);
                        store_ps_256::<ADD_RESIDUAL>(op, c0);
                        store_ps_256::<ADD_RESIDUAL>(op.add(8), c1);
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
                        for i in 0..d_in {
                            let w0 = _mm256_loadu_ps(panel_ptr.add(i * 64 + sub));
                            c0 = _mm256_fmadd_ps(_mm256_set1_ps(*x0p.add(i)), w0, c0);
                            c1 = _mm256_fmadd_ps(_mm256_set1_ps(*x1p.add(i)), w0, c1);
                            c2 = _mm256_fmadd_ps(_mm256_set1_ps(*x2p.add(i)), w0, c2);
                            c3 = _mm256_fmadd_ps(_mm256_set1_ps(*x3p.add(i)), w0, c3);
                        }
                        let o0 = out.as_mut_ptr().add(row * d_out + col + sub);
                        store_ps_256::<ADD_RESIDUAL>(o0, c0);
                        store_ps_256::<ADD_RESIDUAL>(o0.add(d_out), c1);
                        store_ps_256::<ADD_RESIDUAL>(o0.add(2 * d_out), c2);
                        store_ps_256::<ADD_RESIDUAL>(o0.add(3 * d_out), c3);
                        row += 4;
                    }
                    while row < n {
                        let mut c0 = b0;
                        let xp = inputs.as_ptr().add(row * d_in);
                        for i in 0..d_in {
                            c0 = _mm256_fmadd_ps(
                                _mm256_set1_ps(*xp.add(i)),
                                _mm256_loadu_ps(panel_ptr.add(i * 64 + sub)),
                                c0,
                            );
                        }
                        store_ps_256::<ADD_RESIDUAL>(
                            out.as_mut_ptr().add(row * d_out + col + sub),
                            c0,
                        );
                        row += 1;
                    }
                    sub += 8;
                }
                if sub < rem {
                    for row in 0..n {
                        let x_row = &inputs[row * d_in..(row + 1) * d_in];
                        let o_row = &mut out[row * d_out + col..row * d_out + col + rem];
                        if ADD_RESIDUAL {
                            let mut acc = [0.0f32; 64];
                            acc[sub..rem].copy_from_slice(&b[col + sub..col + rem]);
                            for (i, &xi) in x_row.iter().enumerate() {
                                let wp = &w_packed[panel_base + i * 64..];
                                for j in sub..rem {
                                    acc[j] = xi.mul_add(wp[j], acc[j]);
                                }
                            }
                            for j in sub..rem {
                                o_row[j] += acc[j];
                            }
                        } else {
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
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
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

    /// Vectorized Cody-Waite degree-5 `exp(z)` for `z <= 0` (exact `0.0` for `z < -88.0`,
    /// preserves `NaN`, max err < 5e-7).
    #[allow(clippy::excessive_precision)]
    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn exp_neg_ymm(z: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let floor = _mm256_set1_ps(-88.0);
        // `!(z < -88.0)`: all-1s for `z >= -88.0` and for `NaN`, all-0s for `z < -88.0`.
        let keep = _mm256_cmp_ps::<_CMP_NLT_UQ>(z, floor);
        let zc = _mm256_blendv_ps(floor, z, keep);
        let k = _mm256_round_ps::<0x08>(_mm256_mul_ps(
            zc,
            _mm256_set1_ps(core::f32::consts::LOG2_E),
        ));
        let r = _mm256_fmadd_ps(k, _mm256_set1_ps(-0.693145751953125), zc);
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
        _mm256_and_ps(_mm256_mul_ps(e, pow2), keep)
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn silu_ymm(x: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffffu32 as i32));
        let ax = _mm256_and_ps(x, abs_mask);
        let exp_neg_ax = unsafe { exp_neg_ymm(_mm256_sub_ps(_mm256_setzero_ps(), ax)) };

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
        while i < buf.len() {
            buf[i] = silu_f32(buf[i]);
            i += 1;
        }
    }

    /// 2x unrolled sum-of-squares breaking FMA latency chains (shared by all AVX2 RMSNorm
    /// entrypoints so `*_into` and `*_row_with_minmax` stay bit-for-bit identical).
    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sum_sq_ymm(xp: *const f32, d: usize) -> f32 {
        unsafe {
            let (mut sq0, mut sq1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut off = 0usize;
            while off + 16 <= d {
                let v0 = _mm256_loadu_ps(xp.add(off));
                let v1 = _mm256_loadu_ps(xp.add(off + 8));
                sq0 = _mm256_fmadd_ps(v0, v0, sq0);
                sq1 = _mm256_fmadd_ps(v1, v1, sq1);
                off += 16;
            }
            while off < d {
                let v = _mm256_loadu_ps(xp.add(off));
                sq0 = _mm256_fmadd_ps(v, v, sq0);
                off += 8;
            }
            hsum256(_mm256_add_ps(sq0, sq1))
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn swiglu_row_inline(gate_up: &[f32], out: &mut [f32]) {
        let d_ff = out.len();
        unsafe {
            let gp = gate_up.as_ptr();
            let up = gp.add(d_ff);
            let op = out.as_mut_ptr();
            let mut off = 0usize;
            while off + 16 <= d_ff {
                let g0 = silu_ymm(_mm256_loadu_ps(gp.add(off)));
                let g1 = silu_ymm(_mm256_loadu_ps(gp.add(off + 8)));
                _mm256_storeu_ps(op.add(off), _mm256_mul_ps(g0, _mm256_loadu_ps(up.add(off))));
                _mm256_storeu_ps(op.add(off + 8), _mm256_mul_ps(g1, _mm256_loadu_ps(up.add(off + 8))));
                off += 16;
            }
            while off < d_ff {
                let g = silu_ymm(_mm256_loadu_ps(gp.add(off)));
                _mm256_storeu_ps(op.add(off), _mm256_mul_ps(g, _mm256_loadu_ps(up.add(off))));
                off += 8;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn swiglu_into(gate_up: &[f32], out: &mut [f32]) {
        unsafe { swiglu_row_inline(gate_up, out) }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn swiglu_batch_into(n: usize, d_ff: usize, gate_up: &[f32], out: &mut [f32]) {
        for i in 0..n {
            unsafe {
                swiglu_row_inline(
                    &gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                    &mut out[i * d_ff..(i + 1) * d_ff],
                );
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn rms_norm_row_inline(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
        let d = x.len();
        unsafe {
            let xp = x.as_ptr();
            let inv_rms = _mm256_set1_ps(1.0 / (sum_sq_ymm(xp, d) / d as f32 + eps).sqrt());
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
    pub(crate) unsafe fn rms_norm_into(x: &[f32], gamma: &[f32], eps: f32, out: &mut [f32]) {
        unsafe { rms_norm_row_inline(x, gamma, eps, out) }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_batch_into(
        n: usize,
        d: usize,
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        for i in 0..n {
            unsafe {
                rms_norm_row_inline(
                    &x[i * d..(i + 1) * d],
                    gamma,
                    eps,
                    &mut out[i * d..(i + 1) * d],
                );
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn rms_norm_inplace_row_inline(buf: &mut [f32], gamma: &[f32], eps: f32) {
        let d = buf.len();
        unsafe {
            let bp = buf.as_mut_ptr();
            let inv_rms = _mm256_set1_ps(1.0 / (sum_sq_ymm(bp, d) / d as f32 + eps).sqrt());
            let gp = gamma.as_ptr();
            for off in (0..d).step_by(8) {
                let v = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(bp.add(off)), inv_rms),
                    _mm256_loadu_ps(gp.add(off)),
                );
                _mm256_storeu_ps(bp.add(off), v);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_inplace(buf: &mut [f32], gamma: &[f32], eps: f32) {
        unsafe { rms_norm_inplace_row_inline(buf, gamma, eps) }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_batch_inplace(
        n: usize,
        d: usize,
        buf: &mut [f32],
        gamma: &[f32],
        eps: f32,
    ) {
        for i in 0..n {
            unsafe {
                rms_norm_inplace_row_inline(&mut buf[i * d..(i + 1) * d], gamma, eps);
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn rms_norm_film_row_inline(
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
            let inv_rms = _mm256_set1_ps(1.0 / (sum_sq_ymm(xp, d) / d as f32 + eps).sqrt());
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

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_film_into(
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        unsafe { rms_norm_film_row_inline(x, gamma, film_g, film_b, eps, out) }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_film_batch_into(
        n: usize,
        d: usize,
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        for i in 0..n {
            unsafe {
                rms_norm_film_row_inline(
                    &x[i * d..(i + 1) * d],
                    gamma,
                    film_g,
                    film_b,
                    eps,
                    &mut out[i * d..(i + 1) * d],
                );
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_row_with_minmax_inline(
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> (f32, f32) {
        let d = x.len();
        if d == 0 {
            return (0.0, 0.0);
        }
        unsafe {
            let xp = x.as_ptr();
            let inv_rms = _mm256_set1_ps(1.0 / (sum_sq_ymm(xp, d) / d as f32 + eps).sqrt());
            let gp = gamma.as_ptr();
            let op = out.as_mut_ptr();
            let inf = _mm256_set1_ps(f32::INFINITY);
            let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
            let (mut vmin0, mut vmax0, mut nan0) = (inf, ninf, _mm256_setzero_ps());
            let (mut vmin1, mut vmax1, mut nan1) = (inf, ninf, _mm256_setzero_ps());
            let mut off = 0usize;
            while off + 16 <= d {
                let v0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(off)), inv_rms), _mm256_loadu_ps(gp.add(off)));
                let v1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(off + 8)), inv_rms), _mm256_loadu_ps(gp.add(off + 8)));
                _mm256_storeu_ps(op.add(off), v0);
                _mm256_storeu_ps(op.add(off + 8), v1);
                vmin0 = _mm256_min_ps(vmin0, v0);
                vmax0 = _mm256_max_ps(vmax0, v0);
                nan0 = _mm256_or_ps(nan0, _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0));
                vmin1 = _mm256_min_ps(vmin1, v1);
                vmax1 = _mm256_max_ps(vmax1, v1);
                nan1 = _mm256_or_ps(nan1, _mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1));
                off += 16;
            }
            while off < d {
                let v = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(off)), inv_rms), _mm256_loadu_ps(gp.add(off)));
                _mm256_storeu_ps(op.add(off), v);
                vmin0 = _mm256_min_ps(vmin0, v);
                vmax0 = _mm256_max_ps(vmax0, v);
                nan0 = _mm256_or_ps(nan0, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
                off += 8;
            }
            if _mm256_movemask_ps(_mm256_or_ps(nan0, nan1)) != 0 {
                return (f32::NAN, f32::NAN);
            }
            (hmin256(_mm256_min_ps(vmin0, vmin1)), hmax256(_mm256_max_ps(vmax0, vmax1)))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_row_with_minmax(
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> (f32, f32) {
        unsafe { rms_norm_row_with_minmax_inline(x, gamma, eps, out) }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_film_row_with_minmax_inline(
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> (f32, f32) {
        let d = x.len();
        if d == 0 {
            return (0.0, 0.0);
        }
        unsafe {
            let xp = x.as_ptr();
            let inv_rms = _mm256_set1_ps(1.0 / (sum_sq_ymm(xp, d) / d as f32 + eps).sqrt());
            let gp = gamma.as_ptr();
            let fgp = film_g.as_ptr();
            let fbp = film_b.as_ptr();
            let op = out.as_mut_ptr();
            let one = _mm256_set1_ps(1.0);
            let inf = _mm256_set1_ps(f32::INFINITY);
            let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
            let (mut vmin0, mut vmax0, mut nan0) = (inf, ninf, _mm256_setzero_ps());
            let (mut vmin1, mut vmax1, mut nan1) = (inf, ninf, _mm256_setzero_ps());
            let mut off = 0usize;
            while off + 16 <= d {
                let n0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(off)), inv_rms), _mm256_loadu_ps(gp.add(off)));
                let n1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xp.add(off + 8)), inv_rms), _mm256_loadu_ps(gp.add(off + 8)));
                let v0 = _mm256_fmadd_ps(_mm256_add_ps(one, _mm256_loadu_ps(fgp.add(off))), n0, _mm256_loadu_ps(fbp.add(off)));
                let v1 = _mm256_fmadd_ps(_mm256_add_ps(one, _mm256_loadu_ps(fgp.add(off + 8))), n1, _mm256_loadu_ps(fbp.add(off + 8)));
                _mm256_storeu_ps(op.add(off), v0);
                _mm256_storeu_ps(op.add(off + 8), v1);
                vmin0 = _mm256_min_ps(vmin0, v0);
                vmax0 = _mm256_max_ps(vmax0, v0);
                nan0 = _mm256_or_ps(nan0, _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0));
                vmin1 = _mm256_min_ps(vmin1, v1);
                vmax1 = _mm256_max_ps(vmax1, v1);
                nan1 = _mm256_or_ps(nan1, _mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1));
                off += 16;
            }
            while off < d {
                let norm = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(xp.add(off)), inv_rms),
                    _mm256_loadu_ps(gp.add(off)),
                );
                let scale = _mm256_add_ps(one, _mm256_loadu_ps(fgp.add(off)));
                let v = _mm256_fmadd_ps(scale, norm, _mm256_loadu_ps(fbp.add(off)));
                _mm256_storeu_ps(op.add(off), v);
                vmin0 = _mm256_min_ps(vmin0, v);
                vmax0 = _mm256_max_ps(vmax0, v);
                nan0 = _mm256_or_ps(nan0, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
                off += 8;
            }
            if _mm256_movemask_ps(_mm256_or_ps(nan0, nan1)) != 0 {
                return (f32::NAN, f32::NAN);
            }
            (hmin256(_mm256_min_ps(vmin0, vmin1)), hmax256(_mm256_max_ps(vmax0, vmax1)))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn rms_norm_film_row_with_minmax(
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> (f32, f32) {
        unsafe { rms_norm_film_row_with_minmax_inline(x, gamma, film_g, film_b, eps, out) }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn swiglu_row_with_minmax_inline(gate_up: &[f32], out: &mut [f32]) -> (f32, f32) {
        let d_ff = out.len();
        if d_ff == 0 {
            return (0.0, 0.0);
        }
        unsafe {
            let gp = gate_up.as_ptr();
            let up = gp.add(d_ff);
            let op = out.as_mut_ptr();
            let inf = _mm256_set1_ps(f32::INFINITY);
            let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
            let (mut vmin0, mut vmax0, mut nan0) = (inf, ninf, _mm256_setzero_ps());
            let (mut vmin1, mut vmax1, mut nan1) = (inf, ninf, _mm256_setzero_ps());
            let mut off = 0usize;
            while off + 16 <= d_ff {
                let g0 = silu_ymm(_mm256_loadu_ps(gp.add(off)));
                let g1 = silu_ymm(_mm256_loadu_ps(gp.add(off + 8)));
                let v0 = _mm256_mul_ps(g0, _mm256_loadu_ps(up.add(off)));
                let v1 = _mm256_mul_ps(g1, _mm256_loadu_ps(up.add(off + 8)));
                _mm256_storeu_ps(op.add(off), v0);
                _mm256_storeu_ps(op.add(off + 8), v1);
                vmin0 = _mm256_min_ps(vmin0, v0);
                vmax0 = _mm256_max_ps(vmax0, v0);
                nan0 = _mm256_or_ps(nan0, _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0));
                vmin1 = _mm256_min_ps(vmin1, v1);
                vmax1 = _mm256_max_ps(vmax1, v1);
                nan1 = _mm256_or_ps(nan1, _mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1));
                off += 16;
            }
            while off < d_ff {
                let v = _mm256_mul_ps(silu_ymm(_mm256_loadu_ps(gp.add(off))), _mm256_loadu_ps(up.add(off)));
                _mm256_storeu_ps(op.add(off), v);
                vmin0 = _mm256_min_ps(vmin0, v);
                vmax0 = _mm256_max_ps(vmax0, v);
                nan0 = _mm256_or_ps(nan0, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
                off += 8;
            }
            if _mm256_movemask_ps(_mm256_or_ps(nan0, nan1)) != 0 {
                return (f32::NAN, f32::NAN);
            }
            (hmin256(_mm256_min_ps(vmin0, vmin1)), hmax256(_mm256_max_ps(vmax0, vmax1)))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn layer_norm_batch_out(
        rows: usize,
        d: usize,
        x: &[f32],
        g: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        let inv_d = 1.0 / d as f32;
        let gp = g.as_ptr();
        let bp = b.as_ptr();
        unsafe {
            for row in 0..rows {
                let xp = x.as_ptr().add(row * d);
                let op = out.as_mut_ptr().add(row * d);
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
                for off in (0..d).step_by(8) {
                    let norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(off)), mv), inv_std);
                    let v = _mm256_fmadd_ps(
                        norm,
                        _mm256_loadu_ps(gp.add(off)),
                        _mm256_loadu_ps(bp.add(off)),
                    );
                    _mm256_storeu_ps(op.add(off), v);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn layer_norm_batch_out_with_minmax(
        rows: usize,
        d: usize,
        x: &[f32],
        g: &[f32],
        b: &[f32],
        out: &mut [f32],
        out_mins: &mut [f32],
        out_maxs: &mut [f32],
    ) {
        assert!(
            x.len() >= rows * d
                && out.len() >= rows * d
                && g.len() >= d
                && b.len() >= d
                && out_mins.len() >= rows
                && out_maxs.len() >= rows
        );
        let inv_d = 1.0 / d as f32;
        let gp = g.as_ptr();
        let bp = b.as_ptr();
        let mins_p = out_mins.as_mut_ptr();
        let maxs_p = out_maxs.as_mut_ptr();
        let inf = _mm256_set1_ps(f32::INFINITY);
        let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
        unsafe {
            for row in 0..rows {
                let xp = x.as_ptr().add(row * d);
                let op = out.as_mut_ptr().add(row * d);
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
                let (mut vmin0, mut vmax0, mut nan0) = (inf, ninf, _mm256_setzero_ps());
                let (mut vmin1, mut vmax1, mut nan1) = (inf, ninf, _mm256_setzero_ps());
                let mut off = 0usize;
                while off + 16 <= d {
                    let n0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(off)), mv), inv_std);
                    let n1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(off + 8)), mv), inv_std);
                    let v0 = _mm256_fmadd_ps(n0, _mm256_loadu_ps(gp.add(off)), _mm256_loadu_ps(bp.add(off)));
                    let v1 = _mm256_fmadd_ps(n1, _mm256_loadu_ps(gp.add(off + 8)), _mm256_loadu_ps(bp.add(off + 8)));
                    _mm256_storeu_ps(op.add(off), v0);
                    _mm256_storeu_ps(op.add(off + 8), v1);
                    vmin0 = _mm256_min_ps(vmin0, v0);
                    vmax0 = _mm256_max_ps(vmax0, v0);
                    nan0 = _mm256_or_ps(nan0, _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0));
                    vmin1 = _mm256_min_ps(vmin1, v1);
                    vmax1 = _mm256_max_ps(vmax1, v1);
                    nan1 = _mm256_or_ps(nan1, _mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1));
                    off += 16;
                }
                while off < d {
                    let norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(off)), mv), inv_std);
                    let v = _mm256_fmadd_ps(norm, _mm256_loadu_ps(gp.add(off)), _mm256_loadu_ps(bp.add(off)));
                    _mm256_storeu_ps(op.add(off), v);
                    vmin0 = _mm256_min_ps(vmin0, v);
                    vmax0 = _mm256_max_ps(vmax0, v);
                    nan0 = _mm256_or_ps(nan0, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
                    off += 8;
                }
                let (mn, mx) = if _mm256_movemask_ps(_mm256_or_ps(nan0, nan1)) != 0 {
                    (f32::NAN, f32::NAN)
                } else {
                    (hmin256(_mm256_min_ps(vmin0, vmin1)), hmax256(_mm256_max_ps(vmax0, vmax1)))
                };
                *mins_p.add(row) = mn;
                *maxs_p.add(row) = mx;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn swiglu_row_with_minmax(gate_up: &[f32], out: &mut [f32]) -> (f32, f32) {
        unsafe { swiglu_row_with_minmax_inline(gate_up, out) }
    }

    static AVX2_TAIL_MASK: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn pack_kt_vh(
        n_k: usize,
        hd: usize,
        k_base: *const f32,
        k_stride: usize,
        v_base: *const f32,
        v_stride: usize,
        n_pad: usize,
        kt: *mut f32,
        vh: *mut f32,
    ) {
        unsafe {
            if hd == 32 {
                for j in 0..n_k {
                    let vp = v_base.add(j * v_stride);
                    let dp = vh.add(j * 32);
                    _mm256_storeu_ps(dp, _mm256_loadu_ps(vp));
                    _mm256_storeu_ps(dp.add(8), _mm256_loadu_ps(vp.add(8)));
                    _mm256_storeu_ps(dp.add(16), _mm256_loadu_ps(vp.add(16)));
                    _mm256_storeu_ps(dp.add(24), _mm256_loadu_ps(vp.add(24)));
                }
            } else {
                for j in 0..n_k {
                    core::ptr::copy_nonoverlapping(v_base.add(j * v_stride), vh.add(j * hd), hd);
                }
            }

            let mut j = 0usize;
            while j + 8 <= n_k {
                let mut c = 0usize;
                while c + 8 <= hd {
                    let r0 = _mm256_loadu_ps(k_base.add(j * k_stride + c));
                    let r1 = _mm256_loadu_ps(k_base.add((j + 1) * k_stride + c));
                    let r2 = _mm256_loadu_ps(k_base.add((j + 2) * k_stride + c));
                    let r3 = _mm256_loadu_ps(k_base.add((j + 3) * k_stride + c));
                    let r4 = _mm256_loadu_ps(k_base.add((j + 4) * k_stride + c));
                    let r5 = _mm256_loadu_ps(k_base.add((j + 5) * k_stride + c));
                    let r6 = _mm256_loadu_ps(k_base.add((j + 6) * k_stride + c));
                    let r7 = _mm256_loadu_ps(k_base.add((j + 7) * k_stride + c));

                    let t0 = _mm256_unpacklo_ps(r0, r1);
                    let t1 = _mm256_unpackhi_ps(r0, r1);
                    let t2 = _mm256_unpacklo_ps(r2, r3);
                    let t3 = _mm256_unpackhi_ps(r2, r3);
                    let t4 = _mm256_unpacklo_ps(r4, r5);
                    let t5 = _mm256_unpackhi_ps(r4, r5);
                    let t6 = _mm256_unpacklo_ps(r6, r7);
                    let t7 = _mm256_unpackhi_ps(r6, r7);

                    let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                    let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
                    let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                    let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
                    let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
                    let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
                    let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
                    let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

                    _mm256_storeu_ps(kt.add(c * n_pad + j), _mm256_permute2f128_ps::<0x20>(s0, s4));
                    _mm256_storeu_ps(kt.add((c + 1) * n_pad + j), _mm256_permute2f128_ps::<0x20>(s1, s5));
                    _mm256_storeu_ps(kt.add((c + 2) * n_pad + j), _mm256_permute2f128_ps::<0x20>(s2, s6));
                    _mm256_storeu_ps(kt.add((c + 3) * n_pad + j), _mm256_permute2f128_ps::<0x20>(s3, s7));
                    _mm256_storeu_ps(kt.add((c + 4) * n_pad + j), _mm256_permute2f128_ps::<0x31>(s0, s4));
                    _mm256_storeu_ps(kt.add((c + 5) * n_pad + j), _mm256_permute2f128_ps::<0x31>(s1, s5));
                    _mm256_storeu_ps(kt.add((c + 6) * n_pad + j), _mm256_permute2f128_ps::<0x31>(s2, s6));
                    _mm256_storeu_ps(kt.add((c + 7) * n_pad + j), _mm256_permute2f128_ps::<0x31>(s3, s7));
                    c += 8;
                }
                while c < hd {
                    for jj in 0..8 {
                        *kt.add(c * n_pad + j + jj) = *k_base.add((j + jj) * k_stride + c);
                    }
                    c += 1;
                }
                j += 8;
            }
            while j < n_k {
                let kp = k_base.add(j * k_stride);
                for c in 0..hd {
                    *kt.add(c * n_pad + j) = *kp.add(c);
                }
                j += 1;
            }
            if n_pad > n_k {
                for c in 0..hd {
                    for jj in n_k..n_pad {
                        *kt.add(c * n_pad + jj) = 0.0;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn load_bias_8<const BIAS_MODE: u8>(
        pair_row: *const u32,
        jb: usize,
        valid: usize,
        lut1: *const f32,
        lut2: *const f32,
        max_code: usize,
        g1: f32,
        g2: f32,
    ) -> __m256 {
        if BIAS_MODE == BIAS_NONE {
            return _mm256_setzero_ps();
        }
        unsafe {
            let p = pair_row.add(jb);
            let mut tmp1 = [0.0f32; 8];
            if BIAS_MODE == BIAS_STATIC {
                if valid == 8 {
                    for k in 0..8 {
                        let code = (*p.add(k) as usize).min(max_code);
                        *tmp1.get_unchecked_mut(k) = *lut1.add(code);
                    }
                } else {
                    for k in 0..valid {
                        let code = (*p.add(k) as usize).min(max_code);
                        *tmp1.get_unchecked_mut(k) = *lut1.add(code);
                    }
                }
                _mm256_loadu_ps(tmp1.as_ptr())
            } else {
                let mut tmp2 = [0.0f32; 8];
                if valid == 8 {
                    for k in 0..8 {
                        let code = (*p.add(k) as usize).min(max_code);
                        *tmp1.get_unchecked_mut(k) = *lut1.add(code);
                        *tmp2.get_unchecked_mut(k) = *lut2.add(code);
                    }
                } else {
                    for k in 0..valid {
                        let code = (*p.add(k) as usize).min(max_code);
                        *tmp1.get_unchecked_mut(k) = *lut1.add(code);
                        *tmp2.get_unchecked_mut(k) = *lut2.add(code);
                    }
                }
                let b1 = _mm256_loadu_ps(tmp1.as_ptr());
                let b2 = _mm256_loadu_ps(tmp2.as_ptr());
                _mm256_fmadd_ps(_mm256_set1_ps(g1), b1, _mm256_mul_ps(_mm256_set1_ps(g2), b2))
            }
        }
    }

    /// 4-query tiled AVX2 attention core for one head (zero YMM spills).
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn attend_head_core<const BIAS_MODE: u8>(
        n_q: usize,
        n_k: usize,
        hd: usize,
        q_base: *const f32,
        q_stride: usize,
        out_base: *mut f32,
        out_stride: usize,
        kt_ptr: *const f32,
        vh_ptr: *const f32,
        mask_bias: *const f32,
        probs_ptr: *mut f32,
        pair_codes: *const u32,
        lut1: *const f32,
        lut2: *const f32,
        max_code: usize,
        g1: f32,
        g2: f32,
    ) {
        let n_pad = n_k.div_ceil(8) * 8;
        let v_scale = _mm256_set1_ps(1.0f32 / (hd as f32).sqrt());
        let v_neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);

        unsafe {
            let p0_ptr = probs_ptr;
            let p1_ptr = probs_ptr.add(n_pad);
            let p2_ptr = probs_ptr.add(2 * n_pad);
            let p3_ptr = probs_ptr.add(3 * n_pad);

            let mut i = 0usize;
            while i + 4 <= n_q {
                let q0 = q_base.add(i * q_stride);
                let q1 = q_base.add((i + 1) * q_stride);
                let q2 = q_base.add((i + 2) * q_stride);
                let q3 = q_base.add((i + 3) * q_stride);

                let mut vmax0 = v_neg_inf;
                let mut vmax1 = v_neg_inf;
                let mut vmax2 = v_neg_inf;
                let mut vmax3 = v_neg_inf;

                let mut jb = 0usize;
                while jb < n_pad {
                    let valid = (n_k - jb).min(8);
                    let mut s0a = _mm256_setzero_ps();
                    let mut s1a = _mm256_setzero_ps();
                    let mut s2a = _mm256_setzero_ps();
                    let mut s3a = _mm256_setzero_ps();
                    let mut s0b = _mm256_setzero_ps();
                    let mut s1b = _mm256_setzero_ps();
                    let mut s2b = _mm256_setzero_ps();
                    let mut s3b = _mm256_setzero_ps();

                    let mut c = 0usize;
                    while c + 2 <= hd {
                        let kv0 = _mm256_loadu_ps(kt_ptr.add(c * n_pad + jb));
                        let kv1 = _mm256_loadu_ps(kt_ptr.add((c + 1) * n_pad + jb));
                        s0a = _mm256_fmadd_ps(_mm256_set1_ps(*q0.add(c)), kv0, s0a);
                        s1a = _mm256_fmadd_ps(_mm256_set1_ps(*q1.add(c)), kv0, s1a);
                        s2a = _mm256_fmadd_ps(_mm256_set1_ps(*q2.add(c)), kv0, s2a);
                        s3a = _mm256_fmadd_ps(_mm256_set1_ps(*q3.add(c)), kv0, s3a);
                        s0b = _mm256_fmadd_ps(_mm256_set1_ps(*q0.add(c + 1)), kv1, s0b);
                        s1b = _mm256_fmadd_ps(_mm256_set1_ps(*q1.add(c + 1)), kv1, s1b);
                        s2b = _mm256_fmadd_ps(_mm256_set1_ps(*q2.add(c + 1)), kv1, s2b);
                        s3b = _mm256_fmadd_ps(_mm256_set1_ps(*q3.add(c + 1)), kv1, s3b);
                        c += 2;
                    }
                    if c < hd {
                        let kv = _mm256_loadu_ps(kt_ptr.add(c * n_pad + jb));
                        s0a = _mm256_fmadd_ps(_mm256_set1_ps(*q0.add(c)), kv, s0a);
                        s1a = _mm256_fmadd_ps(_mm256_set1_ps(*q1.add(c)), kv, s1a);
                        s2a = _mm256_fmadd_ps(_mm256_set1_ps(*q2.add(c)), kv, s2a);
                        s3a = _mm256_fmadd_ps(_mm256_set1_ps(*q3.add(c)), kv, s3a);
                    }
                    let mut s0 = _mm256_add_ps(s0a, s0b);
                    let mut s1 = _mm256_add_ps(s1a, s1b);
                    let mut s2 = _mm256_add_ps(s2a, s2b);
                    let mut s3 = _mm256_add_ps(s3a, s3b);

                    let mb = _mm256_loadu_ps(mask_bias.add(jb));
                    if BIAS_MODE == BIAS_NONE {
                        s0 = _mm256_fmadd_ps(s0, v_scale, mb);
                        s1 = _mm256_fmadd_ps(s1, v_scale, mb);
                        s2 = _mm256_fmadd_ps(s2, v_scale, mb);
                        s3 = _mm256_fmadd_ps(s3, v_scale, mb);
                    } else {
                        let b0 = load_bias_8::<BIAS_MODE>(pair_codes.add(i * n_k), jb, valid, lut1, lut2, max_code, g1, g2);
                        let b1 = load_bias_8::<BIAS_MODE>(pair_codes.add((i + 1) * n_k), jb, valid, lut1, lut2, max_code, g1, g2);
                        let b2 = load_bias_8::<BIAS_MODE>(pair_codes.add((i + 2) * n_k), jb, valid, lut1, lut2, max_code, g1, g2);
                        let b3 = load_bias_8::<BIAS_MODE>(pair_codes.add((i + 3) * n_k), jb, valid, lut1, lut2, max_code, g1, g2);
                        s0 = _mm256_add_ps(_mm256_fmadd_ps(s0, v_scale, b0), mb);
                        s1 = _mm256_add_ps(_mm256_fmadd_ps(s1, v_scale, b1), mb);
                        s2 = _mm256_add_ps(_mm256_fmadd_ps(s2, v_scale, b2), mb);
                        s3 = _mm256_add_ps(_mm256_fmadd_ps(s3, v_scale, b3), mb);
                    }

                    if valid < 8 {
                        let lane_mask = _mm256_castsi256_ps(_mm256_loadu_si256(
                            AVX2_TAIL_MASK.as_ptr().add(8 - valid).cast::<__m256i>(),
                        ));
                        s0 = _mm256_blendv_ps(v_neg_inf, s0, lane_mask);
                        s1 = _mm256_blendv_ps(v_neg_inf, s1, lane_mask);
                        s2 = _mm256_blendv_ps(v_neg_inf, s2, lane_mask);
                        s3 = _mm256_blendv_ps(v_neg_inf, s3, lane_mask);
                    }

                    _mm256_storeu_ps(p0_ptr.add(jb), s0);
                    _mm256_storeu_ps(p1_ptr.add(jb), s1);
                    _mm256_storeu_ps(p2_ptr.add(jb), s2);
                    _mm256_storeu_ps(p3_ptr.add(jb), s3);

                    vmax0 = _mm256_max_ps(vmax0, s0);
                    vmax1 = _mm256_max_ps(vmax1, s1);
                    vmax2 = _mm256_max_ps(vmax2, s2);
                    vmax3 = _mm256_max_ps(vmax3, s3);
                    jb += 8;
                }

                let vm0 = _mm256_set1_ps(hmax256(vmax0));
                let vm1 = _mm256_set1_ps(hmax256(vmax1));
                let vm2 = _mm256_set1_ps(hmax256(vmax2));
                let vm3 = _mm256_set1_ps(hmax256(vmax3));

                let mut vsum0 = _mm256_setzero_ps();
                let mut vsum1 = _mm256_setzero_ps();
                let mut vsum2 = _mm256_setzero_ps();
                let mut vsum3 = _mm256_setzero_ps();

                jb = 0;
                while jb < n_pad {
                    let valid = (n_k - jb).min(8);
                    let mut e0 = exp_neg_ymm(_mm256_sub_ps(_mm256_loadu_ps(p0_ptr.add(jb)), vm0));
                    let mut e1 = exp_neg_ymm(_mm256_sub_ps(_mm256_loadu_ps(p1_ptr.add(jb)), vm1));
                    let mut e2 = exp_neg_ymm(_mm256_sub_ps(_mm256_loadu_ps(p2_ptr.add(jb)), vm2));
                    let mut e3 = exp_neg_ymm(_mm256_sub_ps(_mm256_loadu_ps(p3_ptr.add(jb)), vm3));
                    if valid < 8 {
                        let lane_mask = _mm256_castsi256_ps(_mm256_loadu_si256(
                            AVX2_TAIL_MASK.as_ptr().add(8 - valid).cast::<__m256i>(),
                        ));
                        e0 = _mm256_and_ps(e0, lane_mask);
                        e1 = _mm256_and_ps(e1, lane_mask);
                        e2 = _mm256_and_ps(e2, lane_mask);
                        e3 = _mm256_and_ps(e3, lane_mask);
                    }
                    vsum0 = _mm256_add_ps(vsum0, e0);
                    vsum1 = _mm256_add_ps(vsum1, e1);
                    vsum2 = _mm256_add_ps(vsum2, e2);
                    vsum3 = _mm256_add_ps(vsum3, e3);
                    _mm256_storeu_ps(p0_ptr.add(jb), e0);
                    _mm256_storeu_ps(p1_ptr.add(jb), e1);
                    _mm256_storeu_ps(p2_ptr.add(jb), e2);
                    _mm256_storeu_ps(p3_ptr.add(jb), e3);
                    jb += 8;
                }

                let sum0 = hsum256(vsum0);
                let sum1 = hsum256(vsum1);
                let sum2 = hsum256(vsum2);
                let sum3 = hsum256(vsum3);
                let inv0 = 1.0 / if sum0 < 1e-20 { 1e-20 } else { sum0 };
                let inv1 = 1.0 / if sum1 < 1e-20 { 1e-20 } else { sum1 };
                let inv2 = 1.0 / if sum2 < 1e-20 { 1e-20 } else { sum2 };
                let inv3 = 1.0 / if sum3 < 1e-20 { 1e-20 } else { sum3 };

                // Normalize softmax weights before P*V to prevent large-V accumulation overflow.
                let vinv0 = _mm256_set1_ps(inv0);
                let vinv1 = _mm256_set1_ps(inv1);
                let vinv2 = _mm256_set1_ps(inv2);
                let vinv3 = _mm256_set1_ps(inv3);
                jb = 0;
                while jb < n_pad {
                    _mm256_storeu_ps(p0_ptr.add(jb), _mm256_mul_ps(_mm256_loadu_ps(p0_ptr.add(jb)), vinv0));
                    _mm256_storeu_ps(p1_ptr.add(jb), _mm256_mul_ps(_mm256_loadu_ps(p1_ptr.add(jb)), vinv1));
                    _mm256_storeu_ps(p2_ptr.add(jb), _mm256_mul_ps(_mm256_loadu_ps(p2_ptr.add(jb)), vinv2));
                    _mm256_storeu_ps(p3_ptr.add(jb), _mm256_mul_ps(_mm256_loadu_ps(p3_ptr.add(jb)), vinv3));
                    jb += 8;
                }

                let out0 = out_base.add(i * out_stride);
                let out1 = out_base.add((i + 1) * out_stride);
                let out2 = out_base.add((i + 2) * out_stride);
                let out3 = out_base.add((i + 3) * out_stride);

                // 4 queries × 16-col chunks (8 acc YMMs + 2 v YMMs + 4 w YMMs = 14 YMMs, 0 spills).
                let mut c = 0usize;
                while c + 16 <= hd {
                    let mut o0l = _mm256_setzero_ps();
                    let mut o0h = _mm256_setzero_ps();
                    let mut o1l = _mm256_setzero_ps();
                    let mut o1h = _mm256_setzero_ps();
                    let mut o2l = _mm256_setzero_ps();
                    let mut o2h = _mm256_setzero_ps();
                    let mut o3l = _mm256_setzero_ps();
                    let mut o3h = _mm256_setzero_ps();
                    for j in 0..n_k {
                        let vp = vh_ptr.add(j * hd + c);
                        let vl = _mm256_loadu_ps(vp);
                        let vh = _mm256_loadu_ps(vp.add(8));
                        let w0 = _mm256_set1_ps(*p0_ptr.add(j));
                        let w1 = _mm256_set1_ps(*p1_ptr.add(j));
                        let w2 = _mm256_set1_ps(*p2_ptr.add(j));
                        let w3 = _mm256_set1_ps(*p3_ptr.add(j));
                        o0l = _mm256_fmadd_ps(w0, vl, o0l);
                        o0h = _mm256_fmadd_ps(w0, vh, o0h);
                        o1l = _mm256_fmadd_ps(w1, vl, o1l);
                        o1h = _mm256_fmadd_ps(w1, vh, o1h);
                        o2l = _mm256_fmadd_ps(w2, vl, o2l);
                        o2h = _mm256_fmadd_ps(w2, vh, o2h);
                        o3l = _mm256_fmadd_ps(w3, vl, o3l);
                        o3h = _mm256_fmadd_ps(w3, vh, o3h);
                    }
                    _mm256_storeu_ps(out0.add(c), o0l);
                    _mm256_storeu_ps(out0.add(c + 8), o0h);
                    _mm256_storeu_ps(out1.add(c), o1l);
                    _mm256_storeu_ps(out1.add(c + 8), o1h);
                    _mm256_storeu_ps(out2.add(c), o2l);
                    _mm256_storeu_ps(out2.add(c + 8), o2h);
                    _mm256_storeu_ps(out3.add(c), o3l);
                    _mm256_storeu_ps(out3.add(c + 8), o3h);
                    c += 16;
                }
                while c + 8 <= hd {
                    let mut o0 = _mm256_setzero_ps();
                    let mut o1 = _mm256_setzero_ps();
                    let mut o2 = _mm256_setzero_ps();
                    let mut o3 = _mm256_setzero_ps();
                    for j in 0..n_k {
                        let v = _mm256_loadu_ps(vh_ptr.add(j * hd + c));
                        o0 = _mm256_fmadd_ps(_mm256_set1_ps(*p0_ptr.add(j)), v, o0);
                        o1 = _mm256_fmadd_ps(_mm256_set1_ps(*p1_ptr.add(j)), v, o1);
                        o2 = _mm256_fmadd_ps(_mm256_set1_ps(*p2_ptr.add(j)), v, o2);
                        o3 = _mm256_fmadd_ps(_mm256_set1_ps(*p3_ptr.add(j)), v, o3);
                    }
                    _mm256_storeu_ps(out0.add(c), o0);
                    _mm256_storeu_ps(out1.add(c), o1);
                    _mm256_storeu_ps(out2.add(c), o2);
                    _mm256_storeu_ps(out3.add(c), o3);
                    c += 8;
                }
                while c < hd {
                    let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for j in 0..n_k {
                        let v = *vh_ptr.add(j * hd + c);
                        o0 += *p0_ptr.add(j) * v;
                        o1 += *p1_ptr.add(j) * v;
                        o2 += *p2_ptr.add(j) * v;
                        o3 += *p3_ptr.add(j) * v;
                    }
                    *out0.add(c) = o0;
                    *out1.add(c) = o1;
                    *out2.add(c) = o2;
                    *out3.add(c) = o3;
                    c += 1;
                }
                i += 4;
            }

            // 1-query tail
            while i < n_q {
                let q0 = q_base.add(i * q_stride);
                let mut vmax0 = v_neg_inf;
                let mut jb = 0usize;
                while jb < n_pad {
                    let valid = (n_k - jb).min(8);
                    let mut s0a = _mm256_setzero_ps();
                    let mut s0b = _mm256_setzero_ps();
                    let mut c = 0usize;
                    while c + 2 <= hd {
                        let kv0 = _mm256_loadu_ps(kt_ptr.add(c * n_pad + jb));
                        let kv1 = _mm256_loadu_ps(kt_ptr.add((c + 1) * n_pad + jb));
                        s0a = _mm256_fmadd_ps(_mm256_set1_ps(*q0.add(c)), kv0, s0a);
                        s0b = _mm256_fmadd_ps(_mm256_set1_ps(*q0.add(c + 1)), kv1, s0b);
                        c += 2;
                    }
                    if c < hd {
                        let kv = _mm256_loadu_ps(kt_ptr.add(c * n_pad + jb));
                        s0a = _mm256_fmadd_ps(_mm256_set1_ps(*q0.add(c)), kv, s0a);
                    }
                    let mut s0 = _mm256_add_ps(s0a, s0b);
                    let mb = _mm256_loadu_ps(mask_bias.add(jb));
                    if BIAS_MODE == BIAS_NONE {
                        s0 = _mm256_fmadd_ps(s0, v_scale, mb);
                    } else {
                        let b0 = load_bias_8::<BIAS_MODE>(pair_codes.add(i * n_k), jb, valid, lut1, lut2, max_code, g1, g2);
                        s0 = _mm256_add_ps(_mm256_fmadd_ps(s0, v_scale, b0), mb);
                    }
                    if valid < 8 {
                        let lane_mask = _mm256_castsi256_ps(_mm256_loadu_si256(
                            AVX2_TAIL_MASK.as_ptr().add(8 - valid).cast::<__m256i>(),
                        ));
                        s0 = _mm256_blendv_ps(v_neg_inf, s0, lane_mask);
                    }
                    _mm256_storeu_ps(p0_ptr.add(jb), s0);
                    vmax0 = _mm256_max_ps(vmax0, s0);
                    jb += 8;
                }

                let vm0 = _mm256_set1_ps(hmax256(vmax0));
                let mut vsum0 = _mm256_setzero_ps();
                jb = 0;
                while jb < n_pad {
                    let valid = (n_k - jb).min(8);
                    let mut e0 = exp_neg_ymm(_mm256_sub_ps(_mm256_loadu_ps(p0_ptr.add(jb)), vm0));
                    if valid < 8 {
                        let lane_mask = _mm256_castsi256_ps(_mm256_loadu_si256(
                            AVX2_TAIL_MASK.as_ptr().add(8 - valid).cast::<__m256i>(),
                        ));
                        e0 = _mm256_and_ps(e0, lane_mask);
                    }
                    vsum0 = _mm256_add_ps(vsum0, e0);
                    _mm256_storeu_ps(p0_ptr.add(jb), e0);
                    jb += 8;
                }
                let sum0 = hsum256(vsum0);
                let inv0 = 1.0 / if sum0 < 1e-20 { 1e-20 } else { sum0 };
                let vinv0 = _mm256_set1_ps(inv0);
                jb = 0;
                while jb < n_pad {
                    _mm256_storeu_ps(p0_ptr.add(jb), _mm256_mul_ps(_mm256_loadu_ps(p0_ptr.add(jb)), vinv0));
                    jb += 8;
                }
                let out0 = out_base.add(i * out_stride);

                if hd == 32 {
                    let mut o0 = _mm256_setzero_ps();
                    let mut o1 = _mm256_setzero_ps();
                    let mut o2 = _mm256_setzero_ps();
                    let mut o3 = _mm256_setzero_ps();
                    for j in 0..n_k {
                        let vp = vh_ptr.add(j * 32);
                        let w0 = _mm256_set1_ps(*p0_ptr.add(j));
                        o0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp), o0);
                        o1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp.add(8)), o1);
                        o2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp.add(16)), o2);
                        o3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp.add(24)), o3);
                    }
                    _mm256_storeu_ps(out0, o0);
                    _mm256_storeu_ps(out0.add(8), o1);
                    _mm256_storeu_ps(out0.add(16), o2);
                    _mm256_storeu_ps(out0.add(24), o3);
                } else {
                    let mut c = 0usize;
                    while c + 8 <= hd {
                        let mut o0 = _mm256_setzero_ps();
                        for j in 0..n_k {
                            let w0 = _mm256_set1_ps(*p0_ptr.add(j));
                            o0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vh_ptr.add(j * hd + c)), o0);
                        }
                        _mm256_storeu_ps(out0.add(c), o0);
                        c += 8;
                    }
                    while c < hd {
                        let mut o0 = 0.0f32;
                        for j in 0..n_k {
                            o0 += *p0_ptr.add(j) * *vh_ptr.add(j * hd + c);
                        }
                        *out0.add(c) = o0;
                        c += 1;
                    }
                }
                i += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn self_attend_v4(
        n: usize,
        n_heads: usize,
        head_dim: usize,
        qkv: &[f32],
        pair_codes: &[u32],
        lut_layer1: &[f32],
        lut_layer2: Option<(&[f32], &[f32], &[f32])>,
        lut_entries: usize,
        mask_bias: &[f32],
        kt_buf: &mut [f32],
        vh_buf: &mut [f32],
        probs_buf: &mut [f32],
        attn_ctx: &mut [f32],
    ) {
        let d = n_heads * head_dim;
        let qkv_stride = 3 * d;
        let n_pad = n.div_ceil(8) * 8;
        let max_code = lut_entries - 1;
        unsafe {
            for head in 0..n_heads {
                let h_off = head * head_dim;
                pack_kt_vh(
                    n,
                    head_dim,
                    qkv.as_ptr().add(d + h_off),
                    qkv_stride,
                    qkv.as_ptr().add(2 * d + h_off),
                    qkv_stride,
                    n_pad,
                    kt_buf.as_mut_ptr(),
                    vh_buf.as_mut_ptr(),
                );
                let lut1 = lut_layer1.as_ptr().add(head * lut_entries);
                if let Some((l2, g1s, g2s)) = lut_layer2 {
                    attend_head_core::<BIAS_SMOLGEN>(
                        n,
                        n,
                        head_dim,
                        qkv.as_ptr().add(h_off),
                        qkv_stride,
                        attn_ctx.as_mut_ptr().add(h_off),
                        d,
                        kt_buf.as_ptr(),
                        vh_buf.as_ptr(),
                        mask_bias.as_ptr(),
                        probs_buf.as_mut_ptr(),
                        pair_codes.as_ptr(),
                        lut1,
                        l2.as_ptr().add(head * lut_entries),
                        max_code,
                        g1s[head],
                        g2s[head],
                    );
                } else {
                    attend_head_core::<BIAS_STATIC>(
                        n,
                        n,
                        head_dim,
                        qkv.as_ptr().add(h_off),
                        qkv_stride,
                        attn_ctx.as_mut_ptr().add(h_off),
                        d,
                        kt_buf.as_ptr(),
                        vh_buf.as_ptr(),
                        mask_bias.as_ptr(),
                        probs_buf.as_mut_ptr(),
                        pair_codes.as_ptr(),
                        lut1,
                        lut1,
                        max_code,
                        1.0,
                        0.0,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn attend_query0_head<const BIAS_MODE: u8>(
        n: usize,
        hd: usize,
        q0: *const f32,
        k_base: *const f32,
        v_base: *const f32,
        qkv_stride: usize,
        pair_row0: *const u32,
        lut1: *const f32,
        lut2: *const f32,
        max_code: usize,
        g1: f32,
        g2: f32,
        mask_bias: *const f32,
        probs_ptr: *mut f32,
        out0: *mut f32,
    ) {
        let n_pad = n.div_ceil(8) * 8;
        let v_scale = _mm256_set1_ps(1.0f32 / (hd as f32).sqrt());
        let v_neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);

        unsafe {
            let mut vmax0 = v_neg_inf;
            let mut jb = 0usize;
            while jb < n_pad {
                let valid = (n - jb).min(8);
                let mut tmp = [0.0f32; 8];
                if hd == 32 {
                    let q0v = _mm256_loadu_ps(q0);
                    let q1v = _mm256_loadu_ps(q0.add(8));
                    let q2v = _mm256_loadu_ps(q0.add(16));
                    let q3v = _mm256_loadu_ps(q0.add(24));
                    for jj in 0..valid {
                        let kj = k_base.add((jb + jj) * qkv_stride);
                        let p0 = _mm256_fmadd_ps(
                            q1v,
                            _mm256_loadu_ps(kj.add(8)),
                            _mm256_mul_ps(q0v, _mm256_loadu_ps(kj)),
                        );
                        let p1 = _mm256_fmadd_ps(
                            q3v,
                            _mm256_loadu_ps(kj.add(24)),
                            _mm256_mul_ps(q2v, _mm256_loadu_ps(kj.add(16))),
                        );
                        *tmp.get_unchecked_mut(jj) = hsum256(_mm256_add_ps(p0, p1));
                    }
                } else {
                    for jj in 0..valid {
                        let kj = k_base.add((jb + jj) * qkv_stride);
                        let mut acc = _mm256_setzero_ps();
                        let mut c = 0usize;
                        while c + 8 <= hd {
                            acc = _mm256_fmadd_ps(
                                _mm256_loadu_ps(q0.add(c)),
                                _mm256_loadu_ps(kj.add(c)),
                                acc,
                            );
                            c += 8;
                        }
                        let mut dot = hsum256(acc);
                        while c < hd {
                            dot += *q0.add(c) * *kj.add(c);
                            c += 1;
                        }
                        *tmp.get_unchecked_mut(jj) = dot;
                    }
                }
                let mut s0 = _mm256_loadu_ps(tmp.as_ptr());
                let b0 = load_bias_8::<BIAS_MODE>(
                    pair_row0, jb, valid, lut1, lut2, max_code, g1, g2,
                );
                let mb = _mm256_loadu_ps(mask_bias.add(jb));
                s0 = _mm256_add_ps(_mm256_fmadd_ps(s0, v_scale, b0), mb);
                if valid < 8 {
                    let lane_mask = _mm256_castsi256_ps(_mm256_loadu_si256(
                        AVX2_TAIL_MASK.as_ptr().add(8 - valid).cast::<__m256i>(),
                    ));
                    s0 = _mm256_blendv_ps(v_neg_inf, s0, lane_mask);
                }
                _mm256_storeu_ps(probs_ptr.add(jb), s0);
                vmax0 = _mm256_max_ps(vmax0, s0);
                jb += 8;
            }

            let vm0 = _mm256_set1_ps(hmax256(vmax0));
            let mut vsum0 = _mm256_setzero_ps();
            jb = 0;
            while jb < n_pad {
                let valid = (n - jb).min(8);
                let mut e0 = exp_neg_ymm(_mm256_sub_ps(_mm256_loadu_ps(probs_ptr.add(jb)), vm0));
                if valid < 8 {
                    let lane_mask = _mm256_castsi256_ps(_mm256_loadu_si256(
                        AVX2_TAIL_MASK.as_ptr().add(8 - valid).cast::<__m256i>(),
                    ));
                    e0 = _mm256_and_ps(e0, lane_mask);
                }
                vsum0 = _mm256_add_ps(vsum0, e0);
                _mm256_storeu_ps(probs_ptr.add(jb), e0);
                jb += 8;
            }
            let sum0 = hsum256(vsum0);
            let inv0 = 1.0 / if sum0 < 1e-20 { 1e-20 } else { sum0 };
            let vinv0 = _mm256_set1_ps(inv0);
            jb = 0;
            while jb < n_pad {
                _mm256_storeu_ps(
                    probs_ptr.add(jb),
                    _mm256_mul_ps(_mm256_loadu_ps(probs_ptr.add(jb)), vinv0),
                );
                jb += 8;
            }

            if hd == 32 {
                let mut o0 = _mm256_setzero_ps();
                let mut o1 = _mm256_setzero_ps();
                let mut o2 = _mm256_setzero_ps();
                let mut o3 = _mm256_setzero_ps();
                for j in 0..n {
                    let vp = v_base.add(j * qkv_stride);
                    let w0 = _mm256_set1_ps(*probs_ptr.add(j));
                    o0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp), o0);
                    o1 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp.add(8)), o1);
                    o2 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp.add(16)), o2);
                    o3 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(vp.add(24)), o3);
                }
                _mm256_storeu_ps(out0, o0);
                _mm256_storeu_ps(out0.add(8), o1);
                _mm256_storeu_ps(out0.add(16), o2);
                _mm256_storeu_ps(out0.add(24), o3);
            } else {
                let mut c = 0usize;
                while c + 8 <= hd {
                    let mut o0 = _mm256_setzero_ps();
                    for j in 0..n {
                        let w0 = _mm256_set1_ps(*probs_ptr.add(j));
                        o0 = _mm256_fmadd_ps(
                            w0,
                            _mm256_loadu_ps(v_base.add(j * qkv_stride + c)),
                            o0,
                        );
                    }
                    _mm256_storeu_ps(out0.add(c), o0);
                    c += 8;
                }
                while c < hd {
                    let mut o0 = 0.0f32;
                    for j in 0..n {
                        o0 += *probs_ptr.add(j) * *v_base.add(j * qkv_stride + c);
                    }
                    *out0.add(c) = o0;
                    c += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn self_attend_v4_query0(
        n: usize,
        n_heads: usize,
        head_dim: usize,
        qkv: &[f32],
        pair_codes_row0: &[u32],
        lut_layer1: &[f32],
        lut_layer2: Option<(&[f32], &[f32], &[f32])>,
        lut_entries: usize,
        mask_bias: &[f32],
        probs_buf: &mut [f32],
        attn_ctx_row0: &mut [f32],
    ) {
        let d = n_heads * head_dim;
        let qkv_stride = 3 * d;
        let max_code = lut_entries - 1;
        unsafe {
            for head in 0..n_heads {
                let h_off = head * head_dim;
                let lut1 = lut_layer1.as_ptr().add(head * lut_entries);
                if let Some((l2, g1s, g2s)) = lut_layer2 {
                    attend_query0_head::<BIAS_SMOLGEN>(
                        n,
                        head_dim,
                        qkv.as_ptr().add(h_off),
                        qkv.as_ptr().add(d + h_off),
                        qkv.as_ptr().add(2 * d + h_off),
                        qkv_stride,
                        pair_codes_row0.as_ptr(),
                        lut1,
                        l2.as_ptr().add(head * lut_entries),
                        max_code,
                        g1s[head],
                        g2s[head],
                        mask_bias.as_ptr(),
                        probs_buf.as_mut_ptr(),
                        attn_ctx_row0.as_mut_ptr().add(h_off),
                    );
                } else {
                    attend_query0_head::<BIAS_STATIC>(
                        n,
                        head_dim,
                        qkv.as_ptr().add(h_off),
                        qkv.as_ptr().add(d + h_off),
                        qkv.as_ptr().add(2 * d + h_off),
                        qkv_stride,
                        pair_codes_row0.as_ptr(),
                        lut1,
                        lut1,
                        max_code,
                        1.0,
                        0.0,
                        mask_bias.as_ptr(),
                        probs_buf.as_mut_ptr(),
                        attn_ctx_row0.as_mut_ptr().add(h_off),
                    );
                }
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn attend_shared_kv_batch(
        n_queries: usize,
        n_keys: usize,
        num_heads: usize,
        head_dim: usize,
        q_batch: &[f32],
        k: &[f32],
        v: &[f32],
        mask_bias: &[f32],
        kt_buf: &mut [f32],
        vh_buf: &mut [f32],
        probs_buf: &mut [f32],
        ctx_batch: &mut [f32],
    ) {
        let d_model = num_heads * head_dim;
        let n_pad = n_keys.div_ceil(8) * 8;
        unsafe {
            for head in 0..num_heads {
                let h_off = head * head_dim;
                pack_kt_vh(
                    n_keys,
                    head_dim,
                    k.as_ptr().add(h_off),
                    d_model,
                    v.as_ptr().add(h_off),
                    d_model,
                    n_pad,
                    kt_buf.as_mut_ptr(),
                    vh_buf.as_mut_ptr(),
                );
                attend_head_core::<BIAS_NONE>(
                    n_queries,
                    n_keys,
                    head_dim,
                    q_batch.as_ptr().add(h_off),
                    d_model,
                    ctx_batch.as_mut_ptr().add(h_off),
                    d_model,
                    kt_buf.as_ptr(),
                    vh_buf.as_ptr(),
                    mask_bias.as_ptr(),
                    probs_buf.as_mut_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    0,
                    1.0,
                    0.0,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn pack_kv_all_heads(
        n_keys: usize,
        num_heads: usize,
        head_dim: usize,
        k: &[f32],
        k_stride: usize,
        v: &[f32],
        v_stride: usize,
        kt_all: &mut [f32],
        vh_all: &mut [f32],
    ) {
        let n_pad = n_keys.div_ceil(8) * 8;
        let kt_head = head_dim * n_pad;
        let vh_head = n_keys * head_dim;
        unsafe {
            for head in 0..num_heads {
                let h_off = head * head_dim;
                pack_kt_vh(
                    n_keys,
                    head_dim,
                    k.as_ptr().add(h_off),
                    k_stride,
                    v.as_ptr().add(h_off),
                    v_stride,
                    n_pad,
                    kt_all.as_mut_ptr().add(head * kt_head),
                    vh_all.as_mut_ptr().add(head * vh_head),
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn attend_shared_kv_prepacked(
        n_queries: usize,
        n_keys: usize,
        num_heads: usize,
        head_dim: usize,
        q_batch: &[f32],
        kt_all: &[f32],
        vh_all: &[f32],
        mask_bias: &[f32],
        probs_buf: &mut [f32],
        ctx_batch: &mut [f32],
    ) {
        let d_model = num_heads * head_dim;
        let n_pad = n_keys.div_ceil(8) * 8;
        let kt_head = head_dim * n_pad;
        let vh_head = n_keys * head_dim;
        unsafe {
            for head in 0..num_heads {
                let h_off = head * head_dim;
                attend_head_core::<BIAS_NONE>(
                    n_queries,
                    n_keys,
                    head_dim,
                    q_batch.as_ptr().add(h_off),
                    d_model,
                    ctx_batch.as_mut_ptr().add(h_off),
                    d_model,
                    kt_all.as_ptr().add(head * kt_head),
                    vh_all.as_ptr().add(head * vh_head),
                    mask_bias.as_ptr(),
                    probs_buf.as_mut_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    0,
                    1.0,
                    0.0,
                );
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

    pub(crate) fn dot2_f32(x: &[f32], w0: &[f32], w1: &[f32]) -> (f32, f32) {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        for i in 0..x.len() {
            let xv = x[i];
            s0 += xv * w0[i];
            s1 += xv * w1[i];
        }
        (s0, s1)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dot2_batch_bias(
        n: usize,
        d: usize,
        x: &[f32],
        w0: &[f32],
        w1: &[f32],
        b0: f32,
        b1: f32,
        out0: &mut [f32],
        out1: &mut [f32],
    ) {
        let w0 = &w0[..d];
        let w1 = &w1[..d];
        for i in 0..n {
            let (d0, d1) = dot2_f32(&x[i * d..(i + 1) * d], w0, w1);
            out0[i] = d0 + b0;
            out1[i] = d1 + b1;
        }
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
    pub(crate) fn gemm_packed64_impl<const ADD_RESIDUAL: bool>(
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
                if ADD_RESIDUAL {
                    let mut acc = [0.0f32; 64];
                    let acc = &mut acc[..rem];
                    acc.copy_from_slice(&b[col..col + rem]);
                    for (i, &xi) in x_row.iter().enumerate() {
                        let wp = &w_packed[panel_base + i * 64..panel_base + i * 64 + rem];
                        for (a, &wij) in acc.iter_mut().zip(wp.iter()) {
                            *a += xi * wij;
                        }
                    }
                    for (o, &a) in o_row.iter_mut().zip(acc.iter()) {
                        *o += a;
                    }
                } else {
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

    pub(crate) fn swiglu_batch_into(n: usize, d_ff: usize, gate_up: &[f32], out: &mut [f32]) {
        for i in 0..n {
            swiglu_into(
                &gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                &mut out[i * d_ff..(i + 1) * d_ff],
            );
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

    pub(crate) fn rms_norm_batch_into(
        n: usize,
        d: usize,
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        for i in 0..n {
            rms_norm_into(
                &x[i * d..(i + 1) * d],
                gamma,
                eps,
                &mut out[i * d..(i + 1) * d],
            );
        }
    }

    pub(crate) fn rms_norm_inplace(buf: &mut [f32], gamma: &[f32], eps: f32) {
        let d = buf.len();
        let sum_sq: f32 = buf.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / d as f32 + eps).sqrt();
        for j in 0..d {
            buf[j] = buf[j] * inv_rms * gamma[j];
        }
    }

    pub(crate) fn rms_norm_batch_inplace(
        n: usize,
        d: usize,
        buf: &mut [f32],
        gamma: &[f32],
        eps: f32,
    ) {
        for i in 0..n {
            rms_norm_inplace(&mut buf[i * d..(i + 1) * d], gamma, eps);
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rms_norm_film_batch_into(
        n: usize,
        d: usize,
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) {
        for i in 0..n {
            rms_norm_film_into(
                &x[i * d..(i + 1) * d],
                gamma,
                film_g,
                film_b,
                eps,
                &mut out[i * d..(i + 1) * d],
            );
        }
    }

    pub(crate) fn rms_norm_row_with_minmax(
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> (f32, f32) {
        let d = x.len();
        if d == 0 {
            return (0.0, 0.0);
        }
        let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / d as f32 + eps).sqrt();
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut has_nan = false;
        for j in 0..d {
            let v = x[j] * inv_rms * gamma[j];
            out[j] = v;
            if v.is_nan() {
                has_nan = true;
            }
            if v < x_min {
                x_min = v;
            }
            if v > x_max {
                x_max = v;
            }
        }
        if has_nan {
            return (f32::NAN, f32::NAN);
        }
        (x_min, x_max)
    }

    pub(crate) fn rms_norm_film_row_with_minmax(
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        out: &mut [f32],
    ) -> (f32, f32) {
        let d = x.len();
        if d == 0 {
            return (0.0, 0.0);
        }
        let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / d as f32 + eps).sqrt();
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut has_nan = false;
        for j in 0..d {
            let norm = x[j] * inv_rms * gamma[j];
            let v = (1.0 + film_g[j]) * norm + film_b[j];
            out[j] = v;
            if v.is_nan() {
                has_nan = true;
            }
            if v < x_min {
                x_min = v;
            }
            if v > x_max {
                x_max = v;
            }
        }
        if has_nan {
            return (f32::NAN, f32::NAN);
        }
        (x_min, x_max)
    }

    pub(crate) fn layer_norm_batch_out(
        rows: usize,
        d: usize,
        x: &[f32],
        g: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        let df = d as f32;
        for row in 0..rows {
            let xr = &x[row * d..(row + 1) * d];
            let or = &mut out[row * d..(row + 1) * d];
            let mean = xr.iter().sum::<f32>() / df;
            let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / df;
            let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();
            for j in 0..d {
                or[j] = (xr[j] - mean) * inv_std * g[j] + b[j];
            }
        }
    }

    pub(crate) fn layer_norm_row_out_with_minmax(
        x: &[f32],
        g: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) -> (f32, f32) {
        let d = x.len();
        if d == 0 {
            return (0.0, 0.0);
        }
        let df = d as f32;
        let mean = x.iter().sum::<f32>() / df;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / df;
        let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut has_nan = false;
        for j in 0..d {
            let v = (x[j] - mean) * inv_std * g[j] + b[j];
            out[j] = v;
            if v.is_nan() {
                has_nan = true;
            }
            if v < x_min {
                x_min = v;
            }
            if v > x_max {
                x_max = v;
            }
        }
        if has_nan {
            return (f32::NAN, f32::NAN);
        }
        (x_min, x_max)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn layer_norm_batch_out_with_minmax(
        rows: usize,
        d: usize,
        x: &[f32],
        g: &[f32],
        b: &[f32],
        out: &mut [f32],
        out_mins: &mut [f32],
        out_maxs: &mut [f32],
    ) {
        for row in 0..rows {
            let (mn, mx) = layer_norm_row_out_with_minmax(
                &x[row * d..(row + 1) * d],
                g,
                b,
                &mut out[row * d..(row + 1) * d],
            );
            out_mins[row] = mn;
            out_maxs[row] = mx;
        }
    }

    pub(crate) fn swiglu_row_with_minmax(gate_up: &[f32], out: &mut [f32]) -> (f32, f32) {
        let d_ff = out.len();
        if d_ff == 0 {
            return (0.0, 0.0);
        }
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut has_nan = false;
        for j in 0..d_ff {
            let v = silu_f32(gate_up[j]) * gate_up[d_ff + j];
            out[j] = v;
            if v.is_nan() {
                has_nan = true;
            }
            if v < x_min {
                x_min = v;
            }
            if v > x_max {
                x_max = v;
            }
        }
        if has_nan {
            return (f32::NAN, f32::NAN);
        }
        (x_min, x_max)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn self_attend_v4(
        n: usize,
        n_heads: usize,
        head_dim: usize,
        qkv: &[f32],
        pair_codes: &[u32],
        lut_layer1: &[f32],
        lut_layer2: Option<(&[f32], &[f32], &[f32])>,
        lut_entries: usize,
        mask_bias: &[f32],
        probs_buf: &mut [f32],
        attn_ctx: &mut [f32],
    ) {
        let d = n_heads * head_dim;
        let qkv_stride = 3 * d;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let scores = &mut probs_buf[..n];

        for head in 0..n_heads {
            let h_off = head * head_dim;
            let lut_lh = &lut_layer1[head * lut_entries..(head + 1) * lut_entries];
            let smol = lut_layer2.map(|(l2, g1s, g2s)| {
                (
                    &l2[head * lut_entries..(head + 1) * lut_entries],
                    g1s[head],
                    g2s[head],
                )
            });

            for i in 0..n {
                let qi = &qkv[i * qkv_stride + h_off..i * qkv_stride + h_off + head_dim];
                let pair_row = &pair_codes[i * n..(i + 1) * n];

                let mut max_s = f32::NEG_INFINITY;
                if let Some((lut2_lh, g1, g2)) = smol {
                    for j in 0..n {
                        let k_off = j * qkv_stride + d + h_off;
                        let kj = &qkv[k_off..k_off + head_dim];
                        let code = (pair_row[j] as usize).min(lut_entries - 1);
                        let bias = g1 * lut_lh[code] + g2 * lut2_lh[code];
                        let s = dot_f32(qi, kj) * scale + bias + mask_bias[j];
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                } else {
                    for j in 0..n {
                        let k_off = j * qkv_stride + d + h_off;
                        let kj = &qkv[k_off..k_off + head_dim];
                        let code = (pair_row[j] as usize).min(lut_entries - 1);
                        let s = dot_f32(qi, kj) * scale + lut_lh[code] + mask_bias[j];
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                }

                let mut sum_exp = 0.0f32;
                for s in scores.iter_mut() {
                    let w = (*s - max_s).exp();
                    *s = w;
                    sum_exp += w;
                }
                let inv_sum = 1.0 / if sum_exp < 1e-20 { 1e-20 } else { sum_exp };

                let ctx_ih = &mut attn_ctx[i * d + h_off..i * d + h_off + head_dim];
                ctx_ih.fill(0.0);
                for (j, &w_raw) in scores.iter().enumerate() {
                    let w = w_raw * inv_sum;
                    let v_off = j * qkv_stride + 2 * d + h_off;
                    let vj = &qkv[v_off..v_off + head_dim];
                    axpy_f32(w, vj, ctx_ih);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn self_attend_v4_query0(
        n: usize,
        n_heads: usize,
        head_dim: usize,
        qkv: &[f32],
        pair_codes_row0: &[u32],
        lut_layer1: &[f32],
        lut_layer2: Option<(&[f32], &[f32], &[f32])>,
        lut_entries: usize,
        mask_bias: &[f32],
        probs_buf: &mut [f32],
        attn_ctx_row0: &mut [f32],
    ) {
        let d = n_heads * head_dim;
        let qkv_stride = 3 * d;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let scores = &mut probs_buf[..n];

        for head in 0..n_heads {
            let h_off = head * head_dim;
            let lut_lh = &lut_layer1[head * lut_entries..(head + 1) * lut_entries];
            let smol = lut_layer2.map(|(l2, g1s, g2s)| {
                (
                    &l2[head * lut_entries..(head + 1) * lut_entries],
                    g1s[head],
                    g2s[head],
                )
            });

            let q0 = &qkv[h_off..h_off + head_dim];
            let mut max_s = f32::NEG_INFINITY;
            if let Some((lut2_lh, g1, g2)) = smol {
                for j in 0..n {
                    let k_off = j * qkv_stride + d + h_off;
                    let kj = &qkv[k_off..k_off + head_dim];
                    let code = (pair_codes_row0[j] as usize).min(lut_entries - 1);
                    let bias = g1 * lut_lh[code] + g2 * lut2_lh[code];
                    let s = dot_f32(q0, kj) * scale + bias + mask_bias[j];
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
            } else {
                for j in 0..n {
                    let k_off = j * qkv_stride + d + h_off;
                    let kj = &qkv[k_off..k_off + head_dim];
                    let code = (pair_codes_row0[j] as usize).min(lut_entries - 1);
                    let s = dot_f32(q0, kj) * scale + lut_lh[code] + mask_bias[j];
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
            }

            let mut sum_exp = 0.0f32;
            for s in scores.iter_mut() {
                let diff = *s - max_s;
                let w = if diff < -88.0 { 0.0 } else { diff.exp() };
                *s = w;
                sum_exp += w;
            }
            let inv_sum = 1.0 / if sum_exp < 1e-20 { 1e-20 } else { sum_exp };

            let ctx_0h = &mut attn_ctx_row0[h_off..h_off + head_dim];
            ctx_0h.fill(0.0);
            for (j, &w_raw) in scores.iter().enumerate() {
                let w = w_raw * inv_sum;
                let v_off = j * qkv_stride + 2 * d + h_off;
                let vj = &qkv[v_off..v_off + head_dim];
                axpy_f32(w, vj, ctx_0h);
            }
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_shared_kv_batch(
        n_queries: usize,
        n_keys: usize,
        num_heads: usize,
        head_dim: usize,
        q_batch: &[f32],
        k: &[f32],
        v: &[f32],
        mask_bias: &[f32],
        probs_buf: &mut [f32],
        ctx_batch: &mut [f32],
    ) {
        let d_model = num_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let scores = &mut probs_buf[..n_keys];

        for head in 0..num_heads {
            let h_off = head * head_dim;
            for q_idx in 0..n_queries {
                let qh = &q_batch[q_idx * d_model + h_off..q_idx * d_model + h_off + head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..n_keys {
                    let kh = &k[j * d_model + h_off..j * d_model + h_off + head_dim];
                    let s = dot_f32(qh, kh) * scale + mask_bias[j];
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in scores.iter_mut() {
                    let w = (*s - max_s).exp();
                    *s = w;
                    sum_exp += w;
                }
                let inv_sum = 1.0 / if sum_exp < 1e-20 { 1e-20 } else { sum_exp };
                let ch = &mut ctx_batch[q_idx * d_model + h_off..q_idx * d_model + h_off + head_dim];
                ch.fill(0.0);
                for (j, &w_raw) in scores.iter().enumerate() {
                    let w = w_raw * inv_sum;
                    let vh = &v[j * d_model + h_off..j * d_model + h_off + head_dim];
                    axpy_f32(w, vh, ch);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_kv_all_heads(
        n_keys: usize,
        num_heads: usize,
        head_dim: usize,
        k: &[f32],
        k_stride: usize,
        v: &[f32],
        v_stride: usize,
        kt_all: &mut [f32],
        vh_all: &mut [f32],
    ) {
        let head_elems = n_keys * head_dim;
        for head in 0..num_heads {
            let h_off = head * head_dim;
            let kh_dst = &mut kt_all[head * head_elems..(head + 1) * head_elems];
            let vh_dst = &mut vh_all[head * head_elems..(head + 1) * head_elems];
            for j in 0..n_keys {
                let k_off = j * k_stride + h_off;
                let v_off = j * v_stride + h_off;
                kh_dst[j * head_dim..(j + 1) * head_dim]
                    .copy_from_slice(&k[k_off..k_off + head_dim]);
                vh_dst[j * head_dim..(j + 1) * head_dim]
                    .copy_from_slice(&v[v_off..v_off + head_dim]);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_shared_kv_prepacked(
        n_queries: usize,
        n_keys: usize,
        num_heads: usize,
        head_dim: usize,
        q_batch: &[f32],
        kt_all: &[f32],
        vh_all: &[f32],
        mask_bias: &[f32],
        probs_buf: &mut [f32],
        ctx_batch: &mut [f32],
    ) {
        let d_model = num_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let scores = &mut probs_buf[..n_keys];
        let head_elems = n_keys * head_dim;

        for head in 0..num_heads {
            let h_off = head * head_dim;
            let kh_all = &kt_all[head * head_elems..(head + 1) * head_elems];
            let vh_head = &vh_all[head * head_elems..(head + 1) * head_elems];
            for q_idx in 0..n_queries {
                let qh = &q_batch[q_idx * d_model + h_off..q_idx * d_model + h_off + head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..n_keys {
                    let kh = &kh_all[j * head_dim..(j + 1) * head_dim];
                    let s = dot_f32(qh, kh) * scale + mask_bias[j];
                    scores[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in scores.iter_mut() {
                    let w = (*s - max_s).exp();
                    *s = w;
                    sum_exp += w;
                }
                let inv_sum = 1.0 / if sum_exp < 1e-20 { 1e-20 } else { sum_exp };
                let ch = &mut ctx_batch[q_idx * d_model + h_off..q_idx * d_model + h_off + head_dim];
                ch.fill(0.0);
                for (j, &w_raw) in scores.iter().enumerate() {
                    let w = w_raw * inv_sum;
                    let vh = &vh_head[j * head_dim..(j + 1) * head_dim];
                    axpy_f32(w, vh, ch);
                }
            }
        }
    }
}

// ===========================================================================
// Wave 44B: ReLU², Hyperspherical L2-Norm / LERP, Low-Rank Modulation,
// and Stockfish-NNUE NNZ Activation-Sparse W8/W4 VNNI Kernels
// ===========================================================================

/// Exact in-place `ReLU²(x) = max(x, 0)^2` on arbitrary-length slices.
/// 0-ULP bit-exact across `Avx512 == Avx2 == Scalar` (including `-0.0` and `NaN`).
#[inline]
pub(crate) fn relu_sq_inplace(tier: SimdTier, buf: &mut [f32]) {
    if buf.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { wave44b_fp32::relu_sq_avx512(buf) },
        SimdTier::Avx2 => unsafe { wave44b_fp32::relu_sq_avx2(buf) },
        SimdTier::Scalar => wave44b_fp32::relu_sq_scalar(buf),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        wave44b_fp32::relu_sq_scalar(buf);
    }
}

#[cold]
#[inline(never)]
fn l2_norm_row_scaled_cold(row: &mut [f32], eps: f32) {
    let mut m = 0.0f32;
    for &v in row.iter() {
        if v.is_nan() {
            row.fill(f32::NAN);
            return;
        }
        let a = v.abs();
        if a > m {
            m = a;
        }
    }
    if !m.is_finite() || m == 0.0 {
        // Non-finite inputs (Inf) or all-zero fall back to standard NaN/zero semantics.
        let inv = if m == 0.0 { 1.0f32 / eps.sqrt() } else { 0.0 };
        for v in row.iter_mut() {
            *v *= inv;
        }
        return;
    }
    let mut scaled_sq = (eps / m) / m;
    for &v in row.iter() {
        let s = v / m;
        scaled_sq = s.mul_add(s, scaled_sq);
    }
    let scaled_norm = scaled_sq.sqrt();
    for v in row.iter_mut() {
        *v = (*v / m) / scaled_norm;
    }
}

#[cold]
#[inline(never)]
fn l2_shift_row_scaled_cold(src: &[f32], c_shift: f32, eps: f32, dst: &mut [f32]) -> f32 {
    if c_shift.is_nan() || src.iter().any(|v| v.is_nan()) {
        dst.fill(f32::NAN);
        return f32::NAN;
    }
    let mut m = c_shift.abs();
    for &v in src.iter() {
        let a = v.abs();
        if a > m {
            m = a;
        }
    }
    if !m.is_finite() || m == 0.0 {
        let inv = if m == 0.0 { 1.0f32 / eps.sqrt() } else { 0.0 };
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = v * inv;
        }
        return c_shift * inv;
    }
    let cs = c_shift / m;
    let mut scaled_sq = cs.mul_add(cs, (eps / m) / m);
    for &v in src.iter() {
        let s = v / m;
        scaled_sq = s.mul_add(s, scaled_sq);
    }
    let scaled_norm = scaled_sq.sqrt();
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = (v / m) / scaled_norm;
    }
    cs / scaled_norm
}

/// In-place L2 normalization onto unit hypersphere: `row /= sqrt(||row||_2^2 + eps)`.
/// Falls back to max-abs-scaled normalization on `x^2` overflow (e.g. `1e20` vectors).
#[inline]
pub(crate) fn l2_norm_row_inplace(tier: SimdTier, row: &mut [f32], eps: f32) {
    if row.is_empty() {
        return;
    }
    let denom_sq = dot_f32(tier, row, row) + eps;
    if !denom_sq.is_finite() {
        l2_norm_row_scaled_cold(row, eps);
        return;
    }
    let inv = 1.0f32 / denom_sq.sqrt();
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { wave44b_fp32::scale_inplace_avx512(row, inv) },
        SimdTier::Avx2 => unsafe { wave44b_fp32::scale_inplace_avx2(row, inv) },
        SimdTier::Scalar => wave44b_fp32::scale_inplace_scalar(row, inv),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        wave44b_fp32::scale_inplace_scalar(row, inv);
    }
}

/// Hyperspherical input shift + L2 normalization:
/// `denom = sqrt(||src||_2^2 + c_shift^2 + eps)`, `dst = src / denom`, returns `c_shift / denom`.
/// Falls back to max-abs-scaled normalization on `x^2` overflow.
#[inline]
pub(crate) fn l2_shift_row_into(
    tier: SimdTier,
    src: &[f32],
    c_shift: f32,
    eps: f32,
    dst: &mut [f32],
) -> f32 {
    debug_assert_eq!(src.len(), dst.len());
    let denom_sq = dot_f32(tier, src, src) + c_shift * c_shift + eps;
    if !denom_sq.is_finite() {
        return l2_shift_row_scaled_cold(src, c_shift, eps, dst);
    }
    let inv = 1.0f32 / denom_sq.sqrt();
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { wave44b_fp32::scale_into_avx512(src, inv, dst) },
        SimdTier::Avx2 => unsafe { wave44b_fp32::scale_into_avx2(src, inv, dst) },
        SimdTier::Scalar => wave44b_fp32::scale_into_scalar(src, inv, dst),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        wave44b_fp32::scale_into_scalar(src, inv, dst);
    }
    c_shift * inv
}

/// Fused SimBaV2 LERP residual + unit hypersphere projection:
/// `x = normalize((1 - alpha) * x + alpha * h)`.
#[inline]
pub(crate) fn lerp_l2_norm_inplace(
    tier: SimdTier,
    x: &mut [f32],
    h: &[f32],
    alpha: f32,
    eps: f32,
) {
    debug_assert_eq!(x.len(), h.len());
    if x.is_empty() {
        return;
    }
    let one_m_a = 1.0f32 - alpha;
    #[cfg(target_arch = "x86_64")]
    let sum_sq = match tier {
        SimdTier::Avx512 => unsafe { wave44b_fp32::lerp_sum_sq_avx512(x, h, one_m_a, alpha) },
        SimdTier::Avx2 => unsafe { wave44b_fp32::lerp_sum_sq_avx2(x, h, one_m_a, alpha) },
        SimdTier::Scalar => wave44b_fp32::lerp_sum_sq_scalar(x, h, one_m_a, alpha),
    };
    #[cfg(not(target_arch = "x86_64"))]
    let sum_sq = wave44b_fp32::lerp_sum_sq_scalar(x, h, one_m_a, alpha);

    let denom_sq = sum_sq + eps;
    if !denom_sq.is_finite() {
        l2_norm_row_scaled_cold(x, eps);
        return;
    }
    let inv = 1.0f32 / denom_sq.sqrt();
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { wave44b_fp32::scale_inplace_avx512(x, inv) },
        SimdTier::Avx2 => unsafe { wave44b_fp32::scale_inplace_avx2(x, inv) },
        SimdTier::Scalar => wave44b_fp32::scale_inplace_scalar(x, inv),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        wave44b_fp32::scale_inplace_scalar(x, inv);
    }
}

/// Vector AXPY: `dst[i] += scale * src[i]` on arbitrary-length slices.
#[inline]
pub(crate) fn axpy_f32_slice(tier: SimdTier, scale: f32, src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { wave44b_fp32::axpy_avx512(scale, src, dst) },
        SimdTier::Avx2 => unsafe { wave44b_fp32::axpy_avx2(scale, src, dst) },
        SimdTier::Scalar => wave44b_fp32::axpy_scalar(scale, src, dst),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        wave44b_fp32::axpy_scalar(scale, src, dst);
    }
}

/// Adds `U (gate ⊙ (V x))` into `out[..out_dim]` with zero heap allocations.
/// `v` is `[rank, in_dim]`, `u_t` is `[rank, out_dim]` (transposed `U`), `gate` is `[rank]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn low_rank_modulate_row(
    tier: SimdTier,
    x: &[f32],
    v: &[f32],
    u_t: &[f32],
    gate: &[f32],
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(v.len(), rank * in_dim);
    debug_assert_eq!(u_t.len(), rank * out_dim);
    debug_assert_eq!(gate.len(), rank);
    debug_assert_eq!(out.len(), out_dim);

    let mut k = 0usize;
    while k + 8 <= rank {
        let (d0, d1, d2, d3) = dot4_f32(
            tier,
            x,
            &v[k * in_dim..(k + 1) * in_dim],
            &v[(k + 1) * in_dim..(k + 2) * in_dim],
            &v[(k + 2) * in_dim..(k + 3) * in_dim],
            &v[(k + 3) * in_dim..(k + 4) * in_dim],
        );
        let (d4, d5, d6, d7) = dot4_f32(
            tier,
            x,
            &v[(k + 4) * in_dim..(k + 5) * in_dim],
            &v[(k + 5) * in_dim..(k + 6) * in_dim],
            &v[(k + 6) * in_dim..(k + 7) * in_dim],
            &v[(k + 7) * in_dim..(k + 8) * in_dim],
        );
        let s = [
            gate[k] * d0,
            gate[k + 1] * d1,
            gate[k + 2] * d2,
            gate[k + 3] * d3,
            gate[k + 4] * d4,
            gate[k + 5] * d5,
            gate[k + 6] * d6,
            gate[k + 7] * d7,
        ];
        let u_slice = &u_t[k * out_dim..(k + 8) * out_dim];
        #[cfg(target_arch = "x86_64")]
        match tier {
            SimdTier::Avx512 => unsafe { wave44b_fp32::axpy8_avx512(&s, u_slice, out_dim, out) },
            SimdTier::Avx2 => unsafe { wave44b_fp32::axpy8_avx2(&s, u_slice, out_dim, out) },
            SimdTier::Scalar => wave44b_fp32::axpy8_scalar(&s, u_slice, out_dim, out),
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            wave44b_fp32::axpy8_scalar(&s, u_slice, out_dim, out);
        }
        k += 8;
    }
    while k + 4 <= rank {
        let (d0, d1, d2, d3) = dot4_f32(
            tier,
            x,
            &v[k * in_dim..(k + 1) * in_dim],
            &v[(k + 1) * in_dim..(k + 2) * in_dim],
            &v[(k + 2) * in_dim..(k + 3) * in_dim],
            &v[(k + 3) * in_dim..(k + 4) * in_dim],
        );
        let s0 = gate[k] * d0;
        let s1 = gate[k + 1] * d1;
        let s2 = gate[k + 2] * d2;
        let s3 = gate[k + 3] * d3;
        let u0 = &u_t[k * out_dim..(k + 1) * out_dim];
        let u1 = &u_t[(k + 1) * out_dim..(k + 2) * out_dim];
        let u2 = &u_t[(k + 2) * out_dim..(k + 3) * out_dim];
        let u3 = &u_t[(k + 3) * out_dim..(k + 4) * out_dim];
        #[cfg(target_arch = "x86_64")]
        match tier {
            SimdTier::Avx512 => unsafe {
                wave44b_fp32::axpy4_avx512(s0, u0, s1, u1, s2, u2, s3, u3, out)
            },
            SimdTier::Avx2 => unsafe {
                wave44b_fp32::axpy4_avx2(s0, u0, s1, u1, s2, u2, s3, u3, out)
            },
            SimdTier::Scalar => wave44b_fp32::axpy4_scalar(s0, u0, s1, u1, s2, u2, s3, u3, out),
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            wave44b_fp32::axpy4_scalar(s0, u0, s1, u1, s2, u2, s3, u3, out);
        }
        k += 4;
    }
    while k < rank {
        let sk = gate[k] * dot_f32(tier, x, &v[k * in_dim..(k + 1) * in_dim]);
        axpy_f32_slice(tier, sk, &u_t[k * out_dim..(k + 1) * out_dim], out);
        k += 1;
    }
}

#[inline]
fn dot4_f32(
    tier: SimdTier,
    x: &[f32],
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
) -> (f32, f32, f32, f32) {
    #[cfg(target_arch = "x86_64")]
    match tier {
        SimdTier::Avx512 => unsafe { wave44b_fp32::dot4_avx512(x, w0, w1, w2, w3) },
        SimdTier::Avx2 => unsafe { wave44b_fp32::dot4_avx2(x, w0, w1, w2, w3) },
        SimdTier::Scalar => wave44b_fp32::dot4_scalar(x, w0, w1, w2, w3),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        wave44b_fp32::dot4_scalar(x, w0, w1, w2, w3)
    }
}

mod wave44b_fp32 {
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    #[inline]
    pub(super) fn relu_sq_scalar(buf: &mut [f32]) {
        for v in buf.iter_mut() {
            let r = if *v > 0.0 { *v } else { 0.0 };
            *v = r * r;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn relu_sq_avx512(buf: &mut [f32]) {
        let n = buf.len();
        let p = buf.as_mut_ptr();
        let zero = _mm512_setzero_ps();
        let mut i = 0usize;
        unsafe {
            while i + 64 <= n {
                let r0 = _mm512_max_ps(_mm512_loadu_ps(p.add(i)), zero);
                let r1 = _mm512_max_ps(_mm512_loadu_ps(p.add(i + 16)), zero);
                let r2 = _mm512_max_ps(_mm512_loadu_ps(p.add(i + 32)), zero);
                let r3 = _mm512_max_ps(_mm512_loadu_ps(p.add(i + 48)), zero);
                _mm512_storeu_ps(p.add(i), _mm512_mul_ps(r0, r0));
                _mm512_storeu_ps(p.add(i + 16), _mm512_mul_ps(r1, r1));
                _mm512_storeu_ps(p.add(i + 32), _mm512_mul_ps(r2, r2));
                _mm512_storeu_ps(p.add(i + 48), _mm512_mul_ps(r3, r3));
                i += 64;
            }
            while i + 16 <= n {
                let r = _mm512_max_ps(_mm512_loadu_ps(p.add(i)), zero);
                _mm512_storeu_ps(p.add(i), _mm512_mul_ps(r, r));
                i += 16;
            }
        }
        relu_sq_scalar(&mut buf[i..]);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn relu_sq_avx2(buf: &mut [f32]) {
        let n = buf.len();
        let p = buf.as_mut_ptr();
        let zero = _mm256_setzero_ps();
        let mut i = 0usize;
        unsafe {
            while i + 32 <= n {
                let r0 = _mm256_max_ps(_mm256_loadu_ps(p.add(i)), zero);
                let r1 = _mm256_max_ps(_mm256_loadu_ps(p.add(i + 8)), zero);
                let r2 = _mm256_max_ps(_mm256_loadu_ps(p.add(i + 16)), zero);
                let r3 = _mm256_max_ps(_mm256_loadu_ps(p.add(i + 24)), zero);
                _mm256_storeu_ps(p.add(i), _mm256_mul_ps(r0, r0));
                _mm256_storeu_ps(p.add(i + 8), _mm256_mul_ps(r1, r1));
                _mm256_storeu_ps(p.add(i + 16), _mm256_mul_ps(r2, r2));
                _mm256_storeu_ps(p.add(i + 24), _mm256_mul_ps(r3, r3));
                i += 32;
            }
            while i + 8 <= n {
                let r = _mm256_max_ps(_mm256_loadu_ps(p.add(i)), zero);
                _mm256_storeu_ps(p.add(i), _mm256_mul_ps(r, r));
                i += 8;
            }
        }
        relu_sq_scalar(&mut buf[i..]);
    }

    #[inline]
    pub(super) fn scale_inplace_scalar(buf: &mut [f32], s: f32) {
        for v in buf.iter_mut() {
            *v *= s;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn scale_inplace_avx512(buf: &mut [f32], s: f32) {
        let n = buf.len();
        let p = buf.as_mut_ptr();
        let vs = _mm512_set1_ps(s);
        let mut i = 0usize;
        unsafe {
            while i + 16 <= n {
                let v = _mm512_loadu_ps(p.add(i));
                _mm512_storeu_ps(p.add(i), _mm512_mul_ps(v, vs));
                i += 16;
            }
        }
        scale_inplace_scalar(&mut buf[i..], s);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_inplace_avx2(buf: &mut [f32], s: f32) {
        let n = buf.len();
        let p = buf.as_mut_ptr();
        let vs = _mm256_set1_ps(s);
        let mut i = 0usize;
        unsafe {
            while i + 8 <= n {
                let v = _mm256_loadu_ps(p.add(i));
                _mm256_storeu_ps(p.add(i), _mm256_mul_ps(v, vs));
                i += 8;
            }
        }
        scale_inplace_scalar(&mut buf[i..], s);
    }

    #[inline]
    pub(super) fn scale_into_scalar(src: &[f32], s: f32, dst: &mut [f32]) {
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = v * s;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn scale_into_avx512(src: &[f32], s: f32, dst: &mut [f32]) {
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let vs = _mm512_set1_ps(s);
        let mut i = 0usize;
        unsafe {
            while i + 16 <= n {
                let v = _mm512_loadu_ps(sp.add(i));
                _mm512_storeu_ps(dp.add(i), _mm512_mul_ps(v, vs));
                i += 16;
            }
        }
        scale_into_scalar(&src[i..], s, &mut dst[i..]);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_into_avx2(src: &[f32], s: f32, dst: &mut [f32]) {
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let vs = _mm256_set1_ps(s);
        let mut i = 0usize;
        unsafe {
            while i + 8 <= n {
                let v = _mm256_loadu_ps(sp.add(i));
                _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(v, vs));
                i += 8;
            }
        }
        scale_into_scalar(&src[i..], s, &mut dst[i..]);
    }

    #[inline]
    pub(super) fn lerp_sum_sq_scalar(x: &mut [f32], h: &[f32], one_m_a: f32, alpha: f32) -> f32 {
        let mut acc = 0.0f32;
        for (xv, &hv) in x.iter_mut().zip(h.iter()) {
            let v = alpha.mul_add(hv, one_m_a * (*xv));
            *xv = v;
            acc = v.mul_add(v, acc);
        }
        acc
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn lerp_sum_sq_avx512(
        x: &mut [f32],
        h: &[f32],
        one_m_a: f32,
        alpha: f32,
    ) -> f32 {
        let n = x.len();
        let xp = x.as_mut_ptr();
        let hp = h.as_ptr();
        let vo = _mm512_set1_ps(one_m_a);
        let va = _mm512_set1_ps(alpha);
        let mut vsum = _mm512_setzero_ps();
        let mut i = 0usize;
        unsafe {
            while i + 16 <= n {
                let vx = _mm512_loadu_ps(xp.add(i));
                let vh = _mm512_loadu_ps(hp.add(i));
                let v = _mm512_fmadd_ps(va, vh, _mm512_mul_ps(vo, vx));
                _mm512_storeu_ps(xp.add(i), v);
                vsum = _mm512_fmadd_ps(v, v, vsum);
                i += 16;
            }
        }
        let mut sum = _mm512_reduce_add_ps(vsum);
        sum += lerp_sum_sq_scalar(&mut x[i..], &h[i..], one_m_a, alpha);
        sum
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn lerp_sum_sq_avx2(
        x: &mut [f32],
        h: &[f32],
        one_m_a: f32,
        alpha: f32,
    ) -> f32 {
        let n = x.len();
        let xp = x.as_mut_ptr();
        let hp = h.as_ptr();
        let vo = _mm256_set1_ps(one_m_a);
        let va = _mm256_set1_ps(alpha);
        let mut vsum = _mm256_setzero_ps();
        let mut i = 0usize;
        unsafe {
            while i + 8 <= n {
                let vx = _mm256_loadu_ps(xp.add(i));
                let vh = _mm256_loadu_ps(hp.add(i));
                let v = _mm256_fmadd_ps(va, vh, _mm256_mul_ps(vo, vx));
                _mm256_storeu_ps(xp.add(i), v);
                vsum = _mm256_fmadd_ps(v, v, vsum);
                i += 8;
            }
        }
        let lo = _mm256_castps256_ps128(vsum);
        let hi = _mm256_extractf128_ps(vsum, 1);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        let mut sum = _mm_cvtss_f32(s1);
        sum += lerp_sum_sq_scalar(&mut x[i..], &h[i..], one_m_a, alpha);
        sum
    }

    #[inline]
    pub(super) fn axpy_scalar(scale: f32, src: &[f32], dst: &mut [f32]) {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = scale.mul_add(s, *d);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn axpy_avx512(scale: f32, src: &[f32], dst: &mut [f32]) {
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let vs = _mm512_set1_ps(scale);
        let mut i = 0usize;
        unsafe {
            while i + 16 <= n {
                let d = _mm512_loadu_ps(dp.add(i));
                let s = _mm512_loadu_ps(sp.add(i));
                _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(vs, s, d));
                i += 16;
            }
        }
        axpy_scalar(scale, &src[i..], &mut dst[i..]);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy_avx2(scale: f32, src: &[f32], dst: &mut [f32]) {
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let vs = _mm256_set1_ps(scale);
        let mut i = 0usize;
        unsafe {
            while i + 8 <= n {
                let d = _mm256_loadu_ps(dp.add(i));
                let s = _mm256_loadu_ps(sp.add(i));
                _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vs, s, d));
                i += 8;
            }
        }
        axpy_scalar(scale, &src[i..], &mut dst[i..]);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn axpy4_scalar(
        s0: f32,
        u0: &[f32],
        s1: f32,
        u1: &[f32],
        s2: f32,
        u2: &[f32],
        s3: f32,
        u3: &[f32],
        dst: &mut [f32],
    ) {
        for i in 0..dst.len() {
            let mut d = dst[i];
            d = s0.mul_add(u0[i], d);
            d = s1.mul_add(u1[i], d);
            d = s2.mul_add(u2[i], d);
            d = s3.mul_add(u3[i], d);
            dst[i] = d;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn axpy4_avx512(
        s0: f32,
        u0: &[f32],
        s1: f32,
        u1: &[f32],
        s2: f32,
        u2: &[f32],
        s3: f32,
        u3: &[f32],
        dst: &mut [f32],
    ) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let p0 = u0.as_ptr();
        let p1 = u1.as_ptr();
        let p2 = u2.as_ptr();
        let p3 = u3.as_ptr();
        let v0 = _mm512_set1_ps(s0);
        let v1 = _mm512_set1_ps(s1);
        let v2 = _mm512_set1_ps(s2);
        let v3 = _mm512_set1_ps(s3);
        let mut i = 0usize;
        unsafe {
            while i + 16 <= n {
                let mut d = _mm512_loadu_ps(dp.add(i));
                d = _mm512_fmadd_ps(v0, _mm512_loadu_ps(p0.add(i)), d);
                d = _mm512_fmadd_ps(v1, _mm512_loadu_ps(p1.add(i)), d);
                d = _mm512_fmadd_ps(v2, _mm512_loadu_ps(p2.add(i)), d);
                d = _mm512_fmadd_ps(v3, _mm512_loadu_ps(p3.add(i)), d);
                _mm512_storeu_ps(dp.add(i), d);
                i += 16;
            }
        }
        axpy4_scalar(s0, &u0[i..], s1, &u1[i..], s2, &u2[i..], s3, &u3[i..], &mut dst[i..]);
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy4_avx2(
        s0: f32,
        u0: &[f32],
        s1: f32,
        u1: &[f32],
        s2: f32,
        u2: &[f32],
        s3: f32,
        u3: &[f32],
        dst: &mut [f32],
    ) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let p0 = u0.as_ptr();
        let p1 = u1.as_ptr();
        let p2 = u2.as_ptr();
        let p3 = u3.as_ptr();
        let v0 = _mm256_set1_ps(s0);
        let v1 = _mm256_set1_ps(s1);
        let v2 = _mm256_set1_ps(s2);
        let v3 = _mm256_set1_ps(s3);
        let mut i = 0usize;
        unsafe {
            while i + 8 <= n {
                let mut d = _mm256_loadu_ps(dp.add(i));
                d = _mm256_fmadd_ps(v0, _mm256_loadu_ps(p0.add(i)), d);
                d = _mm256_fmadd_ps(v1, _mm256_loadu_ps(p1.add(i)), d);
                d = _mm256_fmadd_ps(v2, _mm256_loadu_ps(p2.add(i)), d);
                d = _mm256_fmadd_ps(v3, _mm256_loadu_ps(p3.add(i)), d);
                _mm256_storeu_ps(dp.add(i), d);
                i += 8;
            }
        }
        axpy4_scalar(s0, &u0[i..], s1, &u1[i..], s2, &u2[i..], s3, &u3[i..], &mut dst[i..]);
    }

    #[inline]
    pub(super) fn dot4_scalar(
        x: &[f32],
        w0: &[f32],
        w1: &[f32],
        w2: &[f32],
        w3: &[f32],
    ) -> (f32, f32, f32, f32) {
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..x.len() {
            let xv = x[i];
            a0 = xv.mul_add(w0[i], a0);
            a1 = xv.mul_add(w1[i], a1);
            a2 = xv.mul_add(w2[i], a2);
            a3 = xv.mul_add(w3[i], a3);
        }
        (a0, a1, a2, a3)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn dot4_avx512(
        x: &[f32],
        w0: &[f32],
        w1: &[f32],
        w2: &[f32],
        w3: &[f32],
    ) -> (f32, f32, f32, f32) {
        let n = x.len();
        let xp = x.as_ptr();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let z = _mm512_setzero_ps();
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        let mut i = 0usize;
        unsafe {
            while i + 16 <= n {
                let vx = _mm512_loadu_ps(xp.add(i));
                a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(p0.add(i)), a0);
                a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(p1.add(i)), a1);
                a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(p2.add(i)), a2);
                a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(p3.add(i)), a3);
                i += 16;
            }
        }
        let (t0, t1, t2, t3) = dot4_scalar(&x[i..], &w0[i..], &w1[i..], &w2[i..], &w3[i..]);
        (
            _mm512_reduce_add_ps(a0) + t0,
            _mm512_reduce_add_ps(a1) + t1,
            _mm512_reduce_add_ps(a2) + t2,
            _mm512_reduce_add_ps(a3) + t3,
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot4_avx2(
        x: &[f32],
        w0: &[f32],
        w1: &[f32],
        w2: &[f32],
        w3: &[f32],
    ) -> (f32, f32, f32, f32) {
        #[inline(always)]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn hsum8(v: __m256) -> f32 {
            let lo = _mm256_castps256_ps128(v);
            let hi = _mm256_extractf128_ps(v, 1);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
            _mm_cvtss_f32(s1)
        }
        let n = x.len();
        let xp = x.as_ptr();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let z = _mm256_setzero_ps();
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        let mut i = 0usize;
        unsafe {
            while i + 8 <= n {
                let vx = _mm256_loadu_ps(xp.add(i));
                a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(p0.add(i)), a0);
                a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(p1.add(i)), a1);
                a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(p2.add(i)), a2);
                a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(p3.add(i)), a3);
                i += 8;
            }
            let (t0, t1, t2, t3) = dot4_scalar(&x[i..], &w0[i..], &w1[i..], &w2[i..], &w3[i..]);
            (hsum8(a0) + t0, hsum8(a1) + t1, hsum8(a2) + t2, hsum8(a3) + t3)
        }
    }

    #[inline]
    pub(super) fn axpy8_scalar(s: &[f32; 8], u: &[f32], stride: usize, dst: &mut [f32]) {
        for (i, d_slot) in dst.iter_mut().enumerate() {
            let mut d = *d_slot;
            for (k, &sk) in s.iter().enumerate() {
                d = sk.mul_add(u[k * stride + i], d);
            }
            *d_slot = d;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,fma")]
    pub(super) unsafe fn axpy8_avx512(s: &[f32; 8], u: &[f32], stride: usize, dst: &mut [f32]) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let up = u.as_ptr();
        let v0 = _mm512_set1_ps(s[0]);
        let v1 = _mm512_set1_ps(s[1]);
        let v2 = _mm512_set1_ps(s[2]);
        let v3 = _mm512_set1_ps(s[3]);
        let v4 = _mm512_set1_ps(s[4]);
        let v5 = _mm512_set1_ps(s[5]);
        let v6 = _mm512_set1_ps(s[6]);
        let v7 = _mm512_set1_ps(s[7]);
        let mut i = 0usize;
        unsafe {
            while i + 16 <= n {
                let mut d = _mm512_loadu_ps(dp.add(i));
                d = _mm512_fmadd_ps(v0, _mm512_loadu_ps(up.add(i)), d);
                d = _mm512_fmadd_ps(v1, _mm512_loadu_ps(up.add(stride + i)), d);
                d = _mm512_fmadd_ps(v2, _mm512_loadu_ps(up.add(2 * stride + i)), d);
                d = _mm512_fmadd_ps(v3, _mm512_loadu_ps(up.add(3 * stride + i)), d);
                d = _mm512_fmadd_ps(v4, _mm512_loadu_ps(up.add(4 * stride + i)), d);
                d = _mm512_fmadd_ps(v5, _mm512_loadu_ps(up.add(5 * stride + i)), d);
                d = _mm512_fmadd_ps(v6, _mm512_loadu_ps(up.add(6 * stride + i)), d);
                d = _mm512_fmadd_ps(v7, _mm512_loadu_ps(up.add(7 * stride + i)), d);
                _mm512_storeu_ps(dp.add(i), d);
                i += 16;
            }
        }
        if i < n {
            for (j, d_slot) in dst[i..].iter_mut().enumerate() {
                let idx = i + j;
                let mut d = *d_slot;
                for (k, &sk) in s.iter().enumerate() {
                    d = sk.mul_add(u[k * stride + idx], d);
                }
                *d_slot = d;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy8_avx2(s: &[f32; 8], u: &[f32], stride: usize, dst: &mut [f32]) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let up = u.as_ptr();
        let v0 = _mm256_set1_ps(s[0]);
        let v1 = _mm256_set1_ps(s[1]);
        let v2 = _mm256_set1_ps(s[2]);
        let v3 = _mm256_set1_ps(s[3]);
        let v4 = _mm256_set1_ps(s[4]);
        let v5 = _mm256_set1_ps(s[5]);
        let v6 = _mm256_set1_ps(s[6]);
        let v7 = _mm256_set1_ps(s[7]);
        let mut i = 0usize;
        unsafe {
            while i + 8 <= n {
                let mut d = _mm256_loadu_ps(dp.add(i));
                d = _mm256_fmadd_ps(v0, _mm256_loadu_ps(up.add(i)), d);
                d = _mm256_fmadd_ps(v1, _mm256_loadu_ps(up.add(stride + i)), d);
                d = _mm256_fmadd_ps(v2, _mm256_loadu_ps(up.add(2 * stride + i)), d);
                d = _mm256_fmadd_ps(v3, _mm256_loadu_ps(up.add(3 * stride + i)), d);
                d = _mm256_fmadd_ps(v4, _mm256_loadu_ps(up.add(4 * stride + i)), d);
                d = _mm256_fmadd_ps(v5, _mm256_loadu_ps(up.add(5 * stride + i)), d);
                d = _mm256_fmadd_ps(v6, _mm256_loadu_ps(up.add(6 * stride + i)), d);
                d = _mm256_fmadd_ps(v7, _mm256_loadu_ps(up.add(7 * stride + i)), d);
                _mm256_storeu_ps(dp.add(i), d);
                i += 8;
            }
        }
        if i < n {
            for (j, d_slot) in dst[i..].iter_mut().enumerate() {
                let idx = i + j;
                let mut d = *d_slot;
                for (k, &sk) in s.iter().enumerate() {
                    d = sk.mul_add(u[k * stride + idx], d);
                }
                *d_slot = d;
            }
        }
    }
}

/// Stockfish-NNUE NNZ Activation-Sparse `W8/u7` and `W4Group32/u7` VNNI kernels.
///
/// All four `VnniBackend`s (`Avx512Vnni`, `AvxVnni`, `Avx2`, `Scalar`) produce **0-ULP bit-exact**
/// identical outputs to the dense kernels across all sparsity levels (`0%..100%`) and arbitrary dims.
pub(crate) mod w8_w4_nnz {
    use super::AlignedBuf;
    use crate::v4_config::f16_to_f32;
    use crate::v4_vnni::VnniBackend;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    use std::io::{self, Read, Write};

    #[repr(C, align(64))]
    #[derive(Debug, Clone, Copy)]
    struct Align64I8([i8; 64]);

    #[derive(Debug, Clone)]
    struct AlignedI8Buf {
        blocks: Vec<Align64I8>,
    }

    impl AlignedI8Buf {
        fn zeros(len: usize) -> Self {
            let n_blocks = len.div_ceil(64);
            Self {
                blocks: vec![Align64I8([0; 64]); n_blocks],
            }
        }

        #[inline]
        fn as_slice(&self) -> &[i8] {
            unsafe {
                core::slice::from_raw_parts(
                    self.blocks.as_ptr().cast::<i8>(),
                    self.blocks.len() * 64,
                )
            }
        }

        #[inline]
        fn as_mut_slice(&mut self) -> &mut [i8] {
            unsafe {
                core::slice::from_raw_parts_mut(
                    self.blocks.as_mut_ptr().cast::<i8>(),
                    self.blocks.len() * 64,
                )
            }
        }
    }

    /// Packed `[O/16, K/4, 16, 4]` symmetric `i8` matrix backing `QuantLinearW8` for both
    /// dense and Stockfish-NNUE NNZ-sparse execution with zero duplicate RAM.
    #[derive(Debug, Clone)]
    pub(crate) struct PackedW8NnzMatrix {
        pub(crate) d_in: usize,
        pub(crate) d_out: usize,
        pub(crate) k_pad4: usize,
        pub(crate) o_pad16: usize,
        weights: AlignedI8Buf,
        w_scale: AlignedBuf,
        w_sum_scaled: AlignedBuf,
    }

    /// Maximum input dimension guaranteed never to overflow `i32` in `W8/u7` VNNI dot products:
    /// `floor(i32::MAX / (127 * 127)) = floor(2_147_483_647 / 16_129) = 133_144`.
    pub(crate) const MAX_SAFE_W8_IN_DIM: usize = (i32::MAX as usize) / (127 * 127);

    impl PackedW8NnzMatrix {
        fn alloc(d_in: usize, d_out: usize) -> Self {
            let k_pad4 = d_in.div_ceil(4) * 4;
            let o_pad16 = d_out.div_ceil(16) * 16;
            Self {
                d_in,
                d_out,
                k_pad4,
                o_pad16,
                weights: AlignedI8Buf::zeros(o_pad16 * k_pad4),
                w_scale: AlignedBuf::zeros(o_pad16),
                w_sum_scaled: AlignedBuf::zeros(o_pad16),
            }
        }

        pub(crate) fn try_from_f32(
            src: &[f32],
            d_in: usize,
            d_out: usize,
        ) -> Result<Self, &'static str> {
            if d_in > MAX_SAFE_W8_IN_DIM {
                return Err(
                    "PackedW8NnzMatrix: in_dim exceeds MAX_SAFE_W8_IN_DIM (133144) for overflow-free i32 VNNI accumulation",
                );
            }
            if src.len() != d_in.saturating_mul(d_out) {
                return Err("PackedW8NnzMatrix: weight slice length mismatch");
            }
            if src.iter().any(|v| !v.is_finite()) {
                return Err("PackedW8NnzMatrix: non-finite weight (NaN or Inf)");
            }
            let mut mat = Self::alloc(d_in, d_out);
            let k_groups = mat.k_pad4 / 4;
            let dst_w = mat.weights.as_mut_slice();
            let scales = mat.w_scale.as_mut_slice();
            let sums_scaled = mat.w_sum_scaled.as_mut_slice();

            for o in 0..d_out {
                let mut max_abs = 0.0f32;
                for k in 0..d_in {
                    let a = src[k * d_out + o].abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let (scale, inv_scale) = if max_abs > 1e-12 {
                    (max_abs / 127.0, 127.0 / max_abs)
                } else {
                    (0.0, 0.0)
                };
                if !scale.is_finite() || !inv_scale.is_finite() {
                    return Err("PackedW8NnzMatrix: non-finite W8 scale");
                }
                scales[o] = scale;

                let ob = o / 16;
                let lane = o % 16;
                let block_base = ob * k_groups * 64;
                let mut col_sum = 0i32;
                for k in 0..d_in {
                    let q = (src[k * d_out + o] * inv_scale)
                        .round_ties_even()
                        .clamp(-127.0, 127.0) as i8;
                    col_sum += q as i32;
                    dst_w[block_base + ((k / 4) * 16 + lane) * 4 + (k % 4)] = q;
                }
                let sum_scaled = (col_sum as f32) * scale;
                if !sum_scaled.is_finite() {
                    return Err(
                        "PackedW8NnzMatrix: non-finite w_sum_scaled (weight magnitude overflow)",
                    );
                }
                sums_scaled[o] = sum_scaled;
            }
            Ok(mat)
        }

        #[inline]
        pub(crate) fn resident_bytes(&self) -> usize {
            self.weights.as_slice().len()
                + (self.w_scale.as_slice().len() + self.w_sum_scaled.as_slice().len()) * 4
        }

        #[inline]
        pub(crate) fn w_scale_slice(&self) -> &[f32] {
            &self.w_scale.as_slice()[..self.d_out]
        }

        #[inline]
        pub(crate) fn w_sum_scaled_slice(&self) -> &[f32] {
            &self.w_sum_scaled.as_slice()[..self.d_out]
        }

        pub(crate) fn write_w8<W: Write>(&self, w: &mut W) -> io::Result<()> {
            let scales = self.w_scale.as_slice();
            for &s in &scales[..self.d_out] {
                w.write_all(&s.to_le_bytes())?;
            }
            let k_groups = self.k_pad4 / 4;
            let w_bytes = self.weights.as_slice();
            let mut col = vec![0u8; self.d_in];
            for o in 0..self.d_out {
                let block_base = (o / 16) * k_groups * 64;
                let lane = o % 16;
                for (k, dst) in col.iter_mut().enumerate() {
                    *dst = w_bytes[block_base + ((k / 4) * 16 + lane) * 4 + (k % 4)] as u8;
                }
                w.write_all(&col)?;
            }
            Ok(())
        }

        pub(crate) fn read_w8<R: Read>(r: &mut R, d_in: usize, d_out: usize) -> io::Result<Self> {
            if d_in > MAX_SAFE_W8_IN_DIM {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "W8 in_dim {d_in} exceeds MAX_SAFE_W8_IN_DIM ({MAX_SAFE_W8_IN_DIM}) for overflow-free i32 VNNI accumulation"
                    ),
                ));
            }
            let mut mat = Self::alloc(d_in, d_out);
            let mut raw_scales = vec![0u8; d_out * 4];
            r.read_exact(&mut raw_scales)?;
            let scales = mat.w_scale.as_mut_slice();
            for (o, &chunk) in raw_scales.as_chunks::<4>().0.iter().enumerate() {
                let s = f32::from_le_bytes(chunk);
                if !s.is_finite() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("non-finite W8 scale at channel {o}"),
                    ));
                }
                scales[o] = s;
            }
            let k_groups = mat.k_pad4 / 4;
            let dst_w = mat.weights.as_mut_slice();
            let sums_scaled = mat.w_sum_scaled.as_mut_slice();
            let mut col = vec![0u8; d_in];
            for o in 0..d_out {
                r.read_exact(&mut col)?;
                let block_base = (o / 16) * k_groups * 64;
                let lane = o % 16;
                let mut col_sum = 0i32;
                for (k, &b) in col.iter().enumerate() {
                    let q = (b as i8).clamp(-127, 127);
                    col_sum += q as i32;
                    dst_w[block_base + ((k / 4) * 16 + lane) * 4 + (k % 4)] = q;
                }
                let sum_scaled = (col_sum as f32) * scales[o];
                if !sum_scaled.is_finite() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("non-finite W8 w_sum_scaled at channel {o}"),
                    ));
                }
                sums_scaled[o] = sum_scaled;
            }
            Ok(mat)
        }
    }

    /// Stockfish-NNUE branchless 8-bit bitmask -> packed `u16` offset LUT (4 KB, L1-resident).
    const fn build_nnz_lut() -> [[u16; 8]; 256] {
        let mut lut = [[0u16; 8]; 256];
        let mut mask = 0usize;
        while mask < 256 {
            let mut c = 0usize;
            let mut bit = 0u16;
            while bit < 8 {
                if ((mask >> bit) & 1) != 0 {
                    lut[mask][c] = bit;
                    c += 1;
                }
                bit += 1;
            }
            mask += 1;
        }
        lut
    }

    #[repr(C, align(64))]
    struct AlignedNnzLut([[u16; 8]; 256]);

    static NNZ_LUT: AlignedNnzLut = AlignedNnzLut(build_nnz_lut());

    /// Extracts indices of non-zero 4-byte (`u32`) chunks from `x_u7[rows, k_stride]` into
    /// `nnz_idx[rows, nnz_row_stride]` (`nnz_row_stride >= k_groups + 8`) and `nnz_counts[rows]`.
    /// Produces the exact same sorted `u16` indices across all `VnniBackend`s.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn find_nnz_u32_chunks(
        backend: VnniBackend,
        x_u7: &[u8],
        rows: usize,
        k_stride: usize,
        k_groups: usize,
        nnz_idx: &mut [u16],
        nnz_counts: &mut [usize],
        nnz_row_stride: usize,
    ) {
        debug_assert!(k_groups <= u16::MAX as usize);
        debug_assert!(k_stride >= k_groups * 4);
        debug_assert!(nnz_row_stride >= k_groups + 8);
        debug_assert!(x_u7.len() >= rows * k_stride);
        debug_assert!(nnz_idx.len() >= rows * nnz_row_stride);
        debug_assert!(nnz_counts.len() >= rows);
        if rows == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        match backend {
            VnniBackend::Avx512Vnni => unsafe {
                find_nnz_avx512(x_u7, rows, k_stride, k_groups, nnz_idx, nnz_counts, nnz_row_stride)
            },
            VnniBackend::AvxVnni | VnniBackend::Avx2 => unsafe {
                find_nnz_avx2(x_u7, rows, k_stride, k_groups, nnz_idx, nnz_counts, nnz_row_stride)
            },
            VnniBackend::Scalar => {
                find_nnz_scalar(x_u7, rows, k_stride, k_groups, nnz_idx, nnz_counts, nnz_row_stride)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = backend;
            find_nnz_scalar(x_u7, rows, k_stride, k_groups, nnz_idx, nnz_counts, nnz_row_stride);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn find_nnz_scalar(
        x_u7: &[u8],
        rows: usize,
        k_stride: usize,
        k_groups: usize,
        nnz_idx: &mut [u16],
        nnz_counts: &mut [usize],
        nnz_row_stride: usize,
    ) {
        for (r, count_slot) in nnz_counts.iter_mut().enumerate().take(rows) {
            let row = &x_u7[r * k_stride..r * k_stride + k_groups * 4];
            let dst = &mut nnz_idx[r * nnz_row_stride..];
            let mut count = 0usize;
            for (kg, &chunk) in row.as_chunks::<4>().0.iter().enumerate() {
                if u32::from_ne_bytes(chunk) != 0 {
                    dst[count] = kg as u16;
                    count += 1;
                }
            }
            *count_slot = count;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn find_nnz_avx512(
        x_u7: &[u8],
        rows: usize,
        k_stride: usize,
        k_groups: usize,
        nnz_idx: &mut [u16],
        nnz_counts: &mut [usize],
        nnz_row_stride: usize,
    ) {
        let lut_base = NNZ_LUT.0.as_ptr();
        let x_base = x_u7.as_ptr();
        let out_base = nnz_idx.as_mut_ptr();
        unsafe {
            for (r, count_slot) in nnz_counts.iter_mut().enumerate().take(rows) {
                let xp = x_base.add(r * k_stride);
                let dp = out_base.add(r * nnz_row_stride);
                let mut count = 0usize;
                let mut kg = 0usize;
                while kg + 16 <= k_groups {
                    let v = _mm512_loadu_si512(xp.add(kg * 4).cast::<__m512i>());
                    let mask = _mm512_test_epi32_mask(v, v) as u32;
                    if mask != 0 {
                        let lo = (mask & 0xFF) as usize;
                        if lo != 0 {
                            let base_lo = _mm_set1_epi16(kg as i16);
                            let idx_lo = _mm_add_epi16(
                                _mm_load_si128(lut_base.add(lo).cast::<__m128i>()),
                                base_lo,
                            );
                            _mm_storeu_si128(dp.add(count).cast::<__m128i>(), idx_lo);
                            count += lo.count_ones() as usize;
                        }
                        let hi = (mask >> 8) as usize;
                        if hi != 0 {
                            let base_hi = _mm_set1_epi16((kg + 8) as i16);
                            let idx_hi = _mm_add_epi16(
                                _mm_load_si128(lut_base.add(hi).cast::<__m128i>()),
                                base_hi,
                            );
                            _mm_storeu_si128(dp.add(count).cast::<__m128i>(), idx_hi);
                            count += hi.count_ones() as usize;
                        }
                    }
                    kg += 16;
                }
                while kg < k_groups {
                    let w = core::ptr::read_unaligned(xp.add(kg * 4).cast::<u32>());
                    if w != 0 {
                        *dp.add(count) = kg as u16;
                        count += 1;
                    }
                    kg += 1;
                }
                *count_slot = count;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn find_nnz_avx2(
        x_u7: &[u8],
        rows: usize,
        k_stride: usize,
        k_groups: usize,
        nnz_idx: &mut [u16],
        nnz_counts: &mut [usize],
        nnz_row_stride: usize,
    ) {
        let lut_base = NNZ_LUT.0.as_ptr();
        let x_base = x_u7.as_ptr();
        let out_base = nnz_idx.as_mut_ptr();
        let zero = _mm256_setzero_si256();
        unsafe {
            for (r, count_slot) in nnz_counts.iter_mut().enumerate().take(rows) {
                let xp = x_base.add(r * k_stride);
                let dp = out_base.add(r * nnz_row_stride);
                let mut count = 0usize;
                let mut kg = 0usize;
                while kg + 8 <= k_groups {
                    let v = _mm256_loadu_si256(xp.add(kg * 4).cast::<__m256i>());
                    let eq = _mm256_cmpeq_epi32(v, zero);
                    let mask = ((!_mm256_movemask_ps(_mm256_castsi256_ps(eq))) & 0xFF) as usize;
                    if mask != 0 {
                        let base_v = _mm_set1_epi16(kg as i16);
                        let idx_v = _mm_add_epi16(
                            _mm_load_si128(lut_base.add(mask).cast::<__m128i>()),
                            base_v,
                        );
                        _mm_storeu_si128(dp.add(count).cast::<__m128i>(), idx_v);
                        count += mask.count_ones() as usize;
                    }
                    kg += 8;
                }
                while kg < k_groups {
                    let w = core::ptr::read_unaligned(xp.add(kg * 4).cast::<u32>());
                    if w != 0 {
                        *dp.add(count) = kg as u16;
                        count += 1;
                    }
                    kg += 1;
                }
                *count_slot = count;
            }
        }
    }

    /// Packs sorted per-row `nnz_idx` (`u16` 4-byte chunk indices) into active 32-element
    /// W4Group32 group descriptors `(g << 8) | mask8` with 0 heap allocations.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn build_w4_active_groups(
        nnz_idx: &[u16],
        nnz_counts: &[usize],
        rows: usize,
        nnz_row_stride: usize,
        active_groups: &mut [u32],
        group_counts: &mut [usize],
        group_row_stride: usize,
    ) {
        for r in 0..rows {
            let count = nnz_counts[r];
            let src = &nnz_idx[r * nnz_row_stride..r * nnz_row_stride + count];
            let dst = &mut active_groups[r * group_row_stride..];
            let mut ng = 0usize;
            let mut t = 0usize;
            while t < count {
                let kg = src[t] as usize;
                let g = kg >> 3;
                let mut mask8 = 1u32 << (kg & 7);
                t += 1;
                while t < count {
                    let next_kg = src[t] as usize;
                    if (next_kg >> 3) != g {
                        break;
                    }
                    mask8 |= 1u32 << (next_kg & 7);
                    t += 1;
                }
                dst[ng] = ((g as u32) << 8) | mask8;
                ng += 1;
            }
            group_counts[r] = ng;
        }
    }

    // -----------------------------------------------------------------------
    // W8 Dense + NNZ GEMV/GEMM dispatch
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn gemm_w8u7_dense<const ADD_RESIDUAL: bool>(
        backend: VnniBackend,
        n: usize,
        w_q: &PackedW8NnzMatrix,
        x_u7: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        if n == 0 || w_q.d_out == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        match backend {
            VnniBackend::Avx512Vnni => unsafe {
                w8_avx512::gemm_dense::<ADD_RESIDUAL>(n, w_q, x_u7, x_scales, x_mins, bias, out)
            },
            VnniBackend::AvxVnni => unsafe {
                w8_avx_vnni::gemm_dense::<ADD_RESIDUAL>(n, w_q, x_u7, x_scales, x_mins, bias, out)
            },
            VnniBackend::Avx2 => unsafe {
                w8_avx2::gemm_dense::<ADD_RESIDUAL>(n, w_q, x_u7, x_scales, x_mins, bias, out)
            },
            VnniBackend::Scalar => {
                w8_scalar::gemm_dense::<ADD_RESIDUAL>(n, w_q, x_u7, x_scales, x_mins, bias, out)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = backend;
            w8_scalar::gemm_dense::<ADD_RESIDUAL>(n, w_q, x_u7, x_scales, x_mins, bias, out);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn gemm_w8u7_nnz<const ADD_RESIDUAL: bool>(
        backend: VnniBackend,
        n: usize,
        w_q: &PackedW8NnzMatrix,
        x_u7: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
        nnz_idx: &[u16],
        nnz_counts: &[usize],
        nnz_row_stride: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        if n == 0 || w_q.d_out == 0 {
            return;
        }
        let k_groups = w_q.k_pad4 / 4;
        // Adaptive 0-ULP dense fallback:
        // - B>=2: 4x64/6x64 multi-row weight reuse wins whenever >38% of 4B chunks are active.
        // - B==1: sequential dense avoids indexed addressing when >92% of 4B chunks are active.
        if k_groups > 0 {
            let total_nnz: usize = nnz_counts.iter().take(n).sum();
            let pct_thresh = if n == 1 { 92 } else { 38 };
            if total_nnz * 100 > n * k_groups * pct_thresh {
                gemm_w8u7_dense::<ADD_RESIDUAL>(backend, n, w_q, x_u7, x_scales, x_mins, bias, out);
                return;
            }
        }
        #[cfg(target_arch = "x86_64")]
        match backend {
            VnniBackend::Avx512Vnni => unsafe {
                w8_avx512::gemm_nnz::<ADD_RESIDUAL>(
                    n,
                    w_q,
                    x_u7,
                    x_scales,
                    x_mins,
                    nnz_idx,
                    nnz_counts,
                    nnz_row_stride,
                    bias,
                    out,
                )
            },
            VnniBackend::AvxVnni => unsafe {
                w8_avx_vnni::gemm_nnz::<ADD_RESIDUAL>(
                    n,
                    w_q,
                    x_u7,
                    x_scales,
                    x_mins,
                    nnz_idx,
                    nnz_counts,
                    nnz_row_stride,
                    bias,
                    out,
                )
            },
            VnniBackend::Avx2 => unsafe {
                w8_avx2::gemm_nnz::<ADD_RESIDUAL>(
                    n,
                    w_q,
                    x_u7,
                    x_scales,
                    x_mins,
                    nnz_idx,
                    nnz_counts,
                    nnz_row_stride,
                    bias,
                    out,
                )
            },
            VnniBackend::Scalar => w8_scalar::gemm_nnz::<ADD_RESIDUAL>(
                n,
                w_q,
                x_u7,
                x_scales,
                x_mins,
                nnz_idx,
                nnz_counts,
                nnz_row_stride,
                bias,
                out,
            ),
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = backend;
            w8_scalar::gemm_nnz::<ADD_RESIDUAL>(
                n,
                w_q,
                x_u7,
                x_scales,
                x_mins,
                nnz_idx,
                nnz_counts,
                nnz_row_stride,
                bias,
                out,
            );
        }
    }

    // -----------------------------------------------------------------------
    // W4Group32 NNZ GEMV/GEMM dispatch
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn gemm_w4u7_nnz<const ADD_RESIDUAL: bool>(
        backend: VnniBackend,
        n: usize,
        d_out: usize,
        k_pad32: usize,
        o_pad16: usize,
        n_groups: usize,
        nibbles: &[u8],
        group_scales_f16: &[u16],
        w_sum_scaled: &[f32],
        x_u7: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
        neg_gsum_x8: &[i32],
        active_groups: &[u32],
        group_counts: &[usize],
        group_row_stride: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        if n == 0 || d_out == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        match backend {
            VnniBackend::Avx512Vnni => unsafe {
                w4_avx512::gemm_nnz::<ADD_RESIDUAL>(
                    n,
                    d_out,
                    k_pad32,
                    o_pad16,
                    n_groups,
                    nibbles,
                    group_scales_f16,
                    w_sum_scaled,
                    x_u7,
                    x_scales,
                    x_mins,
                    neg_gsum_x8,
                    active_groups,
                    group_counts,
                    group_row_stride,
                    bias,
                    out,
                )
            },
            VnniBackend::AvxVnni => unsafe {
                if std::arch::is_x86_feature_detected!("f16c") {
                    w4_avx_vnni::gemm_nnz_f16c::<ADD_RESIDUAL>(
                        n,
                        d_out,
                        k_pad32,
                        o_pad16,
                        n_groups,
                        nibbles,
                        group_scales_f16,
                        w_sum_scaled,
                        x_u7,
                        x_scales,
                        x_mins,
                        neg_gsum_x8,
                        active_groups,
                        group_counts,
                        group_row_stride,
                        bias,
                        out,
                    )
                } else {
                    w4_avx_vnni::gemm_nnz_soft::<ADD_RESIDUAL>(
                        n,
                        d_out,
                        k_pad32,
                        o_pad16,
                        n_groups,
                        nibbles,
                        group_scales_f16,
                        w_sum_scaled,
                        x_u7,
                        x_scales,
                        x_mins,
                        neg_gsum_x8,
                        active_groups,
                        group_counts,
                        group_row_stride,
                        bias,
                        out,
                    )
                }
            },
            VnniBackend::Avx2 => unsafe {
                if std::arch::is_x86_feature_detected!("f16c") {
                    w4_avx2::gemm_nnz_f16c::<ADD_RESIDUAL>(
                        n,
                        d_out,
                        k_pad32,
                        o_pad16,
                        n_groups,
                        nibbles,
                        group_scales_f16,
                        w_sum_scaled,
                        x_u7,
                        x_scales,
                        x_mins,
                        neg_gsum_x8,
                        active_groups,
                        group_counts,
                        group_row_stride,
                        bias,
                        out,
                    )
                } else {
                    w4_avx2::gemm_nnz_soft::<ADD_RESIDUAL>(
                        n,
                        d_out,
                        k_pad32,
                        o_pad16,
                        n_groups,
                        nibbles,
                        group_scales_f16,
                        w_sum_scaled,
                        x_u7,
                        x_scales,
                        x_mins,
                        neg_gsum_x8,
                        active_groups,
                        group_counts,
                        group_row_stride,
                        bias,
                        out,
                    )
                }
            },
            VnniBackend::Scalar => w4_scalar::gemm_nnz::<ADD_RESIDUAL>(
                n,
                d_out,
                k_pad32,
                o_pad16,
                n_groups,
                nibbles,
                group_scales_f16,
                w_sum_scaled,
                x_u7,
                x_scales,
                x_mins,
                neg_gsum_x8,
                active_groups,
                group_counts,
                group_row_stride,
                bias,
                out,
            ),
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = backend;
            w4_scalar::gemm_nnz::<ADD_RESIDUAL>(
                n,
                d_out,
                k_pad32,
                o_pad16,
                n_groups,
                nibbles,
                group_scales_f16,
                w_sum_scaled,
                x_u7,
                x_scales,
                x_mins,
                neg_gsum_x8,
                active_groups,
                group_counts,
                group_row_stride,
                bias,
                out,
            );
        }
    }

    // -----------------------------------------------------------------------
    // W8 AVX-512 VNNI dense + NNZ kernels
    // -----------------------------------------------------------------------

    #[cfg(target_arch = "x86_64")]
    mod w8_avx512 {
        use super::*;

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        unsafe fn store_dequant_16<const ADD_RESIDUAL: bool>(
            acc: __m512i,
            xs: __m512,
            xm: __m512,
            ws: __m512,
            wc: __m512,
            bias_ptr: *const f32,
            dst: *mut f32,
            valid: usize,
        ) {
            let f = _mm512_cvtepi32_ps(acc);
            let mut y = _mm512_fmadd_ps(f, _mm512_mul_ps(xs, ws), _mm512_mul_ps(xm, wc));
            unsafe {
                if valid >= 16 {
                    if !bias_ptr.is_null() {
                        y = _mm512_add_ps(y, _mm512_loadu_ps(bias_ptr));
                    }
                    if ADD_RESIDUAL {
                        y = _mm512_add_ps(_mm512_loadu_ps(dst), y);
                    }
                    _mm512_storeu_ps(dst, y);
                } else {
                    let mut tmp = [0.0f32; 16];
                    _mm512_storeu_ps(tmp.as_mut_ptr(), y);
                    if !bias_ptr.is_null() {
                        for (i, slot) in tmp.iter_mut().enumerate().take(valid) {
                            *slot += *bias_ptr.add(i);
                        }
                    }
                    if ADD_RESIDUAL {
                        for (i, &val) in tmp.iter().enumerate().take(valid) {
                            *dst.add(i) += val;
                        }
                    } else {
                        core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid);
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        pub(super) unsafe fn gemm_dense<const ADD_RESIDUAL: bool>(
            n: usize,
            w_q: &PackedW8NnzMatrix,
            x_u7: &[u8],
            x_scales: &[f32],
            x_mins: &[f32],
            bias: Option<&[f32]>,
            out: &mut [f32],
        ) {
            let d_out = w_q.d_out;
            let k_pad4 = w_q.k_pad4;
            let k_groups = k_pad4 / 4;
            let o_blocks = w_q.o_pad16 / 16;
            let block_bytes = k_groups * 64;
            let w_base = w_q.weights.as_slice().as_ptr();
            let ws_base = w_q.w_scale.as_slice().as_ptr();
            let wc_base = w_q.w_sum_scaled.as_slice().as_ptr();
            let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
            let x_base = x_u7.as_ptr();
            let out_f32 = out.as_mut_ptr();

            unsafe {
                let mut ob = 0usize;
                // B=1 fast path: 1x128 (8 ZMM accs, 2x fewer X reads).
                if n == 1 {
                    let xs = _mm512_set1_ps(x_scales[0]);
                    let xm = _mm512_set1_ps(x_mins[0]);
                    let xp = x_base;
                    while ob + 8 <= o_blocks && (ob + 8) * 16 <= d_out {
                        let col = ob * 16;
                        let mut wp0 = w_base.add(ob * block_bytes);
                        let mut wp1 = wp0.add(block_bytes);
                        let mut wp2 = wp1.add(block_bytes);
                        let mut wp3 = wp2.add(block_bytes);
                        let mut wp4 = wp3.add(block_bytes);
                        let mut wp5 = wp4.add(block_bytes);
                        let mut wp6 = wp5.add(block_bytes);
                        let mut wp7 = wp6.add(block_bytes);
                        let z = _mm512_setzero_si512();
                        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                        let (mut a4, mut a5, mut a6, mut a7) = (z, z, z, z);
                        for kg in 0..k_groups {
                            let xv = _mm512_set1_epi32(core::ptr::read_unaligned(
                                xp.add(kg * 4).cast::<i32>(),
                            ));
                            a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_load_si512(wp0.cast()));
                            a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_load_si512(wp1.cast()));
                            a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_load_si512(wp2.cast()));
                            a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_load_si512(wp3.cast()));
                            a4 = _mm512_dpbusd_epi32(a4, xv, _mm512_load_si512(wp4.cast()));
                            a5 = _mm512_dpbusd_epi32(a5, xv, _mm512_load_si512(wp5.cast()));
                            a6 = _mm512_dpbusd_epi32(a6, xv, _mm512_load_si512(wp6.cast()));
                            a7 = _mm512_dpbusd_epi32(a7, xv, _mm512_load_si512(wp7.cast()));
                            wp0 = wp0.add(64);
                            wp1 = wp1.add(64);
                            wp2 = wp2.add(64);
                            wp3 = wp3.add(64);
                            wp4 = wp4.add(64);
                            wp5 = wp5.add(64);
                            wp6 = wp6.add(64);
                            wp7 = wp7.add(64);
                        }
                        let accs = [a0, a1, a2, a3, a4, a5, a6, a7];
                        for (j, acc) in accs.into_iter().enumerate() {
                            let c = col + j * 16;
                            let bp = if b_base.is_null() { core::ptr::null() } else { b_base.add(c) };
                            store_dequant_16::<ADD_RESIDUAL>(
                                acc,
                                xs,
                                xm,
                                _mm512_loadu_ps(ws_base.add(c)),
                                _mm512_loadu_ps(wc_base.add(c)),
                                bp,
                                out_f32.add(c),
                                16,
                            );
                        }
                        ob += 8;
                    }
                }

                // 4-block (64-col) tiles: 6x64 / 4x64 / 1x64.
                while ob + 4 <= o_blocks && (ob + 4) * 16 <= d_out {
                    let col = ob * 16;
                    let wb0 = w_base.add(ob * block_bytes);
                    let wb1 = wb0.add(block_bytes);
                    let wb2 = wb1.add(block_bytes);
                    let wb3 = wb2.add(block_bytes);
                    let ws0 = _mm512_loadu_ps(ws_base.add(col));
                    let ws1 = _mm512_loadu_ps(ws_base.add(col + 16));
                    let ws2 = _mm512_loadu_ps(ws_base.add(col + 32));
                    let ws3 = _mm512_loadu_ps(ws_base.add(col + 48));
                    let wc0 = _mm512_loadu_ps(wc_base.add(col));
                    let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));
                    let wc2 = _mm512_loadu_ps(wc_base.add(col + 32));
                    let wc3 = _mm512_loadu_ps(wc_base.add(col + 48));
                    let bp0 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    let bp1 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 16) };
                    let bp2 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 32) };
                    let bp3 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 48) };

                    let mut row = 0usize;
                    while row + 4 <= n {
                        let z = _mm512_setzero_si512();
                        let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
                        let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
                        let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
                        let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);
                        let xp0 = x_base.add(row * k_pad4);
                        let xp1 = x_base.add((row + 1) * k_pad4);
                        let xp2 = x_base.add((row + 2) * k_pad4);
                        let xp3 = x_base.add((row + 3) * k_pad4);
                        let (mut wp0, mut wp1, mut wp2, mut wp3) = (wb0, wb1, wb2, wb3);
                        for kg in 0..k_groups {
                            let w0 = _mm512_load_si512(wp0.cast());
                            let w1 = _mm512_load_si512(wp1.cast());
                            let w2 = _mm512_load_si512(wp2.cast());
                            let w3 = _mm512_load_si512(wp3.cast());
                            let off = kg * 4;
                            let x0 = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(off).cast::<i32>()));
                            a00 = _mm512_dpbusd_epi32(a00, x0, w0);
                            a01 = _mm512_dpbusd_epi32(a01, x0, w1);
                            a02 = _mm512_dpbusd_epi32(a02, x0, w2);
                            a03 = _mm512_dpbusd_epi32(a03, x0, w3);
                            let x1 = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(off).cast::<i32>()));
                            a10 = _mm512_dpbusd_epi32(a10, x1, w0);
                            a11 = _mm512_dpbusd_epi32(a11, x1, w1);
                            a12 = _mm512_dpbusd_epi32(a12, x1, w2);
                            a13 = _mm512_dpbusd_epi32(a13, x1, w3);
                            let x2 = _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(off).cast::<i32>()));
                            a20 = _mm512_dpbusd_epi32(a20, x2, w0);
                            a21 = _mm512_dpbusd_epi32(a21, x2, w1);
                            a22 = _mm512_dpbusd_epi32(a22, x2, w2);
                            a23 = _mm512_dpbusd_epi32(a23, x2, w3);
                            let x3 = _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(off).cast::<i32>()));
                            a30 = _mm512_dpbusd_epi32(a30, x3, w0);
                            a31 = _mm512_dpbusd_epi32(a31, x3, w1);
                            a32 = _mm512_dpbusd_epi32(a32, x3, w2);
                            a33 = _mm512_dpbusd_epi32(a33, x3, w3);
                            wp0 = wp0.add(64);
                            wp1 = wp1.add(64);
                            wp2 = wp2.add(64);
                            wp3 = wp3.add(64);
                        }
                        for (r, r0, r1, r2, r3) in [
                            (row, a00, a01, a02, a03),
                            (row + 1, a10, a11, a12, a13),
                            (row + 2, a20, a21, a22, a23),
                            (row + 3, a30, a31, a32, a33),
                        ] {
                            let xs = _mm512_set1_ps(x_scales[r]);
                            let xm = _mm512_set1_ps(x_mins[r]);
                            let op = out_f32.add(r * d_out + col);
                            store_dequant_16::<ADD_RESIDUAL>(r0, xs, xm, ws0, wc0, bp0, op, 16);
                            store_dequant_16::<ADD_RESIDUAL>(r1, xs, xm, ws1, wc1, bp1, op.add(16), 16);
                            store_dequant_16::<ADD_RESIDUAL>(r2, xs, xm, ws2, wc2, bp2, op.add(32), 16);
                            store_dequant_16::<ADD_RESIDUAL>(r3, xs, xm, ws3, wc3, bp3, op.add(48), 16);
                        }
                        row += 4;
                    }
                    while row < n {
                        let z = _mm512_setzero_si512();
                        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                        let xp = x_base.add(row * k_pad4);
                        let (mut wp0, mut wp1, mut wp2, mut wp3) = (wb0, wb1, wb2, wb3);
                        for kg in 0..k_groups {
                            let xv = _mm512_set1_epi32(core::ptr::read_unaligned(
                                xp.add(kg * 4).cast::<i32>(),
                            ));
                            a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_load_si512(wp0.cast()));
                            a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_load_si512(wp1.cast()));
                            a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_load_si512(wp2.cast()));
                            a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_load_si512(wp3.cast()));
                            wp0 = wp0.add(64);
                            wp1 = wp1.add(64);
                            wp2 = wp2.add(64);
                            wp3 = wp3.add(64);
                        }
                        let xs = _mm512_set1_ps(x_scales[row]);
                        let xm = _mm512_set1_ps(x_mins[row]);
                        let op = out_f32.add(row * d_out + col);
                        store_dequant_16::<ADD_RESIDUAL>(a0, xs, xm, ws0, wc0, bp0, op, 16);
                        store_dequant_16::<ADD_RESIDUAL>(a1, xs, xm, ws1, wc1, bp1, op.add(16), 16);
                        store_dequant_16::<ADD_RESIDUAL>(a2, xs, xm, ws2, wc2, bp2, op.add(32), 16);
                        store_dequant_16::<ADD_RESIDUAL>(a3, xs, xm, ws3, wc3, bp3, op.add(48), 16);
                        row += 1;
                    }
                    ob += 4;
                }

                // Remaining 1-block (16-col) tails.
                while ob < o_blocks {
                    let col = ob * 16;
                    let valid = (d_out - col).min(16);
                    let wb = w_base.add(ob * block_bytes);
                    let ws = _mm512_loadu_ps(ws_base.add(col));
                    let wc = _mm512_loadu_ps(wc_base.add(col));
                    let bp = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    for row in 0..n {
                        let mut acc = _mm512_setzero_si512();
                        let xp = x_base.add(row * k_pad4);
                        let mut wp = wb;
                        for kg in 0..k_groups {
                            let xv = _mm512_set1_epi32(core::ptr::read_unaligned(
                                xp.add(kg * 4).cast::<i32>(),
                            ));
                            acc = _mm512_dpbusd_epi32(acc, xv, _mm512_load_si512(wp.cast()));
                            wp = wp.add(64);
                        }
                        store_dequant_16::<ADD_RESIDUAL>(
                            acc,
                            _mm512_set1_ps(x_scales[row]),
                            _mm512_set1_ps(x_mins[row]),
                            ws,
                            wc,
                            bp,
                            out_f32.add(row * d_out + col),
                            valid,
                        );
                    }
                    ob += 1;
                }
            }
        }

        /// Stockfish-NNUE NNZ-skipping AVX-512 VNNI W8/u7 kernel:
        /// Outer loop over 128-col / 64-col / 16-col weight tiles keeps touched cache lines hot
        /// in L1d/L2 across batch rows, while inner 2x-unrolled `vpdpbusd` visits ONLY non-zero
        /// 4-byte activation chunks.
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        pub(super) unsafe fn gemm_nnz<const ADD_RESIDUAL: bool>(
            n: usize,
            w_q: &PackedW8NnzMatrix,
            x_u7: &[u8],
            x_scales: &[f32],
            x_mins: &[f32],
            nnz_idx: &[u16],
            nnz_counts: &[usize],
            nnz_row_stride: usize,
            bias: Option<&[f32]>,
            out: &mut [f32],
        ) {
            let d_out = w_q.d_out;
            let k_pad4 = w_q.k_pad4;
            let k_groups = k_pad4 / 4;
            let o_blocks = w_q.o_pad16 / 16;
            let block_bytes = k_groups * 64;
            let w_base = w_q.weights.as_slice().as_ptr();
            let ws_base = w_q.w_scale.as_slice().as_ptr();
            let wc_base = w_q.w_sum_scaled.as_slice().as_ptr();
            let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
            let x_base = x_u7.as_ptr();
            let nnz_base = nnz_idx.as_ptr();
            let out_f32 = out.as_mut_ptr();

            unsafe {
                let mut ob = 0usize;
                // 8-block (128-col) tiles: 8 ZMM accs + 2x K-unroll hides indexed load latency.
                while ob + 8 <= o_blocks && (ob + 8) * 16 <= d_out {
                    let col = ob * 16;
                    let wb0 = w_base.add(ob * block_bytes);
                    let wb1 = wb0.add(block_bytes);
                    let wb2 = wb1.add(block_bytes);
                    let wb3 = wb2.add(block_bytes);
                    let wb4 = wb3.add(block_bytes);
                    let wb5 = wb4.add(block_bytes);
                    let wb6 = wb5.add(block_bytes);
                    let wb7 = wb6.add(block_bytes);

                    for r in 0..n {
                        let count = *nnz_counts.get_unchecked(r);
                        let z = _mm512_setzero_si512();
                        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                        let (mut a4, mut a5, mut a6, mut a7) = (z, z, z, z);

                        if count > 0 {
                            let xp = x_base.add(r * k_pad4);
                            let np = nnz_base.add(r * nnz_row_stride);
                            let mut t = 0usize;
                            while t + 2 <= count {
                                let kg0 = *np.add(t) as usize;
                                let kg1 = *np.add(t + 1) as usize;
                                let xv0 = _mm512_set1_epi32(core::ptr::read_unaligned(
                                    xp.add(kg0 * 4).cast::<i32>(),
                                ));
                                let xv1 = _mm512_set1_epi32(core::ptr::read_unaligned(
                                    xp.add(kg1 * 4).cast::<i32>(),
                                ));
                                let off0 = kg0 << 6;
                                let off1 = kg1 << 6;
                                a0 = _mm512_dpbusd_epi32(a0, xv0, _mm512_load_si512(wb0.add(off0).cast()));
                                a1 = _mm512_dpbusd_epi32(a1, xv0, _mm512_load_si512(wb1.add(off0).cast()));
                                a2 = _mm512_dpbusd_epi32(a2, xv0, _mm512_load_si512(wb2.add(off0).cast()));
                                a3 = _mm512_dpbusd_epi32(a3, xv0, _mm512_load_si512(wb3.add(off0).cast()));
                                a4 = _mm512_dpbusd_epi32(a4, xv0, _mm512_load_si512(wb4.add(off0).cast()));
                                a5 = _mm512_dpbusd_epi32(a5, xv0, _mm512_load_si512(wb5.add(off0).cast()));
                                a6 = _mm512_dpbusd_epi32(a6, xv0, _mm512_load_si512(wb6.add(off0).cast()));
                                a7 = _mm512_dpbusd_epi32(a7, xv0, _mm512_load_si512(wb7.add(off0).cast()));

                                a0 = _mm512_dpbusd_epi32(a0, xv1, _mm512_load_si512(wb0.add(off1).cast()));
                                a1 = _mm512_dpbusd_epi32(a1, xv1, _mm512_load_si512(wb1.add(off1).cast()));
                                a2 = _mm512_dpbusd_epi32(a2, xv1, _mm512_load_si512(wb2.add(off1).cast()));
                                a3 = _mm512_dpbusd_epi32(a3, xv1, _mm512_load_si512(wb3.add(off1).cast()));
                                a4 = _mm512_dpbusd_epi32(a4, xv1, _mm512_load_si512(wb4.add(off1).cast()));
                                a5 = _mm512_dpbusd_epi32(a5, xv1, _mm512_load_si512(wb5.add(off1).cast()));
                                a6 = _mm512_dpbusd_epi32(a6, xv1, _mm512_load_si512(wb6.add(off1).cast()));
                                a7 = _mm512_dpbusd_epi32(a7, xv1, _mm512_load_si512(wb7.add(off1).cast()));
                                t += 2;
                            }
                            if t < count {
                                let kg = *np.add(t) as usize;
                                let xv = _mm512_set1_epi32(core::ptr::read_unaligned(
                                    xp.add(kg * 4).cast::<i32>(),
                                ));
                                let off = kg << 6;
                                a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_load_si512(wb0.add(off).cast()));
                                a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_load_si512(wb1.add(off).cast()));
                                a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_load_si512(wb2.add(off).cast()));
                                a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_load_si512(wb3.add(off).cast()));
                                a4 = _mm512_dpbusd_epi32(a4, xv, _mm512_load_si512(wb4.add(off).cast()));
                                a5 = _mm512_dpbusd_epi32(a5, xv, _mm512_load_si512(wb5.add(off).cast()));
                                a6 = _mm512_dpbusd_epi32(a6, xv, _mm512_load_si512(wb6.add(off).cast()));
                                a7 = _mm512_dpbusd_epi32(a7, xv, _mm512_load_si512(wb7.add(off).cast()));
                            }
                        }

                        let xs = _mm512_set1_ps(x_scales[r]);
                        let xm = _mm512_set1_ps(x_mins[r]);
                        let op = out_f32.add(r * d_out + col);
                        let accs = [a0, a1, a2, a3, a4, a5, a6, a7];
                        for (j, acc) in accs.into_iter().enumerate() {
                            let c = col + j * 16;
                            let bp = if b_base.is_null() { core::ptr::null() } else { b_base.add(c) };
                            store_dequant_16::<ADD_RESIDUAL>(
                                acc,
                                xs,
                                xm,
                                _mm512_loadu_ps(ws_base.add(c)),
                                _mm512_loadu_ps(wc_base.add(c)),
                                bp,
                                op.add(j * 16),
                                16,
                            );
                        }
                    }
                    ob += 8;
                }

                // 4-block (64-col) tile.
                while ob + 4 <= o_blocks && (ob + 4) * 16 <= d_out {
                    let col = ob * 16;
                    let wb0 = w_base.add(ob * block_bytes);
                    let wb1 = wb0.add(block_bytes);
                    let wb2 = wb1.add(block_bytes);
                    let wb3 = wb2.add(block_bytes);
                    let ws0 = _mm512_loadu_ps(ws_base.add(col));
                    let ws1 = _mm512_loadu_ps(ws_base.add(col + 16));
                    let ws2 = _mm512_loadu_ps(ws_base.add(col + 32));
                    let ws3 = _mm512_loadu_ps(ws_base.add(col + 48));
                    let wc0 = _mm512_loadu_ps(wc_base.add(col));
                    let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));
                    let wc2 = _mm512_loadu_ps(wc_base.add(col + 32));
                    let wc3 = _mm512_loadu_ps(wc_base.add(col + 48));
                    let bp0 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    let bp1 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 16) };
                    let bp2 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 32) };
                    let bp3 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 48) };

                    for r in 0..n {
                        let count = *nnz_counts.get_unchecked(r);
                        let z = _mm512_setzero_si512();
                        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                        if count > 0 {
                            let xp = x_base.add(r * k_pad4);
                            let np = nnz_base.add(r * nnz_row_stride);
                            for t in 0..count {
                                let kg = *np.add(t) as usize;
                                let xv = _mm512_set1_epi32(core::ptr::read_unaligned(
                                    xp.add(kg * 4).cast::<i32>(),
                                ));
                                let off = kg << 6;
                                a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_load_si512(wb0.add(off).cast()));
                                a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_load_si512(wb1.add(off).cast()));
                                a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_load_si512(wb2.add(off).cast()));
                                a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_load_si512(wb3.add(off).cast()));
                            }
                        }
                        let xs = _mm512_set1_ps(x_scales[r]);
                        let xm = _mm512_set1_ps(x_mins[r]);
                        let op = out_f32.add(r * d_out + col);
                        store_dequant_16::<ADD_RESIDUAL>(a0, xs, xm, ws0, wc0, bp0, op, 16);
                        store_dequant_16::<ADD_RESIDUAL>(a1, xs, xm, ws1, wc1, bp1, op.add(16), 16);
                        store_dequant_16::<ADD_RESIDUAL>(a2, xs, xm, ws2, wc2, bp2, op.add(32), 16);
                        store_dequant_16::<ADD_RESIDUAL>(a3, xs, xm, ws3, wc3, bp3, op.add(48), 16);
                    }
                    ob += 4;
                }

                // Remaining 1-block (16-col) tails.
                while ob < o_blocks {
                    let col = ob * 16;
                    let valid = (d_out - col).min(16);
                    let wb = w_base.add(ob * block_bytes);
                    let ws = _mm512_loadu_ps(ws_base.add(col));
                    let wc = _mm512_loadu_ps(wc_base.add(col));
                    let bp = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    for r in 0..n {
                        let count = *nnz_counts.get_unchecked(r);
                        let mut acc = _mm512_setzero_si512();
                        if count > 0 {
                            let xp = x_base.add(r * k_pad4);
                            let np = nnz_base.add(r * nnz_row_stride);
                            for t in 0..count {
                                let kg = *np.add(t) as usize;
                                let xv = _mm512_set1_epi32(core::ptr::read_unaligned(
                                    xp.add(kg * 4).cast::<i32>(),
                                ));
                                acc = _mm512_dpbusd_epi32(acc, xv, _mm512_load_si512(wb.add(kg << 6).cast()));
                            }
                        }
                        store_dequant_16::<ADD_RESIDUAL>(
                            acc,
                            _mm512_set1_ps(x_scales[r]),
                            _mm512_set1_ps(x_mins[r]),
                            ws,
                            wc,
                            bp,
                            out_f32.add(r * d_out + col),
                            valid,
                        );
                    }
                    ob += 1;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // W8 AVX-VNNI (256-bit VEX) dense + NNZ kernels
    // -----------------------------------------------------------------------

    #[cfg(target_arch = "x86_64")]
    mod w8_avx_vnni {
        use super::*;

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        #[target_feature(enable = "avx2,fma,avxvnni")]
        unsafe fn store_dequant_8<const ADD_RESIDUAL: bool>(
            acc: __m256i,
            xs: __m256,
            xm: __m256,
            ws: __m256,
            wc: __m256,
            bias_ptr: *const f32,
            dst: *mut f32,
            valid: usize,
        ) {
            let f = _mm256_cvtepi32_ps(acc);
            let mut y = _mm256_fmadd_ps(f, _mm256_mul_ps(xs, ws), _mm256_mul_ps(xm, wc));
            unsafe {
                if valid >= 8 {
                    if !bias_ptr.is_null() {
                        y = _mm256_add_ps(y, _mm256_loadu_ps(bias_ptr));
                    }
                    if ADD_RESIDUAL {
                        y = _mm256_add_ps(_mm256_loadu_ps(dst), y);
                    }
                    _mm256_storeu_ps(dst, y);
                } else {
                    let mut tmp = [0.0f32; 8];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), y);
                    if !bias_ptr.is_null() {
                        for (i, slot) in tmp.iter_mut().enumerate().take(valid) {
                            *slot += *bias_ptr.add(i);
                        }
                    }
                    if ADD_RESIDUAL {
                        for (i, &val) in tmp.iter().enumerate().take(valid) {
                            *dst.add(i) += val;
                        }
                    } else {
                        core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid);
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma,avxvnni")]
        pub(super) unsafe fn gemm_dense<const ADD_RESIDUAL: bool>(
            n: usize,
            w_q: &PackedW8NnzMatrix,
            x_u7: &[u8],
            x_scales: &[f32],
            x_mins: &[f32],
            bias: Option<&[f32]>,
            out: &mut [f32],
        ) {
            let d_out = w_q.d_out;
            let k_pad4 = w_q.k_pad4;
            let k_groups = k_pad4 / 4;
            let o_blocks = w_q.o_pad16 / 16;
            let block_bytes = k_groups * 64;
            let w_base = w_q.weights.as_slice().as_ptr();
            let ws_base = w_q.w_scale.as_slice().as_ptr();
            let wc_base = w_q.w_sum_scaled.as_slice().as_ptr();
            let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
            let x_base = x_u7.as_ptr();
            let out_f32 = out.as_mut_ptr();

            assert!(
                x_scales.len() >= n && x_mins.len() >= n,
                "w8_avx_vnni::gemm_dense: x_scales/x_mins shorter than n"
            );

            unsafe {
                let mut ob = 0usize;
                macro_rules! store_full_blk {
                    ($al:expr, $ah:expr, $xs:expr, $xm:expr, $c:expr, $op:expr) => {{
                        let c = $c;
                        let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(c) };
                        let bp_hi = if b_base.is_null() {
                            core::ptr::null()
                        } else {
                            b_base.add(c + 8)
                        };
                        store_dequant_8::<ADD_RESIDUAL>(
                            $al,
                            $xs,
                            $xm,
                            _mm256_loadu_ps(ws_base.add(c)),
                            _mm256_loadu_ps(wc_base.add(c)),
                            bp_lo,
                            $op,
                            8,
                        );
                        store_dequant_8::<ADD_RESIDUAL>(
                            $ah,
                            $xs,
                            $xm,
                            _mm256_loadu_ps(ws_base.add(c + 8)),
                            _mm256_loadu_ps(wc_base.add(c + 8)),
                            bp_hi,
                            $op.add(8),
                            8,
                        );
                    }};
                }

                // B=1 fast path: 1x64 (8 YMM accs) and 1x32 (4 YMM accs), sharing X broadcast.
                if n == 1 {
                    let xs = _mm256_set1_ps(*x_scales.get_unchecked(0));
                    let xm = _mm256_set1_ps(*x_mins.get_unchecked(0));
                    let xp = x_base;
                    while ob + 4 <= o_blocks && (ob + 4) * 16 <= d_out {
                        let col = ob * 16;
                        let mut wp0 = w_base.add(ob * block_bytes);
                        let mut wp1 = wp0.add(block_bytes);
                        let mut wp2 = wp1.add(block_bytes);
                        let mut wp3 = wp2.add(block_bytes);
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        let (mut a2l, mut a2h) = (z, z);
                        let (mut a3l, mut a3h) = (z, z);
                        for kg in 0..k_groups {
                            let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp.add(kg * 4).cast::<i32>(),
                            ));
                            a0l = _mm256_dpbusd_avx_epi32(a0l, xv, _mm256_loadu_si256(wp0.cast()));
                            a0h = _mm256_dpbusd_avx_epi32(a0h, xv, _mm256_loadu_si256(wp0.add(32).cast()));
                            a1l = _mm256_dpbusd_avx_epi32(a1l, xv, _mm256_loadu_si256(wp1.cast()));
                            a1h = _mm256_dpbusd_avx_epi32(a1h, xv, _mm256_loadu_si256(wp1.add(32).cast()));
                            a2l = _mm256_dpbusd_avx_epi32(a2l, xv, _mm256_loadu_si256(wp2.cast()));
                            a2h = _mm256_dpbusd_avx_epi32(a2h, xv, _mm256_loadu_si256(wp2.add(32).cast()));
                            a3l = _mm256_dpbusd_avx_epi32(a3l, xv, _mm256_loadu_si256(wp3.cast()));
                            a3h = _mm256_dpbusd_avx_epi32(a3h, xv, _mm256_loadu_si256(wp3.add(32).cast()));
                            wp0 = wp0.add(64);
                            wp1 = wp1.add(64);
                            wp2 = wp2.add(64);
                            wp3 = wp3.add(64);
                        }
                        store_full_blk!(a0l, a0h, xs, xm, col, out_f32.add(col));
                        store_full_blk!(a1l, a1h, xs, xm, col + 16, out_f32.add(col + 16));
                        store_full_blk!(a2l, a2h, xs, xm, col + 32, out_f32.add(col + 32));
                        store_full_blk!(a3l, a3h, xs, xm, col + 48, out_f32.add(col + 48));
                        ob += 4;
                    }
                    if ob + 2 <= o_blocks && (ob + 2) * 16 <= d_out {
                        let col = ob * 16;
                        let mut wp0 = w_base.add(ob * block_bytes);
                        let mut wp1 = wp0.add(block_bytes);
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        for kg in 0..k_groups {
                            let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp.add(kg * 4).cast::<i32>(),
                            ));
                            a0l = _mm256_dpbusd_avx_epi32(a0l, xv, _mm256_loadu_si256(wp0.cast()));
                            a0h = _mm256_dpbusd_avx_epi32(a0h, xv, _mm256_loadu_si256(wp0.add(32).cast()));
                            a1l = _mm256_dpbusd_avx_epi32(a1l, xv, _mm256_loadu_si256(wp1.cast()));
                            a1h = _mm256_dpbusd_avx_epi32(a1h, xv, _mm256_loadu_si256(wp1.add(32).cast()));
                            wp0 = wp0.add(64);
                            wp1 = wp1.add(64);
                        }
                        store_full_blk!(a0l, a0h, xs, xm, col, out_f32.add(col));
                        store_full_blk!(a1l, a1h, xs, xm, col + 16, out_f32.add(col + 16));
                        ob += 2;
                    }
                }

                // Full 16-col blocks: 4x16 / 2x16 / 1x16 row-blocked microkernels (0 stack spills,
                // compile-time valid=8 eliminates cold memcpy/vzeroupper from hot loop).
                while ob < o_blocks && (ob + 1) * 16 <= d_out {
                    let col = ob * 16;
                    let wb = w_base.add(ob * block_bytes);
                    let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    let bp_hi = if b_base.is_null() {
                        core::ptr::null()
                    } else {
                        b_base.add(col + 8)
                    };
                    macro_rules! store_row_full {
                        ($rr:expr, $al:expr, $ah:expr, $ws_lo:expr, $ws_hi:expr, $wc_lo:expr, $wc_hi:expr) => {{
                            let rr = $rr;
                            let xs = _mm256_set1_ps(*x_scales.get_unchecked(rr));
                            let xm = _mm256_set1_ps(*x_mins.get_unchecked(rr));
                            let op = out_f32.add(rr * d_out + col);
                            store_dequant_8::<ADD_RESIDUAL>(
                                $al, xs, xm, $ws_lo, $wc_lo, bp_lo, op, 8,
                            );
                            store_dequant_8::<ADD_RESIDUAL>(
                                $ah,
                                xs,
                                xm,
                                $ws_hi,
                                $wc_hi,
                                bp_hi,
                                op.add(8),
                                8,
                            );
                        }};
                    }
                    let mut r = 0usize;
                    while r + 4 <= n {
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        let (mut a2l, mut a2h) = (z, z);
                        let (mut a3l, mut a3h) = (z, z);
                        let xp0 = x_base.add(r * k_pad4);
                        let xp1 = x_base.add((r + 1) * k_pad4);
                        let xp2 = x_base.add((r + 2) * k_pad4);
                        let xp3 = x_base.add((r + 3) * k_pad4);
                        let mut wp = wb;
                        for kg in 0..k_groups {
                            let w_lo = _mm256_loadu_si256(wp.cast());
                            let w_hi = _mm256_loadu_si256(wp.add(32).cast());
                            let off = kg * 4;
                            let x0 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp0.add(off).cast::<i32>(),
                            ));
                            a0l = _mm256_dpbusd_avx_epi32(a0l, x0, w_lo);
                            a0h = _mm256_dpbusd_avx_epi32(a0h, x0, w_hi);
                            let x1 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp1.add(off).cast::<i32>(),
                            ));
                            a1l = _mm256_dpbusd_avx_epi32(a1l, x1, w_lo);
                            a1h = _mm256_dpbusd_avx_epi32(a1h, x1, w_hi);
                            let x2 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp2.add(off).cast::<i32>(),
                            ));
                            a2l = _mm256_dpbusd_avx_epi32(a2l, x2, w_lo);
                            a2h = _mm256_dpbusd_avx_epi32(a2h, x2, w_hi);
                            let x3 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp3.add(off).cast::<i32>(),
                            ));
                            a3l = _mm256_dpbusd_avx_epi32(a3l, x3, w_lo);
                            a3h = _mm256_dpbusd_avx_epi32(a3h, x3, w_hi);
                            wp = wp.add(64);
                        }
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        store_row_full!(r, a0l, a0h, ws_lo, ws_hi, wc_lo, wc_hi);
                        store_row_full!(r + 1, a1l, a1h, ws_lo, ws_hi, wc_lo, wc_hi);
                        store_row_full!(r + 2, a2l, a2h, ws_lo, ws_hi, wc_lo, wc_hi);
                        store_row_full!(r + 3, a3l, a3h, ws_lo, ws_hi, wc_lo, wc_hi);
                        r += 4;
                    }
                    if r + 2 <= n {
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        let xp0 = x_base.add(r * k_pad4);
                        let xp1 = x_base.add((r + 1) * k_pad4);
                        let mut wp = wb;
                        for kg in 0..k_groups {
                            let w_lo = _mm256_loadu_si256(wp.cast());
                            let w_hi = _mm256_loadu_si256(wp.add(32).cast());
                            let off = kg * 4;
                            let x0 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp0.add(off).cast::<i32>(),
                            ));
                            a0l = _mm256_dpbusd_avx_epi32(a0l, x0, w_lo);
                            a0h = _mm256_dpbusd_avx_epi32(a0h, x0, w_hi);
                            let x1 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp1.add(off).cast::<i32>(),
                            ));
                            a1l = _mm256_dpbusd_avx_epi32(a1l, x1, w_lo);
                            a1h = _mm256_dpbusd_avx_epi32(a1h, x1, w_hi);
                            wp = wp.add(64);
                        }
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        store_row_full!(r, a0l, a0h, ws_lo, ws_hi, wc_lo, wc_hi);
                        store_row_full!(r + 1, a1l, a1h, ws_lo, ws_hi, wc_lo, wc_hi);
                        r += 2;
                    }
                    if r < n {
                        let mut alo = _mm256_setzero_si256();
                        let mut ahi = _mm256_setzero_si256();
                        let xp = x_base.add(r * k_pad4);
                        let mut wp = wb;
                        for kg in 0..k_groups {
                            let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp.add(kg * 4).cast::<i32>(),
                            ));
                            alo = _mm256_dpbusd_avx_epi32(alo, xv, _mm256_loadu_si256(wp.cast()));
                            ahi = _mm256_dpbusd_avx_epi32(ahi, xv, _mm256_loadu_si256(wp.add(32).cast()));
                            wp = wp.add(64);
                        }
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        store_row_full!(r, alo, ahi, ws_lo, ws_hi, wc_lo, wc_hi);
                    }
                    ob += 1;
                }

                // Optional partial tail block (valid < 16).
                if ob < o_blocks {
                    let col = ob * 16;
                    let valid = d_out - col;
                    let v_lo = valid.min(8);
                    let v_hi = valid.saturating_sub(8);
                    let wb = w_base.add(ob * block_bytes);
                    let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    let bp_hi = if b_base.is_null() || v_hi == 0 {
                        core::ptr::null()
                    } else {
                        b_base.add(col + 8)
                    };
                    for r in 0..n {
                        let mut alo = _mm256_setzero_si256();
                        let mut ahi = _mm256_setzero_si256();
                        let xp = x_base.add(r * k_pad4);
                        let mut wp = wb;
                        for kg in 0..k_groups {
                            let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp.add(kg * 4).cast::<i32>(),
                            ));
                            alo = _mm256_dpbusd_avx_epi32(alo, xv, _mm256_loadu_si256(wp.cast()));
                            ahi = _mm256_dpbusd_avx_epi32(ahi, xv, _mm256_loadu_si256(wp.add(32).cast()));
                            wp = wp.add(64);
                        }
                        let xs = _mm256_set1_ps(*x_scales.get_unchecked(r));
                        let xm = _mm256_set1_ps(*x_mins.get_unchecked(r));
                        let op = out_f32.add(r * d_out + col);
                        store_dequant_8::<ADD_RESIDUAL>(
                            alo,
                            xs,
                            xm,
                            _mm256_loadu_ps(ws_base.add(col)),
                            _mm256_loadu_ps(wc_base.add(col)),
                            bp_lo,
                            op,
                            v_lo,
                        );
                        if v_hi > 0 {
                            store_dequant_8::<ADD_RESIDUAL>(
                                ahi,
                                xs,
                                xm,
                                _mm256_loadu_ps(ws_base.add(col + 8)),
                                _mm256_loadu_ps(wc_base.add(col + 8)),
                                bp_hi,
                                op.add(8),
                                v_hi,
                            );
                        }
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma,avxvnni")]
        pub(super) unsafe fn gemm_nnz<const ADD_RESIDUAL: bool>(
            n: usize,
            w_q: &PackedW8NnzMatrix,
            x_u7: &[u8],
            x_scales: &[f32],
            x_mins: &[f32],
            nnz_idx: &[u16],
            nnz_counts: &[usize],
            nnz_row_stride: usize,
            bias: Option<&[f32]>,
            out: &mut [f32],
        ) {
            let d_out = w_q.d_out;
            let k_pad4 = w_q.k_pad4;
            let k_groups = k_pad4 / 4;
            let o_blocks = w_q.o_pad16 / 16;
            let block_bytes = k_groups * 64;
            let w_base = w_q.weights.as_slice().as_ptr();
            let ws_base = w_q.w_scale.as_slice().as_ptr();
            let wc_base = w_q.w_sum_scaled.as_slice().as_ptr();
            let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
            let x_base = x_u7.as_ptr();
            let nnz_base = nnz_idx.as_ptr();
            let out_f32 = out.as_mut_ptr();
            assert!(
                x_scales.len() >= n && x_mins.len() >= n,
                "w8_avx_vnni::gemm_nnz: x_scales/x_mins shorter than n"
            );

            unsafe {
                macro_rules! store_full_blk {
                    ($al:expr, $ah:expr, $xs:expr, $xm:expr, $c:expr, $op:expr) => {{
                        let c = $c;
                        let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(c) };
                        let bp_hi = if b_base.is_null() {
                            core::ptr::null()
                        } else {
                            b_base.add(c + 8)
                        };
                        store_dequant_8::<ADD_RESIDUAL>(
                            $al,
                            $xs,
                            $xm,
                            _mm256_loadu_ps(ws_base.add(c)),
                            _mm256_loadu_ps(wc_base.add(c)),
                            bp_lo,
                            $op,
                            8,
                        );
                        store_dequant_8::<ADD_RESIDUAL>(
                            $ah,
                            $xs,
                            $xm,
                            _mm256_loadu_ps(ws_base.add(c + 8)),
                            _mm256_loadu_ps(wc_base.add(c + 8)),
                            bp_hi,
                            $op.add(8),
                            8,
                        );
                    }};
                }

                let mut ob = 0usize;
                // 4-block (64-col) output tile: shares kg lookup & X broadcast across 64 outputs.
                while ob + 4 <= o_blocks && (ob + 4) * 16 <= d_out {
                    let col = ob * 16;
                    let wb0 = w_base.add(ob * block_bytes);
                    let wb1 = wb0.add(block_bytes);
                    let wb2 = wb1.add(block_bytes);
                    let wb3 = wb2.add(block_bytes);
                    for r in 0..n {
                        let count = *nnz_counts.get_unchecked(r);
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        let (mut a2l, mut a2h) = (z, z);
                        let (mut a3l, mut a3h) = (z, z);
                        if count > 0 {
                            let xp = x_base.add(r * k_pad4);
                            let np = nnz_base.add(r * nnz_row_stride);
                            for t in 0..count {
                                let kg = *np.add(t) as usize;
                                let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                    xp.add(kg * 4).cast::<i32>(),
                                ));
                                let off = kg << 6;
                                a0l = _mm256_dpbusd_avx_epi32(a0l, xv, _mm256_loadu_si256(wb0.add(off).cast()));
                                a0h = _mm256_dpbusd_avx_epi32(a0h, xv, _mm256_loadu_si256(wb0.add(off + 32).cast()));
                                a1l = _mm256_dpbusd_avx_epi32(a1l, xv, _mm256_loadu_si256(wb1.add(off).cast()));
                                a1h = _mm256_dpbusd_avx_epi32(a1h, xv, _mm256_loadu_si256(wb1.add(off + 32).cast()));
                                a2l = _mm256_dpbusd_avx_epi32(a2l, xv, _mm256_loadu_si256(wb2.add(off).cast()));
                                a2h = _mm256_dpbusd_avx_epi32(a2h, xv, _mm256_loadu_si256(wb2.add(off + 32).cast()));
                                a3l = _mm256_dpbusd_avx_epi32(a3l, xv, _mm256_loadu_si256(wb3.add(off).cast()));
                                a3h = _mm256_dpbusd_avx_epi32(a3h, xv, _mm256_loadu_si256(wb3.add(off + 32).cast()));
                            }
                        }
                        let xs = _mm256_set1_ps(*x_scales.get_unchecked(r));
                        let xm = _mm256_set1_ps(*x_mins.get_unchecked(r));
                        let op = out_f32.add(r * d_out + col);
                        store_full_blk!(a0l, a0h, xs, xm, col, op);
                        store_full_blk!(a1l, a1h, xs, xm, col + 16, op.add(16));
                        store_full_blk!(a2l, a2h, xs, xm, col + 32, op.add(32));
                        store_full_blk!(a3l, a3h, xs, xm, col + 48, op.add(48));
                    }
                    ob += 4;
                }
                // 2-block (32-col) tile.
                if ob + 2 <= o_blocks && (ob + 2) * 16 <= d_out {
                    let col = ob * 16;
                    let wb0 = w_base.add(ob * block_bytes);
                    let wb1 = wb0.add(block_bytes);
                    for r in 0..n {
                        let count = *nnz_counts.get_unchecked(r);
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        if count > 0 {
                            let xp = x_base.add(r * k_pad4);
                            let np = nnz_base.add(r * nnz_row_stride);
                            for t in 0..count {
                                let kg = *np.add(t) as usize;
                                let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                    xp.add(kg * 4).cast::<i32>(),
                                ));
                                let off = kg << 6;
                                a0l = _mm256_dpbusd_avx_epi32(a0l, xv, _mm256_loadu_si256(wb0.add(off).cast()));
                                a0h = _mm256_dpbusd_avx_epi32(a0h, xv, _mm256_loadu_si256(wb0.add(off + 32).cast()));
                                a1l = _mm256_dpbusd_avx_epi32(a1l, xv, _mm256_loadu_si256(wb1.add(off).cast()));
                                a1h = _mm256_dpbusd_avx_epi32(a1h, xv, _mm256_loadu_si256(wb1.add(off + 32).cast()));
                            }
                        }
                        let xs = _mm256_set1_ps(*x_scales.get_unchecked(r));
                        let xm = _mm256_set1_ps(*x_mins.get_unchecked(r));
                        let op = out_f32.add(r * d_out + col);
                        store_full_blk!(a0l, a0h, xs, xm, col, op);
                        store_full_blk!(a1l, a1h, xs, xm, col + 16, op.add(16));
                    }
                    ob += 2;
                }
                while ob < o_blocks {
                    let col = ob * 16;
                    let valid = (d_out - col).min(16);
                    let v_lo = valid.min(8);
                    let v_hi = valid.saturating_sub(8);
                    let wb = w_base.add(ob * block_bytes);
                    let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    let bp_hi = if b_base.is_null() || v_hi == 0 {
                        core::ptr::null()
                    } else {
                        b_base.add(col + 8)
                    };
                    for r in 0..n {
                        let count = *nnz_counts.get_unchecked(r);
                        let mut alo = _mm256_setzero_si256();
                        let mut ahi = _mm256_setzero_si256();
                        if count > 0 {
                            let xp = x_base.add(r * k_pad4);
                            let np = nnz_base.add(r * nnz_row_stride);
                            for t in 0..count {
                                let kg = *np.add(t) as usize;
                                let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                    xp.add(kg * 4).cast::<i32>(),
                                ));
                                let wp = wb.add(kg << 6);
                                alo = _mm256_dpbusd_avx_epi32(alo, xv, _mm256_loadu_si256(wp.cast()));
                                ahi = _mm256_dpbusd_avx_epi32(ahi, xv, _mm256_loadu_si256(wp.add(32).cast()));
                            }
                        }
                        let xs = _mm256_set1_ps(*x_scales.get_unchecked(r));
                        let xm = _mm256_set1_ps(*x_mins.get_unchecked(r));
                        let op = out_f32.add(r * d_out + col);
                        store_dequant_8::<ADD_RESIDUAL>(
                            alo,
                            xs,
                            xm,
                            _mm256_loadu_ps(ws_base.add(col)),
                            _mm256_loadu_ps(wc_base.add(col)),
                            bp_lo,
                            op,
                            v_lo,
                        );
                        if v_hi > 0 {
                            store_dequant_8::<ADD_RESIDUAL>(
                                ahi,
                                xs,
                                xm,
                                _mm256_loadu_ps(ws_base.add(col + 8)),
                                _mm256_loadu_ps(wc_base.add(col + 8)),
                                bp_hi,
                                op.add(8),
                                v_hi,
                            );
                        }
                    }
                    ob += 1;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // W8 AVX2 (zero-saturation u7) dense + NNZ kernels
    // -----------------------------------------------------------------------

    #[cfg(target_arch = "x86_64")]
    mod w8_avx2 {
        use super::*;

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_dequant_8<const ADD_RESIDUAL: bool>(
            acc: __m256i,
            xs: __m256,
            xm: __m256,
            ws: __m256,
            wc: __m256,
            bias_ptr: *const f32,
            dst: *mut f32,
            valid: usize,
        ) {
            let f = _mm256_cvtepi32_ps(acc);
            let mut y = _mm256_fmadd_ps(f, _mm256_mul_ps(xs, ws), _mm256_mul_ps(xm, wc));
            unsafe {
                if valid >= 8 {
                    if !bias_ptr.is_null() {
                        y = _mm256_add_ps(y, _mm256_loadu_ps(bias_ptr));
                    }
                    if ADD_RESIDUAL {
                        y = _mm256_add_ps(_mm256_loadu_ps(dst), y);
                    }
                    _mm256_storeu_ps(dst, y);
                } else {
                    let mut tmp = [0.0f32; 8];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), y);
                    if !bias_ptr.is_null() {
                        for (i, slot) in tmp.iter_mut().enumerate().take(valid) {
                            *slot += *bias_ptr.add(i);
                        }
                    }
                    if ADD_RESIDUAL {
                        for (i, &val) in tmp.iter().enumerate().take(valid) {
                            *dst.add(i) += val;
                        }
                    } else {
                        core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid);
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn gemm_dense<const ADD_RESIDUAL: bool>(
            n: usize,
            w_q: &PackedW8NnzMatrix,
            x_u7: &[u8],
            x_scales: &[f32],
            x_mins: &[f32],
            bias: Option<&[f32]>,
            out: &mut [f32],
        ) {
            let d_out = w_q.d_out;
            let k_pad4 = w_q.k_pad4;
            let k_groups = k_pad4 / 4;
            let o_blocks = w_q.o_pad16 / 16;
            let block_bytes = k_groups * 64;
            let w_base = w_q.weights.as_slice().as_ptr();
            let ws_base = w_q.w_scale.as_slice().as_ptr();
            let wc_base = w_q.w_sum_scaled.as_slice().as_ptr();
            let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
            let x_base = x_u7.as_ptr();
            let out_f32 = out.as_mut_ptr();
            let ones16 = _mm256_set1_epi16(1);
            assert!(
                x_scales.len() >= n && x_mins.len() >= n,
                "w8_avx2::gemm_dense: x_scales/x_mins shorter than n"
            );

            unsafe {
                macro_rules! store_full_blk {
                    ($al:expr, $ah:expr, $xs:expr, $xm:expr, $c:expr, $op:expr) => {{
                        let c = $c;
                        let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(c) };
                        let bp_hi = if b_base.is_null() {
                            core::ptr::null()
                        } else {
                            b_base.add(c + 8)
                        };
                        store_dequant_8::<ADD_RESIDUAL>(
                            $al,
                            $xs,
                            $xm,
                            _mm256_loadu_ps(ws_base.add(c)),
                            _mm256_loadu_ps(wc_base.add(c)),
                            bp_lo,
                            $op,
                            8,
                        );
                        store_dequant_8::<ADD_RESIDUAL>(
                            $ah,
                            $xs,
                            $xm,
                            _mm256_loadu_ps(ws_base.add(c + 8)),
                            _mm256_loadu_ps(wc_base.add(c + 8)),
                            bp_hi,
                            $op.add(8),
                            8,
                        );
                    }};
                }

                let mut ob = 0usize;
                // B=1 fast path: 1x64 (8 YMM accs) and 1x32 (4 YMM accs) share X broadcast.
                // Exact u7*i8 safety: each vpmaddubsw (max 127*127*2 = 32_258 <= i16::MAX) is
                // immediately widened to i32 via vpmaddwd(_, ones16).
                if n == 1 {
                    let xs = _mm256_set1_ps(*x_scales.get_unchecked(0));
                    let xm = _mm256_set1_ps(*x_mins.get_unchecked(0));
                    let xp = x_base;
                    while ob + 4 <= o_blocks && (ob + 4) * 16 <= d_out {
                        let col = ob * 16;
                        let mut wp0 = w_base.add(ob * block_bytes);
                        let mut wp1 = wp0.add(block_bytes);
                        let mut wp2 = wp1.add(block_bytes);
                        let mut wp3 = wp2.add(block_bytes);
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        let (mut a2l, mut a2h) = (z, z);
                        let (mut a3l, mut a3h) = (z, z);
                        for kg in 0..k_groups {
                            let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp.add(kg * 4).cast::<i32>(),
                            ));
                            macro_rules! step16 {
                                ($al:ident, $ah:ident, $wp:ident) => {
                                    let pl = _mm256_maddubs_epi16(xv, _mm256_loadu_si256($wp.cast()));
                                    let ph = _mm256_maddubs_epi16(xv, _mm256_loadu_si256($wp.add(32).cast()));
                                    $al = _mm256_add_epi32($al, _mm256_madd_epi16(pl, ones16));
                                    $ah = _mm256_add_epi32($ah, _mm256_madd_epi16(ph, ones16));
                                    $wp = $wp.add(64);
                                };
                            }
                            step16!(a0l, a0h, wp0);
                            step16!(a1l, a1h, wp1);
                            step16!(a2l, a2h, wp2);
                            step16!(a3l, a3h, wp3);
                        }
                        store_full_blk!(a0l, a0h, xs, xm, col, out_f32.add(col));
                        store_full_blk!(a1l, a1h, xs, xm, col + 16, out_f32.add(col + 16));
                        store_full_blk!(a2l, a2h, xs, xm, col + 32, out_f32.add(col + 32));
                        store_full_blk!(a3l, a3h, xs, xm, col + 48, out_f32.add(col + 48));
                        ob += 4;
                    }
                    if ob + 2 <= o_blocks && (ob + 2) * 16 <= d_out {
                        let col = ob * 16;
                        let mut wp0 = w_base.add(ob * block_bytes);
                        let mut wp1 = wp0.add(block_bytes);
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        for kg in 0..k_groups {
                            let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp.add(kg * 4).cast::<i32>(),
                            ));
                            let p0l = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp0.cast()));
                            let p0h = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp0.add(32).cast()));
                            a0l = _mm256_add_epi32(a0l, _mm256_madd_epi16(p0l, ones16));
                            a0h = _mm256_add_epi32(a0h, _mm256_madd_epi16(p0h, ones16));
                            let p1l = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp1.cast()));
                            let p1h = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp1.add(32).cast()));
                            a1l = _mm256_add_epi32(a1l, _mm256_madd_epi16(p1l, ones16));
                            a1h = _mm256_add_epi32(a1h, _mm256_madd_epi16(p1h, ones16));
                            wp0 = wp0.add(64);
                            wp1 = wp1.add(64);
                        }
                        store_full_blk!(a0l, a0h, xs, xm, col, out_f32.add(col));
                        store_full_blk!(a1l, a1h, xs, xm, col + 16, out_f32.add(col + 16));
                        ob += 2;
                    }
                }

                // Full 16-col blocks: 4x16 / 2x16 / 1x16 AVX2 row-blocked microkernels.
                // 8 YMM accs + 1 ones16 + 2 weights + 1 x + 2 tmp = 14 YMMs live <= 16 (0 spills),
                // unrolled epilogue keeps accumulators in YMM registers with zero stack dumps.
                while ob < o_blocks && (ob + 1) * 16 <= d_out {
                    let col = ob * 16;
                    let wb = w_base.add(ob * block_bytes);
                    let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    let bp_hi = if b_base.is_null() {
                        core::ptr::null()
                    } else {
                        b_base.add(col + 8)
                    };
                    macro_rules! store_row_full {
                        ($rr:expr, $al:expr, $ah:expr, $ws_lo:expr, $ws_hi:expr, $wc_lo:expr, $wc_hi:expr) => {{
                            let rr = $rr;
                            let xs = _mm256_set1_ps(*x_scales.get_unchecked(rr));
                            let xm = _mm256_set1_ps(*x_mins.get_unchecked(rr));
                            let op = out_f32.add(rr * d_out + col);
                            store_dequant_8::<ADD_RESIDUAL>(
                                $al, xs, xm, $ws_lo, $wc_lo, bp_lo, op, 8,
                            );
                            store_dequant_8::<ADD_RESIDUAL>(
                                $ah,
                                xs,
                                xm,
                                $ws_hi,
                                $wc_hi,
                                bp_hi,
                                op.add(8),
                                8,
                            );
                        }};
                    }
                    let mut r = 0usize;
                    while r + 4 <= n {
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        let (mut a2l, mut a2h) = (z, z);
                        let (mut a3l, mut a3h) = (z, z);
                        let xp0 = x_base.add(r * k_pad4);
                        let xp1 = x_base.add((r + 1) * k_pad4);
                        let xp2 = x_base.add((r + 2) * k_pad4);
                        let xp3 = x_base.add((r + 3) * k_pad4);
                        let mut wp = wb;
                        for kg in 0..k_groups {
                            let w_lo = _mm256_loadu_si256(wp.cast());
                            let w_hi = _mm256_loadu_si256(wp.add(32).cast());
                            let off = kg * 4;

                            let x0 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp0.add(off).cast::<i32>(),
                            ));
                            let p0l = _mm256_maddubs_epi16(x0, w_lo);
                            let p0h = _mm256_maddubs_epi16(x0, w_hi);
                            a0l = _mm256_add_epi32(a0l, _mm256_madd_epi16(p0l, ones16));
                            a0h = _mm256_add_epi32(a0h, _mm256_madd_epi16(p0h, ones16));

                            let x1 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp1.add(off).cast::<i32>(),
                            ));
                            let p1l = _mm256_maddubs_epi16(x1, w_lo);
                            let p1h = _mm256_maddubs_epi16(x1, w_hi);
                            a1l = _mm256_add_epi32(a1l, _mm256_madd_epi16(p1l, ones16));
                            a1h = _mm256_add_epi32(a1h, _mm256_madd_epi16(p1h, ones16));

                            let x2 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp2.add(off).cast::<i32>(),
                            ));
                            let p2l = _mm256_maddubs_epi16(x2, w_lo);
                            let p2h = _mm256_maddubs_epi16(x2, w_hi);
                            a2l = _mm256_add_epi32(a2l, _mm256_madd_epi16(p2l, ones16));
                            a2h = _mm256_add_epi32(a2h, _mm256_madd_epi16(p2h, ones16));

                            let x3 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp3.add(off).cast::<i32>(),
                            ));
                            let p3l = _mm256_maddubs_epi16(x3, w_lo);
                            let p3h = _mm256_maddubs_epi16(x3, w_hi);
                            a3l = _mm256_add_epi32(a3l, _mm256_madd_epi16(p3l, ones16));
                            a3h = _mm256_add_epi32(a3h, _mm256_madd_epi16(p3h, ones16));

                            wp = wp.add(64);
                        }
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        store_row_full!(r, a0l, a0h, ws_lo, ws_hi, wc_lo, wc_hi);
                        store_row_full!(r + 1, a1l, a1h, ws_lo, ws_hi, wc_lo, wc_hi);
                        store_row_full!(r + 2, a2l, a2h, ws_lo, ws_hi, wc_lo, wc_hi);
                        store_row_full!(r + 3, a3l, a3h, ws_lo, ws_hi, wc_lo, wc_hi);
                        r += 4;
                    }
                    if r + 2 <= n {
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        let xp0 = x_base.add(r * k_pad4);
                        let xp1 = x_base.add((r + 1) * k_pad4);
                        let mut wp = wb;
                        for kg in 0..k_groups {
                            let w_lo = _mm256_loadu_si256(wp.cast());
                            let w_hi = _mm256_loadu_si256(wp.add(32).cast());
                            let off = kg * 4;

                            let x0 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp0.add(off).cast::<i32>(),
                            ));
                            let p0l = _mm256_maddubs_epi16(x0, w_lo);
                            let p0h = _mm256_maddubs_epi16(x0, w_hi);
                            a0l = _mm256_add_epi32(a0l, _mm256_madd_epi16(p0l, ones16));
                            a0h = _mm256_add_epi32(a0h, _mm256_madd_epi16(p0h, ones16));

                            let x1 = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp1.add(off).cast::<i32>(),
                            ));
                            let p1l = _mm256_maddubs_epi16(x1, w_lo);
                            let p1h = _mm256_maddubs_epi16(x1, w_hi);
                            a1l = _mm256_add_epi32(a1l, _mm256_madd_epi16(p1l, ones16));
                            a1h = _mm256_add_epi32(a1h, _mm256_madd_epi16(p1h, ones16));

                            wp = wp.add(64);
                        }
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        store_row_full!(r, a0l, a0h, ws_lo, ws_hi, wc_lo, wc_hi);
                        store_row_full!(r + 1, a1l, a1h, ws_lo, ws_hi, wc_lo, wc_hi);
                        r += 2;
                    }
                    if r < n {
                        let mut alo = _mm256_setzero_si256();
                        let mut ahi = _mm256_setzero_si256();
                        let xp = x_base.add(r * k_pad4);
                        let mut wp = wb;
                        for kg in 0..k_groups {
                            let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp.add(kg * 4).cast::<i32>(),
                            ));
                            let plo = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp.cast()));
                            let phi = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp.add(32).cast()));
                            alo = _mm256_add_epi32(alo, _mm256_madd_epi16(plo, ones16));
                            ahi = _mm256_add_epi32(ahi, _mm256_madd_epi16(phi, ones16));
                            wp = wp.add(64);
                        }
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        store_row_full!(r, alo, ahi, ws_lo, ws_hi, wc_lo, wc_hi);
                    }
                    ob += 1;
                }

                // Optional partial tail block (valid < 16).
                if ob < o_blocks {
                    let col = ob * 16;
                    let valid = d_out - col;
                    let v_lo = valid.min(8);
                    let v_hi = valid.saturating_sub(8);
                    let wb = w_base.add(ob * block_bytes);
                    let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    let bp_hi = if b_base.is_null() || v_hi == 0 {
                        core::ptr::null()
                    } else {
                        b_base.add(col + 8)
                    };
                    for r in 0..n {
                        let mut alo = _mm256_setzero_si256();
                        let mut ahi = _mm256_setzero_si256();
                        let xp = x_base.add(r * k_pad4);
                        let mut wp = wb;
                        for kg in 0..k_groups {
                            let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                xp.add(kg * 4).cast::<i32>(),
                            ));
                            let plo = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp.cast()));
                            let phi = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp.add(32).cast()));
                            alo = _mm256_add_epi32(alo, _mm256_madd_epi16(plo, ones16));
                            ahi = _mm256_add_epi32(ahi, _mm256_madd_epi16(phi, ones16));
                            wp = wp.add(64);
                        }
                        let xs = _mm256_set1_ps(*x_scales.get_unchecked(r));
                        let xm = _mm256_set1_ps(*x_mins.get_unchecked(r));
                        let op = out_f32.add(r * d_out + col);
                        store_dequant_8::<ADD_RESIDUAL>(
                            alo,
                            xs,
                            xm,
                            _mm256_loadu_ps(ws_base.add(col)),
                            _mm256_loadu_ps(wc_base.add(col)),
                            bp_lo,
                            op,
                            v_lo,
                        );
                        if v_hi > 0 {
                            store_dequant_8::<ADD_RESIDUAL>(
                                ahi,
                                xs,
                                xm,
                                _mm256_loadu_ps(ws_base.add(col + 8)),
                                _mm256_loadu_ps(wc_base.add(col + 8)),
                                bp_hi,
                                op.add(8),
                                v_hi,
                            );
                        }
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn gemm_nnz<const ADD_RESIDUAL: bool>(
            n: usize,
            w_q: &PackedW8NnzMatrix,
            x_u7: &[u8],
            x_scales: &[f32],
            x_mins: &[f32],
            nnz_idx: &[u16],
            nnz_counts: &[usize],
            nnz_row_stride: usize,
            bias: Option<&[f32]>,
            out: &mut [f32],
        ) {
            let d_out = w_q.d_out;
            let k_pad4 = w_q.k_pad4;
            let k_groups = k_pad4 / 4;
            let o_blocks = w_q.o_pad16 / 16;
            let block_bytes = k_groups * 64;
            let w_base = w_q.weights.as_slice().as_ptr();
            let ws_base = w_q.w_scale.as_slice().as_ptr();
            let wc_base = w_q.w_sum_scaled.as_slice().as_ptr();
            let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
            let x_base = x_u7.as_ptr();
            let nnz_base = nnz_idx.as_ptr();
            let out_f32 = out.as_mut_ptr();
            let ones16 = _mm256_set1_epi16(1);
            assert!(
                x_scales.len() >= n && x_mins.len() >= n,
                "w8_avx2::gemm_nnz: x_scales/x_mins shorter than n"
            );

            unsafe {
                macro_rules! store_full_blk {
                    ($al:expr, $ah:expr, $xs:expr, $xm:expr, $c:expr, $op:expr) => {{
                        let c = $c;
                        let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(c) };
                        let bp_hi = if b_base.is_null() {
                            core::ptr::null()
                        } else {
                            b_base.add(c + 8)
                        };
                        store_dequant_8::<ADD_RESIDUAL>(
                            $al,
                            $xs,
                            $xm,
                            _mm256_loadu_ps(ws_base.add(c)),
                            _mm256_loadu_ps(wc_base.add(c)),
                            bp_lo,
                            $op,
                            8,
                        );
                        store_dequant_8::<ADD_RESIDUAL>(
                            $ah,
                            $xs,
                            $xm,
                            _mm256_loadu_ps(ws_base.add(c + 8)),
                            _mm256_loadu_ps(wc_base.add(c + 8)),
                            bp_hi,
                            $op.add(8),
                            8,
                        );
                    }};
                }

                let mut ob = 0usize;
                // 4-block (64-col) output tile: 8 YMM accs + ones16 + xv + 2 tmp = 12 YMMs <= 16.
                // Shares kg lookup & activation broadcast across 64 outputs.
                while ob + 4 <= o_blocks && (ob + 4) * 16 <= d_out {
                    let col = ob * 16;
                    let wb0 = w_base.add(ob * block_bytes);
                    let wb1 = wb0.add(block_bytes);
                    let wb2 = wb1.add(block_bytes);
                    let wb3 = wb2.add(block_bytes);
                    for r in 0..n {
                        let count = *nnz_counts.get_unchecked(r);
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        let (mut a2l, mut a2h) = (z, z);
                        let (mut a3l, mut a3h) = (z, z);
                        if count > 0 {
                            let xp = x_base.add(r * k_pad4);
                            let np = nnz_base.add(r * nnz_row_stride);
                            for t in 0..count {
                                let kg = *np.add(t) as usize;
                                let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                    xp.add(kg * 4).cast::<i32>(),
                                ));
                                let off = kg << 6;
                                macro_rules! step16 {
                                    ($al:ident, $ah:ident, $wb:ident) => {
                                        let pl = _mm256_maddubs_epi16(
                                            xv,
                                            _mm256_loadu_si256($wb.add(off).cast()),
                                        );
                                        let ph = _mm256_maddubs_epi16(
                                            xv,
                                            _mm256_loadu_si256($wb.add(off + 32).cast()),
                                        );
                                        $al = _mm256_add_epi32($al, _mm256_madd_epi16(pl, ones16));
                                        $ah = _mm256_add_epi32($ah, _mm256_madd_epi16(ph, ones16));
                                    };
                                }
                                step16!(a0l, a0h, wb0);
                                step16!(a1l, a1h, wb1);
                                step16!(a2l, a2h, wb2);
                                step16!(a3l, a3h, wb3);
                            }
                        }
                        let xs = _mm256_set1_ps(*x_scales.get_unchecked(r));
                        let xm = _mm256_set1_ps(*x_mins.get_unchecked(r));
                        let op = out_f32.add(r * d_out + col);
                        store_full_blk!(a0l, a0h, xs, xm, col, op);
                        store_full_blk!(a1l, a1h, xs, xm, col + 16, op.add(16));
                        store_full_blk!(a2l, a2h, xs, xm, col + 32, op.add(32));
                        store_full_blk!(a3l, a3h, xs, xm, col + 48, op.add(48));
                    }
                    ob += 4;
                }
                // 2-block (32-col) tile: 4 YMM accs.
                if ob + 2 <= o_blocks && (ob + 2) * 16 <= d_out {
                    let col = ob * 16;
                    let wb0 = w_base.add(ob * block_bytes);
                    let wb1 = wb0.add(block_bytes);
                    for r in 0..n {
                        let count = *nnz_counts.get_unchecked(r);
                        let z = _mm256_setzero_si256();
                        let (mut a0l, mut a0h) = (z, z);
                        let (mut a1l, mut a1h) = (z, z);
                        if count > 0 {
                            let xp = x_base.add(r * k_pad4);
                            let np = nnz_base.add(r * nnz_row_stride);
                            for t in 0..count {
                                let kg = *np.add(t) as usize;
                                let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                    xp.add(kg * 4).cast::<i32>(),
                                ));
                                let off = kg << 6;
                                let p0l = _mm256_maddubs_epi16(
                                    xv,
                                    _mm256_loadu_si256(wb0.add(off).cast()),
                                );
                                let p0h = _mm256_maddubs_epi16(
                                    xv,
                                    _mm256_loadu_si256(wb0.add(off + 32).cast()),
                                );
                                a0l = _mm256_add_epi32(a0l, _mm256_madd_epi16(p0l, ones16));
                                a0h = _mm256_add_epi32(a0h, _mm256_madd_epi16(p0h, ones16));
                                let p1l = _mm256_maddubs_epi16(
                                    xv,
                                    _mm256_loadu_si256(wb1.add(off).cast()),
                                );
                                let p1h = _mm256_maddubs_epi16(
                                    xv,
                                    _mm256_loadu_si256(wb1.add(off + 32).cast()),
                                );
                                a1l = _mm256_add_epi32(a1l, _mm256_madd_epi16(p1l, ones16));
                                a1h = _mm256_add_epi32(a1h, _mm256_madd_epi16(p1h, ones16));
                            }
                        }
                        let xs = _mm256_set1_ps(*x_scales.get_unchecked(r));
                        let xm = _mm256_set1_ps(*x_mins.get_unchecked(r));
                        let op = out_f32.add(r * d_out + col);
                        store_full_blk!(a0l, a0h, xs, xm, col, op);
                        store_full_blk!(a1l, a1h, xs, xm, col + 16, op.add(16));
                    }
                    ob += 2;
                }
                while ob < o_blocks {
                    let col = ob * 16;
                    let valid = (d_out - col).min(16);
                    let v_lo = valid.min(8);
                    let v_hi = valid.saturating_sub(8);
                    let wb = w_base.add(ob * block_bytes);
                    let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    let bp_hi = if b_base.is_null() || v_hi == 0 {
                        core::ptr::null()
                    } else {
                        b_base.add(col + 8)
                    };
                    for r in 0..n {
                        let count = *nnz_counts.get_unchecked(r);
                        let mut alo = _mm256_setzero_si256();
                        let mut ahi = _mm256_setzero_si256();
                        if count > 0 {
                            let xp = x_base.add(r * k_pad4);
                            let np = nnz_base.add(r * nnz_row_stride);
                            for t in 0..count {
                                let kg = *np.add(t) as usize;
                                let xv = _mm256_set1_epi32(core::ptr::read_unaligned(
                                    xp.add(kg * 4).cast::<i32>(),
                                ));
                                let wp = wb.add(kg << 6);
                                let plo = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp.cast()));
                                let phi = _mm256_maddubs_epi16(xv, _mm256_loadu_si256(wp.add(32).cast()));
                                alo = _mm256_add_epi32(alo, _mm256_madd_epi16(plo, ones16));
                                ahi = _mm256_add_epi32(ahi, _mm256_madd_epi16(phi, ones16));
                            }
                        }
                        let xs = _mm256_set1_ps(*x_scales.get_unchecked(r));
                        let xm = _mm256_set1_ps(*x_mins.get_unchecked(r));
                        let op = out_f32.add(r * d_out + col);
                        store_dequant_8::<ADD_RESIDUAL>(
                            alo,
                            xs,
                            xm,
                            _mm256_loadu_ps(ws_base.add(col)),
                            _mm256_loadu_ps(wc_base.add(col)),
                            bp_lo,
                            op,
                            v_lo,
                        );
                        if v_hi > 0 {
                            store_dequant_8::<ADD_RESIDUAL>(
                                ahi,
                                xs,
                                xm,
                                _mm256_loadu_ps(ws_base.add(col + 8)),
                                _mm256_loadu_ps(wc_base.add(col + 8)),
                                bp_hi,
                                op.add(8),
                                v_hi,
                            );
                        }
                    }
                    ob += 1;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // W8 Scalar dense + NNZ kernels
    // -----------------------------------------------------------------------

    mod w8_scalar {
        use super::*;

        #[allow(clippy::too_many_arguments)]
        pub(super) fn gemm_dense<const ADD_RESIDUAL: bool>(
            n: usize,
            w_q: &PackedW8NnzMatrix,
            x_u7: &[u8],
            x_scales: &[f32],
            x_mins: &[f32],
            bias: Option<&[f32]>,
            out: &mut [f32],
        ) {
            let d_out = w_q.d_out;
            let k_pad4 = w_q.k_pad4;
            let k_groups = k_pad4 / 4;
            let o_blocks = w_q.o_pad16 / 16;
            let w_bytes = w_q.weights.as_slice();
            let ws = w_q.w_scale.as_slice();
            let wc = w_q.w_sum_scaled.as_slice();

            for ob in 0..o_blocks {
                let col = ob * 16;
                let valid = (d_out - col).min(16);
                let block_base = ob * k_groups * 64;
                for r in 0..n {
                    let xr = &x_u7[r * k_pad4..(r + 1) * k_pad4];
                    let mut acc = [0i32; 16];
                    for kg in 0..k_groups {
                        let x0 = xr[kg * 4] as i32;
                        let x1 = xr[kg * 4 + 1] as i32;
                        let x2 = xr[kg * 4 + 2] as i32;
                        let x3 = xr[kg * 4 + 3] as i32;
                        let wb = block_base + kg * 64;
                        for (lane, slot) in acc.iter_mut().enumerate().take(valid) {
                            let lb = wb + lane * 4;
                            *slot += x0 * (w_bytes[lb] as i32)
                                + x1 * (w_bytes[lb + 1] as i32)
                                + x2 * (w_bytes[lb + 2] as i32)
                                + x3 * (w_bytes[lb + 3] as i32);
                        }
                    }
                    let xs = x_scales[r];
                    let xm = x_mins[r];
                    let dst = &mut out[r * d_out + col..r * d_out + col + valid];
                    for lane in 0..valid {
                        let o = col + lane;
                        let mut y = (acc[lane] as f32).mul_add(xs * ws[o], xm * wc[o]);
                        if let Some(b) = bias {
                            y += b[o];
                        }
                        if ADD_RESIDUAL {
                            dst[lane] += y;
                        } else {
                            dst[lane] = y;
                        }
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn gemm_nnz<const ADD_RESIDUAL: bool>(
            n: usize,
            w_q: &PackedW8NnzMatrix,
            x_u7: &[u8],
            x_scales: &[f32],
            x_mins: &[f32],
            nnz_idx: &[u16],
            nnz_counts: &[usize],
            nnz_row_stride: usize,
            bias: Option<&[f32]>,
            out: &mut [f32],
        ) {
            let d_out = w_q.d_out;
            let k_pad4 = w_q.k_pad4;
            let k_groups = k_pad4 / 4;
            let o_blocks = w_q.o_pad16 / 16;
            let w_bytes = w_q.weights.as_slice();
            let ws = w_q.w_scale.as_slice();
            let wc = w_q.w_sum_scaled.as_slice();

            for ob in 0..o_blocks {
                let col = ob * 16;
                let valid = (d_out - col).min(16);
                let block_base = ob * k_groups * 64;
                for r in 0..n {
                    let xr = &x_u7[r * k_pad4..(r + 1) * k_pad4];
                    let count = nnz_counts[r];
                    let nnz = &nnz_idx[r * nnz_row_stride..r * nnz_row_stride + count];
                    let mut acc = [0i32; 16];
                    for &kg_u16 in nnz {
                        let kg = kg_u16 as usize;
                        let x0 = xr[kg * 4] as i32;
                        let x1 = xr[kg * 4 + 1] as i32;
                        let x2 = xr[kg * 4 + 2] as i32;
                        let x3 = xr[kg * 4 + 3] as i32;
                        let wb = block_base + kg * 64;
                        for (lane, slot) in acc.iter_mut().enumerate().take(valid) {
                            let lb = wb + lane * 4;
                            *slot += x0 * (w_bytes[lb] as i32)
                                + x1 * (w_bytes[lb + 1] as i32)
                                + x2 * (w_bytes[lb + 2] as i32)
                                + x3 * (w_bytes[lb + 3] as i32);
                        }
                    }
                    let xs = x_scales[r];
                    let xm = x_mins[r];
                    let dst = &mut out[r * d_out + col..r * d_out + col + valid];
                    for lane in 0..valid {
                        let o = col + lane;
                        let mut y = (acc[lane] as f32).mul_add(xs * ws[o], xm * wc[o]);
                        if let Some(b) = bias {
                            y += b[o];
                        }
                        if ADD_RESIDUAL {
                            dst[lane] += y;
                        } else {
                            dst[lane] = y;
                        }
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // W4Group32 NNZ kernels (AVX-512 VNNI, AVX-VNNI, AVX2, Scalar)
    // -----------------------------------------------------------------------

    #[cfg(target_arch = "x86_64")]
    mod w4_avx512 {
        use super::*;

        #[inline(always)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        unsafe fn load_group_scales_16(sp: *const u16) -> __m512 {
            unsafe { _mm512_cvtph_ps(_mm256_load_si256(sp.cast::<__m256i>())) }
        }

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        unsafe fn store_dequant_16<const ADD_RESIDUAL: bool>(
            f_acc: __m512,
            xs: __m512,
            xm: __m512,
            wc: __m512,
            bias_ptr: *const f32,
            dst: *mut f32,
            valid: usize,
        ) {
            let mut y = _mm512_fmadd_ps(f_acc, xs, _mm512_mul_ps(xm, wc));
            unsafe {
                if valid >= 16 {
                    if !bias_ptr.is_null() {
                        y = _mm512_add_ps(y, _mm512_loadu_ps(bias_ptr));
                    }
                    if ADD_RESIDUAL {
                        y = _mm512_add_ps(_mm512_loadu_ps(dst), y);
                    }
                    _mm512_storeu_ps(dst, y);
                } else {
                    let mut tmp = [0.0f32; 16];
                    _mm512_storeu_ps(tmp.as_mut_ptr(), y);
                    if !bias_ptr.is_null() {
                        for (i, slot) in tmp.iter_mut().enumerate().take(valid) {
                            *slot += *bias_ptr.add(i);
                        }
                    }
                    if ADD_RESIDUAL {
                        for (i, &val) in tmp.iter().enumerate().take(valid) {
                            *dst.add(i) += val;
                        }
                    } else {
                        core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid);
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        pub(super) unsafe fn gemm_nnz<const ADD_RESIDUAL: bool>(
            n: usize,
            d_out: usize,
            k_pad32: usize,
            o_pad16: usize,
            n_groups: usize,
            nibbles: &[u8],
            group_scales_f16: &[u16],
            w_sum_scaled: &[f32],
            x_u7: &[u8],
            x_scales: &[f32],
            x_mins: &[f32],
            neg_gsum_x8: &[i32],
            active_groups: &[u32],
            group_counts: &[usize],
            group_row_stride: usize,
            bias: Option<&[f32]>,
            out: &mut [f32],
        ) {
            let o_blocks = o_pad16 / 16;
            let block_nib_bytes = n_groups * 256;
            let block_sc_elems = n_groups * 16;
            let w_base = nibbles.as_ptr();
            let sc_base = group_scales_f16.as_ptr();
            let wc_base = w_sum_scaled.as_ptr();
            let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
            let x_base = x_u7.as_ptr();
            let ng_base = neg_gsum_x8.as_ptr();
            let ag_base = active_groups.as_ptr();
            let out_f32 = out.as_mut_ptr();
            let mask_0f = _mm512_set1_epi8(0x0F);

            unsafe {
                let mut ob = 0usize;
                // 8-block (128-col) tile: halves branch & X-load overhead per output column
                // (16 ZMM accs + mask + x + raw = 20 ZMMs, zero spills; 48 KB fits L1d/L2).
                while ob + 8 <= o_blocks && (ob + 8) * 16 <= d_out {
                    let col = ob * 16;
                    let wb0 = w_base.add(ob * block_nib_bytes);
                    let wb1 = wb0.add(block_nib_bytes);
                    let wb2 = wb1.add(block_nib_bytes);
                    let wb3 = wb2.add(block_nib_bytes);
                    let wb4 = wb3.add(block_nib_bytes);
                    let wb5 = wb4.add(block_nib_bytes);
                    let wb6 = wb5.add(block_nib_bytes);
                    let wb7 = wb6.add(block_nib_bytes);
                    let sb0 = sc_base.add(ob * block_sc_elems);
                    let sb1 = sb0.add(block_sc_elems);
                    let sb2 = sb1.add(block_sc_elems);
                    let sb3 = sb2.add(block_sc_elems);
                    let sb4 = sb3.add(block_sc_elems);
                    let sb5 = sb4.add(block_sc_elems);
                    let sb6 = sb5.add(block_sc_elems);
                    let sb7 = sb6.add(block_sc_elems);

                    for r in 0..n {
                        let ng_cnt = *group_counts.get_unchecked(r);
                        let zf = _mm512_setzero_ps();
                        let (mut f0, mut f1, mut f2, mut f3) = (zf, zf, zf, zf);
                        let (mut f4, mut f5, mut f6, mut f7) = (zf, zf, zf, zf);

                        if ng_cnt > 0 {
                            let xp = x_base.add(r * k_pad32);
                            let ngp = ng_base.add(r * n_groups);
                            let agp = ag_base.add(r * group_row_stride);

                            for gi in 0..ng_cnt {
                                let desc = *agp.add(gi);
                                let g = (desc >> 8) as usize;
                                let mask8 = desc & 0xFF;
                                let init = _mm512_set1_epi32(*ngp.add(g));
                                let (mut a0, mut a1, mut a2, mut a3) = (init, init, init, init);
                                let (mut a4, mut a5, mut a6, mut a7) = (init, init, init, init);
                                let xpg = xp.add(g * 32);
                                let g_off = g << 8;

                                for p in 0..4usize {
                                    let pb = (mask8 >> (2 * p)) & 3;
                                    if pb == 0 {
                                        continue;
                                    }
                                    let p_off = g_off + (p << 6);
                                    if pb == 3 {
                                        let xa = _mm512_set1_epi32(core::ptr::read_unaligned(
                                            xpg.add(p * 8).cast::<i32>(),
                                        ));
                                        let xb = _mm512_set1_epi32(core::ptr::read_unaligned(
                                            xpg.add(p * 8 + 4).cast::<i32>(),
                                        ));
                                        macro_rules! step_both {
                                            ($a:ident, $wb:ident) => {
                                                let raw = _mm512_load_si512($wb.add(p_off).cast());
                                                $a = _mm512_dpbusd_epi32($a, _mm512_and_si512(raw, mask_0f), xa);
                                                $a = _mm512_dpbusd_epi32(
                                                    $a,
                                                    _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_0f),
                                                    xb,
                                                );
                                            };
                                        }
                                        step_both!(a0, wb0);
                                        step_both!(a1, wb1);
                                        step_both!(a2, wb2);
                                        step_both!(a3, wb3);
                                        step_both!(a4, wb4);
                                        step_both!(a5, wb5);
                                        step_both!(a6, wb6);
                                        step_both!(a7, wb7);
                                    } else if pb == 1 {
                                        let xa = _mm512_set1_epi32(core::ptr::read_unaligned(
                                            xpg.add(p * 8).cast::<i32>(),
                                        ));
                                        macro_rules! step_lo {
                                            ($a:ident, $wb:ident) => {
                                                let raw = _mm512_load_si512($wb.add(p_off).cast());
                                                $a = _mm512_dpbusd_epi32($a, _mm512_and_si512(raw, mask_0f), xa);
                                            };
                                        }
                                        step_lo!(a0, wb0);
                                        step_lo!(a1, wb1);
                                        step_lo!(a2, wb2);
                                        step_lo!(a3, wb3);
                                        step_lo!(a4, wb4);
                                        step_lo!(a5, wb5);
                                        step_lo!(a6, wb6);
                                        step_lo!(a7, wb7);
                                    } else {
                                        let xb = _mm512_set1_epi32(core::ptr::read_unaligned(
                                            xpg.add(p * 8 + 4).cast::<i32>(),
                                        ));
                                        macro_rules! step_hi {
                                            ($a:ident, $wb:ident) => {
                                                let raw = _mm512_load_si512($wb.add(p_off).cast());
                                                $a = _mm512_dpbusd_epi32(
                                                    $a,
                                                    _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_0f),
                                                    xb,
                                                );
                                            };
                                        }
                                        step_hi!(a0, wb0);
                                        step_hi!(a1, wb1);
                                        step_hi!(a2, wb2);
                                        step_hi!(a3, wb3);
                                        step_hi!(a4, wb4);
                                        step_hi!(a5, wb5);
                                        step_hi!(a6, wb6);
                                        step_hi!(a7, wb7);
                                    }
                                }

                                let sc_off = g * 16;
                                f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), load_group_scales_16(sb0.add(sc_off)), f0);
                                f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), load_group_scales_16(sb1.add(sc_off)), f1);
                                f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), load_group_scales_16(sb2.add(sc_off)), f2);
                                f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), load_group_scales_16(sb3.add(sc_off)), f3);
                                f4 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a4), load_group_scales_16(sb4.add(sc_off)), f4);
                                f5 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a5), load_group_scales_16(sb5.add(sc_off)), f5);
                                f6 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a6), load_group_scales_16(sb6.add(sc_off)), f6);
                                f7 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a7), load_group_scales_16(sb7.add(sc_off)), f7);
                            }
                        }

                        let xs = _mm512_set1_ps(x_scales[r]);
                        let xm = _mm512_set1_ps(x_mins[r]);
                        let op = out_f32.add(r * d_out + col);
                        let fs = [f0, f1, f2, f3, f4, f5, f6, f7];
                        for (j, fv) in fs.into_iter().enumerate() {
                            let c = col + j * 16;
                            let bp = if b_base.is_null() { core::ptr::null() } else { b_base.add(c) };
                            store_dequant_16::<ADD_RESIDUAL>(
                                fv,
                                xs,
                                xm,
                                _mm512_loadu_ps(wc_base.add(c)),
                                bp,
                                op.add(j * 16),
                                16,
                            );
                        }
                    }
                    ob += 8;
                }

                // 4-block (64-col) tile: 24 KB of W4 nibbles stays 100% L1d-resident across rows!
                while ob + 4 <= o_blocks && (ob + 4) * 16 <= d_out {
                    let col = ob * 16;
                    let wb0 = w_base.add(ob * block_nib_bytes);
                    let wb1 = wb0.add(block_nib_bytes);
                    let wb2 = wb1.add(block_nib_bytes);
                    let wb3 = wb2.add(block_nib_bytes);
                    let sb0 = sc_base.add(ob * block_sc_elems);
                    let sb1 = sb0.add(block_sc_elems);
                    let sb2 = sb1.add(block_sc_elems);
                    let sb3 = sb2.add(block_sc_elems);
                    let wc0 = _mm512_loadu_ps(wc_base.add(col));
                    let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));
                    let wc2 = _mm512_loadu_ps(wc_base.add(col + 32));
                    let wc3 = _mm512_loadu_ps(wc_base.add(col + 48));
                    let bp0 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    let bp1 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 16) };
                    let bp2 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 32) };
                    let bp3 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 48) };

                    for r in 0..n {
                        let ng_cnt = *group_counts.get_unchecked(r);
                        let zf = _mm512_setzero_ps();
                        let (mut f0, mut f1, mut f2, mut f3) = (zf, zf, zf, zf);

                        if ng_cnt > 0 {
                            let xp = x_base.add(r * k_pad32);
                            let ngp = ng_base.add(r * n_groups);
                            let agp = ag_base.add(r * group_row_stride);

                            for gi in 0..ng_cnt {
                                let desc = *agp.add(gi);
                                let g = (desc >> 8) as usize;
                                let mask8 = desc & 0xFF;
                                let init = _mm512_set1_epi32(*ngp.add(g));
                                let (mut a0, mut a1, mut a2, mut a3) = (init, init, init, init);
                                let xpg = xp.add(g * 32);
                                let g_off = g << 8;

                                for p in 0..4usize {
                                    let pb = (mask8 >> (2 * p)) & 3;
                                    if pb == 0 {
                                        continue;
                                    }
                                    let p_off = g_off + (p << 6);
                                    if pb == 3 {
                                        let xa = _mm512_set1_epi32(core::ptr::read_unaligned(
                                            xpg.add(p * 8).cast::<i32>(),
                                        ));
                                        let xb = _mm512_set1_epi32(core::ptr::read_unaligned(
                                            xpg.add(p * 8 + 4).cast::<i32>(),
                                        ));
                                        let r0 = _mm512_load_si512(wb0.add(p_off).cast());
                                        a0 = _mm512_dpbusd_epi32(a0, _mm512_and_si512(r0, mask_0f), xa);
                                        a0 = _mm512_dpbusd_epi32(
                                            a0,
                                            _mm512_and_si512(_mm512_srli_epi16(r0, 4), mask_0f),
                                            xb,
                                        );
                                        let r1 = _mm512_load_si512(wb1.add(p_off).cast());
                                        a1 = _mm512_dpbusd_epi32(a1, _mm512_and_si512(r1, mask_0f), xa);
                                        a1 = _mm512_dpbusd_epi32(
                                            a1,
                                            _mm512_and_si512(_mm512_srli_epi16(r1, 4), mask_0f),
                                            xb,
                                        );
                                        let r2 = _mm512_load_si512(wb2.add(p_off).cast());
                                        a2 = _mm512_dpbusd_epi32(a2, _mm512_and_si512(r2, mask_0f), xa);
                                        a2 = _mm512_dpbusd_epi32(
                                            a2,
                                            _mm512_and_si512(_mm512_srli_epi16(r2, 4), mask_0f),
                                            xb,
                                        );
                                        let r3 = _mm512_load_si512(wb3.add(p_off).cast());
                                        a3 = _mm512_dpbusd_epi32(a3, _mm512_and_si512(r3, mask_0f), xa);
                                        a3 = _mm512_dpbusd_epi32(
                                            a3,
                                            _mm512_and_si512(_mm512_srli_epi16(r3, 4), mask_0f),
                                            xb,
                                        );
                                    } else if pb == 1 {
                                        let xa = _mm512_set1_epi32(core::ptr::read_unaligned(
                                            xpg.add(p * 8).cast::<i32>(),
                                        ));
                                        a0 = _mm512_dpbusd_epi32(
                                            a0,
                                            _mm512_and_si512(_mm512_load_si512(wb0.add(p_off).cast()), mask_0f),
                                            xa,
                                        );
                                        a1 = _mm512_dpbusd_epi32(
                                            a1,
                                            _mm512_and_si512(_mm512_load_si512(wb1.add(p_off).cast()), mask_0f),
                                            xa,
                                        );
                                        a2 = _mm512_dpbusd_epi32(
                                            a2,
                                            _mm512_and_si512(_mm512_load_si512(wb2.add(p_off).cast()), mask_0f),
                                            xa,
                                        );
                                        a3 = _mm512_dpbusd_epi32(
                                            a3,
                                            _mm512_and_si512(_mm512_load_si512(wb3.add(p_off).cast()), mask_0f),
                                            xa,
                                        );
                                    } else {
                                        let xb = _mm512_set1_epi32(core::ptr::read_unaligned(
                                            xpg.add(p * 8 + 4).cast::<i32>(),
                                        ));
                                        a0 = _mm512_dpbusd_epi32(
                                            a0,
                                            _mm512_and_si512(_mm512_srli_epi16(_mm512_load_si512(wb0.add(p_off).cast()), 4), mask_0f),
                                            xb,
                                        );
                                        a1 = _mm512_dpbusd_epi32(
                                            a1,
                                            _mm512_and_si512(_mm512_srli_epi16(_mm512_load_si512(wb1.add(p_off).cast()), 4), mask_0f),
                                            xb,
                                        );
                                        a2 = _mm512_dpbusd_epi32(
                                            a2,
                                            _mm512_and_si512(_mm512_srli_epi16(_mm512_load_si512(wb2.add(p_off).cast()), 4), mask_0f),
                                            xb,
                                        );
                                        a3 = _mm512_dpbusd_epi32(
                                            a3,
                                            _mm512_and_si512(_mm512_srli_epi16(_mm512_load_si512(wb3.add(p_off).cast()), 4), mask_0f),
                                            xb,
                                        );
                                    }
                                }

                                let sc_off = g * 16;
                                f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), load_group_scales_16(sb0.add(sc_off)), f0);
                                f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), load_group_scales_16(sb1.add(sc_off)), f1);
                                f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), load_group_scales_16(sb2.add(sc_off)), f2);
                                f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), load_group_scales_16(sb3.add(sc_off)), f3);
                            }
                        }

                        let xs = _mm512_set1_ps(x_scales[r]);
                        let xm = _mm512_set1_ps(x_mins[r]);
                        let op = out_f32.add(r * d_out + col);
                        store_dequant_16::<ADD_RESIDUAL>(f0, xs, xm, wc0, bp0, op, 16);
                        store_dequant_16::<ADD_RESIDUAL>(f1, xs, xm, wc1, bp1, op.add(16), 16);
                        store_dequant_16::<ADD_RESIDUAL>(f2, xs, xm, wc2, bp2, op.add(32), 16);
                        store_dequant_16::<ADD_RESIDUAL>(f3, xs, xm, wc3, bp3, op.add(48), 16);
                    }
                    ob += 4;
                }

                // Remaining 1-block (16-col) tails.
                while ob < o_blocks {
                    let col = ob * 16;
                    let valid = (d_out - col).min(16);
                    let wb = w_base.add(ob * block_nib_bytes);
                    let sb = sc_base.add(ob * block_sc_elems);
                    let wc = _mm512_loadu_ps(wc_base.add(col));
                    let bp = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };

                    for r in 0..n {
                        let ng_cnt = *group_counts.get_unchecked(r);
                        let mut f_acc = _mm512_setzero_ps();
                        if ng_cnt > 0 {
                            let xp = x_base.add(r * k_pad32);
                            let ngp = ng_base.add(r * n_groups);
                            let agp = ag_base.add(r * group_row_stride);
                            for gi in 0..ng_cnt {
                                let desc = *agp.add(gi);
                                let g = (desc >> 8) as usize;
                                let mask8 = desc & 0xFF;
                                let mut a = _mm512_set1_epi32(*ngp.add(g));
                                let xpg = xp.add(g * 32);
                                let g_off = g << 8;
                                for p in 0..4usize {
                                    let pb = (mask8 >> (2 * p)) & 3;
                                    if pb == 0 {
                                        continue;
                                    }
                                    let raw = _mm512_load_si512(wb.add(g_off + (p << 6)).cast());
                                    if (pb & 1) != 0 {
                                        let xa = _mm512_set1_epi32(core::ptr::read_unaligned(
                                            xpg.add(p * 8).cast::<i32>(),
                                        ));
                                        a = _mm512_dpbusd_epi32(a, _mm512_and_si512(raw, mask_0f), xa);
                                    }
                                    if (pb & 2) != 0 {
                                        let xb = _mm512_set1_epi32(core::ptr::read_unaligned(
                                            xpg.add(p * 8 + 4).cast::<i32>(),
                                        ));
                                        a = _mm512_dpbusd_epi32(
                                            a,
                                            _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_0f),
                                            xb,
                                        );
                                    }
                                }
                                f_acc = _mm512_fmadd_ps(
                                    _mm512_cvtepi32_ps(a),
                                    load_group_scales_16(sb.add(g * 16)),
                                    f_acc,
                                );
                            }
                        }
                        store_dequant_16::<ADD_RESIDUAL>(
                            f_acc,
                            _mm512_set1_ps(x_scales[r]),
                            _mm512_set1_ps(x_mins[r]),
                            wc,
                            bp,
                            out_f32.add(r * d_out + col),
                            valid,
                        );
                    }
                    ob += 1;
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod w4_avx_vnni {
        use super::*;

        #[inline(always)]
        #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
        unsafe fn load_scales_16_f16c(sp: *const u16) -> (__m256, __m256) {
            unsafe {
                (
                    _mm256_cvtph_ps(_mm_loadu_si128(sp.cast::<__m128i>())),
                    _mm256_cvtph_ps(_mm_loadu_si128(sp.add(8).cast::<__m128i>())),
                )
            }
        }

        #[inline(always)]
        #[target_feature(enable = "avx2,fma,avxvnni")]
        unsafe fn load_scales_16_soft(sp: *const u16) -> (__m256, __m256) {
            let mut buf = [0.0f32; 16];
            unsafe {
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = f16_to_f32(*sp.add(i));
                }
                (
                    _mm256_loadu_ps(buf.as_ptr()),
                    _mm256_loadu_ps(buf.as_ptr().add(8)),
                )
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        #[target_feature(enable = "avx2,fma,avxvnni")]
        unsafe fn store_dequant_8<const ADD_RESIDUAL: bool>(
            f_acc: __m256,
            xs: __m256,
            xm: __m256,
            wc: __m256,
            bias_ptr: *const f32,
            dst: *mut f32,
            valid: usize,
        ) {
            let mut y = _mm256_fmadd_ps(f_acc, xs, _mm256_mul_ps(xm, wc));
            unsafe {
                if valid >= 8 {
                    if !bias_ptr.is_null() {
                        y = _mm256_add_ps(y, _mm256_loadu_ps(bias_ptr));
                    }
                    if ADD_RESIDUAL {
                        y = _mm256_add_ps(_mm256_loadu_ps(dst), y);
                    }
                    _mm256_storeu_ps(dst, y);
                } else {
                    let mut tmp = [0.0f32; 8];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), y);
                    if !bias_ptr.is_null() {
                        for (i, slot) in tmp.iter_mut().enumerate().take(valid) {
                            *slot += *bias_ptr.add(i);
                        }
                    }
                    if ADD_RESIDUAL {
                        for (i, &val) in tmp.iter().enumerate().take(valid) {
                            *dst.add(i) += val;
                        }
                    } else {
                        core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid);
                    }
                }
            }
        }

        macro_rules! define_w4_avx_vnni_gemm_nnz {
            ($fn_name:ident, $features:literal, $load_scales:ident) => {
                #[allow(clippy::too_many_arguments)]
                #[target_feature(enable = $features)]
                pub(super) unsafe fn $fn_name<const ADD_RESIDUAL: bool>(
                    n: usize,
                    d_out: usize,
                    k_pad32: usize,
                    o_pad16: usize,
                    n_groups: usize,
                    nibbles: &[u8],
                    group_scales_f16: &[u16],
                    w_sum_scaled: &[f32],
                    x_u7: &[u8],
                    x_scales: &[f32],
                    x_mins: &[f32],
                    neg_gsum_x8: &[i32],
                    active_groups: &[u32],
                    group_counts: &[usize],
                    group_row_stride: usize,
                    bias: Option<&[f32]>,
                    out: &mut [f32],
                ) {
                    let o_blocks = o_pad16 / 16;
                    let block_nib_bytes = n_groups * 256;
                    let block_sc_elems = n_groups * 16;
                    let w_base = nibbles.as_ptr();
                    let sc_base = group_scales_f16.as_ptr();
                    let wc_base = w_sum_scaled.as_ptr();
                    let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
                    let x_base = x_u7.as_ptr();
                    let ng_base = neg_gsum_x8.as_ptr();
                    let ag_base = active_groups.as_ptr();
                    let out_f32 = out.as_mut_ptr();
                    let mask_0f = _mm256_set1_epi8(0x0F);

                    unsafe {
                        for ob in 0..o_blocks {
                            let col = ob * 16;
                            let valid = (d_out - col).min(16);
                            let v_lo = valid.min(8);
                            let v_hi = valid.saturating_sub(8);
                            let wb = w_base.add(ob * block_nib_bytes);
                            let sb = sc_base.add(ob * block_sc_elems);
                            let bp_lo = if b_base.is_null() {
                                core::ptr::null()
                            } else {
                                b_base.add(col)
                            };
                            let bp_hi = if b_base.is_null() || v_hi == 0 {
                                core::ptr::null()
                            } else {
                                b_base.add(col + 8)
                            };

                            for r in 0..n {
                                let ng_cnt = *group_counts.get_unchecked(r);
                                let mut flo = _mm256_setzero_ps();
                                let mut fhi = _mm256_setzero_ps();
                                if ng_cnt > 0 {
                                    let xp = x_base.add(r * k_pad32);
                                    let ngp = ng_base.add(r * n_groups);
                                    let agp = ag_base.add(r * group_row_stride);
                                    for gi in 0..ng_cnt {
                                        let desc = *agp.add(gi);
                                        let g = (desc >> 8) as usize;
                                        let mask8 = desc & 0xFF;
                                        let init = _mm256_set1_epi32(*ngp.add(g));
                                        let mut alo = init;
                                        let mut ahi = init;
                                        let xpg = xp.add(g * 32);
                                        let g_off = g << 8;
                                        for p in 0..4usize {
                                            let pb = (mask8 >> (2 * p)) & 3;
                                            if pb == 0 {
                                                continue;
                                            }
                                            let wp = wb.add(g_off + (p << 6));
                                            let r_lo = _mm256_loadu_si256(wp.cast());
                                            let r_hi = _mm256_loadu_si256(wp.add(32).cast());
                                            if (pb & 1) != 0 {
                                                let xa = _mm256_set1_epi32(core::ptr::read_unaligned(
                                                    xpg.add(p * 8).cast::<i32>(),
                                                ));
                                                alo = _mm256_dpbusd_avx_epi32(
                                                    alo,
                                                    _mm256_and_si256(r_lo, mask_0f),
                                                    xa,
                                                );
                                                ahi = _mm256_dpbusd_avx_epi32(
                                                    ahi,
                                                    _mm256_and_si256(r_hi, mask_0f),
                                                    xa,
                                                );
                                            }
                                            if (pb & 2) != 0 {
                                                let xb = _mm256_set1_epi32(core::ptr::read_unaligned(
                                                    xpg.add(p * 8 + 4).cast::<i32>(),
                                                ));
                                                alo = _mm256_dpbusd_avx_epi32(
                                                    alo,
                                                    _mm256_and_si256(
                                                        _mm256_srli_epi16(r_lo, 4),
                                                        mask_0f,
                                                    ),
                                                    xb,
                                                );
                                                ahi = _mm256_dpbusd_avx_epi32(
                                                    ahi,
                                                    _mm256_and_si256(
                                                        _mm256_srli_epi16(r_hi, 4),
                                                        mask_0f,
                                                    ),
                                                    xb,
                                                );
                                            }
                                        }
                                        let (sc_lo, sc_hi) = $load_scales(sb.add(g * 16));
                                        flo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(alo), sc_lo, flo);
                                        fhi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ahi), sc_hi, fhi);
                                    }
                                }
                                let xs = _mm256_set1_ps(x_scales[r]);
                                let xm = _mm256_set1_ps(x_mins[r]);
                                let op = out_f32.add(r * d_out + col);
                                store_dequant_8::<ADD_RESIDUAL>(
                                    flo,
                                    xs,
                                    xm,
                                    _mm256_loadu_ps(wc_base.add(col)),
                                    bp_lo,
                                    op,
                                    v_lo,
                                );
                                if v_hi > 0 {
                                    store_dequant_8::<ADD_RESIDUAL>(
                                        fhi,
                                        xs,
                                        xm,
                                        _mm256_loadu_ps(wc_base.add(col + 8)),
                                        bp_hi,
                                        op.add(8),
                                        v_hi,
                                    );
                                }
                            }
                        }
                    }
                }
            };
        }

        define_w4_avx_vnni_gemm_nnz!(gemm_nnz_f16c, "avx2,fma,f16c,avxvnni", load_scales_16_f16c);
        define_w4_avx_vnni_gemm_nnz!(gemm_nnz_soft, "avx2,fma,avxvnni", load_scales_16_soft);
    }

    #[cfg(target_arch = "x86_64")]
    mod w4_avx2 {
        use super::*;

        #[inline(always)]
        #[target_feature(enable = "avx2,fma,f16c")]
        unsafe fn load_scales_16_f16c(sp: *const u16) -> (__m256, __m256) {
            unsafe {
                (
                    _mm256_cvtph_ps(_mm_loadu_si128(sp.cast::<__m128i>())),
                    _mm256_cvtph_ps(_mm_loadu_si128(sp.add(8).cast::<__m128i>())),
                )
            }
        }

        #[inline(always)]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn load_scales_16_soft(sp: *const u16) -> (__m256, __m256) {
            let mut buf = [0.0f32; 16];
            unsafe {
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = f16_to_f32(*sp.add(i));
                }
                (
                    _mm256_loadu_ps(buf.as_ptr()),
                    _mm256_loadu_ps(buf.as_ptr().add(8)),
                )
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store_dequant_8<const ADD_RESIDUAL: bool>(
            f_acc: __m256,
            xs: __m256,
            xm: __m256,
            wc: __m256,
            bias_ptr: *const f32,
            dst: *mut f32,
            valid: usize,
        ) {
            let mut y = _mm256_fmadd_ps(f_acc, xs, _mm256_mul_ps(xm, wc));
            unsafe {
                if valid >= 8 {
                    if !bias_ptr.is_null() {
                        y = _mm256_add_ps(y, _mm256_loadu_ps(bias_ptr));
                    }
                    if ADD_RESIDUAL {
                        y = _mm256_add_ps(_mm256_loadu_ps(dst), y);
                    }
                    _mm256_storeu_ps(dst, y);
                } else {
                    let mut tmp = [0.0f32; 8];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), y);
                    if !bias_ptr.is_null() {
                        for (i, slot) in tmp.iter_mut().enumerate().take(valid) {
                            *slot += *bias_ptr.add(i);
                        }
                    }
                    if ADD_RESIDUAL {
                        for (i, &val) in tmp.iter().enumerate().take(valid) {
                            *dst.add(i) += val;
                        }
                    } else {
                        core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid);
                    }
                }
            }
        }

        macro_rules! define_w4_avx2_gemm_nnz {
            ($fn_name:ident, $features:literal, $load_scales:ident) => {
                #[allow(clippy::too_many_arguments)]
                #[target_feature(enable = $features)]
                pub(super) unsafe fn $fn_name<const ADD_RESIDUAL: bool>(
                    n: usize,
                    d_out: usize,
                    k_pad32: usize,
                    o_pad16: usize,
                    n_groups: usize,
                    nibbles: &[u8],
                    group_scales_f16: &[u16],
                    w_sum_scaled: &[f32],
                    x_u7: &[u8],
                    x_scales: &[f32],
                    x_mins: &[f32],
                    neg_gsum_x8: &[i32],
                    active_groups: &[u32],
                    group_counts: &[usize],
                    group_row_stride: usize,
                    bias: Option<&[f32]>,
                    out: &mut [f32],
                ) {
                    let o_blocks = o_pad16 / 16;
                    let block_nib_bytes = n_groups * 256;
                    let block_sc_elems = n_groups * 16;
                    let w_base = nibbles.as_ptr();
                    let sc_base = group_scales_f16.as_ptr();
                    let wc_base = w_sum_scaled.as_ptr();
                    let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
                    let x_base = x_u7.as_ptr();
                    let ng_base = neg_gsum_x8.as_ptr();
                    let ag_base = active_groups.as_ptr();
                    let out_f32 = out.as_mut_ptr();
                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let ones16 = _mm256_set1_epi16(1);

                    unsafe {
                        for ob in 0..o_blocks {
                            let col = ob * 16;
                            let valid = (d_out - col).min(16);
                            let v_lo = valid.min(8);
                            let v_hi = valid.saturating_sub(8);
                            let wb = w_base.add(ob * block_nib_bytes);
                            let sb = sc_base.add(ob * block_sc_elems);
                            let bp_lo = if b_base.is_null() {
                                core::ptr::null()
                            } else {
                                b_base.add(col)
                            };
                            let bp_hi = if b_base.is_null() || v_hi == 0 {
                                core::ptr::null()
                            } else {
                                b_base.add(col + 8)
                            };

                            for r in 0..n {
                                let ng_cnt = *group_counts.get_unchecked(r);
                                let mut flo = _mm256_setzero_ps();
                                let mut fhi = _mm256_setzero_ps();
                                if ng_cnt > 0 {
                                    let xp = x_base.add(r * k_pad32);
                                    let ngp = ng_base.add(r * n_groups);
                                    let agp = ag_base.add(r * group_row_stride);
                                    for gi in 0..ng_cnt {
                                        let desc = *agp.add(gi);
                                        let g = (desc >> 8) as usize;
                                        let mask8 = desc & 0xFF;
                                        let mut slo = _mm256_setzero_si256();
                                        let mut shi = _mm256_setzero_si256();
                                        let xpg = xp.add(g * 32);
                                        let g_off = g << 8;
                                        for p in 0..4usize {
                                            let pb = (mask8 >> (2 * p)) & 3;
                                            if pb == 0 {
                                                continue;
                                            }
                                            let wp = wb.add(g_off + (p << 6));
                                            let r_lo = _mm256_loadu_si256(wp.cast());
                                            let r_hi = _mm256_loadu_si256(wp.add(32).cast());
                                            if (pb & 1) != 0 {
                                                let xa = _mm256_set1_epi32(core::ptr::read_unaligned(
                                                    xpg.add(p * 8).cast::<i32>(),
                                                ));
                                                slo = _mm256_add_epi16(
                                                    slo,
                                                    _mm256_maddubs_epi16(
                                                        _mm256_and_si256(r_lo, mask_0f),
                                                        xa,
                                                    ),
                                                );
                                                shi = _mm256_add_epi16(
                                                    shi,
                                                    _mm256_maddubs_epi16(
                                                        _mm256_and_si256(r_hi, mask_0f),
                                                        xa,
                                                    ),
                                                );
                                            }
                                            if (pb & 2) != 0 {
                                                let xb = _mm256_set1_epi32(core::ptr::read_unaligned(
                                                    xpg.add(p * 8 + 4).cast::<i32>(),
                                                ));
                                                slo = _mm256_add_epi16(
                                                    slo,
                                                    _mm256_maddubs_epi16(
                                                        _mm256_and_si256(
                                                            _mm256_srli_epi16(r_lo, 4),
                                                            mask_0f,
                                                        ),
                                                        xb,
                                                    ),
                                                );
                                                shi = _mm256_add_epi16(
                                                    shi,
                                                    _mm256_maddubs_epi16(
                                                        _mm256_and_si256(
                                                            _mm256_srli_epi16(r_hi, 4),
                                                            mask_0f,
                                                        ),
                                                        xb,
                                                    ),
                                                );
                                            }
                                        }
                                        let init = _mm256_set1_epi32(*ngp.add(g));
                                        let alo =
                                            _mm256_add_epi32(_mm256_madd_epi16(slo, ones16), init);
                                        let ahi =
                                            _mm256_add_epi32(_mm256_madd_epi16(shi, ones16), init);
                                        let (sc_lo, sc_hi) = $load_scales(sb.add(g * 16));
                                        flo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(alo), sc_lo, flo);
                                        fhi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ahi), sc_hi, fhi);
                                    }
                                }
                                let xs = _mm256_set1_ps(x_scales[r]);
                                let xm = _mm256_set1_ps(x_mins[r]);
                                let op = out_f32.add(r * d_out + col);
                                store_dequant_8::<ADD_RESIDUAL>(
                                    flo,
                                    xs,
                                    xm,
                                    _mm256_loadu_ps(wc_base.add(col)),
                                    bp_lo,
                                    op,
                                    v_lo,
                                );
                                if v_hi > 0 {
                                    store_dequant_8::<ADD_RESIDUAL>(
                                        fhi,
                                        xs,
                                        xm,
                                        _mm256_loadu_ps(wc_base.add(col + 8)),
                                        bp_hi,
                                        op.add(8),
                                        v_hi,
                                    );
                                }
                            }
                        }
                    }
                }
            };
        }

        define_w4_avx2_gemm_nnz!(gemm_nnz_f16c, "avx2,fma,f16c", load_scales_16_f16c);
        define_w4_avx2_gemm_nnz!(gemm_nnz_soft, "avx2,fma", load_scales_16_soft);
    }

    mod w4_scalar {
        use super::*;

        #[allow(clippy::too_many_arguments)]
        pub(super) fn gemm_nnz<const ADD_RESIDUAL: bool>(
            n: usize,
            d_out: usize,
            k_pad32: usize,
            o_pad16: usize,
            n_groups: usize,
            nibbles: &[u8],
            group_scales_f16: &[u16],
            w_sum_scaled: &[f32],
            x_u7: &[u8],
            x_scales: &[f32],
            x_mins: &[f32],
            neg_gsum_x8: &[i32],
            active_groups: &[u32],
            group_counts: &[usize],
            group_row_stride: usize,
            bias: Option<&[f32]>,
            out: &mut [f32],
        ) {
            let o_blocks = o_pad16 / 16;
            for ob in 0..o_blocks {
                let col = ob * 16;
                let valid = (d_out - col).min(16);
                for r in 0..n {
                    let xr = &x_u7[r * k_pad32..(r + 1) * k_pad32];
                    let ng_cnt = group_counts[r];
                    let ags = &active_groups[r * group_row_stride..r * group_row_stride + ng_cnt];
                    let mut f_acc = [0.0f32; 16];
                    for &desc in ags {
                        let g = (desc >> 8) as usize;
                        let mask8 = desc & 0xFF;
                        let ob_g = ob * n_groups + g;
                        let base = ob_g * 256;
                        let sc_base = ob_g * 16;
                        let init = neg_gsum_x8[r * n_groups + g];
                        let mut g_acc = [init; 16];
                        for p in 0..4usize {
                            let pb = (mask8 >> (2 * p)) & 3;
                            if pb == 0 {
                                continue;
                            }
                            let p_base = base + p * 64;
                            let k_a = g * 32 + p * 8;
                            let k_b = k_a + 4;
                            if (pb & 1) != 0 {
                                let xa0 = xr[k_a] as i32;
                                let xa1 = xr[k_a + 1] as i32;
                                let xa2 = xr[k_a + 2] as i32;
                                let xa3 = xr[k_a + 3] as i32;
                                for (lane, acc_slot) in g_acc.iter_mut().enumerate().take(valid) {
                                    let lb = p_base + lane * 4;
                                    *acc_slot += xa0 * ((nibbles[lb] & 0x0F) as i32)
                                        + xa1 * ((nibbles[lb + 1] & 0x0F) as i32)
                                        + xa2 * ((nibbles[lb + 2] & 0x0F) as i32)
                                        + xa3 * ((nibbles[lb + 3] & 0x0F) as i32);
                                }
                            }
                            if (pb & 2) != 0 {
                                let xb0 = xr[k_b] as i32;
                                let xb1 = xr[k_b + 1] as i32;
                                let xb2 = xr[k_b + 2] as i32;
                                let xb3 = xr[k_b + 3] as i32;
                                for (lane, acc_slot) in g_acc.iter_mut().enumerate().take(valid) {
                                    let lb = p_base + lane * 4;
                                    *acc_slot += xb0 * ((nibbles[lb] >> 4) as i32)
                                        + xb1 * ((nibbles[lb + 1] >> 4) as i32)
                                        + xb2 * ((nibbles[lb + 2] >> 4) as i32)
                                        + xb3 * ((nibbles[lb + 3] >> 4) as i32);
                                }
                            }
                        }
                        for lane in 0..valid {
                            let s = f16_to_f32(group_scales_f16[sc_base + lane]);
                            f_acc[lane] = (g_acc[lane] as f32).mul_add(s, f_acc[lane]);
                        }
                    }
                    let xs = x_scales[r];
                    let xm = x_mins[r];
                    let row_out = &mut out[r * d_out + col..r * d_out + col + valid];
                    for lane in 0..valid {
                        let o = col + lane;
                        let mut y = f_acc[lane].mul_add(xs, xm * w_sum_scaled[o]);
                        if let Some(b) = bias {
                            y += b[o];
                        }
                        if ADD_RESIDUAL {
                            row_out[lane] += y;
                        } else {
                            row_out[lane] = y;
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(test, target_arch = "x86_64"))]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn w4_avx2_test_f16c_vs_soft(
        n: usize,
        d_out: usize,
        k_pad32: usize,
        o_pad16: usize,
        n_groups: usize,
        nibbles: &[u8],
        group_scales_f16: &[u16],
        w_sum_scaled: &[f32],
        x_u7: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
        neg_gsum_x8: &[i32],
        active_groups: &[u32],
        group_counts: &[usize],
        group_row_stride: usize,
        bias: Option<&[f32]>,
        out_f16c: &mut [f32],
        out_soft: &mut [f32],
    ) {
        unsafe {
            w4_avx2::gemm_nnz_f16c::<false>(
                n,
                d_out,
                k_pad32,
                o_pad16,
                n_groups,
                nibbles,
                group_scales_f16,
                w_sum_scaled,
                x_u7,
                x_scales,
                x_mins,
                neg_gsum_x8,
                active_groups,
                group_counts,
                group_row_stride,
                bias,
                out_f16c,
            );
            w4_avx2::gemm_nnz_soft::<false>(
                n,
                d_out,
                k_pad32,
                o_pad16,
                n_groups,
                nibbles,
                group_scales_f16,
                w_sum_scaled,
                x_u7,
                x_scales,
                x_mins,
                neg_gsum_x8,
                active_groups,
                group_counts,
                group_row_stride,
                bias,
                out_soft,
            );
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod wave32b_simd_tests {
    use super::*;
    use cortex_env::SplitMix64;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn wave32b_vpermd_small_lut_and_query0_reg_parity() {
        if active_tier() != SimdTier::Avx512 {
            return;
        }
        let mut rng = SplitMix64::new(0x32B0_51AD);
        for &lut_entries in &[1usize, 2, 7, 8, 13, 15, 16] {
            for &(n, n_heads, hd) in &[
                (1usize, 4usize, 32usize),
                (7, 3, 32),
                (15, 4, 32),
                (16, 4, 32),
                (17, 6, 32),
                (32, 4, 32),
                (48, 4, 32),
                (63, 3, 32),
                (64, 4, 32),
                (80, 4, 32),
                (20, 3, 16),
                (35, 2, 48),
            ] {
                let d = n_heads * hd;
                let n_pad = n.div_ceil(16) * 16;
                let qkv: Vec<f32> = (0..n * 3 * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let mut pair_codes: Vec<u32> = (0..n * n)
                    .map(|k| {
                        if k % 19 == 0 {
                            u32::MAX
                        } else if k % 13 == 0 {
                            (lut_entries + 7) as u32
                        } else {
                            (rng.next_u64() as usize % lut_entries) as u32
                        }
                    })
                    .collect();
                if n > 0 {
                    pair_codes[0] = (lut_entries - 1) as u32;
                }
                // Clamped codes + padded 17-entry LUT forces `SMALL_LUT = false` (vgatherdps)
                // with mathematically identical inputs so we verify 0-ULP bit-exact parity!
                let pair_codes_clamped: Vec<u32> = pair_codes
                    .iter()
                    .map(|&c| c.min((lut_entries - 1) as u32))
                    .collect();

                let lut1: Vec<f32> = (0..n_heads * lut_entries)
                    .map(|_| (rng.next_f32() - 0.5) * 1.5)
                    .collect();
                let lut2: Vec<f32> = (0..n_heads * lut_entries)
                    .map(|_| (rng.next_f32() - 0.5) * 1.5)
                    .collect();
                let pad_entries = 17usize;
                let mut lut1_pad = vec![0.0f32; n_heads * pad_entries];
                let mut lut2_pad = vec![0.0f32; n_heads * pad_entries];
                for h in 0..n_heads {
                    lut1_pad[h * pad_entries..h * pad_entries + lut_entries]
                        .copy_from_slice(&lut1[h * lut_entries..(h + 1) * lut_entries]);
                    lut2_pad[h * pad_entries..h * pad_entries + lut_entries]
                        .copy_from_slice(&lut2[h * lut_entries..(h + 1) * lut_entries]);
                }
                let g1s: Vec<f32> = (0..n_heads).map(|_| rng.next_f32() * 1.2 - 0.6).collect();
                let g2s: Vec<f32> = (0..n_heads).map(|_| rng.next_f32() * 1.2 - 0.6).collect();

                let mut mask_bias = vec![-1e9f32; n_pad];
                for (j, mb) in mask_bias.iter_mut().enumerate().take(n) {
                    *mb = if j == 0 || j % 7 != 6 { 0.0 } else { -1e9 };
                }

                let mut kt = vec![0.0f32; hd * n_pad];
                let mut vh = vec![0.0f32; n * hd];
                let mut probs = vec![0.0f32; 4 * n_pad];

                for is_smolgen in [false, true] {
                    let mut out_vpermd = vec![0.0f32; n * d];
                    let mut out_gather = vec![0.0f32; n * d];
                    let mut out_scalar = vec![0.0f32; n * d];
                    let sm_v = if is_smolgen {
                        Some((lut2.as_slice(), g1s.as_slice(), g2s.as_slice()))
                    } else {
                        None
                    };
                    let sm_g = if is_smolgen {
                        Some((lut2_pad.as_slice(), g1s.as_slice(), g2s.as_slice()))
                    } else {
                        None
                    };

                    self_attend_v4(
                        SimdTier::Avx512,
                        n,
                        n_heads,
                        hd,
                        &qkv,
                        &pair_codes,
                        &lut1,
                        sm_v,
                        lut_entries,
                        &mask_bias,
                        &mut kt,
                        &mut vh,
                        &mut probs,
                        &mut out_vpermd,
                    );
                    self_attend_v4(
                        SimdTier::Avx512,
                        n,
                        n_heads,
                        hd,
                        &qkv,
                        &pair_codes_clamped,
                        &lut1_pad,
                        sm_g,
                        pad_entries,
                        &mask_bias,
                        &mut kt,
                        &mut vh,
                        &mut probs,
                        &mut out_gather,
                    );
                    self_attend_v4(
                        SimdTier::Scalar,
                        n,
                        n_heads,
                        hd,
                        &qkv,
                        &pair_codes,
                        &lut1,
                        sm_v,
                        lut_entries,
                        &mask_bias,
                        &mut kt,
                        &mut vh,
                        &mut probs,
                        &mut out_scalar,
                    );

                    for (idx, (&a, &b)) in out_vpermd.iter().zip(&out_gather).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "vpermd vs gather self_attend_v4 mismatch: lut={lut_entries} n={n} hd={hd} smolgen={is_smolgen} idx={idx}: {a} vs {b}"
                        );
                    }
                    let max_diff_sc = out_vpermd
                        .iter()
                        .zip(&out_scalar)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff_sc < 1e-5,
                        "vpermd vs scalar diff {max_diff_sc} (lut={lut_entries} n={n} hd={hd} smolgen={is_smolgen})"
                    );

                    // query0: compare vpermd+reg vs gather+reg (0 ULP) and vs scalar (< 1e-5)
                    let mut q0_vpermd = vec![0.0f32; d];
                    let mut q0_gather = vec![0.0f32; d];
                    let mut q0_scalar = vec![0.0f32; d];
                    self_attend_v4_query0(
                        SimdTier::Avx512,
                        n,
                        n_heads,
                        hd,
                        &qkv,
                        &pair_codes[..n],
                        &lut1,
                        sm_v,
                        lut_entries,
                        &mask_bias,
                        &mut probs[..n_pad],
                        &mut q0_vpermd,
                    );
                    self_attend_v4_query0(
                        SimdTier::Avx512,
                        n,
                        n_heads,
                        hd,
                        &qkv,
                        &pair_codes_clamped[..n],
                        &lut1_pad,
                        sm_g,
                        pad_entries,
                        &mask_bias,
                        &mut probs[..n_pad],
                        &mut q0_gather,
                    );
                    self_attend_v4_query0(
                        SimdTier::Scalar,
                        n,
                        n_heads,
                        hd,
                        &qkv,
                        &pair_codes[..n],
                        &lut1,
                        sm_v,
                        lut_entries,
                        &mask_bias,
                        &mut probs[..n_pad],
                        &mut q0_scalar,
                    );

                    for (idx, (&a, &b)) in q0_vpermd.iter().zip(&q0_gather).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "vpermd vs gather query0 mismatch: lut={lut_entries} n={n} hd={hd} smolgen={is_smolgen} idx={idx}: {a} vs {b}"
                        );
                    }
                    let q0_diff = q0_vpermd
                        .iter()
                        .zip(&q0_scalar)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        q0_diff < 1e-5,
                        "query0 reg vs scalar diff {q0_diff} (lut={lut_entries} n={n} hd={hd} smolgen={is_smolgen})"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "Wave 32B interleaved SIMD A/B microbench (vpermd vs gather, query0 reg vs multipass): RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn wave32b_simd_ab_bench -- --ignored --nocapture"]
    fn wave32b_simd_ab_bench() {
        if active_tier() != SimdTier::Avx512 {
            eprintln!("skip: requires AVX-512");
            return;
        }
        let mut rng = SplitMix64::new(0x32B0_AB01);
        let n_heads = 6usize;
        let hd = 32usize;
        let d = n_heads * hd;

        eprintln!("\n=== Interleaved A/B: self_attend_v4 vpermd (lut=16) vs vgatherdps (lut=17) ===");
        for &is_smolgen in &[false, true] {
            let tag = if is_smolgen { "smolgen" } else { "static " };
            for &(n, iters) in &[(16usize, 4000usize), (32, 2000), (48, 1200), (64, 800)] {
                let n_pad = n.div_ceil(16) * 16;
                let qkv: Vec<f32> = (0..n * 3 * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let pair_codes: Vec<u32> = (0..n * n).map(|_| (rng.next_u64() % 16) as u32).collect();
                let lut1: Vec<f32> = (0..n_heads * 16).map(|_| rng.next_f32() - 0.5).collect();
                let lut2: Vec<f32> = (0..n_heads * 16).map(|_| rng.next_f32() - 0.5).collect();
                let mut lut1_17 = vec![0.0f32; n_heads * 17];
                let mut lut2_17 = vec![0.0f32; n_heads * 17];
                for h in 0..n_heads {
                    lut1_17[h * 17..h * 17 + 16].copy_from_slice(&lut1[h * 16..(h + 1) * 16]);
                    lut2_17[h * 17..h * 17 + 16].copy_from_slice(&lut2[h * 16..(h + 1) * 16]);
                }
                let g1s = vec![0.7f32; n_heads];
                let g2s = vec![-0.3f32; n_heads];
                let mask_bias = vec![0.0f32; n_pad];
                let mut kt = vec![0.0f32; hd * n_pad];
                let mut vh = vec![0.0f32; n * hd];
                let mut probs = vec![0.0f32; 4 * n_pad];
                let mut out = vec![0.0f32; n * d];
                let sm16 = if is_smolgen { Some((lut2.as_slice(), g1s.as_slice(), g2s.as_slice())) } else { None };
                let sm17 = if is_smolgen { Some((lut2_17.as_slice(), g1s.as_slice(), g2s.as_slice())) } else { None };

                let rounds = 15usize;
                let mut t_gather = Vec::with_capacity(rounds);
                let mut t_vpermd = Vec::with_capacity(rounds);
                for _ in 0..rounds {
                    let ta = Instant::now();
                    for _ in 0..iters {
                        self_attend_v4(
                            SimdTier::Avx512, n, n_heads, hd, black_box(&qkv), black_box(&pair_codes),
                            black_box(&lut1_17), sm17, 17, &mask_bias, &mut kt, &mut vh, &mut probs, &mut out,
                        );
                        black_box(out[0]);
                    }
                    t_gather.push(ta.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let tb = Instant::now();
                    for _ in 0..iters {
                        self_attend_v4(
                            SimdTier::Avx512, n, n_heads, hd, black_box(&qkv), black_box(&pair_codes),
                            black_box(&lut1), sm16, 16, &mask_bias, &mut kt, &mut vh, &mut probs, &mut out,
                        );
                        black_box(out[0]);
                    }
                    t_vpermd.push(tb.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }
                t_gather.sort_by(|a, b| a.total_cmp(b));
                t_vpermd.sort_by(|a, b| a.total_cmp(b));
                eprintln!(
                    "  {tag} N={n:2}: gather min={:5.2} (med={:5.2}) us -> vpermd min={:5.2} (med={:5.2}) us | {:.2}x (med {:.2}x)",
                    t_gather[0], t_gather[rounds / 2],
                    t_vpermd[0], t_vpermd[rounds / 2],
                    t_gather[0] / t_vpermd[0],
                    t_gather[rounds / 2] / t_vpermd[rounds / 2],
                );
            }
        }

        eprintln!("\n=== Interleaved A/B: self_attend_v4_query0 vpermd (lut=16) vs vgatherdps (lut=17) ===");
        for &is_smolgen in &[false, true] {
            let tag = if is_smolgen { "smolgen" } else { "static " };
            for &(n, iters) in &[(16usize, 20000usize), (32, 12000), (48, 8000), (64, 6000)] {
                let n_pad = n.div_ceil(16) * 16;
                let qkv: Vec<f32> = (0..n * 3 * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let pair_codes: Vec<u32> = (0..n).map(|_| (rng.next_u64() % 16) as u32).collect();
                let lut1_16: Vec<f32> = (0..n_heads * 16).map(|_| rng.next_f32() - 0.5).collect();
                let lut2_16: Vec<f32> = (0..n_heads * 16).map(|_| rng.next_f32() - 0.5).collect();
                let mut lut1_17 = vec![0.0f32; n_heads * 17];
                let mut lut2_17 = vec![0.0f32; n_heads * 17];
                for h in 0..n_heads {
                    lut1_17[h * 17..h * 17 + 16].copy_from_slice(&lut1_16[h * 16..(h + 1) * 16]);
                    lut2_17[h * 17..h * 17 + 16].copy_from_slice(&lut2_16[h * 16..(h + 1) * 16]);
                }
                let g1s = vec![0.7f32; n_heads];
                let g2s = vec![-0.3f32; n_heads];
                let mask_bias = vec![0.0f32; n_pad];
                let mut probs = vec![0.0f32; n_pad];
                let mut out = vec![0.0f32; d];
                let sm16 = if is_smolgen { Some((lut2_16.as_slice(), g1s.as_slice(), g2s.as_slice())) } else { None };
                let sm17 = if is_smolgen { Some((lut2_17.as_slice(), g1s.as_slice(), g2s.as_slice())) } else { None };

                let rounds = 15usize;
                let mut t_gather = Vec::with_capacity(rounds);
                let mut t_vpermd = Vec::with_capacity(rounds);
                for _ in 0..rounds {
                    let ta = Instant::now();
                    for _ in 0..iters {
                        self_attend_v4_query0(
                            SimdTier::Avx512, n, n_heads, hd, black_box(&qkv), black_box(&pair_codes),
                            black_box(&lut1_17), sm17, 17, &mask_bias, &mut probs, &mut out,
                        );
                        black_box(out[0]);
                    }
                    t_gather.push(ta.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let tb = Instant::now();
                    for _ in 0..iters {
                        self_attend_v4_query0(
                            SimdTier::Avx512, n, n_heads, hd, black_box(&qkv), black_box(&pair_codes),
                            black_box(&lut1_16), sm16, 16, &mask_bias, &mut probs, &mut out,
                        );
                        black_box(out[0]);
                    }
                    t_vpermd.push(tb.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }
                t_gather.sort_by(|a, b| a.total_cmp(b));
                t_vpermd.sort_by(|a, b| a.total_cmp(b));
                eprintln!(
                    "  query0 {tag} N={n:2}: gather={:5.3} (med {:5.3}) -> vpermd={:5.3} (med {:5.3}) us | {:.2}x (med {:.2}x)",
                    t_gather[0], t_gather[rounds / 2],
                    t_vpermd[0], t_vpermd[rounds / 2],
                    t_gather[0] / t_vpermd[0],
                    t_gather[rounds / 2] / t_vpermd[rounds / 2],
                );
            }
        }
    }

    /// Exact pre-Wave-37B `avx512::gemm_packed64` remainder loop kept solely in test builds
    /// for strict 0-ULP bit-exact parity verification and interleaved Zen-5 A/B microbenchmarking.
    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn ref_old_avx512_gemm_packed64(
        n: usize,
        d_in: usize,
        d_out: usize,
        inputs: &[f32],
        w_packed: &[f32],
        b: &[f32],
        out: &mut [f32],
    ) {
        use core::arch::x86_64::*;
        let panel_elems = d_in * 64;
        unsafe {
            let full_panels = d_out / 64;
            let col = full_panels * 64;
            if col > 0 {
                // Full 64-col panels are identical; reuse production kernel for the prefix when O >= 64
                // by evaluating full panels into out via the exact same 64-col loop.
                for p in 0..full_panels {
                    let c_off = p * 64;
                    let panel_ptr = w_packed.as_ptr().add(p * panel_elems);
                    let bp = b.as_ptr().add(c_off);
                    let b0 = _mm512_loadu_ps(bp);
                    let b1 = _mm512_loadu_ps(bp.add(16));
                    let b2 = _mm512_loadu_ps(bp.add(32));
                    let b3 = _mm512_loadu_ps(bp.add(48));
                    for row in 0..n {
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
                        let op = out.as_mut_ptr().add(row * d_out + c_off);
                        _mm512_storeu_ps(op, c0);
                        _mm512_storeu_ps(op.add(16), c1);
                        _mm512_storeu_ps(op.add(32), c2);
                        _mm512_storeu_ps(op.add(48), c3);
                    }
                }
            }
            if col < d_out {
                let rem = d_out - col;
                let panel_base = full_panels * panel_elems;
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

    #[test]
    fn wave37b_gemm_packed64_narrow_bit_exact_parity() {
        #[cfg(target_arch = "x86_64")]
        {
            if active_tier() != SimdTier::Avx512 {
                return;
            }
            let mut rng = SplitMix64::new(0x37B0_0001);
            let ms = [1usize, 2, 3, 4, 5, 7, 16, 64];
            let ks = [1usize, 15, 16, 64, 128, 192, 1344];
            let os = [1usize, 15, 16, 31, 32, 33, 47, 48, 49, 63, 64, 65, 96, 112];

            // Pre-generate large random pools once so debug runs stay fast.
            let max_m = *ms.iter().max().unwrap();
            let max_k = *ks.iter().max().unwrap();
            let max_o = *os.iter().max().unwrap();
            let x_pool: Vec<f32> = (0..max_m * max_k).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let w_pool: Vec<f32> = (0..max_k * max_o).map(|_| rng.next_f32() * 0.5 - 0.25).collect();
            let b_nonzero: Vec<f32> = (0..max_o).map(|_| rng.next_f32() * 0.4 - 0.2).collect();
            let b_zero = vec![0.0f32; max_o];

            let mut w_packed_buf = vec![0.0f32; pack_o64_len(max_k, max_o)];
            let mut out_old = vec![0.0f32; max_m * max_o];
            let mut out_new = vec![0.0f32; max_m * max_o];

            for &k in &ks {
                for &o in &os {
                    let wp_len = pack_o64_len(k, o);
                    pack_matrix_o64_into(&w_pool[..k * o], k, o, &mut w_packed_buf[..wp_len]);
                    for &m in &ms {
                        let x = &x_pool[..m * k];
                        for (has_bias, b_src) in [(false, &b_zero[..o]), (true, &b_nonzero[..o])] {
                            out_old[..m * o].fill(f32::NAN);
                            out_new[..m * o].fill(f32::NAN);
                            unsafe {
                                ref_old_avx512_gemm_packed64(
                                    m,
                                    k,
                                    o,
                                    x,
                                    &w_packed_buf[..wp_len],
                                    b_src,
                                    &mut out_old[..m * o],
                                );
                                avx512::gemm_packed64_impl::<false>(
                                    m,
                                    k,
                                    o,
                                    x,
                                    &w_packed_buf[..wp_len],
                                    b_src,
                                    &mut out_new[..m * o],
                                );
                            }
                            for idx in 0..m * o {
                                assert_eq!(
                                    out_old[idx].to_bits(),
                                    out_new[idx].to_bits(),
                                    "0-ULP parity mismatch at M={m} K={k} O={o} bias={has_bias} idx={idx}: old={} new={}",
                                    out_old[idx],
                                    out_new[idx],
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "Wave 37B Zen-5 interleaved A/B narrow FP32 head microbench: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn wave37b_narrow_fp32_head_bench -- --ignored --nocapture"]
    fn wave37b_narrow_fp32_head_bench() {
        #[cfg(target_arch = "x86_64")]
        {
            if active_tier() != SimdTier::Avx512 {
                eprintln!("skip: requires AVX-512");
                return;
            }
            let mut rng = SplitMix64::new(0x37B0_AB01);
            let cases: &[(&str, usize, usize, usize, usize)] = &[
                ("ItemForge_1344x32", 1, 1344, 32, 4000),
                ("ItemForge_1344x32", 16, 1344, 32, 600),
                ("CodeDungeon_64x48", 1, 64, 48, 30000),
                ("CodeDungeon_64x48", 64, 64, 48, 1500),
                ("CodeDungeon_128x48", 1, 128, 48, 20000),
                ("CodeDungeon_128x48", 64, 128, 48, 1000),
                ("V4_192x32", 1, 192, 32, 20000),
                ("V4_192x32", 4, 192, 32, 8000),
                ("V4_192x32", 16, 192, 32, 3000),
                ("V4_192x32", 64, 192, 32, 800),
                ("V4_192x48", 1, 192, 48, 20000),
                ("V4_192x48", 4, 192, 48, 8000),
                ("V4_192x48", 16, 192, 48, 2500),
                ("V4_192x48", 64, 192, 48, 700),
                ("MoE_Router_192x16", 1, 192, 16, 30000),
                ("MoE_Router_192x16", 16, 192, 16, 5000),
                ("MoE_Router_192x16", 64, 192, 16, 1500),
                ("MoE_Router_192x16", 256, 192, 16, 400),
            ];

            eprintln!("\n=== Wave 37B Interleaved A/B: old vs new avx512::gemm_packed64 ===");
            let rounds = 15usize;
            for &(label, m, k, o, iters) in cases {
                let x: Vec<f32> = (0..m * k).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let w: Vec<f32> = (0..k * o).map(|_| rng.next_f32() * 0.5 - 0.25).collect();
                let b: Vec<f32> = (0..o).map(|_| rng.next_f32() * 0.4 - 0.2).collect();
                let wp = pack_matrix_o64(&w, k, o);
                let mut out_a = vec![0.0f32; m * o];
                let mut out_b = vec![0.0f32; m * o];

                // Verify 0-ULP bit-exact parity before timing.
                unsafe {
                    ref_old_avx512_gemm_packed64(m, k, o, &x, wp.as_slice(), &b, &mut out_a);
                    avx512::gemm_packed64_impl::<false>(m, k, o, &x, wp.as_slice(), &b, &mut out_b);
                }
                for (i, (&va, &vb)) in out_a.iter().zip(&out_b).enumerate() {
                    assert_eq!(va.to_bits(), vb.to_bits(), "mismatch at {label} B={m} idx={i}");
                }

                let mut t_old = Vec::with_capacity(rounds);
                let mut t_new = Vec::with_capacity(rounds);
                for _ in 0..rounds {
                    let ta = Instant::now();
                    for _ in 0..iters {
                        unsafe {
                            ref_old_avx512_gemm_packed64(
                                m,
                                k,
                                o,
                                black_box(&x),
                                black_box(wp.as_slice()),
                                black_box(&b),
                                black_box(&mut out_a),
                            );
                        }
                        black_box(out_a[0]);
                    }
                    t_old.push(ta.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let tb = Instant::now();
                    for _ in 0..iters {
                        unsafe {
                            avx512::gemm_packed64_impl::<false>(
                                m,
                                k,
                                o,
                                black_box(&x),
                                black_box(wp.as_slice()),
                                black_box(&b),
                                black_box(&mut out_b),
                            );
                        }
                        black_box(out_b[0]);
                    }
                    t_new.push(tb.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }
                t_old.sort_by(f64::total_cmp);
                t_new.sort_by(f64::total_cmp);
                let old_min = t_old[0];
                let old_med = t_old[rounds / 2];
                let new_min = t_new[0];
                let new_med = t_new[rounds / 2];
                eprintln!(
                    "  {label:20} B={m:3} | old={old_med:7.3}us (min {old_min:7.3}) -> new={new_med:7.3}us (min {new_min:7.3}) | med={:5.2}x min={:5.2}x",
                    old_med / new_med,
                    old_min / new_min,
                );
            }
        }
    }

    #[test]
    fn wave46a_avx2_gemm_packed64_and_w4_f16c_vs_soft_bit_exact() {
        #[cfg(target_arch = "x86_64")]
        {
            if !std::arch::is_x86_feature_detected!("avx2")
                || !std::arch::is_x86_feature_detected!("fma")
            {
                return;
            }
            let mut rng = SplitMix64::new(0x46A0_1111);

            // 1. Direct 0-ULP parity for avx2::gemm_packed64 B=1 multi-acc vs avx512::gemm_packed64
            // (and vs scalar FMA reference on AVX2-only hosts).
            let ks = [1usize, 3, 4, 31, 32, 33, 64, 192, 512];
            let os = [1usize, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 96, 112, 128];
            for &k in &ks {
                for &o in &os {
                    let x: Vec<f32> = (0..k).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                    let w: Vec<f32> = (0..k * o).map(|_| rng.next_f32() * 0.5 - 0.25).collect();
                    let b: Vec<f32> = (0..o).map(|_| rng.next_f32() * 0.4 - 0.2).collect();
                    let wp = pack_matrix_o64(&w, k, o);
                    let mut out_avx2 = vec![f32::NAN; o];
                    unsafe {
                        avx2::gemm_packed64_impl::<false>(1, k, o, &x, wp.as_slice(), &b, &mut out_avx2);
                    }
                    // Exact scalar FMA reference in identical ascending K order.
                    let mut out_ref = b.clone();
                    for (i, &xi) in x.iter().enumerate() {
                        let w_row = &w[i * o..(i + 1) * o];
                        for j in 0..o {
                            out_ref[j] = xi.mul_add(w_row[j], out_ref[j]);
                        }
                    }
                    for j in 0..o {
                        assert_eq!(
                            out_avx2[j].to_bits(),
                            out_ref[j].to_bits(),
                            "avx2::gemm_packed64 B=1 0-ULP mismatch K={k} O={o} j={j}: {} vs {}",
                            out_avx2[j],
                            out_ref[j]
                        );
                    }
                }
            }

            // 2. Direct 0-ULP parity of w4_avx2::gemm_nnz_f16c vs w4_avx2::gemm_nnz_soft (covers
            // software fallback even on F16C-capable CPUs!).
            if std::arch::is_x86_feature_detected!("f16c") {
                for &(n, k_pad32, d_out) in &[(1usize, 64usize, 17usize), (5, 96, 48), (4, 128, 65)] {
                    let o_pad16 = d_out.div_ceil(16) * 16;
                    let n_groups = k_pad32 / 32;
                    let o_blocks = o_pad16 / 16;
                    let nibbles: Vec<u8> = (0..o_blocks * n_groups * 256)
                        .map(|_| rng.next_u64() as u8)
                        .collect();
                    let scales: Vec<u16> = (0..o_blocks * n_groups * 16)
                        .map(|_| {
                            let v = (rng.next_f32() * 2.0 - 1.0) * 0.25;
                            crate::v4_config::f32_to_f16(v)
                        })
                        .collect();
                    let w_sum_scaled: Vec<f32> = (0..o_pad16)
                        .map(|_| rng.next_f32() * 2.0 - 1.0)
                        .collect();
                    let x_u7: Vec<u8> = (0..n * k_pad32)
                        .map(|_| (rng.next_u64() & 0x7F) as u8)
                        .collect();
                    let x_scales: Vec<f32> = (0..n).map(|_| 0.01 + rng.next_f32() * 0.1).collect();
                    let x_mins: Vec<f32> = (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                    let neg_gsum: Vec<i32> = (0..n * n_groups)
                        .map(|_| -((rng.next_u64() % 4096) as i32))
                        .collect();
                    let mut active_groups = vec![0u32; n * n_groups];
                    let mut group_counts = vec![0usize; n];
                    for r in 0..n {
                        let mut cnt = 0usize;
                        for g in 0..n_groups {
                            let mask8 = ((rng.next_u64() & 0xFF) as u32).max(1);
                            active_groups[r * n_groups + cnt] = ((g as u32) << 8) | mask8;
                            cnt += 1;
                        }
                        group_counts[r] = cnt;
                    }
                    let bias: Vec<f32> = (0..d_out).map(|_| rng.next_f32() - 0.5).collect();
                    let mut out_f16c = vec![0.0f32; n * d_out];
                    let mut out_soft = vec![0.0f32; n * d_out];
                    unsafe {
                        w8_w4_nnz::w4_avx2_test_f16c_vs_soft(
                            n,
                            d_out,
                            k_pad32,
                            o_pad16,
                            n_groups,
                            &nibbles,
                            &scales,
                            &w_sum_scaled,
                            &x_u7,
                            &x_scales,
                            &x_mins,
                            &neg_gsum,
                            &active_groups,
                            &group_counts,
                            n_groups,
                            Some(&bias),
                            &mut out_f16c,
                            &mut out_soft,
                        );
                    }
                    for idx in 0..n * d_out {
                        assert_eq!(
                            out_f16c[idx].to_bits(),
                            out_soft[idx].to_bits(),
                            "w4_avx2 f16c vs soft mismatch n={n} k={k_pad32} o={d_out} idx={idx}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn wave47c_gemm_packed64_add_bit_exact_all_tiers_and_shapes() {
        let mut rng = cortex_env::SplitMix64::new(0x47C0_0001);
        let tiers: Vec<SimdTier> = [SimdTier::Scalar, SimdTier::Avx2, SimdTier::Avx512]
            .into_iter()
            .filter(|t| t.is_supported_on_host())
            .collect();
        let ns = [1usize, 2, 4, 6, 8, 9];
        let ds = [7usize, 16, 17, 32, 48, 49, 64, 65, 96, 128, 192];

        for &n in &ns {
            for &d in &ds {
                let k = if d >= 128 { 37 } else { 29 };
                let x: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let w: Vec<f32> = (0..k * d).map(|_| rng.next_f32() * 0.5 - 0.25).collect();
                let b: Vec<f32> = (0..d).map(|_| rng.next_f32() * 0.4 - 0.2).collect();
                let res: Vec<f32> = (0..n * d).map(|_| rng.next_f32() * 3.0 - 1.5).collect();
                let wp = pack_matrix_o64(&w, k, d);

                for &tier in &tiers {
                    let mut ref_tmp = vec![0.0f32; n * d];
                    let mut ref_out = res.clone();
                    gemm_packed64(tier, n, k, d, &x, wp.as_slice(), &b, &mut ref_tmp);
                    add_inplace(tier, &mut ref_out, &ref_tmp);

                    let mut fused_out = res.clone();
                    gemm_packed64_add(tier, n, k, d, &x, wp.as_slice(), &b, &mut fused_out);

                    for idx in 0..n * d {
                        assert_eq!(
                            fused_out[idx].to_bits(),
                            ref_out[idx].to_bits(),
                            "gemm_packed64_add 0-ULP mismatch tier={tier:?} n={n} k={k} d={d} idx={idx}: {} vs {}",
                            fused_out[idx],
                            ref_out[idx]
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "Wave 47C interleaved A/B benchmark: gemm_packed64+add_inplace vs gemm_packed64_add"]
    fn bench_wave47c_gemm_packed64_add_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut rng = cortex_env::SplitMix64::new(0x47C0_BE4C);
        let tiers: Vec<SimdTier> = [SimdTier::Avx512, SimdTier::Avx2]
            .into_iter()
            .filter(|t| t.is_supported_on_host())
            .collect();
        let shapes = [
            ("V4_o_N1_192x192", 1usize, 192usize, 192usize, 8_000usize),
            ("V4_o_N16_192x192", 16, 192, 192, 1_500),
            ("V4_o_N32_192x192", 32, 192, 192, 800),
            ("V4_down_N32_512x192", 32, 512, 192, 400),
            ("V4_o_N64_192x192", 64, 192, 192, 400),
            ("Spatial_N256_32x32", 256, 32, 32, 1_200),
            ("Spatial_N256_64x64", 256, 64, 64, 500),
            ("Dense_N1_256x128", 1, 256, 128, 8_000),
            ("Dense_N64_512x256", 64, 512, 256, 200),
        ];

        println!(
            "\n=== Wave 47C Part 1 Interleaved A/B: gemm_packed64+add_inplace vs gemm_packed64_add ==="
        );
        println!(
            "{:<22} {:<8} {:>10} {:>10} {:>9}",
            "SHAPE", "TIER", "OLD_p50_us", "NEW_p50_us", "DELTA_%"
        );

        let rounds = 21usize;
        for &(label, n, k, d, iters) in &shapes {
            let x: Vec<f32> = (0..n * k).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let w: Vec<f32> = (0..k * d).map(|_| rng.next_f32() * 0.5 - 0.25).collect();
            let b: Vec<f32> = (0..d).map(|_| rng.next_f32() * 0.2 - 0.1).collect();
            let res: Vec<f32> = (0..n * d).map(|_| rng.next_f32() * 1.0 - 0.5).collect();
            let wp = pack_matrix_o64(&w, k, d);
            let mut tmp = vec![0.0f32; n * d];
            let mut out_old = res.clone();
            let mut out_new = res.clone();

            for &tier in &tiers {
                let mut old_us = Vec::with_capacity(rounds);
                let mut new_us = Vec::with_capacity(rounds);
                // Warmup
                for _ in 0..5 {
                    gemm_packed64(tier, n, k, d, &x, wp.as_slice(), &b, &mut tmp);
                    add_inplace(tier, &mut out_old, &tmp);
                    gemm_packed64_add(tier, n, k, d, &x, wp.as_slice(), &b, &mut out_new);
                }
                // Interleaved A-B / B-A rounds
                for r in 0..rounds {
                    let run_old = |out: &mut [f32], t: &mut [f32]| -> f64 {
                        out.copy_from_slice(&res);
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            gemm_packed64(
                                tier,
                                n,
                                k,
                                d,
                                black_box(&x),
                                black_box(wp.as_slice()),
                                black_box(&b),
                                black_box(t),
                            );
                            add_inplace(tier, black_box(out), black_box(t));
                        }
                        black_box(out[0]);
                        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
                    };
                    let run_new = |out: &mut [f32]| -> f64 {
                        out.copy_from_slice(&res);
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            gemm_packed64_add(
                                tier,
                                n,
                                k,
                                d,
                                black_box(&x),
                                black_box(wp.as_slice()),
                                black_box(&b),
                                black_box(out),
                            );
                        }
                        black_box(out[0]);
                        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
                    };
                    if r % 2 == 0 {
                        old_us.push(run_old(&mut out_old, &mut tmp));
                        new_us.push(run_new(&mut out_new));
                    } else {
                        new_us.push(run_new(&mut out_new));
                        old_us.push(run_old(&mut out_old, &mut tmp));
                    }
                }
                old_us.sort_by(f64::total_cmp);
                new_us.sort_by(f64::total_cmp);
                let o50 = old_us[rounds / 2];
                let n50 = new_us[rounds / 2];
                let dp = (n50 - o50) / o50 * 100.0;
                println!(
                    "{:<22} {:<8} {:>10.3} {:>10.3} {:>+8.2}%",
                    label,
                    tier.name(),
                    o50,
                    n50,
                    dp
                );
            }
        }
    }
}
