//! Exact activations, HL-Gauss distributional value helpers, and MoE entropy utilities.

use crate::config::{HL_VMAX, HL_VMIN};

/// Abramowitz & Stegun 7.1.26 approximation of `erf(x)` (max abs error <= 1.5e-7).
#[allow(clippy::excessive_precision)]
#[inline]
pub fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Exact GELU matching Burn's `activation::gelu`.
#[inline]
pub fn gelu_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * core::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Exact SiLU / Swish activation (`x * sigmoid(x)`) matching Burn's `activation::silu`.
#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

/// Shannon entropy (nats) of a discrete gate distribution (max = `ln(gates.len())`).
#[inline]
pub fn router_entropy(gates: &[f32]) -> f32 {
    let mut h = 0.0f32;
    for &p in gates {
        if p > 1e-12 {
            h -= p * p.ln();
        }
    }
    h
}

/// Computes HL-Gauss target histogram over `value_bins` uniform bins spanning `[-1.0, 1.0]`
/// with standard `sigma = 0.75 * bin_width` (Farebrother et al., 2024).
pub fn hl_gauss_target(y: f32, value_bins: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; value_bins];
    hl_gauss_target_into(y, &mut out);
    out
}

pub fn hl_gauss_target_into(y: f32, out: &mut [f32]) {
    let bins = out.len();
    assert!(bins >= 3, "value_bins must be >= 3");
    let y = y.clamp(HL_VMIN, HL_VMAX);
    let bin_width = (HL_VMAX - HL_VMIN) / bins as f32;
    let sigma = 0.75 * bin_width;
    let inv_denom = core::f32::consts::FRAC_1_SQRT_2 / sigma;

    let mut prev_cdf = 0.5 * (1.0 + erf_f32((HL_VMIN - y) * inv_denom));
    let mut sum = 0.0f32;
    for (i, slot) in out.iter_mut().enumerate() {
        let edge_hi = HL_VMIN + (i + 1) as f32 * bin_width;
        let next_cdf = 0.5 * (1.0 + erf_f32((edge_hi - y) * inv_denom));
        let p = (next_cdf - prev_cdf).max(0.0);
        *slot = p;
        sum += p;
        prev_cdf = next_cdf;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in out.iter_mut() {
            *p *= inv;
        }
    } else {
        out[bins / 2] = 1.0;
    }
}

/// Decodes HL-Gauss logits of length `value_bins` into expected scalar value in `[-1.0, 1.0]`.
#[inline]
pub fn hl_gauss_expectation(logits: &[f32]) -> f32 {
    let bins = logits.len();
    if bins == 0 {
        return 0.0;
    }
    let bin_width = (HL_VMAX - HL_VMIN) / bins as f32;
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    let mut weighted = 0.0f32;
    for (i, &l) in logits.iter().enumerate() {
        let w = (l - max_l).exp();
        let center = HL_VMIN + (i as f32 + 0.5) * bin_width;
        sum += w;
        weighted += w * center;
    }
    if sum > 0.0 { weighted / sum } else { 0.0 }
}

/// Returns the uniform bin centers for `value_bins` in `[-1.0, 1.0]`.
pub fn hl_gauss_bin_centers(value_bins: usize) -> Vec<f32> {
    let bin_width = (HL_VMAX - HL_VMIN) / value_bins as f32;
    (0..value_bins)
        .map(|i| HL_VMIN + (i as f32 + 0.5) * bin_width)
        .collect()
}
