//! Native `W4Group32 / u7` direct nibble-unpacking SIMD engine (`AVX-512 VNNI` -> `AVX-VNNI` ->
//! `AVX2` -> `Scalar`), zero-duplicate-RAM `CpuV4W4Net`, and native `.cbin` v5 `W4Group32` loader.
//!
//! Unlike `CpuV4VnniNet::load_cbin_v5_vnni` (which expands `W4Group32` into per-column `W8` at
//! load time, doubling resident weight memory and losing per-32-group precision), `CpuV4W4Net`
//! keeps weights natively packed at 4 bits/weight with exact per-32-element `f16` group scales:
//! - Resident quantized matrix footprint is ~`0.55×` of `W8` (`192×3` trunk+val fits 100% inside
//!   Zen 5's 1 MB L2 cache; `96×2` fits in `< 260 KB`).
//! - Zero double-quantization loss: preserves the exact per-32-group `f16` scales from `.cbin` v5
//!   `W4Group32` checkpoints.
//! - Algebraic nibble-bias trick: stores `nib = (q + 8) as u8` (`nib in 0..=15`, `q in -8..=+7`)
//!   and initializes each group's `i32` accumulator to `-8 * sum_{k in group}(u7[k])`. This
//!   eliminates `vpshufb`/`vpsubb` weight bias subtraction from the inner loop (only `vpandq` +
//!   `vpsrlw` + `vpandq` per 128 weights!) AND allows AVX2 to accumulate an entire 32-element group
//!   in `i16` (`8 * 2 * 127 * 15 = 30,480 <= 32,767`, zero saturation!) before a single `vpmaddwd`.
//! - Every backend (`Avx512Vnni`, `AvxVnni`, `Avx2`, `Scalar`) produces bit-exact identical group
//!   `i32` dot products and `f32` GEMM outputs.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use crate::config::LAYER_NORM_EPS;
use crate::layer0_delta_cache::Layer0DeltaCache;
use crate::simd::{self, AlignedBuf, SimdTier};
use crate::v4_config::{
    CbinFormat, PairBiasSpec, RMS_NORM_EPS, V4Config, V4WeightLayout, f16_to_f32, f32_to_f16,
    load_cbin_v4, read_cbin_v5_compressed_header_from,
};
use crate::v4_cpu::{
    CpuV4Net, CpuV4Scratch, CpuV4Value, PackedSmolgen, PackedV4Weights, V4AdaptiveOutput,
    V4Refinement, V4StateRef, adaptive_outputs_all_finite, blend_half_inplace, decode_v4_value,
    next_batch_chunk_end, next_model_gen,
};
use crate::v4_vnni::{VnniBackend, active_vnni_backend, read_finite_f32_vec};
#[cfg(test)]
use crate::v4_vnni::{quantize_activations_u7, quantize_row_u7_with_extrema};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// 64-byte aligned `u8` storage for `[O/16, n_groups, 4, 16, 4]` packed nibble panels.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
struct Align64U8([u8; 64]);

#[derive(Debug, Clone)]
pub(crate) struct AlignedU8Buf {
    blocks: Vec<Align64U8>,
}

impl AlignedU8Buf {
    fn filled(len: usize, val: u8) -> Self {
        let n_blocks = len.div_ceil(64);
        Self {
            blocks: vec![Align64U8([val; 64]); n_blocks],
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: Align64U8 is #[repr(C, align(64))] wrapping [u8; 64] with no padding.
        unsafe {
            core::slice::from_raw_parts(self.blocks.as_ptr().cast::<u8>(), self.blocks.len() * 64)
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: Align64U8 is #[repr(C, align(64))] wrapping [u8; 64] with no padding.
        unsafe {
            core::slice::from_raw_parts_mut(
                self.blocks.as_mut_ptr().cast::<u8>(),
                self.blocks.len() * 64,
            )
        }
    }
}

/// 32-byte aligned `u16` storage for `[O/16, n_groups, 16]` IEEE-754 `f16` per-group scales.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy)]
struct Align32U16([u16; 16]);

#[derive(Debug, Clone)]
pub(crate) struct AlignedU16Buf {
    blocks: Vec<Align32U16>,
}

impl AlignedU16Buf {
    fn zeros(len: usize) -> Self {
        let n_blocks = len.div_ceil(16);
        Self {
            blocks: vec![Align32U16([0; 16]); n_blocks],
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u16] {
        // SAFETY: Align32U16 is #[repr(C, align(32))] wrapping [u16; 16] with no padding.
        unsafe {
            core::slice::from_raw_parts(self.blocks.as_ptr().cast::<u16>(), self.blocks.len() * 16)
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u16] {
        // SAFETY: Align32U16 is #[repr(C, align(32))] wrapping [u16; 16] with no padding.
        unsafe {
            core::slice::from_raw_parts_mut(
                self.blocks.as_mut_ptr().cast::<u16>(),
                self.blocks.len() * 16,
            )
        }
    }
}

/// Neutral packed byte: both low and high nibbles equal `8` (`q = 8 - 8 = 0`).
const NEUTRAL_W4_BYTE: u8 = 0x88;

/// Native `W4Group32` (`G = 32`, symmetric `q in [-7..+7]` stored as `nib = (q + 8) in [0..=15]`)
/// weight matrix packed for direct nibble-unpacking VNNI microkernels.
///
/// Memory layout:
/// - `nibbles`: `[O/16, n_groups, 4 (pairs of 4-K blocks), 16 (output lanes), 4 (bytes)]`
///   where each 64-byte block holds `kg = 2*p` in the low nibble (`& 0x0F`) and `kg = 2*p + 1`
///   in the high nibble (`>> 4`). Each `(ob, g)` block is exactly `256` bytes = 4× 64-byte ZMMs.
/// - `group_scales_f16`: `[O/16, n_groups, 16]` IEEE-754 `f16` (`u16`, 32 bytes per group ->
///   1× `vcvtph2ps` ZMM load per group!).
/// - `total_w_sum_scaled`: `[o_pad16]` precomputed `sum_g (group_scale[g, o] * sum_{k in g} q[k, o])`,
///   so the activation-min correction `x_min * total_w_sum_scaled[o]` is a single epilogue FMA.
#[derive(Debug, Clone)]
pub struct PackedW4Group32Matrix {
    d_in: usize,
    d_out: usize,
    k_pad32: usize,
    o_pad16: usize,
    n_groups: usize,
    pub(crate) nibbles: AlignedU8Buf,
    pub(crate) group_scales_f16: AlignedU16Buf,
    total_w_sum_scaled: AlignedBuf,
}

impl PackedW4Group32Matrix {
    fn alloc(d_in: usize, d_out: usize) -> Self {
        let k_pad32 = d_in.div_ceil(32) * 32;
        let o_pad16 = d_out.div_ceil(16) * 16;
        let n_groups = k_pad32 / 32;
        Self {
            d_in,
            d_out,
            k_pad32,
            o_pad16,
            n_groups,
            nibbles: AlignedU8Buf::filled((o_pad16 / 16) * n_groups * 256, NEUTRAL_W4_BYTE),
            group_scales_f16: AlignedU16Buf::zeros((o_pad16 / 16) * n_groups * 16),
            total_w_sum_scaled: AlignedBuf::zeros(o_pad16),
        }
    }

    #[inline]
    pub const fn d_in(&self) -> usize {
        self.d_in
    }

    #[inline]
    pub const fn d_out(&self) -> usize {
        self.d_out
    }

    #[inline]
    pub const fn k_pad32(&self) -> usize {
        self.k_pad32
    }

    #[inline]
    pub const fn o_pad16(&self) -> usize {
        self.o_pad16
    }

    #[inline]
    pub const fn n_groups(&self) -> usize {
        self.n_groups
    }

    /// Resident heap bytes held by this native W4Group32 matrix (nibbles + f16 scales + zp sum).
    #[inline]
    pub fn resident_bytes(&self) -> usize {
        self.nibbles.as_slice().len()
            + self.group_scales_f16.as_slice().len() * 2
            + self.total_w_sum_scaled.as_slice().len() * 4
    }

    /// Quantizes row-major `[d_in, d_out]` FP32 weights directly into native `W4Group32` panels,
    /// returning `Err` if lengths mismatch, any weight is `NaN`/`Inf`, or any per-32-group scale
    /// overflows FP16 (`max_abs / 7.0 > 65504.0`).
    pub fn try_from_f32(src: &[f32], d_in: usize, d_out: usize) -> Result<Self, &'static str> {
        if src.len() != d_in.saturating_mul(d_out) {
            return Err("PackedW4Group32Matrix: weight slice length mismatch");
        }
        let mut mat = Self::alloc(d_in, d_out);
        mat.try_update_from_f32(src)?;
        Ok(mat)
    }

    /// Quantizes row-major `[d_in, d_out]` FP32 weights directly into native `W4Group32` panels,
    /// matching `.cbin` v5 `W4Group32` (`f16` per-32-group scales, symmetric `q in [-7..+7]`) bit-for-bit.
    /// Panics with a diagnostic if any weight is `NaN` or `Inf`.
    pub fn from_f32(src: &[f32], d_in: usize, d_out: usize) -> Self {
        Self::try_from_f32(src, d_in, d_out).unwrap_or_else(|err| {
            panic!("PackedW4Group32Matrix::from_f32 (d_in={d_in}, d_out={d_out}): {err}")
        })
    }

    /// Re-quantizes `[d_in, d_out]` FP32 weights in-place with **0 heap allocations**,
    /// returning `Err` without mutating `self` if any weight is `NaN`, `Inf`, or overflows
    /// the FP16 per-32-group scale (`max_abs / 7.0 > 65504.0`).
    pub fn try_update_from_f32(&mut self, src: &[f32]) -> Result<(), &'static str> {
        if src.len() != self.d_in * self.d_out {
            return Err("PackedW4Group32Matrix: weight slice length mismatch");
        }
        if src.iter().any(|&v| !v.is_finite()) {
            return Err("PackedW4Group32Matrix: non-finite weight (NaN or Inf)");
        }
        if src.iter().any(|&v| crate::v4_vnni::w4_raw_scale_overflows_f16(v)) {
            return Err("PackedW4Group32Matrix: weight overflows FP16 group scale");
        }
        let d_in = self.d_in;
        let d_out = self.d_out;
        let n_groups = self.n_groups;
        let dst_nib = self.nibbles.as_mut_slice();
        dst_nib.fill(NEUTRAL_W4_BYTE);
        let dst_sc = self.group_scales_f16.as_mut_slice();
        dst_sc.fill(0);
        let dst_sum = self.total_w_sum_scaled.as_mut_slice();
        dst_sum.fill(0.0);

        for o in 0..d_out {
            let ob = o / 16;
            let lane = o % 16;
            let mut total_sum = 0.0f32;
            for g in 0..n_groups {
                let k0 = g * 32;
                let k1 = (k0 + 32).min(d_in);
                let mut max_abs = 0.0f32;
                for k in k0..k1 {
                    let a = src[k * d_out + o].abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let raw_scale = if max_abs > 1e-12 { max_abs / 7.0 } else { 0.0 };
                let sh = f32_to_f16(raw_scale);
                let eff_scale = f16_to_f32(sh);
                let inv_scale = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };

                let ob_g = ob * n_groups + g;
                dst_sc[ob_g * 16 + lane] = sh;

                let base = ob_g * 256;
                let mut g_qsum = 0i32;
                for p in 0..4 {
                    let p_base = base + p * 64 + lane * 4;
                    for kb in 0..4 {
                        let k_lo = k0 + p * 8 + kb;
                        let k_hi = k_lo + 4;
                        let q_lo = if k_lo < k1 {
                            (src[k_lo * d_out + o] * inv_scale)
                                .round_ties_even()
                                .clamp(-7.0, 7.0) as i8
                        } else {
                            0i8
                        };
                        let q_hi = if k_hi < k1 {
                            (src[k_hi * d_out + o] * inv_scale)
                                .round_ties_even()
                                .clamp(-7.0, 7.0) as i8
                        } else {
                            0i8
                        };
                        g_qsum += (q_lo as i32) + (q_hi as i32);
                        let n_lo = (q_lo + 8) as u8;
                        let n_hi = (q_hi + 8) as u8;
                        dst_nib[p_base + kb] = (n_lo & 0x0F) | ((n_hi & 0x0F) << 4);
                    }
                }
                total_sum += (g_qsum as f32) * eff_scale;
            }
            if !total_sum.is_finite() {
                return Err("PackedW4Group32Matrix: non-finite total_w_sum_scaled");
            }
            dst_sum[o] = total_sum;
        }
        Ok(())
    }

    /// Re-quantizes `[d_in, d_out]` FP32 weights in-place with **0 heap allocations**.
    /// Panics with a diagnostic if any weight is `NaN` or `Inf`.
    pub fn update_from_f32(&mut self, src: &[f32]) {
        self.try_update_from_f32(src).unwrap_or_else(|err| {
            panic!(
                "PackedW4Group32Matrix::update_from_f32 (d_in={}, d_out={}): {err}",
                self.d_in, self.d_out
            )
        });
    }

    /// Fallibly quantizes and concatenates four `[d_in, d_out_part]` row-major FP32 matrices
    /// along the output dimension, returning `Err` on dimension/length mismatch, non-finite
    /// weights, or FP16 group-scale overflow.
    pub fn try_from_concat4_f32(
        s0: &[f32],
        s1: &[f32],
        s2: &[f32],
        s3: &[f32],
        d_in: usize,
        d_out_part: usize,
    ) -> Result<Self, &'static str> {
        if !d_out_part.is_multiple_of(16) {
            return Err("PackedW4Group32Matrix: concat4 d_out_part must be a multiple of 16");
        }
        let m0 = Self::try_from_f32(s0, d_in, d_out_part)?;
        let m1 = Self::try_from_f32(s1, d_in, d_out_part)?;
        let m2 = Self::try_from_f32(s2, d_in, d_out_part)?;
        let m3 = Self::try_from_f32(s3, d_in, d_out_part)?;
        Ok(Self::concat4(&m0, &m1, &m2, &m3))
    }

    pub(crate) fn concat4(m0: &Self, m1: &Self, m2: &Self, m3: &Self) -> Self {
        let d_in = m0.d_in;
        let d_part = m0.d_out;
        debug_assert_eq!(d_part % 16, 0);
        let mut out = Self::alloc(d_in, 4 * d_part);
        let part_nib_len = (m0.o_pad16 / 16) * m0.n_groups * 256;
        let part_sc_len = (m0.o_pad16 / 16) * m0.n_groups * 16;
        let dst_nib = out.nibbles.as_mut_slice();
        let dst_sc = out.group_scales_f16.as_mut_slice();
        let dst_sum = out.total_w_sum_scaled.as_mut_slice();
        for (i, m) in [m0, m1, m2, m3].iter().enumerate() {
            debug_assert_eq!(m.d_in, d_in);
            debug_assert_eq!(m.d_out, d_part);
            dst_nib[i * part_nib_len..(i + 1) * part_nib_len]
                .copy_from_slice(&m.nibbles.as_slice()[..part_nib_len]);
            dst_sc[i * part_sc_len..(i + 1) * part_sc_len]
                .copy_from_slice(&m.group_scales_f16.as_slice()[..part_sc_len]);
            dst_sum[i * d_part..(i + 1) * d_part]
                .copy_from_slice(&m.total_w_sum_scaled.as_slice()[..d_part]);
        }
        out
    }

    /// Reads a `.cbin` v5 `W4Group32` matrix straight into native packed 4-bit panels with
    /// **zero W8 expansion and zero double quantization**.
    pub(crate) fn read_cbin_v5_w4_group32<R: Read>(r: &mut R, d_in: usize, d_out: usize) -> io::Result<Self> {
        let mut mat = Self::alloc(d_in, d_out);
        let n_groups = mat.n_groups;
        let packed_col_bytes = d_in.div_ceil(2);

        let mut raw_scales = vec![0u8; d_out * n_groups * 2];
        r.read_exact(&mut raw_scales)?;
        let mut raw_packed = vec![0u8; d_out * packed_col_bytes];
        r.read_exact(&mut raw_packed)?;

        let dst_nib = mat.nibbles.as_mut_slice();
        let dst_sc = mat.group_scales_f16.as_mut_slice();
        let dst_sum = mat.total_w_sum_scaled.as_mut_slice();

        for o in 0..d_out {
            let ob = o / 16;
            let lane = o % 16;
            let s_off = o * n_groups * 2;
            let p_row = &raw_packed[o * packed_col_bytes..(o + 1) * packed_col_bytes];
            let mut total_sum = 0.0f32;

            for g in 0..n_groups {
                let sh = u16::from_le_bytes([
                    raw_scales[s_off + g * 2],
                    raw_scales[s_off + g * 2 + 1],
                ]);
                let eff_scale = f16_to_f32(sh);
                if !eff_scale.is_finite() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "non-finite W4Group32 f16 scale (bits=0x{sh:04x}) at out={o}, group={g}"
                        ),
                    ));
                }
                let ob_g = ob * n_groups + g;
                dst_sc[ob_g * 16 + lane] = sh;

                let k0 = g * 32;
                let base = ob_g * 256;
                let mut g_qsum = 0i32;

                let decode_q = |k: usize| -> io::Result<i8> {
                    if k >= d_in {
                        return Ok(0);
                    }
                    let byte = p_row[k / 2];
                    let nib = if (k & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                    if nib > 14 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid W4Group32 nibble value {nib} > 14"),
                        ));
                    }
                    Ok((nib as i8) - 7)
                };

                for p in 0..4 {
                    let p_base = base + p * 64 + lane * 4;
                    for kb in 0..4 {
                        let k_lo = k0 + p * 8 + kb;
                        let k_hi = k_lo + 4;
                        let q_lo = decode_q(k_lo)?;
                        let q_hi = decode_q(k_hi)?;
                        g_qsum += (q_lo as i32) + (q_hi as i32);
                        let n_lo = (q_lo + 8) as u8;
                        let n_hi = (q_hi + 8) as u8;
                        dst_nib[p_base + kb] = (n_lo & 0x0F) | ((n_hi & 0x0F) << 4);
                    }
                }
                total_sum += (g_qsum as f32) * eff_scale;
            }
            if !total_sum.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "PackedW4Group32Matrix: non-finite total_w_sum_scaled",
                ));
            }
            dst_sum[o] = total_sum;
        }
        Ok(mat)
    }
}

/// Quantized native `W4Group32` linear layer with exact FP32 bias vector.
#[derive(Debug, Clone)]
pub(crate) struct PackedW4Linear {
    pub(crate) w: PackedW4Group32Matrix,
    pub(crate) b: AlignedBuf,
}

impl PackedW4Linear {
    pub(crate) fn try_from_f32(
        w_src: &[f32],
        b_src: &[f32],
        d_in: usize,
        d_out: usize,
    ) -> Result<Self, &'static str> {
        if b_src.len() != d_out {
            return Err("PackedW4Linear: bias slice length mismatch");
        }
        if b_src.iter().any(|&v| !v.is_finite()) {
            return Err("PackedW4Linear: non-finite bias (NaN or Inf)");
        }
        Ok(Self {
            w: PackedW4Group32Matrix::try_from_f32(w_src, d_in, d_out)?,
            b: AlignedBuf::from_slice_padded(b_src),
        })
    }

    #[inline]
    pub(crate) fn resident_bytes(&self) -> usize {
        self.w.resident_bytes() + self.b.as_slice().len() * 4
    }
}

/// Below this `inv_scale`, `x_max - x_min` can overflow FP32 (`> f32::MAX`), so row quantization
/// uses the overflow-safe split `(v * inv_scale) - (x_min * inv_scale)` instead of `(v - x_min) * inv_scale`.
const U7_WIDE_RANGE_INV_THRESH: f32 = 4.0e-37;

#[inline(always)]
fn prepare_u7_quant(min: f32, max: f32) -> (f32, f32, f32) {
    let x_min = if min == 0.0 { 0.0 } else { min };
    let x_max = if max == 0.0 { 0.0 } else { max };
    if !x_min.is_finite() || !x_max.is_finite() {
        return (0.0, 0.0, 0.0);
    }
    let range = x_max - x_min;
    if range.is_finite() {
        if range > 1e-12 {
            (range / 127.0, x_min, 127.0 / range)
        } else {
            (0.0, x_min, 0.0)
        }
    } else {
        let range_f64 = (x_max as f64) - (x_min as f64);
        ((range_f64 / 127.0) as f32, x_min, (127.0 / range_f64) as f32)
    }
}

/// Cold overflow-safe `u7` + `neg_gsum_x8` quantization for extreme finite spans
/// (`max - min > f32::MAX`), shared across all backends for 0-ULP bit-exact parity.
#[cold]
#[inline(never)]
unsafe fn quantize_row_u7_gsum_wide_range(
    d_in: usize,
    k_pad32: usize,
    xp: *const f32,
    x_min: f32,
    inv_scale: f32,
    dp: *mut u8,
    gp: *mut i32,
) {
    let min_scaled = x_min * inv_scale;
    let n_groups = k_pad32 / 32;
    unsafe {
        for g in 0..n_groups {
            let base = g * 32;
            let end = (base + 32).min(d_in);
            let mut sum = 0i32;
            for k in base..end {
                let q = ((*xp.add(k) * inv_scale) - min_scaled)
                    .round_ties_even()
                    .clamp(0.0, 127.0) as u8;
                *dp.add(k) = q;
                sum += q as i32;
            }
            if end < base + 32 {
                core::ptr::write_bytes(dp.add(end), 0, base + 32 - end);
            }
            *gp.add(g) = -(sum << 3);
        }
    }
}

/// Fused `u7` quantization + per-32-group `-8 * sum_{k in g} u7[k]` (`neg_gsum_x8`) helpers.
///
/// Computes `neg_gsum_x8` directly from the quantized `u7` bytes while they are hot in SIMD
/// registers before/at store, eliminating the extra `vpsadbw` memory pass over `act_u7` inside
/// `gemm_w4u7`. Because each `u7` byte is in `0..=127`, adding two 16-byte halves satisfies
/// `a + b <= 254 <= 255` with zero `u8` overflow, so a single 128-bit `vpsadbw` sums all 32
/// bytes of a group. 0-ULP bit-exact across `Avx512Vnni`, `AvxVnni`, `Avx2`, and `Scalar`.
mod quant_u7_gsum {
    use super::*;

    #[inline(always)]
    pub(super) fn quantize_row_scalar(
        d_in: usize,
        k_pad32: usize,
        row: &[f32],
        x_min: f32,
        inv_scale: f32,
        dst: &mut [u8],
        neg_gsum: &mut [i32],
    ) {
        if inv_scale < U7_WIDE_RANGE_INV_THRESH {
            unsafe {
                quantize_row_u7_gsum_wide_range(
                    d_in,
                    k_pad32,
                    row.as_ptr(),
                    x_min,
                    inv_scale,
                    dst.as_mut_ptr(),
                    neg_gsum.as_mut_ptr(),
                );
            }
            return;
        }
        let n_groups = k_pad32 / 32;
        for (g, slot) in neg_gsum.iter_mut().enumerate().take(n_groups) {
            let base = g * 32;
            let end = (base + 32).min(d_in);
            let mut sum = 0i32;
            for k in base..end {
                let q = ((row[k] - x_min) * inv_scale)
                    .round_ties_even()
                    .clamp(0.0, 127.0) as u8;
                dst[k] = q;
                sum += q as i32;
            }
            if end < base + 32 {
                dst[end..base + 32].fill(0);
            }
            *slot = -(sum << 3);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn quantize_activations_scalar(
        n: usize,
        d_in: usize,
        k_pad32: usize,
        x_f32: &[f32],
        x_u7: &mut [u8],
        x_scales: &mut [f32],
        x_mins: &mut [f32],
        neg_gsum: &mut [i32],
    ) {
        let n_groups = k_pad32 / 32;
        for r in 0..n {
            let row = &x_f32[r * d_in..(r + 1) * d_in];
            let dst = &mut x_u7[r * k_pad32..(r + 1) * k_pad32];
            let gdst = &mut neg_gsum[r * n_groups..(r + 1) * n_groups];
            let (mn_raw, mx_raw) = if let Some(&first) = row.first() {
                let mut mn = first;
                let mut mx = first;
                let mut has_nan = first.is_nan();
                for &v in &row[1..] {
                    if v.is_nan() {
                        has_nan = true;
                    }
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
                if has_nan { (f32::NAN, f32::NAN) } else { (mn, mx) }
            } else {
                (0.0, 0.0)
            };
            let (scale, x_min, inv_scale) = prepare_u7_quant(mn_raw, mx_raw);
            x_scales[r] = scale;
            x_mins[r] = x_min;
            if inv_scale == 0.0 {
                dst.fill(0);
                gdst.fill(0);
            } else {
                quantize_row_scalar(d_in, k_pad32, row, x_min, inv_scale, dst, gdst);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) mod avx512 {
        use super::*;

        /// Stores `neg_gsum_x8` for 2 consecutive 32-element groups (`qb0..qb3`, each in `0..=127`).
        #[inline(always)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        unsafe fn gsum2_store_128(
            qb0: __m128i,
            qb1: __m128i,
            qb2: __m128i,
            qb3: __m128i,
            z128: __m128i,
            gp: *mut i32,
        ) {
            let s0 = _mm_sad_epu8(_mm_add_epi8(qb0, qb1), z128);
            let s1 = _mm_sad_epu8(_mm_add_epi8(qb2, qb3), z128);
            let lo = _mm_unpacklo_epi32(s0, s1);
            let hi = _mm_unpackhi_epi32(s0, s1);
            let sum2 = _mm_add_epi32(lo, hi);
            let neg8 = _mm_sub_epi32(z128, _mm_slli_epi32(sum2, 3));
            unsafe {
                _mm_storel_epi64(gp.cast::<__m128i>(), neg8);
            }
        }

        /// Stores `neg_gsum_x8` for 1 single 32-element group (`qb0, qb1`, each in `0..=127`).
        #[inline(always)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        unsafe fn gsum1_store_128(qb0: __m128i, qb1: __m128i, z128: __m128i, gp: *mut i32) {
            let s = _mm_sad_epu8(_mm_add_epi8(qb0, qb1), z128);
            let sum = _mm_cvtsi128_si32(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s)));
            unsafe {
                *gp = -(sum << 3);
            }
        }

        #[inline(always)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        pub(in super::super) unsafe fn quantize_row_known_scale_inline(
            d_in: usize,
            k_pad32: usize,
            xp: *const f32,
            x_min: f32,
            inv_scale: f32,
            dp: *mut u8,
            gp: *mut i32,
        ) {
            if inv_scale < U7_WIDE_RANGE_INV_THRESH {
                unsafe {
                    quantize_row_u7_gsum_wide_range(d_in, k_pad32, xp, x_min, inv_scale, dp, gp);
                }
                return;
            }
            let zero = _mm512_setzero_ps();
            let v127 = _mm512_set1_ps(127.0);
            let vmin = _mm512_set1_ps(x_min);
            let vinv = _mm512_set1_ps(inv_scale);
            let z128 = _mm_setzero_si128();
            unsafe {
                let mut i = 0usize;
                let mut g = 0usize;
                while i + 64 <= d_in {
                    let qf0 = _mm512_min_ps(
                        _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i)), vmin), vinv), zero),
                        v127,
                    );
                    let qf1 = _mm512_min_ps(
                        _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i + 16)), vmin), vinv), zero),
                        v127,
                    );
                    let qf2 = _mm512_min_ps(
                        _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i + 32)), vmin), vinv), zero),
                        v127,
                    );
                    let qf3 = _mm512_min_ps(
                        _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i + 48)), vmin), vinv), zero),
                        v127,
                    );
                    let qb0 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf0));
                    let qb1 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf1));
                    let qb2 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf2));
                    let qb3 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf3));
                    _mm_storeu_si128(dp.add(i).cast::<__m128i>(), qb0);
                    _mm_storeu_si128(dp.add(i + 16).cast::<__m128i>(), qb1);
                    _mm_storeu_si128(dp.add(i + 32).cast::<__m128i>(), qb2);
                    _mm_storeu_si128(dp.add(i + 48).cast::<__m128i>(), qb3);
                    gsum2_store_128(qb0, qb1, qb2, qb3, z128, gp.add(g));
                    i += 64;
                    g += 2;
                }
                while i + 32 <= d_in {
                    let qf0 = _mm512_min_ps(
                        _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i)), vmin), vinv), zero),
                        v127,
                    );
                    let qf1 = _mm512_min_ps(
                        _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i + 16)), vmin), vinv), zero),
                        v127,
                    );
                    let qb0 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf0));
                    let qb1 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf1));
                    _mm_storeu_si128(dp.add(i).cast::<__m128i>(), qb0);
                    _mm_storeu_si128(dp.add(i + 16).cast::<__m128i>(), qb1);
                    gsum1_store_128(qb0, qb1, z128, gp.add(g));
                    i += 32;
                    g += 1;
                }
                if i < d_in {
                    let mut sum = 0i32;
                    if i + 16 <= d_in {
                        let qf0 = _mm512_min_ps(
                            _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i)), vmin), vinv), zero),
                            v127,
                        );
                        let qb0 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf0));
                        _mm_storeu_si128(dp.add(i).cast::<__m128i>(), qb0);
                        let s0 = _mm_sad_epu8(qb0, z128);
                        sum = _mm_cvtsi128_si32(_mm_add_epi64(s0, _mm_unpackhi_epi64(s0, s0)));
                        i += 16;
                    }
                    while i < d_in {
                        let q = ((*xp.add(i) - x_min) * inv_scale)
                            .round_ties_even()
                            .clamp(0.0, 127.0) as u8;
                        *dp.add(i) = q;
                        sum += q as i32;
                        i += 1;
                    }
                    *gp.add(g) = -(sum << 3);
                    g += 1;
                }
                if i < k_pad32 {
                    core::ptr::write_bytes(dp.add(i), 0, k_pad32 - i);
                }
                let n_groups = k_pad32 / 32;
                if g < n_groups {
                    core::ptr::write_bytes(gp.add(g), 0, n_groups - g);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        pub(in super::super) unsafe fn quantize_activations(
            n: usize,
            d_in: usize,
            k_pad32: usize,
            x_f32: &[f32],
            x_u7: &mut [u8],
            x_scales: &mut [f32],
            x_mins: &mut [f32],
            neg_gsum: &mut [i32],
        ) {
            let n_groups = k_pad32 / 32;
            unsafe {
                for r in 0..n {
                    let xp = x_f32.as_ptr().add(r * d_in);
                    let dp = x_u7.as_mut_ptr().add(r * k_pad32);
                    let gp = neg_gsum.as_mut_ptr().add(r * n_groups);

                    let (x_min_raw, x_max_raw) = if d_in >= 64 {
                        let v0 = _mm512_loadu_ps(xp);
                        let v1 = _mm512_loadu_ps(xp.add(16));
                        let v2 = _mm512_loadu_ps(xp.add(32));
                        let v3 = _mm512_loadu_ps(xp.add(48));
                        let (mut vmin0, mut vmax0) = (v0, v0);
                        let (mut vmin1, mut vmax1) = (v1, v1);
                        let (mut vmin2, mut vmax2) = (v2, v2);
                        let (mut vmin3, mut vmax3) = (v3, v3);
                        let mut nan_mask = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v0, v0)
                            | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v1, v1)
                            | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v2, v2)
                            | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v3, v3);
                        let mut i = 64usize;
                        while i + 64 <= d_in {
                            let a0 = _mm512_loadu_ps(xp.add(i));
                            let a1 = _mm512_loadu_ps(xp.add(i + 16));
                            let a2 = _mm512_loadu_ps(xp.add(i + 32));
                            let a3 = _mm512_loadu_ps(xp.add(i + 48));
                            vmin0 = _mm512_min_ps(vmin0, a0);
                            vmax0 = _mm512_max_ps(vmax0, a0);
                            vmin1 = _mm512_min_ps(vmin1, a1);
                            vmax1 = _mm512_max_ps(vmax1, a1);
                            vmin2 = _mm512_min_ps(vmin2, a2);
                            vmax2 = _mm512_max_ps(vmax2, a2);
                            vmin3 = _mm512_min_ps(vmin3, a3);
                            vmax3 = _mm512_max_ps(vmax3, a3);
                            nan_mask |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(a0, a0)
                                | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(a1, a1)
                                | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(a2, a2)
                                | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(a3, a3);
                            i += 64;
                        }
                        vmin0 = _mm512_min_ps(_mm512_min_ps(vmin0, vmin1), _mm512_min_ps(vmin2, vmin3));
                        vmax0 = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));
                        while i + 16 <= d_in {
                            let v = _mm512_loadu_ps(xp.add(i));
                            vmin0 = _mm512_min_ps(vmin0, v);
                            vmax0 = _mm512_max_ps(vmax0, v);
                            nan_mask |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
                            i += 16;
                        }
                        let mut mn = _mm512_reduce_min_ps(vmin0);
                        let mut mx = _mm512_reduce_max_ps(vmax0);
                        let mut has_nan = nan_mask != 0;
                        while i < d_in {
                            let v = *xp.add(i);
                            if v.is_nan() {
                                has_nan = true;
                            }
                            if v < mn {
                                mn = v;
                            }
                            if v > mx {
                                mx = v;
                            }
                            i += 1;
                        }
                        if has_nan { (f32::NAN, f32::NAN) } else { (mn, mx) }
                    } else if d_in >= 16 {
                        let v0 = _mm512_loadu_ps(xp);
                        let mut vmin = v0;
                        let mut vmax = v0;
                        let mut nan_mask = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v0, v0);
                        let mut i = 16usize;
                        while i + 16 <= d_in {
                            let v = _mm512_loadu_ps(xp.add(i));
                            vmin = _mm512_min_ps(vmin, v);
                            vmax = _mm512_max_ps(vmax, v);
                            nan_mask |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
                            i += 16;
                        }
                        let mut mn = _mm512_reduce_min_ps(vmin);
                        let mut mx = _mm512_reduce_max_ps(vmax);
                        let mut has_nan = nan_mask != 0;
                        while i < d_in {
                            let v = *xp.add(i);
                            if v.is_nan() {
                                has_nan = true;
                            }
                            if v < mn {
                                mn = v;
                            }
                            if v > mx {
                                mx = v;
                            }
                            i += 1;
                        }
                        if has_nan { (f32::NAN, f32::NAN) } else { (mn, mx) }
                    } else if d_in > 0 {
                        let first = *xp;
                        let mut mn = first;
                        let mut mx = first;
                        let mut has_nan = first.is_nan();
                        for i in 1..d_in {
                            let v = *xp.add(i);
                            if v.is_nan() {
                                has_nan = true;
                            }
                            if v < mn {
                                mn = v;
                            }
                            if v > mx {
                                mx = v;
                            }
                        }
                        if has_nan { (f32::NAN, f32::NAN) } else { (mn, mx) }
                    } else {
                        (0.0, 0.0)
                    };

                    let (scale, x_min, inv_scale) = prepare_u7_quant(x_min_raw, x_max_raw);
                    x_scales[r] = scale;
                    x_mins[r] = x_min;
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, k_pad32);
                        core::ptr::write_bytes(gp, 0, n_groups);
                    } else {
                        quantize_row_known_scale_inline(d_in, k_pad32, xp, x_min, inv_scale, dp, gp);
                    }
                }
            }
        }

        /// Single-pass register-resident AVX-512 RMSNorm(±FiLM) -> `u7` + `neg_gsum_x8` for
        /// `d = N_ZMM * 16` (`N_ZMM in {6, 8}` => `d in {96, 128}`): single H load, exact
        /// `sum_sq_zmm` 4-acc + tail reduction order, exact gamma/FiLM, NaN/min/max, and direct
        /// `u7` + inline `vpaddb`/`vpsadbw` `neg_gsum_x8` store with zero `row_buf` L1 round-trip.
        /// (`d = 192` was A/B-tested and dropped on W4 after LICM gamma+FiLM stack-copy spills
        /// regressed `0.95–0.98×` vs L1D `row_buf`.)
        #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
        #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
        pub(in super::super) unsafe fn rms_norm_reg<const N_ZMM: usize, const FILM: bool>(
            n: usize,
            d_pad32: usize,
            x: &[f32],
            gamma: &[f32],
            film_g: *const f32,
            film_b: *const f32,
            eps: f32,
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            const { assert!(N_ZMM == 6 || N_ZMM == 8) };
            let d = N_ZMM * 16;
            let n_groups = d_pad32 / 32;
            let gp = gamma.as_ptr();
            let z = _mm512_setzero_ps();
            let one = _mm512_set1_ps(1.0);
            let v127 = _mm512_set1_ps(127.0);
            let z128 = _mm_setzero_si128();
            unsafe {
                for i in 0..n {
                    let xp = x.as_ptr().add(i * d);
                    let mut r = [z; N_ZMM];
                    for k in 0..N_ZMM {
                        r[k] = _mm512_loadu_ps(xp.add(k * 16));
                    }

                    // Exact `sum_sq_zmm` 4-acc + tail order for 0-ULP bit-exact `inv_rms`.
                    let mut sq0 = _mm512_mul_ps(r[0], r[0]);
                    let mut sq1 = _mm512_mul_ps(r[1], r[1]);
                    let mut sq2 = _mm512_mul_ps(r[2], r[2]);
                    let mut sq3 = _mm512_mul_ps(r[3], r[3]);
                    let mut k = 4usize;
                    while k + 4 <= N_ZMM {
                        sq0 = _mm512_fmadd_ps(r[k], r[k], sq0);
                        sq1 = _mm512_fmadd_ps(r[k + 1], r[k + 1], sq1);
                        sq2 = _mm512_fmadd_ps(r[k + 2], r[k + 2], sq2);
                        sq3 = _mm512_fmadd_ps(r[k + 3], r[k + 3], sq3);
                        k += 4;
                    }
                    while k < N_ZMM {
                        sq0 = _mm512_fmadd_ps(r[k], r[k], sq0);
                        k += 1;
                    }
                    let sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(
                        _mm512_add_ps(sq0, sq1),
                        _mm512_add_ps(sq2, sq3),
                    ));
                    let inv_rms = _mm512_set1_ps(1.0 / (sum_sq / (d as f32) + eps).sqrt());

                    let mut nan_mask: u16 = 0;
                    for k in 0..N_ZMM {
                        let off = k * 16;
                        let nrm =
                            _mm512_mul_ps(_mm512_mul_ps(r[k], inv_rms), _mm512_loadu_ps(gp.add(off)));
                        let v = if FILM {
                            _mm512_fmadd_ps(
                                _mm512_add_ps(one, _mm512_loadu_ps(film_g.add(off))),
                                nrm,
                                _mm512_loadu_ps(film_b.add(off)),
                            )
                        } else {
                            nrm
                        };
                        r[k] = v;
                        nan_mask |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
                    }

                    let (mn, mx) = if nan_mask != 0 {
                        (f32::NAN, f32::NAN)
                    } else {
                        let (mut vmin0, mut vmin1, mut vmin2, mut vmin3) =
                            (r[0], r[1], r[2], r[3]);
                        let (mut vmax0, mut vmax1, mut vmax2, mut vmax3) =
                            (r[0], r[1], r[2], r[3]);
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
                        let vmin = _mm512_min_ps(
                            _mm512_min_ps(vmin0, vmin1),
                            _mm512_min_ps(vmin2, vmin3),
                        );
                        let vmax = _mm512_max_ps(
                            _mm512_max_ps(vmax0, vmax1),
                            _mm512_max_ps(vmax2, vmax3),
                        );
                        (_mm512_reduce_min_ps(vmin), _mm512_reduce_max_ps(vmax))
                    };

                    let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                    out_scales[i] = scale;
                    out_mins[i] = x_min;
                    let dp = out_u7.as_mut_ptr().add(i * d_pad32);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_pad32);
                        core::ptr::write_bytes(ngp, 0, n_groups);
                    } else {
                        let wide = inv_scale < U7_WIDE_RANGE_INV_THRESH;
                        let vmin = _mm512_set1_ps(if wide { x_min * inv_scale } else { x_min });
                        let vinv = _mm512_set1_ps(inv_scale);
                        macro_rules! qstore {
                            ($rv:expr, $off:expr) => {{
                                let scaled = if wide {
                                    _mm512_sub_ps(_mm512_mul_ps($rv, vinv), vmin)
                                } else {
                                    _mm512_mul_ps(_mm512_sub_ps($rv, vmin), vinv)
                                };
                                let qf = _mm512_min_ps(_mm512_max_ps(scaled, z), v127);
                                let qb = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf));
                                _mm_storeu_si128(dp.add($off).cast::<__m128i>(), qb);
                                qb
                            }};
                        }
                        let mut k = 0usize;
                        let mut g = 0usize;
                        while k + 4 <= N_ZMM {
                            let qb0 = qstore!(r[k], k * 16);
                            let qb1 = qstore!(r[k + 1], (k + 1) * 16);
                            let qb2 = qstore!(r[k + 2], (k + 2) * 16);
                            let qb3 = qstore!(r[k + 3], (k + 3) * 16);
                            gsum2_store_128(qb0, qb1, qb2, qb3, z128, ngp.add(g));
                            k += 4;
                            g += 2;
                        }
                        while k + 2 <= N_ZMM {
                            let qb0 = qstore!(r[k], k * 16);
                            let qb1 = qstore!(r[k + 1], (k + 1) * 16);
                            gsum1_store_128(qb0, qb1, z128, ngp.add(g));
                            k += 2;
                            g += 1;
                        }
                        if d_pad32 > d {
                            core::ptr::write_bytes(dp.add(d), 0, d_pad32 - d);
                        }
                        if n_groups > g {
                            core::ptr::write_bytes(ngp.add(g), 0, n_groups - g);
                        }
                    }
                }
            }
        }

        /// Register-resident AVX-512 SwiGLU -> `u7` + inline `neg_gsum_x8` for `d_ff == 128`
        /// (8 ZMMs, 0 loop spills), exact W4 counterpart of Wave 32B's `avx512_vnni_swiglu_reg128`,
        /// eliminating per-row `row_buf` L1 round-trips across every W4 MoE expert.
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
        pub(in super::super) unsafe fn swiglu_reg128(
            n: usize,
            d_ff_pad32: usize,
            gate_up: &[f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_ff_pad32 / 32;
            let z = _mm512_setzero_ps();
            let v127 = _mm512_set1_ps(127.0);
            let z128 = _mm_setzero_si128();
            unsafe {
                for i in 0..n {
                    let gp = gate_up.as_ptr().add(i * 256);
                    let up = gp.add(128);
                    let (g0, g1) = simd::avx512::silu_zmm_x2(
                        _mm512_loadu_ps(gp),
                        _mm512_loadu_ps(gp.add(16)),
                    );
                    let r0 = _mm512_mul_ps(g0, _mm512_loadu_ps(up));
                    let r1 = _mm512_mul_ps(g1, _mm512_loadu_ps(up.add(16)));
                    let (g2, g3) = simd::avx512::silu_zmm_x2(
                        _mm512_loadu_ps(gp.add(32)),
                        _mm512_loadu_ps(gp.add(48)),
                    );
                    let r2 = _mm512_mul_ps(g2, _mm512_loadu_ps(up.add(32)));
                    let r3 = _mm512_mul_ps(g3, _mm512_loadu_ps(up.add(48)));
                    let (g4, g5) = simd::avx512::silu_zmm_x2(
                        _mm512_loadu_ps(gp.add(64)),
                        _mm512_loadu_ps(gp.add(80)),
                    );
                    let r4 = _mm512_mul_ps(g4, _mm512_loadu_ps(up.add(64)));
                    let r5 = _mm512_mul_ps(g5, _mm512_loadu_ps(up.add(80)));
                    let (g6, g7) = simd::avx512::silu_zmm_x2(
                        _mm512_loadu_ps(gp.add(96)),
                        _mm512_loadu_ps(gp.add(112)),
                    );
                    let r6 = _mm512_mul_ps(g6, _mm512_loadu_ps(up.add(96)));
                    let r7 = _mm512_mul_ps(g7, _mm512_loadu_ps(up.add(112)));

                    let nan_mask = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(r0, r0)
                        | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(r1, r1)
                        | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(r2, r2)
                        | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(r3, r3)
                        | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(r4, r4)
                        | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(r5, r5)
                        | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(r6, r6)
                        | _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(r7, r7);
                    let (mn, mx) = if nan_mask != 0 {
                        (f32::NAN, f32::NAN)
                    } else {
                        let vmin = _mm512_min_ps(
                            _mm512_min_ps(_mm512_min_ps(r0, r4), _mm512_min_ps(r1, r5)),
                            _mm512_min_ps(_mm512_min_ps(r2, r6), _mm512_min_ps(r3, r7)),
                        );
                        let vmax = _mm512_max_ps(
                            _mm512_max_ps(_mm512_max_ps(r0, r4), _mm512_max_ps(r1, r5)),
                            _mm512_max_ps(_mm512_max_ps(r2, r6), _mm512_max_ps(r3, r7)),
                        );
                        (_mm512_reduce_min_ps(vmin), _mm512_reduce_max_ps(vmax))
                    };

                    let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                    out_scales[i] = scale;
                    out_mins[i] = x_min;
                    let dp = out_u7.as_mut_ptr().add(i * d_ff_pad32);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_ff_pad32);
                        core::ptr::write_bytes(ngp, 0, n_groups);
                    } else {
                        let wide = inv_scale < U7_WIDE_RANGE_INV_THRESH;
                        let vmin = _mm512_set1_ps(if wide { x_min * inv_scale } else { x_min });
                        let vinv = _mm512_set1_ps(inv_scale);
                        macro_rules! qstore {
                            ($rv:expr, $off:expr) => {{
                                let scaled = if wide {
                                    _mm512_sub_ps(_mm512_mul_ps($rv, vinv), vmin)
                                } else {
                                    _mm512_mul_ps(_mm512_sub_ps($rv, vmin), vinv)
                                };
                                let qf = _mm512_min_ps(_mm512_max_ps(scaled, z), v127);
                                let qb = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf));
                                _mm_storeu_si128(dp.add($off).cast::<__m128i>(), qb);
                                qb
                            }};
                        }
                        let qb0 = qstore!(r0, 0);
                        let qb1 = qstore!(r1, 16);
                        let qb2 = qstore!(r2, 32);
                        let qb3 = qstore!(r3, 48);
                        gsum2_store_128(qb0, qb1, qb2, qb3, z128, ngp);

                        let qb4 = qstore!(r4, 64);
                        let qb5 = qstore!(r5, 80);
                        let qb6 = qstore!(r6, 96);
                        let qb7 = qstore!(r7, 112);
                        gsum2_store_128(qb4, qb5, qb6, qb7, z128, ngp.add(2));

                        if d_ff_pad32 > 128 {
                            core::ptr::write_bytes(dp.add(128), 0, d_ff_pad32 - 128);
                        }
                        if n_groups > 4 {
                            core::ptr::write_bytes(ngp.add(4), 0, n_groups - 4);
                        }
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
        pub(in super::super) unsafe fn rms_norm_batch(
            n: usize,
            d: usize,
            d_pad32: usize,
            x: &[f32],
            gamma: &[f32],
            eps: f32,
            row_buf: &mut [f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_pad32 / 32;
            let row_buf = &mut row_buf[..d];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx512::rms_norm_row_with_minmax_inline(
                        &x[i * d..(i + 1) * d],
                        gamma,
                        eps,
                        row_buf,
                    )
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d_pad32);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_pad32);
                        core::ptr::write_bytes(ngp, 0, n_groups);
                    } else {
                        quantize_row_known_scale_inline(
                            d,
                            d_pad32,
                            row_buf.as_ptr(),
                            x_min,
                            inv_scale,
                            dp,
                            ngp,
                        );
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
        pub(in super::super) unsafe fn rms_norm_film_batch(
            n: usize,
            d: usize,
            d_pad32: usize,
            x: &[f32],
            gamma: &[f32],
            film_g: &[f32],
            film_b: &[f32],
            eps: f32,
            row_buf: &mut [f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_pad32 / 32;
            let row_buf = &mut row_buf[..d];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx512::rms_norm_film_row_with_minmax_inline(
                        &x[i * d..(i + 1) * d],
                        gamma,
                        film_g,
                        film_b,
                        eps,
                        row_buf,
                    )
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d_pad32);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_pad32);
                        core::ptr::write_bytes(ngp, 0, n_groups);
                    } else {
                        quantize_row_known_scale_inline(
                            d,
                            d_pad32,
                            row_buf.as_ptr(),
                            x_min,
                            inv_scale,
                            dp,
                            ngp,
                        );
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
        pub(in super::super) unsafe fn swiglu_batch(
            n: usize,
            d_ff: usize,
            d_ff_pad32: usize,
            gate_up: &[f32],
            row_buf: &mut [f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_ff_pad32 / 32;
            let row_buf = &mut row_buf[..d_ff];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx512::swiglu_row_with_minmax_inline(
                        &gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                        row_buf,
                    )
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d_ff_pad32);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_ff_pad32);
                        core::ptr::write_bytes(ngp, 0, n_groups);
                    } else {
                        quantize_row_known_scale_inline(
                            d_ff,
                            d_ff_pad32,
                            row_buf.as_ptr(),
                            x_min,
                            inv_scale,
                            dp,
                            ngp,
                        );
                    }
                }
            }
        }

        /// Single-pass register-resident AVX-512 LayerNorm -> `u7` + inline `neg_gsum_x8` for
        /// `d = N_ZMM * 16` (`N_ZMM in {4, 6, 8}` => `d in {64, 96, 128}`): zero `call`s inside the
        /// loop, upfront bounds checks, and zero `row_buf` L1 round-trip.
        #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
        #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
        pub(in super::super) unsafe fn layer_norm_reg<const N_ZMM: usize>(
            n: usize,
            x: &[f32],
            gamma: &[f32],
            beta: &[f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            const { assert!(N_ZMM == 4 || N_ZMM == 6 || N_ZMM == 8) };
            let d = N_ZMM * 16;
            let n_groups = N_ZMM / 2;
            assert!(
                x.len() >= n * d
                    && gamma.len() >= d
                    && beta.len() >= d
                    && out_u7.len() >= n * d
                    && out_scales.len() >= n
                    && out_mins.len() >= n
                    && out_neg_gsum.len() >= n * n_groups
            );
            let inv_d = 1.0 / d as f32;
            let gp = gamma.as_ptr();
            let bp = beta.as_ptr();
            let scales_p = out_scales.as_mut_ptr();
            let mins_p = out_mins.as_mut_ptr();
            let z = _mm512_setzero_ps();
            let v127 = _mm512_set1_ps(127.0);
            let z128 = _mm_setzero_si128();
            unsafe {
                for i in 0..n {
                    let xp = x.as_ptr().add(i * d);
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
                    let inv_std = _mm512_set1_ps(
                        1.0 / (_mm512_reduce_add_ps(sq) * inv_d + LAYER_NORM_EPS).sqrt(),
                    );

                    let mut nan_mask: u16 = 0;
                    for k in 0..N_ZMM {
                        let off = k * 16;
                        let norm = _mm512_mul_ps(r[k], inv_std);
                        let v = _mm512_fmadd_ps(
                            norm,
                            _mm512_loadu_ps(gp.add(off)),
                            _mm512_loadu_ps(bp.add(off)),
                        );
                        r[k] = v;
                        nan_mask |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v);
                    }

                    let (mn, mx) = if nan_mask != 0 {
                        (f32::NAN, f32::NAN)
                    } else {
                        let (mut vmin0, mut vmin1, mut vmin2, mut vmin3) =
                            (r[0], r[1], r[2], r[3]);
                        let (mut vmax0, mut vmax1, mut vmax2, mut vmax3) =
                            (r[0], r[1], r[2], r[3]);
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
                        let vmin = _mm512_min_ps(
                            _mm512_min_ps(vmin0, vmin1),
                            _mm512_min_ps(vmin2, vmin3),
                        );
                        let vmax = _mm512_max_ps(
                            _mm512_max_ps(vmax0, vmax1),
                            _mm512_max_ps(vmax2, vmax3),
                        );
                        (_mm512_reduce_min_ps(vmin), _mm512_reduce_max_ps(vmax))
                    };

                    let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                    *scales_p.add(i) = scale;
                    *mins_p.add(i) = x_min;
                    let dp = out_u7.as_mut_ptr().add(i * d);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        for k in 0..N_ZMM {
                            _mm_storeu_si128(dp.add(k * 16).cast::<__m128i>(), z128);
                        }
                        for g in 0..n_groups {
                            *ngp.add(g) = 0;
                        }
                    } else {
                        let wide = inv_scale < U7_WIDE_RANGE_INV_THRESH;
                        let vmin = _mm512_set1_ps(if wide { x_min * inv_scale } else { x_min });
                        let vinv = _mm512_set1_ps(inv_scale);
                        macro_rules! qstore {
                            ($rv:expr, $off:expr) => {{
                                let scaled = if wide {
                                    _mm512_sub_ps(_mm512_mul_ps($rv, vinv), vmin)
                                } else {
                                    _mm512_mul_ps(_mm512_sub_ps($rv, vmin), vinv)
                                };
                                let qf = _mm512_min_ps(_mm512_max_ps(scaled, z), v127);
                                let qb = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf));
                                _mm_storeu_si128(dp.add($off).cast::<__m128i>(), qb);
                                qb
                            }};
                        }
                        let mut k = 0usize;
                        let mut g = 0usize;
                        while k + 4 <= N_ZMM {
                            let qb0 = qstore!(r[k], k * 16);
                            let qb1 = qstore!(r[k + 1], (k + 1) * 16);
                            let qb2 = qstore!(r[k + 2], (k + 2) * 16);
                            let qb3 = qstore!(r[k + 3], (k + 3) * 16);
                            gsum2_store_128(qb0, qb1, qb2, qb3, z128, ngp.add(g));
                            k += 4;
                            g += 2;
                        }
                        while k + 2 <= N_ZMM {
                            let qb0 = qstore!(r[k], k * 16);
                            let qb1 = qstore!(r[k + 1], (k + 1) * 16);
                            gsum1_store_128(qb0, qb1, z128, ngp.add(g));
                            k += 2;
                            g += 1;
                        }
                    }
                }
            }
        }

        /// Pass-2-only AVX-512 `u7` + inline `neg_gsum_x8` quantization over `n` rows (`d % 16 == 0`)
        /// using precomputed `(min, max)` in `(out_mins[..n], out_scales[..n])`. Zero `call`s in loop.
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
        pub(in super::super) unsafe fn quantize_batch_known_extrema(
            n: usize,
            d: usize,
            d_pad32: usize,
            x: &[f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_pad32 / 32;
            assert!(
                d.is_multiple_of(16)
                    && x.len() >= n * d
                    && out_u7.len() >= n * d_pad32
                    && out_scales.len() >= n
                    && out_mins.len() >= n
                    && out_neg_gsum.len() >= n * n_groups
            );
            let xp_base = x.as_ptr();
            let dp_base = out_u7.as_mut_ptr();
            let ngp_base = out_neg_gsum.as_mut_ptr();
            let scales_p = out_scales.as_mut_ptr();
            let mins_p = out_mins.as_mut_ptr();
            let z = _mm512_setzero_ps();
            let v127 = _mm512_set1_ps(127.0);
            let z128 = _mm_setzero_si128();
            unsafe {
                for i in 0..n {
                    let mn = *mins_p.add(i);
                    let mx = *scales_p.add(i);
                    let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                    *scales_p.add(i) = scale;
                    *mins_p.add(i) = x_min;
                    let dp = dp_base.add(i * d_pad32);
                    let ngp = ngp_base.add(i * n_groups);
                    if inv_scale == 0.0 {
                        let mut j = 0usize;
                        while j < d_pad32 {
                            _mm_storeu_si128(dp.add(j).cast::<__m128i>(), z128);
                            j += 16;
                        }
                        for g in 0..n_groups {
                            *ngp.add(g) = 0;
                        }
                    } else if inv_scale < U7_WIDE_RANGE_INV_THRESH {
                        quantize_row_u7_gsum_wide_range(
                            d,
                            d_pad32,
                            xp_base.add(i * d),
                            x_min,
                            inv_scale,
                            dp,
                            ngp,
                        );
                    } else {
                        let xp = xp_base.add(i * d);
                        let vmin = _mm512_set1_ps(x_min);
                        let vinv = _mm512_set1_ps(inv_scale);
                        let mut j = 0usize;
                        let mut g = 0usize;
                        while j + 64 <= d {
                            let qf0 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j)), vmin), vinv), z), v127);
                            let qf1 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j + 16)), vmin), vinv), z), v127);
                            let qf2 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j + 32)), vmin), vinv), z), v127);
                            let qf3 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j + 48)), vmin), vinv), z), v127);
                            let qb0 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf0));
                            let qb1 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf1));
                            let qb2 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf2));
                            let qb3 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf3));
                            _mm_storeu_si128(dp.add(j).cast::<__m128i>(), qb0);
                            _mm_storeu_si128(dp.add(j + 16).cast::<__m128i>(), qb1);
                            _mm_storeu_si128(dp.add(j + 32).cast::<__m128i>(), qb2);
                            _mm_storeu_si128(dp.add(j + 48).cast::<__m128i>(), qb3);
                            gsum2_store_128(qb0, qb1, qb2, qb3, z128, ngp.add(g));
                            j += 64;
                            g += 2;
                        }
                        while j + 32 <= d {
                            let qf0 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j)), vmin), vinv), z), v127);
                            let qf1 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j + 16)), vmin), vinv), z), v127);
                            let qb0 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf0));
                            let qb1 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf1));
                            _mm_storeu_si128(dp.add(j).cast::<__m128i>(), qb0);
                            _mm_storeu_si128(dp.add(j + 16).cast::<__m128i>(), qb1);
                            gsum1_store_128(qb0, qb1, z128, ngp.add(g));
                            j += 32;
                            g += 1;
                        }
                        if j < d {
                            let qf0 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j)), vmin), vinv), z), v127);
                            let qb0 = _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf0));
                            _mm_storeu_si128(dp.add(j).cast::<__m128i>(), qb0);
                            _mm_storeu_si128(dp.add(j + 16).cast::<__m128i>(), z128);
                            gsum1_store_128(qb0, z128, z128, ngp.add(g));
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub(super) mod avx2 {
        use super::*;

        #[inline(always)]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn gsum2_store_128(
            qb0: __m128i,
            qb1: __m128i,
            qb2: __m128i,
            qb3: __m128i,
            z128: __m128i,
            gp: *mut i32,
        ) {
            let s0 = _mm_sad_epu8(_mm_add_epi8(qb0, qb1), z128);
            let s1 = _mm_sad_epu8(_mm_add_epi8(qb2, qb3), z128);
            let lo = _mm_unpacklo_epi32(s0, s1);
            let hi = _mm_unpackhi_epi32(s0, s1);
            let sum2 = _mm_add_epi32(lo, hi);
            let neg8 = _mm_sub_epi32(z128, _mm_slli_epi32(sum2, 3));
            unsafe {
                _mm_storel_epi64(gp.cast::<__m128i>(), neg8);
            }
        }

        #[inline(always)]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn gsum1_store_128(qb0: __m128i, qb1: __m128i, z128: __m128i, gp: *mut i32) {
            let s = _mm_sad_epu8(_mm_add_epi8(qb0, qb1), z128);
            let sum = _mm_cvtsi128_si32(_mm_add_epi64(s, _mm_unpackhi_epi64(s, s)));
            unsafe {
                *gp = -(sum << 3);
            }
        }

        #[inline(always)]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn quant16_avx2(
            xp: *const f32,
            vmin: __m256,
            vinv: __m256,
            zero: __m256,
            v127: __m256,
        ) -> __m128i {
            let v0 = unsafe { _mm256_loadu_ps(xp) };
            let v1 = unsafe { _mm256_loadu_ps(xp.add(8)) };
            let qf0 = _mm256_min_ps(
                _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(v0, vmin), vinv), zero),
                v127,
            );
            let qf1 = _mm256_min_ps(
                _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(v1, vmin), vinv), zero),
                v127,
            );
            let qi0 = _mm256_cvtps_epi32(qf0);
            let qi1 = _mm256_cvtps_epi32(qf1);
            let p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(qi0, qi1), 0b11_01_10_00);
            _mm_packus_epi16(
                _mm256_castsi256_si128(p16),
                _mm256_extracti128_si256(p16, 1),
            )
        }

        #[inline(always)]
        #[target_feature(enable = "avx2,fma")]
        pub(in super::super) unsafe fn quantize_row_known_scale_inline(
            d_in: usize,
            k_pad32: usize,
            xp: *const f32,
            x_min: f32,
            inv_scale: f32,
            dp: *mut u8,
            gp: *mut i32,
        ) {
            if inv_scale < U7_WIDE_RANGE_INV_THRESH {
                unsafe {
                    quantize_row_u7_gsum_wide_range(d_in, k_pad32, xp, x_min, inv_scale, dp, gp);
                }
                return;
            }
            let zero = _mm256_setzero_ps();
            let v127 = _mm256_set1_ps(127.0);
            let vmin = _mm256_set1_ps(x_min);
            let vinv = _mm256_set1_ps(inv_scale);
            let z128 = _mm_setzero_si128();
            unsafe {
                let mut i = 0usize;
                let mut g = 0usize;
                while i + 64 <= d_in {
                    let qb0 = quant16_avx2(xp.add(i), vmin, vinv, zero, v127);
                    let qb1 = quant16_avx2(xp.add(i + 16), vmin, vinv, zero, v127);
                    let qb2 = quant16_avx2(xp.add(i + 32), vmin, vinv, zero, v127);
                    let qb3 = quant16_avx2(xp.add(i + 48), vmin, vinv, zero, v127);
                    _mm_storeu_si128(dp.add(i).cast::<__m128i>(), qb0);
                    _mm_storeu_si128(dp.add(i + 16).cast::<__m128i>(), qb1);
                    _mm_storeu_si128(dp.add(i + 32).cast::<__m128i>(), qb2);
                    _mm_storeu_si128(dp.add(i + 48).cast::<__m128i>(), qb3);
                    gsum2_store_128(qb0, qb1, qb2, qb3, z128, gp.add(g));
                    i += 64;
                    g += 2;
                }
                while i + 32 <= d_in {
                    let qb0 = quant16_avx2(xp.add(i), vmin, vinv, zero, v127);
                    let qb1 = quant16_avx2(xp.add(i + 16), vmin, vinv, zero, v127);
                    _mm_storeu_si128(dp.add(i).cast::<__m128i>(), qb0);
                    _mm_storeu_si128(dp.add(i + 16).cast::<__m128i>(), qb1);
                    gsum1_store_128(qb0, qb1, z128, gp.add(g));
                    i += 32;
                    g += 1;
                }
                if i < d_in {
                    let mut sum = 0i32;
                    if i + 16 <= d_in {
                        let qb0 = quant16_avx2(xp.add(i), vmin, vinv, zero, v127);
                        _mm_storeu_si128(dp.add(i).cast::<__m128i>(), qb0);
                        let s0 = _mm_sad_epu8(qb0, z128);
                        sum = _mm_cvtsi128_si32(_mm_add_epi64(s0, _mm_unpackhi_epi64(s0, s0)));
                        i += 16;
                    }
                    while i < d_in {
                        let q = ((*xp.add(i) - x_min) * inv_scale)
                            .round_ties_even()
                            .clamp(0.0, 127.0) as u8;
                        *dp.add(i) = q;
                        sum += q as i32;
                        i += 1;
                    }
                    *gp.add(g) = -(sum << 3);
                    g += 1;
                }
                if i < k_pad32 {
                    core::ptr::write_bytes(dp.add(i), 0, k_pad32 - i);
                }
                let n_groups = k_pad32 / 32;
                if g < n_groups {
                    core::ptr::write_bytes(gp.add(g), 0, n_groups - g);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in super::super) unsafe fn quantize_activations(
            n: usize,
            d_in: usize,
            k_pad32: usize,
            x_f32: &[f32],
            x_u7: &mut [u8],
            x_scales: &mut [f32],
            x_mins: &mut [f32],
            neg_gsum: &mut [i32],
        ) {
            let n_groups = k_pad32 / 32;
            unsafe {
                for r in 0..n {
                    let xp = x_f32.as_ptr().add(r * d_in);
                    let dp = x_u7.as_mut_ptr().add(r * k_pad32);
                    let gp = neg_gsum.as_mut_ptr().add(r * n_groups);

                    let (x_min_raw, x_max_raw) = if d_in >= 8 {
                        let v0 = _mm256_loadu_ps(xp);
                        let mut vmin = v0;
                        let mut vmax = v0;
                        let mut nan_mask = _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0);
                        let mut i = 8usize;
                        while i + 8 <= d_in {
                            let v = _mm256_loadu_ps(xp.add(i));
                            vmin = _mm256_min_ps(vmin, v);
                            vmax = _mm256_max_ps(vmax, v);
                            nan_mask = _mm256_or_ps(nan_mask, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
                            i += 8;
                        }
                        let lo_min = _mm256_castps256_ps128(vmin);
                        let hi_min = _mm256_extractf128_ps(vmin, 1);
                        let m4 = _mm_min_ps(lo_min, hi_min);
                        let m2 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
                        let m1 = _mm_min_ss(m2, _mm_shuffle_ps(m2, m2, 1));
                        let mut mn = _mm_cvtss_f32(m1);

                        let lo_max = _mm256_castps256_ps128(vmax);
                        let hi_max = _mm256_extractf128_ps(vmax, 1);
                        let x4 = _mm_max_ps(lo_max, hi_max);
                        let x2 = _mm_max_ps(x4, _mm_movehl_ps(x4, x4));
                        let x1 = _mm_max_ss(x2, _mm_shuffle_ps(x2, x2, 1));
                        let mut mx = _mm_cvtss_f32(x1);

                        let mut has_nan = _mm256_movemask_ps(nan_mask) != 0;
                        while i < d_in {
                            let v = *xp.add(i);
                            if v.is_nan() {
                                has_nan = true;
                            }
                            if v < mn {
                                mn = v;
                            }
                            if v > mx {
                                mx = v;
                            }
                            i += 1;
                        }
                        if has_nan { (f32::NAN, f32::NAN) } else { (mn, mx) }
                    } else if d_in > 0 {
                        let first = *xp;
                        let mut mn = first;
                        let mut mx = first;
                        let mut has_nan = first.is_nan();
                        for i in 1..d_in {
                            let v = *xp.add(i);
                            if v.is_nan() {
                                has_nan = true;
                            }
                            if v < mn {
                                mn = v;
                            }
                            if v > mx {
                                mx = v;
                            }
                        }
                        if has_nan { (f32::NAN, f32::NAN) } else { (mn, mx) }
                    } else {
                        (0.0, 0.0)
                    };

                    let (scale, x_min, inv_scale) = prepare_u7_quant(x_min_raw, x_max_raw);
                    x_scales[r] = scale;
                    x_mins[r] = x_min;
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, k_pad32);
                        core::ptr::write_bytes(gp, 0, n_groups);
                    } else {
                        quantize_row_known_scale_inline(d_in, k_pad32, xp, x_min, inv_scale, dp, gp);
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,fma,avx2")]
        pub(in super::super) unsafe fn avx512_avx2_rms_norm_batch(
            n: usize,
            d: usize,
            d_pad32: usize,
            x: &[f32],
            gamma: &[f32],
            eps: f32,
            row_buf: &mut [f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_pad32 / 32;
            let row_buf = &mut row_buf[..d];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx512::rms_norm_row_with_minmax_inline(
                        &x[i * d..(i + 1) * d],
                        gamma,
                        eps,
                        row_buf,
                    )
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d_pad32);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_pad32);
                        core::ptr::write_bytes(ngp, 0, n_groups);
                    } else {
                        quantize_row_known_scale_inline(
                            d,
                            d_pad32,
                            row_buf.as_ptr(),
                            x_min,
                            inv_scale,
                            dp,
                            ngp,
                        );
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,fma,avx2")]
        pub(in super::super) unsafe fn avx512_avx2_rms_norm_film_batch(
            n: usize,
            d: usize,
            d_pad32: usize,
            x: &[f32],
            gamma: &[f32],
            film_g: &[f32],
            film_b: &[f32],
            eps: f32,
            row_buf: &mut [f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_pad32 / 32;
            let row_buf = &mut row_buf[..d];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx512::rms_norm_film_row_with_minmax_inline(
                        &x[i * d..(i + 1) * d],
                        gamma,
                        film_g,
                        film_b,
                        eps,
                        row_buf,
                    )
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d_pad32);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_pad32);
                        core::ptr::write_bytes(ngp, 0, n_groups);
                    } else {
                        quantize_row_known_scale_inline(
                            d,
                            d_pad32,
                            row_buf.as_ptr(),
                            x_min,
                            inv_scale,
                            dp,
                            ngp,
                        );
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx512f,fma,avx2")]
        pub(in super::super) unsafe fn avx512_avx2_swiglu_batch(
            n: usize,
            d_ff: usize,
            d_ff_pad32: usize,
            gate_up: &[f32],
            row_buf: &mut [f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_ff_pad32 / 32;
            let row_buf = &mut row_buf[..d_ff];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx512::swiglu_row_with_minmax_inline(
                        &gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                        row_buf,
                    )
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d_ff_pad32);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_ff_pad32);
                        core::ptr::write_bytes(ngp, 0, n_groups);
                    } else {
                        quantize_row_known_scale_inline(
                            d_ff,
                            d_ff_pad32,
                            row_buf.as_ptr(),
                            x_min,
                            inv_scale,
                            dp,
                            ngp,
                        );
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in super::super) unsafe fn avx2_avx2_rms_norm_batch(
            n: usize,
            d: usize,
            d_pad32: usize,
            x: &[f32],
            gamma: &[f32],
            eps: f32,
            row_buf: &mut [f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_pad32 / 32;
            let row_buf = &mut row_buf[..d];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx2::rms_norm_row_with_minmax_inline(
                        &x[i * d..(i + 1) * d],
                        gamma,
                        eps,
                        row_buf,
                    )
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d_pad32);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_pad32);
                        core::ptr::write_bytes(ngp, 0, n_groups);
                    } else {
                        quantize_row_known_scale_inline(
                            d,
                            d_pad32,
                            row_buf.as_ptr(),
                            x_min,
                            inv_scale,
                            dp,
                            ngp,
                        );
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in super::super) unsafe fn avx2_avx2_rms_norm_film_batch(
            n: usize,
            d: usize,
            d_pad32: usize,
            x: &[f32],
            gamma: &[f32],
            film_g: &[f32],
            film_b: &[f32],
            eps: f32,
            row_buf: &mut [f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_pad32 / 32;
            let row_buf = &mut row_buf[..d];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx2::rms_norm_film_row_with_minmax_inline(
                        &x[i * d..(i + 1) * d],
                        gamma,
                        film_g,
                        film_b,
                        eps,
                        row_buf,
                    )
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d_pad32);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_pad32);
                        core::ptr::write_bytes(ngp, 0, n_groups);
                    } else {
                        quantize_row_known_scale_inline(
                            d,
                            d_pad32,
                            row_buf.as_ptr(),
                            x_min,
                            inv_scale,
                            dp,
                            ngp,
                        );
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in super::super) unsafe fn avx2_avx2_swiglu_batch(
            n: usize,
            d_ff: usize,
            d_ff_pad32: usize,
            gate_up: &[f32],
            row_buf: &mut [f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_ff_pad32 / 32;
            let row_buf = &mut row_buf[..d_ff];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx2::swiglu_row_with_minmax_inline(
                        &gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                        row_buf,
                    )
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d_ff_pad32);
                    let ngp = out_neg_gsum.as_mut_ptr().add(i * n_groups);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_ff_pad32);
                        core::ptr::write_bytes(ngp, 0, n_groups);
                    } else {
                        quantize_row_known_scale_inline(
                            d_ff,
                            d_ff_pad32,
                            row_buf.as_ptr(),
                            x_min,
                            inv_scale,
                            dp,
                            ngp,
                        );
                    }
                }
            }
        }

        /// Pass-2-only AVX2 `u7` + inline `neg_gsum_x8` quantization over `n` rows (`d % 16 == 0`).
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        pub(in super::super) unsafe fn quantize_batch_known_extrema(
            n: usize,
            d: usize,
            d_pad32: usize,
            x: &[f32],
            out_u7: &mut [u8],
            out_scales: &mut [f32],
            out_mins: &mut [f32],
            out_neg_gsum: &mut [i32],
        ) {
            let n_groups = d_pad32 / 32;
            assert!(
                d.is_multiple_of(16)
                    && x.len() >= n * d
                    && out_u7.len() >= n * d_pad32
                    && out_scales.len() >= n
                    && out_mins.len() >= n
                    && out_neg_gsum.len() >= n * n_groups
            );
            let xp_base = x.as_ptr();
            let dp_base = out_u7.as_mut_ptr();
            let ngp_base = out_neg_gsum.as_mut_ptr();
            let scales_p = out_scales.as_mut_ptr();
            let mins_p = out_mins.as_mut_ptr();
            let z128 = _mm_setzero_si128();
            unsafe {
                for i in 0..n {
                    let mn = *mins_p.add(i);
                    let mx = *scales_p.add(i);
                    let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                    *scales_p.add(i) = scale;
                    *mins_p.add(i) = x_min;
                    let dp = dp_base.add(i * d_pad32);
                    let ngp = ngp_base.add(i * n_groups);
                    if inv_scale == 0.0 {
                        let mut j = 0usize;
                        while j < d_pad32 {
                            _mm_storeu_si128(dp.add(j).cast::<__m128i>(), z128);
                            j += 16;
                        }
                        for g in 0..n_groups {
                            *ngp.add(g) = 0;
                        }
                    } else {
                        quantize_row_known_scale_inline(
                            d,
                            d_pad32,
                            xp_base.add(i * d),
                            x_min,
                            inv_scale,
                            dp,
                            ngp,
                        );
                    }
                }
            }
        }
    }
}

/// Quantizes `x_f32: [n, d_in]` into `x_u7: [n, k_pad32]` (`0..=127`) + `(x_scales, x_mins)`
/// AND computes per-32-group `neg_gsum_x8: [n, k_pad32 / 32]` inline in registers.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn quantize_activations_u7_gsum(
    backend: VnniBackend,
    n: usize,
    d_in: usize,
    x_f32: &[f32],
    x_u7: &mut [u8],
    x_scales: &mut [f32],
    x_mins: &mut [f32],
    neg_gsum: &mut [i32],
) {
    let k_pad32 = d_in.div_ceil(32) * 32;
    let n_groups = k_pad32 / 32;
    let in_needed = n
        .checked_mul(d_in)
        .expect("quantize_activations_u7_gsum: n * d_in overflow");
    let u7_needed = n
        .checked_mul(k_pad32)
        .expect("quantize_activations_u7_gsum: n * k_pad32 overflow");
    let gsum_needed = n
        .checked_mul(n_groups)
        .expect("quantize_activations_u7_gsum: n * n_groups overflow");
    assert!(
        x_f32.len() >= in_needed
            && x_u7.len() >= u7_needed
            && x_scales.len() >= n
            && x_mins.len() >= n
            && neg_gsum.len() >= gsum_needed,
        "quantize_activations_u7_gsum: buffer too short"
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match backend {
        VnniBackend::Avx512Vnni => unsafe {
            quant_u7_gsum::avx512::quantize_activations(
                n, d_in, k_pad32, x_f32, x_u7, x_scales, x_mins, neg_gsum,
            )
        },
        VnniBackend::AvxVnni | VnniBackend::Avx2 => unsafe {
            quant_u7_gsum::avx2::quantize_activations(
                n, d_in, k_pad32, x_f32, x_u7, x_scales, x_mins, neg_gsum,
            )
        },
        VnniBackend::Scalar => quant_u7_gsum::quantize_activations_scalar(
            n, d_in, k_pad32, x_f32, x_u7, x_scales, x_mins, neg_gsum,
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = backend;
        quant_u7_gsum::quantize_activations_scalar(
            n, d_in, k_pad32, x_f32, x_u7, x_scales, x_mins, neg_gsum,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn quantize_row_u7_gsum_with_extrema(
    backend: VnniBackend,
    d_in: usize,
    k_pad32: usize,
    row_f32: &[f32],
    min: f32,
    max: f32,
    out_u7: &mut [u8],
    scale_out: &mut f32,
    min_out: &mut f32,
    out_neg_gsum: &mut [i32],
) {
    let n_groups = k_pad32 / 32;
    let (scale, x_min, inv_scale) = prepare_u7_quant(min, max);
    *scale_out = scale;
    *min_out = x_min;
    if inv_scale == 0.0 {
        out_u7[..k_pad32].fill(0);
        out_neg_gsum[..n_groups].fill(0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match backend {
        VnniBackend::Avx512Vnni => unsafe {
            quant_u7_gsum::avx512::quantize_row_known_scale_inline(
                d_in,
                k_pad32,
                row_f32.as_ptr(),
                x_min,
                inv_scale,
                out_u7.as_mut_ptr(),
                out_neg_gsum.as_mut_ptr(),
            )
        },
        VnniBackend::AvxVnni | VnniBackend::Avx2 => unsafe {
            quant_u7_gsum::avx2::quantize_row_known_scale_inline(
                d_in,
                k_pad32,
                row_f32.as_ptr(),
                x_min,
                inv_scale,
                out_u7.as_mut_ptr(),
                out_neg_gsum.as_mut_ptr(),
            )
        },
        VnniBackend::Scalar => quant_u7_gsum::quantize_row_scalar(
            d_in,
            k_pad32,
            row_f32,
            x_min,
            inv_scale,
            out_u7,
            out_neg_gsum,
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = backend;
        quant_u7_gsum::quantize_row_scalar(
            d_in,
            k_pad32,
            row_f32,
            x_min,
            inv_scale,
            out_u7,
            out_neg_gsum,
        );
    }
}

/// Batched L1-fused RMSNorm -> `u7` + inline `neg_gsum_x8` over `n` rows.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rms_norm_batch_u7_gsum(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d: usize,
    d_pad32: usize,
    x: &[f32],
    gamma: &[f32],
    eps: f32,
    row_buf: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
    out_neg_gsum: &mut [i32],
) {
    let n_groups = d_pad32 / 32;
    debug_assert_eq!(d % 16, 0);
    debug_assert!(x.len() >= n * d && gamma.len() >= d && row_buf.len() >= d);
    debug_assert!(
        out_u7.len() >= n * d_pad32
            && out_scales.len() >= n
            && out_mins.len() >= n
            && out_neg_gsum.len() >= n * n_groups
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match (tier, backend) {
        (SimdTier::Avx512, VnniBackend::Avx512Vnni) => unsafe {
            let null = core::ptr::null();
            match d {
                96 => quant_u7_gsum::avx512::rms_norm_reg::<6, false>(
                    n,
                    d_pad32,
                    x,
                    gamma,
                    null,
                    null,
                    eps,
                    out_u7,
                    out_scales,
                    out_mins,
                    out_neg_gsum,
                ),
                128 => quant_u7_gsum::avx512::rms_norm_reg::<8, false>(
                    n,
                    d_pad32,
                    x,
                    gamma,
                    null,
                    null,
                    eps,
                    out_u7,
                    out_scales,
                    out_mins,
                    out_neg_gsum,
                ),
                _ => quant_u7_gsum::avx512::rms_norm_batch(
                    n,
                    d,
                    d_pad32,
                    x,
                    gamma,
                    eps,
                    row_buf,
                    out_u7,
                    out_scales,
                    out_mins,
                    out_neg_gsum,
                ),
            }
        },
        (SimdTier::Avx512, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            quant_u7_gsum::avx2::avx512_avx2_rms_norm_batch(
                n,
                d,
                d_pad32,
                x,
                gamma,
                eps,
                row_buf,
                out_u7,
                out_scales,
                out_mins,
                out_neg_gsum,
            )
        },
        (SimdTier::Avx2, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            quant_u7_gsum::avx2::avx2_avx2_rms_norm_batch(
                n,
                d,
                d_pad32,
                x,
                gamma,
                eps,
                row_buf,
                out_u7,
                out_scales,
                out_mins,
                out_neg_gsum,
            )
        },
        _ => {
            for i in 0..n {
                let (mn, mx) = simd::rms_norm_row_with_minmax(
                    tier,
                    &x[i * d..(i + 1) * d],
                    gamma,
                    eps,
                    row_buf,
                );
                quantize_row_u7_gsum_with_extrema(
                    backend,
                    d,
                    d_pad32,
                    row_buf,
                    mn,
                    mx,
                    &mut out_u7[i * d_pad32..(i + 1) * d_pad32],
                    &mut out_scales[i],
                    &mut out_mins[i],
                    &mut out_neg_gsum[i * n_groups..(i + 1) * n_groups],
                );
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (tier, backend);
        for i in 0..n {
            let (mn, mx) = simd::scalar::rms_norm_row_with_minmax(
                &x[i * d..(i + 1) * d],
                gamma,
                eps,
                row_buf,
            );
            quantize_row_u7_gsum_with_extrema(
                VnniBackend::Scalar,
                d,
                d_pad32,
                row_buf,
                mn,
                mx,
                &mut out_u7[i * d_pad32..(i + 1) * d_pad32],
                &mut out_scales[i],
                &mut out_mins[i],
                &mut out_neg_gsum[i * n_groups..(i + 1) * n_groups],
            );
        }
    }
}

/// Batched L1-fused RMSNorm + FiLM -> `u7` + inline `neg_gsum_x8` over `n` rows.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rms_norm_film_batch_u7_gsum(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d: usize,
    d_pad32: usize,
    x: &[f32],
    gamma: &[f32],
    film_g: &[f32],
    film_b: &[f32],
    eps: f32,
    row_buf: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
    out_neg_gsum: &mut [i32],
) {
    let n_groups = d_pad32 / 32;
    debug_assert_eq!(d % 16, 0);
    debug_assert!(
        x.len() >= n * d
            && gamma.len() >= d
            && film_g.len() >= d
            && film_b.len() >= d
            && row_buf.len() >= d
    );
    debug_assert!(
        out_u7.len() >= n * d_pad32
            && out_scales.len() >= n
            && out_mins.len() >= n
            && out_neg_gsum.len() >= n * n_groups
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match (tier, backend) {
        (SimdTier::Avx512, VnniBackend::Avx512Vnni) => unsafe {
            let fgp = film_g.as_ptr();
            let fbp = film_b.as_ptr();
            match d {
                96 => quant_u7_gsum::avx512::rms_norm_reg::<6, true>(
                    n,
                    d_pad32,
                    x,
                    gamma,
                    fgp,
                    fbp,
                    eps,
                    out_u7,
                    out_scales,
                    out_mins,
                    out_neg_gsum,
                ),
                128 => quant_u7_gsum::avx512::rms_norm_reg::<8, true>(
                    n,
                    d_pad32,
                    x,
                    gamma,
                    fgp,
                    fbp,
                    eps,
                    out_u7,
                    out_scales,
                    out_mins,
                    out_neg_gsum,
                ),
                _ => quant_u7_gsum::avx512::rms_norm_film_batch(
                    n,
                    d,
                    d_pad32,
                    x,
                    gamma,
                    film_g,
                    film_b,
                    eps,
                    row_buf,
                    out_u7,
                    out_scales,
                    out_mins,
                    out_neg_gsum,
                ),
            }
        },
        (SimdTier::Avx512, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            quant_u7_gsum::avx2::avx512_avx2_rms_norm_film_batch(
                n,
                d,
                d_pad32,
                x,
                gamma,
                film_g,
                film_b,
                eps,
                row_buf,
                out_u7,
                out_scales,
                out_mins,
                out_neg_gsum,
            )
        },
        (SimdTier::Avx2, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            quant_u7_gsum::avx2::avx2_avx2_rms_norm_film_batch(
                n,
                d,
                d_pad32,
                x,
                gamma,
                film_g,
                film_b,
                eps,
                row_buf,
                out_u7,
                out_scales,
                out_mins,
                out_neg_gsum,
            )
        },
        _ => {
            for i in 0..n {
                let (mn, mx) = simd::rms_norm_film_row_with_minmax(
                    tier,
                    &x[i * d..(i + 1) * d],
                    gamma,
                    film_g,
                    film_b,
                    eps,
                    row_buf,
                );
                quantize_row_u7_gsum_with_extrema(
                    backend,
                    d,
                    d_pad32,
                    row_buf,
                    mn,
                    mx,
                    &mut out_u7[i * d_pad32..(i + 1) * d_pad32],
                    &mut out_scales[i],
                    &mut out_mins[i],
                    &mut out_neg_gsum[i * n_groups..(i + 1) * n_groups],
                );
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (tier, backend);
        for i in 0..n {
            let (mn, mx) = simd::scalar::rms_norm_film_row_with_minmax(
                &x[i * d..(i + 1) * d],
                gamma,
                film_g,
                film_b,
                eps,
                row_buf,
            );
            quantize_row_u7_gsum_with_extrema(
                VnniBackend::Scalar,
                d,
                d_pad32,
                row_buf,
                mn,
                mx,
                &mut out_u7[i * d_pad32..(i + 1) * d_pad32],
                &mut out_scales[i],
                &mut out_mins[i],
                &mut out_neg_gsum[i * n_groups..(i + 1) * n_groups],
            );
        }
    }
}

/// L1D-tiled (`16` rows = `12 KiB` @ `d=192`, 100% resident even under 2-way SMT) batched RMSNorm
/// producing BOTH exact FP32 `out_fp32[n, d]` (for FP32 MoE routers) AND quantized
/// `(out_u7[n, d_pad32], out_scales[n], out_mins[n], out_neg_gsum[n, d_pad32/32])` (for W4Group32
/// MoE experts). **0 ULP bit-exact** across all 4 `VnniBackend`s and vs
/// `simd::rms_norm_batch_into` + `quantize_activations_u7_gsum`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rms_norm_batch_fp32_and_u7_gsum(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d: usize,
    d_pad32: usize,
    x: &[f32],
    gamma: &[f32],
    eps: f32,
    out_fp32: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
    out_neg_gsum: &mut [i32],
) {
    let n_groups = d_pad32 / 32;
    debug_assert_eq!(d % 16, 0);
    debug_assert!(x.len() >= n * d && gamma.len() >= d && out_fp32.len() >= n * d);
    debug_assert!(
        out_u7.len() >= n * d_pad32
            && out_scales.len() >= n
            && out_mins.len() >= n
            && out_neg_gsum.len() >= n * n_groups
    );
    if n == 0 {
        return;
    }
    if d_pad32 == d.div_ceil(32) * 32 {
        // 24 KiB L1D tile (fits 100% even under 2-way SMT while avoiding extra calls for small n).
        let tile_rows = (6144 / d).max(16);
        let mut off = 0usize;
        while off < n {
            let take = (n - off).min(tile_rows);
            let fp = &mut out_fp32[off * d..(off + take) * d];
            simd::rms_norm_batch_into(
                tier,
                take,
                d,
                &x[off * d..(off + take) * d],
                gamma,
                eps,
                fp,
            );
            quantize_activations_u7_gsum(
                backend,
                take,
                d,
                fp,
                &mut out_u7[off * d_pad32..(off + take) * d_pad32],
                &mut out_scales[off..off + take],
                &mut out_mins[off..off + take],
                &mut out_neg_gsum[off * n_groups..(off + take) * n_groups],
            );
            off += take;
        }
        return;
    }
    for i in 0..n {
        let row_dst = &mut out_fp32[i * d..(i + 1) * d];
        let (mn, mx) = simd::rms_norm_row_with_minmax(
            tier,
            &x[i * d..(i + 1) * d],
            gamma,
            eps,
            row_dst,
        );
        quantize_row_u7_gsum_with_extrema(
            backend,
            d,
            d_pad32,
            row_dst,
            mn,
            mx,
            &mut out_u7[i * d_pad32..(i + 1) * d_pad32],
            &mut out_scales[i],
            &mut out_mins[i],
            &mut out_neg_gsum[i * n_groups..(i + 1) * n_groups],
        );
    }
}

/// L1D-tiled (`16` rows = `12 KiB` @ `d=192`) batched RMSNorm + FiLM producing BOTH exact FP32
/// `out_fp32[n, d]` (for FP32 MoE routers) AND quantized `(out_u7[n, d_pad32], out_scales[n],
/// out_mins[n], out_neg_gsum[n, d_pad32/32])`. **0 ULP bit-exact** across all 4 `VnniBackend`s and
/// vs `simd::rms_norm_film_batch_into` + `quantize_activations_u7_gsum`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rms_norm_film_batch_fp32_and_u7_gsum(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d: usize,
    d_pad32: usize,
    x: &[f32],
    gamma: &[f32],
    film_g: &[f32],
    film_b: &[f32],
    eps: f32,
    out_fp32: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
    out_neg_gsum: &mut [i32],
) {
    let n_groups = d_pad32 / 32;
    debug_assert_eq!(d % 16, 0);
    debug_assert!(
        x.len() >= n * d
            && gamma.len() >= d
            && film_g.len() >= d
            && film_b.len() >= d
            && out_fp32.len() >= n * d
    );
    debug_assert!(
        out_u7.len() >= n * d_pad32
            && out_scales.len() >= n
            && out_mins.len() >= n
            && out_neg_gsum.len() >= n * n_groups
    );
    if n == 0 {
        return;
    }
    if d_pad32 == d.div_ceil(32) * 32 {
        // 24 KiB L1D tile (fits 100% even under 2-way SMT while avoiding extra calls for small n).
        let tile_rows = (6144 / d).max(16);
        let mut off = 0usize;
        while off < n {
            let take = (n - off).min(tile_rows);
            let fp = &mut out_fp32[off * d..(off + take) * d];
            simd::rms_norm_film_batch_into(
                tier,
                take,
                d,
                &x[off * d..(off + take) * d],
                gamma,
                film_g,
                film_b,
                eps,
                fp,
            );
            quantize_activations_u7_gsum(
                backend,
                take,
                d,
                fp,
                &mut out_u7[off * d_pad32..(off + take) * d_pad32],
                &mut out_scales[off..off + take],
                &mut out_mins[off..off + take],
                &mut out_neg_gsum[off * n_groups..(off + take) * n_groups],
            );
            off += take;
        }
        return;
    }
    for i in 0..n {
        let row_dst = &mut out_fp32[i * d..(i + 1) * d];
        let (mn, mx) = simd::rms_norm_film_row_with_minmax(
            tier,
            &x[i * d..(i + 1) * d],
            gamma,
            film_g,
            film_b,
            eps,
            row_dst,
        );
        quantize_row_u7_gsum_with_extrema(
            backend,
            d,
            d_pad32,
            row_dst,
            mn,
            mx,
            &mut out_u7[i * d_pad32..(i + 1) * d_pad32],
            &mut out_scales[i],
            &mut out_mins[i],
            &mut out_neg_gsum[i * n_groups..(i + 1) * n_groups],
        );
    }
}

/// Batched L1-fused SwiGLU -> `u7` + inline `neg_gsum_x8` over `n` rows.
/// Pass-2-only `u7` + inline `neg_gsum_x8` quantization over `n` rows (`d % 16 == 0`) using
/// precomputed `(min, max)` stored in `(out_mins[..n], out_scales[..n])`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn quantize_batch_u7_gsum_known_extrema(
    backend: VnniBackend,
    n: usize,
    d: usize,
    d_pad32: usize,
    x: &[f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
    out_neg_gsum: &mut [i32],
) {
    let n_groups = d_pad32 / 32;
    debug_assert_eq!(d % 16, 0);
    debug_assert!(
        x.len() >= n * d
            && out_u7.len() >= n * d_pad32
            && out_scales.len() >= n
            && out_mins.len() >= n
            && out_neg_gsum.len() >= n * n_groups
    );
    if n == 0 || d == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match backend {
        VnniBackend::Avx512Vnni => unsafe {
            quant_u7_gsum::avx512::quantize_batch_known_extrema(
                n, d, d_pad32, x, out_u7, out_scales, out_mins, out_neg_gsum,
            )
        },
        VnniBackend::AvxVnni | VnniBackend::Avx2 => unsafe {
            quant_u7_gsum::avx2::quantize_batch_known_extrema(
                n, d, d_pad32, x, out_u7, out_scales, out_mins, out_neg_gsum,
            )
        },
        VnniBackend::Scalar => {
            for i in 0..n {
                let (mn, mx) = (out_mins[i], out_scales[i]);
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                let dst = &mut out_u7[i * d_pad32..(i + 1) * d_pad32];
                let ng = &mut out_neg_gsum[i * n_groups..(i + 1) * n_groups];
                if inv_scale == 0.0 {
                    dst.fill(0);
                    ng.fill(0);
                } else {
                    quant_u7_gsum::quantize_row_scalar(
                        d,
                        d_pad32,
                        &x[i * d..(i + 1) * d],
                        x_min,
                        inv_scale,
                        dst,
                        ng,
                    );
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = backend;
        for i in 0..n {
            let (mn, mx) = (out_mins[i], out_scales[i]);
            let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
            out_scales[i] = scale;
            out_mins[i] = x_min;
            let dst = &mut out_u7[i * d_pad32..(i + 1) * d_pad32];
            let ng = &mut out_neg_gsum[i * n_groups..(i + 1) * n_groups];
            if inv_scale == 0.0 {
                dst.fill(0);
                ng.fill(0);
            } else {
                quant_u7_gsum::quantize_row_scalar(
                    d,
                    d_pad32,
                    &x[i * d..(i + 1) * d],
                    x_min,
                    inv_scale,
                    dst,
                    ng,
                );
            }
        }
    }
}

/// Out-of-place `LayerNorm -> u7` + inline `neg_gsum_x8` quantization over `n` rows.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn layer_norm_batch_u7_gsum(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d: usize,
    d_pad32: usize,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    buf_out: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
    out_neg_gsum: &mut [i32],
) {
    let n_groups = d_pad32 / 32;
    debug_assert!(d > 0);
    debug_assert!(x.len() >= n * d && gamma.len() >= d && beta.len() >= d && buf_out.len() >= n * d);
    debug_assert!(
        out_u7.len() >= n * d_pad32
            && out_scales.len() >= n
            && out_mins.len() >= n
            && out_neg_gsum.len() >= n * n_groups
    );
    if n == 0 {
        return;
    }
    if !d.is_multiple_of(16) {
        let row_buf = &mut buf_out[..d];
        for i in 0..n {
            let (mn, mx) = simd::scalar::layer_norm_row_out_with_minmax(
                &x[i * d..(i + 1) * d],
                gamma,
                beta,
                row_buf,
            );
            quantize_row_u7_gsum_with_extrema(
                backend,
                d,
                d_pad32,
                row_buf,
                mn,
                mx,
                &mut out_u7[i * d_pad32..(i + 1) * d_pad32],
                &mut out_scales[i],
                &mut out_mins[i],
                &mut out_neg_gsum[i * n_groups..(i + 1) * n_groups],
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if n == 1 && tier == SimdTier::Avx512 && backend == VnniBackend::Avx512Vnni {
        match d {
            64 => unsafe {
                quant_u7_gsum::avx512::layer_norm_reg::<4>(
                    1, x, gamma, beta, out_u7, out_scales, out_mins, out_neg_gsum,
                );
                return;
            },
            96 => unsafe {
                quant_u7_gsum::avx512::layer_norm_reg::<6>(
                    1, x, gamma, beta, out_u7, out_scales, out_mins, out_neg_gsum,
                );
                return;
            },
            128 => unsafe {
                quant_u7_gsum::avx512::layer_norm_reg::<8>(
                    1, x, gamma, beta, out_u7, out_scales, out_mins, out_neg_gsum,
                );
                return;
            },
            _ => {}
        }
    }
    simd::layer_norm_batch_out_with_minmax(
        tier,
        n,
        d,
        x,
        gamma,
        beta,
        buf_out,
        out_mins,
        out_scales,
    );
    quantize_batch_u7_gsum_known_extrema(
        backend,
        n,
        d,
        d_pad32,
        buf_out,
        out_u7,
        out_scales,
        out_mins,
        out_neg_gsum,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn swiglu_batch_u7_gsum(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d_ff: usize,
    d_ff_pad32: usize,
    gate_up: &[f32],
    row_buf: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
    out_neg_gsum: &mut [i32],
) {
    let n_groups = d_ff_pad32 / 32;
    debug_assert_eq!(d_ff % 16, 0);
    debug_assert!(gate_up.len() >= n * 2 * d_ff && row_buf.len() >= d_ff);
    debug_assert!(
        out_u7.len() >= n * d_ff_pad32
            && out_scales.len() >= n
            && out_mins.len() >= n
            && out_neg_gsum.len() >= n * n_groups
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match (tier, backend) {
        (SimdTier::Avx512, VnniBackend::Avx512Vnni) => unsafe {
            if d_ff == 128 {
                quant_u7_gsum::avx512::swiglu_reg128(
                    n,
                    d_ff_pad32,
                    gate_up,
                    out_u7,
                    out_scales,
                    out_mins,
                    out_neg_gsum,
                )
            } else {
                quant_u7_gsum::avx512::swiglu_batch(
                    n,
                    d_ff,
                    d_ff_pad32,
                    gate_up,
                    row_buf,
                    out_u7,
                    out_scales,
                    out_mins,
                    out_neg_gsum,
                )
            }
        },
        (SimdTier::Avx512, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            quant_u7_gsum::avx2::avx512_avx2_swiglu_batch(
                n,
                d_ff,
                d_ff_pad32,
                gate_up,
                row_buf,
                out_u7,
                out_scales,
                out_mins,
                out_neg_gsum,
            )
        },
        (SimdTier::Avx2, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            quant_u7_gsum::avx2::avx2_avx2_swiglu_batch(
                n,
                d_ff,
                d_ff_pad32,
                gate_up,
                row_buf,
                out_u7,
                out_scales,
                out_mins,
                out_neg_gsum,
            )
        },
        _ => {
            for i in 0..n {
                let (mn, mx) = simd::swiglu_row_with_minmax(
                    tier,
                    &gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                    row_buf,
                );
                quantize_row_u7_gsum_with_extrema(
                    backend,
                    d_ff,
                    d_ff_pad32,
                    row_buf,
                    mn,
                    mx,
                    &mut out_u7[i * d_ff_pad32..(i + 1) * d_ff_pad32],
                    &mut out_scales[i],
                    &mut out_mins[i],
                    &mut out_neg_gsum[i * n_groups..(i + 1) * n_groups],
                );
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (tier, backend);
        for i in 0..n {
            let (mn, mx) = simd::scalar::swiglu_row_with_minmax(
                &gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                row_buf,
            );
            quantize_row_u7_gsum_with_extrema(
                VnniBackend::Scalar,
                d_ff,
                d_ff_pad32,
                row_buf,
                mn,
                mx,
                &mut out_u7[i * d_ff_pad32..(i + 1) * d_ff_pad32],
                &mut out_scales[i],
                &mut out_mins[i],
                &mut out_neg_gsum[i * n_groups..(i + 1) * n_groups],
            );
        }
    }
}

/// Quantizes `x_f32: [n, d_in]` into `x_u7: [n, k_pad32]` (`0..=127`) + `(x_scales, x_mins)`.
/// Delegates straight to `v4_vnni::quantize_activations_u7` whenever `d_in % 32 == 0` (true for
/// all `d_model`, `d_ff`, `d_pol`, `action_dim` layers in standard V4 configs) and zero-pads to
/// `k_pad32` cleanly otherwise (e.g. `entity_dim = 80`, `goal_dim = 16`).
#[cfg(test)]
#[inline]
pub(crate) fn quantize_activations_u7_pad32(
    backend: VnniBackend,
    n: usize,
    d_in: usize,
    x_f32: &[f32],
    x_u7: &mut [u8],
    x_scales: &mut [f32],
    x_mins: &mut [f32],
) {
    let k_pad32 = d_in.div_ceil(32) * 32;
    debug_assert!(x_f32.len() >= n * d_in);
    debug_assert!(x_u7.len() >= n * k_pad32);
    debug_assert!(x_scales.len() >= n && x_mins.len() >= n);
    if d_in.is_multiple_of(32) {
        quantize_activations_u7(backend, n, d_in, x_f32, x_u7, x_scales, x_mins);
        return;
    }
    for r in 0..n {
        let row = &x_f32[r * d_in..(r + 1) * d_in];
        let (mn, mx) = if row.is_empty() {
            (0.0, 0.0)
        } else {
            let mut mn = row[0];
            let mut mx = row[0];
            let mut has_nan = mn.is_nan();
            for &v in &row[1..] {
                if v.is_nan() {
                    has_nan = true;
                }
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            if has_nan { (f32::NAN, f32::NAN) } else { (mn, mx) }
        };
        quantize_row_u7_with_extrema(
            backend,
            d_in,
            k_pad32,
            row,
            mn,
            mx,
            &mut x_u7[r * k_pad32..(r + 1) * k_pad32],
            &mut x_scales[r],
            &mut x_mins[r],
        );
    }
}

/// Stack buffer capacity for standalone `gemm_w4u7` calls (`768 * 4 = 3,072 B < 4 KB`, avoiding
/// Windows `__chkstk` and zero-initialization overhead via `MaybeUninit`).
#[cfg(test)]
const GSUM_STACK_CAP: usize = 768;

#[cfg(test)]
#[inline]
unsafe fn compute_neg_x_gsum_x8_scalar(
    n_rows: usize,
    n_groups: usize,
    k_pad32: usize,
    x_u7: &[u8],
    out: *mut i32,
) {
    for r in 0..n_rows {
        let row = &x_u7[r * k_pad32..];
        let op = unsafe { out.add(r * n_groups) };
        for g in 0..n_groups {
            let grp = &row[g * 32..g * 32 + 32];
            let mut s = 0i32;
            for &b in grp {
                s += b as i32;
            }
            unsafe {
                *op.add(g) = -(s << 3);
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn compute_neg_x_gsum_x8_avx2(
    n_rows: usize,
    n_groups: usize,
    k_pad32: usize,
    x_u7: *const u8,
    out: *mut i32,
) {
    let zero = _mm256_setzero_si256();
    unsafe {
        for r in 0..n_rows {
            let rp = x_u7.add(r * k_pad32);
            let op = out.add(r * n_groups);
            for g in 0..n_groups {
                let v = _mm256_loadu_si256(rp.add(g * 32).cast::<__m256i>());
                let sad = _mm256_sad_epu8(v, zero);
                let lo = _mm256_castsi256_si128(sad);
                let hi = _mm256_extracti128_si256(sad, 1);
                let s2 = _mm_add_epi64(lo, hi);
                let s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
                let sum = _mm_cvtsi128_si32(s1);
                *op.add(g) = -(sum << 3);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512_w4 {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn store_dequant_16<const ACCUMULATE_RESIDUAL: bool>(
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
                if ACCUMULATE_RESIDUAL {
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
                if ACCUMULATE_RESIDUAL {
                    for (i, &val) in tmp.iter().enumerate().take(valid) {
                        *dst.add(i) += val;
                    }
                } else {
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid);
                }
            }
        }
    }

    /// Loads 16 `f16` group scales and widens them to 16 `f32` lanes in 1 AVX-512F instruction.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn load_group_scales_16(sp: *const u16) -> __m512 {
        unsafe { _mm512_cvtph_ps(_mm256_load_si256(sp.cast::<__m256i>())) }
    }

    /// Unpacks 1 packed 64-byte ZMM into `(low_nibbles, high_nibbles)` in 3 vector ALU insts.
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn unpack_pair_64(wp: *const u8, mask_0f: __m512i) -> (__m512i, __m512i) {
        let raw = unsafe { _mm512_load_si512(wp.cast::<__m512i>()) };
        let w_lo = _mm512_and_si512(raw, mask_0f);
        let w_hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_0f);
        (w_lo, w_hi)
    }

    /// Pure-register `6×32` AVX-512 VNNI direct nibble-unpacking `W4Group32 / u7` GEMM
    /// (`12 FP32 ZMM + 12 INT32 ZMM = 24 accumulators`, ZERO register spills, 6× weight reuse,
    /// and swapped `(w_nib, x_u7)` operands since both `nib in 0..=15` and `u7 in 0..=127` are
    /// non-negative, enabling hardware `{1to16}` embedded memory broadcast in `vpdpbusd`!).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(crate) unsafe fn gemm_w4u7_impl<const ACCUMULATE_RESIDUAL: bool>(
        n: usize,
        w_q: &PackedW4Group32Matrix,
        ob_start: usize,
        ob_end: usize,
        out_stride: usize,
        x_u7: *const u8,
        x_scales: *const f32,
        x_mins: *const f32,
        neg_gsum_x8: *const i32,
        bias: Option<&[f32]>,
        out_f32: *mut f32,
    ) {
        let d_out = w_q.d_out;
        let k_pad32 = w_q.k_pad32;
        let n_groups = w_q.n_groups;
        let block_nib_bytes = n_groups * 256;
        let block_sc_elems = n_groups * 16;
        let w_base = w_q.nibbles.as_slice().as_ptr();
        let sc_base = w_q.group_scales_f16.as_slice().as_ptr();
        let wc_base = w_q.total_w_sum_scaled.as_slice().as_ptr();
        let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
        let mask_0f = _mm512_set1_epi8(0x0F);

        unsafe {
            let mut ob = ob_start;

            // 1-row fast path: process 4 column blocks (64 cols) per pass over X (8 accumulators).
            if n == 1 {
                let xs = _mm512_set1_ps(*x_scales);
                let xm = _mm512_set1_ps(*x_mins);
                let xp = x_u7.cast::<i32>();
                while ob + 4 <= ob_end && (ob + 4) * 16 <= d_out {
                    let col = ob * 16;
                    let mut wp0 = w_base.add(ob * block_nib_bytes);
                    let mut wp1 = wp0.add(block_nib_bytes);
                    let mut wp2 = wp1.add(block_nib_bytes);
                    let mut wp3 = wp2.add(block_nib_bytes);
                    let mut sp0 = sc_base.add(ob * block_sc_elems);
                    let mut sp1 = sp0.add(block_sc_elems);
                    let mut sp2 = sp1.add(block_sc_elems);
                    let mut sp3 = sp2.add(block_sc_elems);

                    let zf = _mm512_setzero_ps();
                    let (mut f0, mut f1, mut f2, mut f3) = (zf, zf, zf, zf);

                    for g in 0..n_groups {
                        let init = _mm512_set1_epi32(*neg_gsum_x8.add(g));
                        let (mut a0, mut a1, mut a2, mut a3) = (init, init, init, init);
                        let xpg = xp.add(g * 8);
                        for p in 0..4 {
                            let x_a = _mm512_set1_epi32(core::ptr::read_unaligned(xpg.add(2 * p)));
                            let x_b = _mm512_set1_epi32(core::ptr::read_unaligned(xpg.add(2 * p + 1)));

                            let (w0a, w0b) = unpack_pair_64(wp0, mask_0f);
                            a0 = _mm512_dpbusd_epi32(a0, w0a, x_a);
                            a0 = _mm512_dpbusd_epi32(a0, w0b, x_b);

                            let (w1a, w1b) = unpack_pair_64(wp1, mask_0f);
                            a1 = _mm512_dpbusd_epi32(a1, w1a, x_a);
                            a1 = _mm512_dpbusd_epi32(a1, w1b, x_b);

                            let (w2a, w2b) = unpack_pair_64(wp2, mask_0f);
                            a2 = _mm512_dpbusd_epi32(a2, w2a, x_a);
                            a2 = _mm512_dpbusd_epi32(a2, w2b, x_b);

                            let (w3a, w3b) = unpack_pair_64(wp3, mask_0f);
                            a3 = _mm512_dpbusd_epi32(a3, w3a, x_a);
                            a3 = _mm512_dpbusd_epi32(a3, w3b, x_b);

                            wp0 = wp0.add(64);
                            wp1 = wp1.add(64);
                            wp2 = wp2.add(64);
                            wp3 = wp3.add(64);
                        }
                        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), load_group_scales_16(sp0), f0);
                        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), load_group_scales_16(sp1), f1);
                        f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), load_group_scales_16(sp2), f2);
                        f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), load_group_scales_16(sp3), f3);
                        sp0 = sp0.add(16);
                        sp1 = sp1.add(16);
                        sp2 = sp2.add(16);
                        sp3 = sp3.add(16);
                    }

                    let op = out_f32.add(col);
                    let bp0 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                    let bp1 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 16) };
                    let bp2 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 32) };
                    let bp3 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 48) };
                    store_dequant_16::<ACCUMULATE_RESIDUAL>(f0, xs, xm, _mm512_loadu_ps(wc_base.add(col)), bp0, op, 16);
                    store_dequant_16::<ACCUMULATE_RESIDUAL>(f1, xs, xm, _mm512_loadu_ps(wc_base.add(col + 16)), bp1, op.add(16), 16);
                    store_dequant_16::<ACCUMULATE_RESIDUAL>(f2, xs, xm, _mm512_loadu_ps(wc_base.add(col + 32)), bp2, op.add(32), 16);
                    store_dequant_16::<ACCUMULATE_RESIDUAL>(f3, xs, xm, _mm512_loadu_ps(wc_base.add(col + 48)), bp3, op.add(48), 16);
                    ob += 4;
                }
            }

            // Main multi-row kernel: 2 column blocks (32 cols) × 6 rows pure-register (24 ZMM accs).
            while ob + 2 <= ob_end && (ob + 2) * 16 <= d_out {
                let col = ob * 16;
                let wb0 = w_base.add(ob * block_nib_bytes);
                let wb1 = wb0.add(block_nib_bytes);
                let sb0 = sc_base.add(ob * block_sc_elems);
                let sb1 = sb0.add(block_sc_elems);
                let bp0 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                let bp1 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 16) };
                let wc0 = _mm512_loadu_ps(wc_base.add(col));
                let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));

                let mut row = 0usize;
                while row + 6 <= n {
                    let zf = _mm512_setzero_ps();
                    let (mut f00, mut f01) = (zf, zf);
                    let (mut f10, mut f11) = (zf, zf);
                    let (mut f20, mut f21) = (zf, zf);
                    let (mut f30, mut f31) = (zf, zf);
                    let (mut f40, mut f41) = (zf, zf);
                    let (mut f50, mut f51) = (zf, zf);

                    let xp0 = x_u7.add(row * k_pad32).cast::<i32>();
                    let xp1 = x_u7.add((row + 1) * k_pad32).cast::<i32>();
                    let xp2 = x_u7.add((row + 2) * k_pad32).cast::<i32>();
                    let xp3 = x_u7.add((row + 3) * k_pad32).cast::<i32>();
                    let xp4 = x_u7.add((row + 4) * k_pad32).cast::<i32>();
                    let xp5 = x_u7.add((row + 5) * k_pad32).cast::<i32>();

                    let ng0 = neg_gsum_x8.add(row * n_groups);
                    let ng1 = neg_gsum_x8.add((row + 1) * n_groups);
                    let ng2 = neg_gsum_x8.add((row + 2) * n_groups);
                    let ng3 = neg_gsum_x8.add((row + 3) * n_groups);
                    let ng4 = neg_gsum_x8.add((row + 4) * n_groups);
                    let ng5 = neg_gsum_x8.add((row + 5) * n_groups);

                    let (mut wp0, mut wp1) = (wb0, wb1);
                    let (mut sp0, mut sp1) = (sb0, sb1);

                    for g in 0..n_groups {
                        let i0 = _mm512_set1_epi32(*ng0.add(g));
                        let i1 = _mm512_set1_epi32(*ng1.add(g));
                        let i2 = _mm512_set1_epi32(*ng2.add(g));
                        let i3 = _mm512_set1_epi32(*ng3.add(g));
                        let i4 = _mm512_set1_epi32(*ng4.add(g));
                        let i5 = _mm512_set1_epi32(*ng5.add(g));
                        let (mut a00, mut a01) = (i0, i0);
                        let (mut a10, mut a11) = (i1, i1);
                        let (mut a20, mut a21) = (i2, i2);
                        let (mut a30, mut a31) = (i3, i3);
                        let (mut a40, mut a41) = (i4, i4);
                        let (mut a50, mut a51) = (i5, i5);

                        let kg_base = g * 8;
                        for p in 0..4 {
                            let raw0 = _mm512_load_si512(wp0.cast::<__m512i>());
                            let raw1 = _mm512_load_si512(wp1.cast::<__m512i>());
                            let kg_a = kg_base + 2 * p;
                            let kg_b = kg_a + 1;

                            let w0a = _mm512_and_si512(raw0, mask_0f);
                            let w1a = _mm512_and_si512(raw1, mask_0f);

                            let x0a = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_a)));
                            a00 = _mm512_dpbusd_epi32(a00, w0a, x0a);
                            a01 = _mm512_dpbusd_epi32(a01, w1a, x0a);

                            let x1a = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_a)));
                            a10 = _mm512_dpbusd_epi32(a10, w0a, x1a);
                            a11 = _mm512_dpbusd_epi32(a11, w1a, x1a);

                            let x2a = _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg_a)));
                            a20 = _mm512_dpbusd_epi32(a20, w0a, x2a);
                            a21 = _mm512_dpbusd_epi32(a21, w1a, x2a);

                            let x3a = _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg_a)));
                            a30 = _mm512_dpbusd_epi32(a30, w0a, x3a);
                            a31 = _mm512_dpbusd_epi32(a31, w1a, x3a);

                            let x4a = _mm512_set1_epi32(core::ptr::read_unaligned(xp4.add(kg_a)));
                            a40 = _mm512_dpbusd_epi32(a40, w0a, x4a);
                            a41 = _mm512_dpbusd_epi32(a41, w1a, x4a);

                            let x5a = _mm512_set1_epi32(core::ptr::read_unaligned(xp5.add(kg_a)));
                            a50 = _mm512_dpbusd_epi32(a50, w0a, x5a);
                            a51 = _mm512_dpbusd_epi32(a51, w1a, x5a);

                            let w0b = _mm512_and_si512(_mm512_srli_epi16(raw0, 4), mask_0f);
                            let w1b = _mm512_and_si512(_mm512_srli_epi16(raw1, 4), mask_0f);

                            let x0b = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_b)));
                            a00 = _mm512_dpbusd_epi32(a00, w0b, x0b);
                            a01 = _mm512_dpbusd_epi32(a01, w1b, x0b);

                            let x1b = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_b)));
                            a10 = _mm512_dpbusd_epi32(a10, w0b, x1b);
                            a11 = _mm512_dpbusd_epi32(a11, w1b, x1b);

                            let x2b = _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg_b)));
                            a20 = _mm512_dpbusd_epi32(a20, w0b, x2b);
                            a21 = _mm512_dpbusd_epi32(a21, w1b, x2b);

                            let x3b = _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg_b)));
                            a30 = _mm512_dpbusd_epi32(a30, w0b, x3b);
                            a31 = _mm512_dpbusd_epi32(a31, w1b, x3b);

                            let x4b = _mm512_set1_epi32(core::ptr::read_unaligned(xp4.add(kg_b)));
                            a40 = _mm512_dpbusd_epi32(a40, w0b, x4b);
                            a41 = _mm512_dpbusd_epi32(a41, w1b, x4b);

                            let x5b = _mm512_set1_epi32(core::ptr::read_unaligned(xp5.add(kg_b)));
                            a50 = _mm512_dpbusd_epi32(a50, w0b, x5b);
                            a51 = _mm512_dpbusd_epi32(a51, w1b, x5b);

                            wp0 = wp0.add(64);
                            wp1 = wp1.add(64);
                        }

                        let s0 = load_group_scales_16(sp0);
                        let s1 = load_group_scales_16(sp1);
                        f00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a00), s0, f00);
                        f01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a01), s1, f01);
                        f10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a10), s0, f10);
                        f11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a11), s1, f11);
                        f20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a20), s0, f20);
                        f21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a21), s1, f21);
                        f30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a30), s0, f30);
                        f31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a31), s1, f31);
                        f40 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a40), s0, f40);
                        f41 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a41), s1, f41);
                        f50 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a50), s0, f50);
                        f51 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a51), s1, f51);

                        sp0 = sp0.add(16);
                        sp1 = sp1.add(16);
                    }

                    for (r, r0, r1) in [
                        (row, f00, f01),
                        (row + 1, f10, f11),
                        (row + 2, f20, f21),
                        (row + 3, f30, f31),
                        (row + 4, f40, f41),
                        (row + 5, f50, f51),
                    ] {
                        let xs = _mm512_set1_ps(*x_scales.add(r));
                        let xm = _mm512_set1_ps(*x_mins.add(r));
                        let op = out_f32.add(r * out_stride + col);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(r0, xs, xm, wc0, bp0, op, 16);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(r1, xs, xm, wc1, bp1, op.add(16), 16);
                    }
                    row += 6;
                }

                if row + 4 <= n {
                    let zf = _mm512_setzero_ps();
                    let (mut f00, mut f01) = (zf, zf);
                    let (mut f10, mut f11) = (zf, zf);
                    let (mut f20, mut f21) = (zf, zf);
                    let (mut f30, mut f31) = (zf, zf);

                    let xp0 = x_u7.add(row * k_pad32).cast::<i32>();
                    let xp1 = x_u7.add((row + 1) * k_pad32).cast::<i32>();
                    let xp2 = x_u7.add((row + 2) * k_pad32).cast::<i32>();
                    let xp3 = x_u7.add((row + 3) * k_pad32).cast::<i32>();
                    let ng0 = neg_gsum_x8.add(row * n_groups);
                    let ng1 = neg_gsum_x8.add((row + 1) * n_groups);
                    let ng2 = neg_gsum_x8.add((row + 2) * n_groups);
                    let ng3 = neg_gsum_x8.add((row + 3) * n_groups);

                    let (mut wp0, mut wp1) = (wb0, wb1);
                    let (mut sp0, mut sp1) = (sb0, sb1);

                    for g in 0..n_groups {
                        let i0 = _mm512_set1_epi32(*ng0.add(g));
                        let i1 = _mm512_set1_epi32(*ng1.add(g));
                        let i2 = _mm512_set1_epi32(*ng2.add(g));
                        let i3 = _mm512_set1_epi32(*ng3.add(g));
                        let (mut a00, mut a01) = (i0, i0);
                        let (mut a10, mut a11) = (i1, i1);
                        let (mut a20, mut a21) = (i2, i2);
                        let (mut a30, mut a31) = (i3, i3);

                        let kg_base = g * 8;
                        for p in 0..4 {
                            let raw0 = _mm512_load_si512(wp0.cast::<__m512i>());
                            let raw1 = _mm512_load_si512(wp1.cast::<__m512i>());
                            let kg_a = kg_base + 2 * p;
                            let kg_b = kg_a + 1;

                            let w0a = _mm512_and_si512(raw0, mask_0f);
                            let w1a = _mm512_and_si512(raw1, mask_0f);
                            let x0a = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_a)));
                            let x1a = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_a)));
                            let x2a = _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg_a)));
                            let x3a = _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg_a)));
                            a00 = _mm512_dpbusd_epi32(a00, w0a, x0a);
                            a01 = _mm512_dpbusd_epi32(a01, w1a, x0a);
                            a10 = _mm512_dpbusd_epi32(a10, w0a, x1a);
                            a11 = _mm512_dpbusd_epi32(a11, w1a, x1a);
                            a20 = _mm512_dpbusd_epi32(a20, w0a, x2a);
                            a21 = _mm512_dpbusd_epi32(a21, w1a, x2a);
                            a30 = _mm512_dpbusd_epi32(a30, w0a, x3a);
                            a31 = _mm512_dpbusd_epi32(a31, w1a, x3a);

                            let w0b = _mm512_and_si512(_mm512_srli_epi16(raw0, 4), mask_0f);
                            let w1b = _mm512_and_si512(_mm512_srli_epi16(raw1, 4), mask_0f);
                            let x0b = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_b)));
                            let x1b = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_b)));
                            let x2b = _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg_b)));
                            let x3b = _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg_b)));
                            a00 = _mm512_dpbusd_epi32(a00, w0b, x0b);
                            a01 = _mm512_dpbusd_epi32(a01, w1b, x0b);
                            a10 = _mm512_dpbusd_epi32(a10, w0b, x1b);
                            a11 = _mm512_dpbusd_epi32(a11, w1b, x1b);
                            a20 = _mm512_dpbusd_epi32(a20, w0b, x2b);
                            a21 = _mm512_dpbusd_epi32(a21, w1b, x2b);
                            a30 = _mm512_dpbusd_epi32(a30, w0b, x3b);
                            a31 = _mm512_dpbusd_epi32(a31, w1b, x3b);

                            wp0 = wp0.add(64);
                            wp1 = wp1.add(64);
                        }

                        let s0 = load_group_scales_16(sp0);
                        let s1 = load_group_scales_16(sp1);
                        f00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a00), s0, f00);
                        f01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a01), s1, f01);
                        f10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a10), s0, f10);
                        f11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a11), s1, f11);
                        f20 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a20), s0, f20);
                        f21 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a21), s1, f21);
                        f30 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a30), s0, f30);
                        f31 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a31), s1, f31);
                        sp0 = sp0.add(16);
                        sp1 = sp1.add(16);
                    }

                    for (r, r0, r1) in [
                        (row, f00, f01),
                        (row + 1, f10, f11),
                        (row + 2, f20, f21),
                        (row + 3, f30, f31),
                    ] {
                        let xs = _mm512_set1_ps(*x_scales.add(r));
                        let xm = _mm512_set1_ps(*x_mins.add(r));
                        let op = out_f32.add(r * out_stride + col);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(r0, xs, xm, wc0, bp0, op, 16);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(r1, xs, xm, wc1, bp1, op.add(16), 16);
                    }
                    row += 4;
                }

                if row + 2 <= n {
                    let zf = _mm512_setzero_ps();
                    let (mut f00, mut f01) = (zf, zf);
                    let (mut f10, mut f11) = (zf, zf);
                    let xp0 = x_u7.add(row * k_pad32).cast::<i32>();
                    let xp1 = x_u7.add((row + 1) * k_pad32).cast::<i32>();
                    let ng0 = neg_gsum_x8.add(row * n_groups);
                    let ng1 = neg_gsum_x8.add((row + 1) * n_groups);
                    let (mut wp0, mut wp1) = (wb0, wb1);
                    let (mut sp0, mut sp1) = (sb0, sb1);

                    for g in 0..n_groups {
                        let i0 = _mm512_set1_epi32(*ng0.add(g));
                        let i1 = _mm512_set1_epi32(*ng1.add(g));
                        let (mut a00, mut a01) = (i0, i0);
                        let (mut a10, mut a11) = (i1, i1);
                        let kg_base = g * 8;
                        for p in 0..4 {
                            let (w0a, w0b) = unpack_pair_64(wp0, mask_0f);
                            let (w1a, w1b) = unpack_pair_64(wp1, mask_0f);
                            let kg_a = kg_base + 2 * p;
                            let kg_b = kg_a + 1;
                            let x0a = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_a)));
                            let x1a = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_a)));
                            a00 = _mm512_dpbusd_epi32(a00, w0a, x0a);
                            a01 = _mm512_dpbusd_epi32(a01, w1a, x0a);
                            a10 = _mm512_dpbusd_epi32(a10, w0a, x1a);
                            a11 = _mm512_dpbusd_epi32(a11, w1a, x1a);

                            let x0b = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_b)));
                            let x1b = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_b)));
                            a00 = _mm512_dpbusd_epi32(a00, w0b, x0b);
                            a01 = _mm512_dpbusd_epi32(a01, w1b, x0b);
                            a10 = _mm512_dpbusd_epi32(a10, w0b, x1b);
                            a11 = _mm512_dpbusd_epi32(a11, w1b, x1b);

                            wp0 = wp0.add(64);
                            wp1 = wp1.add(64);
                        }
                        let s0 = load_group_scales_16(sp0);
                        let s1 = load_group_scales_16(sp1);
                        f00 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a00), s0, f00);
                        f01 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a01), s1, f01);
                        f10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a10), s0, f10);
                        f11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a11), s1, f11);
                        sp0 = sp0.add(16);
                        sp1 = sp1.add(16);
                    }

                    for (r, r0, r1) in [(row, f00, f01), (row + 1, f10, f11)] {
                        let xs = _mm512_set1_ps(*x_scales.add(r));
                        let xm = _mm512_set1_ps(*x_mins.add(r));
                        let op = out_f32.add(r * out_stride + col);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(r0, xs, xm, wc0, bp0, op, 16);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(r1, xs, xm, wc1, bp1, op.add(16), 16);
                    }
                    row += 2;
                }

                if row < n {
                    let zf = _mm512_setzero_ps();
                    let (mut f0, mut f1) = (zf, zf);
                    let xp = x_u7.add(row * k_pad32).cast::<i32>();
                    let ng = neg_gsum_x8.add(row * n_groups);
                    let (mut wp0, mut wp1) = (wb0, wb1);
                    let (mut sp0, mut sp1) = (sb0, sb1);

                    for g in 0..n_groups {
                        let init = _mm512_set1_epi32(*ng.add(g));
                        let (mut a0, mut a1) = (init, init);
                        let kg_base = g * 8;
                        for p in 0..4 {
                            let (w0a, w0b) = unpack_pair_64(wp0, mask_0f);
                            let (w1a, w1b) = unpack_pair_64(wp1, mask_0f);
                            let x_a = _mm512_set1_epi32(core::ptr::read_unaligned(xp.add(kg_base + 2 * p)));
                            let x_b = _mm512_set1_epi32(core::ptr::read_unaligned(xp.add(kg_base + 2 * p + 1)));
                            a0 = _mm512_dpbusd_epi32(a0, w0a, x_a);
                            a1 = _mm512_dpbusd_epi32(a1, w1a, x_a);
                            a0 = _mm512_dpbusd_epi32(a0, w0b, x_b);
                            a1 = _mm512_dpbusd_epi32(a1, w1b, x_b);
                            wp0 = wp0.add(64);
                            wp1 = wp1.add(64);
                        }
                        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), load_group_scales_16(sp0), f0);
                        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), load_group_scales_16(sp1), f1);
                        sp0 = sp0.add(16);
                        sp1 = sp1.add(16);
                    }
                    let xs = _mm512_set1_ps(*x_scales.add(row));
                    let xm = _mm512_set1_ps(*x_mins.add(row));
                    let op = out_f32.add(row * out_stride + col);
                    store_dequant_16::<ACCUMULATE_RESIDUAL>(f0, xs, xm, wc0, bp0, op, 16);
                    store_dequant_16::<ACCUMULATE_RESIDUAL>(f1, xs, xm, wc1, bp1, op.add(16), 16);
                }
                ob += 2;
            }

            // Remainder 16-col blocks (including tail `d_out % 16 != 0`).
            while ob < ob_end {
                let col = ob * 16;
                let valid = (d_out - col).min(16);
                let wb0 = w_base.add(ob * block_nib_bytes);
                let sb0 = sc_base.add(ob * block_sc_elems);
                let bp0 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                let wc0 = _mm512_loadu_ps(wc_base.add(col));

                let mut row = 0usize;
                while row + 4 <= n {
                    let zf = _mm512_setzero_ps();
                    let (mut f0, mut f1, mut f2, mut f3) = (zf, zf, zf, zf);
                    let xp0 = x_u7.add(row * k_pad32).cast::<i32>();
                    let xp1 = x_u7.add((row + 1) * k_pad32).cast::<i32>();
                    let xp2 = x_u7.add((row + 2) * k_pad32).cast::<i32>();
                    let xp3 = x_u7.add((row + 3) * k_pad32).cast::<i32>();
                    let ng0 = neg_gsum_x8.add(row * n_groups);
                    let ng1 = neg_gsum_x8.add((row + 1) * n_groups);
                    let ng2 = neg_gsum_x8.add((row + 2) * n_groups);
                    let ng3 = neg_gsum_x8.add((row + 3) * n_groups);
                    let mut wp = wb0;
                    let mut sp = sb0;
                    for g in 0..n_groups {
                        let mut a0 = _mm512_set1_epi32(*ng0.add(g));
                        let mut a1 = _mm512_set1_epi32(*ng1.add(g));
                        let mut a2 = _mm512_set1_epi32(*ng2.add(g));
                        let mut a3 = _mm512_set1_epi32(*ng3.add(g));
                        let kg_base = g * 8;
                        for p in 0..4 {
                            let (wa, wb) = unpack_pair_64(wp, mask_0f);
                            let kg_a = kg_base + 2 * p;
                            let kg_b = kg_a + 1;
                            a0 = _mm512_dpbusd_epi32(a0, wa, _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_a))));
                            a1 = _mm512_dpbusd_epi32(a1, wa, _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_a))));
                            a2 = _mm512_dpbusd_epi32(a2, wa, _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg_a))));
                            a3 = _mm512_dpbusd_epi32(a3, wa, _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg_a))));
                            a0 = _mm512_dpbusd_epi32(a0, wb, _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_b))));
                            a1 = _mm512_dpbusd_epi32(a1, wb, _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_b))));
                            a2 = _mm512_dpbusd_epi32(a2, wb, _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg_b))));
                            a3 = _mm512_dpbusd_epi32(a3, wb, _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg_b))));
                            wp = wp.add(64);
                        }
                        let s = load_group_scales_16(sp);
                        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), s, f0);
                        f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), s, f1);
                        f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2), s, f2);
                        f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a3), s, f3);
                        sp = sp.add(16);
                    }
                    for (r, fv) in [(row, f0), (row + 1, f1), (row + 2, f2), (row + 3, f3)] {
                        let xs = _mm512_set1_ps(*x_scales.add(r));
                        let xm = _mm512_set1_ps(*x_mins.add(r));
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(
                            fv,
                            xs,
                            xm,
                            wc0,
                            bp0,
                            out_f32.add(r * out_stride + col),
                            valid,
                        );
                    }
                    row += 4;
                }
                while row < n {
                    let mut f0 = _mm512_setzero_ps();
                    let xp = x_u7.add(row * k_pad32).cast::<i32>();
                    let ng = neg_gsum_x8.add(row * n_groups);
                    let mut wp = wb0;
                    let mut sp = sb0;
                    for g in 0..n_groups {
                        let mut a0 = _mm512_set1_epi32(*ng.add(g));
                        let kg_base = g * 8;
                        for p in 0..4 {
                            let (wa, wb) = unpack_pair_64(wp, mask_0f);
                            a0 = _mm512_dpbusd_epi32(a0, wa, _mm512_set1_epi32(core::ptr::read_unaligned(xp.add(kg_base + 2 * p))));
                            a0 = _mm512_dpbusd_epi32(a0, wb, _mm512_set1_epi32(core::ptr::read_unaligned(xp.add(kg_base + 2 * p + 1))));
                            wp = wp.add(64);
                        }
                        f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), load_group_scales_16(sp), f0);
                        sp = sp.add(16);
                    }
                    let xs = _mm512_set1_ps(*x_scales.add(row));
                    let xm = _mm512_set1_ps(*x_mins.add(row));
                    store_dequant_16::<ACCUMULATE_RESIDUAL>(
                        f0,
                        xs,
                        xm,
                        wc0,
                        bp0,
                        out_f32.add(row * out_stride + col),
                        valid,
                    );
                    row += 1;
                }
                ob += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_w4 {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn store_dequant_8<const ACCUMULATE_RESIDUAL: bool>(
        f_acc: __m256,
        xs: __m256,
        xm: __m256,
        wc: __m256,
        bias_ptr: *const f32,
        dst: *mut f32,
        valid: usize,
    ) {
        if valid == 0 {
            return;
        }
        let mut y = _mm256_fmadd_ps(f_acc, xs, _mm256_mul_ps(xm, wc));
        unsafe {
            if valid >= 8 {
                if !bias_ptr.is_null() {
                    y = _mm256_add_ps(y, _mm256_loadu_ps(bias_ptr));
                }
                if ACCUMULATE_RESIDUAL {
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
                if ACCUMULATE_RESIDUAL {
                    for (i, &val) in tmp.iter().enumerate().take(valid) {
                        *dst.add(i) += val;
                    }
                } else {
                    core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid);
                }
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn load_scales_16_f16c(sp: *const u16) -> (__m256, __m256) {
        unsafe {
            let s_lo = _mm256_cvtph_ps(_mm_load_si128(sp.cast::<__m128i>()));
            let s_hi = _mm256_cvtph_ps(_mm_load_si128(sp.add(8).cast::<__m128i>()));
            (s_lo, s_hi)
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn load_scales_16_soft(sp: *const u16) -> (__m256, __m256) {
        let mut tmp = [0.0f32; 16];
        unsafe {
            for (i, slot) in tmp.iter_mut().enumerate() {
                *slot = f16_to_f32(*sp.add(i));
            }
            (
                _mm256_loadu_ps(tmp.as_ptr()),
                _mm256_loadu_ps(tmp.as_ptr().add(8)),
            )
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn unpack_half_32(wp: *const u8, mask_0f: __m256i) -> (__m256i, __m256i) {
        let raw = unsafe { _mm256_load_si256(wp.cast::<__m256i>()) };
        let w_lo = _mm256_and_si256(raw, mask_0f);
        let w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
        (w_lo, w_hi)
    }

    /// `4×16` AVX2 direct nibble-unpacking `W4Group32 / u7` GEMM using zero-overflow `i16`
    /// group accumulation (`8 * 2 * 127 * 15 = 30,480 <= 32,767` -> 1× `vpmaddwd` per 32-K group!).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(crate) unsafe fn gemm_w4u7_f16c<const ACCUMULATE_RESIDUAL: bool>(
        n: usize,
        w_q: &PackedW4Group32Matrix,
        ob_start: usize,
        ob_end: usize,
        out_stride: usize,
        x_u7: *const u8,
        x_scales: *const f32,
        x_mins: *const f32,
        neg_gsum_x8: *const i32,
        bias: Option<&[f32]>,
        out_f32: *mut f32,
    ) {
        unsafe {
            gemm_w4u7_core::<ACCUMULATE_RESIDUAL, true>(
                n,
                w_q,
                ob_start,
                ob_end,
                out_stride,
                x_u7,
                x_scales,
                x_mins,
                neg_gsum_x8,
                bias,
                out_f32,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn gemm_w4u7_no_f16c<const ACCUMULATE_RESIDUAL: bool>(
        n: usize,
        w_q: &PackedW4Group32Matrix,
        ob_start: usize,
        ob_end: usize,
        out_stride: usize,
        x_u7: *const u8,
        x_scales: *const f32,
        x_mins: *const f32,
        neg_gsum_x8: *const i32,
        bias: Option<&[f32]>,
        out_f32: *mut f32,
    ) {
        unsafe {
            gemm_w4u7_core::<ACCUMULATE_RESIDUAL, false>(
                n,
                w_q,
                ob_start,
                ob_end,
                out_stride,
                x_u7,
                x_scales,
                x_mins,
                neg_gsum_x8,
                bias,
                out_f32,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gemm_w4u7_core<const ACCUMULATE_RESIDUAL: bool, const USE_F16C: bool>(
        n: usize,
        w_q: &PackedW4Group32Matrix,
        ob_start: usize,
        ob_end: usize,
        out_stride: usize,
        x_u7: *const u8,
        x_scales: *const f32,
        x_mins: *const f32,
        neg_gsum_x8: *const i32,
        bias: Option<&[f32]>,
        out_f32: *mut f32,
    ) {
        let d_out = w_q.d_out;
        let k_pad32 = w_q.k_pad32;
        let n_groups = w_q.n_groups;
        let block_nib_bytes = n_groups * 256;
        let block_sc_elems = n_groups * 16;
        let w_base = w_q.nibbles.as_slice().as_ptr();
        let sc_base = w_q.group_scales_f16.as_slice().as_ptr();
        let wc_base = w_q.total_w_sum_scaled.as_slice().as_ptr();
        let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
        let mask_0f = _mm256_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);

        unsafe {
            for ob in ob_start..ob_end {
                let col = ob * 16;
                let valid = (d_out - col).min(16);
                let v_lo = valid.min(8);
                let v_hi = valid.saturating_sub(8);
                let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                let bp_hi = if b_base.is_null() || v_hi == 0 {
                    core::ptr::null()
                } else {
                    b_base.add(col + 8)
                };
                let wb = w_base.add(ob * block_nib_bytes);
                let sb = sc_base.add(ob * block_sc_elems);
                let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));

                let mut row = 0usize;
                while row + 4 <= n {
                    let zf = _mm256_setzero_ps();
                    let mut fl = [zf; 4];
                    let mut fh = [zf; 4];

                    let xp0 = x_u7.add(row * k_pad32).cast::<i32>();
                    let xp1 = x_u7.add((row + 1) * k_pad32).cast::<i32>();
                    let xp2 = x_u7.add((row + 2) * k_pad32).cast::<i32>();
                    let xp3 = x_u7.add((row + 3) * k_pad32).cast::<i32>();
                    let ng0 = neg_gsum_x8.add(row * n_groups);
                    let ng1 = neg_gsum_x8.add((row + 1) * n_groups);
                    let ng2 = neg_gsum_x8.add((row + 2) * n_groups);
                    let ng3 = neg_gsum_x8.add((row + 3) * n_groups);
                    let mut wp = wb;
                    let mut sp = sb;

                    for g in 0..n_groups {
                        let z = _mm256_setzero_si256();
                        let (mut s0l, mut s0h) = (z, z);
                        let (mut s1l, mut s1h) = (z, z);
                        let (mut s2l, mut s2h) = (z, z);
                        let (mut s3l, mut s3h) = (z, z);

                        let kg_base = g * 8;
                        for p in 0..4 {
                            let (wla, wlb) = unpack_half_32(wp, mask_0f);
                            let (wha, whb) = unpack_half_32(wp.add(32), mask_0f);
                            let kg_a = kg_base + 2 * p;
                            let kg_b = kg_a + 1;

                            let x0a = _mm256_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_a)));
                            s0l = _mm256_add_epi16(s0l, _mm256_maddubs_epi16(x0a, wla));
                            s0h = _mm256_add_epi16(s0h, _mm256_maddubs_epi16(x0a, wha));

                            let x1a = _mm256_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_a)));
                            s1l = _mm256_add_epi16(s1l, _mm256_maddubs_epi16(x1a, wla));
                            s1h = _mm256_add_epi16(s1h, _mm256_maddubs_epi16(x1a, wha));

                            let x2a = _mm256_set1_epi32(core::ptr::read_unaligned(xp2.add(kg_a)));
                            s2l = _mm256_add_epi16(s2l, _mm256_maddubs_epi16(x2a, wla));
                            s2h = _mm256_add_epi16(s2h, _mm256_maddubs_epi16(x2a, wha));

                            let x3a = _mm256_set1_epi32(core::ptr::read_unaligned(xp3.add(kg_a)));
                            s3l = _mm256_add_epi16(s3l, _mm256_maddubs_epi16(x3a, wla));
                            s3h = _mm256_add_epi16(s3h, _mm256_maddubs_epi16(x3a, wha));

                            let x0b = _mm256_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_b)));
                            s0l = _mm256_add_epi16(s0l, _mm256_maddubs_epi16(x0b, wlb));
                            s0h = _mm256_add_epi16(s0h, _mm256_maddubs_epi16(x0b, whb));

                            let x1b = _mm256_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_b)));
                            s1l = _mm256_add_epi16(s1l, _mm256_maddubs_epi16(x1b, wlb));
                            s1h = _mm256_add_epi16(s1h, _mm256_maddubs_epi16(x1b, whb));

                            let x2b = _mm256_set1_epi32(core::ptr::read_unaligned(xp2.add(kg_b)));
                            s2l = _mm256_add_epi16(s2l, _mm256_maddubs_epi16(x2b, wlb));
                            s2h = _mm256_add_epi16(s2h, _mm256_maddubs_epi16(x2b, whb));

                            let x3b = _mm256_set1_epi32(core::ptr::read_unaligned(xp3.add(kg_b)));
                            s3l = _mm256_add_epi16(s3l, _mm256_maddubs_epi16(x3b, wlb));
                            s3h = _mm256_add_epi16(s3h, _mm256_maddubs_epi16(x3b, whb));

                            wp = wp.add(64);
                        }

                        let (sc_lo, sc_hi) = if USE_F16C {
                            load_scales_16_f16c(sp)
                        } else {
                            load_scales_16_soft(sp)
                        };
                        let o0 = _mm256_set1_epi32(*ng0.add(g));
                        let o1 = _mm256_set1_epi32(*ng1.add(g));
                        let o2 = _mm256_set1_epi32(*ng2.add(g));
                        let o3 = _mm256_set1_epi32(*ng3.add(g));

                        fl[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(s0l, ones), o0)), sc_lo, fl[0]);
                        fh[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(s0h, ones), o0)), sc_hi, fh[0]);
                        fl[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(s1l, ones), o1)), sc_lo, fl[1]);
                        fh[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(s1h, ones), o1)), sc_hi, fh[1]);
                        fl[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(s2l, ones), o2)), sc_lo, fl[2]);
                        fh[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(s2h, ones), o2)), sc_hi, fh[2]);
                        fl[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(s3l, ones), o3)), sc_lo, fl[3]);
                        fh[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(s3h, ones), o3)), sc_hi, fh[3]);
                        sp = sp.add(16);
                    }

                    for i in 0..4 {
                        let r = row + i;
                        let xs = _mm256_set1_ps(*x_scales.add(r));
                        let xm = _mm256_set1_ps(*x_mins.add(r));
                        let op = out_f32.add(r * out_stride + col);
                        store_dequant_8::<ACCUMULATE_RESIDUAL>(fl[i], xs, xm, wc_lo, bp_lo, op, v_lo);
                        if v_hi > 0 {
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(fh[i], xs, xm, wc_hi, bp_hi, op.add(8), v_hi);
                        }
                    }
                    row += 4;
                }

                while row < n {
                    let mut fl = _mm256_setzero_ps();
                    let mut fh = _mm256_setzero_ps();
                    let xp = x_u7.add(row * k_pad32).cast::<i32>();
                    let ng = neg_gsum_x8.add(row * n_groups);
                    let mut wp = wb;
                    let mut sp = sb;
                    for g in 0..n_groups {
                        let mut sl = _mm256_setzero_si256();
                        let mut sh = _mm256_setzero_si256();
                        let kg_base = g * 8;
                        for p in 0..4 {
                            let (wla, wlb) = unpack_half_32(wp, mask_0f);
                            let (wha, whb) = unpack_half_32(wp.add(32), mask_0f);
                            let xa = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg_base + 2 * p)));
                            let xb = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg_base + 2 * p + 1)));
                            sl = _mm256_add_epi16(sl, _mm256_maddubs_epi16(xa, wla));
                            sh = _mm256_add_epi16(sh, _mm256_maddubs_epi16(xa, wha));
                            sl = _mm256_add_epi16(sl, _mm256_maddubs_epi16(xb, wlb));
                            sh = _mm256_add_epi16(sh, _mm256_maddubs_epi16(xb, whb));
                            wp = wp.add(64);
                        }
                        let (sc_lo, sc_hi) = if USE_F16C {
                            load_scales_16_f16c(sp)
                        } else {
                            load_scales_16_soft(sp)
                        };
                        let o = _mm256_set1_epi32(*ng.add(g));
                        fl = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(sl, ones), o)), sc_lo, fl);
                        fh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(sh, ones), o)), sc_hi, fh);
                        sp = sp.add(16);
                    }
                    let xs = _mm256_set1_ps(*x_scales.add(row));
                    let xm = _mm256_set1_ps(*x_mins.add(row));
                    let op = out_f32.add(row * out_stride + col);
                    store_dequant_8::<ACCUMULATE_RESIDUAL>(fl, xs, xm, wc_lo, bp_lo, op, v_lo);
                    if v_hi > 0 {
                        store_dequant_8::<ACCUMULATE_RESIDUAL>(fh, xs, xm, wc_hi, bp_hi, op.add(8), v_hi);
                    }
                    row += 1;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx_vnni_w4 {
    use super::avx2_w4::{load_scales_16_f16c, store_dequant_8};
    use super::*;

    #[inline(always)]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    unsafe fn unpack_half_32(wp: *const u8, mask_0f: __m256i) -> (__m256i, __m256i) {
        let raw = unsafe { _mm256_load_si256(wp.cast::<__m256i>()) };
        let w_lo = _mm256_and_si256(raw, mask_0f);
        let w_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0f);
        (w_lo, w_hi)
    }

    /// `4×16` 256-bit VEX AVX-VNNI direct nibble-unpacking `W4Group32 / u7` GEMM.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub(crate) unsafe fn gemm_w4u7_impl<const ACCUMULATE_RESIDUAL: bool>(
        n: usize,
        w_q: &PackedW4Group32Matrix,
        ob_start: usize,
        ob_end: usize,
        out_stride: usize,
        x_u7: *const u8,
        x_scales: *const f32,
        x_mins: *const f32,
        neg_gsum_x8: *const i32,
        bias: Option<&[f32]>,
        out_f32: *mut f32,
    ) {
        let d_out = w_q.d_out;
        let k_pad32 = w_q.k_pad32;
        let n_groups = w_q.n_groups;
        let block_nib_bytes = n_groups * 256;
        let block_sc_elems = n_groups * 16;
        let w_base = w_q.nibbles.as_slice().as_ptr();
        let sc_base = w_q.group_scales_f16.as_slice().as_ptr();
        let wc_base = w_q.total_w_sum_scaled.as_slice().as_ptr();
        let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
        let mask_0f = _mm256_set1_epi8(0x0F);

        unsafe {
            for ob in ob_start..ob_end {
                let col = ob * 16;
                let valid = (d_out - col).min(16);
                let v_lo = valid.min(8);
                let v_hi = valid.saturating_sub(8);
                let bp_lo = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                let bp_hi = if b_base.is_null() || v_hi == 0 {
                    core::ptr::null()
                } else {
                    b_base.add(col + 8)
                };
                let wb = w_base.add(ob * block_nib_bytes);
                let sb = sc_base.add(ob * block_sc_elems);
                let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));

                let mut row = 0usize;
                while row + 4 <= n {
                    let zf = _mm256_setzero_ps();
                    let mut fl = [zf; 4];
                    let mut fh = [zf; 4];

                    let xp0 = x_u7.add(row * k_pad32).cast::<i32>();
                    let xp1 = x_u7.add((row + 1) * k_pad32).cast::<i32>();
                    let xp2 = x_u7.add((row + 2) * k_pad32).cast::<i32>();
                    let xp3 = x_u7.add((row + 3) * k_pad32).cast::<i32>();
                    let ng0 = neg_gsum_x8.add(row * n_groups);
                    let ng1 = neg_gsum_x8.add((row + 1) * n_groups);
                    let ng2 = neg_gsum_x8.add((row + 2) * n_groups);
                    let ng3 = neg_gsum_x8.add((row + 3) * n_groups);
                    let mut wp = wb;
                    let mut sp = sb;

                    for g in 0..n_groups {
                        let o0 = _mm256_set1_epi32(*ng0.add(g));
                        let o1 = _mm256_set1_epi32(*ng1.add(g));
                        let o2 = _mm256_set1_epi32(*ng2.add(g));
                        let o3 = _mm256_set1_epi32(*ng3.add(g));
                        let (mut a0l, mut a0h) = (o0, o0);
                        let (mut a1l, mut a1h) = (o1, o1);
                        let (mut a2l, mut a2h) = (o2, o2);
                        let (mut a3l, mut a3h) = (o3, o3);

                        let kg_base = g * 8;
                        for p in 0..4 {
                            let (wla, wlb) = unpack_half_32(wp, mask_0f);
                            let (wha, whb) = unpack_half_32(wp.add(32), mask_0f);
                            let kg_a = kg_base + 2 * p;
                            let kg_b = kg_a + 1;

                            let x0a = _mm256_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_a)));
                            a0l = _mm256_dpbusd_avx_epi32(a0l, x0a, wla);
                            a0h = _mm256_dpbusd_avx_epi32(a0h, x0a, wha);

                            let x1a = _mm256_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_a)));
                            a1l = _mm256_dpbusd_avx_epi32(a1l, x1a, wla);
                            a1h = _mm256_dpbusd_avx_epi32(a1h, x1a, wha);

                            let x2a = _mm256_set1_epi32(core::ptr::read_unaligned(xp2.add(kg_a)));
                            a2l = _mm256_dpbusd_avx_epi32(a2l, x2a, wla);
                            a2h = _mm256_dpbusd_avx_epi32(a2h, x2a, wha);

                            let x3a = _mm256_set1_epi32(core::ptr::read_unaligned(xp3.add(kg_a)));
                            a3l = _mm256_dpbusd_avx_epi32(a3l, x3a, wla);
                            a3h = _mm256_dpbusd_avx_epi32(a3h, x3a, wha);

                            let x0b = _mm256_set1_epi32(core::ptr::read_unaligned(xp0.add(kg_b)));
                            a0l = _mm256_dpbusd_avx_epi32(a0l, x0b, wlb);
                            a0h = _mm256_dpbusd_avx_epi32(a0h, x0b, whb);

                            let x1b = _mm256_set1_epi32(core::ptr::read_unaligned(xp1.add(kg_b)));
                            a1l = _mm256_dpbusd_avx_epi32(a1l, x1b, wlb);
                            a1h = _mm256_dpbusd_avx_epi32(a1h, x1b, whb);

                            let x2b = _mm256_set1_epi32(core::ptr::read_unaligned(xp2.add(kg_b)));
                            a2l = _mm256_dpbusd_avx_epi32(a2l, x2b, wlb);
                            a2h = _mm256_dpbusd_avx_epi32(a2h, x2b, whb);

                            let x3b = _mm256_set1_epi32(core::ptr::read_unaligned(xp3.add(kg_b)));
                            a3l = _mm256_dpbusd_avx_epi32(a3l, x3b, wlb);
                            a3h = _mm256_dpbusd_avx_epi32(a3h, x3b, whb);

                            wp = wp.add(64);
                        }
                        let (sc_lo, sc_hi) = load_scales_16_f16c(sp);
                        fl[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0l), sc_lo, fl[0]);
                        fh[0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a0h), sc_hi, fh[0]);
                        fl[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1l), sc_lo, fl[1]);
                        fh[1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a1h), sc_hi, fh[1]);
                        fl[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a2l), sc_lo, fl[2]);
                        fh[2] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a2h), sc_hi, fh[2]);
                        fl[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a3l), sc_lo, fl[3]);
                        fh[3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a3h), sc_hi, fh[3]);
                        sp = sp.add(16);
                    }

                    for i in 0..4 {
                        let r = row + i;
                        let xs = _mm256_set1_ps(*x_scales.add(r));
                        let xm = _mm256_set1_ps(*x_mins.add(r));
                        let op = out_f32.add(r * out_stride + col);
                        store_dequant_8::<ACCUMULATE_RESIDUAL>(fl[i], xs, xm, wc_lo, bp_lo, op, v_lo);
                        if v_hi > 0 {
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(fh[i], xs, xm, wc_hi, bp_hi, op.add(8), v_hi);
                        }
                    }
                    row += 4;
                }

                while row < n {
                    let mut fl = _mm256_setzero_ps();
                    let mut fh = _mm256_setzero_ps();
                    let xp = x_u7.add(row * k_pad32).cast::<i32>();
                    let ng = neg_gsum_x8.add(row * n_groups);
                    let mut wp = wb;
                    let mut sp = sb;
                    for g in 0..n_groups {
                        let o = _mm256_set1_epi32(*ng.add(g));
                        let (mut al, mut ah) = (o, o);
                        let kg_base = g * 8;
                        for p in 0..4 {
                            let (wla, wlb) = unpack_half_32(wp, mask_0f);
                            let (wha, whb) = unpack_half_32(wp.add(32), mask_0f);
                            let xa = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg_base + 2 * p)));
                            let xb = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg_base + 2 * p + 1)));
                            al = _mm256_dpbusd_avx_epi32(al, xa, wla);
                            ah = _mm256_dpbusd_avx_epi32(ah, xa, wha);
                            al = _mm256_dpbusd_avx_epi32(al, xb, wlb);
                            ah = _mm256_dpbusd_avx_epi32(ah, xb, whb);
                            wp = wp.add(64);
                        }
                        let (sc_lo, sc_hi) = load_scales_16_f16c(sp);
                        fl = _mm256_fmadd_ps(_mm256_cvtepi32_ps(al), sc_lo, fl);
                        fh = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ah), sc_hi, fh);
                        sp = sp.add(16);
                    }
                    let xs = _mm256_set1_ps(*x_scales.add(row));
                    let xm = _mm256_set1_ps(*x_mins.add(row));
                    let op = out_f32.add(row * out_stride + col);
                    store_dequant_8::<ACCUMULATE_RESIDUAL>(fl, xs, xm, wc_lo, bp_lo, op, v_lo);
                    if v_hi > 0 {
                        store_dequant_8::<ACCUMULATE_RESIDUAL>(fh, xs, xm, wc_hi, bp_hi, op.add(8), v_hi);
                    }
                    row += 1;
                }
            }
        }
    }
}

mod scalar_w4 {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub(crate) fn gemm_w4u7_impl<const ACCUMULATE_RESIDUAL: bool>(
        n: usize,
        w_q: &PackedW4Group32Matrix,
        ob_start: usize,
        ob_end: usize,
        out_stride: usize,
        x_u7: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
        neg_gsum_x8: &[i32],
        bias: Option<&[f32]>,
        out_f32: &mut [f32],
    ) {
        let d_out = w_q.d_out;
        let k_pad32 = w_q.k_pad32;
        let n_groups = w_q.n_groups;
        let nibs = w_q.nibbles.as_slice();
        let scs = w_q.group_scales_f16.as_slice();
        let wc = w_q.total_w_sum_scaled.as_slice();

        for ob in ob_start..ob_end {
            let col = ob * 16;
            let valid = (d_out - col).min(16);
            for r in 0..n {
                let xr = &x_u7[r * k_pad32..(r + 1) * k_pad32];
                let mut f_acc = [0.0f32; 16];
                for g in 0..n_groups {
                    let ob_g = ob * n_groups + g;
                    let base = ob_g * 256;
                    let sc_base = ob_g * 16;
                    let init = neg_gsum_x8[r * n_groups + g];
                    let mut g_acc = [init; 16];
                    for p in 0..4 {
                        let p_base = base + p * 64;
                        let k_a = g * 32 + p * 8;
                        let k_b = k_a + 4;
                        let xa0 = xr[k_a] as i32;
                        let xa1 = xr[k_a + 1] as i32;
                        let xa2 = xr[k_a + 2] as i32;
                        let xa3 = xr[k_a + 3] as i32;
                        let xb0 = xr[k_b] as i32;
                        let xb1 = xr[k_b + 1] as i32;
                        let xb2 = xr[k_b + 2] as i32;
                        let xb3 = xr[k_b + 3] as i32;
                        for (lane, acc_slot) in g_acc.iter_mut().enumerate().take(valid) {
                            let lb = p_base + lane * 4;
                            let b0 = nibs[lb];
                            let b1 = nibs[lb + 1];
                            let b2 = nibs[lb + 2];
                            let b3 = nibs[lb + 3];
                            *acc_slot += xa0 * ((b0 & 0x0F) as i32)
                                + xa1 * ((b1 & 0x0F) as i32)
                                + xa2 * ((b2 & 0x0F) as i32)
                                + xa3 * ((b3 & 0x0F) as i32)
                                + xb0 * ((b0 >> 4) as i32)
                                + xb1 * ((b1 >> 4) as i32)
                                + xb2 * ((b2 >> 4) as i32)
                                + xb3 * ((b3 >> 4) as i32);
                        }
                    }
                    for lane in 0..valid {
                        let s = f16_to_f32(scs[sc_base + lane]);
                        f_acc[lane] = (g_acc[lane] as f32).mul_add(s, f_acc[lane]);
                    }
                }
                let xs = x_scales[r];
                let xm = x_mins[r];
                let row_out = &mut out_f32[r * out_stride + col..r * out_stride + col + valid];
                for lane in 0..valid {
                    let o = col + lane;
                    let mut y = f_acc[lane].mul_add(xs, xm * wc[o]);
                    if let Some(b) = bias {
                        y += b[o];
                    }
                    if ACCUMULATE_RESIDUAL {
                        row_out[lane] += y;
                    } else {
                        row_out[lane] = y;
                    }
                }
            }
        }
    }
}

/// Dispatches native `W4Group32 / u7` GEMM over output column blocks `ob_start..ob_end` with
/// zero heap allocations (tiles rows automatically if `n * n_groups > GSUM_STACK_CAP`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_w4u7_dispatch<const ACCUMULATE_RESIDUAL: bool>(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedW4Group32Matrix,
    ob_start: usize,
    ob_end: usize,
    out_stride: usize,
    x_u7: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let x_needed = n.checked_mul(w_q.k_pad32).expect("gemm_w4u7: n * k_pad32 overflow");
    assert!(
        ob_start <= ob_end && ob_end <= w_q.o_pad16 / 16,
        "gemm_w4u7: invalid ob range"
    );
    assert!(
        x_u7.len() >= x_needed && x_scales.len() >= n && x_mins.len() >= n,
        "gemm_w4u7: input buffer too short"
    );
    if n == 0 || ob_start >= ob_end {
        return;
    }
    let last_col_end = (ob_end * 16).min(w_q.d_out);
    let out_needed = (n - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(last_col_end))
        .expect("gemm_w4u7: out stride overflow");
    assert!(out.len() >= out_needed, "gemm_w4u7: output buffer too short");
    if let Some(b) = bias {
        assert!(b.len() >= w_q.d_out, "gemm_w4u7: bias buffer too short");
    }

    let n_groups = w_q.n_groups;
    let k_pad32 = w_q.k_pad32;
    let mut neg_gsum_uninit = [core::mem::MaybeUninit::<i32>::uninit(); GSUM_STACK_CAP];
    let neg_gsum_ptr = neg_gsum_uninit.as_mut_ptr().cast::<i32>();

    // Fast path: fits in single uninitialized stack buffer (zero memset, zero __chkstk, zero div).
    let max_chunk_rows = if n * n_groups <= GSUM_STACK_CAP {
        n
    } else {
        (GSUM_STACK_CAP / n_groups.max(1)).max(1)
    };

    let mut r0 = 0usize;
    while r0 < n {
        let rc = (n - r0).min(max_chunk_rows);
        let x_chunk = &x_u7[r0 * k_pad32..(r0 + rc) * k_pad32];
        let xs_chunk = &x_scales[r0..r0 + rc];
        let xm_chunk = &x_mins[r0..r0 + rc];
        let out_chunk = &mut out[r0 * out_stride..];

        #[cfg(target_arch = "x86_64")]
        match backend {
            VnniBackend::Avx512Vnni => unsafe {
                compute_neg_x_gsum_x8_avx2(
                    rc,
                    n_groups,
                    k_pad32,
                    x_chunk.as_ptr(),
                    neg_gsum_ptr,
                );
                avx512_w4::gemm_w4u7_impl::<ACCUMULATE_RESIDUAL>(
                    rc,
                    w_q,
                    ob_start,
                    ob_end,
                    out_stride,
                    x_chunk.as_ptr(),
                    xs_chunk.as_ptr(),
                    xm_chunk.as_ptr(),
                    neg_gsum_ptr,
                    bias,
                    out_chunk.as_mut_ptr(),
                );
            },
            VnniBackend::AvxVnni => unsafe {
                compute_neg_x_gsum_x8_avx2(
                    rc,
                    n_groups,
                    k_pad32,
                    x_chunk.as_ptr(),
                    neg_gsum_ptr,
                );
                if std::arch::is_x86_feature_detected!("f16c") {
                    avx_vnni_w4::gemm_w4u7_impl::<ACCUMULATE_RESIDUAL>(
                        rc,
                        w_q,
                        ob_start,
                        ob_end,
                        out_stride,
                        x_chunk.as_ptr(),
                        xs_chunk.as_ptr(),
                        xm_chunk.as_ptr(),
                        neg_gsum_ptr,
                        bias,
                        out_chunk.as_mut_ptr(),
                    );
                } else {
                    avx2_w4::gemm_w4u7_no_f16c::<ACCUMULATE_RESIDUAL>(
                        rc,
                        w_q,
                        ob_start,
                        ob_end,
                        out_stride,
                        x_chunk.as_ptr(),
                        xs_chunk.as_ptr(),
                        xm_chunk.as_ptr(),
                        neg_gsum_ptr,
                        bias,
                        out_chunk.as_mut_ptr(),
                    );
                }
            },
            VnniBackend::Avx2 => unsafe {
                compute_neg_x_gsum_x8_avx2(
                    rc,
                    n_groups,
                    k_pad32,
                    x_chunk.as_ptr(),
                    neg_gsum_ptr,
                );
                if std::arch::is_x86_feature_detected!("f16c") {
                    avx2_w4::gemm_w4u7_f16c::<ACCUMULATE_RESIDUAL>(
                        rc,
                        w_q,
                        ob_start,
                        ob_end,
                        out_stride,
                        x_chunk.as_ptr(),
                        xs_chunk.as_ptr(),
                        xm_chunk.as_ptr(),
                        neg_gsum_ptr,
                        bias,
                        out_chunk.as_mut_ptr(),
                    );
                } else {
                    avx2_w4::gemm_w4u7_no_f16c::<ACCUMULATE_RESIDUAL>(
                        rc,
                        w_q,
                        ob_start,
                        ob_end,
                        out_stride,
                        x_chunk.as_ptr(),
                        xs_chunk.as_ptr(),
                        xm_chunk.as_ptr(),
                        neg_gsum_ptr,
                        bias,
                        out_chunk.as_mut_ptr(),
                    );
                }
            },
            VnniBackend::Scalar => {
                // SAFETY: compute_neg_x_gsum_x8_scalar initializes all rc * n_groups entries
                // via raw pointer writes before creating the shared slice.
                let neg_slice = unsafe {
                    compute_neg_x_gsum_x8_scalar(rc, n_groups, k_pad32, x_chunk, neg_gsum_ptr);
                    core::slice::from_raw_parts(neg_gsum_ptr, rc * n_groups)
                };
                scalar_w4::gemm_w4u7_impl::<ACCUMULATE_RESIDUAL>(
                    rc,
                    w_q,
                    ob_start,
                    ob_end,
                    out_stride,
                    x_chunk,
                    xs_chunk,
                    xm_chunk,
                    neg_slice,
                    bias,
                    out_chunk,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = backend;
            let neg_slice = unsafe {
                compute_neg_x_gsum_x8_scalar(rc, n_groups, k_pad32, x_chunk, neg_gsum_ptr);
                core::slice::from_raw_parts(neg_gsum_ptr, rc * n_groups)
            };
            scalar_w4::gemm_w4u7_impl::<ACCUMULATE_RESIDUAL>(
                rc,
                w_q,
                ob_start,
                ob_end,
                out_stride,
                x_chunk,
                xs_chunk,
                xm_chunk,
                neg_slice,
                bias,
                out_chunk,
            );
        }

        r0 += rc;
    }
}

/// Dispatches native `W4Group32 / u7` GEMM over output column blocks `ob_start..ob_end` using
/// caller-precomputed per-32-group `neg_gsum_x8` (fused during `u7` quantization — zero stack
/// buffer, zero extra `vpsadbw` pass over `x_u7`, zero chunking loop).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_w4u7_precomputed_dispatch<const ACCUMULATE_RESIDUAL: bool>(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedW4Group32Matrix,
    ob_start: usize,
    ob_end: usize,
    out_stride: usize,
    x_u7: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    neg_gsum_x8: &[i32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let x_needed = n
        .checked_mul(w_q.k_pad32)
        .expect("gemm_w4u7_precomputed: n * k_pad32 overflow");
    let gsum_needed = n
        .checked_mul(w_q.n_groups)
        .expect("gemm_w4u7_precomputed: n * n_groups overflow");
    assert!(
        ob_start <= ob_end && ob_end <= w_q.o_pad16 / 16,
        "gemm_w4u7_precomputed: invalid ob range"
    );
    assert!(
        x_u7.len() >= x_needed
            && x_scales.len() >= n
            && x_mins.len() >= n
            && neg_gsum_x8.len() >= gsum_needed,
        "gemm_w4u7_precomputed: input buffer too short"
    );
    if n == 0 || ob_start >= ob_end {
        return;
    }
    let last_col_end = (ob_end * 16).min(w_q.d_out);
    let out_needed = (n - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(last_col_end))
        .expect("gemm_w4u7_precomputed: out stride overflow");
    assert!(
        out.len() >= out_needed,
        "gemm_w4u7_precomputed: output buffer too short"
    );
    if let Some(b) = bias {
        assert!(b.len() >= w_q.d_out, "gemm_w4u7_precomputed: bias buffer too short");
    }

    #[cfg(target_arch = "x86_64")]
    match backend {
        VnniBackend::Avx512Vnni => unsafe {
            avx512_w4::gemm_w4u7_impl::<ACCUMULATE_RESIDUAL>(
                n,
                w_q,
                ob_start,
                ob_end,
                out_stride,
                x_u7.as_ptr(),
                x_scales.as_ptr(),
                x_mins.as_ptr(),
                neg_gsum_x8.as_ptr(),
                bias,
                out.as_mut_ptr(),
            );
        },
        VnniBackend::AvxVnni => unsafe {
            if std::arch::is_x86_feature_detected!("f16c") {
                avx_vnni_w4::gemm_w4u7_impl::<ACCUMULATE_RESIDUAL>(
                    n,
                    w_q,
                    ob_start,
                    ob_end,
                    out_stride,
                    x_u7.as_ptr(),
                    x_scales.as_ptr(),
                    x_mins.as_ptr(),
                    neg_gsum_x8.as_ptr(),
                    bias,
                    out.as_mut_ptr(),
                );
            } else {
                avx2_w4::gemm_w4u7_no_f16c::<ACCUMULATE_RESIDUAL>(
                    n,
                    w_q,
                    ob_start,
                    ob_end,
                    out_stride,
                    x_u7.as_ptr(),
                    x_scales.as_ptr(),
                    x_mins.as_ptr(),
                    neg_gsum_x8.as_ptr(),
                    bias,
                    out.as_mut_ptr(),
                );
            }
        },
        VnniBackend::Avx2 => unsafe {
            if std::arch::is_x86_feature_detected!("f16c") {
                avx2_w4::gemm_w4u7_f16c::<ACCUMULATE_RESIDUAL>(
                    n,
                    w_q,
                    ob_start,
                    ob_end,
                    out_stride,
                    x_u7.as_ptr(),
                    x_scales.as_ptr(),
                    x_mins.as_ptr(),
                    neg_gsum_x8.as_ptr(),
                    bias,
                    out.as_mut_ptr(),
                );
            } else {
                avx2_w4::gemm_w4u7_no_f16c::<ACCUMULATE_RESIDUAL>(
                    n,
                    w_q,
                    ob_start,
                    ob_end,
                    out_stride,
                    x_u7.as_ptr(),
                    x_scales.as_ptr(),
                    x_mins.as_ptr(),
                    neg_gsum_x8.as_ptr(),
                    bias,
                    out.as_mut_ptr(),
                );
            }
        },
        VnniBackend::Scalar => {
            scalar_w4::gemm_w4u7_impl::<ACCUMULATE_RESIDUAL>(
                n,
                w_q,
                ob_start,
                ob_end,
                out_stride,
                x_u7,
                x_scales,
                x_mins,
                neg_gsum_x8,
                bias,
                out,
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = backend;
        scalar_w4::gemm_w4u7_impl::<ACCUMULATE_RESIDUAL>(
            n,
            w_q,
            ob_start,
            ob_end,
            out_stride,
            x_u7,
            x_scales,
            x_mins,
            neg_gsum_x8,
            bias,
            out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_w4u7_gsum(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedW4Group32Matrix,
    x_u7: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    neg_gsum_x8: &[i32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_w4u7_precomputed_dispatch::<false>(
        backend,
        n,
        w_q,
        0,
        w_q.o_pad16 / 16,
        w_q.d_out,
        x_u7,
        x_scales,
        x_mins,
        neg_gsum_x8,
        bias,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_w4u7_ob_range_gsum(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedW4Group32Matrix,
    ob_start: usize,
    ob_end: usize,
    out_stride: usize,
    x_u7: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    neg_gsum_x8: &[i32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_w4u7_precomputed_dispatch::<false>(
        backend,
        n,
        w_q,
        ob_start,
        ob_end,
        out_stride,
        x_u7,
        x_scales,
        x_mins,
        neg_gsum_x8,
        bias,
        out,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_w4u7_add_residual_gsum(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedW4Group32Matrix,
    x_u7: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    neg_gsum_x8: &[i32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_w4u7_precomputed_dispatch::<true>(
        backend,
        n,
        w_q,
        0,
        w_q.o_pad16 / 16,
        w_q.d_out,
        x_u7,
        x_scales,
        x_mins,
        neg_gsum_x8,
        bias,
        out,
    );
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_w4u7(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedW4Group32Matrix,
    x_u7: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_w4u7_dispatch::<false>(
        backend,
        n,
        w_q,
        0,
        w_q.o_pad16 / 16,
        w_q.d_out,
        x_u7,
        x_scales,
        x_mins,
        bias,
        out,
    );
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_w4u7_add_residual(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedW4Group32Matrix,
    x_u7: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_w4u7_dispatch::<true>(
        backend,
        n,
        w_q,
        0,
        w_q.o_pad16 / 16,
        w_q.d_out,
        x_u7,
        x_scales,
        x_mins,
        bias,
        out,
    );
}

#[derive(Debug, Clone)]
struct W4LayerV4 {
    norm1: AlignedBuf,
    qkv: PackedW4Group32Matrix,
    o_proj: PackedW4Group32Matrix,
    norm2: AlignedBuf,
    gate_up: PackedW4Group32Matrix,
    down: PackedW4Group32Matrix,
    smolgen: Option<PackedSmolgen>,
}

/// Default per-chunk token cap for batched native `W4Group32 / u7` inference.
pub const DEFAULT_W4_BATCH_CHUNK_TOKENS: usize = 128;

/// Pre-allocated zero-allocation scratch buffers for single-state `CpuV4W4Net` inference.
#[derive(Debug, Clone)]
pub struct CpuV4W4Scratch {
    pub v4: CpuV4Scratch,
    max_k_pad32: usize,
    pub(crate) act_u7: Vec<u8>,
    pub(crate) act_scales: Vec<f32>,
    pub(crate) act_mins: Vec<f32>,
    pub(crate) act_neg_gsum: Vec<i32>,
}

impl CpuV4W4Scratch {
    /// Pre-allocates all FP32 + `k_pad32`-aligned `u7` scratch buffers so repeated forward passes
    /// with `n_entities <= max_entities` and `n_actions <= max_actions` perform **0 heap allocs**.
    pub fn for_config(
        cfg: &V4Config,
        max_entities: usize,
        max_actions: usize,
        trunk_cache_slots: usize,
    ) -> Self {
        let max_e = max_entities.max(1);
        let max_a = max_actions.max(1);
        let max_rows = max_e.max(max_a);
        let max_k = cfg
            .d_model
            .max(cfg.d_ff)
            .max(cfg.entity_dim)
            .max(cfg.action_dim)
            .max(cfg.goal_dim)
            .max(cfg.d_pol);
        let max_k_pad32 = max_k.div_ceil(32) * 32;
        Self {
            v4: CpuV4Scratch::for_config(cfg, max_e, max_a, trunk_cache_slots),
            max_k_pad32,
            act_u7: vec![0u8; max_rows * max_k_pad32],
            act_scales: vec![0.0f32; max_rows],
            act_mins: vec![0.0f32; max_rows],
            act_neg_gsum: vec![0i32; max_rows * (max_k_pad32 / 32)],
        }
    }

    #[inline]
    pub fn clear_cache(&mut self) {
        self.v4.clear_cache();
    }

    #[inline]
    pub fn hl_logits(&self) -> &[f32] {
        self.v4.hl_logits()
    }

    #[inline]
    pub fn active_tokens(&self) -> &[f32] {
        self.v4.active_tokens()
    }

    #[inline]
    pub fn active_kv_cached(&self) -> bool {
        self.v4.active_kv_cached()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn insert_keyed_trunk_slot(
        &mut self,
        model_gen: usize,
        state_hash: u64,
        goal_hash: u64,
        n_entities: usize,
        h_normed: &[f32],
        entity_mask: &[f32],
    ) -> usize {
        self.ensure_w4_capacity(n_entities, self.v4.d_model.div_ceil(32) * 32);
        self.v4.insert_keyed_trunk_slot(
            model_gen,
            state_hash,
            goal_hash,
            n_entities,
            h_normed,
            entity_mask,
        )
    }

    #[inline]
    pub(crate) fn ensure_w4_capacity(&mut self, n_rows: usize, k_pad32: usize) {
        let eff_k = k_pad32.max(self.max_k_pad32);
        let needed = n_rows * eff_k;
        let needed_g = n_rows * (eff_k / 32);
        if self.act_u7.len() >= needed
            && self.act_scales.len() >= n_rows
            && self.act_neg_gsum.len() >= needed_g
        {
            return;
        }
        self.grow_w4_capacity(n_rows, needed, needed_g);
    }

    #[cold]
    #[inline(never)]
    fn grow_w4_capacity(&mut self, n_rows: usize, needed: usize, needed_g: usize) {
        if self.act_u7.len() < needed {
            self.act_u7.resize(needed, 0);
        }
        if self.act_scales.len() < n_rows {
            self.act_scales.resize(n_rows, 0.0);
            self.act_mins.resize(n_rows, 0.0);
        }
        if self.act_neg_gsum.len() < needed_g {
            self.act_neg_gsum.resize(needed_g, 0);
        }
    }
}

/// Pre-allocated zero-allocation scratch buffers for multi-state batched `CpuV4W4Net` inference.
#[derive(Debug, Clone)]
pub struct CpuV4W4BatchScratch {
    d_model: usize,
    d_ff: usize,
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

    goals_batch: Vec<f32>,
    film_batch: Vec<f32>,
    h: Vec<f32>,
    norm_row: Vec<f32>,
    qkv: Vec<f32>,
    buf_d: Vec<f32>,
    gate_up: Vec<f32>,
    swiglu_row: Vec<f32>,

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

impl CpuV4W4BatchScratch {
    /// Pre-allocates contiguous FP32 + `k_pad32`-aligned `u7` buffers for
    /// `(max_batch, max_entities_per_state)` so repeated `forward_trunk_batch` and `eval_batch`
    /// calls perform **0 heap allocations**.
    pub fn for_net(net: &CpuV4W4Net, max_batch: usize, max_entities_per_state: usize) -> Self {
        let cfg = net.config();
        let max_b = max_batch.max(1);
        let max_e = max_entities_per_state.max(1);
        let max_total = max_b * max_e;
        let max_chunk_tokens = DEFAULT_W4_BATCH_CHUNK_TOKENS;
        let chunk_tok_cap = max_total.min(max_chunk_tokens).max(max_e);
        let max_e_pad16 = max_e.div_ceil(16) * 16;

        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let goal_dim = cfg.goal_dim;
        let film_dim = if goal_dim > 0 { cfg.film_out_dim() } else { 0 };
        let val_out_pad = net.val_out_pad;
        let max_hd = cfg.head_dim().max(cfg.pol_head_dim());
        let max_k = d.max(d_ff).max(cfg.entity_dim).max(goal_dim);
        let max_k_pad32 = max_k.div_ceil(32) * 32;
        let u7_rows = chunk_tok_cap.max(max_b);

        Self {
            d_model: d,
            d_ff,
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
            goals_batch: vec![0.0; max_b * goal_dim],
            film_batch: vec![0.0; max_b * film_dim],
            h: vec![0.0; max_total * d],
            norm_row: vec![0.0; d],
            qkv: vec![0.0; chunk_tok_cap * 3 * d],
            buf_d: vec![0.0; chunk_tok_cap * d],
            gate_up: vec![0.0; chunk_tok_cap * 2 * d_ff],
            swiglu_row: vec![0.0; d_ff],
            attn_kt: vec![0.0; max_hd * max_e_pad16],
            attn_vh: vec![0.0; max_e * max_hd],
            attn_mask_bias: vec![-1e9; max_e_pad16],
            attn_probs: vec![0.0; 4 * max_e_pad16],
            smolgen_g1: vec![1.0; cfg.n_heads],
            smolgen_g2: vec![0.0; cfg.n_heads],
            val_h0_batch: vec![0.0; max_b * d],
            val_h_batch: vec![0.0; max_b * d],
            val_out_batch: vec![0.0; max_b * val_out_pad],
            act_u7: vec![0u8; u7_rows * max_k_pad32],
            act_scales: vec![0.0; u7_rows],
            act_mins: vec![0.0; u7_rows],
            act_neg_gsum: vec![0i32; u7_rows * (max_k_pad32 / 32)],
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
        let u7_rows = chunk_m.max(chunk_b);
        let max_n_pad16 = max_n.div_ceil(16) * 16;
        if self.chunk_offsets.len() > chunk_b
            && (self.goal_dim == 0 || self.goals_batch.len() >= chunk_b * self.goal_dim)
            && (self.film_dim == 0 || self.film_batch.len() >= chunk_b * self.film_dim)
            && self.qkv.len() >= chunk_m * 3 * d
            && self.val_h0_batch.len() >= chunk_b * d
            && self.act_u7.len() >= u7_rows * self.max_k_pad32
            && self.act_scales.len() >= u7_rows
            && self.act_neg_gsum.len() >= u7_rows * (self.max_k_pad32 / 32)
            && self.attn_mask_bias.len() >= max_n_pad16
            && self.attn_probs.len() >= 4 * max_n_pad16
            && self.attn_kt.len() >= self.max_hd * max_n_pad16
            && self.attn_vh.len() >= max_n * self.max_hd
        {
            return;
        }
        self.grow_chunk_capacity(chunk_b, chunk_m, max_n);
    }

    #[cold]
    #[inline(never)]
    fn grow_chunk_capacity(&mut self, chunk_b: usize, chunk_m: usize, max_n: usize) {
        let d = self.d_model;
        let d_ff = self.d_ff;
        if self.chunk_offsets.len() < chunk_b + 1 {
            self.chunk_offsets.resize(chunk_b + 1, 0);
        }
        if self.goal_dim > 0 && self.goals_batch.len() < chunk_b * self.goal_dim {
            self.goals_batch.resize(chunk_b * self.goal_dim, 0.0);
        }
        if self.film_dim > 0 && self.film_batch.len() < chunk_b * self.film_dim {
            self.film_batch.resize(chunk_b * self.film_dim, 0.0);
        }
        if self.qkv.len() < chunk_m * 3 * d {
            self.qkv.resize(chunk_m * 3 * d, 0.0);
            self.buf_d.resize(chunk_m * d, 0.0);
            self.gate_up.resize(chunk_m * 2 * d_ff, 0.0);
        }
        if self.val_h0_batch.len() < chunk_b * d {
            self.val_h0_batch.resize(chunk_b * d, 0.0);
            self.val_h_batch.resize(chunk_b * d, 0.0);
            self.val_out_batch.resize(chunk_b * self.val_out_pad, 0.0);
        }
        let u7_rows = chunk_m.max(chunk_b);
        let needed_u7 = u7_rows * self.max_k_pad32;
        if self.act_u7.len() < needed_u7 {
            self.act_u7.resize(needed_u7, 0);
        }
        if self.act_scales.len() < u7_rows {
            self.act_scales.resize(u7_rows, 0.0);
            self.act_mins.resize(u7_rows, 0.0);
        }
        let needed_g = u7_rows * (self.max_k_pad32 / 32);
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
    }
}

/// Native `W4Group32 / u7` SIMD inference engine for PPNN v4/v5.
///
/// Holds ONE single resident 4-bit weight representation (no FP32 or W8 copy):
/// all heavy linear projections live as 64-byte-aligned `PackedW4Group32Matrix` panels with exact
/// per-32-group `f16` scales, while norms, biases, small output heads (`val_fc2`, `pol_fc2`),
/// optional `smolgen_proj`, and `pair_table` stay in FP32.
#[derive(Debug)]
pub struct CpuV4W4Net {
    config: V4Config,
    pair_table: Vec<f32>,
    pair_table_dyn: Option<Vec<f32>>,
    baked_pair_lut: Vec<f32>,

    enc_proj: PackedW4Group32Matrix,
    film_proj: Option<PackedW4Linear>,
    layers: Vec<W4LayerV4>,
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

impl Clone for CpuV4W4Net {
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

fn bake_pair_luts(cfg: &V4Config, pair_table: &[f32], pair_table_dyn: Option<&[f32]>) -> Vec<f32> {
    let mut lut = PairBiasSpec::bake_lut(pair_table, cfg.n_layers, cfg.n_heads, cfg.pair_buckets);
    if let Some(ptd) = pair_table_dyn {
        let lut2 = PairBiasSpec::bake_lut(ptd, cfg.n_layers, cfg.n_heads, cfg.pair_buckets);
        lut.extend_from_slice(&lut2);
    }
    lut
}

impl CpuV4W4Net {
    /// Fallibly quantizes an FP32 `CpuV4Net` directly into native `W4Group32` panels, returning
    /// `Err` if any weight is non-finite or overflows the FP16 per-32-group scale.
    pub fn try_from_v4_net(base: &CpuV4Net) -> Result<Self, String> {
        let cfg = *base.config();
        let tier = base.tier();
        Self::from_weights(cfg, base.weights()).map(|net| net.with_fp32_tier(tier))
    }

    /// Quantizes an FP32 `CpuV4Net` directly into native `W4Group32` panels (bit-exact with
    /// saving `.cbin` v5 `W4Group32` and loading via `load_cbin_v5_w4_native`).
    pub fn from_v4_net(base: &CpuV4Net) -> Self {
        Self::try_from_v4_net(base).expect("valid CpuV4Net weights")
    }

    /// Builds `CpuV4W4Net` directly from canonical flat FP32 weights.
    pub fn from_weights(config: V4Config, weights: impl AsRef<[f32]>) -> Result<Self, String> {
        let flat = weights.as_ref();
        config.validate()?;
        let layout = V4WeightLayout::compute(config);
        if flat.len() != layout.total_params {
            return Err(format!(
                "v4 weight length {} != expected {}",
                flat.len(),
                layout.total_params
            ));
        }
        if let Some(idx) = flat.iter().position(|v| !v.is_finite()) {
            return Err(format!("v4 weight at index {idx} is non-finite (NaN or Inf)"));
        }

        let pair_table =
            flat[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len].to_vec();
        let pair_table_dyn = layout
            .pair_table_dyn
            .map(|sl| flat[sl.off..sl.off + sl.len].to_vec());
        let baked_pair_lut = bake_pair_luts(&config, &pair_table, pair_table_dyn.as_deref());

        let q_mat = |sl: crate::v4_config::MatrixSlice| -> Result<PackedW4Group32Matrix, String> {
            PackedW4Group32Matrix::try_from_f32(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                sl.d_in,
                sl.d_out,
            )
            .map_err(String::from)
        };
        let q_lin = |sl: crate::config::LinearSlice| -> Result<PackedW4Linear, String> {
            PackedW4Linear::try_from_f32(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                &flat[sl.b_off..sl.b_off + sl.d_out],
                sl.d_in,
                sl.d_out,
            )
            .map_err(String::from)
        };
        let pack_vec = |sl: crate::v4_config::VecSlice| {
            AlignedBuf::from_slice_padded(&flat[sl.off..sl.off + sl.len])
        };

        let layers = layout
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| -> Result<W4LayerV4, String> {
                Ok(W4LayerV4 {
                    norm1: pack_vec(l.norm1),
                    qkv: q_mat(l.qkv)?,
                    o_proj: q_mat(l.o_proj)?,
                    norm2: pack_vec(l.norm2),
                    gate_up: q_mat(l.gate_up)?,
                    down: q_mat(l.down)?,
                    smolgen: layout
                        .smolgen_projs
                        .get(i)
                        .map(|&sl| PackedSmolgen::from_flat(sl, flat)),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let val_out = config.val_out_dim();
        let val_out_pad = val_out.div_ceil(16) * 16;
        let mut val_fc2_w_pad = AlignedBuf::zeros(simd::pack_o64_len(config.d_model, val_out_pad));
        let mut val_fc2_b_pad = AlignedBuf::zeros(val_out_pad);
        PackedV4Weights::pack_val_fc2(
            &config,
            layout.val_fc2,
            flat,
            val_out_pad,
            &mut val_fc2_w_pad,
            &mut val_fc2_b_pad,
        );

        let mut pol_fc2_w0 = AlignedBuf::zeros(config.d_pol);
        let mut pol_fc2_w1 = AlignedBuf::zeros(config.d_pol);
        let pol_fc2_b = PackedV4Weights::pack_pol_fc2(
            &config,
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
                &flat[layout.pol_k.w_off..layout.pol_k.w_off + config.d_model * config.d_pol],
                &flat[layout.pol_v.w_off..layout.pol_v.w_off + config.d_model * config.d_pol],
                &flat[layout.actor_proj.w_off
                    ..layout.actor_proj.w_off + config.d_model * config.d_pol],
                &flat[layout.target_proj.w_off
                    ..layout.target_proj.w_off + config.d_model * config.d_pol],
                config.d_model,
                config.d_pol,
            )
            .map_err(String::from)?,
            pol_o: q_lin(layout.pol_o)?,
            pol_fc1: q_lin(layout.pol_fc1)?,
            pol_fc2_w0,
            pol_fc2_w1,
            pol_fc2_b,
            backend: active_vnni_backend(),
            fp32_tier: simd::active_tier(),
            model_gen: next_model_gen(),
        })
    }

    /// Loads an uncompressed `.cbin` v4/v5 FP32 checkpoint directly into native `CpuV4W4Net`.
    pub fn load_cbin_v4(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        let (cfg, weights, _lut) = load_cbin_v4(path, expected_schema_hash)?;
        Self::from_weights(cfg, &weights)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Loads a `.cbin` v5 `W4Group32` checkpoint natively into `CpuV4W4Net` without W8 expansion.
    pub fn load_cbin_v5_w4_native(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        load_cbin_v5_w4_native(path, expected_schema_hash)
    }

    #[inline]
    pub const fn config(&self) -> &V4Config {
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
            self.model_gen = next_model_gen();
        }
        self
    }

    /// Total resident weight + LUT buffer bytes held in RAM (apples-to-apples with
    /// `CpuV4VnniNet::resident_bytes()`).
    pub fn resident_weight_bytes(&self) -> usize {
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
            total += l.qkv.resident_bytes()
                + l.o_proj.resident_bytes()
                + l.gate_up.resident_bytes()
                + l.down.resident_bytes();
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

    /// Alias for `resident_weight_bytes()` matching `CpuV4VnniNet::resident_bytes()`.
    #[inline]
    pub fn resident_bytes(&self) -> usize {
        self.resident_weight_bytes()
    }

    /// Resident bytes of ONLY the quantized `PackedW4Group32Matrix` buffers (nibbles + f16 scales + zp sum).
    pub fn quantized_matrix_bytes(&self) -> usize {
        let mut total = self.enc_proj.resident_bytes();
        if let Some(ref fp) = self.film_proj {
            total += fp.w.resident_bytes();
        }
        for l in &self.layers {
            total += l.qkv.resident_bytes()
                + l.o_proj.resident_bytes()
                + l.gate_up.resident_bytes()
                + l.down.resident_bytes();
        }
        total += self.val_fc1.w.resident_bytes()
            + self.act_proj.w.resident_bytes()
            + self.pol_kvat.resident_bytes()
            + self.pol_o.w.resident_bytes()
            + self.pol_fc1.w.resident_bytes();
        total
    }

    /// Monotonic generation ID uniquely identifying this model instance and weight version.
    #[inline]
    pub const fn model_gen(&self) -> usize {
        self.model_gen
    }

    /// Seeds a keyed `TrunkCache` slot in `scratch` from precomputed final normalized trunk tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_keyed_trunk_slot(
        &self,
        scratch: &mut CpuV4W4Scratch,
        state_hash: u64,
        goal_hash: u64,
        n_entities: usize,
        h_normed: &[f32],
        entity_mask: &[f32],
    ) -> usize {
        scratch.insert_keyed_trunk_slot(
            self.model_gen,
            state_hash,
            goal_hash,
            n_entities,
            h_normed,
            entity_mask,
        )
    }

    /// Evaluates the native `W4Group32 / u7` Transformer trunk into the ring-buffered `TrunkCache`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_cached(
        &self,
        state_hash: u64,
        goal_hash: u64,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4W4Scratch,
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

    /// Evaluates the native `W4Group32 / u7` Transformer trunk directly into slot 0.
    pub fn forward_trunk(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4W4Scratch,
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
        scratch: &mut CpuV4W4Scratch,
    ) {
        let cfg = &self.config;
        let n = entity_mask.len();
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let backend = self.backend;

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * cfg.entity_dim);
        assert_eq!(pair_codes.len(), n * n);

        let max_k = d.max(d_ff).max(cfg.entity_dim).max(cfg.goal_dim);
        scratch.ensure_w4_capacity(n, max_k.div_ceil(32) * 32);
        let v4 = &mut scratch.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[slot_idx].ensure_entities(n, d, cfg.d_pol);
        let act_u7 = &mut scratch.act_u7;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;
        let act_neg_gsum = &mut scratch.act_neg_gsum;

        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(goal.len(), cfg.goal_dim);
            let film_dim = cfg.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            quantize_activations_u7_gsum(
                backend,
                1,
                cfg.goal_dim,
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
            cfg.entity_dim,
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

        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            v4.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        v4.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        self.run_blocks_inplace(slot_idx, n, has_film, pair_codes, scratch);

        let v4 = &mut scratch.v4;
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

    /// Executes the native `W4Group32 / u7` transformer block stack + exact FP32 final RMSNorm
    /// in-place on `scratch.v4.slots[slot_idx].h[..n * d]`.
    fn run_blocks_inplace(
        &self,
        slot_idx: usize,
        n: usize,
        has_film: bool,
        pair_codes: &[u32],
        scratch: &mut CpuV4W4Scratch,
    ) {
        let cfg = &self.config;
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();
        let lut_entries = cfg.pair_lut_entries();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let baked_lut = self.baked_pair_lut.as_slice();
        let qkv_stride = 3 * d;
        let lut1_total = cfg.baked_pair_lut_single_len();
        let n_pad16 = n.div_ceil(16) * 16;

        let v4 = &mut scratch.v4;
        let act_u7 = &mut scratch.act_u7;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;
        let act_neg_gsum = &mut scratch.act_neg_gsum;
        let h_buf = &mut v4.slots[slot_idx].h[..n * d];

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
            let d_pad32 = layer.qkv.k_pad32;
            let d_groups = layer.qkv.n_groups;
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

            let n2_g = layer.norm2.as_slice();
            let row_buf = &mut v4.normed[..d];
            if has_film {
                let fg = &v4.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &v4.film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_u7_gsum(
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
                    n2_g,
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
                &layer.gate_up,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                &mut v4.gate_up[..n * 2 * d_ff],
            );
            let d_ff_pad32 = layer.down.k_pad32;
            let d_ff_groups = layer.down.n_groups;
            let swiglu_row = &mut v4.swiglu[..d_ff];
            swiglu_batch_u7_gsum(
                tier,
                backend,
                n,
                d_ff,
                d_ff_pad32,
                &v4.gate_up[..n * 2 * d_ff],
                swiglu_row,
                &mut act_u7[..n * d_ff_pad32],
                &mut act_scales[..n],
                &mut act_mins[..n],
                &mut act_neg_gsum[..n * d_ff_groups],
            );
            gemm_w4u7_add_residual_gsum(
                backend,
                n,
                &layer.down,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                h_buf,
            );
        }

        let fn_g = self.final_norm.as_slice();
        simd::rms_norm_batch_inplace(tier, n, d, h_buf, fn_g, RMS_NORM_EPS);
    }

    /// Zero-allocation parameter-free recursive trunk refinement (`TRM`-style weight-tied unroll)
    /// for `CpuV4W4Net` (`W4Group32 / u7`), mirroring `CpuV4Net::forward_adaptive_into`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_adaptive_into(
        &self,
        state: V4StateRef<'_>,
        actions: &[f32],
        actors: &[i16],
        targets: &[i16],
        cfg: V4Refinement,
        scratch: &mut CpuV4W4Scratch,
        z_init: &mut [f32],
        out_policy: &mut [f32],
        out_q: &mut [f32],
    ) -> V4AdaptiveOutput {
        if cfg.max_passes() == 1 {
            let n_act = actors.len();
            self.forward_trunk(
                state.entities_flat,
                state.entity_mask,
                state.pair_codes,
                state.goal,
                scratch,
            );
            let value = self.forward_value(scratch);
            self.forward_policy_q_into(actions, actors, targets, scratch, out_policy, out_q);
            let all_finite = adaptive_outputs_all_finite(
                &value,
                &out_policy[..n_act],
                &out_q[..n_act],
                scratch.hl_logits(),
            );
            scratch.v4.slots[0].kv_valid = false;
            scratch.v4.slots[0].kv_model_gen = 0;
            return V4AdaptiveOutput {
                value,
                passes: 1,
                all_finite,
            };
        }

        let mcfg = &self.config;
        let n = state.entity_mask.len();
        let d = mcfg.d_model;
        let d_ff = mcfg.d_ff;
        let n_act = actors.len();
        let backend = self.backend;

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(state.entities_flat.len(), n * mcfg.entity_dim);
        assert_eq!(state.pair_codes.len(), n * n);
        assert!(
            z_init.len() >= n * d,
            "forward_adaptive_into: z_init len {} < {}",
            z_init.len(),
            n * d
        );
        assert_eq!(targets.len(), n_act, "target_indices length mismatch");
        assert_eq!(
            actions.len(),
            n_act * mcfg.action_dim,
            "actions_flat length mismatch"
        );
        assert!(
            out_policy.len() >= n_act && out_q.len() >= n_act,
            "forward_adaptive_into output slice too short"
        );

        let max_k = d.max(d_ff).max(mcfg.entity_dim).max(mcfg.goal_dim);
        scratch.ensure_w4_capacity(n, max_k.div_ceil(32) * 32);
        let v4 = &mut scratch.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[0].ensure_entities(n, d, mcfg.d_pol);
        let act_u7 = &mut scratch.act_u7;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;
        let act_neg_gsum = &mut scratch.act_neg_gsum;

        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(state.goal.len(), mcfg.goal_dim);
            let film_dim = mcfg.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            quantize_activations_u7_gsum(
                backend,
                1,
                mcfg.goal_dim,
                state.goal,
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

        quantize_activations_u7_gsum(
            backend,
            n,
            mcfg.entity_dim,
            state.entities_flat,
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
            &mut v4.slots[0].h[..n * d],
        );
        z_init[..n * d].copy_from_slice(&v4.slots[0].h[..n * d]);

        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            v4.attn_mask_bias[j] = (1.0 - state.entity_mask[j]) * (-1e9f32);
        }
        v4.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        let max_passes = cfg.max_passes();
        for pass in 1..=max_passes {
            if pass > 1 {
                blend_half_inplace(&mut scratch.v4.slots[0].h[..n * d], &z_init[..n * d]);
            }
            self.run_blocks_inplace(0, n, has_film, state.pair_codes, scratch);

            let v4 = &mut scratch.v4;
            let slot = &mut v4.slots[0];
            slot.entity_mask[..n].copy_from_slice(state.entity_mask);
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

            let value = self.forward_value(scratch);
            self.forward_policy_q_into(actions, actors, targets, scratch, out_policy, out_q);
            let all_finite = adaptive_outputs_all_finite(
                &value,
                &out_policy[..n_act],
                &out_q[..n_act],
                scratch.hl_logits(),
            );

            if !all_finite || !cfg.should_continue(pass, &out_policy[..n_act], scratch.hl_logits()) {
                scratch.v4.slots[0].kv_valid = false;
                scratch.v4.slots[0].kv_model_gen = 0;
                return V4AdaptiveOutput {
                    value,
                    passes: pass,
                    all_finite,
                };
            }
        }
        unreachable!("max_passes >= 1 guarantees termination on pass == max_passes")
    }

    /// Value + Multi-Task head from GlobalSummary token `H[0]` (`val_fc1` in `W4Group32/u7`,
    /// `val_fc2` in FP32).
    pub fn forward_value(&self, scratch: &mut CpuV4W4Scratch) -> CpuV4Value {
        let d = self.config.d_model;
        let tier = self.fp32_tier;
        let backend = self.backend;
        scratch.ensure_w4_capacity(1, d.div_ceil(32) * 32);
        let v4 = &mut scratch.v4;
        assert!(
            v4.slot_keys[v4.active_slot].valid,
            "forward_trunk must run before forward_value"
        );
        let slot = &v4.slots[v4.active_slot];

        let h0 = &slot.h[..d];
        quantize_activations_u7_gsum(
            backend,
            1,
            d,
            h0,
            &mut scratch.act_u7,
            &mut scratch.act_scales,
            &mut scratch.act_mins,
            &mut scratch.act_neg_gsum,
        );
        let val_h = &mut v4.val_h[..d];
        gemm_w4u7_gsum(
            backend,
            1,
            &self.val_fc1.w,
            &scratch.act_u7,
            &scratch.act_scales,
            &scratch.act_mins,
            &scratch.act_neg_gsum,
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

        decode_v4_value(&self.config, out_raw)
    }

    /// Evaluates native `W4Group32 / u7` value + multi-task outputs for a single state with
    /// final-layer token-0 pruning (`O(N)` final attention, 1-row final FFN, **0 heap allocs**).
    pub fn eval_value_only(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4W4Scratch,
    ) -> CpuV4Value {
        let cfg = &self.config;
        let n = entity_mask.len();
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();
        let lut_entries = cfg.pair_lut_entries();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let baked_lut = self.baked_pair_lut.as_slice();

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * cfg.entity_dim);
        assert_eq!(pair_codes.len(), n * n);

        let max_k = d.max(d_ff).max(cfg.entity_dim).max(cfg.goal_dim);
        scratch.ensure_w4_capacity(n, max_k.div_ceil(32) * 32);
        let v4 = &mut scratch.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[0].ensure_entities(n, d, cfg.d_pol);
        v4.slot_keys[0].valid = false;
        v4.slot_keys[0].keyed = false;
        v4.slots[0].kv_valid = false;
        v4.slots[0].kv_model_gen = 0;
        let act_u7 = &mut scratch.act_u7;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;
        let act_neg_gsum = &mut scratch.act_neg_gsum;

        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(goal.len(), cfg.goal_dim);
            let film_dim = cfg.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            quantize_activations_u7_gsum(
                backend,
                1,
                cfg.goal_dim,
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
            cfg.entity_dim,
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
        let lut1_total = cfg.baked_pair_lut_single_len();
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
            let d_pad32 = layer.qkv.k_pad32;
            let d_groups = layer.qkv.n_groups;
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
                1usize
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
            let row_buf = &mut v4.normed[..d];
            if has_film {
                let fg = &v4.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &v4.film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_u7_gsum(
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
                    row_buf,
                    &mut act_u7[..m_out * d_pad32],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                    &mut act_neg_gsum[..m_out * d_groups],
                );
            } else {
                rms_norm_batch_u7_gsum(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad32,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..m_out * d_pad32],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                    &mut act_neg_gsum[..m_out * d_groups],
                );
            }

            gemm_w4u7_gsum(
                backend,
                m_out,
                &layer.gate_up,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                &mut v4.gate_up[..m_out * 2 * d_ff],
            );
            let d_ff_pad32 = layer.down.k_pad32;
            let d_ff_groups = layer.down.n_groups;
            let swiglu_row = &mut v4.swiglu[..d_ff];
            swiglu_batch_u7_gsum(
                tier,
                backend,
                m_out,
                d_ff,
                d_ff_pad32,
                &v4.gate_up[..m_out * 2 * d_ff],
                swiglu_row,
                &mut act_u7[..m_out * d_ff_pad32],
                &mut act_scales[..m_out],
                &mut act_mins[..m_out],
                &mut act_neg_gsum[..m_out * d_ff_groups],
            );
            gemm_w4u7_add_residual_gsum(
                backend,
                m_out,
                &layer.down,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                &mut h_buf[..m_out * d],
            );
        }

        let fn_g = self.final_norm.as_slice();
        let d_pad32 = self.val_fc1.w.k_pad32;
        let d_groups = self.val_fc1.w.n_groups;
        rms_norm_batch_u7_gsum(
            tier,
            backend,
            1,
            d,
            d_pad32,
            &h_buf[..d],
            fn_g,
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

        decode_v4_value(&self.config, out_raw)
    }

    /// Evaluates the native `W4Group32 / u7` Transformer trunk into slot 0 using an NNUE-style
    /// [`Layer0DeltaCache`].
    ///
    /// When `(net_ptr, goal_hash, n_entities)` match and `k < n` entities changed signature,
    /// skips `film_proj` and recomputes `enc_proj`, Layer-0 `norm1(±FiLM)->u7+gsum`, and Layer-0
    /// `qkv` ONLY on the `k` dirty entity rows (direct fast path for `k == 1`, skip 100% for
    /// `k == 0`) while running Layer-0 self-attention and Layers `1..L-1` identically —
    /// **100% bit-exact (0 ULP)** with `forward_trunk` across all `VnniBackend`s and
    /// **0 steady-state heap allocations**.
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
        scratch: &mut CpuV4W4Scratch,
    ) {
        let cfg = &self.config;
        let n = entity_mask.len();
        let d = cfg.d_model;
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * cfg.entity_dim);
        assert_eq!(pair_codes.len(), n * n);
        assert_eq!(entity_sigs.len(), n);

        let max_k = d.max(cfg.d_ff).max(cfg.entity_dim).max(cfg.goal_dim);
        scratch.ensure_w4_capacity(n, max_k.div_ceil(32) * 32);
        scratch.v4.ensure_trunk_capacity(n);
        scratch.v4.slots[0].ensure_entities(n, d, cfg.d_pol);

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

    /// Evaluates native `W4Group32 / u7` value + multi-task outputs using BOTH the NNUE-style
    /// [`Layer0DeltaCache`] (skipping `enc_proj`, `film_proj`, Layer-0 `norm1->u7+gsum`, and
    /// Layer-0 `qkv` on clean entities) AND final-layer `GlobalSummary` (`H[0]`) pruning.
    ///
    /// **100% bit-exact (0 ULP)** with `eval_value_only` across all `VnniBackend`s with the same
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
        scratch: &mut CpuV4W4Scratch,
    ) -> CpuV4Value {
        let cfg = &self.config;
        let n = entity_mask.len();
        let d = cfg.d_model;
        let tier = self.fp32_tier;
        let backend = self.backend;
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * cfg.entity_dim);
        assert_eq!(pair_codes.len(), n * n);
        assert_eq!(entity_sigs.len(), n);

        let max_k = d.max(cfg.d_ff).max(cfg.entity_dim).max(cfg.goal_dim);
        scratch.ensure_w4_capacity(n, max_k.div_ceil(32) * 32);
        scratch.v4.ensure_trunk_capacity(n);
        scratch.v4.slots[0].ensure_entities(n, d, cfg.d_pol);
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
        let act_u7 = &mut scratch.act_u7;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;
        let act_neg_gsum = &mut scratch.act_neg_gsum;
        let d_pad32 = self.val_fc1.w.k_pad32;
        let d_groups = self.val_fc1.w.n_groups;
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
        decode_v4_value(&self.config, out_raw)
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
        scratch: &mut CpuV4W4Scratch,
    ) -> bool {
        let cfg = &self.config;
        let d = cfg.d_model;
        let ed = cfg.entity_dim;
        let qkv_stride = 3 * d;
        let film_dim = if cfg.goal_dim > 0 {
            cfg.film_out_dim()
        } else {
            0
        };
        let tier = self.fp32_tier;
        let backend = self.backend;
        let layer0 = &self.layers[0];
        let n1_g = layer0.norm1.as_slice();
        let d_pad32 = layer0.qkv.k_pad32;
        let d_groups = layer0.qkv.n_groups;

        assert_eq!(delta.d_model, d, "Layer0DeltaCache d_model mismatch");
        assert_eq!(delta.entity_dim, ed, "Layer0DeltaCache entity_dim mismatch");
        assert_eq!(delta.film_dim, film_dim, "Layer0DeltaCache film_dim mismatch");
        if self.film_proj.is_some() {
            assert_eq!(goal.len(), cfg.goal_dim);
        }

        let has_film = self.film_proj.is_some();
        let hit = delta.prepare_dirty_rows(self.model_gen, goal_hash, n, entity_sigs);

        let act_u7 = &mut scratch.act_u7;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;
        let act_neg_gsum = &mut scratch.act_neg_gsum;
        let row_buf = &mut scratch.v4.normed[..d];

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
                cfg.goal_dim,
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
        scratch: &mut CpuV4W4Scratch,
    ) {
        let cfg = &self.config;
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();
        let lut_entries = cfg.pair_lut_entries();
        let tier = self.fp32_tier;
        let backend = self.backend;
        let baked_lut = self.baked_pair_lut.as_slice();
        let qkv_stride = 3 * d;
        let lut1_total = cfg.baked_pair_lut_single_len();
        let last_layer = self.layers.len() - 1;

        let v4 = &mut scratch.v4;
        let act_u7 = &mut scratch.act_u7;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;
        let act_neg_gsum = &mut scratch.act_neg_gsum;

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
            let d_pad32 = layer.qkv.k_pad32;
            let d_groups = layer.qkv.n_groups;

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
                1usize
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
            let row_buf = &mut v4.normed[..d];
            if has_film {
                let fg = &film[film_base + 2 * d..film_base + 3 * d];
                let fb = &film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_u7_gsum(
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
                    row_buf,
                    &mut act_u7[..m_out * d_pad32],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                    &mut act_neg_gsum[..m_out * d_groups],
                );
            } else {
                rms_norm_batch_u7_gsum(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad32,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..m_out * d_pad32],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                    &mut act_neg_gsum[..m_out * d_groups],
                );
            }

            gemm_w4u7_gsum(
                backend,
                m_out,
                &layer.gate_up,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                &mut v4.gate_up[..m_out * 2 * d_ff],
            );
            let d_ff_pad32 = layer.down.k_pad32;
            let d_ff_groups = layer.down.n_groups;
            let swiglu_row = &mut v4.swiglu[..d_ff];
            swiglu_batch_u7_gsum(
                tier,
                backend,
                m_out,
                d_ff,
                d_ff_pad32,
                &v4.gate_up[..m_out * 2 * d_ff],
                swiglu_row,
                &mut act_u7[..m_out * d_ff_pad32],
                &mut act_scales[..m_out],
                &mut act_mins[..m_out],
                &mut act_neg_gsum[..m_out * d_ff_groups],
            );
            gemm_w4u7_add_residual_gsum(
                backend,
                m_out,
                &layer.down,
                act_u7,
                act_scales,
                act_mins,
                act_neg_gsum,
                None,
                &mut h_buf[..m_out * d],
            );
        }
    }

    /// Evaluates the native `W4Group32 / u7` Transformer trunk across `inputs.len()` independent
    /// states with mixed entity counts `N_i`.
    pub fn forward_trunk_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4W4BatchScratch,
    ) {
        let b_total = inputs.len();
        if b_total == 0 {
            scratch.batch_len = 0;
            scratch.total_tokens = 0;
            scratch.offsets[0] = 0;
            return;
        }
        let d = self.config.d_model;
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

    /// Evaluates native `W4Group32 / u7` trunk + value head across `inputs.len()` independent
    /// states into `out[..inputs.len()]` with **0 steady-state heap allocations**.
    pub fn eval_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4W4BatchScratch,
        out: &mut [CpuV4Value],
    ) {
        let b_total = inputs.len();
        assert!(
            out.len() >= b_total,
            "CpuV4W4Net::eval_batch: output slice len {} < inputs len {}",
            out.len(),
            b_total
        );
        if b_total == 0 {
            return;
        }

        let d = self.config.d_model;
        let d_pad32 = self.val_fc1.w.k_pad32;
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

            let d_groups = self.val_fc1.w.n_groups;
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
                    &self.config,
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
        scratch: &mut CpuV4W4BatchScratch,
    ) {
        let cfg = &self.config;
        let chunk_b = chunk.len();
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let entity_dim = cfg.entity_dim;
        let goal_dim = cfg.goal_dim;
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();
        let lut_entries = cfg.pair_lut_entries();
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
            cursor += n_b;
            scratch.chunk_offsets[b + 1] = cursor;
        }
        debug_assert_eq!(cursor, chunk_m);

        let film_dim = if goal_dim > 0 { cfg.film_out_dim() } else { 0 };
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

        let enc_k_pad32 = self.enc_proj.k_pad32;
        let enc_n_groups = self.enc_proj.n_groups;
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
                &mut scratch.act_neg_gsum[off * enc_n_groups..(off + n_b) * enc_n_groups],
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
        let lut1_total = cfg.baked_pair_lut_single_len();
        let last_layer = self.layers.len() - 1;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let prune_to_tok0 = !apply_final_norm && l_idx == last_layer;

            let n1_g = layer.norm1.as_slice();
            let d_pad32 = layer.qkv.k_pad32;
            let d_groups = layer.qkv.n_groups;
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
                        scratch
                            .act_neg_gsum
                            .copy_within(off * d_groups..(off + 1) * d_groups, b * d_groups);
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
                        &mut scratch.buf_d[..chunk_b * d],
                    );
                    for b in 0..chunk_b {
                        let off = scratch.chunk_offsets[b];
                        scratch.qkv[off * qkv_stride..off * qkv_stride + d]
                            .copy_from_slice(&scratch.buf_d[b * d..(b + 1) * d]);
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
                        &mut scratch.buf_d[b * d..(b + 1) * d],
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
                        &mut scratch.buf_d[off * d..(off + n_b) * d],
                    );
                }
            }

            if prune_to_tok0 {
                let h0_out = &mut scratch.val_h0_batch[..chunk_b * d];
                quantize_activations_u7_gsum(
                    backend,
                    chunk_b,
                    d,
                    &scratch.buf_d[..chunk_b * d],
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
                let row_buf = &mut scratch.norm_row[..d];
                if has_film {
                    for b in 0..chunk_b {
                        let f_off = b * film_dim + film_base;
                        let fg = &scratch.film_batch[f_off + 2 * d..f_off + 3 * d];
                        let fb = &scratch.film_batch[f_off + 3 * d..f_off + 4 * d];
                        rms_norm_film_batch_u7_gsum(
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
                            row_buf,
                            &mut scratch.act_u7[b * d_pad32..(b + 1) * d_pad32],
                            &mut scratch.act_scales[b..b + 1],
                            &mut scratch.act_mins[b..b + 1],
                            &mut scratch.act_neg_gsum[b * d_groups..(b + 1) * d_groups],
                        );
                    }
                } else {
                    rms_norm_batch_u7_gsum(
                        tier,
                        backend,
                        chunk_b,
                        d,
                        d_pad32,
                        h0_out,
                        n2_g,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut scratch.act_u7[..chunk_b * d_pad32],
                        &mut scratch.act_scales[..chunk_b],
                        &mut scratch.act_mins[..chunk_b],
                        &mut scratch.act_neg_gsum[..chunk_b * d_groups],
                    );
                }

                gemm_w4u7_gsum(
                    backend,
                    chunk_b,
                    &layer.gate_up,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    &scratch.act_neg_gsum,
                    None,
                    &mut scratch.gate_up[..chunk_b * 2 * d_ff],
                );
                let d_ff_pad32 = layer.down.k_pad32;
                let d_ff_groups = layer.down.n_groups;
                let swiglu_row = &mut scratch.swiglu_row[..d_ff];
                swiglu_batch_u7_gsum(
                    tier,
                    backend,
                    chunk_b,
                    d_ff,
                    d_ff_pad32,
                    &scratch.gate_up[..chunk_b * 2 * d_ff],
                    swiglu_row,
                    &mut scratch.act_u7[..chunk_b * d_ff_pad32],
                    &mut scratch.act_scales[..chunk_b],
                    &mut scratch.act_mins[..chunk_b],
                    &mut scratch.act_neg_gsum[..chunk_b * d_ff_groups],
                );
                gemm_w4u7_add_residual_gsum(
                    backend,
                    chunk_b,
                    &layer.down,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    &scratch.act_neg_gsum,
                    None,
                    h0_out,
                );
            } else {
                quantize_activations_u7_gsum(
                    backend,
                    chunk_m,
                    d,
                    &scratch.buf_d[..chunk_m * d],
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
                let row_buf = &mut scratch.norm_row[..d];
                if has_film {
                    for b in 0..chunk_b {
                        let off = scratch.chunk_offsets[b];
                        let end_off = scratch.chunk_offsets[b + 1];
                        let n_b = end_off - off;
                        let f_off = b * film_dim + film_base;
                        let fg = &scratch.film_batch[f_off + 2 * d..f_off + 3 * d];
                        let fb = &scratch.film_batch[f_off + 3 * d..f_off + 4 * d];
                        rms_norm_film_batch_u7_gsum(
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
                        n2_g,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut scratch.act_u7[..chunk_m * d_pad32],
                        &mut scratch.act_scales[..chunk_m],
                        &mut scratch.act_mins[..chunk_m],
                        &mut scratch.act_neg_gsum[..chunk_m * d_groups],
                    );
                }

                gemm_w4u7_gsum(
                    backend,
                    chunk_m,
                    &layer.gate_up,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    &scratch.act_neg_gsum,
                    None,
                    &mut scratch.gate_up[..chunk_m * 2 * d_ff],
                );
                let d_ff_pad32 = layer.down.k_pad32;
                let d_ff_groups = layer.down.n_groups;
                let swiglu_row = &mut scratch.swiglu_row[..d_ff];
                swiglu_batch_u7_gsum(
                    tier,
                    backend,
                    chunk_m,
                    d_ff,
                    d_ff_pad32,
                    &scratch.gate_up[..chunk_m * 2 * d_ff],
                    swiglu_row,
                    &mut scratch.act_u7[..chunk_m * d_ff_pad32],
                    &mut scratch.act_scales[..chunk_m],
                    &mut scratch.act_mins[..chunk_m],
                    &mut scratch.act_neg_gsum[..chunk_m * d_ff_groups],
                );
                gemm_w4u7_add_residual_gsum(
                    backend,
                    chunk_m,
                    &layer.down,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    &scratch.act_neg_gsum,
                    None,
                    h_buf,
                );
            }
        }

        if apply_final_norm {
            let fn_g = self.final_norm.as_slice();
            simd::rms_norm_batch_inplace(tier, chunk_m, d, h_buf, fn_g, RMS_NORM_EPS);
        }
    }

    fn ensure_policy_kv(&self, scratch: &mut CpuV4W4Scratch) {
        let d = self.config.d_model;
        let d_pol = self.config.d_pol;
        let n_pol_heads = self.config.n_pol_heads;
        let pol_head_dim = self.config.pol_head_dim();
        let tier = self.fp32_tier;
        let active = scratch.v4.active_slot;
        assert!(
            scratch.v4.slot_keys[active].valid,
            "forward_trunk must run before forward_policy_q"
        );
        if scratch.v4.slots[active].kv_valid
            && scratch.v4.slots[active].kv_tier == tier
            && scratch.v4.slots[active].kv_model_gen == self.model_gen
            && scratch.v4.slot_keys[active].model_gen == self.model_gen
        {
            return;
        }
        let n = scratch.v4.slots[active].n_entities;
        scratch.ensure_w4_capacity(n, d.div_ceil(32) * 32);
        scratch.v4.ensure_trunk_capacity(n);

        let backend = self.backend;
        let slot = &mut scratch.v4.slots[active];
        slot.ensure_entities(n, d, d_pol);
        let h = &slot.h[..n * d];
        let kvat_stride = 4 * d_pol;
        let pol_kvat = &mut scratch.v4.pol_kvat_tmp[..n * kvat_stride];

        quantize_activations_u7_gsum(
            backend,
            n,
            d,
            h,
            &mut scratch.act_u7,
            &mut scratch.act_scales,
            &mut scratch.act_mins,
            &mut scratch.act_neg_gsum,
        );
        gemm_w4u7_gsum(
            backend,
            n,
            &self.pol_kvat,
            &scratch.act_u7,
            &scratch.act_scales,
            &scratch.act_mins,
            &scratch.act_neg_gsum,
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
        scratch: &mut CpuV4W4Scratch,
    ) {
        let n_act = actor_indices.len();
        assert_eq!(target_indices.len(), n_act, "target_indices length mismatch");
        assert_eq!(
            actions_flat.len(),
            n_act * self.config.action_dim,
            "actions_flat length mismatch"
        );

        self.ensure_policy_kv(scratch);
        let d_pol = self.config.d_pol;
        let k_max = self.config.action_dim.max(d_pol);
        scratch.ensure_w4_capacity(n_act, k_max.div_ceil(32) * 32);
        scratch.v4.ensure_action_capacity(n_act);

        let n_pol_heads = self.config.n_pol_heads;
        let pol_head_dim = self.config.pol_head_dim();
        let tier = self.fp32_tier;
        let backend = self.backend;

        let v4 = &mut scratch.v4;
        let act_u7 = &mut scratch.act_u7;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;
        let act_neg_gsum = &mut scratch.act_neg_gsum;

        quantize_activations_u7_gsum(
            backend,
            n_act,
            self.config.action_dim,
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

    /// Action Cross-Attention + Sibling Q-Head into caller-provided slices (`0` heap allocs).
    pub fn forward_policy_q_into(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &mut CpuV4W4Scratch,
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
        let d_pol = self.config.d_pol;
        let tier = self.fp32_tier;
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

    /// Action Cross-Attention + Sibling Q-Head storing outputs inside `scratch` (`0` heap allocs).
    pub fn forward_policy_q<'a>(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &'a mut CpuV4W4Scratch,
    ) -> (&'a [f32], &'a [f32]) {
        let n_act = actor_indices.len();
        if n_act == 0 {
            return (&[], &[]);
        }
        self.run_policy_q_hidden(actions_flat, actor_indices, target_indices, scratch);
        let d_pol = self.config.d_pol;
        let tier = self.fp32_tier;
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
        (
            &scratch.v4.policy_logits[..n_act],
            &scratch.v4.sibling_q[..n_act],
        )
    }
}

/// Loads a `.cbin` v5 `W4Group32` checkpoint natively into `CpuV4W4Net` without W8 expansion
/// or double-quantization loss, baking the 2,304-entry `PairBias` LUT at load time.
pub fn load_cbin_v5_w4_native(
    path: impl AsRef<Path>,
    expected_schema_hash: Option<u64>,
) -> io::Result<CpuV4W4Net> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let hdr = read_cbin_v5_compressed_header_from(&mut r)?;

    if hdr.format != CbinFormat::W4Group32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "load_cbin_v5_w4_native requires CbinFormat::W4Group32, got {:?}",
                hdr.format
            ),
        ));
    }

    if let Some(exp) = expected_schema_hash
        && hdr.config.schema_hash != exp
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "v5 compressed schema_hash mismatch: checkpoint={:#018x}, expected={exp:#018x}",
                hdr.config.schema_hash
            ),
        ));
    }

    let cfg = hdr.config;
    let d = cfg.d_model;
    let d_ff = cfg.d_ff;
    let d_pol = cfg.d_pol;
    let val_out = cfg.val_out_dim();
    let lh_pb = cfg.n_layers * cfg.n_heads * cfg.pair_buckets;

    let fp32_len = hdr.fp32_remainder_len as usize;
    let fp32 = read_finite_f32_vec(&mut r, fp32_len, "v5 W4Group32 FP32 remainder")?;

    let mut cur = 0usize;
    let take = |cur: &mut usize, len: usize| -> &[f32] {
        let sl = &fp32[*cur..*cur + len];
        *cur += len;
        sl
    };

    let pair_table = take(&mut cur, lh_pb).to_vec();
    let pair_table_dyn = if cfg.has_smolgen {
        Some(take(&mut cur, lh_pb).to_vec())
    } else {
        None
    };
    let baked_pair_lut = bake_pair_luts(&cfg, &pair_table, pair_table_dyn.as_deref());

    let film_b = if cfg.goal_dim > 0 {
        Some(AlignedBuf::from_slice_padded(take(
            &mut cur,
            cfg.film_out_dim(),
        )))
    } else {
        None
    };

    let mut layer_fp32 = Vec::with_capacity(cfg.n_layers);
    for _ in 0..cfg.n_layers {
        let norm1 = AlignedBuf::from_slice_padded(take(&mut cur, d));
        let norm2 = AlignedBuf::from_slice_padded(take(&mut cur, d));
        let smolgen = if cfg.has_smolgen {
            let sg_out = 2 * cfg.n_heads;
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
        &cfg,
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
        &cfg,
        pol_fc2_w,
        [pol_fc2_b_sl[0], pol_fc2_b_sl[1]],
        &mut pol_fc2_w0,
        &mut pol_fc2_w1,
    );
    debug_assert_eq!(cur, fp32_len);

    let read_mat = |r: &mut BufReader<File>,
                    d_in: usize,
                    d_out: usize|
     -> io::Result<PackedW4Group32Matrix> {
        PackedW4Group32Matrix::read_cbin_v5_w4_group32(r, d_in, d_out)
    };

    let enc_proj = read_mat(&mut r, cfg.entity_dim, d)?;
    let film_proj = match film_b {
        Some(b) => Some(PackedW4Linear {
            w: read_mat(&mut r, cfg.goal_dim, cfg.film_out_dim())?,
            b,
        }),
        None => None,
    };

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for (norm1, norm2, smolgen) in layer_fp32 {
        let qkv = read_mat(&mut r, d, 3 * d)?;
        let o_proj = read_mat(&mut r, d, d)?;
        let gate_up = read_mat(&mut r, d, 2 * d_ff)?;
        let down = read_mat(&mut r, d_ff, d)?;
        layers.push(W4LayerV4 {
            norm1,
            qkv,
            o_proj,
            norm2,
            gate_up,
            down,
            smolgen,
        });
    }

    let val_fc1 = PackedW4Linear {
        w: read_mat(&mut r, d, d)?,
        b: val_fc1_b,
    };
    let act_proj = PackedW4Linear {
        w: read_mat(&mut r, cfg.action_dim, d_pol)?,
        b: act_b,
    };
    let actor_proj = read_mat(&mut r, d, d_pol)?;
    let target_proj = read_mat(&mut r, d, d_pol)?;
    let pol_k = read_mat(&mut r, d, d_pol)?;
    let pol_v = read_mat(&mut r, d, d_pol)?;
    let pol_kvat = PackedW4Group32Matrix::concat4(&pol_k, &pol_v, &actor_proj, &target_proj);
    let pol_o = PackedW4Linear {
        w: read_mat(&mut r, d_pol, d_pol)?,
        b: pol_o_b,
    };
    let pol_fc1 = PackedW4Linear {
        w: read_mat(&mut r, d_pol, d_pol)?,
        b: pol_fc1_b,
    };

    let mut extra = [0u8; 1];
    if r.read(&mut extra)? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected trailing bytes after .cbin v5 W4Group32 payload",
        ));
    }

    Ok(CpuV4W4Net {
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
        backend: active_vnni_backend(),
        fp32_tier: simd::active_tier(),
        model_gen: next_model_gen(),
    })
}

#[cfg(test)]
mod wave32c_w4_tests {
    use super::*;
    use cortex_env::SplitMix64;
    use std::hint::black_box;
    use std::time::Instant;

    fn avail_backends() -> Vec<VnniBackend> {
        let mut out = vec![VnniBackend::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                out.push(VnniBackend::Avx2);
            }
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("avxvnni")
            {
                out.push(VnniBackend::AvxVnni);
            }
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("fma")
            {
                out.push(VnniBackend::Avx512Vnni);
            }
        }
        out
    }

    #[test]
    fn wave32c_w4_norm_and_swiglu_bit_exact_all_backends() {
        let tier = simd::active_tier();
        let backends = avail_backends();
        let mut rng = SplitMix64::new(0x32C0_0004);

        // 1. rms_norm[_film]_batch_u7_gsum and rms_norm[_film]_batch_fp32_and_u7_gsum
        for &d in &[64usize, 96, 128, 160, 192, 256] {
            for &extra_pad in &[0usize, 32] {
                let d_pad32 = d.div_ceil(32) * 32 + extra_pad;
                let n_groups = d_pad32 / 32;
                let n = 10usize;
                let mut x: Vec<f32> = (0..n * d).map(|_| rng.next_f32() * 6.0 - 3.0).collect();
                x[d..2 * d].fill(0.0);
                x[2 * d..3 * d].fill(2.5);
                x[3 * d + d / 2] = f32::NAN;
                let gamma: Vec<f32> = (0..d).map(|_| rng.next_f32() * 1.5 + 0.25).collect();
                let film_g: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();
                let film_b: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();

                let mut row_buf = vec![0.0f32; d];
                let mut ref_u7 = vec![0xAAu8; n * d_pad32];
                let mut ref_sc = vec![0.0f32; n];
                let mut ref_mn = vec![0.0f32; n];
                let mut ref_gs = vec![0x5555_5555i32; n * n_groups];
                rms_norm_batch_u7_gsum(
                    tier,
                    VnniBackend::Scalar,
                    n,
                    d,
                    d_pad32,
                    &x,
                    &gamma,
                    RMS_NORM_EPS,
                    &mut row_buf,
                    &mut ref_u7,
                    &mut ref_sc,
                    &mut ref_mn,
                    &mut ref_gs,
                );

                let mut unfused_fp = vec![0.0f32; n * d];
                simd::rms_norm_batch_into(tier, n, d, &x, &gamma, RMS_NORM_EPS, &mut unfused_fp);
                if extra_pad == 0 {
                    let mut u_u7 = vec![0xCCu8; n * d_pad32];
                    let mut u_sc = vec![0.0f32; n];
                    let mut u_mn = vec![0.0f32; n];
                    let mut u_gs = vec![-1i32; n * n_groups];
                    quantize_activations_u7_gsum(
                        VnniBackend::Scalar,
                        n,
                        d,
                        &unfused_fp,
                        &mut u_u7,
                        &mut u_sc,
                        &mut u_mn,
                        &mut u_gs,
                    );
                    assert_eq!(ref_u7, u_u7, "w4 rms_norm u7 vs unfused d={d}");
                    assert_eq!(ref_gs, u_gs, "w4 rms_norm gsum vs unfused d={d}");
                }

                for &bk in &backends {
                    let mut g_u7 = vec![0x55u8; n * d_pad32];
                    let mut g_sc = vec![0.0f32; n];
                    let mut g_mn = vec![0.0f32; n];
                    let mut g_gs = vec![-7i32; n * n_groups];
                    rms_norm_batch_u7_gsum(
                        tier,
                        bk,
                        n,
                        d,
                        d_pad32,
                        &x,
                        &gamma,
                        RMS_NORM_EPS,
                        &mut row_buf,
                        &mut g_u7,
                        &mut g_sc,
                        &mut g_mn,
                        &mut g_gs,
                    );
                    assert_eq!(g_u7, ref_u7, "w4 rms_norm u7 d={d} pad={extra_pad} bk={bk:?}");
                    assert_eq!(g_gs, ref_gs, "w4 rms_norm gs d={d} pad={extra_pad} bk={bk:?}");
                    for i in 0..n {
                        assert_eq!(g_sc[i].to_bits(), ref_sc[i].to_bits());
                        assert_eq!(g_mn[i].to_bits(), ref_mn[i].to_bits());
                    }

                    let mut g_fp = vec![-1.0f32; n * d];
                    g_u7.fill(0x55);
                    g_gs.fill(-9);
                    rms_norm_batch_fp32_and_u7_gsum(
                        tier,
                        bk,
                        n,
                        d,
                        d_pad32,
                        &x,
                        &gamma,
                        RMS_NORM_EPS,
                        &mut g_fp,
                        &mut g_u7,
                        &mut g_sc,
                        &mut g_mn,
                        &mut g_gs,
                    );
                    for i in 0..n * d {
                        if unfused_fp[i].is_nan() {
                            assert!(g_fp[i].is_nan());
                        } else {
                            assert_eq!(
                                g_fp[i].to_bits(),
                                unfused_fp[i].to_bits(),
                                "w4 rms_norm fp32 d={d} pad={extra_pad} bk={bk:?} i={i}"
                            );
                        }
                    }
                    assert_eq!(g_u7, ref_u7, "w4 fp32+u7 u7 d={d} pad={extra_pad} bk={bk:?}");
                    assert_eq!(g_gs, ref_gs, "w4 fp32+u7 gs d={d} pad={extra_pad} bk={bk:?}");
                    for i in 0..n {
                        assert_eq!(g_sc[i].to_bits(), ref_sc[i].to_bits());
                        assert_eq!(g_mn[i].to_bits(), ref_mn[i].to_bits());
                    }
                }

                // With FiLM
                let mut ref_fu7 = vec![0xAAu8; n * d_pad32];
                let mut ref_fsc = vec![0.0f32; n];
                let mut ref_fmn = vec![0.0f32; n];
                let mut ref_fgs = vec![0x5555_5555i32; n * n_groups];
                rms_norm_film_batch_u7_gsum(
                    tier,
                    VnniBackend::Scalar,
                    n,
                    d,
                    d_pad32,
                    &x,
                    &gamma,
                    &film_g,
                    &film_b,
                    RMS_NORM_EPS,
                    &mut row_buf,
                    &mut ref_fu7,
                    &mut ref_fsc,
                    &mut ref_fmn,
                    &mut ref_fgs,
                );
                let mut unfused_ffp = vec![0.0f32; n * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    n,
                    d,
                    &x,
                    &gamma,
                    &film_g,
                    &film_b,
                    RMS_NORM_EPS,
                    &mut unfused_ffp,
                );
                for &bk in &backends {
                    let mut g_u7 = vec![0x55u8; n * d_pad32];
                    let mut g_sc = vec![0.0f32; n];
                    let mut g_mn = vec![0.0f32; n];
                    let mut g_gs = vec![-7i32; n * n_groups];
                    rms_norm_film_batch_u7_gsum(
                        tier,
                        bk,
                        n,
                        d,
                        d_pad32,
                        &x,
                        &gamma,
                        &film_g,
                        &film_b,
                        RMS_NORM_EPS,
                        &mut row_buf,
                        &mut g_u7,
                        &mut g_sc,
                        &mut g_mn,
                        &mut g_gs,
                    );
                    assert_eq!(g_u7, ref_fu7, "w4 rms_norm_film u7 d={d} pad={extra_pad} bk={bk:?}");
                    assert_eq!(g_gs, ref_fgs, "w4 rms_norm_film gs d={d} pad={extra_pad} bk={bk:?}");
                    for i in 0..n {
                        assert_eq!(g_sc[i].to_bits(), ref_fsc[i].to_bits());
                        assert_eq!(g_mn[i].to_bits(), ref_fmn[i].to_bits());
                    }

                    let mut g_fp = vec![-1.0f32; n * d];
                    g_u7.fill(0x55);
                    g_gs.fill(-9);
                    rms_norm_film_batch_fp32_and_u7_gsum(
                        tier,
                        bk,
                        n,
                        d,
                        d_pad32,
                        &x,
                        &gamma,
                        &film_g,
                        &film_b,
                        RMS_NORM_EPS,
                        &mut g_fp,
                        &mut g_u7,
                        &mut g_sc,
                        &mut g_mn,
                        &mut g_gs,
                    );
                    for i in 0..n * d {
                        if unfused_ffp[i].is_nan() {
                            assert!(g_fp[i].is_nan());
                        } else {
                            assert_eq!(
                                g_fp[i].to_bits(),
                                unfused_ffp[i].to_bits(),
                                "w4 rms_norm_film fp32 d={d} pad={extra_pad} bk={bk:?} i={i}"
                            );
                        }
                    }
                    assert_eq!(g_u7, ref_fu7, "w4 film fp32+u7 u7 d={d} pad={extra_pad} bk={bk:?}");
                    assert_eq!(g_gs, ref_fgs, "w4 film fp32+u7 gs d={d} pad={extra_pad} bk={bk:?}");
                    for i in 0..n {
                        assert_eq!(g_sc[i].to_bits(), ref_fsc[i].to_bits());
                        assert_eq!(g_mn[i].to_bits(), ref_fmn[i].to_bits());
                    }
                }
            }
        }

        // 2. swiglu_batch_u7_gsum across reg d_ff=128 + fallbacks {64, 256, 512}
        for &d_ff in &[64usize, 128, 256, 512] {
            for &extra_pad in &[0usize, 32] {
                let d_ff_pad32 = d_ff.div_ceil(32) * 32 + extra_pad;
                let n_groups = d_ff_pad32 / 32;
                let n = 10usize;
                let mut gu: Vec<f32> = (0..n * 2 * d_ff)
                    .map(|_| (rng.next_f32() - 0.5) * 16.0)
                    .collect();
                gu[2 * d_ff..4 * d_ff].fill(0.0);
                gu[4 * d_ff..6 * d_ff].fill(-120.0);
                gu[6 * d_ff..8 * d_ff].fill(3.0);
                gu[8 * d_ff + d_ff / 3] = f32::NAN;

                let mut row_buf = vec![0.0f32; d_ff];
                let mut ref_u7 = vec![0xAAu8; n * d_ff_pad32];
                let mut ref_sc = vec![0.0f32; n];
                let mut ref_mn = vec![0.0f32; n];
                let mut ref_gs = vec![0x5555_5555i32; n * n_groups];
                swiglu_batch_u7_gsum(
                    tier,
                    VnniBackend::Scalar,
                    n,
                    d_ff,
                    d_ff_pad32,
                    &gu,
                    &mut row_buf,
                    &mut ref_u7,
                    &mut ref_sc,
                    &mut ref_mn,
                    &mut ref_gs,
                );

                for &bk in &backends {
                    let mut g_u7 = vec![0x55u8; n * d_ff_pad32];
                    let mut g_sc = vec![0.0f32; n];
                    let mut g_mn = vec![0.0f32; n];
                    let mut g_gs = vec![-7i32; n * n_groups];
                    swiglu_batch_u7_gsum(
                        tier,
                        bk,
                        n,
                        d_ff,
                        d_ff_pad32,
                        &gu,
                        &mut row_buf,
                        &mut g_u7,
                        &mut g_sc,
                        &mut g_mn,
                        &mut g_gs,
                    );
                    assert_eq!(g_u7, ref_u7, "w4 swiglu u7 d_ff={d_ff} pad={extra_pad} bk={bk:?}");
                    assert_eq!(g_gs, ref_gs, "w4 swiglu gs d_ff={d_ff} pad={extra_pad} bk={bk:?}");
                    for i in 0..n {
                        assert_eq!(g_sc[i].to_bits(), ref_sc[i].to_bits());
                        assert_eq!(g_mn[i].to_bits(), ref_mn[i].to_bits());
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "Wave 32C isolated interleaved A/B microbench (W4 swiglu_batch_u7_gsum d_ff=128 & rms_norm[_film]_batch_fp32_and_u7_gsum): RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn wave32c_w4_fusion_ab_bench -- --ignored --nocapture"]
    fn wave32c_w4_fusion_ab_bench() {
        if simd::active_tier() != SimdTier::Avx512
            || !(is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
                && is_x86_feature_detected!("fma"))
        {
            eprintln!("skip: requires AVX-512 VNNI");
            return;
        }
        let mut rng = SplitMix64::new(0x32C0_B001);
        let rounds = 15usize;

        for &(n, iters) in &[(64usize, 3000usize), (256usize, 800usize)] {
            eprintln!("\n=== Wave 32C Interleaved A/B: W4 swiglu_batch_u7_gsum d_ff=128 (n={n}) ===");
            let d_ff = 128usize;
            let gu: Vec<f32> = (0..n * 2 * d_ff)
                .map(|_| (rng.next_f32() - 0.5) * 6.0)
                .collect();
            let mut rb = vec![0.0f32; d_ff];
            let mut u7 = vec![0u8; n * d_ff];
            let mut sc = vec![0.0f32; n];
            let mut mn = vec![0.0f32; n];
            let mut gs = vec![0i32; n * (d_ff / 32)];
            let (mut t_old, mut t_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
            for _ in 0..rounds {
                let ta = Instant::now();
                for _ in 0..iters {
                    unsafe {
                        quant_u7_gsum::avx512::swiglu_batch(
                            n,
                            d_ff,
                            d_ff,
                            black_box(&gu),
                            &mut rb,
                            &mut u7,
                            &mut sc,
                            &mut mn,
                            &mut gs,
                        );
                    }
                    black_box((u7[0], gs[0]));
                }
                t_old.push(ta.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let tb = Instant::now();
                for _ in 0..iters {
                    swiglu_batch_u7_gsum(
                        SimdTier::Avx512,
                        VnniBackend::Avx512Vnni,
                        n,
                        d_ff,
                        d_ff,
                        black_box(&gu),
                        &mut rb,
                        &mut u7,
                        &mut sc,
                        &mut mn,
                        &mut gs,
                    );
                    black_box((u7[0], gs[0]));
                }
                t_new.push(tb.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            t_old.sort_by(|a, b| a.total_cmp(b));
            t_new.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "  d_ff=128 swiglu_gsum: row_buf={:5.3} (med {:5.3}) -> reg128={:5.3} (med {:5.3}) us | {:.2}x (med {:.2}x)",
                t_old[0],
                t_old[rounds / 2],
                t_new[0],
                t_new[rounds / 2],
                t_old[0] / t_new[0],
                t_old[rounds / 2] / t_new[rounds / 2],
            );

            eprintln!(
                "\n=== Wave 32C Interleaved A/B: W4 rms_norm[_film]_batch_u7_gsum & fp32_and_u7_gsum (n={n}) ==="
            );
            for &d in &[96usize, 128, 192] {
                let x: Vec<f32> = (0..n * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let g: Vec<f32> = (0..d).map(|_| rng.next_f32() + 0.5).collect();
                let fg: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();
                let fb: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();
                let mut rb = vec![0.0f32; d];
                let mut fp = vec![0.0f32; n * d];
                let mut u7 = vec![0u8; n * d];
                let mut sc = vec![0.0f32; n];
                let mut mn = vec![0.0f32; n];
                let mut gs = vec![0i32; n * (d / 32)];

                let (mut r_old, mut r_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
                let (mut rf_old, mut rf_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
                let (mut p_old, mut p_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
                let (mut pf_old, mut pf_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));

                for _ in 0..rounds {
                    // u7_gsum only: row_buf vs direct reg
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        unsafe {
                            quant_u7_gsum::avx512::rms_norm_batch(
                                n, d, d, black_box(&x), &g, RMS_NORM_EPS, &mut rb, &mut u7,
                                &mut sc, &mut mn, &mut gs,
                            );
                        }
                        black_box((u7[0], gs[0]));
                    }
                    r_old.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let t1 = Instant::now();
                    for _ in 0..iters {
                        rms_norm_batch_u7_gsum(
                            SimdTier::Avx512, VnniBackend::Avx512Vnni, n, d, d, black_box(&x), &g,
                            RMS_NORM_EPS, &mut rb, &mut u7, &mut sc, &mut mn, &mut gs,
                        );
                        black_box((u7[0], gs[0]));
                    }
                    r_new.push(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let t2 = Instant::now();
                    for _ in 0..iters {
                        unsafe {
                            quant_u7_gsum::avx512::rms_norm_film_batch(
                                n, d, d, black_box(&x), &g, &fg, &fb, RMS_NORM_EPS, &mut rb,
                                &mut u7, &mut sc, &mut mn, &mut gs,
                            );
                        }
                        black_box((u7[0], gs[0]));
                    }
                    rf_old.push(t2.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let t3 = Instant::now();
                    for _ in 0..iters {
                        rms_norm_film_batch_u7_gsum(
                            SimdTier::Avx512, VnniBackend::Avx512Vnni, n, d, d, black_box(&x), &g,
                            &fg, &fb, RMS_NORM_EPS, &mut rb, &mut u7, &mut sc, &mut mn, &mut gs,
                        );
                        black_box((u7[0], gs[0]));
                    }
                    rf_new.push(t3.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    // fp32 + u7_gsum: unfused (norm + quantize_activations_u7_gsum) vs fused 1-pass
                    let t4 = Instant::now();
                    for _ in 0..iters {
                        simd::rms_norm_batch_into(
                            SimdTier::Avx512, n, d, black_box(&x), &g, RMS_NORM_EPS, &mut fp,
                        );
                        quantize_activations_u7_gsum(
                            VnniBackend::Avx512Vnni, n, d, &fp, &mut u7, &mut sc, &mut mn, &mut gs,
                        );
                        black_box((fp[0], u7[0], gs[0]));
                    }
                    p_old.push(t4.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let t5 = Instant::now();
                    for _ in 0..iters {
                        rms_norm_batch_fp32_and_u7_gsum(
                            SimdTier::Avx512, VnniBackend::Avx512Vnni, n, d, d, black_box(&x), &g,
                            RMS_NORM_EPS, &mut fp, &mut u7, &mut sc, &mut mn, &mut gs,
                        );
                        black_box((fp[0], u7[0], gs[0]));
                    }
                    p_new.push(t5.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let t6 = Instant::now();
                    for _ in 0..iters {
                        simd::rms_norm_film_batch_into(
                            SimdTier::Avx512, n, d, black_box(&x), &g, &fg, &fb, RMS_NORM_EPS, &mut fp,
                        );
                        quantize_activations_u7_gsum(
                            VnniBackend::Avx512Vnni, n, d, &fp, &mut u7, &mut sc, &mut mn, &mut gs,
                        );
                        black_box((fp[0], u7[0], gs[0]));
                    }
                    pf_old.push(t6.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let t7 = Instant::now();
                    for _ in 0..iters {
                        rms_norm_film_batch_fp32_and_u7_gsum(
                            SimdTier::Avx512, VnniBackend::Avx512Vnni, n, d, d, black_box(&x), &g,
                            &fg, &fb, RMS_NORM_EPS, &mut fp, &mut u7, &mut sc, &mut mn, &mut gs,
                        );
                        black_box((fp[0], u7[0], gs[0]));
                    }
                    pf_new.push(t7.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }

                for v in [
                    &mut r_old,
                    &mut r_new,
                    &mut rf_old,
                    &mut rf_new,
                    &mut p_old,
                    &mut p_new,
                    &mut pf_old,
                    &mut pf_new,
                ] {
                    v.sort_by(|a, b| a.total_cmp(b));
                }
                eprintln!(
                    "  d={d:3} u7_gsum      : row_buf={:5.3} (med {:5.3}) -> reg={:5.3} (med {:5.3}) us | {:.2}x (med {:.2}x)",
                    r_old[0], r_old[rounds / 2], r_new[0], r_new[rounds / 2],
                    r_old[0] / r_new[0], r_old[rounds / 2] / r_new[rounds / 2],
                );
                eprintln!(
                    "  d={d:3} film_u7_gsum : row_buf={:5.3} (med {:5.3}) -> reg={:5.3} (med {:5.3}) us | {:.2}x (med {:.2}x)",
                    rf_old[0], rf_old[rounds / 2], rf_new[0], rf_new[rounds / 2],
                    rf_old[0] / rf_new[0], rf_old[rounds / 2] / rf_new[rounds / 2],
                );
                eprintln!(
                    "  d={d:3} fp32+u7_gsum : unfused={:5.3} (med {:5.3}) -> fused={:5.3} (med {:5.3}) us | {:.2}x (med {:.2}x)",
                    p_old[0], p_old[rounds / 2], p_new[0], p_new[rounds / 2],
                    p_old[0] / p_new[0], p_old[rounds / 2] / p_new[rounds / 2],
                );
                eprintln!(
                    "  d={d:3} film_fp+gsum : unfused={:5.3} (med {:5.3}) -> fused={:5.3} (med {:5.3}) us | {:.2}x (med {:.2}x)",
                    pf_old[0], pf_old[rounds / 2], pf_new[0], pf_new[rounds / 2],
                    pf_old[0] / pf_new[0], pf_old[rounds / 2] / pf_new[rounds / 2],
                );
            }
        }
    }

    #[test]
    fn packed_w4_group32_matrix_rejects_non_finite_weights() {
        let valid = vec![0.25f32; 32 * 16];
        let mut mat = PackedW4Group32Matrix::from_f32(&valid, 32, 16);
        let orig_scales = mat.group_scales_f16.as_slice().to_vec();

        let all_nan = vec![f32::NAN; 32 * 16];
        let mut single_nan = valid.clone();
        single_nan[19] = f32::NAN;
        let mut pos_inf = valid.clone();
        pos_inf[0] = f32::INFINITY;
        let mut neg_inf = valid.clone();
        neg_inf[32 * 16 - 1] = f32::NEG_INFINITY;
        // Finite weight whose FP16 scale (`1e6 / 7.0 > 65504`) overflows to +Inf.
        let mut f16_overflow = valid.clone();
        f16_overflow[11] = 1e6f32;

        for bad in [&all_nan, &single_nan, &pos_inf, &neg_inf, &f16_overflow] {
            assert!(PackedW4Group32Matrix::try_from_f32(bad, 32, 16).is_err());
            assert!(mat.try_update_from_f32(bad).is_err());
            assert_eq!(mat.group_scales_f16.as_slice(), orig_scales.as_slice());
        }

        // Corrupt `.cbin` W4Group32 stream containing non-finite f16 scales (+Inf / NaN).
        for bad_bits in [0x7C00u16, 0x7E00u16, 0xFC00u16] {
            let mut buf = Vec::new();
            for g in 0..16 {
                let bits = if g == 3 { bad_bits } else { 0x3C00u16 };
                buf.extend_from_slice(&bits.to_le_bytes());
            }
            buf.extend_from_slice(&vec![0x77u8; 16 * 16]);
            let mut cursor = std::io::Cursor::new(buf);
            let err = PackedW4Group32Matrix::read_cbin_v5_w4_group32(&mut cursor, 32, 16)
                .expect_err("read_cbin_v5_w4_group32 must reject non-finite f16 scale");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    #[should_panic(expected = "overflows FP16 group scale")]
    fn packed_w4_group32_matrix_from_f32_panics_on_f16_scale_overflow() {
        let mut w = vec![0.1f32; 32 * 16];
        w[4] = 1e6f32;
        let _ = PackedW4Group32Matrix::from_f32(&w, 32, 16);
    }

    #[test]
    #[should_panic(expected = "non-finite weight")]
    fn packed_w4_group32_matrix_from_f32_panics_on_nan() {
        let mut w = vec![0.1f32; 32 * 16];
        w[7] = f32::NAN;
        let _ = PackedW4Group32Matrix::from_f32(&w, 32, 16);
    }

    #[test]
    #[should_panic(expected = "non-finite weight")]
    fn packed_w4_group32_matrix_from_f32_panics_on_inf() {
        let mut w = vec![0.1f32; 32 * 16];
        w[7] = f32::NEG_INFINITY;
        let _ = PackedW4Group32Matrix::from_f32(&w, 32, 16);
    }

    #[test]
    fn wave40a_w4_same_addr_clone_and_malformed_bounds() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let cfg = V4Config::student_96x2().with_smolgen(true);
        let n = 8usize;
        let a = 5usize;
        let mut rng = SplitMix64::new(40_701);
        let entities: Vec<f32> = (0..n * cfg.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mut mask = vec![1.0f32; n];
        mask[n - 1] = 0.0;
        let pair_codes: Vec<u32> = (0..n * n)
            .map(|k| (k % cfg.pair_lut_entries()) as u32)
            .collect();
        let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
        let actions: Vec<f32> = (0..a * cfg.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let actor_idx: Vec<i16> = (0..a).map(|i| (i % (n - 1)) as i16).collect();
        let target_idx: Vec<i16> = (0..a).map(|i| ((i + 2) % (n - 1)) as i16).collect();
        let sigs: Vec<u64> = (0..n as u64).map(|i| 700 + i).collect();

        let fp_a = CpuV4Net::deterministic_init(cfg, 40_710).expect("fp a");
        let fp_b = CpuV4Net::deterministic_init(cfg, 40_720).expect("fp b");
        let mut bad_w = fp_a.weights().to_vec();
        bad_w[0] = f32::NAN;
        assert!(CpuV4W4Net::from_weights(cfg, bad_w.as_slice()).is_err());

        let mut boxed = Box::new(CpuV4W4Net::from_v4_net(&fp_a));
        let addr = (&*boxed as *const CpuV4W4Net) as usize;
        let mut sc = CpuV4W4Scratch::for_config(&cfg, n, a, 4);
        let mut delta: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n);
        let mut pol = vec![0.0f32; a];
        let mut q = vec![0.0f32; a];

        assert!(!boxed.forward_trunk_cached(3, 4, &entities, &mask, &pair_codes, &goal, &mut sc));
        assert!(boxed.forward_trunk_cached(3, 4, &entities, &mask, &pair_codes, &goal, &mut sc));
        let v_a = boxed.forward_value(&mut sc);
        boxed.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut pol, &mut q);
        boxed.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 4, &sigs, &mut delta, &mut sc);

        // Clone gets a distinct generation.
        let cloned = boxed.as_ref().clone();
        assert_ne!(cloned.model_gen(), boxed.model_gen());
        let _ = boxed.forward_trunk_cached(3, 4, &entities, &mask, &pair_codes, &goal, &mut sc);
        assert!(!cloned.forward_trunk_cached(3, 4, &entities, &mask, &pair_codes, &goal, &mut sc));

        // Same-address replacement (*boxed = net_b) must invalidate TrunkCache & Layer0DeltaCache.
        *boxed = CpuV4W4Net::from_v4_net(&fp_b);
        assert_eq!((&*boxed as *const CpuV4W4Net) as usize, addr);

        let mut fresh_b = CpuV4W4Scratch::for_config(&cfg, n, a, 2);
        let mut pol_ref = vec![0.0f32; a];
        let mut q_ref = vec![0.0f32; a];
        boxed.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut fresh_b);
        let v_b = boxed.forward_value(&mut fresh_b);
        boxed.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut fresh_b, &mut pol_ref, &mut q_ref);
        let h_b = fresh_b.v4.active_tokens().to_vec();
        assert_ne!(v_b.value_unit.to_bits(), v_a.value_unit.to_bits());

        assert!(!boxed.forward_trunk_cached(3, 4, &entities, &mask, &pair_codes, &goal, &mut sc));
        assert_eq!(
            sc.v4.active_tokens().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            h_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(boxed.forward_value(&mut sc).value_unit.to_bits(), v_b.value_unit.to_bits());
        boxed.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut pol, &mut q);
        assert_eq!(
            pol.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            pol_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            q.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            q_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        boxed.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 4, &sigs, &mut delta, &mut sc);
        assert_eq!(
            sc.v4.active_tokens().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            h_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Malformed action/entity lengths panic cleanly.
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
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                boxed.forward_trunk(
                    &entities[..entities.len() - 1],
                    &mask,
                    &pair_codes,
                    &goal,
                    &mut sc,
                );
            }))
            .is_err()
        );
    }

    #[test]
    fn wave41a_w4_rejects_non_finite_remainder_and_f16_scale_overflow() {
        use crate::v4_vnni::save_cbin_v5_compressed;

        let cfg = V4Config::student_96x2().with_smolgen(true);
        let fp = CpuV4Net::deterministic_init(cfg, 41_201).expect("fp init");
        let tmp = std::env::temp_dir().join(format!(
            "cortex_w41a_w4_val_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);

        // 1. Valid .cbin v5 W4Group32 roundtrip stays bit-identical.
        let valid_w4_path = tmp.join("valid_w4.cbin");
        save_cbin_v5_compressed(&valid_w4_path, &cfg, fp.weights(), CbinFormat::W4Group32)
            .expect("save valid v5 w4");
        let valid_bytes = std::fs::read(&valid_w4_path).expect("read valid w4 bytes");
        let loaded_ok = load_cbin_v5_w4_native(&valid_w4_path, Some(cfg.schema_hash))
            .expect("load valid w4 native");
        let direct = CpuV4W4Net::try_from_v4_net(&fp).expect("try_from_v4_net");
        let mut sc_a = CpuV4W4Scratch::for_config(&cfg, 4, 2, 2);
        let mut sc_b = CpuV4W4Scratch::for_config(&cfg, 4, 2, 2);
        let entities = vec![0.25f32; 4 * cfg.entity_dim];
        let mask = vec![1.0f32; 4];
        let pair_codes = vec![0u32; 16];
        let goal = vec![0.1f32; cfg.goal_dim];
        loaded_ok.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_a);
        direct.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut sc_b);
        assert_eq!(
            loaded_ok.forward_value(&mut sc_a).value_unit.to_bits(),
            direct.forward_value(&mut sc_b).value_unit.to_bits()
        );

        // 2. Corrupting any FP32 remainder section in .cbin v5 W4Group32 returns Err(InvalidData).
        let mut cur = std::io::Cursor::new(valid_bytes.as_slice());
        let hdr = read_cbin_v5_compressed_header_from(&mut cur).expect("hdr");
        let rem_off = cur.position() as usize;
        let d = cfg.d_model;
        let d_pol = cfg.d_pol;
        let val_out = cfg.val_out_dim();
        let lh_pb = cfg.n_layers * cfg.n_heads * cfg.pair_buckets;
        let sg_out = 2 * cfg.n_heads;
        let idx_film_b = 2 * lh_pb;
        let idx_l0_norm1 = idx_film_b + cfg.film_out_dim();
        let idx_l0_sg_w = idx_l0_norm1 + 2 * d;
        let idx_final_norm = idx_l0_norm1 + cfg.n_layers * (2 * d + d * sg_out + sg_out);
        let idx_val_fc2_w = idx_final_norm + 2 * d;
        let idx_pol_fc2_b = idx_val_fc2_w + d * val_out + val_out + 3 * d_pol + 2 * d_pol;
        assert_eq!(idx_pol_fc2_b + 2, hdr.fp32_remainder_len as usize);

        let bad_w4_path = tmp.join("corrupt_w4.cbin");
        for f_idx in [
            0usize,
            lh_pb,
            idx_film_b,
            idx_l0_norm1,
            idx_l0_sg_w,
            idx_final_norm,
            idx_val_fc2_w,
            idx_pol_fc2_b,
            idx_pol_fc2_b + 1,
        ] {
            for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut bytes = valid_bytes.clone();
                let off = rem_off + f_idx * 4;
                bytes[off..off + 4].copy_from_slice(&bad_val.to_le_bytes());
                std::fs::write(&bad_w4_path, &bytes).expect("write corrupt w4");
                let err = load_cbin_v5_w4_native(&bad_w4_path, Some(cfg.schema_hash))
                    .expect_err("non-finite v5 W4 FP32 remainder must fail");
                assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            }
        }

        // 3. Finite 1e6f32 FP16 group-scale overflow in fallible W4 constructors & loaders -> Err, 0 panic!
        let valid_part = vec![0.25f32; 32 * 16];
        for bad_slot in 0..4 {
            let mut parts = [
                valid_part.clone(),
                valid_part.clone(),
                valid_part.clone(),
                valid_part.clone(),
            ];
            parts[bad_slot][7] = 1e6f32;
            assert!(
                PackedW4Group32Matrix::try_from_concat4_f32(
                    &parts[0], &parts[1], &parts[2], &parts[3], 32, 16,
                )
                .is_err()
            );
        }
        let mut overflow_w = valid_part.clone();
        overflow_w[3] = 1e6f32;
        assert!(PackedW4Linear::try_from_f32(&overflow_w, &[0.0f32; 16], 32, 16).is_err());
        assert!(PackedW4Linear::try_from_f32(&valid_part, &[f32::NAN; 16], 32, 16).is_err());

        let layout = cfg.layout();
        for &(name, off) in &[
            ("enc_proj", layout.enc_proj.w_off),
            ("film_proj", layout.film_proj.expect("film").w_off),
            ("layer0.qkv", layout.layers[0].qkv.w_off),
            ("layer0.gate_up", layout.layers[0].gate_up.w_off),
            ("val_fc1", layout.val_fc1.w_off),
            ("pol_k", layout.pol_k.w_off),
            ("pol_o", layout.pol_o.w_off),
        ] {
            let mut w = fp.weights().to_vec();
            w[off + 5] = 1e6f32;
            assert!(
                CpuV4W4Net::from_weights(cfg, &w).is_err(),
                "CpuV4W4Net::from_weights must return Err on FP16 scale overflow in {name}"
            );
            let fp_big = CpuV4Net::from_weights(cfg, w).expect("valid FP32 net with 1e6");
            assert!(
                CpuV4W4Net::try_from_v4_net(&fp_big).is_err(),
                "CpuV4W4Net::try_from_v4_net must return Err on FP16 scale overflow in {name}"
            );
            if name == "pol_k" {
                let fp32_path = tmp.join("overflow_fp32_v4.cbin");
                fp_big.save_cbin_v4(&fp32_path).expect("save fp32 v4");
                let err = CpuV4W4Net::load_cbin_v4(&fp32_path, Some(cfg.schema_hash))
                    .expect_err("CpuV4W4Net::load_cbin_v4 must return InvalidData on FP16 scale overflow");
                assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            }
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
