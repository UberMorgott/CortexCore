//! Universal `W8 / u7` SIMD accelerator (`AVX-512 VNNI` -> `AVX-VNNI` -> `AVX2` -> `Scalar`),
//! zero-duplicate-RAM `CpuV4VnniNet`, and compressed `.cbin` v5 (`W8` & `W4Group32`) I/O.
//!
//! Per-token activations are dynamically quantized to `u7` (`0..=127`), guaranteeing
//! `127 * 127 * 2 = 32,258 <= 32,767` so AVX2 `_mm256_maddubs_epi16` (`vpmaddubsw`) NEVER
//! saturates. Every backend produces **bit-exact identical `i32` accumulators** and `f32` outputs.
//!
//! `CpuV4VnniNet` stores ONE single resident weight representation:
//! - Quantized `W8/u7` packed `[O/16, K/4, 16, 4]` panels: `enc_proj`, optional `film_proj`,
//!   all transformer `qkv`/`o_proj`/`gate_up`/`down`, `val_fc1`, `act_proj`, `actor_proj`,
//!   `target_proj`, `pol_k`, `pol_v`, `pol_o`, and `pol_fc1`.
//! - Compact FP32 remainder: norms, final small output heads (`val_fc2`, `pol_fc2`), biases,
//!   optional `smolgen_proj`, and compact 32-bucket `pair_table` (+ `pair_table_dyn`), with the
//!   2,304-entry `PairBias` LUT baked at load time instead of stored on disk.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::config::LAYER_NORM_EPS;
use crate::layer0_delta_cache::Layer0DeltaCache;
use crate::simd::{self, AlignedBuf, SimdTier};
use crate::v4_config::{
    CbinFormat, PairBiasSpec, RMS_NORM_EPS, V4Config, V4WeightLayout, f16_to_f32, f32_to_f16,
    load_cbin_v4, read_cbin_v5_compressed_header_from, v5_compressed_fp32_remainder_len,
    v5_compressed_quant_matrix_count, write_cbin_v5_compressed_header,
};
use crate::v4_cpu::{
    CpuV4Net, CpuV4Scratch, CpuV4Value, PackedSmolgen, PackedV4Weights, V4AdaptiveOutput,
    V4Refinement, V4StateRef, adaptive_outputs_all_finite, blend_half_inplace, decode_v4_value,
    next_batch_chunk_end, next_model_gen,
};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// 64-byte aligned `i8` storage for `[O/16, K/4, 16, 4]` weight panels (zero unsafe alloc).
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
        // SAFETY: Align64I8 is #[repr(C, align(64))] wrapping [i8; 64] with no padding.
        unsafe {
            core::slice::from_raw_parts(self.blocks.as_ptr().cast::<i8>(), self.blocks.len() * 64)
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [i8] {
        // SAFETY: Align64I8 is #[repr(C, align(64))] wrapping [i8; 64] with no padding.
        unsafe {
            core::slice::from_raw_parts_mut(
                self.blocks.as_mut_ptr().cast::<i8>(),
                self.blocks.len() * 64,
            )
        }
    }
}

/// Active `W8 / u7` execution backend detected at runtime (or forced for parity tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VnniBackend {
    Avx512Vnni,
    AvxVnni,
    Avx2,
    Scalar,
}

impl VnniBackend {
    pub const fn name(self) -> &'static str {
        match self {
            VnniBackend::Avx512Vnni => "AVX-512 VNNI W8/u7",
            VnniBackend::AvxVnni => "AVX-VNNI W8/u7",
            VnniBackend::Avx2 => "AVX2 W8/u7",
            VnniBackend::Scalar => "Scalar W8/u7",
        }
    }

    /// Returns `true` if the host CPU supports this `W8/u7` backend.
    #[inline]
    pub fn is_supported_on_host(self) -> bool {
        match self {
            VnniBackend::Avx512Vnni => has_avx512_vnni(),
            VnniBackend::AvxVnni => has_avx_vnni(),
            VnniBackend::Avx2 => has_avx2_u7(),
            VnniBackend::Scalar => true,
        }
    }

    #[inline]
    pub(crate) fn assert_supported(self) {
        assert!(
            self.is_supported_on_host(),
            "requested VnniBackend::{self:?} is not supported on this CPU"
        );
    }
}

/// Maximum input dimension guaranteed never to overflow `i32` in `W8/u7` VNNI dot products:
/// `floor(i32::MAX / (127 * 127)) = 133_144`.
pub(crate) const MAX_SAFE_W8_IN_DIM: usize = crate::simd::w8_w4_nnz::MAX_SAFE_W8_IN_DIM;

/// Returns `true` if a raw FP32 weight's symmetric W4 group scale (`|v| / 7.0`) overflows IEEE-754
/// FP16 (`> 65504.0` or rounds to non-finite `f16`). Shared by native W4 packing and `.cbin` export.
#[inline]
pub(crate) fn w4_raw_scale_overflows_f16(v: f32) -> bool {
    let raw = v.abs() / 7.0;
    !raw.is_finite() || raw > 65_504.0 || !f16_to_f32(f32_to_f16(raw)).is_finite()
}

/// Returns `true` if the current CPU supports `avx512f + avx512bw + avx512vl + avx512vnni + avx2 + fma`.
#[inline]
pub fn has_avx512_vnni() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        true
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512vnni",
            target_feature = "avx2",
            target_feature = "fma"
        ))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` if the current CPU supports 256-bit VEX `avx2 + fma + avxvnni`.
#[inline]
pub fn has_avx_vnni() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "avxvnni"
    ))]
    {
        true
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(all(
            target_feature = "avx2",
            target_feature = "fma",
            target_feature = "avxvnni"
        ))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("avxvnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` if the current CPU supports `avx2 + fma` for the zero-saturation `u7` kernel.
#[inline]
pub fn has_avx2_u7() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        true
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "fma"))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Detects the fastest safe `W8 / u7` backend for the current CPU without `SIGILL`.
#[inline]
pub fn active_vnni_backend() -> VnniBackend {
    if has_avx512_vnni() {
        VnniBackend::Avx512Vnni
    } else if has_avx_vnni() {
        VnniBackend::AvxVnni
    } else if has_avx2_u7() {
        VnniBackend::Avx2
    } else {
        VnniBackend::Scalar
    }
}

/// Symmetric per-output-channel `i8` (`-127..=127`) weight matrix packed as `[O/16, K/4, 16, 4]`.
#[derive(Debug, Clone)]
pub(crate) struct PackedI8Matrix {
    pub(crate) d_in: usize,
    pub(crate) d_out: usize,
    pub(crate) k_pad4: usize,
    pub(crate) o_pad16: usize,
    weights: AlignedI8Buf,
    w_scale: AlignedBuf,
    /// Precomputed `w_scale[o] * sum_{k=0..K-1}(W_q[k, o])` for zero-point correction:
    /// `x_min * w_sum_scaled[o] == -zp * x_scale * w_scale[o] * sum_k(W_q[k, o])`.
    w_sum_scaled: AlignedBuf,
}

impl PackedI8Matrix {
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

    /// Zero-allocation preflight validating `d_in <= MAX_SAFE_W8_IN_DIM`, exact length, finite
    /// weights, and finite `w_sum_scaled` for every output channel before any allocation or mutation.
    pub(crate) fn preflight_f32(
        src: &[f32],
        d_in: usize,
        d_out: usize,
    ) -> Result<(), &'static str> {
        if d_in > MAX_SAFE_W8_IN_DIM {
            return Err(
                "PackedI8Matrix: in_dim exceeds MAX_SAFE_W8_IN_DIM (133144) for overflow-free i32 VNNI accumulation",
            );
        }
        if d_in.checked_mul(d_out) != Some(src.len()) {
            return Err("PackedI8Matrix: weight slice length mismatch");
        }
        if src.iter().any(|v| !v.is_finite()) {
            return Err("PackedI8Matrix: non-finite weight (NaN or Inf)");
        }
        for o in 0..d_out {
            let mut max_abs = 0.0f32;
            for k in 0..d_in {
                let a = src[k * d_out + o].abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs > 1e-12 {
                let scale = max_abs / 127.0;
                if !scale.is_finite() {
                    return Err("PackedI8Matrix: non-finite scale");
                }
                // Fast bound: only compute exact `col_sum` when `d_in * 127 * scale` could overflow f32.
                if !((d_in as f32) * 127.0 * scale).is_finite() {
                    let inv_scale = 127.0 / max_abs;
                    let mut col_sum = 0i32;
                    for k in 0..d_in {
                        let q = (src[k * d_out + o] * inv_scale)
                            .round_ties_even()
                            .clamp(-127.0, 127.0) as i8;
                        col_sum += q as i32;
                    }
                    if !((col_sum as f32) * scale).is_finite() {
                        return Err(
                            "PackedI8Matrix: non-finite w_sum_scaled (weight magnitude overflow)",
                        );
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn try_from_f32(
        src: &[f32],
        d_in: usize,
        d_out: usize,
    ) -> Result<Self, &'static str> {
        Self::preflight_f32(src, d_in, d_out)?;
        let mut mat = Self::alloc(d_in, d_out);
        mat.try_update_from_f32(src)?;
        Ok(mat)
    }

    pub(crate) fn from_f32(src: &[f32], d_in: usize, d_out: usize) -> Self {
        Self::try_from_f32(src, d_in, d_out).unwrap_or_else(|err| {
            panic!("PackedI8Matrix::from_f32 (d_in={d_in}, d_out={d_out}): {err}")
        })
    }

    /// Re-quantizes and repacks `[d_in, d_out]` FP32 weights in-place with **0 heap allocations**,
    /// returning `Err` without mutating `self` if `d_in > MAX_SAFE_W8_IN_DIM`, any weight is
    /// `NaN`/`Inf`, or `w_sum_scaled` overflows `f32`.
    pub(crate) fn try_update_from_f32(&mut self, src: &[f32]) -> Result<(), &'static str> {
        Self::preflight_f32(src, self.d_in, self.d_out)?;
        let d_in = self.d_in;
        let d_out = self.d_out;
        let k_groups = self.k_pad4 / 4;

        let dst_w = self.weights.as_mut_slice();
        dst_w.fill(0);
        let scales = self.w_scale.as_mut_slice();
        scales.fill(0.0);
        let sums_scaled = self.w_sum_scaled.as_mut_slice();
        sums_scaled.fill(0.0);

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
                let kg = k / 4;
                let kb = k % 4;
                dst_w[block_base + (kg * 16 + lane) * 4 + kb] = q;
            }
            let sum_scaled = (col_sum as f32) * scale;
            debug_assert!(sum_scaled.is_finite());
            sums_scaled[o] = sum_scaled;
        }
        Ok(())
    }

    /// Re-quantizes and repacks `[d_in, d_out]` FP32 weights in-place with **0 heap allocations**.
    /// Panics with a diagnostic if any weight is `NaN`/`Inf`, `d_in > MAX_SAFE_W8_IN_DIM`, or
    /// `w_sum_scaled` overflows `f32`.
    pub(crate) fn update_from_f32(&mut self, src: &[f32]) {
        self.try_update_from_f32(src).unwrap_or_else(|err| {
            panic!(
                "PackedI8Matrix::update_from_f32 (d_in={}, d_out={}): {err}",
                self.d_in, self.d_out
            )
        });
    }

    pub(crate) fn try_from_concat4_f32(
        s0: &[f32],
        s1: &[f32],
        s2: &[f32],
        s3: &[f32],
        d_in: usize,
        d_out_part: usize,
    ) -> Result<Self, &'static str> {
        for src in [s0, s1, s2, s3] {
            Self::preflight_f32(src, d_in, d_out_part)?;
        }
        let mut mat = Self::alloc(d_in, 4 * d_out_part);
        mat.try_update_concat4_from_f32(s0, s1, s2, s3, d_out_part)?;
        Ok(mat)
    }

    pub(crate) fn from_concat4_f32(
        s0: &[f32],
        s1: &[f32],
        s2: &[f32],
        s3: &[f32],
        d_in: usize,
        d_out_part: usize,
    ) -> Self {
        Self::try_from_concat4_f32(s0, s1, s2, s3, d_in, d_out_part).unwrap_or_else(|err| {
            panic!(
                "PackedI8Matrix::from_concat4_f32 (d_in={d_in}, d_out_part={d_out_part}): {err}"
            )
        })
    }

    fn try_update_concat4_from_f32(
        &mut self,
        s0: &[f32],
        s1: &[f32],
        s2: &[f32],
        s3: &[f32],
        d_out_part: usize,
    ) -> Result<(), &'static str> {
        debug_assert_eq!(d_out_part % 16, 0);
        debug_assert_eq!(self.d_out, 4 * d_out_part);
        let d_in = self.d_in;
        for src in [s0, s1, s2, s3] {
            Self::preflight_f32(src, d_in, d_out_part)?;
        }
        let k_groups = self.k_pad4 / 4;
        let dst_w = self.weights.as_mut_slice();
        dst_w.fill(0);
        let scales = self.w_scale.as_mut_slice();
        scales.fill(0.0);
        let sums_scaled = self.w_sum_scaled.as_mut_slice();
        sums_scaled.fill(0.0);

        for (part_idx, src) in [s0, s1, s2, s3].iter().enumerate() {
            let o_base = part_idx * d_out_part;
            for ol in 0..d_out_part {
                let mut max_abs = 0.0f32;
                for k in 0..d_in {
                    let a = src[k * d_out_part + ol].abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let (scale, inv_scale) = if max_abs > 1e-12 {
                    (max_abs / 127.0, 127.0 / max_abs)
                } else {
                    (0.0, 0.0)
                };
                let o = o_base + ol;
                scales[o] = scale;

                let ob = o / 16;
                let lane = o % 16;
                let block_base = ob * k_groups * 64;
                let mut col_sum = 0i32;

                for k in 0..d_in {
                    let q = (src[k * d_out_part + ol] * inv_scale)
                        .round_ties_even()
                        .clamp(-127.0, 127.0) as i8;
                    col_sum += q as i32;
                    dst_w[block_base + ((k / 4) * 16 + lane) * 4 + (k % 4)] = q;
                }
                let sum_scaled = (col_sum as f32) * scale;
                debug_assert!(sum_scaled.is_finite());
                sums_scaled[o] = sum_scaled;
            }
        }
        Ok(())
    }

    fn update_concat4_from_f32(
        &mut self,
        s0: &[f32],
        s1: &[f32],
        s2: &[f32],
        s3: &[f32],
        d_out_part: usize,
    ) {
        self.try_update_concat4_from_f32(s0, s1, s2, s3, d_out_part)
            .unwrap_or_else(|err| {
                panic!(
                    "PackedI8Matrix::update_concat4_from_f32 (d_in={}, d_out_part={d_out_part}): {err}",
                    self.d_in
                )
            });
    }

    fn concat4(m0: &Self, m1: &Self, m2: &Self, m3: &Self) -> Self {
        let d_in = m0.d_in;
        let d_part = m0.d_out;
        debug_assert_eq!(d_part % 16, 0);
        let mut out = Self::alloc(d_in, 4 * d_part);
        let part_w_len = m0.o_pad16 * m0.k_pad4;
        let dst_w = out.weights.as_mut_slice();
        let dst_s = out.w_scale.as_mut_slice();
        let dst_c = out.w_sum_scaled.as_mut_slice();
        for (i, m) in [m0, m1, m2, m3].iter().enumerate() {
            debug_assert_eq!(m.d_in, d_in);
            debug_assert_eq!(m.d_out, d_part);
            dst_w[i * part_w_len..(i + 1) * part_w_len]
                .copy_from_slice(&m.weights.as_slice()[..part_w_len]);
            dst_s[i * d_part..(i + 1) * d_part].copy_from_slice(&m.w_scale.as_slice()[..d_part]);
            dst_c[i * d_part..(i + 1) * d_part]
                .copy_from_slice(&m.w_sum_scaled.as_slice()[..d_part]);
        }
        out
    }

    /// Resident heap bytes held by this packed matrix (weights + scales + zp-correction).
    #[inline]
    pub(crate) fn resident_bytes(&self) -> usize {
        self.weights.as_slice().len()
            + (self.w_scale.as_slice().len() + self.w_sum_scaled.as_slice().len()) * 4
    }

    #[inline]
    pub(crate) fn w_scale_slice(&self) -> &[f32] {
        &self.w_scale.as_slice()[..self.d_out]
    }

    /// Writes `d_out` `f32` scales followed by `[d_out, d_in]` column-major `i8` weights.
    pub(crate) fn write_w8<W: Write>(&self, w: &mut W) -> io::Result<()> {
        self.write_w8_cols(w, 0, self.d_out)
    }

    fn write_w8_cols<W: Write>(&self, w: &mut W, o_start: usize, o_len: usize) -> io::Result<()> {
        let scales = self.w_scale.as_slice();
        for &s in &scales[o_start..o_start + o_len] {
            w.write_all(&s.to_le_bytes())?;
        }
        let k_groups = self.k_pad4 / 4;
        let w_bytes = self.weights.as_slice();
        let mut col = vec![0u8; self.d_in];
        for o in o_start..o_start + o_len {
            let block_base = (o / 16) * k_groups * 64;
            let lane = o % 16;
            for (k, dst) in col.iter_mut().enumerate() {
                let kg = k / 4;
                let kb = k % 4;
                *dst = w_bytes[block_base + (kg * 16 + lane) * 4 + kb] as u8;
            }
            w.write_all(&col)?;
        }
        Ok(())
    }

    /// Reads `W8` (`d_out` `f32` scales + `[d_out, d_in]` `i8`) straight into packed panels.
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
                let kg = k / 4;
                let kb = k % 4;
                dst_w[block_base + (kg * 16 + lane) * 4 + kb] = q;
            }
            let ws_sum = (col_sum as f32) * scales[o];
            if !ws_sum.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("non-finite W8 w_sum_scaled at channel {o}"),
                ));
            }
            sums_scaled[o] = ws_sum;
        }
        Ok(mat)
    }

    /// Preflights packed `W8` columns before `File::create` for `W4Group32` export so overflowing
    /// scales fail without truncating the destination checkpoint.
    fn preflight_w4_cols_from_packed(&self, o_start: usize, o_len: usize) -> io::Result<()> {
        let d_in = self.d_in;
        let k_groups = self.k_pad4 / 4;
        let w_bytes = self.weights.as_slice();
        let w_scales = self.w_scale.as_slice();
        for ol in 0..o_len {
            let o = o_start + ol;
            let ws = w_scales[o];
            let block_base = (o / 16) * k_groups * 64;
            let lane = o % 16;
            for k in 0..d_in {
                let v = (w_bytes[block_base + ((k / 4) * 16 + lane) * 4 + (k % 4)] as f32) * ws;
                if !v.is_finite() || w4_raw_scale_overflows_f16(v) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "write_w4_group32_cols_from_packed: weight overflows FP16 group scale at out={o}, k={k}"
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Writes `W4Group32` directly from a row-major `[d_in, d_out]` FP32 slice:
    /// `d_out * ceil(d_in / 32)` IEEE-754 `f16` (`u16`) scales + `d_out * ceil(d_in / 2)` packed nibbles.
    fn write_w4_group32_from_f32<W: Write>(
        src: &[f32],
        d_in: usize,
        d_out: usize,
        w: &mut W,
    ) -> io::Result<()> {
        debug_assert_eq!(src.len(), d_in * d_out);
        if src.iter().any(|&v| !v.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("write_w4_group32_from_f32: non-finite weight (NaN or Inf) in [{d_in}x{d_out}]"),
            ));
        }
        if src.iter().any(|&v| w4_raw_scale_overflows_f16(v)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("write_w4_group32_from_f32: weight overflows FP16 group scale in [{d_in}x{d_out}]"),
            ));
        }
        let n_groups = d_in.div_ceil(32);
        let packed_col_bytes = d_in.div_ceil(2);
        let mut scales_h = vec![0u16; d_out * n_groups];
        let mut packed = vec![0u8; d_out * packed_col_bytes];

        for o in 0..d_out {
            let s_row = &mut scales_h[o * n_groups..(o + 1) * n_groups];
            let p_row = &mut packed[o * packed_col_bytes..(o + 1) * packed_col_bytes];
            for (g, s_slot) in s_row.iter_mut().enumerate() {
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
                if raw_scale > 65_504.0 || !eff_scale.is_finite() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "write_w4_group32_cols_from_packed: weight overflows FP16 group scale at out={o}, group={g}"
                        ),
                    ));
                }
                *s_slot = sh;
                let inv_scale = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };

                let mut k = k0;
                while k < k1 {
                    let q0 = (src[k * d_out + o] * inv_scale)
                        .round_ties_even()
                        .clamp(-7.0, 7.0) as i8;
                    let q1 = if k + 1 < k1 {
                        (src[(k + 1) * d_out + o] * inv_scale)
                            .round_ties_even()
                            .clamp(-7.0, 7.0) as i8
                    } else {
                        0i8
                    };
                    let n0 = (q0 + 7) as u8;
                    let n1 = (q1 + 7) as u8;
                    p_row[k / 2] = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
                    k += 2;
                }
            }
        }

        for &sh in &scales_h {
            w.write_all(&sh.to_le_bytes())?;
        }
        w.write_all(&packed)?;
        Ok(())
    }

    /// Writes `W4Group32` from an already-packed `W8` matrix by dequantizing one channel at a time.
    fn write_w4_group32_from_packed<W: Write>(&self, w: &mut W) -> io::Result<()> {
        self.write_w4_group32_cols_from_packed(w, 0, self.d_out)
    }

    fn write_w4_group32_cols_from_packed<W: Write>(
        &self,
        w: &mut W,
        o_start: usize,
        o_len: usize,
    ) -> io::Result<()> {
        let d_in = self.d_in;
        let k_groups = self.k_pad4 / 4;
        let n_groups = d_in.div_ceil(32);
        let packed_col_bytes = d_in.div_ceil(2);
        let w_bytes = self.weights.as_slice();
        let w_scales = self.w_scale.as_slice();

        let mut scales_h = vec![0u16; o_len * n_groups];
        let mut packed = vec![0u8; o_len * packed_col_bytes];
        let mut col_f32 = vec![0.0f32; d_in];

        for ol in 0..o_len {
            let o = o_start + ol;
            let ws = w_scales[o];
            let block_base = (o / 16) * k_groups * 64;
            let lane = o % 16;
            for (k, dst) in col_f32.iter_mut().enumerate() {
                *dst = (w_bytes[block_base + ((k / 4) * 16 + lane) * 4 + (k % 4)] as f32) * ws;
            }

            let s_row = &mut scales_h[ol * n_groups..(ol + 1) * n_groups];
            let p_row = &mut packed[ol * packed_col_bytes..(ol + 1) * packed_col_bytes];
            for (g, s_slot) in s_row.iter_mut().enumerate() {
                let k0 = g * 32;
                let k1 = (k0 + 32).min(d_in);
                let mut max_abs = 0.0f32;
                for &v in &col_f32[k0..k1] {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let raw_scale = if max_abs > 1e-12 { max_abs / 7.0 } else { 0.0 };
                let sh = f32_to_f16(raw_scale);
                let eff_scale = f16_to_f32(sh);
                if raw_scale > 65_504.0 || !eff_scale.is_finite() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "write_w4_group32_cols_from_packed: weight overflows FP16 group scale at out={o}, group={g}"
                        ),
                    ));
                }
                *s_slot = sh;
                let inv_scale = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };

                let mut k = k0;
                while k < k1 {
                    let q0 = (col_f32[k] * inv_scale)
                        .round_ties_even()
                        .clamp(-7.0, 7.0) as i8;
                    let q1 = if k + 1 < k1 {
                        (col_f32[k + 1] * inv_scale)
                            .round_ties_even()
                            .clamp(-7.0, 7.0) as i8
                    } else {
                        0i8
                    };
                    p_row[k / 2] = (((q0 + 7) as u8) & 0x0F) | ((((q1 + 7) as u8) & 0x0F) << 4);
                    k += 2;
                }
            }
        }

        for &sh in &scales_h {
            w.write_all(&sh.to_le_bytes())?;
        }
        w.write_all(&packed)?;
        Ok(())
    }

    /// Reads `W4Group32` from disk and unpacks straight into `W8/u7` packed `[O/16, K/4, 16, 4]`
    /// runtime panels (no slow W4 runtime kernels; zero intermediate full matrix).
    fn read_w4_group32<R: Read>(r: &mut R, d_in: usize, d_out: usize) -> io::Result<Self> {
        if d_in > MAX_SAFE_W8_IN_DIM {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "W4Group32 in_dim {d_in} exceeds MAX_SAFE_W8_IN_DIM ({MAX_SAFE_W8_IN_DIM}) for overflow-free i32 VNNI accumulation"
                ),
            ));
        }
        let mut mat = Self::alloc(d_in, d_out);
        let n_groups = d_in.div_ceil(32);
        let packed_col_bytes = d_in.div_ceil(2);

        let mut raw_scales = vec![0u8; d_out * n_groups * 2];
        r.read_exact(&mut raw_scales)?;
        let mut raw_packed = vec![0u8; d_out * packed_col_bytes];
        r.read_exact(&mut raw_packed)?;

        let k_groups = mat.k_pad4 / 4;
        let dst_w = mat.weights.as_mut_slice();
        let scales = mat.w_scale.as_mut_slice();
        let sums_scaled = mat.w_sum_scaled.as_mut_slice();

        let mut col_f32 = vec![0.0f32; d_in];
        let mut g_scales = vec![0.0f32; n_groups];

        for o in 0..d_out {
            let s_off = o * n_groups * 2;
            for g in 0..n_groups {
                let lo = raw_scales[s_off + g * 2];
                let hi = raw_scales[s_off + g * 2 + 1];
                let sh = u16::from_le_bytes([lo, hi]);
                let sc = f16_to_f32(sh);
                if !sc.is_finite() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "non-finite W4Group32 f16 scale (bits=0x{sh:04x}) at out={o}, group={g}"
                        ),
                    ));
                }
                g_scales[g] = sc;
            }

            let p_row = &raw_packed[o * packed_col_bytes..(o + 1) * packed_col_bytes];
            let mut max_abs = 0.0f32;
            for (k, dst) in col_f32.iter_mut().enumerate() {
                let byte = p_row[k / 2];
                let nib = if (k & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                if nib > 14 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid W4Group32 nibble value {nib} > 14"),
                    ));
                }
                let q4 = (nib as i8) - 7;
                let v = (q4 as f32) * g_scales[k / 32];
                *dst = v;
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }

            let (w8_scale, inv_w8_scale) = if max_abs > 1e-12 {
                (max_abs / 127.0, 127.0 / max_abs)
            } else {
                (0.0, 0.0)
            };
            scales[o] = w8_scale;

            let block_base = (o / 16) * k_groups * 64;
            let lane = o % 16;
            let mut col_sum = 0i32;
            for (k, &v) in col_f32.iter().enumerate() {
                let q8 = (v * inv_w8_scale)
                    .round_ties_even()
                    .clamp(-127.0, 127.0) as i8;
                col_sum += q8 as i32;
                dst_w[block_base + ((k / 4) * 16 + lane) * 4 + (k % 4)] = q8;
            }
            let ws_sum = (col_sum as f32) * w8_scale;
            if !ws_sum.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("non-finite W4->W8 w_sum_scaled at channel {o}"),
                ));
            }
            sums_scaled[o] = ws_sum;
        }
        Ok(mat)
    }
}

/// Quantized `W8/u7` linear layer with exact FP32 bias vector.
#[derive(Debug, Clone)]
pub(crate) struct PackedI8Linear {
    pub(crate) w: PackedI8Matrix,
    pub(crate) b: AlignedBuf,
}

impl PackedI8Linear {
    pub(crate) fn try_from_f32(
        w_src: &[f32],
        b_src: &[f32],
        d_in: usize,
        d_out: usize,
    ) -> Result<Self, &'static str> {
        Ok(Self {
            w: PackedI8Matrix::try_from_f32(w_src, d_in, d_out)?,
            b: AlignedBuf::from_slice_padded(b_src),
        })
    }

    pub(crate) fn from_f32(w_src: &[f32], b_src: &[f32], d_in: usize, d_out: usize) -> Self {
        Self::try_from_f32(w_src, b_src, d_in, d_out).unwrap_or_else(|err| {
            panic!("PackedI8Linear::from_f32 (d_in={d_in}, d_out={d_out}): {err}")
        })
    }

    fn update_from_f32(&mut self, w_src: &[f32], b_src: &[f32]) {
        self.w.update_from_f32(w_src);
        self.b.copy_from_slice_padded(b_src);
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

/// Cold overflow-safe `u7` quantization for extreme finite spans (`max - min > f32::MAX`),
/// shared by all backends for 0-ULP bit-exact parity.
#[cold]
#[inline(never)]
unsafe fn quantize_row_u7_wide_range(
    d_in: usize,
    k_pad4: usize,
    xp: *const f32,
    x_min: f32,
    inv_scale: f32,
    dp: *mut u8,
) {
    let min_scaled = x_min * inv_scale;
    unsafe {
        for i in 0..d_in {
            let q = ((*xp.add(i) * inv_scale) - min_scaled)
                .round_ties_even()
                .clamp(0.0, 127.0) as u8;
            *dp.add(i) = q;
        }
        if k_pad4 > d_in {
            core::ptr::write_bytes(dp.add(d_in), 0, k_pad4 - d_in);
        }
    }
}

/// Quantizes a single FP32 row `row_f32[..d_in]` into `out_u7[..k_pad4]` (`0..=127`) using
/// precomputed row extrema `(min, max)`. Bit-exact across all `VnniBackend`s and identical to
/// `quantize_activations_u7`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn quantize_row_u7_with_extrema(
    backend: VnniBackend,
    d_in: usize,
    k_pad4: usize,
    row_f32: &[f32],
    min: f32,
    max: f32,
    out_u7: &mut [u8],
    scale_out: &mut f32,
    min_out: &mut f32,
) {
    debug_assert!(row_f32.len() >= d_in);
    debug_assert!(out_u7.len() >= k_pad4);
    let (scale, x_min, inv_scale) = prepare_u7_quant(min, max);
    *scale_out = scale;
    *min_out = x_min;
    if inv_scale == 0.0 {
        out_u7[..k_pad4].fill(0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match backend {
        VnniBackend::Avx512Vnni => unsafe {
            avx512_vnni::quantize_row_u7_known_scale(
                d_in,
                k_pad4,
                row_f32.as_ptr(),
                x_min,
                inv_scale,
                out_u7.as_mut_ptr(),
            )
        },
        VnniBackend::AvxVnni | VnniBackend::Avx2 => unsafe {
            avx2_u7::quantize_row_u7_known_scale(
                d_in,
                k_pad4,
                row_f32.as_ptr(),
                x_min,
                inv_scale,
                out_u7.as_mut_ptr(),
            )
        },
        VnniBackend::Scalar => scalar_u7::quantize_row_u7_known_scale(
            d_in,
            k_pad4,
            row_f32,
            x_min,
            inv_scale,
            out_u7,
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = backend;
        scalar_u7::quantize_row_u7_known_scale(d_in, k_pad4, row_f32, x_min, inv_scale, out_u7);
    }
}

/// Batched L1-fused RMSNorm -> `u7` quantization over `n` rows (`d % 16 == 0`), dispatching ONCE
/// on `(fp32_tier, backend)` with 100% bit-exactness across all `VnniBackend`s for the same `fp32_tier`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rms_norm_batch_u7(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d: usize,
    d_pad4: usize,
    x: &[f32],
    gamma: &[f32],
    eps: f32,
    row_buf: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
) {
    debug_assert_eq!(d % 16, 0);
    debug_assert!(x.len() >= n * d && gamma.len() >= d && row_buf.len() >= d);
    debug_assert!(out_u7.len() >= n * d_pad4 && out_scales.len() >= n && out_mins.len() >= n);
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match (tier, backend) {
        (SimdTier::Avx512, VnniBackend::Avx512Vnni) => unsafe {
            let null = core::ptr::null();
            match d {
                96 => fused_u7_batch::avx512_vnni_rms_norm_reg::<6, false>(
                    n, d_pad4, x, gamma, null, null, eps, out_u7, out_scales, out_mins,
                ),
                128 => fused_u7_batch::avx512_vnni_rms_norm_reg::<8, false>(
                    n, d_pad4, x, gamma, null, null, eps, out_u7, out_scales, out_mins,
                ),
                192 => fused_u7_batch::avx512_vnni_rms_norm_reg::<12, false>(
                    n, d_pad4, x, gamma, null, null, eps, out_u7, out_scales, out_mins,
                ),
                _ => fused_u7_batch::avx512_vnni_rms_norm(
                    n, d, d_pad4, x, gamma, eps, row_buf, out_u7, out_scales, out_mins,
                ),
            }
        },
        (SimdTier::Avx512, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            fused_u7_batch::avx512_avx2_rms_norm(
                n, d, d_pad4, x, gamma, eps, row_buf, out_u7, out_scales, out_mins,
            )
        },
        (SimdTier::Avx2, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            fused_u7_batch::avx2_avx2_rms_norm(
                n, d, d_pad4, x, gamma, eps, row_buf, out_u7, out_scales, out_mins,
            )
        },
        (SimdTier::Scalar, VnniBackend::Scalar) => {
            for i in 0..n {
                let (mn, mx) = simd::scalar::rms_norm_row_with_minmax(
                    &x[i * d..(i + 1) * d],
                    gamma,
                    eps,
                    row_buf,
                );
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                let dst = &mut out_u7[i * d_pad4..(i + 1) * d_pad4];
                if inv_scale == 0.0 {
                    dst.fill(0);
                } else {
                    scalar_u7::quantize_row_u7_known_scale(d, d_pad4, row_buf, x_min, inv_scale, dst);
                }
            }
        }
        _ => {
            for i in 0..n {
                let (mn, mx) = simd::rms_norm_row_with_minmax(
                    tier,
                    &x[i * d..(i + 1) * d],
                    gamma,
                    eps,
                    row_buf,
                );
                quantize_row_u7_with_extrema(
                    backend,
                    d,
                    d_pad4,
                    row_buf,
                    mn,
                    mx,
                    &mut out_u7[i * d_pad4..(i + 1) * d_pad4],
                    &mut out_scales[i],
                    &mut out_mins[i],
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
            let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
            out_scales[i] = scale;
            out_mins[i] = x_min;
            let dst = &mut out_u7[i * d_pad4..(i + 1) * d_pad4];
            if inv_scale == 0.0 {
                dst.fill(0);
            } else {
                scalar_u7::quantize_row_u7_known_scale(d, d_pad4, row_buf, x_min, inv_scale, dst);
            }
        }
    }
}

/// Batched L1-fused RMSNorm + FiLM -> `u7` quantization over `n` rows (`d % 16 == 0`), dispatching
/// ONCE on `(fp32_tier, backend)` with 100% bit-exactness across all `VnniBackend`s.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rms_norm_film_batch_u7(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d: usize,
    d_pad4: usize,
    x: &[f32],
    gamma: &[f32],
    film_g: &[f32],
    film_b: &[f32],
    eps: f32,
    row_buf: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
) {
    debug_assert_eq!(d % 16, 0);
    debug_assert!(
        x.len() >= n * d
            && gamma.len() >= d
            && film_g.len() >= d
            && film_b.len() >= d
            && row_buf.len() >= d
    );
    debug_assert!(out_u7.len() >= n * d_pad4 && out_scales.len() >= n && out_mins.len() >= n);
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match (tier, backend) {
        (SimdTier::Avx512, VnniBackend::Avx512Vnni) => unsafe {
            let fgp = film_g.as_ptr();
            let fbp = film_b.as_ptr();
            match d {
                96 => fused_u7_batch::avx512_vnni_rms_norm_reg::<6, true>(
                    n, d_pad4, x, gamma, fgp, fbp, eps, out_u7, out_scales, out_mins,
                ),
                128 => fused_u7_batch::avx512_vnni_rms_norm_reg::<8, true>(
                    n, d_pad4, x, gamma, fgp, fbp, eps, out_u7, out_scales, out_mins,
                ),
                192 => fused_u7_batch::avx512_vnni_rms_norm_reg::<12, true>(
                    n, d_pad4, x, gamma, fgp, fbp, eps, out_u7, out_scales, out_mins,
                ),
                _ => fused_u7_batch::avx512_vnni_rms_norm_film(
                    n, d, d_pad4, x, gamma, film_g, film_b, eps, row_buf, out_u7, out_scales,
                    out_mins,
                ),
            }
        },
        (SimdTier::Avx512, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            fused_u7_batch::avx512_avx2_rms_norm_film(
                n, d, d_pad4, x, gamma, film_g, film_b, eps, row_buf, out_u7, out_scales, out_mins,
            )
        },
        (SimdTier::Avx2, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            fused_u7_batch::avx2_avx2_rms_norm_film(
                n, d, d_pad4, x, gamma, film_g, film_b, eps, row_buf, out_u7, out_scales, out_mins,
            )
        },
        (SimdTier::Scalar, VnniBackend::Scalar) => {
            for i in 0..n {
                let (mn, mx) = simd::scalar::rms_norm_film_row_with_minmax(
                    &x[i * d..(i + 1) * d],
                    gamma,
                    film_g,
                    film_b,
                    eps,
                    row_buf,
                );
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                let dst = &mut out_u7[i * d_pad4..(i + 1) * d_pad4];
                if inv_scale == 0.0 {
                    dst.fill(0);
                } else {
                    scalar_u7::quantize_row_u7_known_scale(d, d_pad4, row_buf, x_min, inv_scale, dst);
                }
            }
        }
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
                quantize_row_u7_with_extrema(
                    backend,
                    d,
                    d_pad4,
                    row_buf,
                    mn,
                    mx,
                    &mut out_u7[i * d_pad4..(i + 1) * d_pad4],
                    &mut out_scales[i],
                    &mut out_mins[i],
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
            let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
            out_scales[i] = scale;
            out_mins[i] = x_min;
            let dst = &mut out_u7[i * d_pad4..(i + 1) * d_pad4];
            if inv_scale == 0.0 {
                dst.fill(0);
            } else {
                scalar_u7::quantize_row_u7_known_scale(d, d_pad4, row_buf, x_min, inv_scale, dst);
            }
        }
    }
}

/// L1D-tiled (`16` rows = `12 KiB` @ `d=192`, 100% resident even under 2-way SMT) batched RMSNorm
/// producing BOTH exact FP32 `out_fp32[n, d]` (for FP32 MoE routers) AND quantized `u7`
/// `(out_u7[n, d_pad4], out_scales[n], out_mins[n])` (for W8/u7 MoE experts).
///
/// Tiling keeps `out_fp32` hot in L1D for quantization while preserving short independent inner
/// loops so Zen-5's ROB overlaps `vsqrtss`/`vdivss` across multiple rows (1.3–1.4× faster than a
/// single-row register-resident norm+quant loop, which serializes both horizontal reductions and
/// triggers LICM gamma stack-copies). **0 ULP bit-exact** across all 4 `VnniBackend`s and vs
/// `simd::rms_norm_batch_into` + `quantize_activations_u7`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rms_norm_batch_fp32_and_u7(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d: usize,
    d_pad4: usize,
    x: &[f32],
    gamma: &[f32],
    eps: f32,
    out_fp32: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
) {
    debug_assert_eq!(d % 16, 0);
    debug_assert!(x.len() >= n * d && gamma.len() >= d && out_fp32.len() >= n * d);
    debug_assert!(out_u7.len() >= n * d_pad4 && out_scales.len() >= n && out_mins.len() >= n);
    if n == 0 {
        return;
    }
    if d_pad4 == d.div_ceil(4) * 4 {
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
            quantize_activations_u7(
                backend,
                take,
                d,
                fp,
                &mut out_u7[off * d_pad4..(off + take) * d_pad4],
                &mut out_scales[off..off + take],
                &mut out_mins[off..off + take],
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
        quantize_row_u7_with_extrema(
            backend,
            d,
            d_pad4,
            row_dst,
            mn,
            mx,
            &mut out_u7[i * d_pad4..(i + 1) * d_pad4],
            &mut out_scales[i],
            &mut out_mins[i],
        );
    }
}

/// L1D-tiled (`16` rows = `12 KiB` @ `d=192`) batched RMSNorm + FiLM producing BOTH exact FP32
/// `out_fp32[n, d]` (for FP32 MoE routers) AND quantized `u7` `(out_u7[n, d_pad4], out_scales[n],
/// out_mins[n])`. **0 ULP bit-exact** across all 4 `VnniBackend`s and vs
/// `simd::rms_norm_film_batch_into` + `quantize_activations_u7`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn rms_norm_film_batch_fp32_and_u7(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d: usize,
    d_pad4: usize,
    x: &[f32],
    gamma: &[f32],
    film_g: &[f32],
    film_b: &[f32],
    eps: f32,
    out_fp32: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
) {
    debug_assert_eq!(d % 16, 0);
    debug_assert!(
        x.len() >= n * d
            && gamma.len() >= d
            && film_g.len() >= d
            && film_b.len() >= d
            && out_fp32.len() >= n * d
    );
    debug_assert!(out_u7.len() >= n * d_pad4 && out_scales.len() >= n && out_mins.len() >= n);
    if n == 0 {
        return;
    }
    if d_pad4 == d.div_ceil(4) * 4 {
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
            quantize_activations_u7(
                backend,
                take,
                d,
                fp,
                &mut out_u7[off * d_pad4..(off + take) * d_pad4],
                &mut out_scales[off..off + take],
                &mut out_mins[off..off + take],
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
        quantize_row_u7_with_extrema(
            backend,
            d,
            d_pad4,
            row_dst,
            mn,
            mx,
            &mut out_u7[i * d_pad4..(i + 1) * d_pad4],
            &mut out_scales[i],
            &mut out_mins[i],
        );
    }
}

/// Batched L1-fused SwiGLU -> `u7` quantization over `n` rows (`d_ff % 16 == 0`), dispatching ONCE
/// on `(fp32_tier, backend)` with 100% bit-exactness across all `VnniBackend`s.
/// Quantizes `n` rows `x[n, d]` (`d % 16 == 0`) into `out_u7[n, d]` using precomputed per-row
/// raw `(min, max)` stored in `(out_mins[..n], out_scales[..n])`, overwriting `(out_scales, out_mins)`
/// with canonical `(scale, x_min)`. Single dispatch on `backend`; eliminates the min/max scan pass.
#[inline]
pub(crate) fn quantize_batch_u7_known_extrema(
    backend: VnniBackend,
    n: usize,
    d: usize,
    x: &[f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
) {
    debug_assert_eq!(d % 16, 0);
    debug_assert!(x.len() >= n * d && out_u7.len() >= n * d && out_scales.len() >= n && out_mins.len() >= n);
    if n == 0 || d == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match backend {
        VnniBackend::Avx512Vnni => unsafe {
            fused_u7_batch::avx512_vnni_quantize_batch_known_extrema(n, d, x, out_u7, out_scales, out_mins)
        },
        VnniBackend::AvxVnni | VnniBackend::Avx2 => unsafe {
            fused_u7_batch::avx2_quantize_batch_known_extrema(n, d, x, out_u7, out_scales, out_mins)
        },
        VnniBackend::Scalar => {
            for i in 0..n {
                let (mn, mx) = (out_mins[i], out_scales[i]);
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                let dst = &mut out_u7[i * d..(i + 1) * d];
                if inv_scale == 0.0 {
                    dst.fill(0);
                } else {
                    scalar_u7::quantize_row_u7_known_scale(d, d, &x[i * d..(i + 1) * d], x_min, inv_scale, dst);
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
            let dst = &mut out_u7[i * d..(i + 1) * d];
            if inv_scale == 0.0 {
                dst.fill(0);
            } else {
                scalar_u7::quantize_row_u7_known_scale(d, d, &x[i * d..(i + 1) * d], x_min, inv_scale, dst);
            }
        }
    }
}

/// Out-of-place `LayerNorm -> u7` quantization over `n` rows reading immutable `x` directly.
///
/// - For `n == 1` on Zen-5 (`Avx512` + `Avx512Vnni`) with `d in {64, 96, 128}`: single-pass
///   register-resident kernel (zero `buf_out` traffic).
/// - For `n >= 2` (or general `d % 16 == 0`): 2-stage ROB-optimal fusion (out-of-place LayerNorm +
///   extrema into `buf_out`, followed by Pass-2-only quantization — zero residual copy, zero
///   min/max rescan, full out-of-order overlap across rows).
/// - Bit-exact across all 4 `VnniBackend`s and vs unfused `layer_norm_inplace` + `quantize_activations_u7`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn layer_norm_batch_u7(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d: usize,
    d_pad4: usize,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    buf_out: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
) {
    debug_assert!(d > 0);
    debug_assert!(x.len() >= n * d && gamma.len() >= d && beta.len() >= d && buf_out.len() >= n * d);
    debug_assert!(out_u7.len() >= n * d_pad4 && out_scales.len() >= n && out_mins.len() >= n);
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
            quantize_row_u7_with_extrema(
                backend,
                d,
                d_pad4,
                row_buf,
                mn,
                mx,
                &mut out_u7[i * d_pad4..(i + 1) * d_pad4],
                &mut out_scales[i],
                &mut out_mins[i],
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if n == 1 && tier == SimdTier::Avx512 && backend == VnniBackend::Avx512Vnni {
        match d {
            64 => unsafe {
                fused_u7_batch::avx512_vnni_layer_norm_reg::<4>(
                    1, x, gamma, beta, out_u7, out_scales, out_mins,
                );
                return;
            },
            96 => unsafe {
                fused_u7_batch::avx512_vnni_layer_norm_reg::<6>(
                    1, x, gamma, beta, out_u7, out_scales, out_mins,
                );
                return;
            },
            128 => unsafe {
                fused_u7_batch::avx512_vnni_layer_norm_reg::<8>(
                    1, x, gamma, beta, out_u7, out_scales, out_mins,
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
    quantize_batch_u7_known_extrema(backend, n, d, buf_out, out_u7, out_scales, out_mins);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn swiglu_batch_u7(
    tier: SimdTier,
    backend: VnniBackend,
    n: usize,
    d_ff: usize,
    d_ff_pad4: usize,
    gate_up: &[f32],
    row_buf: &mut [f32],
    out_u7: &mut [u8],
    out_scales: &mut [f32],
    out_mins: &mut [f32],
) {
    debug_assert_eq!(d_ff % 16, 0);
    debug_assert!(gate_up.len() >= n * 2 * d_ff && row_buf.len() >= d_ff);
    debug_assert!(out_u7.len() >= n * d_ff_pad4 && out_scales.len() >= n && out_mins.len() >= n);
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match (tier, backend) {
        (SimdTier::Avx512, VnniBackend::Avx512Vnni) => unsafe {
            if d_ff == 128 {
                fused_u7_batch::avx512_vnni_swiglu_reg128(
                    n, d_ff_pad4, gate_up, out_u7, out_scales, out_mins,
                )
            } else {
                fused_u7_batch::avx512_vnni_swiglu(
                    n, d_ff, d_ff_pad4, gate_up, row_buf, out_u7, out_scales, out_mins,
                )
            }
        },
        (SimdTier::Avx512, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            fused_u7_batch::avx512_avx2_swiglu(
                n, d_ff, d_ff_pad4, gate_up, row_buf, out_u7, out_scales, out_mins,
            )
        },
        (SimdTier::Avx2, VnniBackend::AvxVnni | VnniBackend::Avx2) => unsafe {
            fused_u7_batch::avx2_avx2_swiglu(
                n, d_ff, d_ff_pad4, gate_up, row_buf, out_u7, out_scales, out_mins,
            )
        },
        (SimdTier::Scalar, VnniBackend::Scalar) => {
            for i in 0..n {
                let (mn, mx) = simd::scalar::swiglu_row_with_minmax(
                    &gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                    row_buf,
                );
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_scales[i] = scale;
                out_mins[i] = x_min;
                let dst = &mut out_u7[i * d_ff_pad4..(i + 1) * d_ff_pad4];
                if inv_scale == 0.0 {
                    dst.fill(0);
                } else {
                    scalar_u7::quantize_row_u7_known_scale(d_ff, d_ff_pad4, row_buf, x_min, inv_scale, dst);
                }
            }
        }
        _ => {
            for i in 0..n {
                let (mn, mx) = simd::swiglu_row_with_minmax(
                    tier,
                    &gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                    row_buf,
                );
                quantize_row_u7_with_extrema(
                    backend,
                    d_ff,
                    d_ff_pad4,
                    row_buf,
                    mn,
                    mx,
                    &mut out_u7[i * d_ff_pad4..(i + 1) * d_ff_pad4],
                    &mut out_scales[i],
                    &mut out_mins[i],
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
            let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
            out_scales[i] = scale;
            out_mins[i] = x_min;
            let dst = &mut out_u7[i * d_ff_pad4..(i + 1) * d_ff_pad4];
            if inv_scale == 0.0 {
                dst.fill(0);
            } else {
                scalar_u7::quantize_row_u7_known_scale(d_ff, d_ff_pad4, row_buf, x_min, inv_scale, dst);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod fused_u7_batch {
    use super::*;

    /// Single-pass register-resident AVX-512 RMSNorm(±FiLM) -> `u7` for `d = N_ZMM * 16`
    /// (`N_ZMM in {6, 8, 12}` => `d in {96, 128, 192}`): single H load, exact `sum_sq_zmm` 4-acc
    /// and tail reduction order, exact gamma/FiLM, NaN/min/max, and direct `u7` store with zero H
    /// reread and zero `row_buf` L1 round-trip. Out-of-line per `N_ZMM` for a compact frame.
    ///
    /// (`d = 160` and `d = 256` were A/B-tested and dropped after LICM gamma stack-copy overhead
    /// regressed `0.94–0.99×` vs L1D `row_buf`.)
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn avx512_vnni_rms_norm_reg<const N_ZMM: usize, const FILM: bool>(
        n: usize,
        d_pad4: usize,
        x: &[f32],
        gamma: &[f32],
        film_g: *const f32,
        film_b: *const f32,
        eps: f32,
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
        const { assert!(N_ZMM >= 4 && N_ZMM <= 12) };
        let d = N_ZMM * 16;
        let gp = gamma.as_ptr();
        let z = _mm512_setzero_ps();
        let one = _mm512_set1_ps(1.0);
        let v127 = _mm512_set1_ps(127.0);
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
                    let nrm = _mm512_mul_ps(_mm512_mul_ps(r[k], inv_rms), _mm512_loadu_ps(gp.add(off)));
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
                let dp = out_u7.as_mut_ptr().add(i * d_pad4);
                if inv_scale == 0.0 {
                    core::ptr::write_bytes(dp, 0, d_pad4);
                } else if inv_scale < U7_WIDE_RANGE_INV_THRESH {
                    let vmin_s = _mm512_set1_ps(x_min * inv_scale);
                    let vinv = _mm512_set1_ps(inv_scale);
                    for k in 0..N_ZMM {
                        let qf = _mm512_min_ps(
                            _mm512_max_ps(_mm512_sub_ps(_mm512_mul_ps(r[k], vinv), vmin_s), z),
                            v127,
                        );
                        _mm_storeu_si128(
                            dp.add(k * 16).cast::<__m128i>(),
                            _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf)),
                        );
                    }
                    if d_pad4 > d {
                        core::ptr::write_bytes(dp.add(d), 0, d_pad4 - d);
                    }
                } else {
                    let vmin = _mm512_set1_ps(x_min);
                    let vinv = _mm512_set1_ps(inv_scale);
                    for k in 0..N_ZMM {
                        let qf = _mm512_min_ps(
                            _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(r[k], vmin), vinv), z),
                            v127,
                        );
                        _mm_storeu_si128(
                            dp.add(k * 16).cast::<__m128i>(),
                            _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf)),
                        );
                    }
                    if d_pad4 > d {
                        core::ptr::write_bytes(dp.add(d), 0, d_pad4 - d);
                    }
                }
            }
        }
    }

    /// Register-resident AVX-512 SwiGLU -> `u7` for `d_ff == 128` (8 ZMMs, 0 loop spills),
    /// eliminating per-row `row_buf` L1 round-trips (accelerates every MoE expert).
    /// (`d_ff == 256` spilled 2 ZMMs against `silu_zmm_x2`'s constant set and showed no consistent
    /// A/B gain over 4-wide L1D `row_buf`, so it was dropped.)
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn avx512_vnni_swiglu_reg128(
        n: usize,
        d_ff_pad4: usize,
        gate_up: &[f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
        let z = _mm512_setzero_ps();
        let v127 = _mm512_set1_ps(127.0);
        unsafe {
            for i in 0..n {
                let gp = gate_up.as_ptr().add(i * 256);
                let up = gp.add(128);
                let (g0, g1) = simd::avx512::silu_zmm_x2(_mm512_loadu_ps(gp), _mm512_loadu_ps(gp.add(16)));
                let r0 = _mm512_mul_ps(g0, _mm512_loadu_ps(up));
                let r1 = _mm512_mul_ps(g1, _mm512_loadu_ps(up.add(16)));
                let (g2, g3) = simd::avx512::silu_zmm_x2(_mm512_loadu_ps(gp.add(32)), _mm512_loadu_ps(gp.add(48)));
                let r2 = _mm512_mul_ps(g2, _mm512_loadu_ps(up.add(32)));
                let r3 = _mm512_mul_ps(g3, _mm512_loadu_ps(up.add(48)));
                let (g4, g5) = simd::avx512::silu_zmm_x2(_mm512_loadu_ps(gp.add(64)), _mm512_loadu_ps(gp.add(80)));
                let r4 = _mm512_mul_ps(g4, _mm512_loadu_ps(up.add(64)));
                let r5 = _mm512_mul_ps(g5, _mm512_loadu_ps(up.add(80)));
                let (g6, g7) = simd::avx512::silu_zmm_x2(_mm512_loadu_ps(gp.add(96)), _mm512_loadu_ps(gp.add(112)));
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
                let dp = out_u7.as_mut_ptr().add(i * d_ff_pad4);
                if inv_scale == 0.0 {
                    core::ptr::write_bytes(dp, 0, d_ff_pad4);
                } else if inv_scale < U7_WIDE_RANGE_INV_THRESH {
                    let vmin_s = _mm512_set1_ps(x_min * inv_scale);
                    let vinv = _mm512_set1_ps(inv_scale);
                    macro_rules! qstore_w {
                        ($rv:expr, $off:expr) => {{
                            let qf = _mm512_min_ps(
                                _mm512_max_ps(_mm512_sub_ps(_mm512_mul_ps($rv, vinv), vmin_s), z),
                                v127,
                            );
                            _mm_storeu_si128(
                                dp.add($off).cast::<__m128i>(),
                                _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf)),
                            );
                        }};
                    }
                    qstore_w!(r0, 0);
                    qstore_w!(r1, 16);
                    qstore_w!(r2, 32);
                    qstore_w!(r3, 48);
                    qstore_w!(r4, 64);
                    qstore_w!(r5, 80);
                    qstore_w!(r6, 96);
                    qstore_w!(r7, 112);
                } else {
                    let vmin = _mm512_set1_ps(x_min);
                    let vinv = _mm512_set1_ps(inv_scale);
                    macro_rules! qstore {
                        ($rv:expr, $off:expr) => {{
                            let qf = _mm512_min_ps(
                                _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps($rv, vmin), vinv), z),
                                v127,
                            );
                            _mm_storeu_si128(
                                dp.add($off).cast::<__m128i>(),
                                _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf)),
                            );
                        }};
                    }
                    qstore!(r0, 0);
                    qstore!(r1, 16);
                    qstore!(r2, 32);
                    qstore!(r3, 48);
                    qstore!(r4, 64);
                    qstore!(r5, 80);
                    qstore!(r6, 96);
                    qstore!(r7, 112);
                    if d_ff_pad4 > 128 {
                        core::ptr::write_bytes(dp.add(128), 0, d_ff_pad4 - 128);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn avx512_vnni_rms_norm(
        n: usize,
        d: usize,
        d_pad4: usize,
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        row_buf: &mut [f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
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
                let dp = out_u7.as_mut_ptr().add(i * d_pad4);
                if inv_scale == 0.0 {
                    core::ptr::write_bytes(dp, 0, d_pad4);
                } else {
                    avx512_vnni::quantize_row_u7_known_scale_inline(
                        d,
                        d_pad4,
                        row_buf.as_ptr(),
                        x_min,
                        inv_scale,
                        dp,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn avx512_vnni_rms_norm_film(
        n: usize,
        d: usize,
        d_pad4: usize,
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        row_buf: &mut [f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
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
                let dp = out_u7.as_mut_ptr().add(i * d_pad4);
                if inv_scale == 0.0 {
                    core::ptr::write_bytes(dp, 0, d_pad4);
                } else {
                    avx512_vnni::quantize_row_u7_known_scale_inline(
                        d,
                        d_pad4,
                        row_buf.as_ptr(),
                        x_min,
                        inv_scale,
                        dp,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn avx512_vnni_swiglu(
        n: usize,
        d_ff: usize,
        d_ff_pad4: usize,
        gate_up: &[f32],
        row_buf: &mut [f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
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
                let dp = out_u7.as_mut_ptr().add(i * d_ff_pad4);
                if inv_scale == 0.0 {
                    core::ptr::write_bytes(dp, 0, d_ff_pad4);
                } else {
                    avx512_vnni::quantize_row_u7_known_scale_inline(
                        d_ff,
                        d_ff_pad4,
                        row_buf.as_ptr(),
                        x_min,
                        inv_scale,
                        dp,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma,avx2")]
    pub(super) unsafe fn avx512_avx2_rms_norm(
        n: usize,
        d: usize,
        d_pad4: usize,
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        row_buf: &mut [f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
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
                let dp = out_u7.as_mut_ptr().add(i * d_pad4);
                if inv_scale == 0.0 {
                    core::ptr::write_bytes(dp, 0, d_pad4);
                } else {
                    avx2_u7::quantize_row_u7_known_scale_inline(
                        d,
                        d_pad4,
                        row_buf.as_ptr(),
                        x_min,
                        inv_scale,
                        dp,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma,avx2")]
    pub(super) unsafe fn avx512_avx2_rms_norm_film(
        n: usize,
        d: usize,
        d_pad4: usize,
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        row_buf: &mut [f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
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
                let dp = out_u7.as_mut_ptr().add(i * d_pad4);
                if inv_scale == 0.0 {
                    core::ptr::write_bytes(dp, 0, d_pad4);
                } else {
                    avx2_u7::quantize_row_u7_known_scale_inline(
                        d,
                        d_pad4,
                        row_buf.as_ptr(),
                        x_min,
                        inv_scale,
                        dp,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,fma,avx2")]
    pub(super) unsafe fn avx512_avx2_swiglu(
        n: usize,
        d_ff: usize,
        d_ff_pad4: usize,
        gate_up: &[f32],
        row_buf: &mut [f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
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
                let dp = out_u7.as_mut_ptr().add(i * d_ff_pad4);
                if inv_scale == 0.0 {
                    core::ptr::write_bytes(dp, 0, d_ff_pad4);
                } else {
                    avx2_u7::quantize_row_u7_known_scale_inline(
                        d_ff,
                        d_ff_pad4,
                        row_buf.as_ptr(),
                        x_min,
                        inv_scale,
                        dp,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn avx2_avx2_rms_norm(
        n: usize,
        d: usize,
        d_pad4: usize,
        x: &[f32],
        gamma: &[f32],
        eps: f32,
        row_buf: &mut [f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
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
                let dp = out_u7.as_mut_ptr().add(i * d_pad4);
                if inv_scale == 0.0 {
                    core::ptr::write_bytes(dp, 0, d_pad4);
                } else {
                    avx2_u7::quantize_row_u7_known_scale_inline(
                        d,
                        d_pad4,
                        row_buf.as_ptr(),
                        x_min,
                        inv_scale,
                        dp,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn avx2_avx2_rms_norm_film(
        n: usize,
        d: usize,
        d_pad4: usize,
        x: &[f32],
        gamma: &[f32],
        film_g: &[f32],
        film_b: &[f32],
        eps: f32,
        row_buf: &mut [f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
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
                let dp = out_u7.as_mut_ptr().add(i * d_pad4);
                if inv_scale == 0.0 {
                    core::ptr::write_bytes(dp, 0, d_pad4);
                } else {
                    avx2_u7::quantize_row_u7_known_scale_inline(
                        d,
                        d_pad4,
                        row_buf.as_ptr(),
                        x_min,
                        inv_scale,
                        dp,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn avx2_avx2_swiglu(
        n: usize,
        d_ff: usize,
        d_ff_pad4: usize,
        gate_up: &[f32],
        row_buf: &mut [f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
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
                let dp = out_u7.as_mut_ptr().add(i * d_ff_pad4);
                if inv_scale == 0.0 {
                    core::ptr::write_bytes(dp, 0, d_ff_pad4);
                } else {
                    avx2_u7::quantize_row_u7_known_scale_inline(
                        d_ff,
                        d_ff_pad4,
                        row_buf.as_ptr(),
                        x_min,
                        inv_scale,
                        dp,
                    );
                }
            }
        }
    }

    /// Single-pass register-resident AVX-512 LayerNorm -> `u7` for `d = N_ZMM * 16`
    /// (`N_ZMM in {4, 6, 8}` => `d in {64, 96, 128}`): zero `call`s inside the loop (inline SIMD
    /// zero-fill on degenerate rows, upfront bounds checks), zero residual copy, zero `row_buf`
    /// L1 round-trip, and bit-exact `layer_norm_inplace` mean/var/affine order.
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn avx512_vnni_layer_norm_reg<const N_ZMM: usize>(
        n: usize,
        x: &[f32],
        gamma: &[f32],
        beta: &[f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
        const { assert!(N_ZMM == 4 || N_ZMM == 6 || N_ZMM == 8) };
        let d = N_ZMM * 16;
        assert!(
            x.len() >= n * d
                && gamma.len() >= d
                && beta.len() >= d
                && out_u7.len() >= n * d
                && out_scales.len() >= n
                && out_mins.len() >= n
        );
        let inv_d = 1.0 / d as f32;
        let gp = gamma.as_ptr();
        let bp = beta.as_ptr();
        let scales_p = out_scales.as_mut_ptr();
        let mins_p = out_mins.as_mut_ptr();
        let z = _mm512_setzero_ps();
        let v127 = _mm512_set1_ps(127.0);
        let z16 = _mm_setzero_si128();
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
                let inv_std = _mm512_set1_ps(1.0 / (_mm512_reduce_add_ps(sq) * inv_d + LAYER_NORM_EPS).sqrt());

                let mut nan_mask: u16 = 0;
                for k in 0..N_ZMM {
                    let off = k * 16;
                    let norm = _mm512_mul_ps(r[k], inv_std);
                    let v = _mm512_fmadd_ps(norm, _mm512_loadu_ps(gp.add(off)), _mm512_loadu_ps(bp.add(off)));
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
                if inv_scale == 0.0 {
                    for k in 0..N_ZMM {
                        _mm_storeu_si128(dp.add(k * 16).cast::<__m128i>(), z16);
                    }
                } else if inv_scale < U7_WIDE_RANGE_INV_THRESH {
                    let vmin_s = _mm512_set1_ps(x_min * inv_scale);
                    let vinv = _mm512_set1_ps(inv_scale);
                    for k in 0..N_ZMM {
                        let qf = _mm512_min_ps(
                            _mm512_max_ps(_mm512_sub_ps(_mm512_mul_ps(r[k], vinv), vmin_s), z),
                            v127,
                        );
                        _mm_storeu_si128(
                            dp.add(k * 16).cast::<__m128i>(),
                            _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf)),
                        );
                    }
                } else {
                    let vmin = _mm512_set1_ps(x_min);
                    let vinv = _mm512_set1_ps(inv_scale);
                    for k in 0..N_ZMM {
                        let qf = _mm512_min_ps(
                            _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(r[k], vmin), vinv), z),
                            v127,
                        );
                        _mm_storeu_si128(
                            dp.add(k * 16).cast::<__m128i>(),
                            _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf)),
                        );
                    }
                }
            }
        }
    }

    /// Pass-2-only AVX-512 `u7` quantization over `n` rows (`d % 16 == 0`) using precomputed
    /// `(min, max)` in `(out_mins[..n], out_scales[..n])`. Zero `call`s in loop, zero spills.
    #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn avx512_vnni_quantize_batch_known_extrema(
        n: usize,
        d: usize,
        x: &[f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
        assert!(
            d.is_multiple_of(16)
                && x.len() >= n * d
                && out_u7.len() >= n * d
                && out_scales.len() >= n
                && out_mins.len() >= n
        );
        let xp_base = x.as_ptr();
        let dp_base = out_u7.as_mut_ptr();
        let scales_p = out_scales.as_mut_ptr();
        let mins_p = out_mins.as_mut_ptr();
        let z = _mm512_setzero_ps();
        let v127 = _mm512_set1_ps(127.0);
        let z16 = _mm_setzero_si128();
        unsafe {
            for i in 0..n {
                let mn = *mins_p.add(i);
                let mx = *scales_p.add(i);
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                *scales_p.add(i) = scale;
                *mins_p.add(i) = x_min;
                let dp = dp_base.add(i * d);
                if inv_scale == 0.0 {
                    let mut j = 0usize;
                    while j < d {
                        _mm_storeu_si128(dp.add(j).cast::<__m128i>(), z16);
                        j += 16;
                    }
                } else if inv_scale < U7_WIDE_RANGE_INV_THRESH {
                    quantize_row_u7_wide_range(d, d, xp_base.add(i * d), x_min, inv_scale, dp);
                } else {
                    let xp = xp_base.add(i * d);
                    let vmin = _mm512_set1_ps(x_min);
                    let vinv = _mm512_set1_ps(inv_scale);
                    let mut j = 0usize;
                    while j + 64 <= d {
                        let qf0 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j)), vmin), vinv), z), v127);
                        let qf1 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j + 16)), vmin), vinv), z), v127);
                        let qf2 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j + 32)), vmin), vinv), z), v127);
                        let qf3 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j + 48)), vmin), vinv), z), v127);
                        _mm_storeu_si128(dp.add(j).cast::<__m128i>(), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf0)));
                        _mm_storeu_si128(dp.add(j + 16).cast::<__m128i>(), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf1)));
                        _mm_storeu_si128(dp.add(j + 32).cast::<__m128i>(), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf2)));
                        _mm_storeu_si128(dp.add(j + 48).cast::<__m128i>(), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf3)));
                        j += 64;
                    }
                    while j < d {
                        let qf = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(j)), vmin), vinv), z), v127);
                        _mm_storeu_si128(dp.add(j).cast::<__m128i>(), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf)));
                        j += 16;
                    }
                }
            }
        }
    }

    /// Pass-2-only AVX2 `u7` quantization over `n` rows (`d % 16 == 0`) using precomputed
    /// `(min, max)` in `(out_mins[..n], out_scales[..n])`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn avx2_quantize_batch_known_extrema(
        n: usize,
        d: usize,
        x: &[f32],
        out_u7: &mut [u8],
        out_scales: &mut [f32],
        out_mins: &mut [f32],
    ) {
        assert!(
            d.is_multiple_of(16)
                && x.len() >= n * d
                && out_u7.len() >= n * d
                && out_scales.len() >= n
                && out_mins.len() >= n
        );
        let xp_base = x.as_ptr();
        let dp_base = out_u7.as_mut_ptr();
        let scales_p = out_scales.as_mut_ptr();
        let mins_p = out_mins.as_mut_ptr();
        let z16 = _mm_setzero_si128();
        unsafe {
            for i in 0..n {
                let mn = *mins_p.add(i);
                let mx = *scales_p.add(i);
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                *scales_p.add(i) = scale;
                *mins_p.add(i) = x_min;
                let dp = dp_base.add(i * d);
                if inv_scale == 0.0 {
                    let mut j = 0usize;
                    while j < d {
                        _mm_storeu_si128(dp.add(j).cast::<__m128i>(), z16);
                        j += 16;
                    }
                } else {
                    avx2_u7::quantize_row_u7_known_scale_inline(
                        d,
                        d,
                        xp_base.add(i * d),
                        x_min,
                        inv_scale,
                        dp,
                    );
                }
            }
        }
    }
}

/// Quantizes `x_f32: [n, d_in]` per token into `x_u7: [n, k_pad4]` (`0..=127`) +
/// `(x_scales[n], x_mins[n])`. Bit-exact across `Avx512Vnni`, `AvxVnni`, `Avx2`, and `Scalar`.
pub(crate) fn quantize_activations_u7(
    backend: VnniBackend,
    n: usize,
    d_in: usize,
    x_f32: &[f32],
    x_u7: &mut [u8],
    x_scales: &mut [f32],
    x_mins: &mut [f32],
) {
    let k_pad4 = d_in.div_ceil(4) * 4;
    let in_needed = n.checked_mul(d_in).expect("quantize_activations_u7: n * d_in overflow");
    let out_needed = n.checked_mul(k_pad4).expect("quantize_activations_u7: n * k_pad4 overflow");
    assert!(
        x_f32.len() >= in_needed
            && x_u7.len() >= out_needed
            && x_scales.len() >= n
            && x_mins.len() >= n,
        "quantize_activations_u7: buffer too short"
    );
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match backend {
        VnniBackend::Avx512Vnni => unsafe {
            avx512_vnni::quantize_activations_u7(n, d_in, k_pad4, x_f32, x_u7, x_scales, x_mins)
        },
        VnniBackend::AvxVnni | VnniBackend::Avx2 => unsafe {
            avx2_u7::quantize_activations_u7(n, d_in, k_pad4, x_f32, x_u7, x_scales, x_mins)
        },
        VnniBackend::Scalar => {
            scalar_u7::quantize_activations_u7(n, d_in, k_pad4, x_f32, x_u7, x_scales, x_mins)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = backend;
        scalar_u7::quantize_activations_u7(n, d_in, k_pad4, x_f32, x_u7, x_scales, x_mins);
    }
}

/// Executes `W8 / u7` GEMM over output column blocks `ob_start..ob_end` (each block = 16 cols)
/// with caller-supplied row stride `out_stride` (`col = ob * 16` written at `r * out_stride + col`).
/// Bit-exact across `Avx512Vnni`, `AvxVnni`, `Avx2`, and `Scalar`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn gemm_w8u7_dispatch<const ACCUMULATE_RESIDUAL: bool>(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedI8Matrix,
    ob_start: usize,
    ob_end: usize,
    out_stride: usize,
    x_u7: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let x_needed = n.checked_mul(w_q.k_pad4).expect("gemm_w8u7: n * k_pad4 overflow");
    assert!(
        ob_start <= ob_end && ob_end <= w_q.o_pad16 / 16,
        "gemm_w8u7: invalid ob range"
    );
    assert!(
        x_u7.len() >= x_needed && x_scales.len() >= n && x_mins.len() >= n,
        "gemm_w8u7: input buffer too short"
    );
    if n > 0 && ob_start < ob_end {
        let last_col_end = (ob_end * 16).min(w_q.d_out);
        let out_needed = (n - 1)
            .checked_mul(out_stride)
            .and_then(|v| v.checked_add(last_col_end))
            .expect("gemm_w8u7: out stride overflow");
        assert!(out.len() >= out_needed, "gemm_w8u7: output buffer too short");
    }
    if let Some(b) = bias {
        assert!(b.len() >= w_q.d_out, "gemm_w8u7: bias buffer too short");
    }
    if n == 0 || ob_start >= ob_end {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match backend {
        VnniBackend::Avx512Vnni => unsafe {
            avx512_vnni::gemm_w8u7_impl::<false, ACCUMULATE_RESIDUAL>(
                n,
                w_q,
                ob_start,
                ob_end,
                out_stride,
                x_u7,
                x_scales,
                x_mins,
                bias,
                out.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        },
        VnniBackend::AvxVnni => unsafe {
            avx_vnni::gemm_w8u7_impl::<false, ACCUMULATE_RESIDUAL>(
                n,
                w_q,
                ob_start,
                ob_end,
                out_stride,
                x_u7,
                x_scales,
                x_mins,
                bias,
                out.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        },
        VnniBackend::Avx2 => unsafe {
            avx2_u7::gemm_w8u7_impl::<false, ACCUMULATE_RESIDUAL>(
                n,
                w_q,
                ob_start,
                ob_end,
                out_stride,
                x_u7,
                x_scales,
                x_mins,
                bias,
                out.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        },
        VnniBackend::Scalar => scalar_u7::gemm_w8u7_impl::<false, ACCUMULATE_RESIDUAL>(
            n,
            w_q,
            ob_start,
            ob_end,
            out_stride,
            x_u7,
            x_scales,
            x_mins,
            bias,
            out.as_mut_ptr(),
            core::ptr::null_mut(),
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = backend;
        scalar_u7::gemm_w8u7_impl::<false, ACCUMULATE_RESIDUAL>(
            n,
            w_q,
            ob_start,
            ob_end,
            out_stride,
            x_u7,
            x_scales,
            x_mins,
            bias,
            out.as_mut_ptr(),
            core::ptr::null_mut(),
        );
    }
}

/// Executes `W8 / u7` GEMM `out[n, d_out] = dequant(x_u7[n, k_pad4] @ w_q) (+ bias)`.
/// Bit-exact across `Avx512Vnni`, `AvxVnni`, `Avx2`, and `Scalar`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_w8u7(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedI8Matrix,
    x_u7: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_w8u7_dispatch::<false>(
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

/// Executes `W8 / u7` GEMM restricted to output 16-column blocks `ob_start..ob_end`
/// (used in final-layer value-only pruning to compute `K,V` for all tokens and `Q` only for token 0).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_w8u7_ob_range(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedI8Matrix,
    ob_start: usize,
    ob_end: usize,
    out_stride: usize,
    x_u7: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_w8u7_dispatch::<false>(
        backend, n, w_q, ob_start, ob_end, out_stride, x_u7, x_scales, x_mins, bias, out,
    );
}

/// Executes residual-accumulating `W8 / u7` GEMM:
/// `out[n, d_out] = out[n, d_out] + (dequant(x_u7[n, k_pad4] @ w_q) (+ bias))`.
/// Bit-exact across `Avx512Vnni`, `AvxVnni`, `Avx2`, `Scalar`, and separate `gemm_w8u7 + add_inplace`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn gemm_w8u7_add_residual(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedI8Matrix,
    x_u7: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_w8u7_dispatch::<true>(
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

/// Executes raw integer `W8 / u7` GEMM writing exact `i32` accumulators (`out_i32[n, d_out]`).
/// Uses the exact same inner accumulation loop as `gemm_w8u7` (compile-time monomorphized).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn gemm_w8u7_i32(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedI8Matrix,
    x_u7: &[u8],
    out_i32: &mut [i32],
) {
    let x_needed = n.checked_mul(w_q.k_pad4).expect("gemm_w8u7_i32: n * k_pad4 overflow");
    let out_needed = n.checked_mul(w_q.d_out).expect("gemm_w8u7_i32: n * d_out overflow");
    assert!(
        x_u7.len() >= x_needed && out_i32.len() >= out_needed,
        "gemm_w8u7_i32: buffer too short"
    );
    if n == 0 || w_q.d_out == 0 {
        return;
    }
    let dummy = [0.0f32; 1];
    let o_blocks = w_q.o_pad16 / 16;
    #[cfg(target_arch = "x86_64")]
    match backend {
        VnniBackend::Avx512Vnni => unsafe {
            avx512_vnni::gemm_w8u7_impl::<true, false>(
                n,
                w_q,
                0,
                o_blocks,
                w_q.d_out,
                x_u7,
                &dummy,
                &dummy,
                None,
                core::ptr::null_mut(),
                out_i32.as_mut_ptr(),
            )
        },
        VnniBackend::AvxVnni => unsafe {
            avx_vnni::gemm_w8u7_impl::<true, false>(
                n,
                w_q,
                0,
                o_blocks,
                w_q.d_out,
                x_u7,
                &dummy,
                &dummy,
                None,
                core::ptr::null_mut(),
                out_i32.as_mut_ptr(),
            )
        },
        VnniBackend::Avx2 => unsafe {
            avx2_u7::gemm_w8u7_impl::<true, false>(
                n,
                w_q,
                0,
                o_blocks,
                w_q.d_out,
                x_u7,
                &dummy,
                &dummy,
                None,
                core::ptr::null_mut(),
                out_i32.as_mut_ptr(),
            )
        },
        VnniBackend::Scalar => scalar_u7::gemm_w8u7_impl::<true, false>(
            n,
            w_q,
            0,
            o_blocks,
            w_q.d_out,
            x_u7,
            &dummy,
            &dummy,
            None,
            core::ptr::null_mut(),
            out_i32.as_mut_ptr(),
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = backend;
        scalar_u7::gemm_w8u7_impl::<true, false>(
            n,
            w_q,
            0,
            o_blocks,
            w_q.d_out,
            x_u7,
            &dummy,
            &dummy,
            None,
            core::ptr::null_mut(),
            out_i32.as_mut_ptr(),
        );
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512_vnni {
    use super::*;

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(crate) unsafe fn quantize_row_u7_known_scale_inline(
        d_in: usize,
        k_pad4: usize,
        xp: *const f32,
        x_min: f32,
        inv_scale: f32,
        dp: *mut u8,
    ) {
        if inv_scale < U7_WIDE_RANGE_INV_THRESH {
            unsafe { quantize_row_u7_wide_range(d_in, k_pad4, xp, x_min, inv_scale, dp) };
            return;
        }
        let zero = _mm512_setzero_ps();
        let v127 = _mm512_set1_ps(127.0);
        let vmin = _mm512_set1_ps(x_min);
        let vinv = _mm512_set1_ps(inv_scale);
        unsafe {
            let mut i = 0usize;
            while i + 64 <= d_in {
                let qf0 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i)), vmin), vinv), zero), v127);
                let qf1 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i + 16)), vmin), vinv), zero), v127);
                let qf2 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i + 32)), vmin), vinv), zero), v127);
                let qf3 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i + 48)), vmin), vinv), zero), v127);
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf0)));
                _mm_storeu_si128(dp.add(i + 16).cast::<__m128i>(), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf1)));
                _mm_storeu_si128(dp.add(i + 32).cast::<__m128i>(), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf2)));
                _mm_storeu_si128(dp.add(i + 48).cast::<__m128i>(), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(qf3)));
                i += 64;
            }
            while i + 16 <= d_in {
                let v = _mm512_loadu_ps(xp.add(i));
                let qf = _mm512_min_ps(
                    _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(v, vmin), vinv), zero),
                    v127,
                );
                let qi = _mm512_cvtps_epi32(qf);
                let qb = _mm512_cvtusepi32_epi8(qi);
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), qb);
                i += 16;
            }
            while i < d_in {
                let q = ((*xp.add(i) - x_min) * inv_scale)
                    .round_ties_even()
                    .clamp(0.0, 127.0) as u8;
                *dp.add(i) = q;
                i += 1;
            }
            while i < k_pad4 {
                *dp.add(i) = 0;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(crate) unsafe fn quantize_row_u7_known_scale(
        d_in: usize,
        k_pad4: usize,
        xp: *const f32,
        x_min: f32,
        inv_scale: f32,
        dp: *mut u8,
    ) {
        unsafe { quantize_row_u7_known_scale_inline(d_in, k_pad4, xp, x_min, inv_scale, dp) }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(crate) unsafe fn quantize_activations_u7(
        n: usize,
        d_in: usize,
        k_pad4: usize,
        x_f32: &[f32],
        x_u7: &mut [u8],
        x_scales: &mut [f32],
        x_mins: &mut [f32],
    ) {
        unsafe {
            for r in 0..n {
                let xp = x_f32.as_ptr().add(r * d_in);
                let dp = x_u7.as_mut_ptr().add(r * k_pad4);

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
                    core::ptr::write_bytes(dp, 0, k_pad4);
                } else {
                    quantize_row_u7_known_scale_inline(d_in, k_pad4, xp, x_min, inv_scale, dp);
                }
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn store_i32_16(acc: __m512i, dst: *mut i32, valid: usize) {
        unsafe {
            if valid >= 16 {
                _mm512_storeu_si512(dst.cast::<__m512i>(), acc);
            } else {
                let mut tmp = [0i32; 16];
                _mm512_storeu_si512(tmp.as_mut_ptr().cast::<__m512i>(), acc);
                core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn store_dequant_16<const ACCUMULATE_RESIDUAL: bool>(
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

    /// 6x64 register-blocked AVX-512 VNNI W8/u7 GEMM (`24 ZMM accumulators + 4 weight + 1 broadcast
    /// = 29 ZMMs`, zero spills, 33% fewer weight loads vs 4x64), with `4x64`/`2x64`/`1x64` row
    /// remainders and `4x32`/`4x16` col remainders.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(crate) unsafe fn gemm_w8u7_impl<const RAW_I32: bool, const ACCUMULATE_RESIDUAL: bool>(
        n: usize,
        w_q: &PackedI8Matrix,
        ob_start: usize,
        ob_end: usize,
        out_stride: usize,
        x_u7: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
        bias: Option<&[f32]>,
        out_f32: *mut f32,
        out_i32: *mut i32,
    ) {
        let d_out = w_q.d_out;
        let k_pad4 = w_q.k_pad4;
        let k_groups = k_pad4 / 4;
        let block_bytes = k_groups * 64;
        let w_base = w_q.weights.as_slice().as_ptr();
        let ws_base = w_q.w_scale.as_slice().as_ptr();
        let wc_base = w_q.w_sum_scaled.as_slice().as_ptr();
        let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
        let x_base = x_u7.as_ptr();

        unsafe {
            let mut ob = ob_start;
            while ob + 4 <= ob_end && (ob + 4) * 16 <= d_out {
                let col = ob * 16;
                let wb0 = w_base.add(ob * block_bytes);
                let wb1 = wb0.add(block_bytes);
                let wb2 = wb1.add(block_bytes);
                let wb3 = wb2.add(block_bytes);

                let bp0 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                let bp1 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 16) };
                let bp2 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 32) };
                let bp3 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 48) };

                let mut row = 0usize;
                while row + 6 <= n {
                    let z = _mm512_setzero_si512();
                    let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
                    let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
                    let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
                    let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);
                    let (mut a40, mut a41, mut a42, mut a43) = (z, z, z, z);
                    let (mut a50, mut a51, mut a52, mut a53) = (z, z, z, z);

                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let xp2 = x_base.add((row + 2) * k_pad4).cast::<i32>();
                    let xp3 = x_base.add((row + 3) * k_pad4).cast::<i32>();
                    let xp4 = x_base.add((row + 4) * k_pad4).cast::<i32>();
                    let xp5 = x_base.add((row + 5) * k_pad4).cast::<i32>();
                    let (mut wp0, mut wp1, mut wp2, mut wp3) = (wb0, wb1, wb2, wb3);

                    for kg in 0..k_groups {
                        let w0 = _mm512_load_si512(wp0.cast::<__m512i>());
                        let w1 = _mm512_load_si512(wp1.cast::<__m512i>());
                        let w2 = _mm512_load_si512(wp2.cast::<__m512i>());
                        let w3 = _mm512_load_si512(wp3.cast::<__m512i>());

                        let x0 = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg)));
                        a00 = _mm512_dpbusd_epi32(a00, x0, w0);
                        a01 = _mm512_dpbusd_epi32(a01, x0, w1);
                        a02 = _mm512_dpbusd_epi32(a02, x0, w2);
                        a03 = _mm512_dpbusd_epi32(a03, x0, w3);

                        let x1 = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg)));
                        a10 = _mm512_dpbusd_epi32(a10, x1, w0);
                        a11 = _mm512_dpbusd_epi32(a11, x1, w1);
                        a12 = _mm512_dpbusd_epi32(a12, x1, w2);
                        a13 = _mm512_dpbusd_epi32(a13, x1, w3);

                        let x2 = _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg)));
                        a20 = _mm512_dpbusd_epi32(a20, x2, w0);
                        a21 = _mm512_dpbusd_epi32(a21, x2, w1);
                        a22 = _mm512_dpbusd_epi32(a22, x2, w2);
                        a23 = _mm512_dpbusd_epi32(a23, x2, w3);

                        let x3 = _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg)));
                        a30 = _mm512_dpbusd_epi32(a30, x3, w0);
                        a31 = _mm512_dpbusd_epi32(a31, x3, w1);
                        a32 = _mm512_dpbusd_epi32(a32, x3, w2);
                        a33 = _mm512_dpbusd_epi32(a33, x3, w3);

                        let x4 = _mm512_set1_epi32(core::ptr::read_unaligned(xp4.add(kg)));
                        a40 = _mm512_dpbusd_epi32(a40, x4, w0);
                        a41 = _mm512_dpbusd_epi32(a41, x4, w1);
                        a42 = _mm512_dpbusd_epi32(a42, x4, w2);
                        a43 = _mm512_dpbusd_epi32(a43, x4, w3);

                        let x5 = _mm512_set1_epi32(core::ptr::read_unaligned(xp5.add(kg)));
                        a50 = _mm512_dpbusd_epi32(a50, x5, w0);
                        a51 = _mm512_dpbusd_epi32(a51, x5, w1);
                        a52 = _mm512_dpbusd_epi32(a52, x5, w2);
                        a53 = _mm512_dpbusd_epi32(a53, x5, w3);

                        wp0 = wp0.add(64);
                        wp1 = wp1.add(64);
                        wp2 = wp2.add(64);
                        wp3 = wp3.add(64);
                    }

                    let rows_acc = [
                        (row, a00, a01, a02, a03),
                        (row + 1, a10, a11, a12, a13),
                        (row + 2, a20, a21, a22, a23),
                        (row + 3, a30, a31, a32, a33),
                        (row + 4, a40, a41, a42, a43),
                        (row + 5, a50, a51, a52, a53),
                    ];
                    if RAW_I32 {
                        for (r, r0, r1, r2, r3) in rows_acc {
                            let op = out_i32.add(r * out_stride + col);
                            store_i32_16(r0, op, 16);
                            store_i32_16(r1, op.add(16), 16);
                            store_i32_16(r2, op.add(32), 16);
                            store_i32_16(r3, op.add(48), 16);
                        }
                    } else {
                        let ws0 = _mm512_loadu_ps(ws_base.add(col));
                        let ws1 = _mm512_loadu_ps(ws_base.add(col + 16));
                        let ws2 = _mm512_loadu_ps(ws_base.add(col + 32));
                        let ws3 = _mm512_loadu_ps(ws_base.add(col + 48));
                        let wc0 = _mm512_loadu_ps(wc_base.add(col));
                        let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));
                        let wc2 = _mm512_loadu_ps(wc_base.add(col + 32));
                        let wc3 = _mm512_loadu_ps(wc_base.add(col + 48));
                        for (r, r0, r1, r2, r3) in rows_acc {
                            let xs = _mm512_set1_ps(x_scales[r]);
                            let xm = _mm512_set1_ps(x_mins[r]);
                            let op = out_f32.add(r * out_stride + col);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r0, xs, xm, ws0, wc0, bp0, op, 16);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r1, xs, xm, ws1, wc1, bp1, op.add(16), 16);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r2, xs, xm, ws2, wc2, bp2, op.add(32), 16);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r3, xs, xm, ws3, wc3, bp3, op.add(48), 16);
                        }
                    }
                    row += 6;
                }
                if row + 4 <= n {
                    let z = _mm512_setzero_si512();
                    let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
                    let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);
                    let (mut a20, mut a21, mut a22, mut a23) = (z, z, z, z);
                    let (mut a30, mut a31, mut a32, mut a33) = (z, z, z, z);

                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let xp2 = x_base.add((row + 2) * k_pad4).cast::<i32>();
                    let xp3 = x_base.add((row + 3) * k_pad4).cast::<i32>();

                    let (mut wp0, mut wp1, mut wp2, mut wp3) = (wb0, wb1, wb2, wb3);
                    let mut kg = 0usize;
                    while kg + 2 <= k_groups {
                        let x0 = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg)));
                        let x1 = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg)));
                        let x2 = _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg)));
                        let x3 = _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg)));

                        let w0 = _mm512_load_si512(wp0.cast::<__m512i>());
                        a00 = _mm512_dpbusd_epi32(a00, x0, w0);
                        a10 = _mm512_dpbusd_epi32(a10, x1, w0);
                        a20 = _mm512_dpbusd_epi32(a20, x2, w0);
                        a30 = _mm512_dpbusd_epi32(a30, x3, w0);

                        let w1 = _mm512_load_si512(wp1.cast::<__m512i>());
                        a01 = _mm512_dpbusd_epi32(a01, x0, w1);
                        a11 = _mm512_dpbusd_epi32(a11, x1, w1);
                        a21 = _mm512_dpbusd_epi32(a21, x2, w1);
                        a31 = _mm512_dpbusd_epi32(a31, x3, w1);

                        let w2 = _mm512_load_si512(wp2.cast::<__m512i>());
                        a02 = _mm512_dpbusd_epi32(a02, x0, w2);
                        a12 = _mm512_dpbusd_epi32(a12, x1, w2);
                        a22 = _mm512_dpbusd_epi32(a22, x2, w2);
                        a32 = _mm512_dpbusd_epi32(a32, x3, w2);

                        let w3 = _mm512_load_si512(wp3.cast::<__m512i>());
                        a03 = _mm512_dpbusd_epi32(a03, x0, w3);
                        a13 = _mm512_dpbusd_epi32(a13, x1, w3);
                        a23 = _mm512_dpbusd_epi32(a23, x2, w3);
                        a33 = _mm512_dpbusd_epi32(a33, x3, w3);

                        let x0b = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg + 1)));
                        let x1b = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg + 1)));
                        let x2b = _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg + 1)));
                        let x3b = _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg + 1)));

                        let w0b = _mm512_load_si512(wp0.add(64).cast::<__m512i>());
                        a00 = _mm512_dpbusd_epi32(a00, x0b, w0b);
                        a10 = _mm512_dpbusd_epi32(a10, x1b, w0b);
                        a20 = _mm512_dpbusd_epi32(a20, x2b, w0b);
                        a30 = _mm512_dpbusd_epi32(a30, x3b, w0b);

                        let w1b = _mm512_load_si512(wp1.add(64).cast::<__m512i>());
                        a01 = _mm512_dpbusd_epi32(a01, x0b, w1b);
                        a11 = _mm512_dpbusd_epi32(a11, x1b, w1b);
                        a21 = _mm512_dpbusd_epi32(a21, x2b, w1b);
                        a31 = _mm512_dpbusd_epi32(a31, x3b, w1b);

                        let w2b = _mm512_load_si512(wp2.add(64).cast::<__m512i>());
                        a02 = _mm512_dpbusd_epi32(a02, x0b, w2b);
                        a12 = _mm512_dpbusd_epi32(a12, x1b, w2b);
                        a22 = _mm512_dpbusd_epi32(a22, x2b, w2b);
                        a32 = _mm512_dpbusd_epi32(a32, x3b, w2b);

                        let w3b = _mm512_load_si512(wp3.add(64).cast::<__m512i>());
                        a03 = _mm512_dpbusd_epi32(a03, x0b, w3b);
                        a13 = _mm512_dpbusd_epi32(a13, x1b, w3b);
                        a23 = _mm512_dpbusd_epi32(a23, x2b, w3b);
                        a33 = _mm512_dpbusd_epi32(a33, x3b, w3b);

                        wp0 = wp0.add(128);
                        wp1 = wp1.add(128);
                        wp2 = wp2.add(128);
                        wp3 = wp3.add(128);
                        kg += 2;
                    }
                    if kg < k_groups {
                        let x0 = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg)));
                        let x1 = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg)));
                        let x2 = _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg)));
                        let x3 = _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg)));

                        let w0 = _mm512_load_si512(wp0.cast::<__m512i>());
                        a00 = _mm512_dpbusd_epi32(a00, x0, w0);
                        a10 = _mm512_dpbusd_epi32(a10, x1, w0);
                        a20 = _mm512_dpbusd_epi32(a20, x2, w0);
                        a30 = _mm512_dpbusd_epi32(a30, x3, w0);

                        let w1 = _mm512_load_si512(wp1.cast::<__m512i>());
                        a01 = _mm512_dpbusd_epi32(a01, x0, w1);
                        a11 = _mm512_dpbusd_epi32(a11, x1, w1);
                        a21 = _mm512_dpbusd_epi32(a21, x2, w1);
                        a31 = _mm512_dpbusd_epi32(a31, x3, w1);

                        let w2 = _mm512_load_si512(wp2.cast::<__m512i>());
                        a02 = _mm512_dpbusd_epi32(a02, x0, w2);
                        a12 = _mm512_dpbusd_epi32(a12, x1, w2);
                        a22 = _mm512_dpbusd_epi32(a22, x2, w2);
                        a32 = _mm512_dpbusd_epi32(a32, x3, w2);

                        let w3 = _mm512_load_si512(wp3.cast::<__m512i>());
                        a03 = _mm512_dpbusd_epi32(a03, x0, w3);
                        a13 = _mm512_dpbusd_epi32(a13, x1, w3);
                        a23 = _mm512_dpbusd_epi32(a23, x2, w3);
                        a33 = _mm512_dpbusd_epi32(a33, x3, w3);
                    }

                    let rows_acc = [
                        (row, a00, a01, a02, a03),
                        (row + 1, a10, a11, a12, a13),
                        (row + 2, a20, a21, a22, a23),
                        (row + 3, a30, a31, a32, a33),
                    ];
                    if RAW_I32 {
                        for (r, r0, r1, r2, r3) in rows_acc {
                            let op = out_i32.add(r * out_stride + col);
                            store_i32_16(r0, op, 16);
                            store_i32_16(r1, op.add(16), 16);
                            store_i32_16(r2, op.add(32), 16);
                            store_i32_16(r3, op.add(48), 16);
                        }
                    } else {
                        let ws0 = _mm512_loadu_ps(ws_base.add(col));
                        let ws1 = _mm512_loadu_ps(ws_base.add(col + 16));
                        let ws2 = _mm512_loadu_ps(ws_base.add(col + 32));
                        let ws3 = _mm512_loadu_ps(ws_base.add(col + 48));
                        let wc0 = _mm512_loadu_ps(wc_base.add(col));
                        let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));
                        let wc2 = _mm512_loadu_ps(wc_base.add(col + 32));
                        let wc3 = _mm512_loadu_ps(wc_base.add(col + 48));
                        for (r, r0, r1, r2, r3) in rows_acc {
                            let xs = _mm512_set1_ps(x_scales[r]);
                            let xm = _mm512_set1_ps(x_mins[r]);
                            let op = out_f32.add(r * out_stride + col);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r0, xs, xm, ws0, wc0, bp0, op, 16);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r1, xs, xm, ws1, wc1, bp1, op.add(16), 16);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r2, xs, xm, ws2, wc2, bp2, op.add(32), 16);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r3, xs, xm, ws3, wc3, bp3, op.add(48), 16);
                        }
                    }
                    row += 4;
                }

                if row + 2 <= n {
                    let z = _mm512_setzero_si512();
                    let (mut a00, mut a01, mut a02, mut a03) = (z, z, z, z);
                    let (mut a10, mut a11, mut a12, mut a13) = (z, z, z, z);

                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let (mut wp0, mut wp1, mut wp2, mut wp3) = (wb0, wb1, wb2, wb3);
                    for kg in 0..k_groups {
                        let x0 = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg)));
                        let x1 = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg)));

                        let w0 = _mm512_load_si512(wp0.cast::<__m512i>());
                        a00 = _mm512_dpbusd_epi32(a00, x0, w0);
                        a10 = _mm512_dpbusd_epi32(a10, x1, w0);

                        let w1 = _mm512_load_si512(wp1.cast::<__m512i>());
                        a01 = _mm512_dpbusd_epi32(a01, x0, w1);
                        a11 = _mm512_dpbusd_epi32(a11, x1, w1);

                        let w2 = _mm512_load_si512(wp2.cast::<__m512i>());
                        a02 = _mm512_dpbusd_epi32(a02, x0, w2);
                        a12 = _mm512_dpbusd_epi32(a12, x1, w2);

                        let w3 = _mm512_load_si512(wp3.cast::<__m512i>());
                        a03 = _mm512_dpbusd_epi32(a03, x0, w3);
                        a13 = _mm512_dpbusd_epi32(a13, x1, w3);

                        wp0 = wp0.add(64);
                        wp1 = wp1.add(64);
                        wp2 = wp2.add(64);
                        wp3 = wp3.add(64);
                    }
                    let rows_acc = [
                        (row, a00, a01, a02, a03),
                        (row + 1, a10, a11, a12, a13),
                    ];
                    if RAW_I32 {
                        for (r, r0, r1, r2, r3) in rows_acc {
                            let op = out_i32.add(r * out_stride + col);
                            store_i32_16(r0, op, 16);
                            store_i32_16(r1, op.add(16), 16);
                            store_i32_16(r2, op.add(32), 16);
                            store_i32_16(r3, op.add(48), 16);
                        }
                    } else {
                        let ws0 = _mm512_loadu_ps(ws_base.add(col));
                        let ws1 = _mm512_loadu_ps(ws_base.add(col + 16));
                        let ws2 = _mm512_loadu_ps(ws_base.add(col + 32));
                        let ws3 = _mm512_loadu_ps(ws_base.add(col + 48));
                        let wc0 = _mm512_loadu_ps(wc_base.add(col));
                        let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));
                        let wc2 = _mm512_loadu_ps(wc_base.add(col + 32));
                        let wc3 = _mm512_loadu_ps(wc_base.add(col + 48));
                        for (r, r0, r1, r2, r3) in rows_acc {
                            let xs = _mm512_set1_ps(x_scales[r]);
                            let xm = _mm512_set1_ps(x_mins[r]);
                            let op = out_f32.add(r * out_stride + col);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r0, xs, xm, ws0, wc0, bp0, op, 16);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r1, xs, xm, ws1, wc1, bp1, op.add(16), 16);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r2, xs, xm, ws2, wc2, bp2, op.add(32), 16);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r3, xs, xm, ws3, wc3, bp3, op.add(48), 16);
                        }
                    }
                    row += 2;
                }

                if row < n {
                    let z = _mm512_setzero_si512();
                    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                    let xp = x_base.add(row * k_pad4).cast::<i32>();
                    let (mut wp0, mut wp1, mut wp2, mut wp3) = (wb0, wb1, wb2, wb3);
                    for kg in 0..k_groups {
                        let xv = _mm512_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_load_si512(wp0.cast::<__m512i>()));
                        a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_load_si512(wp1.cast::<__m512i>()));
                        a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_load_si512(wp2.cast::<__m512i>()));
                        a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_load_si512(wp3.cast::<__m512i>()));
                        wp0 = wp0.add(64);
                        wp1 = wp1.add(64);
                        wp2 = wp2.add(64);
                        wp3 = wp3.add(64);
                    }
                    if RAW_I32 {
                        let op = out_i32.add(row * out_stride + col);
                        store_i32_16(a0, op, 16);
                        store_i32_16(a1, op.add(16), 16);
                        store_i32_16(a2, op.add(32), 16);
                        store_i32_16(a3, op.add(48), 16);
                    } else {
                        let ws0 = _mm512_loadu_ps(ws_base.add(col));
                        let ws1 = _mm512_loadu_ps(ws_base.add(col + 16));
                        let ws2 = _mm512_loadu_ps(ws_base.add(col + 32));
                        let ws3 = _mm512_loadu_ps(ws_base.add(col + 48));
                        let wc0 = _mm512_loadu_ps(wc_base.add(col));
                        let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));
                        let wc2 = _mm512_loadu_ps(wc_base.add(col + 32));
                        let wc3 = _mm512_loadu_ps(wc_base.add(col + 48));
                        let xs = _mm512_set1_ps(x_scales[row]);
                        let xm = _mm512_set1_ps(x_mins[row]);
                        let op = out_f32.add(row * out_stride + col);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(a0, xs, xm, ws0, wc0, bp0, op, 16);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(a1, xs, xm, ws1, wc1, bp1, op.add(16), 16);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(a2, xs, xm, ws2, wc2, bp2, op.add(32), 16);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(a3, xs, xm, ws3, wc3, bp3, op.add(48), 16);
                    }
                }
                ob += 4;
            }

            if ob + 2 <= ob_end && (ob + 2) * 16 <= d_out {
                let col = ob * 16;
                let wb0 = w_base.add(ob * block_bytes);
                let wb1 = wb0.add(block_bytes);
                let bp0 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };
                let bp1 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col + 16) };

                let mut row = 0usize;
                while row + 4 <= n {
                    let z = _mm512_setzero_si512();
                    let (mut a00, mut a01) = (z, z);
                    let (mut a10, mut a11) = (z, z);
                    let (mut a20, mut a21) = (z, z);
                    let (mut a30, mut a31) = (z, z);

                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let xp2 = x_base.add((row + 2) * k_pad4).cast::<i32>();
                    let xp3 = x_base.add((row + 3) * k_pad4).cast::<i32>();
                    let (mut wp0, mut wp1) = (wb0, wb1);
                    for kg in 0..k_groups {
                        let x0 = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg)));
                        let x1 = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg)));
                        let x2 = _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg)));
                        let x3 = _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg)));

                        let w0 = _mm512_load_si512(wp0.cast::<__m512i>());
                        a00 = _mm512_dpbusd_epi32(a00, x0, w0);
                        a10 = _mm512_dpbusd_epi32(a10, x1, w0);
                        a20 = _mm512_dpbusd_epi32(a20, x2, w0);
                        a30 = _mm512_dpbusd_epi32(a30, x3, w0);

                        let w1 = _mm512_load_si512(wp1.cast::<__m512i>());
                        a01 = _mm512_dpbusd_epi32(a01, x0, w1);
                        a11 = _mm512_dpbusd_epi32(a11, x1, w1);
                        a21 = _mm512_dpbusd_epi32(a21, x2, w1);
                        a31 = _mm512_dpbusd_epi32(a31, x3, w1);

                        wp0 = wp0.add(64);
                        wp1 = wp1.add(64);
                    }
                    let rows_acc = [
                        (row, a00, a01),
                        (row + 1, a10, a11),
                        (row + 2, a20, a21),
                        (row + 3, a30, a31),
                    ];
                    if RAW_I32 {
                        for (r, r0, r1) in rows_acc {
                            let op = out_i32.add(r * out_stride + col);
                            store_i32_16(r0, op, 16);
                            store_i32_16(r1, op.add(16), 16);
                        }
                    } else {
                        let ws0 = _mm512_loadu_ps(ws_base.add(col));
                        let ws1 = _mm512_loadu_ps(ws_base.add(col + 16));
                        let wc0 = _mm512_loadu_ps(wc_base.add(col));
                        let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));
                        for (r, r0, r1) in rows_acc {
                            let xs = _mm512_set1_ps(x_scales[r]);
                            let xm = _mm512_set1_ps(x_mins[r]);
                            let op = out_f32.add(r * out_stride + col);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r0, xs, xm, ws0, wc0, bp0, op, 16);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r1, xs, xm, ws1, wc1, bp1, op.add(16), 16);
                        }
                    }
                    row += 4;
                }

                if row + 2 <= n {
                    let z = _mm512_setzero_si512();
                    let (mut a00, mut a01) = (z, z);
                    let (mut a10, mut a11) = (z, z);
                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let (mut wp0, mut wp1) = (wb0, wb1);
                    for kg in 0..k_groups {
                        let x0 = _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg)));
                        let x1 = _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg)));
                        let w0 = _mm512_load_si512(wp0.cast::<__m512i>());
                        a00 = _mm512_dpbusd_epi32(a00, x0, w0);
                        a10 = _mm512_dpbusd_epi32(a10, x1, w0);
                        let w1 = _mm512_load_si512(wp1.cast::<__m512i>());
                        a01 = _mm512_dpbusd_epi32(a01, x0, w1);
                        a11 = _mm512_dpbusd_epi32(a11, x1, w1);
                        wp0 = wp0.add(64);
                        wp1 = wp1.add(64);
                    }
                    let rows_acc = [(row, a00, a01), (row + 1, a10, a11)];
                    if RAW_I32 {
                        for (r, r0, r1) in rows_acc {
                            let op = out_i32.add(r * out_stride + col);
                            store_i32_16(r0, op, 16);
                            store_i32_16(r1, op.add(16), 16);
                        }
                    } else {
                        let ws0 = _mm512_loadu_ps(ws_base.add(col));
                        let ws1 = _mm512_loadu_ps(ws_base.add(col + 16));
                        let wc0 = _mm512_loadu_ps(wc_base.add(col));
                        let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));
                        for (r, r0, r1) in rows_acc {
                            let xs = _mm512_set1_ps(x_scales[r]);
                            let xm = _mm512_set1_ps(x_mins[r]);
                            let op = out_f32.add(r * out_stride + col);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r0, xs, xm, ws0, wc0, bp0, op, 16);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(r1, xs, xm, ws1, wc1, bp1, op.add(16), 16);
                        }
                    }
                    row += 2;
                }

                if row < n {
                    let z = _mm512_setzero_si512();
                    let (mut a0, mut a1) = (z, z);
                    let xp = x_base.add(row * k_pad4).cast::<i32>();
                    let (mut wp0, mut wp1) = (wb0, wb1);
                    for kg in 0..k_groups {
                        let xv = _mm512_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_load_si512(wp0.cast::<__m512i>()));
                        a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_load_si512(wp1.cast::<__m512i>()));
                        wp0 = wp0.add(64);
                        wp1 = wp1.add(64);
                    }
                    if RAW_I32 {
                        let op = out_i32.add(row * out_stride + col);
                        store_i32_16(a0, op, 16);
                        store_i32_16(a1, op.add(16), 16);
                    } else {
                        let ws0 = _mm512_loadu_ps(ws_base.add(col));
                        let ws1 = _mm512_loadu_ps(ws_base.add(col + 16));
                        let wc0 = _mm512_loadu_ps(wc_base.add(col));
                        let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));
                        let xs = _mm512_set1_ps(x_scales[row]);
                        let xm = _mm512_set1_ps(x_mins[row]);
                        let op = out_f32.add(row * out_stride + col);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(a0, xs, xm, ws0, wc0, bp0, op, 16);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(a1, xs, xm, ws1, wc1, bp1, op.add(16), 16);
                    }
                }
                ob += 2;
            }

            while ob < ob_end {
                let col = ob * 16;
                let valid = (d_out - col).min(16);
                let wb0 = w_base.add(ob * block_bytes);
                let bp0 = if b_base.is_null() { core::ptr::null() } else { b_base.add(col) };

                let mut row = 0usize;
                while row + 4 <= n {
                    let z = _mm512_setzero_si512();
                    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let xp2 = x_base.add((row + 2) * k_pad4).cast::<i32>();
                    let xp3 = x_base.add((row + 3) * k_pad4).cast::<i32>();
                    let mut wp = wb0;
                    for kg in 0..k_groups {
                        let w0 = _mm512_load_si512(wp.cast::<__m512i>());
                        a0 = _mm512_dpbusd_epi32(
                            a0,
                            _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg))),
                            w0,
                        );
                        a1 = _mm512_dpbusd_epi32(
                            a1,
                            _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg))),
                            w0,
                        );
                        a2 = _mm512_dpbusd_epi32(
                            a2,
                            _mm512_set1_epi32(core::ptr::read_unaligned(xp2.add(kg))),
                            w0,
                        );
                        a3 = _mm512_dpbusd_epi32(
                            a3,
                            _mm512_set1_epi32(core::ptr::read_unaligned(xp3.add(kg))),
                            w0,
                        );
                        wp = wp.add(64);
                    }
                    let rows_acc = [(row, a0), (row + 1, a1), (row + 2, a2), (row + 3, a3)];
                    if RAW_I32 {
                        for (r, acc) in rows_acc {
                            store_i32_16(acc, out_i32.add(r * out_stride + col), valid);
                        }
                    } else {
                        let ws0 = _mm512_loadu_ps(ws_base.add(col));
                        let wc0 = _mm512_loadu_ps(wc_base.add(col));
                        for (r, acc) in rows_acc {
                            let xs = _mm512_set1_ps(x_scales[r]);
                            let xm = _mm512_set1_ps(x_mins[r]);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(
                                acc,
                                xs,
                                xm,
                                ws0,
                                wc0,
                                bp0,
                                out_f32.add(r * out_stride + col),
                                valid,
                            );
                        }
                    }
                    row += 4;
                }
                if row + 2 <= n {
                    let z = _mm512_setzero_si512();
                    let (mut a0, mut a1) = (z, z);
                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let mut wp = wb0;
                    for kg in 0..k_groups {
                        let w0 = _mm512_load_si512(wp.cast::<__m512i>());
                        a0 = _mm512_dpbusd_epi32(
                            a0,
                            _mm512_set1_epi32(core::ptr::read_unaligned(xp0.add(kg))),
                            w0,
                        );
                        a1 = _mm512_dpbusd_epi32(
                            a1,
                            _mm512_set1_epi32(core::ptr::read_unaligned(xp1.add(kg))),
                            w0,
                        );
                        wp = wp.add(64);
                    }
                    if RAW_I32 {
                        store_i32_16(a0, out_i32.add(row * out_stride + col), valid);
                        store_i32_16(a1, out_i32.add((row + 1) * out_stride + col), valid);
                    } else {
                        let ws0 = _mm512_loadu_ps(ws_base.add(col));
                        let wc0 = _mm512_loadu_ps(wc_base.add(col));
                        for (r, acc) in [(row, a0), (row + 1, a1)] {
                            let xs = _mm512_set1_ps(x_scales[r]);
                            let xm = _mm512_set1_ps(x_mins[r]);
                            store_dequant_16::<ACCUMULATE_RESIDUAL>(
                                acc,
                                xs,
                                xm,
                                ws0,
                                wc0,
                                bp0,
                                out_f32.add(r * out_stride + col),
                                valid,
                            );
                        }
                    }
                    row += 2;
                }
                if row < n {
                    let mut a0 = _mm512_setzero_si512();
                    let xp = x_base.add(row * k_pad4).cast::<i32>();
                    let mut wp = wb0;
                    for kg in 0..k_groups {
                        let xv = _mm512_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_load_si512(wp.cast::<__m512i>()));
                        wp = wp.add(64);
                    }
                    if RAW_I32 {
                        store_i32_16(a0, out_i32.add(row * out_stride + col), valid);
                    } else {
                        let ws0 = _mm512_loadu_ps(ws_base.add(col));
                        let wc0 = _mm512_loadu_ps(wc_base.add(col));
                        let xs = _mm512_set1_ps(x_scales[row]);
                        let xm = _mm512_set1_ps(x_mins[row]);
                        store_dequant_16::<ACCUMULATE_RESIDUAL>(
                            a0,
                            xs,
                            xm,
                            ws0,
                            wc0,
                            bp0,
                            out_f32.add(row * out_stride + col),
                            valid,
                        );
                    }
                }
                ob += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_u7 {
    use super::*;

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn quantize_row_u7_known_scale_inline(
        d_in: usize,
        k_pad4: usize,
        xp: *const f32,
        x_min: f32,
        inv_scale: f32,
        dp: *mut u8,
    ) {
        if inv_scale < U7_WIDE_RANGE_INV_THRESH {
            unsafe { quantize_row_u7_wide_range(d_in, k_pad4, xp, x_min, inv_scale, dp) };
            return;
        }
        let zero = _mm256_setzero_ps();
        let v127 = _mm256_set1_ps(127.0);
        let vmin = _mm256_set1_ps(x_min);
        let vinv = _mm256_set1_ps(inv_scale);
        unsafe {
            let mut i = 0usize;
            while i + 16 <= d_in {
                let v0 = _mm256_loadu_ps(xp.add(i));
                let v1 = _mm256_loadu_ps(xp.add(i + 8));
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
                let qb = _mm_packus_epi16(
                    _mm256_castsi256_si128(p16),
                    _mm256_extracti128_si256(p16, 1),
                );
                _mm_storeu_si128(dp.add(i).cast::<__m128i>(), qb);
                i += 16;
            }
            while i < d_in {
                let q = ((*xp.add(i) - x_min) * inv_scale)
                    .round_ties_even()
                    .clamp(0.0, 127.0) as u8;
                *dp.add(i) = q;
                i += 1;
            }
            while i < k_pad4 {
                *dp.add(i) = 0;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn quantize_row_u7_known_scale(
        d_in: usize,
        k_pad4: usize,
        xp: *const f32,
        x_min: f32,
        inv_scale: f32,
        dp: *mut u8,
    ) {
        unsafe { quantize_row_u7_known_scale_inline(d_in, k_pad4, xp, x_min, inv_scale, dp) }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn quantize_activations_u7(
        n: usize,
        d_in: usize,
        k_pad4: usize,
        x_f32: &[f32],
        x_u7: &mut [u8],
        x_scales: &mut [f32],
        x_mins: &mut [f32],
    ) {
        unsafe {
            for r in 0..n {
                let xp = x_f32.as_ptr().add(r * d_in);
                let dp = x_u7.as_mut_ptr().add(r * k_pad4);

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
                    core::ptr::write_bytes(dp, 0, k_pad4);
                } else {
                    quantize_row_u7_known_scale_inline(d_in, k_pad4, xp, x_min, inv_scale, dp);
                }
            }
        }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn store_i32_8(acc: __m256i, dst: *mut i32, valid: usize) {
        unsafe {
            if valid >= 8 {
                _mm256_storeu_si256(dst.cast::<__m256i>(), acc);
            } else if valid > 0 {
                let mut tmp = [0i32; 8];
                _mm256_storeu_si256(tmp.as_mut_ptr().cast::<__m256i>(), acc);
                core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn store_dequant_8<const ACCUMULATE_RESIDUAL: bool>(
        acc: __m256i,
        xs: __m256,
        xm: __m256,
        ws: __m256,
        wc: __m256,
        bias_ptr: *const f32,
        dst: *mut f32,
        valid: usize,
    ) {
        if valid == 0 {
            return;
        }
        let f = _mm256_cvtepi32_ps(acc);
        let mut y = _mm256_fmadd_ps(f, _mm256_mul_ps(xs, ws), _mm256_mul_ps(xm, wc));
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

    /// 4x16 register-blocked AVX2 W8/u7 GEMM (`vpmaddubsw` + `vpmaddwd(..., ones)` + `vpaddd`).
    /// Never saturates because `u7 <= 127` implies `|x0*w0 + x1*w1| <= 127 * 127 * 2 = 32,258 <= 32,767`.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn gemm_w8u7_impl<const RAW_I32: bool, const ACCUMULATE_RESIDUAL: bool>(
        n: usize,
        w_q: &PackedI8Matrix,
        ob_start: usize,
        ob_end: usize,
        out_stride: usize,
        x_u7: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
        bias: Option<&[f32]>,
        out_f32: *mut f32,
        out_i32: *mut i32,
    ) {
        let d_out = w_q.d_out;
        let k_pad4 = w_q.k_pad4;
        let k_groups = k_pad4 / 4;
        let block_bytes = k_groups * 64;
        let w_base = w_q.weights.as_slice().as_ptr();
        let ws_base = w_q.w_scale.as_slice().as_ptr();
        let wc_base = w_q.w_sum_scaled.as_slice().as_ptr();
        let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
        let x_base = x_u7.as_ptr();
        let ones = _mm256_set1_epi16(1);

        unsafe {
            // Specialized n == 1 multi-block GEMV fast path (1x64 / 1x32 / 1x16):
            // 8 YMM accumulators + ones + xv + 2 scratch = 12 <= 16 YMMs (0 spills),
            // cutting x_u7 reloads by 4x with bit-exact ascending K accumulation order.
            if n == 1 {
                let xp = x_base.cast::<i32>();
                let mut ob = ob_start;
                while ob + 4 <= ob_end && (ob + 4) * 16 <= d_out {
                    let col = ob * 16;
                    let z = _mm256_setzero_si256();
                    let (mut a0l, mut a0h) = (z, z);
                    let (mut a1l, mut a1h) = (z, z);
                    let (mut a2l, mut a2h) = (z, z);
                    let (mut a3l, mut a3h) = (z, z);

                    let wb0 = w_base.add(ob * block_bytes);
                    let wb1 = wb0.add(block_bytes);
                    let wb2 = wb1.add(block_bytes);
                    let wb3 = wb2.add(block_bytes);
                    for kg in 0..k_groups {
                        let off = kg * 64;
                        let xv = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        let p0l = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb0.add(off).cast::<__m256i>()));
                        a0l = _mm256_add_epi32(a0l, _mm256_madd_epi16(p0l, ones));
                        let p0h = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb0.add(off + 32).cast::<__m256i>()));
                        a0h = _mm256_add_epi32(a0h, _mm256_madd_epi16(p0h, ones));

                        let p1l = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb1.add(off).cast::<__m256i>()));
                        a1l = _mm256_add_epi32(a1l, _mm256_madd_epi16(p1l, ones));
                        let p1h = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb1.add(off + 32).cast::<__m256i>()));
                        a1h = _mm256_add_epi32(a1h, _mm256_madd_epi16(p1h, ones));

                        let p2l = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb2.add(off).cast::<__m256i>()));
                        a2l = _mm256_add_epi32(a2l, _mm256_madd_epi16(p2l, ones));
                        let p2h = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb2.add(off + 32).cast::<__m256i>()));
                        a2h = _mm256_add_epi32(a2h, _mm256_madd_epi16(p2h, ones));

                        let p3l = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb3.add(off).cast::<__m256i>()));
                        a3l = _mm256_add_epi32(a3l, _mm256_madd_epi16(p3l, ones));
                        let p3h = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb3.add(off + 32).cast::<__m256i>()));
                        a3h = _mm256_add_epi32(a3h, _mm256_madd_epi16(p3h, ones));
                    }

                    let accs = [a0l, a0h, a1l, a1h, a2l, a2h, a3l, a3h];
                    if RAW_I32 {
                        let op = out_i32.add(col);
                        for (i, &acc) in accs.iter().enumerate() {
                            store_i32_8(acc, op.add(i * 8), 8);
                        }
                    } else {
                        let xs = _mm256_set1_ps(x_scales[0]);
                        let xm = _mm256_set1_ps(x_mins[0]);
                        let op = out_f32.add(col);
                        for (i, &acc) in accs.iter().enumerate() {
                            let c_off = col + i * 8;
                            let ws = _mm256_loadu_ps(ws_base.add(c_off));
                            let wc = _mm256_loadu_ps(wc_base.add(c_off));
                            let bp = if b_base.is_null() {
                                core::ptr::null()
                            } else {
                                b_base.add(c_off)
                            };
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(acc, xs, xm, ws, wc, bp, op.add(i * 8), 8);
                        }
                    }
                    ob += 4;
                }

                if ob + 2 <= ob_end && (ob + 2) * 16 <= d_out {
                    let col = ob * 16;
                    let z = _mm256_setzero_si256();
                    let (mut a0l, mut a0h) = (z, z);
                    let (mut a1l, mut a1h) = (z, z);

                    let wb0 = w_base.add(ob * block_bytes);
                    let wb1 = wb0.add(block_bytes);
                    for kg in 0..k_groups {
                        let off = kg * 64;
                        let xv = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        let p0l = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb0.add(off).cast::<__m256i>()));
                        a0l = _mm256_add_epi32(a0l, _mm256_madd_epi16(p0l, ones));
                        let p0h = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb0.add(off + 32).cast::<__m256i>()));
                        a0h = _mm256_add_epi32(a0h, _mm256_madd_epi16(p0h, ones));

                        let p1l = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb1.add(off).cast::<__m256i>()));
                        a1l = _mm256_add_epi32(a1l, _mm256_madd_epi16(p1l, ones));
                        let p1h = _mm256_maddubs_epi16(xv, _mm256_load_si256(wb1.add(off + 32).cast::<__m256i>()));
                        a1h = _mm256_add_epi32(a1h, _mm256_madd_epi16(p1h, ones));
                    }

                    let accs = [a0l, a0h, a1l, a1h];
                    if RAW_I32 {
                        let op = out_i32.add(col);
                        for (i, &acc) in accs.iter().enumerate() {
                            store_i32_8(acc, op.add(i * 8), 8);
                        }
                    } else {
                        let xs = _mm256_set1_ps(x_scales[0]);
                        let xm = _mm256_set1_ps(x_mins[0]);
                        let op = out_f32.add(col);
                        for (i, &acc) in accs.iter().enumerate() {
                            let c_off = col + i * 8;
                            let ws = _mm256_loadu_ps(ws_base.add(c_off));
                            let wc = _mm256_loadu_ps(wc_base.add(c_off));
                            let bp = if b_base.is_null() {
                                core::ptr::null()
                            } else {
                                b_base.add(c_off)
                            };
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(acc, xs, xm, ws, wc, bp, op.add(i * 8), 8);
                        }
                    }
                    ob += 2;
                }

                while ob < ob_end {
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
                    let mut al = _mm256_setzero_si256();
                    let mut ah = _mm256_setzero_si256();
                    let mut wp = w_base.add(ob * block_bytes);
                    for kg in 0..k_groups {
                        let xv = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        let w_lo = _mm256_load_si256(wp.cast::<__m256i>());
                        let w_hi = _mm256_load_si256(wp.add(32).cast::<__m256i>());
                        al = _mm256_add_epi32(al, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w_lo), ones));
                        ah = _mm256_add_epi32(ah, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w_hi), ones));
                        wp = wp.add(64);
                    }
                    if RAW_I32 {
                        let op = out_i32.add(col);
                        store_i32_8(al, op, v_lo);
                        if v_hi > 0 {
                            store_i32_8(ah, op.add(8), v_hi);
                        }
                    } else {
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        let xs = _mm256_set1_ps(x_scales[0]);
                        let xm = _mm256_set1_ps(x_mins[0]);
                        let op = out_f32.add(col);
                        store_dequant_8::<ACCUMULATE_RESIDUAL>(al, xs, xm, ws_lo, wc_lo, bp_lo, op, v_lo);
                        if v_hi > 0 {
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(ah, xs, xm, ws_hi, wc_hi, bp_hi, op.add(8), v_hi);
                        }
                    }
                    ob += 1;
                }
                return;
            }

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
                let wb = w_base.add(ob * block_bytes);

                let mut row = 0usize;
                while row + 4 <= n {
                    let z = _mm256_setzero_si256();
                    let (mut a0l, mut a0h) = (z, z);
                    let (mut a1l, mut a1h) = (z, z);
                    let (mut a2l, mut a2h) = (z, z);
                    let (mut a3l, mut a3h) = (z, z);

                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let xp2 = x_base.add((row + 2) * k_pad4).cast::<i32>();
                    let xp3 = x_base.add((row + 3) * k_pad4).cast::<i32>();
                    let mut wp = wb;
                    for kg in 0..k_groups {
                        let w_lo = _mm256_load_si256(wp.cast::<__m256i>());
                        let w_hi = _mm256_load_si256(wp.add(32).cast::<__m256i>());

                        let x0 = _mm256_set1_epi32(core::ptr::read_unaligned(xp0.add(kg)));
                        a0l = _mm256_add_epi32(a0l, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w_lo), ones));
                        a0h = _mm256_add_epi32(a0h, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w_hi), ones));

                        let x1 = _mm256_set1_epi32(core::ptr::read_unaligned(xp1.add(kg)));
                        a1l = _mm256_add_epi32(a1l, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w_lo), ones));
                        a1h = _mm256_add_epi32(a1h, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w_hi), ones));

                        let x2 = _mm256_set1_epi32(core::ptr::read_unaligned(xp2.add(kg)));
                        a2l = _mm256_add_epi32(a2l, _mm256_madd_epi16(_mm256_maddubs_epi16(x2, w_lo), ones));
                        a2h = _mm256_add_epi32(a2h, _mm256_madd_epi16(_mm256_maddubs_epi16(x2, w_hi), ones));

                        let x3 = _mm256_set1_epi32(core::ptr::read_unaligned(xp3.add(kg)));
                        a3l = _mm256_add_epi32(a3l, _mm256_madd_epi16(_mm256_maddubs_epi16(x3, w_lo), ones));
                        a3h = _mm256_add_epi32(a3h, _mm256_madd_epi16(_mm256_maddubs_epi16(x3, w_hi), ones));

                        wp = wp.add(64);
                    }

                    let rows_acc = [
                        (row, a0l, a0h),
                        (row + 1, a1l, a1h),
                        (row + 2, a2l, a2h),
                        (row + 3, a3l, a3h),
                    ];
                    if RAW_I32 {
                        for (r, al, ah) in rows_acc {
                            let op = out_i32.add(r * out_stride + col);
                            store_i32_8(al, op, v_lo);
                            if v_hi > 0 {
                                store_i32_8(ah, op.add(8), v_hi);
                            }
                        }
                    } else {
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        for (r, al, ah) in rows_acc {
                            let xs = _mm256_set1_ps(x_scales[r]);
                            let xm = _mm256_set1_ps(x_mins[r]);
                            let op = out_f32.add(r * out_stride + col);
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(al, xs, xm, ws_lo, wc_lo, bp_lo, op, v_lo);
                            if v_hi > 0 {
                                store_dequant_8::<ACCUMULATE_RESIDUAL>(ah, xs, xm, ws_hi, wc_hi, bp_hi, op.add(8), v_hi);
                            }
                        }
                    }
                    row += 4;
                }

                if row + 2 <= n {
                    let z = _mm256_setzero_si256();
                    let (mut a0l, mut a0h) = (z, z);
                    let (mut a1l, mut a1h) = (z, z);
                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let mut wp = wb;
                    for kg in 0..k_groups {
                        let w_lo = _mm256_load_si256(wp.cast::<__m256i>());
                        let w_hi = _mm256_load_si256(wp.add(32).cast::<__m256i>());

                        let x0 = _mm256_set1_epi32(core::ptr::read_unaligned(xp0.add(kg)));
                        a0l = _mm256_add_epi32(a0l, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w_lo), ones));
                        a0h = _mm256_add_epi32(a0h, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w_hi), ones));

                        let x1 = _mm256_set1_epi32(core::ptr::read_unaligned(xp1.add(kg)));
                        a1l = _mm256_add_epi32(a1l, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w_lo), ones));
                        a1h = _mm256_add_epi32(a1h, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w_hi), ones));

                        wp = wp.add(64);
                    }
                    let rows_acc = [(row, a0l, a0h), (row + 1, a1l, a1h)];
                    if RAW_I32 {
                        for (r, al, ah) in rows_acc {
                            let op = out_i32.add(r * out_stride + col);
                            store_i32_8(al, op, v_lo);
                            if v_hi > 0 {
                                store_i32_8(ah, op.add(8), v_hi);
                            }
                        }
                    } else {
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        for (r, al, ah) in rows_acc {
                            let xs = _mm256_set1_ps(x_scales[r]);
                            let xm = _mm256_set1_ps(x_mins[r]);
                            let op = out_f32.add(r * out_stride + col);
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(al, xs, xm, ws_lo, wc_lo, bp_lo, op, v_lo);
                            if v_hi > 0 {
                                store_dequant_8::<ACCUMULATE_RESIDUAL>(ah, xs, xm, ws_hi, wc_hi, bp_hi, op.add(8), v_hi);
                            }
                        }
                    }
                    row += 2;
                }

                if row < n {
                    let mut al = _mm256_setzero_si256();
                    let mut ah = _mm256_setzero_si256();
                    let xp = x_base.add(row * k_pad4).cast::<i32>();
                    let mut wp = wb;
                    for kg in 0..k_groups {
                        let xv = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        let w_lo = _mm256_load_si256(wp.cast::<__m256i>());
                        let w_hi = _mm256_load_si256(wp.add(32).cast::<__m256i>());
                        al = _mm256_add_epi32(al, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w_lo), ones));
                        ah = _mm256_add_epi32(ah, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w_hi), ones));
                        wp = wp.add(64);
                    }
                    if RAW_I32 {
                        let op = out_i32.add(row * out_stride + col);
                        store_i32_8(al, op, v_lo);
                        if v_hi > 0 {
                            store_i32_8(ah, op.add(8), v_hi);
                        }
                    } else {
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        let xs = _mm256_set1_ps(x_scales[row]);
                        let xm = _mm256_set1_ps(x_mins[row]);
                        let op = out_f32.add(row * out_stride + col);
                        store_dequant_8::<ACCUMULATE_RESIDUAL>(al, xs, xm, ws_lo, wc_lo, bp_lo, op, v_lo);
                        if v_hi > 0 {
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(ah, xs, xm, ws_hi, wc_hi, bp_hi, op.add(8), v_hi);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx_vnni {
    use super::avx2_u7::{store_dequant_8, store_i32_8};
    use super::*;

    /// 6x16 register-blocked 256-bit VEX AVX-VNNI W8/u7 GEMM (`_mm256_dpbusd_avx_epi32`):
    /// 12 YMM accumulators + 2 weight registers + 1 broadcast = 15 YMMs (scales deferred to epilogue),
    /// with `4x16`/`2x16`/`1x16` remainders.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub(crate) unsafe fn gemm_w8u7_impl<const RAW_I32: bool, const ACCUMULATE_RESIDUAL: bool>(
        n: usize,
        w_q: &PackedI8Matrix,
        ob_start: usize,
        ob_end: usize,
        out_stride: usize,
        x_u7: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
        bias: Option<&[f32]>,
        out_f32: *mut f32,
        out_i32: *mut i32,
    ) {
        let d_out = w_q.d_out;
        let k_pad4 = w_q.k_pad4;
        let k_groups = k_pad4 / 4;
        let block_bytes = k_groups * 64;
        let w_base = w_q.weights.as_slice().as_ptr();
        let ws_base = w_q.w_scale.as_slice().as_ptr();
        let wc_base = w_q.w_sum_scaled.as_slice().as_ptr();
        let b_base = bias.map_or(core::ptr::null(), |b| b.as_ptr());
        let x_base = x_u7.as_ptr();

        unsafe {
            // Specialized n == 1 multi-block AVX-VNNI GEMV fast path (1x64 / 1x32 / 1x16):
            // 8 YMM accumulators + xv + 1 weight = 10 <= 16 YMMs (0 spills),
            // cutting x_u7 reloads by 4x with bit-exact ascending K accumulation order.
            if n == 1 {
                let xp = x_base.cast::<i32>();
                let mut ob = ob_start;
                while ob + 4 <= ob_end && (ob + 4) * 16 <= d_out {
                    let col = ob * 16;
                    let z = _mm256_setzero_si256();
                    let (mut a0l, mut a0h) = (z, z);
                    let (mut a1l, mut a1h) = (z, z);
                    let (mut a2l, mut a2h) = (z, z);
                    let (mut a3l, mut a3h) = (z, z);

                    let wb0 = w_base.add(ob * block_bytes);
                    let wb1 = wb0.add(block_bytes);
                    let wb2 = wb1.add(block_bytes);
                    let wb3 = wb2.add(block_bytes);
                    for kg in 0..k_groups {
                        let off = kg * 64;
                        let xv = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        a0l = _mm256_dpbusd_avx_epi32(a0l, xv, _mm256_load_si256(wb0.add(off).cast::<__m256i>()));
                        a0h = _mm256_dpbusd_avx_epi32(a0h, xv, _mm256_load_si256(wb0.add(off + 32).cast::<__m256i>()));

                        a1l = _mm256_dpbusd_avx_epi32(a1l, xv, _mm256_load_si256(wb1.add(off).cast::<__m256i>()));
                        a1h = _mm256_dpbusd_avx_epi32(a1h, xv, _mm256_load_si256(wb1.add(off + 32).cast::<__m256i>()));

                        a2l = _mm256_dpbusd_avx_epi32(a2l, xv, _mm256_load_si256(wb2.add(off).cast::<__m256i>()));
                        a2h = _mm256_dpbusd_avx_epi32(a2h, xv, _mm256_load_si256(wb2.add(off + 32).cast::<__m256i>()));

                        a3l = _mm256_dpbusd_avx_epi32(a3l, xv, _mm256_load_si256(wb3.add(off).cast::<__m256i>()));
                        a3h = _mm256_dpbusd_avx_epi32(a3h, xv, _mm256_load_si256(wb3.add(off + 32).cast::<__m256i>()));
                    }

                    let accs = [a0l, a0h, a1l, a1h, a2l, a2h, a3l, a3h];
                    if RAW_I32 {
                        let op = out_i32.add(col);
                        for (i, &acc) in accs.iter().enumerate() {
                            store_i32_8(acc, op.add(i * 8), 8);
                        }
                    } else {
                        let xs = _mm256_set1_ps(x_scales[0]);
                        let xm = _mm256_set1_ps(x_mins[0]);
                        let op = out_f32.add(col);
                        for (i, &acc) in accs.iter().enumerate() {
                            let c_off = col + i * 8;
                            let ws = _mm256_loadu_ps(ws_base.add(c_off));
                            let wc = _mm256_loadu_ps(wc_base.add(c_off));
                            let bp = if b_base.is_null() {
                                core::ptr::null()
                            } else {
                                b_base.add(c_off)
                            };
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(acc, xs, xm, ws, wc, bp, op.add(i * 8), 8);
                        }
                    }
                    ob += 4;
                }

                if ob + 2 <= ob_end && (ob + 2) * 16 <= d_out {
                    let col = ob * 16;
                    let z = _mm256_setzero_si256();
                    let (mut a0l, mut a0h) = (z, z);
                    let (mut a1l, mut a1h) = (z, z);

                    let wb0 = w_base.add(ob * block_bytes);
                    let wb1 = wb0.add(block_bytes);
                    for kg in 0..k_groups {
                        let off = kg * 64;
                        let xv = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        a0l = _mm256_dpbusd_avx_epi32(a0l, xv, _mm256_load_si256(wb0.add(off).cast::<__m256i>()));
                        a0h = _mm256_dpbusd_avx_epi32(a0h, xv, _mm256_load_si256(wb0.add(off + 32).cast::<__m256i>()));

                        a1l = _mm256_dpbusd_avx_epi32(a1l, xv, _mm256_load_si256(wb1.add(off).cast::<__m256i>()));
                        a1h = _mm256_dpbusd_avx_epi32(a1h, xv, _mm256_load_si256(wb1.add(off + 32).cast::<__m256i>()));
                    }

                    let accs = [a0l, a0h, a1l, a1h];
                    if RAW_I32 {
                        let op = out_i32.add(col);
                        for (i, &acc) in accs.iter().enumerate() {
                            store_i32_8(acc, op.add(i * 8), 8);
                        }
                    } else {
                        let xs = _mm256_set1_ps(x_scales[0]);
                        let xm = _mm256_set1_ps(x_mins[0]);
                        let op = out_f32.add(col);
                        for (i, &acc) in accs.iter().enumerate() {
                            let c_off = col + i * 8;
                            let ws = _mm256_loadu_ps(ws_base.add(c_off));
                            let wc = _mm256_loadu_ps(wc_base.add(c_off));
                            let bp = if b_base.is_null() {
                                core::ptr::null()
                            } else {
                                b_base.add(c_off)
                            };
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(acc, xs, xm, ws, wc, bp, op.add(i * 8), 8);
                        }
                    }
                    ob += 2;
                }

                while ob < ob_end {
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
                    let mut al = _mm256_setzero_si256();
                    let mut ah = _mm256_setzero_si256();
                    let mut wp = w_base.add(ob * block_bytes);
                    for kg in 0..k_groups {
                        let xv = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        let w_lo = _mm256_load_si256(wp.cast::<__m256i>());
                        let w_hi = _mm256_load_si256(wp.add(32).cast::<__m256i>());
                        al = _mm256_dpbusd_avx_epi32(al, xv, w_lo);
                        ah = _mm256_dpbusd_avx_epi32(ah, xv, w_hi);
                        wp = wp.add(64);
                    }
                    if RAW_I32 {
                        let op = out_i32.add(col);
                        store_i32_8(al, op, v_lo);
                        if v_hi > 0 {
                            store_i32_8(ah, op.add(8), v_hi);
                        }
                    } else {
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        let xs = _mm256_set1_ps(x_scales[0]);
                        let xm = _mm256_set1_ps(x_mins[0]);
                        let op = out_f32.add(col);
                        store_dequant_8::<ACCUMULATE_RESIDUAL>(al, xs, xm, ws_lo, wc_lo, bp_lo, op, v_lo);
                        if v_hi > 0 {
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(ah, xs, xm, ws_hi, wc_hi, bp_hi, op.add(8), v_hi);
                        }
                    }
                    ob += 1;
                }
                return;
            }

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
                let wb = w_base.add(ob * block_bytes);

                let mut row = 0usize;
                while row + 6 <= n {
                    let z = _mm256_setzero_si256();
                    let (mut a0l, mut a0h) = (z, z);
                    let (mut a1l, mut a1h) = (z, z);
                    let (mut a2l, mut a2h) = (z, z);
                    let (mut a3l, mut a3h) = (z, z);
                    let (mut a4l, mut a4h) = (z, z);
                    let (mut a5l, mut a5h) = (z, z);

                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let xp2 = x_base.add((row + 2) * k_pad4).cast::<i32>();
                    let xp3 = x_base.add((row + 3) * k_pad4).cast::<i32>();
                    let xp4 = x_base.add((row + 4) * k_pad4).cast::<i32>();
                    let xp5 = x_base.add((row + 5) * k_pad4).cast::<i32>();
                    let mut wp = wb;

                    for kg in 0..k_groups {
                        let w_lo = _mm256_load_si256(wp.cast::<__m256i>());
                        let w_hi = _mm256_load_si256(wp.add(32).cast::<__m256i>());

                        let x0 = _mm256_set1_epi32(core::ptr::read_unaligned(xp0.add(kg)));
                        a0l = _mm256_dpbusd_avx_epi32(a0l, x0, w_lo);
                        a0h = _mm256_dpbusd_avx_epi32(a0h, x0, w_hi);

                        let x1 = _mm256_set1_epi32(core::ptr::read_unaligned(xp1.add(kg)));
                        a1l = _mm256_dpbusd_avx_epi32(a1l, x1, w_lo);
                        a1h = _mm256_dpbusd_avx_epi32(a1h, x1, w_hi);

                        let x2 = _mm256_set1_epi32(core::ptr::read_unaligned(xp2.add(kg)));
                        a2l = _mm256_dpbusd_avx_epi32(a2l, x2, w_lo);
                        a2h = _mm256_dpbusd_avx_epi32(a2h, x2, w_hi);

                        let x3 = _mm256_set1_epi32(core::ptr::read_unaligned(xp3.add(kg)));
                        a3l = _mm256_dpbusd_avx_epi32(a3l, x3, w_lo);
                        a3h = _mm256_dpbusd_avx_epi32(a3h, x3, w_hi);

                        let x4 = _mm256_set1_epi32(core::ptr::read_unaligned(xp4.add(kg)));
                        a4l = _mm256_dpbusd_avx_epi32(a4l, x4, w_lo);
                        a4h = _mm256_dpbusd_avx_epi32(a4h, x4, w_hi);

                        let x5 = _mm256_set1_epi32(core::ptr::read_unaligned(xp5.add(kg)));
                        a5l = _mm256_dpbusd_avx_epi32(a5l, x5, w_lo);
                        a5h = _mm256_dpbusd_avx_epi32(a5h, x5, w_hi);

                        wp = wp.add(64);
                    }

                    let rows_acc = [
                        (row, a0l, a0h),
                        (row + 1, a1l, a1h),
                        (row + 2, a2l, a2h),
                        (row + 3, a3l, a3h),
                        (row + 4, a4l, a4h),
                        (row + 5, a5l, a5h),
                    ];
                    if RAW_I32 {
                        for (r, al, ah) in rows_acc {
                            let op = out_i32.add(r * out_stride + col);
                            store_i32_8(al, op, v_lo);
                            if v_hi > 0 {
                                store_i32_8(ah, op.add(8), v_hi);
                            }
                        }
                    } else {
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        for (r, al, ah) in rows_acc {
                            let xs = _mm256_set1_ps(x_scales[r]);
                            let xm = _mm256_set1_ps(x_mins[r]);
                            let op = out_f32.add(r * out_stride + col);
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(al, xs, xm, ws_lo, wc_lo, bp_lo, op, v_lo);
                            if v_hi > 0 {
                                store_dequant_8::<ACCUMULATE_RESIDUAL>(ah, xs, xm, ws_hi, wc_hi, bp_hi, op.add(8), v_hi);
                            }
                        }
                    }
                    row += 6;
                }

                if row + 4 <= n {
                    let z = _mm256_setzero_si256();
                    let (mut a0l, mut a0h) = (z, z);
                    let (mut a1l, mut a1h) = (z, z);
                    let (mut a2l, mut a2h) = (z, z);
                    let (mut a3l, mut a3h) = (z, z);

                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let xp2 = x_base.add((row + 2) * k_pad4).cast::<i32>();
                    let xp3 = x_base.add((row + 3) * k_pad4).cast::<i32>();
                    let mut wp = wb;

                    for kg in 0..k_groups {
                        let w_lo = _mm256_load_si256(wp.cast::<__m256i>());
                        let w_hi = _mm256_load_si256(wp.add(32).cast::<__m256i>());

                        let x0 = _mm256_set1_epi32(core::ptr::read_unaligned(xp0.add(kg)));
                        a0l = _mm256_dpbusd_avx_epi32(a0l, x0, w_lo);
                        a0h = _mm256_dpbusd_avx_epi32(a0h, x0, w_hi);

                        let x1 = _mm256_set1_epi32(core::ptr::read_unaligned(xp1.add(kg)));
                        a1l = _mm256_dpbusd_avx_epi32(a1l, x1, w_lo);
                        a1h = _mm256_dpbusd_avx_epi32(a1h, x1, w_hi);

                        let x2 = _mm256_set1_epi32(core::ptr::read_unaligned(xp2.add(kg)));
                        a2l = _mm256_dpbusd_avx_epi32(a2l, x2, w_lo);
                        a2h = _mm256_dpbusd_avx_epi32(a2h, x2, w_hi);

                        let x3 = _mm256_set1_epi32(core::ptr::read_unaligned(xp3.add(kg)));
                        a3l = _mm256_dpbusd_avx_epi32(a3l, x3, w_lo);
                        a3h = _mm256_dpbusd_avx_epi32(a3h, x3, w_hi);

                        wp = wp.add(64);
                    }

                    let rows_acc = [
                        (row, a0l, a0h),
                        (row + 1, a1l, a1h),
                        (row + 2, a2l, a2h),
                        (row + 3, a3l, a3h),
                    ];
                    if RAW_I32 {
                        for (r, al, ah) in rows_acc {
                            let op = out_i32.add(r * out_stride + col);
                            store_i32_8(al, op, v_lo);
                            if v_hi > 0 {
                                store_i32_8(ah, op.add(8), v_hi);
                            }
                        }
                    } else {
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        for (r, al, ah) in rows_acc {
                            let xs = _mm256_set1_ps(x_scales[r]);
                            let xm = _mm256_set1_ps(x_mins[r]);
                            let op = out_f32.add(r * out_stride + col);
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(al, xs, xm, ws_lo, wc_lo, bp_lo, op, v_lo);
                            if v_hi > 0 {
                                store_dequant_8::<ACCUMULATE_RESIDUAL>(ah, xs, xm, ws_hi, wc_hi, bp_hi, op.add(8), v_hi);
                            }
                        }
                    }
                    row += 4;
                }

                if row + 2 <= n {
                    let z = _mm256_setzero_si256();
                    let (mut a0l, mut a0h) = (z, z);
                    let (mut a1l, mut a1h) = (z, z);
                    let xp0 = x_base.add(row * k_pad4).cast::<i32>();
                    let xp1 = x_base.add((row + 1) * k_pad4).cast::<i32>();
                    let mut wp = wb;
                    for kg in 0..k_groups {
                        let w_lo = _mm256_load_si256(wp.cast::<__m256i>());
                        let w_hi = _mm256_load_si256(wp.add(32).cast::<__m256i>());

                        let x0 = _mm256_set1_epi32(core::ptr::read_unaligned(xp0.add(kg)));
                        a0l = _mm256_dpbusd_avx_epi32(a0l, x0, w_lo);
                        a0h = _mm256_dpbusd_avx_epi32(a0h, x0, w_hi);

                        let x1 = _mm256_set1_epi32(core::ptr::read_unaligned(xp1.add(kg)));
                        a1l = _mm256_dpbusd_avx_epi32(a1l, x1, w_lo);
                        a1h = _mm256_dpbusd_avx_epi32(a1h, x1, w_hi);

                        wp = wp.add(64);
                    }
                    let rows_acc = [(row, a0l, a0h), (row + 1, a1l, a1h)];
                    if RAW_I32 {
                        for (r, al, ah) in rows_acc {
                            let op = out_i32.add(r * out_stride + col);
                            store_i32_8(al, op, v_lo);
                            if v_hi > 0 {
                                store_i32_8(ah, op.add(8), v_hi);
                            }
                        }
                    } else {
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        for (r, al, ah) in rows_acc {
                            let xs = _mm256_set1_ps(x_scales[r]);
                            let xm = _mm256_set1_ps(x_mins[r]);
                            let op = out_f32.add(r * out_stride + col);
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(al, xs, xm, ws_lo, wc_lo, bp_lo, op, v_lo);
                            if v_hi > 0 {
                                store_dequant_8::<ACCUMULATE_RESIDUAL>(ah, xs, xm, ws_hi, wc_hi, bp_hi, op.add(8), v_hi);
                            }
                        }
                    }
                    row += 2;
                }

                if row < n {
                    let mut al = _mm256_setzero_si256();
                    let mut ah = _mm256_setzero_si256();
                    let xp = x_base.add(row * k_pad4).cast::<i32>();
                    let mut wp = wb;
                    for kg in 0..k_groups {
                        let xv = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        let w_lo = _mm256_load_si256(wp.cast::<__m256i>());
                        let w_hi = _mm256_load_si256(wp.add(32).cast::<__m256i>());
                        al = _mm256_dpbusd_avx_epi32(al, xv, w_lo);
                        ah = _mm256_dpbusd_avx_epi32(ah, xv, w_hi);
                        wp = wp.add(64);
                    }
                    if RAW_I32 {
                        let op = out_i32.add(row * out_stride + col);
                        store_i32_8(al, op, v_lo);
                        if v_hi > 0 {
                            store_i32_8(ah, op.add(8), v_hi);
                        }
                    } else {
                        let ws_lo = _mm256_loadu_ps(ws_base.add(col));
                        let ws_hi = _mm256_loadu_ps(ws_base.add(col + 8));
                        let wc_lo = _mm256_loadu_ps(wc_base.add(col));
                        let wc_hi = _mm256_loadu_ps(wc_base.add(col + 8));
                        let xs = _mm256_set1_ps(x_scales[row]);
                        let xm = _mm256_set1_ps(x_mins[row]);
                        let op = out_f32.add(row * out_stride + col);
                        store_dequant_8::<ACCUMULATE_RESIDUAL>(al, xs, xm, ws_lo, wc_lo, bp_lo, op, v_lo);
                        if v_hi > 0 {
                            store_dequant_8::<ACCUMULATE_RESIDUAL>(ah, xs, xm, ws_hi, wc_hi, bp_hi, op.add(8), v_hi);
                        }
                    }
                }
            }
        }
    }
}

mod scalar_u7 {
    use super::*;

    #[inline(always)]
    pub(crate) fn quantize_row_u7_known_scale(
        d_in: usize,
        k_pad4: usize,
        row: &[f32],
        x_min: f32,
        inv_scale: f32,
        dst: &mut [u8],
    ) {
        if inv_scale < U7_WIDE_RANGE_INV_THRESH {
            unsafe {
                quantize_row_u7_wide_range(
                    d_in,
                    k_pad4,
                    row.as_ptr(),
                    x_min,
                    inv_scale,
                    dst.as_mut_ptr(),
                );
            }
            return;
        }
        for (d, &v) in dst[..d_in].iter_mut().zip(row[..d_in].iter()) {
            *d = ((v - x_min) * inv_scale)
                .round_ties_even()
                .clamp(0.0, 127.0) as u8;
        }
        dst[d_in..k_pad4].fill(0);
    }

    pub(crate) fn quantize_activations_u7(
        n: usize,
        d_in: usize,
        k_pad4: usize,
        x_f32: &[f32],
        x_u7: &mut [u8],
        x_scales: &mut [f32],
        x_mins: &mut [f32],
    ) {
        for r in 0..n {
            let row = &x_f32[r * d_in..(r + 1) * d_in];
            let dst = &mut x_u7[r * k_pad4..(r + 1) * k_pad4];
            let (x_min_raw, x_max_raw) = if let Some(&first) = row.first() {
                let mut mn = first;
                let mut mx = first;
                let mut has_nan = first.is_nan();
                for &v in row.iter().skip(1) {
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
                dst[..k_pad4].fill(0);
            } else {
                quantize_row_u7_known_scale(d_in, k_pad4, row, x_min, inv_scale, dst);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_w8u7_impl<const RAW_I32: bool, const ACCUMULATE_RESIDUAL: bool>(
        n: usize,
        w_q: &PackedI8Matrix,
        ob_start: usize,
        ob_end: usize,
        out_stride: usize,
        x_u7: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
        bias: Option<&[f32]>,
        out_f32: *mut f32,
        out_i32: *mut i32,
    ) {
        let d_out = w_q.d_out;
        let k_pad4 = w_q.k_pad4;
        let k_groups = k_pad4 / 4;
        let w_bytes = w_q.weights.as_slice();
        let ws = w_q.w_scale.as_slice();
        let wc = w_q.w_sum_scaled.as_slice();

        for ob in ob_start..ob_end {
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
                    let kg_base = block_base + kg * 64;
                    for (lane, acc_lane) in acc.iter_mut().enumerate().take(valid) {
                        let wb = kg_base + lane * 4;
                        *acc_lane += x0 * (w_bytes[wb] as i32)
                            + x1 * (w_bytes[wb + 1] as i32)
                            + x2 * (w_bytes[wb + 2] as i32)
                            + x3 * (w_bytes[wb + 3] as i32);
                    }
                }
                if RAW_I32 {
                    unsafe {
                        let op = out_i32.add(r * out_stride + col);
                        for (lane, &a) in acc.iter().enumerate().take(valid) {
                            *op.add(lane) = a;
                        }
                    }
                } else {
                    let xs = x_scales[r];
                    let xm = x_mins[r];
                    unsafe {
                        let op = out_f32.add(r * out_stride + col);
                        for (lane, &a) in acc.iter().enumerate().take(valid) {
                            let o = col + lane;
                            let mut y = (a as f32).mul_add(xs * ws[o], xm * wc[o]);
                            if let Some(b) = bias {
                                y += b[o];
                            }
                            if ACCUMULATE_RESIDUAL {
                                *op.add(lane) += y;
                            } else {
                                *op.add(lane) = y;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct VnniLayerV4 {
    norm1: AlignedBuf,
    qkv: PackedI8Matrix,
    o_proj: PackedI8Matrix,
    norm2: AlignedBuf,
    gate_up: PackedI8Matrix,
    down: PackedI8Matrix,
    smolgen: Option<PackedSmolgen>,
}

/// Default per-chunk token cap for batched `W8/u7` `CpuV4VnniNet` inference (L2-resident working set).
pub const DEFAULT_VNNI_BATCH_CHUNK_TOKENS: usize = 128;

/// Pre-allocated zero-allocation scratch buffers for multi-state batched `CpuV4VnniNet` inference.
#[derive(Debug, Clone)]
pub struct CpuV4VnniBatchScratch {
    d_model: usize,
    d_ff: usize,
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

    goals_batch: Vec<f32>,
    film_batch: Vec<f32>,
    h: Vec<f32>,
    /// Single L1-hot FP32 row reused by fused RMSNorm±FiLM -> u7 quantization.
    norm_row: Vec<f32>,
    qkv: Vec<f32>,
    /// Single L2-hot `[chunk_m, d_model]` workspace reused by `attn_ctx`, `o_proj`, and `down`.
    buf_d: Vec<f32>,
    gate_up: Vec<f32>,
    /// Single L1-hot FP32 row reused by fused SwiGLU -> u7 quantization.
    swiglu_row: Vec<f32>,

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

    // Quantized u7 activation buffers
    act_u7: Vec<u8>,
    act_scales: Vec<f32>,
    act_mins: Vec<f32>,
}

impl CpuV4VnniBatchScratch {
    /// Pre-allocates contiguous FP32 + `u7` buffers for `(max_batch, max_entities_per_state)` so
    /// repeated `forward_trunk_batch` and `eval_batch` calls perform **0 heap allocations**.
    pub fn for_net(net: &CpuV4VnniNet, max_batch: usize, max_entities_per_state: usize) -> Self {
        let cfg = net.config();
        let max_b = max_batch.max(1);
        let max_e = max_entities_per_state.max(1);
        let max_total = max_b * max_e;
        let max_chunk_tokens = DEFAULT_VNNI_BATCH_CHUNK_TOKENS;
        let chunk_tok_cap = max_total.min(max_chunk_tokens).max(max_e);
        let max_e_pad16 = max_e.div_ceil(16) * 16;

        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let goal_dim = cfg.goal_dim;
        let film_dim = if goal_dim > 0 { cfg.film_out_dim() } else { 0 };
        let val_out_pad = net.val_out_pad;
        let max_hd = cfg.head_dim().max(cfg.pol_head_dim());
        let max_k = d.max(d_ff).max(cfg.entity_dim).max(goal_dim);
        let max_k_pad4 = max_k.div_ceil(4) * 4;
        let u7_rows = chunk_tok_cap.max(max_b);

        Self {
            d_model: d,
            d_ff,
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
            act_u7: vec![0u8; u7_rows * max_k_pad4],
            act_scales: vec![0.0; u7_rows],
            act_mins: vec![0.0; u7_rows],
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
        let u7_rows = chunk_m.max(chunk_b);
        let max_n_pad16 = max_n.div_ceil(16) * 16;
        if self.chunk_offsets.len() > chunk_b
            && (self.goal_dim == 0 || self.goals_batch.len() >= chunk_b * self.goal_dim)
            && (self.film_dim == 0 || self.film_batch.len() >= chunk_b * self.film_dim)
            && self.qkv.len() >= chunk_m * 3 * d
            && self.val_h0_batch.len() >= chunk_b * d
            && self.act_u7.len() >= u7_rows * self.max_k_pad4
            && self.act_scales.len() >= u7_rows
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
        let needed_u7 = u7_rows * self.max_k_pad4;
        if self.act_u7.len() < needed_u7 {
            self.act_u7.resize(needed_u7, 0);
        }
        if self.act_scales.len() < u7_rows {
            self.act_scales.resize(u7_rows, 0.0);
            self.act_mins.resize(u7_rows, 0.0);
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

/// Zero-allocation scratch buffers for `CpuV4VnniNet` (embeds `CpuV4Scratch` + `u7` activation buf).
#[derive(Debug, Clone)]
pub struct CpuV4VnniScratch {
    pub v4: CpuV4Scratch,
    max_k_pad4: usize,
    pub(crate) act_u7: Vec<u8>,
    pub(crate) act_scales: Vec<f32>,
    pub(crate) act_mins: Vec<f32>,
}

impl CpuV4VnniScratch {
    /// Pre-allocates all FP32 + quantized `u7` scratch buffers so repeated forward passes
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
        let max_k_pad4 = max_k.div_ceil(4) * 4;
        Self {
            v4: CpuV4Scratch::for_config(cfg, max_e, max_a, trunk_cache_slots),
            max_k_pad4,
            act_u7: vec![0u8; max_rows * max_k_pad4],
            act_scales: vec![0.0f32; max_rows],
            act_mins: vec![0.0f32; max_rows],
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

    /// Inserts precomputed final normalized trunk tokens `h_normed[..n_entities * d_model]`
    /// and `entity_mask[..n_entities]` into the keyed ring-buffer `TrunkCache` slot and sets
    /// `active_slot` (`0` heap allocations when `n_entities <= max_entities`).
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
        self.ensure_vnni_capacity(n_entities, self.v4.d_model.div_ceil(4) * 4);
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
    pub(crate) fn ensure_vnni_capacity(&mut self, n_rows: usize, k_pad4: usize) {
        let needed = n_rows * k_pad4.max(self.max_k_pad4);
        if self.act_u7.len() >= needed && self.act_scales.len() >= n_rows {
            return;
        }
        self.grow_vnni_capacity(n_rows, needed);
    }

    #[cold]
    #[inline(never)]
    fn grow_vnni_capacity(&mut self, n_rows: usize, needed: usize) {
        if self.act_u7.len() < needed {
            self.act_u7.resize(needed, 0);
        }
        if self.act_scales.len() < n_rows {
            self.act_scales.resize(n_rows, 0.0);
            self.act_mins.resize(n_rows, 0.0);
        }
    }
}

/// Zero-duplicate-RAM universal `W8 / u7` SIMD inference engine for PPNN v4/v5.
///
/// Holds ONE single resident weight representation (no duplicate FP32 `CpuV4Net` copy):
/// all heavy linear projections live as 64-byte-aligned `PackedI8Matrix` panels while norms,
/// biases, final small output projections (`val_fc2`, `pol_fc2`), optional `smolgen_proj`,
/// and compact `pair_table` stay in FP32 (with the 2,304-entry `PairBias` LUT baked at load time).
#[derive(Debug)]
pub struct CpuV4VnniNet {
    config: V4Config,
    layout: crate::v4_config::V4WeightLayout,
    pair_table: Vec<f32>,
    pair_table_dyn: Option<Vec<f32>>,
    baked_pair_lut: Vec<f32>,

    enc_proj: PackedI8Matrix,
    film_proj: Option<PackedI8Linear>,
    layers: Vec<VnniLayerV4>,
    final_norm: AlignedBuf,

    val_fc1: PackedI8Linear,
    val_fc2_w_pad: AlignedBuf,
    val_fc2_b_pad: AlignedBuf,
    val_out_pad: usize,

    act_proj: PackedI8Linear,
    /// Concatenated `[d_model, 4 * d_pol]` W8 matrix for `[pol_k | pol_v | actor_proj | target_proj]`.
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

impl Clone for CpuV4VnniNet {
    fn clone(&self) -> Self {
        Self {
            config: self.config,
            layout: self.layout.clone(),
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

impl CpuV4VnniNet {
    /// Quantizes an existing FP32 `CpuV4Net` into a single-representation `CpuV4VnniNet`,
    /// dropping the duplicate FP32 base weights.
    pub fn from_cpu_v4(base: CpuV4Net) -> Self {
        let cfg = *base.config();
        let tier = base.tier();
        Self::from_weights(cfg, base.weights())
            .expect("valid CpuV4Net weights")
            .with_fp32_tier(tier)
    }

    /// Builds `CpuV4VnniNet` directly from canonical flat FP32 weights (zero duplicate storage).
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

        let pair_table = flat[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len].to_vec();
        let pair_table_dyn = layout
            .pair_table_dyn
            .map(|sl| flat[sl.off..sl.off + sl.len].to_vec());
        let baked_pair_lut = bake_pair_luts(&config, &pair_table, pair_table_dyn.as_deref());

        let q_mat = |sl: crate::v4_config::MatrixSlice| -> Result<PackedI8Matrix, String> {
            PackedI8Matrix::try_from_f32(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                sl.d_in,
                sl.d_out,
            )
            .map_err(|e| format!("v4 quantized matrix ({}x{}): {e}", sl.d_in, sl.d_out))
        };
        let q_lin = |sl: crate::config::LinearSlice| -> Result<PackedI8Linear, String> {
            PackedI8Linear::try_from_f32(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                &flat[sl.b_off..sl.b_off + sl.d_out],
                sl.d_in,
                sl.d_out,
            )
            .map_err(|e| format!("v4 quantized linear ({}x{}): {e}", sl.d_in, sl.d_out))
        };
        let pack_vec = |sl: crate::v4_config::VecSlice| {
            AlignedBuf::from_slice_padded(&flat[sl.off..sl.off + sl.len])
        };

        let mut layers = Vec::with_capacity(layout.layers.len());
        for (i, l) in layout.layers.iter().enumerate() {
            layers.push(VnniLayerV4 {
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
            });
        }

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
            pol_kvat: PackedI8Matrix::try_from_concat4_f32(
                &flat[layout.pol_k.w_off..layout.pol_k.w_off + config.d_model * config.d_pol],
                &flat[layout.pol_v.w_off..layout.pol_v.w_off + config.d_model * config.d_pol],
                &flat[layout.actor_proj.w_off
                    ..layout.actor_proj.w_off + config.d_model * config.d_pol],
                &flat[layout.target_proj.w_off
                    ..layout.target_proj.w_off + config.d_model * config.d_pol],
                config.d_model,
                config.d_pol,
            )
            .map_err(|e| format!("v4 quantized pol_kvat: {e}"))?,
            pol_o: q_lin(layout.pol_o)?,
            pol_fc1: q_lin(layout.pol_fc1)?,
            pol_fc2_w0,
            pol_fc2_w1,
            pol_fc2_b,
            backend: active_vnni_backend(),
            fp32_tier: simd::active_tier(),
            model_gen: next_model_gen(),
            layout,
        })
    }

    /// Loads an uncompressed `.cbin` v4/v5 FP32 checkpoint and quantizes it directly into
    /// `CpuV4VnniNet` (discarding the temporary FP32 buffer immediately).
    pub fn load_cbin_v4(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        let (cfg, weights, _lut) = load_cbin_v4(path, expected_schema_hash)?;
        Self::from_weights(cfg, &weights)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Loads a compressed `.cbin` v5 (`W8` or `W4Group32`) checkpoint straight into `CpuV4VnniNet`,
    /// unpacking `W4Group32` directly into `W8/u7` packed panels and baking the 2,304-entry PairBias LUT.
    pub fn load_cbin_v5_vnni(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        load_cbin_v5_vnni(path, expected_schema_hash)
    }

    /// Saves this `CpuV4VnniNet` as a compressed `.cbin` v5 (`W8` or `W4Group32`) checkpoint.
    /// Saving `W8` is lossless w.r.t. this `CpuV4VnniNet`.
    pub fn save_cbin_v5_compressed(
        &self,
        path: impl AsRef<Path>,
        format: CbinFormat,
    ) -> io::Result<()> {
        if format == CbinFormat::W4Group32 {
            let d_pol = self.config.d_pol;
            self.enc_proj.preflight_w4_cols_from_packed(0, self.enc_proj.d_out)?;
            if let Some(ref fp) = self.film_proj {
                fp.w.preflight_w4_cols_from_packed(0, fp.w.d_out)?;
            }
            for layer in &self.layers {
                layer.qkv.preflight_w4_cols_from_packed(0, layer.qkv.d_out)?;
                layer.o_proj.preflight_w4_cols_from_packed(0, layer.o_proj.d_out)?;
                layer.gate_up.preflight_w4_cols_from_packed(0, layer.gate_up.d_out)?;
                layer.down.preflight_w4_cols_from_packed(0, layer.down.d_out)?;
            }
            self.val_fc1.w.preflight_w4_cols_from_packed(0, self.val_fc1.w.d_out)?;
            self.act_proj.w.preflight_w4_cols_from_packed(0, self.act_proj.w.d_out)?;
            self.pol_kvat.preflight_w4_cols_from_packed(0, 4 * d_pol)?;
            self.pol_o.w.preflight_w4_cols_from_packed(0, self.pol_o.w.d_out)?;
            self.pol_fc1.w.preflight_w4_cols_from_packed(0, self.pol_fc1.w.d_out)?;
        }
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        write_cbin_v5_compressed_header(&mut w, &self.config, format)?;

        // 1. Write compact FP32 remainder in canonical order.
        let mut written_f32 = 0usize;
        let write_f32s = |w: &mut BufWriter<File>, xs: &[f32], cnt: &mut usize| -> io::Result<()> {
            for &f in xs {
                w.write_all(&f.to_le_bytes())?;
            }
            *cnt += xs.len();
            Ok(())
        };

        let cfg = &self.config;
        let d = cfg.d_model;
        let d_pol = cfg.d_pol;
        write_f32s(&mut w, &self.pair_table, &mut written_f32)?;
        if let Some(ref ptd) = self.pair_table_dyn {
            write_f32s(&mut w, ptd, &mut written_f32)?;
        }
        if let Some(ref fp) = self.film_proj {
            write_f32s(&mut w, &fp.b.as_slice()[..cfg.film_out_dim()], &mut written_f32)?;
        }
        for layer in &self.layers {
            write_f32s(&mut w, &layer.norm1.as_slice()[..d], &mut written_f32)?;
            write_f32s(&mut w, &layer.norm2.as_slice()[..d], &mut written_f32)?;
            if let Some(ref sg) = layer.smolgen {
                let sg_out = 2 * cfg.n_heads;
                let wt = sg.w_t.as_slice();
                for k in 0..d {
                    for o in 0..sg_out {
                        w.write_all(&wt[o * d + k].to_le_bytes())?;
                    }
                }
                written_f32 += d * sg_out;
                write_f32s(&mut w, &sg.b.as_slice()[..sg_out], &mut written_f32)?;
            }
        }
        write_f32s(&mut w, &self.final_norm.as_slice()[..d], &mut written_f32)?;
        write_f32s(&mut w, &self.val_fc1.b.as_slice()[..d], &mut written_f32)?;

        // Unpack val_fc2_w_pad [val_out_pad/64, d, 64] -> row-major [d, val_out]
        let val_out = cfg.val_out_dim();
        let vw_pad = self.val_fc2_w_pad.as_slice();
        let panel_elems = d * 64;
        for k in 0..d {
            for o in 0..val_out {
                let p = o / 64;
                let col = o % 64;
                w.write_all(&vw_pad[p * panel_elems + k * 64 + col].to_le_bytes())?;
            }
        }
        written_f32 += d * val_out;
        write_f32s(&mut w, &self.val_fc2_b_pad.as_slice()[..val_out], &mut written_f32)?;

        write_f32s(&mut w, &self.act_proj.b.as_slice()[..d_pol], &mut written_f32)?;
        write_f32s(&mut w, &self.pol_o.b.as_slice()[..d_pol], &mut written_f32)?;
        write_f32s(&mut w, &self.pol_fc1.b.as_slice()[..d_pol], &mut written_f32)?;

        // Unpack pol_fc2_w0 / w1 -> row-major [d_pol, 2]
        let pw0 = self.pol_fc2_w0.as_slice();
        let pw1 = self.pol_fc2_w1.as_slice();
        for i in 0..d_pol {
            w.write_all(&pw0[i].to_le_bytes())?;
            w.write_all(&pw1[i].to_le_bytes())?;
        }
        written_f32 += d_pol * 2;
        write_f32s(&mut w, &self.pol_fc2_b, &mut written_f32)?;
        debug_assert_eq!(written_f32, v5_compressed_fp32_remainder_len(cfg));

        // 2. Write quantized matrices in canonical order.
        let write_q = |w: &mut BufWriter<File>, mat: &PackedI8Matrix| -> io::Result<()> {
            match format {
                CbinFormat::W8 => mat.write_w8(w),
                CbinFormat::W4Group32 => mat.write_w4_group32_from_packed(w),
            }
        };

        let mut q_count = 0usize;
        write_q(&mut w, &self.enc_proj)?;
        q_count += 1;
        if let Some(ref fp) = self.film_proj {
            write_q(&mut w, &fp.w)?;
            q_count += 1;
        }
        for layer in &self.layers {
            write_q(&mut w, &layer.qkv)?;
            write_q(&mut w, &layer.o_proj)?;
            write_q(&mut w, &layer.gate_up)?;
            write_q(&mut w, &layer.down)?;
            q_count += 4;
        }
        let write_q_cols =
            |w: &mut BufWriter<File>, mat: &PackedI8Matrix, o_start: usize, o_len: usize| {
                match format {
                    CbinFormat::W8 => mat.write_w8_cols(w, o_start, o_len),
                    CbinFormat::W4Group32 => mat.write_w4_group32_cols_from_packed(w, o_start, o_len),
                }
            };
        write_q(&mut w, &self.val_fc1.w)?;
        write_q(&mut w, &self.act_proj.w)?;
        write_q_cols(&mut w, &self.pol_kvat, 2 * d_pol, d_pol)?;
        write_q_cols(&mut w, &self.pol_kvat, 3 * d_pol, d_pol)?;
        write_q_cols(&mut w, &self.pol_kvat, 0, d_pol)?;
        write_q_cols(&mut w, &self.pol_kvat, d_pol, d_pol)?;
        write_q(&mut w, &self.pol_o.w)?;
        write_q(&mut w, &self.pol_fc1.w)?;
        q_count += 8;
        debug_assert_eq!(q_count, v5_compressed_quant_matrix_count(cfg));

        w.flush()
    }

    /// Updates all quantized panels, compact FP32 remainder, and baked pair-bias LUT in-place
    /// with **0 heap allocations**.
    ///
    /// Transactional: validates length and finiteness of all weights before mutating any field
    /// or bumping [`Self::model_gen`], preserving previous weights and generation on `Err`.
    pub fn update_weights_inplace(&mut self, weights: &[f32]) -> Result<(), String> {
        let layout = &self.layout;
        if weights.len() != layout.total_params {
            return Err(format!(
                "v4 weight length {} != expected {}",
                weights.len(),
                layout.total_params
            ));
        }
        if let Some(idx) = weights.iter().position(|v| !v.is_finite()) {
            return Err(format!("v4 weight at index {idx} is non-finite (NaN or Inf)"));
        }
        // Zero-alloc preflight of every quantized matrix BEFORE mutating any field or model_gen.
        let check_mat = |w_off: usize, d_in: usize, d_out: usize| -> Result<(), String> {
            PackedI8Matrix::preflight_f32(&weights[w_off..w_off + d_in * d_out], d_in, d_out)
                .map_err(|e| format!("v4 quantized matrix ({d_in}x{d_out}): {e}"))
        };
        check_mat(layout.enc_proj.w_off, layout.enc_proj.d_in, layout.enc_proj.d_out)?;
        if let Some(sl) = layout.film_proj {
            check_mat(sl.w_off, sl.d_in, sl.d_out)?;
        }
        for l in &layout.layers {
            check_mat(l.qkv.w_off, l.qkv.d_in, l.qkv.d_out)?;
            check_mat(l.o_proj.w_off, l.o_proj.d_in, l.o_proj.d_out)?;
            check_mat(l.gate_up.w_off, l.gate_up.d_in, l.gate_up.d_out)?;
            check_mat(l.down.w_off, l.down.d_in, l.down.d_out)?;
        }
        check_mat(layout.val_fc1.w_off, layout.val_fc1.d_in, layout.val_fc1.d_out)?;
        check_mat(layout.act_proj.w_off, layout.act_proj.d_in, layout.act_proj.d_out)?;
        check_mat(layout.pol_k.w_off, layout.pol_k.d_in, layout.pol_k.d_out)?;
        check_mat(layout.pol_v.w_off, layout.pol_v.d_in, layout.pol_v.d_out)?;
        check_mat(layout.actor_proj.w_off, layout.actor_proj.d_in, layout.actor_proj.d_out)?;
        check_mat(layout.target_proj.w_off, layout.target_proj.d_in, layout.target_proj.d_out)?;
        check_mat(layout.pol_o.w_off, layout.pol_o.d_in, layout.pol_o.d_out)?;
        check_mat(layout.pol_fc1.w_off, layout.pol_fc1.d_in, layout.pol_fc1.d_out)?;

        self.pair_table.copy_from_slice(
            &weights[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len],
        );
        let single_len = self.config.baked_pair_lut_single_len();
        PairBiasSpec::bake_lut_into(
            &self.pair_table,
            self.config.n_layers,
            self.config.n_heads,
            self.config.pair_buckets,
            &mut self.baked_pair_lut[..single_len],
        );
        if let (Some(ptd_dst), Some(ptd_sl)) =
            (self.pair_table_dyn.as_mut(), layout.pair_table_dyn)
        {
            ptd_dst.copy_from_slice(&weights[ptd_sl.off..ptd_sl.off + ptd_sl.len]);
            PairBiasSpec::bake_lut_into(
                ptd_dst,
                self.config.n_layers,
                self.config.n_heads,
                self.config.pair_buckets,
                &mut self.baked_pair_lut[single_len..2 * single_len],
            );
        }

        let upd_mat = |dst: &mut PackedI8Matrix, sl: crate::v4_config::MatrixSlice| {
            dst.update_from_f32(&weights[sl.w_off..sl.w_off + sl.d_in * sl.d_out]);
        };
        let upd_lin = |dst: &mut PackedI8Linear, sl: crate::config::LinearSlice| {
            dst.update_from_f32(
                &weights[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                &weights[sl.b_off..sl.b_off + sl.d_out],
            );
        };
        let upd_vec = |dst: &mut AlignedBuf, sl: crate::v4_config::VecSlice| {
            dst.copy_from_slice_padded(&weights[sl.off..sl.off + sl.len]);
        };

        upd_mat(&mut self.enc_proj, layout.enc_proj);
        if let (Some(dst), Some(sl)) = (self.film_proj.as_mut(), layout.film_proj) {
            upd_lin(dst, sl);
        }
        for (i, (dst, l)) in self.layers.iter_mut().zip(layout.layers.iter()).enumerate() {
            upd_vec(&mut dst.norm1, l.norm1);
            upd_mat(&mut dst.qkv, l.qkv);
            upd_mat(&mut dst.o_proj, l.o_proj);
            upd_vec(&mut dst.norm2, l.norm2);
            upd_mat(&mut dst.gate_up, l.gate_up);
            upd_mat(&mut dst.down, l.down);
            if let (Some(sg_dst), Some(&sg_sl)) =
                (dst.smolgen.as_mut(), layout.smolgen_projs.get(i))
            {
                sg_dst.update_from_flat(sg_sl, weights);
            }
        }
        upd_vec(&mut self.final_norm, layout.final_norm);
        upd_lin(&mut self.val_fc1, layout.val_fc1);
        PackedV4Weights::pack_val_fc2(
            &self.config,
            layout.val_fc2,
            weights,
            self.val_out_pad,
            &mut self.val_fc2_w_pad,
            &mut self.val_fc2_b_pad,
        );
        upd_lin(&mut self.act_proj, layout.act_proj);
        self.pol_kvat.update_concat4_from_f32(
            &weights[layout.pol_k.w_off..layout.pol_k.w_off + self.config.d_model * self.config.d_pol],
            &weights[layout.pol_v.w_off..layout.pol_v.w_off + self.config.d_model * self.config.d_pol],
            &weights[layout.actor_proj.w_off
                ..layout.actor_proj.w_off + self.config.d_model * self.config.d_pol],
            &weights[layout.target_proj.w_off
                ..layout.target_proj.w_off + self.config.d_model * self.config.d_pol],
            self.config.d_pol,
        );
        upd_lin(&mut self.pol_o, layout.pol_o);
        upd_lin(&mut self.pol_fc1, layout.pol_fc1);
        self.pol_fc2_b = PackedV4Weights::pack_pol_fc2(
            &self.config,
            layout.pol_fc2,
            weights,
            &mut self.pol_fc2_w0,
            &mut self.pol_fc2_w1,
        );
        self.model_gen = next_model_gen();
        Ok(())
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

    /// Total resident weight + LUT buffer bytes held in RAM (single representation, no FP32 copy).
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

    /// Monotonic generation ID uniquely identifying this model instance and weight version.
    #[inline]
    pub const fn model_gen(&self) -> usize {
        self.model_gen
    }

    /// Seeds a keyed `TrunkCache` slot in `scratch` from precomputed final normalized trunk
    /// tokens (e.g. `CpuV4VnniBatchScratch::state_tokens(i)`), setting `active_slot` so
    /// subsequent `forward_value`, `forward_policy_q_into`, and `forward_trunk_cached` hits work
    /// with 0 allocs.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_keyed_trunk_slot(
        &self,
        scratch: &mut CpuV4VnniScratch,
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

    /// Evaluates the `W8 / u7` Transformer trunk into the ring-buffered `TrunkCache`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_cached(
        &self,
        state_hash: u64,
        goal_hash: u64,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4VnniScratch,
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

    /// Evaluates the `W8 / u7` Transformer trunk directly into slot 0 without hash caching.
    pub fn forward_trunk(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4VnniScratch,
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
        scratch: &mut CpuV4VnniScratch,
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
        scratch.ensure_vnni_capacity(n, max_k.div_ceil(4) * 4);
        let v4 = &mut scratch.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[slot_idx].ensure_entities(n, d, cfg.d_pol);
        let act_u7 = &mut scratch.act_u7;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;

        // Quantized W8/u7 Goal-FiLM (with exact FP32 bias)
        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(goal.len(), cfg.goal_dim);
            let film_dim = cfg.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            quantize_activations_u7(
                backend,
                1,
                cfg.goal_dim,
                goal,
                act_u7,
                act_scales,
                act_mins,
            );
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

        // 1. Quantized W8/u7 input encoder: H = entities @ enc_proj
        quantize_activations_u7(
            backend,
            n,
            cfg.entity_dim,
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

    /// Executes the `W8 / u7` transformer block stack + exact FP32 final RMSNorm in-place on
    /// `scratch.v4.slots[slot_idx].h[..n * d]`. Assumes `film` and `attn_mask_bias` are ready.
    fn run_blocks_inplace(
        &self,
        slot_idx: usize,
        n: usize,
        has_film: bool,
        pair_codes: &[u32],
        scratch: &mut CpuV4VnniScratch,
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
        let h_buf = &mut v4.slots[slot_idx].h[..n * d];

        // 2. Transformer layers: W8/u7 GEMMs; exact FP32 for RMSNorm/Smolgen/Attn/SwiGLU
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;

            // Optional Variable-N Smolgen in exact FP32 from pre-layer global token h_0.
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

            // 2a. L1-fused exact FP32 Pre-RMSNorm (+ optional Goal-FiLM) -> u7 quantize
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

            // W8/u7 QKV projection: [N, d] -> [N, 3*d]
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

            // Exact FP32 Multi-Head Self-Attention + baked 2D PairBias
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

            // W8/u7 Output projection + fused FP32 residual directly into h_buf
            quantize_activations_u7(
                backend,
                n,
                d,
                &v4.attn_ctx[..n * d],
                act_u7,
                act_scales,
                act_mins,
            );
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

            // 2b. L1-fused exact FP32 Pre-RMSNorm (+ optional Goal-FiLM) -> u7 quantize for FFN
            let n2_g = layer.norm2.as_slice();
            let row_buf = &mut v4.normed[..d];
            if has_film {
                let fg = &v4.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &v4.film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_u7(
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
                    n2_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..n * d_pad4],
                    &mut act_scales[..n],
                    &mut act_mins[..n],
                );
            }

            // W8/u7 Gate+Up -> L1-fused exact FP32 SwiGLU->u7 -> W8/u7 Down + FP32 residual
            gemm_w8u7(
                backend,
                n,
                &layer.gate_up,
                act_u7,
                act_scales,
                act_mins,
                None,
                &mut v4.gate_up[..n * 2 * d_ff],
            );
            let d_ff_pad4 = layer.down.k_pad4;
            let swiglu_row = &mut v4.swiglu[..d_ff];
            swiglu_batch_u7(
                tier,
                backend,
                n,
                d_ff,
                d_ff_pad4,
                &v4.gate_up[..n * 2 * d_ff],
                swiglu_row,
                &mut act_u7[..n * d_ff_pad4],
                &mut act_scales[..n],
                &mut act_mins[..n],
            );
            gemm_w8u7_add_residual(
                backend,
                n,
                &layer.down,
                act_u7,
                act_scales,
                act_mins,
                None,
                h_buf,
            );
        }

        // 3. Exact FP32 Final RMSNorm -> H (in-place)
        let fn_g = self.final_norm.as_slice();
        simd::rms_norm_batch_inplace(tier, n, d, h_buf, fn_g, RMS_NORM_EPS);
    }

    /// Zero-allocation parameter-free recursive trunk refinement (`TRM`-style weight-tied unroll)
    /// for `CpuV4VnniNet` (`W8 / u7`), mirroring `CpuV4Net::forward_adaptive_into`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_adaptive_into(
        &self,
        state: V4StateRef<'_>,
        actions: &[f32],
        actors: &[i16],
        targets: &[i16],
        cfg: V4Refinement,
        scratch: &mut CpuV4VnniScratch,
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
        scratch.ensure_vnni_capacity(n, max_k.div_ceil(4) * 4);
        let v4 = &mut scratch.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[0].ensure_entities(n, d, mcfg.d_pol);
        let act_u7 = &mut scratch.act_u7;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;

        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(state.goal.len(), mcfg.goal_dim);
            let film_dim = mcfg.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            quantize_activations_u7(
                backend,
                1,
                mcfg.goal_dim,
                state.goal,
                act_u7,
                act_scales,
                act_mins,
            );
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

        quantize_activations_u7(
            backend,
            n,
            mcfg.entity_dim,
            state.entities_flat,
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

    /// Value + Multi-Task head from GlobalSummary token `H[0]` (`val_fc1` in `W8/u7`, `val_fc2` in FP32).
    pub fn forward_value(&self, scratch: &mut CpuV4VnniScratch) -> CpuV4Value {
        let d = self.config.d_model;
        let tier = self.fp32_tier;
        let backend = self.backend;
        scratch.ensure_vnni_capacity(1, d.div_ceil(4) * 4);
        let v4 = &mut scratch.v4;
        assert!(
            v4.slot_keys[v4.active_slot].valid,
            "forward_trunk must run before forward_value"
        );
        let slot = &v4.slots[v4.active_slot];

        let h0 = &slot.h[..d];
        quantize_activations_u7(
            backend,
            1,
            d,
            h0,
            &mut scratch.act_u7,
            &mut scratch.act_scales,
            &mut scratch.act_mins,
        );
        let val_h = &mut v4.val_h[..d];
        gemm_w8u7(
            backend,
            1,
            &self.val_fc1.w,
            &scratch.act_u7,
            &scratch.act_scales,
            &scratch.act_mins,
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

    /// Evaluates `W8/u7` value + multi-task outputs for a single state without populating the
    /// `TrunkCache`, pruning the final transformer layer to GlobalSummary token `0` (`O(N)` final
    /// attention and 1-row final `o_proj`/FFN/`final_norm`; **0 steady-state heap allocations**).
    ///
    /// Bit-exact across all `VnniBackend`s with the same `fp32_tier` and bit-exact with
    /// `eval_batch` for `B == 1`. Invalidates slot 0 of `scratch`.
    pub fn eval_value_only(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4VnniScratch,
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
        scratch.ensure_vnni_capacity(n, max_k.div_ceil(4) * 4);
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

        let has_film = if let Some(ref film_lin) = self.film_proj {
            assert_eq!(goal.len(), cfg.goal_dim);
            let film_dim = cfg.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            quantize_activations_u7(
                backend,
                1,
                cfg.goal_dim,
                goal,
                act_u7,
                act_scales,
                act_mins,
            );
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
            cfg.entity_dim,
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
                // Pruned final layer: compute K,V for all n tokens and Q ONLY for token 0!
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
            let row_buf = &mut v4.normed[..d];
            if has_film {
                let fg = &v4.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &v4.film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_u7(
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
                    row_buf,
                    &mut act_u7[..m_out * d_pad4],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                );
            } else {
                rms_norm_batch_u7(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad4,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..m_out * d_pad4],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                );
            }

            gemm_w8u7(
                backend,
                m_out,
                &layer.gate_up,
                act_u7,
                act_scales,
                act_mins,
                None,
                &mut v4.gate_up[..m_out * 2 * d_ff],
            );
            let d_ff_pad4 = layer.down.k_pad4;
            let swiglu_row = &mut v4.swiglu[..d_ff];
            swiglu_batch_u7(
                tier,
                backend,
                m_out,
                d_ff,
                d_ff_pad4,
                &v4.gate_up[..m_out * 2 * d_ff],
                swiglu_row,
                &mut act_u7[..m_out * d_ff_pad4],
                &mut act_scales[..m_out],
                &mut act_mins[..m_out],
            );
            gemm_w8u7_add_residual(
                backend,
                m_out,
                &layer.down,
                act_u7,
                act_scales,
                act_mins,
                None,
                &mut h_buf[..m_out * d],
            );
        }

        // L1-fused Final RMSNorm -> u7 on token 0 -> val_fc1 -> SiLU -> val_fc2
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
        decode_v4_value(&self.config, out_raw)
    }

    /// Evaluates the `W8/u7` Transformer trunk into slot 0 using an NNUE-style [`Layer0DeltaCache`].
    ///
    /// When `(net_ptr, goal_hash, n_entities)` match and `k < n` entities changed signature,
    /// skips `film_proj` and recomputes `enc_proj`, Layer-0 `norm1(±FiLM)->u7`, and Layer-0 `qkv`
    /// ONLY on the `k` dirty entity rows while running Layer-0 self-attention and Layers `1..L-1`
    /// identically — **100% bit-exact (0 ULP)** with `forward_trunk` across all `VnniBackend`s
    /// and **0 steady-state heap allocations**.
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
        scratch: &mut CpuV4VnniScratch,
    ) {
        let cfg = &self.config;
        let n = entity_mask.len();
        let d = cfg.d_model;
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * cfg.entity_dim);
        assert_eq!(pair_codes.len(), n * n);
        assert_eq!(entity_sigs.len(), n);

        let max_k = d.max(cfg.d_ff).max(cfg.entity_dim).max(cfg.goal_dim);
        scratch.ensure_vnni_capacity(n, max_k.div_ceil(4) * 4);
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

    /// Evaluates `W8/u7` value + multi-task outputs using BOTH the NNUE-style [`Layer0DeltaCache`]
    /// (skipping `enc_proj`, `film_proj`, Layer-0 `norm1->u7`, and Layer-0 `qkv` on clean entities)
    /// AND final-layer `GlobalSummary` (`H[0]`) pruning.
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
        scratch: &mut CpuV4VnniScratch,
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
        scratch.ensure_vnni_capacity(n, max_k.div_ceil(4) * 4);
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
        scratch: &mut CpuV4VnniScratch,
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
        let d_pad4 = layer0.qkv.k_pad4;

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
                quantize_activations_u7(backend, 1, ed, ent_row, act_u7, act_scales, act_mins);
                gemm_w8u7(
                    backend,
                    1,
                    &self.enc_proj,
                    act_u7,
                    act_scales,
                    act_mins,
                    None,
                    h0_row,
                );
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
            quantize_activations_u7(backend, 1, cfg.goal_dim, goal, act_u7, act_scales, act_mins);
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
        scratch: &mut CpuV4VnniScratch,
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
            let row_buf = &mut v4.normed[..d];
            if has_film {
                let fg = &film[film_base + 2 * d..film_base + 3 * d];
                let fb = &film[film_base + 3 * d..film_base + 4 * d];
                rms_norm_film_batch_u7(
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
                    row_buf,
                    &mut act_u7[..m_out * d_pad4],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                );
            } else {
                rms_norm_batch_u7(
                    tier,
                    backend,
                    m_out,
                    d,
                    d_pad4,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    row_buf,
                    &mut act_u7[..m_out * d_pad4],
                    &mut act_scales[..m_out],
                    &mut act_mins[..m_out],
                );
            }

            gemm_w8u7(
                backend,
                m_out,
                &layer.gate_up,
                act_u7,
                act_scales,
                act_mins,
                None,
                &mut v4.gate_up[..m_out * 2 * d_ff],
            );
            let d_ff_pad4 = layer.down.k_pad4;
            let swiglu_row = &mut v4.swiglu[..d_ff];
            swiglu_batch_u7(
                tier,
                backend,
                m_out,
                d_ff,
                d_ff_pad4,
                &v4.gate_up[..m_out * 2 * d_ff],
                swiglu_row,
                &mut act_u7[..m_out * d_ff_pad4],
                &mut act_scales[..m_out],
                &mut act_mins[..m_out],
            );
            gemm_w8u7_add_residual(
                backend,
                m_out,
                &layer.down,
                act_u7,
                act_scales,
                act_mins,
                None,
                &mut h_buf[..m_out * d],
            );
        }
    }

    /// Evaluates the `W8/u7` Transformer trunk across `inputs.len()` independent states (supporting
    /// mixed entity counts `N_i`) using batched `W8/u7` GEMMs and Wave 12 L1-fused row-local u7
    /// quantization. Populates `scratch.tokens()` / `scratch.state_tokens(i)` bit-identically to
    /// single-state `forward_trunk`.
    pub fn forward_trunk_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4VnniBatchScratch,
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

    /// Evaluates `W8/u7` trunk + value head (`val_fc1` in `W8/u7`, `val_fc2` in FP32) across
    /// `inputs.len()` independent states into `out[..inputs.len()]` with **0 steady-state heap
    /// allocations** and bit-exact parity with single-state `CpuV4VnniNet`.
    pub fn eval_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4VnniBatchScratch,
        out: &mut [CpuV4Value],
    ) {
        let b_total = inputs.len();
        assert!(
            out.len() >= b_total,
            "CpuV4VnniNet::eval_batch: output slice len {} < inputs len {}",
            out.len(),
            b_total
        );
        if b_total == 0 {
            return;
        }

        let d = self.config.d_model;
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

            // L1-fused final RMSNorm -> u7 on the compacted post-layer-(L-1) token-0 rows in val_h0_batch.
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
        scratch: &mut CpuV4VnniBatchScratch,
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

        // Validate inputs and build local token offsets [0..=chunk_b].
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

        // 0. Batched W8/u7 Goal-FiLM (exact FP32 bias)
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
        let lut1_total = cfg.baked_pair_lut_single_len();

        // 2. Transformer layers: batched W8/u7 GEMMs + L1-fused row-local u7 + per-state Attn.
        // In value-only mode (!apply_final_norm), the final layer prunes to GlobalSummary token 0
        // per state (O(N) attention + chunk_b rows for o_proj/norm2/FFN written into val_h0_batch).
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
                        &mut scratch.buf_d[..chunk_b * d],
                    );
                    for b in 0..chunk_b {
                        let off = scratch.chunk_offsets[b];
                        scratch.qkv[off * qkv_stride..off * qkv_stride + d]
                            .copy_from_slice(&scratch.buf_d[b * d..(b + 1) * d]);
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
                // Compacted final-layer o_proj + norm2 + SwiGLU FFN on ONLY chunk_b rows!
                let h0_out = &mut scratch.val_h0_batch[..chunk_b * d];
                quantize_activations_u7(
                    backend,
                    chunk_b,
                    d,
                    &scratch.buf_d[..chunk_b * d],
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

                let n2_g = layer.norm2.as_slice();
                let row_buf = &mut scratch.norm_row[..d];
                if has_film {
                    for b in 0..chunk_b {
                        let f_off = b * film_dim + film_base;
                        let fg = &scratch.film_batch[f_off + 2 * d..f_off + 3 * d];
                        let fb = &scratch.film_batch[f_off + 3 * d..f_off + 4 * d];
                        rms_norm_film_batch_u7(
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
                            row_buf,
                            &mut scratch.act_u7[b * d_pad4..(b + 1) * d_pad4],
                            &mut scratch.act_scales[b..b + 1],
                            &mut scratch.act_mins[b..b + 1],
                        );
                    }
                } else {
                    rms_norm_batch_u7(
                        tier,
                        backend,
                        chunk_b,
                        d,
                        d_pad4,
                        h0_out,
                        n2_g,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut scratch.act_u7[..chunk_b * d_pad4],
                        &mut scratch.act_scales[..chunk_b],
                        &mut scratch.act_mins[..chunk_b],
                    );
                }

                gemm_w8u7(
                    backend,
                    chunk_b,
                    &layer.gate_up,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    None,
                    &mut scratch.gate_up[..chunk_b * 2 * d_ff],
                );
                let d_ff_pad4 = layer.down.k_pad4;
                let swiglu_row = &mut scratch.swiglu_row[..d_ff];
                swiglu_batch_u7(
                    tier,
                    backend,
                    chunk_b,
                    d_ff,
                    d_ff_pad4,
                    &scratch.gate_up[..chunk_b * 2 * d_ff],
                    swiglu_row,
                    &mut scratch.act_u7[..chunk_b * d_ff_pad4],
                    &mut scratch.act_scales[..chunk_b],
                    &mut scratch.act_mins[..chunk_b],
                );
                gemm_w8u7_add_residual(
                    backend,
                    chunk_b,
                    &layer.down,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    None,
                    h0_out,
                );
            } else {
                // Batched W8/u7 output projection + fused FP32 residual directly into h_buf
                quantize_activations_u7(
                    backend,
                    chunk_m,
                    d,
                    &scratch.buf_d[..chunk_m * d],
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

                // 2b. L1-fused exact FP32 Pre-RMSNorm (+ per-state FiLM) -> u7 quantize for FFN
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
                        rms_norm_film_batch_u7(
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
                        n2_g,
                        RMS_NORM_EPS,
                        row_buf,
                        &mut scratch.act_u7[..chunk_m * d_pad4],
                        &mut scratch.act_scales[..chunk_m],
                        &mut scratch.act_mins[..chunk_m],
                    );
                }

                // Batched W8/u7 Gate+Up -> L1-fused SwiGLU->u7 -> Batched W8/u7 Down + fused residual
                gemm_w8u7(
                    backend,
                    chunk_m,
                    &layer.gate_up,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    None,
                    &mut scratch.gate_up[..chunk_m * 2 * d_ff],
                );
                let d_ff_pad4 = layer.down.k_pad4;
                let swiglu_row = &mut scratch.swiglu_row[..d_ff];
                swiglu_batch_u7(
                    tier,
                    backend,
                    chunk_m,
                    d_ff,
                    d_ff_pad4,
                    &scratch.gate_up[..chunk_m * 2 * d_ff],
                    swiglu_row,
                    &mut scratch.act_u7[..chunk_m * d_ff_pad4],
                    &mut scratch.act_scales[..chunk_m],
                    &mut scratch.act_mins[..chunk_m],
                );
                gemm_w8u7_add_residual(
                    backend,
                    chunk_m,
                    &layer.down,
                    &scratch.act_u7,
                    &scratch.act_scales,
                    &scratch.act_mins,
                    None,
                    h_buf,
                );
            }
        }

        // 3. Optional final RMSNorm across all tokens (skipped in eval_batch, which norms token-0 directly).
        if apply_final_norm {
            let fn_g = self.final_norm.as_slice();
            simd::rms_norm_batch_inplace(tier, chunk_m, d, h_buf, fn_g, RMS_NORM_EPS);
        }
    }

    /// Lazily populates prepacked entity `K_t, V_h, mask_bias` and `Actor, Target` projections
    /// in `W8/u7` (quantizing `H` ONCE).
    fn ensure_policy_kv(&self, scratch: &mut CpuV4VnniScratch) {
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
        scratch.ensure_vnni_capacity(n, d.div_ceil(4) * 4);
        scratch.v4.ensure_trunk_capacity(n);

        let backend = self.backend;
        let slot = &mut scratch.v4.slots[active];
        slot.ensure_entities(n, d, d_pol);
        let h = &slot.h[..n * d];
        let kvat_stride = 4 * d_pol;
        let pol_kvat = &mut scratch.v4.pol_kvat_tmp[..n * kvat_stride];

        quantize_activations_u7(
            backend,
            n,
            d,
            h,
            &mut scratch.act_u7,
            &mut scratch.act_scales,
            &mut scratch.act_mins,
        );
        gemm_w8u7(
            backend,
            n,
            &self.pol_kvat,
            &scratch.act_u7,
            &scratch.act_scales,
            &scratch.act_mins,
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
        scratch: &mut CpuV4VnniScratch,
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
        scratch.ensure_vnni_capacity(n_act, k_max.div_ceil(4) * 4);
        scratch.v4.ensure_action_capacity(n_act);

        let n_pol_heads = self.config.n_pol_heads;
        let pol_head_dim = self.config.pol_head_dim();
        let tier = self.fp32_tier;
        let backend = self.backend;

        let v4 = &mut scratch.v4;
        let act_u7 = &mut scratch.act_u7;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;

        // 1. Q_a = W_act(action_feat) + b_act (W8/u7)
        quantize_activations_u7(
            backend,
            n_act,
            self.config.action_dim,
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

        // 2. Add actor/target embeddings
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

        // Batched FP32 multi-head Cross-Attention over prepacked per-head entity K_t / V_h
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

        // 3. Residual O: q_act += pol_o(ctx_a) (W8/u7 fused residual epilogue)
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

        // 4. Linear(d_pol -> d_pol) (W8/u7) + FP32 SiLU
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

    /// Action Cross-Attention + Sibling Q-Head into caller-provided slices (`0` heap allocs).
    pub fn forward_policy_q_into(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &mut CpuV4VnniScratch,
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
        scratch: &'a mut CpuV4VnniScratch,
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

fn bake_pair_luts(cfg: &V4Config, pair_table: &[f32], pair_table_dyn: Option<&[f32]>) -> Vec<f32> {
    let mut lut = PairBiasSpec::bake_lut(pair_table, cfg.n_layers, cfg.n_heads, cfg.pair_buckets);
    if let Some(ptd) = pair_table_dyn {
        let lut2 = PairBiasSpec::bake_lut(ptd, cfg.n_layers, cfg.n_heads, cfg.pair_buckets);
        lut.extend_from_slice(&lut2);
    }
    lut
}

/// Saves canonical FP32 PPNN v4/v5 weights as a compressed `.cbin` v5 (`W8` or `W4Group32`)
/// deployment checkpoint. Does NOT store the 2,304-entry baked PairBias LUT on disk (baked at load).
pub fn save_cbin_v5_compressed(
    path: impl AsRef<Path>,
    cfg: &V4Config,
    weights: &[f32],
    format: CbinFormat,
) -> io::Result<()> {
    cfg.validate()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let layout = cfg.layout();
    if weights.len() != layout.total_params {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "v5 compressed weight len {} != expected {}",
                weights.len(),
                layout.total_params
            ),
        ));
    }
    if let Some(idx) = weights.iter().position(|v| !v.is_finite()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("v5 compressed weight at index {idx} is non-finite (NaN or Inf)"),
        ));
    }
    // Preflight every quantized matrix BEFORE creating/truncating the destination file.
    let preflight_mat = |off: usize, d_in: usize, d_out: usize| -> io::Result<()> {
        let src = &weights[off..off + d_in * d_out];
        match format {
            CbinFormat::W8 => PackedI8Matrix::preflight_f32(src, d_in, d_out)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)),
            CbinFormat::W4Group32 => {
                if src.iter().any(|&v| w4_raw_scale_overflows_f16(v)) {
                    Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "save_cbin_v5_compressed: weight overflows FP16 group scale in [{d_in}x{d_out}]"
                        ),
                    ))
                } else {
                    Ok(())
                }
            }
        }
    };
    preflight_mat(layout.enc_proj.w_off, layout.enc_proj.d_in, layout.enc_proj.d_out)?;
    if let Some(fp) = layout.film_proj {
        preflight_mat(fp.w_off, fp.d_in, fp.d_out)?;
    }
    for l in &layout.layers {
        preflight_mat(l.qkv.w_off, l.qkv.d_in, l.qkv.d_out)?;
        preflight_mat(l.o_proj.w_off, l.o_proj.d_in, l.o_proj.d_out)?;
        preflight_mat(l.gate_up.w_off, l.gate_up.d_in, l.gate_up.d_out)?;
        preflight_mat(l.down.w_off, l.down.d_in, l.down.d_out)?;
    }
    preflight_mat(layout.val_fc1.w_off, layout.val_fc1.d_in, layout.val_fc1.d_out)?;
    preflight_mat(layout.act_proj.w_off, layout.act_proj.d_in, layout.act_proj.d_out)?;
    preflight_mat(layout.actor_proj.w_off, layout.actor_proj.d_in, layout.actor_proj.d_out)?;
    preflight_mat(layout.target_proj.w_off, layout.target_proj.d_in, layout.target_proj.d_out)?;
    preflight_mat(layout.pol_k.w_off, layout.pol_k.d_in, layout.pol_k.d_out)?;
    preflight_mat(layout.pol_v.w_off, layout.pol_v.d_in, layout.pol_v.d_out)?;
    preflight_mat(layout.pol_o.w_off, layout.pol_o.d_in, layout.pol_o.d_out)?;
    preflight_mat(layout.pol_fc1.w_off, layout.pol_fc1.d_in, layout.pol_fc1.d_out)?;

    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    write_cbin_v5_compressed_header(&mut w, cfg, format)?;

    // 1. Compact FP32 remainder in canonical order.
    let mut written_f32 = 0usize;
    let write_f32s = |w: &mut BufWriter<File>, xs: &[f32], cnt: &mut usize| -> io::Result<()> {
        for &f in xs {
            w.write_all(&f.to_le_bytes())?;
        }
        *cnt += xs.len();
        Ok(())
    };

    write_f32s(
        &mut w,
        &weights[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len],
        &mut written_f32,
    )?;
    if let Some(ptd) = layout.pair_table_dyn {
        write_f32s(&mut w, &weights[ptd.off..ptd.off + ptd.len], &mut written_f32)?;
    }
    if let Some(fp) = layout.film_proj {
        write_f32s(&mut w, &weights[fp.b_off..fp.b_off + fp.d_out], &mut written_f32)?;
    }
    for (i, l) in layout.layers.iter().enumerate() {
        write_f32s(&mut w, &weights[l.norm1.off..l.norm1.off + l.norm1.len], &mut written_f32)?;
        write_f32s(&mut w, &weights[l.norm2.off..l.norm2.off + l.norm2.len], &mut written_f32)?;
        if let Some(&sg) = layout.smolgen_projs.get(i) {
            write_f32s(
                &mut w,
                &weights[sg.w_off..sg.w_off + sg.d_in * sg.d_out],
                &mut written_f32,
            )?;
            write_f32s(&mut w, &weights[sg.b_off..sg.b_off + sg.d_out], &mut written_f32)?;
        }
    }
    write_f32s(
        &mut w,
        &weights[layout.final_norm.off..layout.final_norm.off + layout.final_norm.len],
        &mut written_f32,
    )?;
    write_f32s(
        &mut w,
        &weights[layout.val_fc1.b_off..layout.val_fc1.b_off + layout.val_fc1.d_out],
        &mut written_f32,
    )?;
    write_f32s(
        &mut w,
        &weights[layout.val_fc2.w_off..layout.val_fc2.w_off + layout.val_fc2.d_in * layout.val_fc2.d_out],
        &mut written_f32,
    )?;
    write_f32s(
        &mut w,
        &weights[layout.val_fc2.b_off..layout.val_fc2.b_off + layout.val_fc2.d_out],
        &mut written_f32,
    )?;
    write_f32s(
        &mut w,
        &weights[layout.act_proj.b_off..layout.act_proj.b_off + layout.act_proj.d_out],
        &mut written_f32,
    )?;
    write_f32s(
        &mut w,
        &weights[layout.pol_o.b_off..layout.pol_o.b_off + layout.pol_o.d_out],
        &mut written_f32,
    )?;
    write_f32s(
        &mut w,
        &weights[layout.pol_fc1.b_off..layout.pol_fc1.b_off + layout.pol_fc1.d_out],
        &mut written_f32,
    )?;
    write_f32s(
        &mut w,
        &weights[layout.pol_fc2.w_off..layout.pol_fc2.w_off + layout.pol_fc2.d_in * layout.pol_fc2.d_out],
        &mut written_f32,
    )?;
    write_f32s(
        &mut w,
        &weights[layout.pol_fc2.b_off..layout.pol_fc2.b_off + layout.pol_fc2.d_out],
        &mut written_f32,
    )?;
    debug_assert_eq!(written_f32, v5_compressed_fp32_remainder_len(cfg));

    // 2. Quantized matrices in canonical order (quantized directly from FP32 without double-quant).
    let write_mat = |w: &mut BufWriter<File>, off: usize, d_in: usize, d_out: usize| -> io::Result<()> {
        let src = &weights[off..off + d_in * d_out];
        match format {
            CbinFormat::W8 => PackedI8Matrix::try_from_f32(src, d_in, d_out)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                .write_w8(w),
            CbinFormat::W4Group32 => PackedI8Matrix::write_w4_group32_from_f32(src, d_in, d_out, w),
        }
    };

    let mut q_count = 0usize;
    write_mat(&mut w, layout.enc_proj.w_off, layout.enc_proj.d_in, layout.enc_proj.d_out)?;
    q_count += 1;
    if let Some(fp) = layout.film_proj {
        write_mat(&mut w, fp.w_off, fp.d_in, fp.d_out)?;
        q_count += 1;
    }
    for l in &layout.layers {
        write_mat(&mut w, l.qkv.w_off, l.qkv.d_in, l.qkv.d_out)?;
        write_mat(&mut w, l.o_proj.w_off, l.o_proj.d_in, l.o_proj.d_out)?;
        write_mat(&mut w, l.gate_up.w_off, l.gate_up.d_in, l.gate_up.d_out)?;
        write_mat(&mut w, l.down.w_off, l.down.d_in, l.down.d_out)?;
        q_count += 4;
    }
    write_mat(&mut w, layout.val_fc1.w_off, layout.val_fc1.d_in, layout.val_fc1.d_out)?;
    write_mat(&mut w, layout.act_proj.w_off, layout.act_proj.d_in, layout.act_proj.d_out)?;
    write_mat(&mut w, layout.actor_proj.w_off, layout.actor_proj.d_in, layout.actor_proj.d_out)?;
    write_mat(&mut w, layout.target_proj.w_off, layout.target_proj.d_in, layout.target_proj.d_out)?;
    write_mat(&mut w, layout.pol_k.w_off, layout.pol_k.d_in, layout.pol_k.d_out)?;
    write_mat(&mut w, layout.pol_v.w_off, layout.pol_v.d_in, layout.pol_v.d_out)?;
    write_mat(&mut w, layout.pol_o.w_off, layout.pol_o.d_in, layout.pol_o.d_out)?;
    write_mat(&mut w, layout.pol_fc1.w_off, layout.pol_fc1.d_in, layout.pol_fc1.d_out)?;
    q_count += 8;
    debug_assert_eq!(q_count, v5_compressed_quant_matrix_count(cfg));

    w.flush()
}

/// Reads `count` little-endian `f32` values from `r`, rejecting any `NaN` or `±Inf` with
/// `io::ErrorKind::InvalidData`.
pub(crate) fn read_finite_f32_vec<R: Read>(
    r: &mut R,
    count: usize,
    label: &str,
) -> io::Result<Vec<f32>> {
    let byte_len = count.checked_mul(4).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{label}: f32 byte length overflow"),
        )
    })?;
    let mut raw = vec![0u8; byte_len];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(count);
    for (idx, &chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
        let v = f32::from_le_bytes(chunk);
        if !v.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{label}: non-finite f32 (NaN or Inf) at index {idx}"),
            ));
        }
        out.push(v);
    }
    Ok(out)
}

/// Loads a compressed `.cbin` v5 (`W8` or `W4Group32`) checkpoint straight into a single-copy
/// `CpuV4VnniNet` (unpacking `W4Group32` directly into `W8/u7` packed panels and baking the
/// 2,304-entry `PairBias` LUT at load time).
pub fn load_cbin_v5_vnni(
    path: impl AsRef<Path>,
    expected_schema_hash: Option<u64>,
) -> io::Result<CpuV4VnniNet> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let hdr = read_cbin_v5_compressed_header_from(&mut r)?;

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

    // 1. Read compact FP32 remainder (rejecting NaN / ±Inf).
    let fp32_len = hdr.fp32_remainder_len as usize;
    let fp32 = read_finite_f32_vec(&mut r, fp32_len, "v5 compressed FP32 remainder")?;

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
        Some(AlignedBuf::from_slice_padded(take(&mut cur, cfg.film_out_dim())))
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

    // 2. Read quantized matrices straight into W8/u7 packed panels.
    let read_mat = |r: &mut BufReader<File>, d_in: usize, d_out: usize| -> io::Result<PackedI8Matrix> {
        match hdr.format {
            CbinFormat::W8 => PackedI8Matrix::read_w8(r, d_in, d_out),
            CbinFormat::W4Group32 => PackedI8Matrix::read_w4_group32(r, d_in, d_out),
        }
    };

    let enc_proj = read_mat(&mut r, cfg.entity_dim, d)?;
    let film_proj = match film_b {
        Some(b) => Some(PackedI8Linear {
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
        layers.push(VnniLayerV4 {
            norm1,
            qkv,
            o_proj,
            norm2,
            gate_up,
            down,
            smolgen,
        });
    }

    let val_fc1 = PackedI8Linear {
        w: read_mat(&mut r, d, d)?,
        b: val_fc1_b,
    };
    let act_proj = PackedI8Linear {
        w: read_mat(&mut r, cfg.action_dim, d_pol)?,
        b: act_b,
    };
    let actor_proj = read_mat(&mut r, d, d_pol)?;
    let target_proj = read_mat(&mut r, d, d_pol)?;
    let pol_k = read_mat(&mut r, d, d_pol)?;
    let pol_v = read_mat(&mut r, d, d_pol)?;
    let pol_kvat = PackedI8Matrix::concat4(&pol_k, &pol_v, &actor_proj, &target_proj);
    let pol_o = PackedI8Linear {
        w: read_mat(&mut r, d_pol, d_pol)?,
        b: pol_o_b,
    };
    let pol_fc1 = PackedI8Linear {
        w: read_mat(&mut r, d_pol, d_pol)?,
        b: pol_fc1_b,
    };

    let mut extra = [0u8; 1];
    if r.read(&mut extra)? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected trailing bytes after .cbin v5 compressed payload",
        ));
    }

    Ok(CpuV4VnniNet {
        config: cfg,
        layout: cfg.layout(),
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
mod wave32b_tests {
    use super::*;
    use crate::v4_config::{MAX_V4_AUX_PROBS, MAX_V4_AUX_SCALARS};
    use crate::v4_moe::{
        CpuV4MoeNet, CpuV4MoeScratch, CpuV4VnniMoeNetBatchScratch, update_routing_bias,
    };
    use cortex_env::SplitMix64;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    #[ignore = "Wave 32B Zen-5 E2E benchmark: RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn v4_wave32b_e2e_bench -- --ignored --nocapture"]
    fn v4_wave32b_e2e_bench() {
        eprintln!(
            "[Wave 32B E2E CPU Bench] tier={:?} vnni={:?}",
            simd::active_tier(),
            active_vnni_backend()
        );

        let zero_val = CpuV4Value {
            value_unit: 0.0,
            aux_probs: [0.0; MAX_V4_AUX_PROBS],
            aux_probs_len: 0,
            aux_scalars: [0.0; MAX_V4_AUX_SCALARS],
            aux_scalars_len: 0,
        };

        type OwnedState = (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>);
        let models: &[(&str, V4Config)] = &[
            ("student_96x2", V4Config::student_96x2()),
            ("student_128x2", V4Config::student_128x2()),
            ("tactical_192x3", V4Config::tactical_192x3()),
            (
                "poe_pb16_128x2",
                V4Config::for_domain(80, 64, 16, 16, 128, 2, 4, 256, 64),
            ),
            (
                "poe_pb16_smolgen_128x2",
                V4Config::for_domain(80, 64, 16, 16, 128, 2, 4, 256, 64).with_smolgen(true),
            ),
        ];

        for (mi, &(name, cfg)) in models.iter().enumerate() {
            let fp32 = CpuV4Net::deterministic_init(cfg, 32_100 + mi as u64).expect("init");
            let vnni = CpuV4VnniNet::from_cpu_v4(fp32);
            let max_code = if cfg.pair_buckets == crate::v4_config::PAIR_BUCKETS_TACTICAL {
                crate::v4_config::PAIR_JOINT_COUNT_TACTICAL
            } else {
                cfg.pair_buckets
            };

            for &(n, b, rounds, iters_val, iters_bat) in &[
                (16usize, 8usize, 9usize, 400usize, 100usize),
                (32, 4, 9, 250, 80),
                (64, 2, 9, 150, 60),
            ] {
                let mut rng = SplitMix64::new(32_200 + mi as u64 * 100 + n as u64);
                let owned: Vec<OwnedState> = (0..b)
                    .map(|_| {
                        let ent = (0..n * cfg.entity_dim)
                            .map(|_| rng.next_f32() * 2.0 - 1.0)
                            .collect();
                        let mask = vec![1.0f32; n];
                        let pairs = (0..n * n)
                            .map(|_| (rng.next_u64() as usize % max_code) as u32)
                            .collect();
                        let goal = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
                        (ent, mask, pairs, goal)
                    })
                    .collect();
                let refs: Vec<V4StateRef<'_>> = owned
                    .iter()
                    .map(|(e, m, p, g)| V4StateRef {
                        entities_flat: e,
                        entity_mask: m,
                        pair_codes: p,
                        goal: g,
                    })
                    .collect();

                let mut sc = CpuV4VnniScratch::for_config(&cfg, n, 16, 0);
                let mut bsc = CpuV4VnniBatchScratch::for_net(&vnni, b, n);
                let mut outs = vec![zero_val; b];

                // Warmup
                for _ in 0..20 {
                    black_box(vnni.eval_value_only(
                        &owned[0].0,
                        &owned[0].1,
                        &owned[0].2,
                        &owned[0].3,
                        &mut sc,
                    ));
                    vnni.eval_batch(&refs, &mut bsc, &mut outs);
                    black_box(&outs);
                }

                let mut val_us = Vec::with_capacity(rounds);
                let mut bat_us = Vec::with_capacity(rounds);
                for _ in 0..rounds {
                    let t0 = Instant::now();
                    for _ in 0..iters_val {
                        let v = vnni.eval_value_only(
                            black_box(&owned[0].0),
                            black_box(&owned[0].1),
                            black_box(&owned[0].2),
                            black_box(&owned[0].3),
                            &mut sc,
                        );
                        black_box(v.value_unit);
                    }
                    val_us.push(t0.elapsed().as_secs_f64() * 1e6 / iters_val as f64);

                    let t1 = Instant::now();
                    for _ in 0..iters_bat {
                        vnni.eval_batch(black_box(&refs), &mut bsc, &mut outs);
                        black_box(outs[0].value_unit);
                    }
                    bat_us.push(t1.elapsed().as_secs_f64() * 1e6 / (iters_bat * b) as f64);
                }
                val_us.sort_by(|a, b| a.total_cmp(b));
                bat_us.sort_by(|a, b| a.total_cmp(b));
                eprintln!(
                    "  {name:<22} N={n:2} | eval_value_only min={:6.2} med={:6.2} us | eval_batch(B={b:2}) min={:6.2} med={:6.2} us/state",
                    val_us[0],
                    val_us[rounds / 2],
                    bat_us[0],
                    bat_us[rounds / 2],
                );
            }
        }

        // CpuV4VnniMoeNet eval_batch (calls swiglu_batch_u7 d_ff=128 on every shared + routed expert)
        let dense_cfg = V4Config::tactical_192x3();
        let moe_cfg = dense_cfg.with_moe(8, 2, 128, 128);
        let mut moe_fp32 = CpuV4MoeNet::deterministic_init(moe_cfg, 32_500).expect("moe init");
        let mut rng = SplitMix64::new(32_501);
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

        for &(n, b, iters) in &[(16usize, 16usize, 60usize), (32, 8, 60), (64, 2, 80)] {
            let mut r = SplitMix64::new(32_600 + n as u64);
            let owned: Vec<OwnedState> = (0..b)
                .map(|_| {
                    let ent = (0..n * dense_cfg.entity_dim)
                        .map(|_| r.next_f32() * 2.0 - 1.0)
                        .collect();
                    let mask = vec![1.0f32; n];
                    let pairs = (0..n * n).map(|k| (k % 2304) as u32).collect();
                    let goal = (0..dense_cfg.goal_dim)
                        .map(|_| r.next_f32() - 0.5)
                        .collect();
                    (ent, mask, pairs, goal)
                })
                .collect();
            let refs: Vec<V4StateRef<'_>> = owned
                .iter()
                .map(|(e, m, p, g)| V4StateRef {
                    entities_flat: e,
                    entity_mask: m,
                    pair_codes: p,
                    goal: g,
                })
                .collect();
            let mut bsc = CpuV4VnniMoeNetBatchScratch::for_net(&moe_vnni, b, n);
            let mut outs = vec![zero_val; b];
            for _ in 0..10 {
                moe_vnni.eval_batch(&refs, &mut bsc, &mut outs);
                black_box(&outs);
            }
            let rounds = 9usize;
            let mut bat_us = Vec::with_capacity(rounds);
            for _ in 0..rounds {
                let t0 = Instant::now();
                for _ in 0..iters {
                    moe_vnni.eval_batch(black_box(&refs), &mut bsc, &mut outs);
                    black_box(outs[0].value_unit);
                }
                bat_us.push(t0.elapsed().as_secs_f64() * 1e6 / (iters * b) as f64);
            }
            bat_us.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "  {:<22} N={n:2} | eval_batch(B={b:2}) min={:6.2} med={:6.2} us/state",
                "moe_192x3_k8_d128",
                bat_us[0],
                bat_us[rounds / 2],
            );
        }
    }

    #[test]
    fn wave32b_reg_rmsnorm_and_swiglu_bit_exact_all_backends() {
        let mut rng = SplitMix64::new(0x32B0_F05E);
        let backends = [
            VnniBackend::Scalar,
            VnniBackend::Avx2,
            VnniBackend::AvxVnni,
            VnniBackend::Avx512Vnni,
        ];
        let mut avail_backends = Vec::new();
        for &b in &backends {
            let ok = match b {
                VnniBackend::Avx512Vnni => has_avx512_vnni(),
                VnniBackend::AvxVnni => has_avx_vnni(),
                VnniBackend::Avx2 => has_avx2_u7(),
                VnniBackend::Scalar => true,
            };
            if ok {
                avail_backends.push(b);
            }
        }
        let tier = simd::active_tier();

        // 1. RMSNorm & RMSNorm+FiLM across all reg dims {96, 128, 160, 192, 256} + fallback {64, 320}
        for &d in &[64usize, 96, 128, 160, 192, 256, 320] {
            for &extra_pad in &[0usize, 4] {
                let d_pad4 = d + extra_pad;
                let n = 10usize;
                let mut x: Vec<f32> = (0..n * d).map(|_| (rng.next_f32() - 0.5) * 6.0).collect();
                // Edge rows: all-zeros, constant, negative-zero, NaN, large values
                x[d..2 * d].fill(0.0);
                x[2 * d..3 * d].fill(-0.0);
                x[3 * d..4 * d].fill(2.5);
                x[4 * d + d / 2] = f32::NAN;
                for v in &mut x[5 * d..6 * d] {
                    *v *= 1e4;
                }
                let gamma: Vec<f32> = (0..d).map(|_| rng.next_f32() * 1.5 + 0.2).collect();
                let film_g: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();
                let film_b: Vec<f32> = (0..d).map(|_| (rng.next_f32() - 0.5) * 0.4).collect();

                let mut ref_u7 = vec![0xAAu8; n * d_pad4];
                let mut ref_sc = vec![0.0f32; n];
                let mut ref_mn = vec![0.0f32; n];
                let mut row_buf = vec![0.0f32; d];
                rms_norm_batch_u7(
                    tier,
                    VnniBackend::Scalar,
                    n,
                    d,
                    d_pad4,
                    &x,
                    &gamma,
                    RMS_NORM_EPS,
                    &mut row_buf,
                    &mut ref_u7,
                    &mut ref_sc,
                    &mut ref_mn,
                );

                let mut ref_f_u7 = vec![0xAAu8; n * d_pad4];
                let mut ref_f_sc = vec![0.0f32; n];
                let mut ref_f_mn = vec![0.0f32; n];
                rms_norm_film_batch_u7(
                    tier,
                    VnniBackend::Scalar,
                    n,
                    d,
                    d_pad4,
                    &x,
                    &gamma,
                    &film_g,
                    &film_b,
                    RMS_NORM_EPS,
                    &mut row_buf,
                    &mut ref_f_u7,
                    &mut ref_f_sc,
                    &mut ref_f_mn,
                );

                for &bk in &avail_backends {
                    let mut got_u7 = vec![0x55u8; n * d_pad4];
                    let mut got_sc = vec![0.0f32; n];
                    let mut got_mn = vec![0.0f32; n];
                    rms_norm_batch_u7(
                        tier,
                        bk,
                        n,
                        d,
                        d_pad4,
                        &x,
                        &gamma,
                        RMS_NORM_EPS,
                        &mut row_buf,
                        &mut got_u7,
                        &mut got_sc,
                        &mut got_mn,
                    );
                    assert_eq!(got_u7, ref_u7, "rms_norm u7 mismatch d={d} pad={extra_pad} bk={bk:?}");
                    for i in 0..n {
                        assert_eq!(got_sc[i].to_bits(), ref_sc[i].to_bits(), "rms_norm scale d={d} i={i} bk={bk:?}");
                        assert_eq!(got_mn[i].to_bits(), ref_mn[i].to_bits(), "rms_norm min d={d} i={i} bk={bk:?}");
                    }

                    let mut got_f_u7 = vec![0x55u8; n * d_pad4];
                    let mut got_f_sc = vec![0.0f32; n];
                    let mut got_f_mn = vec![0.0f32; n];
                    rms_norm_film_batch_u7(
                        tier,
                        bk,
                        n,
                        d,
                        d_pad4,
                        &x,
                        &gamma,
                        &film_g,
                        &film_b,
                        RMS_NORM_EPS,
                        &mut row_buf,
                        &mut got_f_u7,
                        &mut got_f_sc,
                        &mut got_f_mn,
                    );
                    assert_eq!(got_f_u7, ref_f_u7, "rms_norm_film u7 mismatch d={d} pad={extra_pad} bk={bk:?}");
                    for i in 0..n {
                        assert_eq!(got_f_sc[i].to_bits(), ref_f_sc[i].to_bits(), "rms_norm_film scale d={d} i={i} bk={bk:?}");
                        assert_eq!(got_f_mn[i].to_bits(), ref_f_mn[i].to_bits(), "rms_norm_film min d={d} i={i} bk={bk:?}");
                    }
                }
            }
        }

        // 2. SwiGLU across reg dims {128, 256} + fallback {64, 512}
        for &d_ff in &[64usize, 128, 256, 512] {
            for &extra_pad in &[0usize, 4] {
                let d_ff_pad4 = d_ff + extra_pad;
                let n = 10usize;
                let mut gu: Vec<f32> = (0..n * 2 * d_ff)
                    .map(|_| (rng.next_f32() - 0.5) * 16.0)
                    .collect();
                gu[2 * d_ff..4 * d_ff].fill(0.0);
                gu[4 * d_ff..6 * d_ff].fill(-120.0); // silu underflow
                gu[6 * d_ff..8 * d_ff].fill(3.0); // constant row
                gu[8 * d_ff + d_ff / 3] = f32::NAN;

                let mut ref_u7 = vec![0xAAu8; n * d_ff_pad4];
                let mut ref_sc = vec![0.0f32; n];
                let mut ref_mn = vec![0.0f32; n];
                let mut row_buf = vec![0.0f32; d_ff];
                swiglu_batch_u7(
                    tier,
                    VnniBackend::Scalar,
                    n,
                    d_ff,
                    d_ff_pad4,
                    &gu,
                    &mut row_buf,
                    &mut ref_u7,
                    &mut ref_sc,
                    &mut ref_mn,
                );

                for &bk in &avail_backends {
                    let mut got_u7 = vec![0x55u8; n * d_ff_pad4];
                    let mut got_sc = vec![0.0f32; n];
                    let mut got_mn = vec![0.0f32; n];
                    swiglu_batch_u7(
                        tier,
                        bk,
                        n,
                        d_ff,
                        d_ff_pad4,
                        &gu,
                        &mut row_buf,
                        &mut got_u7,
                        &mut got_sc,
                        &mut got_mn,
                    );
                    assert_eq!(got_u7, ref_u7, "swiglu u7 mismatch d_ff={d_ff} pad={extra_pad} bk={bk:?}");
                    for i in 0..n {
                        assert_eq!(got_sc[i].to_bits(), ref_sc[i].to_bits(), "swiglu scale d_ff={d_ff} i={i} bk={bk:?}");
                        assert_eq!(got_mn[i].to_bits(), ref_mn[i].to_bits(), "swiglu min d_ff={d_ff} i={i} bk={bk:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn wave32b_full_models_bit_exact_all_backends() {
        let mut avail_backends = vec![VnniBackend::Scalar];
        if has_avx2_u7() {
            avail_backends.push(VnniBackend::Avx2);
        }
        if has_avx_vnni() {
            avail_backends.push(VnniBackend::AvxVnni);
        }
        if has_avx512_vnni() {
            avail_backends.push(VnniBackend::Avx512Vnni);
        }

        let configs = [
            V4Config::student_96x2(),
            V4Config::student_128x2(),
            V4Config::student_160x2(),
            V4Config::tactical_192x3(),
            V4Config::tactical_256x2(),
            V4Config::for_domain(80, 64, 16, 16, 128, 2, 4, 256, 64),
            V4Config::for_domain(80, 64, 16, 16, 128, 2, 4, 256, 64).with_smolgen(true),
        ];
        for (ci, cfg) in configs.iter().copied().enumerate() {
            let fp32 = CpuV4Net::deterministic_init(cfg, 32_700 + ci as u64).expect("init");
            let base = CpuV4VnniNet::from_cpu_v4(fp32);
            let mut rng = SplitMix64::new(32_800 + ci as u64);
            let n = 19usize;
            let ent: Vec<f32> = (0..n * cfg.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mask: Vec<f32> = (0..n).map(|j| if j == 17 { 0.0 } else { 1.0 }).collect();
            let pairs: Vec<u32> = (0..n * n).map(|_| (rng.next_u64() % 32) as u32).collect();
            let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();

            let mut ref_net = base.clone();
            ref_net.backend = VnniBackend::Scalar;
            let mut sc = CpuV4VnniScratch::for_config(&cfg, n, 16, 0);
            let ref_val = ref_net.eval_value_only(&ent, &mask, &pairs, &goal, &mut sc);

            for &bk in &avail_backends {
                let mut net = base.clone();
                net.backend = bk;
                let got_val = net.eval_value_only(&ent, &mask, &pairs, &goal, &mut sc);
                assert_eq!(
                    got_val.value_unit.to_bits(),
                    ref_val.value_unit.to_bits(),
                    "full model bit-exact mismatch cfg_idx={ci} bk={bk:?}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "Wave 32B isolated interleaved A/B microbench (reg vs row_buf for RMSNorm & SwiGLU): RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn wave32b_vnni_fusion_ab_bench -- --ignored --nocapture"]
    fn wave32b_vnni_fusion_ab_bench() {
        if simd::active_tier() != SimdTier::Avx512 || !has_avx512_vnni() {
            eprintln!("skip: requires AVX-512 VNNI");
            return;
        }
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
        unsafe fn fallback_rms_norm(
            n: usize, d: usize, x: &[f32], gamma: &[f32], eps: f32,
            row_buf: &mut [f32], out_u7: &mut [u8], out_sc: &mut [f32], out_mn: &mut [f32],
        ) {
            let row_buf = &mut row_buf[..d];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx512::rms_norm_row_with_minmax_inline(&x[i * d..(i + 1) * d], gamma, eps, row_buf)
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_sc[i] = scale;
                out_mn[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d);
                    } else {
                        avx512_vnni::quantize_row_u7_known_scale_inline(d, d, row_buf.as_ptr(), x_min, inv_scale, dp);
                    }
                }
            }
        }
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
        unsafe fn fallback_rms_norm_film(
            n: usize, d: usize, x: &[f32], gamma: &[f32], fg: &[f32], fb: &[f32], eps: f32,
            row_buf: &mut [f32], out_u7: &mut [u8], out_sc: &mut [f32], out_mn: &mut [f32],
        ) {
            let row_buf = &mut row_buf[..d];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx512::rms_norm_film_row_with_minmax_inline(&x[i * d..(i + 1) * d], gamma, fg, fb, eps, row_buf)
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_sc[i] = scale;
                out_mn[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d);
                    } else {
                        avx512_vnni::quantize_row_u7_known_scale_inline(d, d, row_buf.as_ptr(), x_min, inv_scale, dp);
                    }
                }
            }
        }
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        #[target_feature(enable = "avx512f,fma,avx512bw,avx512vl,avx512vnni")]
        unsafe fn fallback_swiglu(
            n: usize, d_ff: usize, gu: &[f32],
            row_buf: &mut [f32], out_u7: &mut [u8], out_sc: &mut [f32], out_mn: &mut [f32],
        ) {
            let row_buf = &mut row_buf[..d_ff];
            for i in 0..n {
                let (mn, mx) = unsafe {
                    simd::avx512::swiglu_row_with_minmax_inline(&gu[i * 2 * d_ff..(i + 1) * 2 * d_ff], row_buf)
                };
                let (scale, x_min, inv_scale) = prepare_u7_quant(mn, mx);
                out_sc[i] = scale;
                out_mn[i] = x_min;
                unsafe {
                    let dp = out_u7.as_mut_ptr().add(i * d_ff);
                    if inv_scale == 0.0 {
                        core::ptr::write_bytes(dp, 0, d_ff);
                    } else {
                        avx512_vnni::quantize_row_u7_known_scale_inline(d_ff, d_ff, row_buf.as_ptr(), x_min, inv_scale, dp);
                    }
                }
            }
        }

        let mut rng = SplitMix64::new(0x32B0_F051);
        let n = 64usize;
        let rounds = 15usize;
        let iters = 3000usize;

        eprintln!("\n=== Interleaved A/B: AVX-512 Register-Resident rms_norm_batch_u7 (n={n}) ===");
        for &d in &[96usize, 128, 192] {
            let x: Vec<f32> = (0..n * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let g: Vec<f32> = (0..d).map(|_| rng.next_f32() + 0.5).collect();
            let fg: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();
            let fb: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();
            let mut rb = vec![0.0f32; d];
            let mut u7 = vec![0u8; n * d];
            let mut sc = vec![0.0f32; n];
            let mut mn = vec![0.0f32; n];

            let (mut t_old, mut t_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
            let (mut tf_old, mut tf_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
            for _ in 0..rounds {
                let ta = Instant::now();
                for _ in 0..iters {
                    unsafe { fallback_rms_norm(n, d, black_box(&x), &g, RMS_NORM_EPS, &mut rb, &mut u7, &mut sc, &mut mn); }
                    black_box(u7[0]);
                }
                t_old.push(ta.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let tb = Instant::now();
                for _ in 0..iters {
                    rms_norm_batch_u7(SimdTier::Avx512, VnniBackend::Avx512Vnni, n, d, d, black_box(&x), &g, RMS_NORM_EPS, &mut rb, &mut u7, &mut sc, &mut mn);
                    black_box(u7[0]);
                }
                t_new.push(tb.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let tc = Instant::now();
                for _ in 0..iters {
                    unsafe { fallback_rms_norm_film(n, d, black_box(&x), &g, &fg, &fb, RMS_NORM_EPS, &mut rb, &mut u7, &mut sc, &mut mn); }
                    black_box(u7[0]);
                }
                tf_old.push(tc.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let td = Instant::now();
                for _ in 0..iters {
                    rms_norm_film_batch_u7(SimdTier::Avx512, VnniBackend::Avx512Vnni, n, d, d, black_box(&x), &g, &fg, &fb, RMS_NORM_EPS, &mut rb, &mut u7, &mut sc, &mut mn);
                    black_box(u7[0]);
                }
                tf_new.push(td.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            t_old.sort_by(|a, b| a.total_cmp(b));
            t_new.sort_by(|a, b| a.total_cmp(b));
            tf_old.sort_by(|a, b| a.total_cmp(b));
            tf_new.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "  d={d:3} norm     : row_buf={:5.3} (med {:5.3}) -> reg={:5.3} (med {:5.3}) us | {:.2}x (med {:.2}x)",
                t_old[0], t_old[rounds / 2], t_new[0], t_new[rounds / 2],
                t_old[0] / t_new[0], t_old[rounds / 2] / t_new[rounds / 2],
            );
            eprintln!(
                "  d={d:3} norm+film: row_buf={:5.3} (med {:5.3}) -> reg={:5.3} (med {:5.3}) us | {:.2}x (med {:.2}x)",
                tf_old[0], tf_old[rounds / 2], tf_new[0], tf_new[rounds / 2],
                tf_old[0] / tf_new[0], tf_old[rounds / 2] / tf_new[rounds / 2],
            );
        }

        eprintln!("\n=== Interleaved A/B: AVX-512 Register-Resident swiglu_batch_u7 (n={n}) ===");
        for &d_ff in &[128usize] {
            let gu: Vec<f32> = (0..n * 2 * d_ff).map(|_| (rng.next_f32() - 0.5) * 6.0).collect();
            let mut rb = vec![0.0f32; d_ff];
            let mut u7 = vec![0u8; n * d_ff];
            let mut sc = vec![0.0f32; n];
            let mut mn = vec![0.0f32; n];
            let (mut t_old, mut t_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
            for _ in 0..rounds {
                let ta = Instant::now();
                for _ in 0..iters {
                    unsafe { fallback_swiglu(n, d_ff, black_box(&gu), &mut rb, &mut u7, &mut sc, &mut mn); }
                    black_box(u7[0]);
                }
                t_old.push(ta.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let tb = Instant::now();
                for _ in 0..iters {
                    swiglu_batch_u7(SimdTier::Avx512, VnniBackend::Avx512Vnni, n, d_ff, d_ff, black_box(&gu), &mut rb, &mut u7, &mut sc, &mut mn);
                    black_box(u7[0]);
                }
                t_new.push(tb.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            t_old.sort_by(|a, b| a.total_cmp(b));
            t_new.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "  d_ff={d_ff:3} swiglu: row_buf={:5.3} (med {:5.3}) -> reg={:5.3} (med {:5.3}) us | {:.2}x (med {:.2}x)",
                t_old[0], t_old[rounds / 2], t_new[0], t_new[rounds / 2],
                t_old[0] / t_new[0], t_old[rounds / 2] / t_new[rounds / 2],
            );
        }
    }

    #[test]
    fn wave32c_rms_norm_fp32_and_u7_bit_exact_all_backends() {
        let tier = simd::active_tier();
        let mut avail_backends = vec![VnniBackend::Scalar];
        if has_avx2_u7() {
            avail_backends.push(VnniBackend::Avx2);
        }
        if has_avx_vnni() {
            avail_backends.push(VnniBackend::AvxVnni);
        }
        if has_avx512_vnni() {
            avail_backends.push(VnniBackend::Avx512Vnni);
        }

        let mut rng = SplitMix64::new(0x32C0_0001);
        for &d in &[64usize, 96, 128, 160, 192, 256] {
            for &extra_pad in &[0usize, 4] {
                let d_pad4 = d + extra_pad;
                let n = 10usize;
                let mut x: Vec<f32> = (0..n * d).map(|_| rng.next_f32() * 6.0 - 3.0).collect();
                x[d..2 * d].fill(0.0);
                x[2 * d..3 * d].fill(2.5);
                x[3 * d + d / 2] = f32::NAN;
                let gamma: Vec<f32> = (0..d).map(|_| rng.next_f32() * 1.5 + 0.25).collect();
                let film_g: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();
                let film_b: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();

                // Reference: unfused simd::rms_norm[_film]_batch_into + quantize_activations_u7 (Scalar)
                let mut ref_fp = vec![0.0f32; n * d];
                let mut ref_u7 = vec![0xAAu8; n * d_pad4];
                let mut ref_sc = vec![0.0f32; n];
                let mut ref_mn = vec![0.0f32; n];
                rms_norm_batch_fp32_and_u7(
                    tier,
                    VnniBackend::Scalar,
                    n,
                    d,
                    d_pad4,
                    &x,
                    &gamma,
                    RMS_NORM_EPS,
                    &mut ref_fp,
                    &mut ref_u7,
                    &mut ref_sc,
                    &mut ref_mn,
                );
                let mut unfused_fp = vec![0.0f32; n * d];
                simd::rms_norm_batch_into(tier, n, d, &x, &gamma, RMS_NORM_EPS, &mut unfused_fp);
                for i in 0..n * d {
                    if unfused_fp[i].is_nan() {
                        assert!(ref_fp[i].is_nan(), "rms_norm fp32 NaN mismatch d={d} i={i}");
                    } else {
                        assert_eq!(
                            ref_fp[i].to_bits(),
                            unfused_fp[i].to_bits(),
                            "rms_norm fp32 vs unfused mismatch d={d} i={i}"
                        );
                    }
                }
                if extra_pad == 0 {
                    let mut u_u7 = vec![0xCCu8; n * d];
                    let mut u_sc = vec![0.0f32; n];
                    let mut u_mn = vec![0.0f32; n];
                    quantize_activations_u7(
                        VnniBackend::Scalar,
                        n,
                        d,
                        &unfused_fp,
                        &mut u_u7,
                        &mut u_sc,
                        &mut u_mn,
                    );
                    assert_eq!(ref_u7, u_u7, "rms_norm u7 vs unfused mismatch d={d}");
                    for i in 0..n {
                        assert_eq!(ref_sc[i].to_bits(), u_sc[i].to_bits());
                        assert_eq!(ref_mn[i].to_bits(), u_mn[i].to_bits());
                    }
                }

                for &bk in &avail_backends {
                    let mut got_fp = vec![-1.0f32; n * d];
                    let mut got_u7 = vec![0x55u8; n * d_pad4];
                    let mut got_sc = vec![0.0f32; n];
                    let mut got_mn = vec![0.0f32; n];
                    rms_norm_batch_fp32_and_u7(
                        tier,
                        bk,
                        n,
                        d,
                        d_pad4,
                        &x,
                        &gamma,
                        RMS_NORM_EPS,
                        &mut got_fp,
                        &mut got_u7,
                        &mut got_sc,
                        &mut got_mn,
                    );
                    for i in 0..n * d {
                        if ref_fp[i].is_nan() {
                            assert!(got_fp[i].is_nan());
                        } else {
                            assert_eq!(
                                got_fp[i].to_bits(),
                                ref_fp[i].to_bits(),
                                "rms_norm fp32 mismatch d={d} pad={extra_pad} bk={bk:?} i={i}"
                            );
                        }
                    }
                    assert_eq!(
                        got_u7, ref_u7,
                        "rms_norm u7 mismatch d={d} pad={extra_pad} bk={bk:?}"
                    );
                    for i in 0..n {
                        assert_eq!(got_sc[i].to_bits(), ref_sc[i].to_bits());
                        assert_eq!(got_mn[i].to_bits(), ref_mn[i].to_bits());
                    }
                }

                // With FiLM
                let mut ref_ffp = vec![0.0f32; n * d];
                let mut ref_fu7 = vec![0xAAu8; n * d_pad4];
                let mut ref_fsc = vec![0.0f32; n];
                let mut ref_fmn = vec![0.0f32; n];
                rms_norm_film_batch_fp32_and_u7(
                    tier,
                    VnniBackend::Scalar,
                    n,
                    d,
                    d_pad4,
                    &x,
                    &gamma,
                    &film_g,
                    &film_b,
                    RMS_NORM_EPS,
                    &mut ref_ffp,
                    &mut ref_fu7,
                    &mut ref_fsc,
                    &mut ref_fmn,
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
                for i in 0..n * d {
                    if unfused_ffp[i].is_nan() {
                        assert!(ref_ffp[i].is_nan());
                    } else {
                        assert_eq!(
                            ref_ffp[i].to_bits(),
                            unfused_ffp[i].to_bits(),
                            "rms_norm_film fp32 vs unfused mismatch d={d} i={i}"
                        );
                    }
                }
                for &bk in &avail_backends {
                    let mut got_fp = vec![-1.0f32; n * d];
                    let mut got_u7 = vec![0x55u8; n * d_pad4];
                    let mut got_sc = vec![0.0f32; n];
                    let mut got_mn = vec![0.0f32; n];
                    rms_norm_film_batch_fp32_and_u7(
                        tier,
                        bk,
                        n,
                        d,
                        d_pad4,
                        &x,
                        &gamma,
                        &film_g,
                        &film_b,
                        RMS_NORM_EPS,
                        &mut got_fp,
                        &mut got_u7,
                        &mut got_sc,
                        &mut got_mn,
                    );
                    for i in 0..n * d {
                        if ref_ffp[i].is_nan() {
                            assert!(got_fp[i].is_nan());
                        } else {
                            assert_eq!(
                                got_fp[i].to_bits(),
                                ref_ffp[i].to_bits(),
                                "rms_norm_film fp32 mismatch d={d} pad={extra_pad} bk={bk:?} i={i}"
                            );
                        }
                    }
                    assert_eq!(
                        got_u7, ref_fu7,
                        "rms_norm_film u7 mismatch d={d} pad={extra_pad} bk={bk:?}"
                    );
                    for i in 0..n {
                        assert_eq!(got_sc[i].to_bits(), ref_fsc[i].to_bits());
                        assert_eq!(got_mn[i].to_bits(), ref_fmn[i].to_bits());
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "Wave 32C isolated interleaved A/B microbench (unfused rms_norm+quant vs fused rms_norm_batch_fp32_and_u7): RUSTFLAGS='-C target-cpu=native' cargo test --release -p cortex-nn wave32c_vnni_fp32_and_u7_ab_bench -- --ignored --nocapture"]
    fn wave32c_vnni_fp32_and_u7_ab_bench() {
        if simd::active_tier() != SimdTier::Avx512 || !has_avx512_vnni() {
            eprintln!("skip: requires AVX-512 VNNI");
            return;
        }
        let mut rng = SplitMix64::new(0x32C0_A001);
        let rounds = 15usize;
        for &(n, iters) in &[(64usize, 3000usize), (256usize, 800usize)] {
            eprintln!(
                "\n=== Wave 32C Interleaved A/B: W8 rms_norm[_film]_batch_fp32_and_u7 (n={n}) ==="
            );
            for &d in &[96usize, 128, 192] {
                let x: Vec<f32> = (0..n * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let g: Vec<f32> = (0..d).map(|_| rng.next_f32() + 0.5).collect();
                let fg: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();
                let fb: Vec<f32> = (0..d).map(|_| rng.next_f32() - 0.5).collect();
                let mut fp = vec![0.0f32; n * d];
                let mut u7 = vec![0u8; n * d];
                let mut sc = vec![0.0f32; n];
                let mut mn = vec![0.0f32; n];

                let (mut t_old, mut t_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
                let (mut tf_old, mut tf_new) = (Vec::with_capacity(rounds), Vec::with_capacity(rounds));
                for _ in 0..rounds {
                    let ta = Instant::now();
                    for _ in 0..iters {
                        simd::rms_norm_batch_into(
                            SimdTier::Avx512,
                            n,
                            d,
                            black_box(&x),
                            &g,
                            RMS_NORM_EPS,
                            &mut fp,
                        );
                        quantize_activations_u7(
                            VnniBackend::Avx512Vnni,
                            n,
                            d,
                            &fp,
                            &mut u7,
                            &mut sc,
                            &mut mn,
                        );
                        black_box((fp[0], u7[0]));
                    }
                    t_old.push(ta.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let tb = Instant::now();
                    for _ in 0..iters {
                        rms_norm_batch_fp32_and_u7(
                            SimdTier::Avx512,
                            VnniBackend::Avx512Vnni,
                            n,
                            d,
                            d,
                            black_box(&x),
                            &g,
                            RMS_NORM_EPS,
                            &mut fp,
                            &mut u7,
                            &mut sc,
                            &mut mn,
                        );
                        black_box((fp[0], u7[0]));
                    }
                    t_new.push(tb.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let tc = Instant::now();
                    for _ in 0..iters {
                        simd::rms_norm_film_batch_into(
                            SimdTier::Avx512,
                            n,
                            d,
                            black_box(&x),
                            &g,
                            &fg,
                            &fb,
                            RMS_NORM_EPS,
                            &mut fp,
                        );
                        quantize_activations_u7(
                            VnniBackend::Avx512Vnni,
                            n,
                            d,
                            &fp,
                            &mut u7,
                            &mut sc,
                            &mut mn,
                        );
                        black_box((fp[0], u7[0]));
                    }
                    tf_old.push(tc.elapsed().as_secs_f64() * 1e6 / iters as f64);

                    let td = Instant::now();
                    for _ in 0..iters {
                        rms_norm_film_batch_fp32_and_u7(
                            SimdTier::Avx512,
                            VnniBackend::Avx512Vnni,
                            n,
                            d,
                            d,
                            black_box(&x),
                            &g,
                            &fg,
                            &fb,
                            RMS_NORM_EPS,
                            &mut fp,
                            &mut u7,
                            &mut sc,
                            &mut mn,
                        );
                        black_box((fp[0], u7[0]));
                    }
                    tf_new.push(td.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }
                t_old.sort_by(|a, b| a.total_cmp(b));
                t_new.sort_by(|a, b| a.total_cmp(b));
                tf_old.sort_by(|a, b| a.total_cmp(b));
                tf_new.sort_by(|a, b| a.total_cmp(b));
                eprintln!(
                    "  d={d:3} norm     : unfused={:5.3} (med {:5.3}) -> fused={:5.3} (med {:5.3}) us | {:.2}x (med {:.2}x)",
                    t_old[0],
                    t_old[rounds / 2],
                    t_new[0],
                    t_new[rounds / 2],
                    t_old[0] / t_new[0],
                    t_old[rounds / 2] / t_new[rounds / 2],
                );
                eprintln!(
                    "  d={d:3} norm+film: unfused={:5.3} (med {:5.3}) -> fused={:5.3} (med {:5.3}) us | {:.2}x (med {:.2}x)",
                    tf_old[0],
                    tf_old[rounds / 2],
                    tf_new[0],
                    tf_new[rounds / 2],
                    tf_old[0] / tf_new[0],
                    tf_old[rounds / 2] / tf_new[rounds / 2],
                );
            }
        }
    }

    #[test]
    fn packed_i8_matrix_rejects_non_finite_weights() {
        let valid = vec![0.25f32; 8 * 16];
        let mut mat = PackedI8Matrix::from_f32(&valid, 8, 16);
        let orig_scales = mat.w_scale.as_slice().to_vec();

        // All-NaN, single-NaN, +Inf, -Inf must all fail `try_from_f32` / `try_update_from_f32`
        // without mutating an existing matrix.
        let all_nan = vec![f32::NAN; 8 * 16];
        let mut single_nan = valid.clone();
        single_nan[17] = f32::NAN;
        let mut pos_inf = valid.clone();
        pos_inf[0] = f32::INFINITY;
        let mut neg_inf = valid.clone();
        neg_inf[8 * 16 - 1] = f32::NEG_INFINITY;

        for bad in [&all_nan, &single_nan, &pos_inf, &neg_inf] {
            assert!(PackedI8Matrix::try_from_f32(bad, 8, 16).is_err());
            assert!(mat.try_update_from_f32(bad).is_err());
            assert_eq!(mat.w_scale.as_slice(), orig_scales.as_slice());

            let mut sink = Vec::new();
            let err = PackedI8Matrix::write_w4_group32_from_f32(bad, 8, 16, &mut sink)
                .expect_err("write_w4_group32_from_f32 must reject non-finite weights");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }

        // Finite weight overflowing FP16 scale (`1e6 / 7.0 > 65504`) must also be rejected.
        let mut f16_overflow = valid;
        f16_overflow[4] = 1e6f32;
        let mut sink = Vec::new();
        let err = PackedI8Matrix::write_w4_group32_from_f32(&f16_overflow, 8, 16, &mut sink)
            .expect_err("write_w4_group32_from_f32 must reject FP16 scale overflow");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    #[should_panic(expected = "non-finite weight")]
    fn packed_i8_matrix_from_f32_panics_on_nan() {
        let mut w = vec![0.1f32; 8 * 16];
        w[3] = f32::NAN;
        let _ = PackedI8Matrix::from_f32(&w, 8, 16);
    }

    #[test]
    #[should_panic(expected = "non-finite weight")]
    fn packed_i8_matrix_from_f32_panics_on_inf() {
        let mut w = vec![0.1f32; 8 * 16];
        w[3] = f32::INFINITY;
        let _ = PackedI8Matrix::from_f32(&w, 8, 16);
    }

    #[test]
    #[should_panic(expected = "non-finite weight")]
    fn packed_i8_matrix_from_concat4_panics_on_nan() {
        let ok = vec![0.1f32; 8 * 16];
        let mut bad = ok.clone();
        bad[5] = f32::NAN;
        let _ = PackedI8Matrix::from_concat4_f32(&ok, &bad, &ok, &ok, 8, 16);
    }

    #[test]
    fn wave40a_vnni_refresh_transactional_same_addr_clone_and_bounds() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let cfg = V4Config::student_96x2().with_smolgen(true);
        let n = 8usize;
        let a = 5usize;
        let mut rng = SplitMix64::new(40_601);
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
        let sigs: Vec<u64> = (0..n as u64).map(|i| 500 + i).collect();

        let fp1 = CpuV4Net::deterministic_init(cfg, 40_610).expect("fp1");
        let fp2 = CpuV4Net::deterministic_init(cfg, 40_620).expect("fp2");
        let w2 = fp2.weights().to_vec();
        let mut net = CpuV4VnniNet::from_cpu_v4(fp1);

        let mut sc = CpuV4VnniScratch::for_config(&cfg, n, a, 4);
        let mut delta: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, n);
        let mut pol = vec![0.0f32; a];
        let mut q = vec![0.0f32; a];

        // Warm all caches under net1.
        assert!(!net.forward_trunk_cached(1, 2, &entities, &mask, &pair_codes, &goal, &mut sc));
        assert!(net.forward_trunk_cached(1, 2, &entities, &mask, &pair_codes, &goal, &mut sc));
        let v1_ref = net.forward_value(&mut sc);
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut pol, &mut q);
        let pol1_ref = pol.clone();
        let q1_ref = q.clone();
        net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 2, &sigs, &mut delta, &mut sc);
        let h1_ref = sc.v4.active_tokens().to_vec();
        let _ = net.forward_trunk_cached(1, 2, &entities, &mask, &pair_codes, &goal, &mut sc);
        assert!(net.forward_trunk_cached(1, 2, &entities, &mask, &pair_codes, &goal, &mut sc));

        // 1. Transactional rejection: NaN/Inf late in weights (after pair_table & enc_proj) must
        //    return Err without mutating pair_table/LUT/panels or bumping model_gen.
        let gen_before = net.model_gen();
        let layout = cfg.layout();
        for (bad_val, bad_idx) in [
            (f32::NAN, layout.pair_table.off),
            (f32::INFINITY, layout.pol_k.w_off + 7),
            (f32::NEG_INFINITY, layout.pol_fc2.b_off),
        ] {
            let mut bad_w = w2.clone();
            bad_w[bad_idx] = bad_val;
            assert!(
                net.update_weights_inplace(&bad_w).is_err(),
                "VNNI update_weights_inplace must reject non-finite weight at idx {bad_idx}"
            );
            assert_eq!(net.model_gen(), gen_before);
        }
        // Fresh scratch after rejected reload MUST match pre-failure outputs bit-for-bit!
        let mut fresh1 = CpuV4VnniScratch::for_config(&cfg, n, a, 2);
        let mut pol_f1 = vec![0.0f32; a];
        let mut q_f1 = vec![0.0f32; a];
        net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut fresh1);
        assert_eq!(
            fresh1.v4.active_tokens().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            h1_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(net.forward_value(&mut fresh1).value_unit.to_bits(), v1_ref.value_unit.to_bits());
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut fresh1, &mut pol_f1, &mut q_f1);
        assert_eq!(
            pol_f1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            pol1_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            q_f1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            q1_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(CpuV4VnniNet::from_weights(cfg, vec![f32::NAN; layout.total_params]).is_err());

        // 2. Valid in-place refresh invalidates trunk cache, Layer0DeltaCache, and lazy K/V.
        net.update_weights_inplace(&w2).expect("valid vnni refresh");
        assert_ne!(net.model_gen(), gen_before);

        let mut fresh2 = CpuV4VnniScratch::for_config(&cfg, n, a, 2);
        let mut pol_f2 = vec![0.0f32; a];
        let mut q_f2 = vec![0.0f32; a];
        net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut fresh2);
        let v2_ref = net.forward_value(&mut fresh2);
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut fresh2, &mut pol_f2, &mut q_f2);
        let h2_ref = fresh2.v4.active_tokens().to_vec();
        assert_ne!(v2_ref.value_unit.to_bits(), v1_ref.value_unit.to_bits());

        assert!(!net.forward_trunk_cached(1, 2, &entities, &mask, &pair_codes, &goal, &mut sc));
        assert_eq!(
            sc.v4.active_tokens().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            h2_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(net.forward_value(&mut sc).value_unit.to_bits(), v2_ref.value_unit.to_bits());
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut sc, &mut pol, &mut q);
        assert_eq!(
            pol.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            pol_f2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            q.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            q_f2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 2, &sigs, &mut delta, &mut sc);
        assert_eq!(
            sc.v4.active_tokens().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            h2_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 3. Clone & same-address replacement (*boxed = other).
        let cloned = net.clone();
        assert_ne!(cloned.model_gen(), net.model_gen());
        let _ = net.forward_trunk_cached(9, 10, &entities, &mask, &pair_codes, &goal, &mut sc);
        assert!(!cloned.forward_trunk_cached(9, 10, &entities, &mask, &pair_codes, &goal, &mut sc));

        let mut boxed = Box::new(CpuV4VnniNet::from_cpu_v4(
            CpuV4Net::deterministic_init(cfg, 40_630).expect("box a"),
        ));
        let addr = (&*boxed as *const CpuV4VnniNet) as usize;
        let _ = boxed.forward_trunk_cached(15, 16, &entities, &mask, &pair_codes, &goal, &mut sc);
        boxed.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 16, &sigs, &mut delta, &mut sc);
        let v_a = boxed.forward_value(&mut sc);

        *boxed = CpuV4VnniNet::from_cpu_v4(
            CpuV4Net::deterministic_init(cfg, 40_640).expect("box b"),
        );
        assert_eq!((&*boxed as *const CpuV4VnniNet) as usize, addr);

        let mut fresh_b = CpuV4VnniScratch::for_config(&cfg, n, a, 2);
        boxed.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut fresh_b);
        let v_b = boxed.forward_value(&mut fresh_b);
        let h_b = fresh_b.v4.active_tokens().to_vec();
        assert_ne!(v_b.value_unit.to_bits(), v_a.value_unit.to_bits());
        assert!(!boxed.forward_trunk_cached(15, 16, &entities, &mask, &pair_codes, &goal, &mut sc));
        assert_eq!(boxed.forward_value(&mut sc).value_unit.to_bits(), v_b.value_unit.to_bits());
        boxed.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 16, &sigs, &mut delta, &mut sc);
        assert_eq!(
            sc.v4.active_tokens().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            h_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 4. Malformed action/entity lengths panic cleanly in release mode too.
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
    fn wave41a_cbin_v5_rejects_non_finite_fp32_remainder() {
        let cfg = V4Config::student_96x2().with_smolgen(true);
        let fp = CpuV4Net::deterministic_init(cfg, 41_101).expect("fp init");
        let tmp = std::env::temp_dir().join(format!(
            "cortex_w41a_v5_rem_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp);

        let d = cfg.d_model;
        let d_pol = cfg.d_pol;
        let val_out = cfg.val_out_dim();
        let lh_pb = cfg.n_layers * cfg.n_heads * cfg.pair_buckets;
        let sg_out = 2 * cfg.n_heads;

        // Compute exact f32 indices of distinct FP32 remainder sections.
        let idx_pair_table = 0usize;
        let idx_pair_table_dyn = lh_pb;
        let idx_film_b = 2 * lh_pb;
        let idx_layer0_norm1 = idx_film_b + cfg.film_out_dim();
        let idx_layer0_norm2 = idx_layer0_norm1 + d;
        let idx_layer0_sg_w = idx_layer0_norm2 + d;
        let idx_layer0_sg_b = idx_layer0_sg_w + d * sg_out;
        let after_layers =
            idx_layer0_norm1 + cfg.n_layers * (2 * d + d * sg_out + sg_out);
        let idx_final_norm = after_layers;
        let idx_val_fc1_b = idx_final_norm + d;
        let idx_val_fc2_w = idx_val_fc1_b + d;
        let idx_val_fc2_b = idx_val_fc2_w + d * val_out;
        let idx_act_b = idx_val_fc2_b + val_out;
        let idx_pol_o_b = idx_act_b + d_pol;
        let idx_pol_fc1_b = idx_pol_o_b + d_pol;
        let idx_pol_fc2_w = idx_pol_fc1_b + d_pol;
        let idx_pol_fc2_b = idx_pol_fc2_w + d_pol * 2;
        let sample_indices = [
            idx_pair_table,
            idx_pair_table_dyn,
            idx_film_b,
            idx_layer0_norm1,
            idx_layer0_norm2,
            idx_layer0_sg_w,
            idx_layer0_sg_b,
            idx_final_norm,
            idx_val_fc1_b,
            idx_val_fc2_w,
            idx_val_fc2_b,
            idx_act_b,
            idx_pol_o_b,
            idx_pol_fc1_b,
            idx_pol_fc2_w,
            idx_pol_fc2_b,
            idx_pol_fc2_b + 1,
        ];

        for (tag, fmt) in [("w8", CbinFormat::W8), ("w4", CbinFormat::W4Group32)] {
            let valid_path = tmp.join(format!("valid_{tag}.cbin"));
            save_cbin_v5_compressed(&valid_path, &cfg, fp.weights(), fmt)
                .expect("save valid v5");
            let valid_bytes = std::fs::read(&valid_path).expect("read valid bytes");

            // Valid checkpoint loads cleanly and matches direct CpuV4VnniNet on W8.
            let loaded_ok = load_cbin_v5_vnni(&valid_path, Some(cfg.schema_hash))
                .expect("valid v5 load");
            if fmt == CbinFormat::W8 {
                let direct = CpuV4VnniNet::from_weights(cfg, fp.weights()).expect("direct vnni");
                let mut sc_a = CpuV4VnniScratch::for_config(&cfg, 4, 2, 2);
                let mut sc_b = CpuV4VnniScratch::for_config(&cfg, 4, 2, 2);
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
            }

            let mut cur = std::io::Cursor::new(valid_bytes.as_slice());
            let hdr = read_cbin_v5_compressed_header_from(&mut cur).expect("hdr");
            let rem_off = cur.position() as usize;
            assert_eq!(idx_pol_fc2_b + 2, hdr.fp32_remainder_len as usize);

            let bad_path = tmp.join(format!("corrupt_{tag}.cbin"));
            for &f_idx in &sample_indices {
                for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut bytes = valid_bytes.clone();
                    let off = rem_off + f_idx * 4;
                    bytes[off..off + 4].copy_from_slice(&bad_val.to_le_bytes());
                    std::fs::write(&bad_path, &bytes).expect("write corrupt v5");
                    let err = load_cbin_v5_vnni(&bad_path, Some(cfg.schema_hash))
                        .expect_err("non-finite v5 FP32 remainder must fail");
                    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
                }
            }
        }

        // Non-finite weights in FP32 remainder must also be rejected upfront by save_cbin_v5_compressed.
        let mut bad_w = fp.weights().to_vec();
        bad_w[cfg.layout().pair_table.off] = f32::NAN;
        let bad_save = tmp.join("bad_save.cbin");
        let err = save_cbin_v5_compressed(&bad_save, &cfg, &bad_w, CbinFormat::W8)
            .expect_err("save_cbin_v5_compressed must reject non-finite remainder");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn wave45b_w8_max_in_dim_finite_sum_scaled_and_w4_preflight() {
        // 1. MAX_SAFE_W8_IN_DIM (133_144) enforcement on pack, read_w8, and read_w4_group32.
        let over_in = MAX_SAFE_W8_IN_DIM + 1;
        let err = PackedI8Matrix::try_from_f32(&[], over_in, 16)
            .expect_err("in_dim=133145 must fail before allocation");
        assert!(err.contains("MAX_SAFE_W8_IN_DIM"), "unexpected err: {err}");

        let mut empty_cur = std::io::Cursor::new(&[][..]);
        let r8_err = PackedI8Matrix::read_w8(&mut empty_cur, over_in, 16)
            .expect_err("read_w8 must reject in_dim=133145");
        assert_eq!(r8_err.kind(), io::ErrorKind::InvalidData);
        let r4_err = PackedI8Matrix::read_w4_group32(&mut empty_cur, over_in, 16)
            .expect_err("read_w4_group32 must reject in_dim=133145");
        assert_eq!(r4_err.kind(), io::ErrorKind::InvalidData);

        // 2. Finite 2e38 weights overflowing w_sum_scaled -> rejected cleanly on pack, refresh, and read_w8.
        let huge = vec![2e38f32; 8 * 16];
        assert!(
            PackedI8Matrix::try_from_f32(&huge, 8, 16).is_err(),
            "2e38 weights must fail w_sum_scaled finiteness"
        );
        let valid = vec![0.25f32; 8 * 16];
        let mut mat = PackedI8Matrix::from_f32(&valid, 8, 16);
        let orig_scales = mat.w_scale.as_slice().to_vec();
        let orig_sums = mat.w_sum_scaled.as_slice().to_vec();
        assert!(mat.try_update_from_f32(&huge).is_err());
        assert_eq!(mat.w_scale.as_slice(), orig_scales.as_slice());
        assert_eq!(mat.w_sum_scaled.as_slice(), orig_sums.as_slice());

        // Craft raw W8 payload with finite scale 2e36 and 8 weights of 127 -> col_sum*scale = 1016*2e36 -> +Inf.
        let mut raw_w8 = Vec::new();
        raw_w8.extend_from_slice(&(2e36f32).to_le_bytes());
        raw_w8.extend_from_slice(&[127u8; 8]);
        let mut cur_w8 = std::io::Cursor::new(raw_w8.as_slice());
        let w8_sum_err = PackedI8Matrix::read_w8(&mut cur_w8, 8, 1)
            .expect_err("read_w8 must reject non-finite w_sum_scaled");
        assert_eq!(w8_sum_err.kind(), io::ErrorKind::InvalidData);

        // Transactional CpuV4VnniNet::from_weights + update_weights_inplace with 2e38 weights.
        let cfg = V4Config::student_96x2();
        let fp = CpuV4Net::deterministic_init(cfg, 45_001).expect("init");
        let mut net = CpuV4VnniNet::from_weights(cfg, fp.weights()).expect("valid net");
        let gen_before = net.model_gen();
        let mut huge_weights = fp.weights().to_vec();
        let enc = cfg.layout().enc_proj;
        for v in &mut huge_weights[enc.w_off..enc.w_off + enc.d_in * enc.d_out] {
            *v = 2e38f32;
        }
        assert!(CpuV4VnniNet::from_weights(cfg, &huge_weights).is_err());
        assert!(net.update_weights_inplace(&huge_weights).is_err());
        assert_eq!(net.model_gen(), gen_before, "failed refresh must not bump model_gen");

        // 3. Direct W4 export rejects scale > 65504.0 (e.g. 65505.0 * 7.0) BEFORE truncating existing file!
        let tmp = std::env::temp_dir().join(format!("cortex_w45b_preflight_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let sentinel_path = tmp.join("existing.cbin");
        let sentinel = b"DO_NOT_TRUNCATE_SENTINEL";
        std::fs::write(&sentinel_path, sentinel).expect("write sentinel");

        let mut bad_w4 = fp.weights().to_vec();
        bad_w4[enc.w_off] = 65_505.0f32 * 7.0;
        let w4_err = save_cbin_v5_compressed(&sentinel_path, &cfg, &bad_w4, CbinFormat::W4Group32)
            .expect_err("W4 scale > 65504.0 must fail before File::create");
        assert_eq!(w4_err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(
            std::fs::read(&sentinel_path).expect("read sentinel"),
            sentinel,
            "failed W4 export must not truncate pre-existing file"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn wave47c_vnni_n1_multiblock_bit_exact_edge_shapes() {
        let mut rng = cortex_env::SplitMix64::new(0x47C0_0002);
        let mut backends = Vec::new();
        if has_avx2_u7() {
            backends.push(VnniBackend::Avx2);
        }
        if has_avx_vnni() {
            backends.push(VnniBackend::AvxVnni);
        }
        if has_avx512_vnni() {
            backends.push(VnniBackend::Avx512Vnni);
        }
        let ks = [4usize, 13, 32, 67, 192];
        let os = [1usize, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 80, 96, 112, 128, 192];

        for &k in &ks {
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let k_pad4 = k.div_ceil(4) * 4;
            let mut x_u7 = vec![0u8; k_pad4];
            let mut xs = [0.0f32; 1];
            let mut xm = [0.0f32; 1];
            quantize_activations_u7(VnniBackend::Scalar, 1, k, &x, &mut x_u7, &mut xs, &mut xm);

            for &o in &os {
                let w: Vec<f32> = (0..k * o).map(|_| rng.next_f32() * 0.5 - 0.25).collect();
                let b: Vec<f32> = (0..o).map(|_| rng.next_f32() * 0.4 - 0.2).collect();
                let res: Vec<f32> = (0..o).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
                let w_q = PackedI8Matrix::from_f32(&w, k, o);
                let ob_total = o.div_ceil(16);

                // Scalar references: direct, residual, raw_i32, and sub-range ob_start=1 (if ob_total >= 2)
                let mut ref_dir = vec![0.0f32; o];
                let mut ref_res = res.clone();
                let mut ref_i32 = vec![0i32; o];
                gemm_w8u7(VnniBackend::Scalar, 1, &w_q, &x_u7, &xs, &xm, Some(&b), &mut ref_dir);
                gemm_w8u7_add_residual(VnniBackend::Scalar, 1, &w_q, &x_u7, &xs, &xm, Some(&b), &mut ref_res);
                gemm_w8u7_i32(VnniBackend::Scalar, 1, &w_q, &x_u7, &mut ref_i32);

                for &be in &backends {
                    let mut out_dir = vec![0.0f32; o];
                    let mut out_res = res.clone();
                    let mut out_i32 = vec![0i32; o];
                    gemm_w8u7(be, 1, &w_q, &x_u7, &xs, &xm, Some(&b), &mut out_dir);
                    gemm_w8u7_add_residual(be, 1, &w_q, &x_u7, &xs, &xm, Some(&b), &mut out_res);
                    gemm_w8u7_i32(be, 1, &w_q, &x_u7, &mut out_i32);

                    for j in 0..o {
                        assert_eq!(out_dir[j].to_bits(), ref_dir[j].to_bits(), "dir {be:?} k={k} o={o} j={j}");
                        assert_eq!(out_res[j].to_bits(), ref_res[j].to_bits(), "res {be:?} k={k} o={o} j={j}");
                        assert_eq!(out_i32[j], ref_i32[j], "i32 {be:?} k={k} o={o} j={j}");
                    }

                    // Also test non-zero ob_start slice (exercises arbitrary shard start + 1x64/1x32/1x16)
                    if ob_total >= 2 {
                        let mut out_slice = res.clone();
                        gemm_w8u7_dispatch::<true>(
                            be,
                            1,
                            &w_q,
                            1,
                            ob_total,
                            o,
                            &x_u7,
                            &xs,
                            &xm,
                            Some(&b),
                            &mut out_slice,
                        );
                        for j in 0..16 {
                            assert_eq!(out_slice[j].to_bits(), res[j].to_bits(), "untouched prefix {be:?} o={o} j={j}");
                        }
                        for j in 16..o {
                            assert_eq!(out_slice[j].to_bits(), ref_res[j].to_bits(), "slice {be:?} o={o} j={j}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "Wave 47C Part 2 interleaved A/B benchmark: 1x16 vs 1x64/1x32/1x16 n==1 W8/u7 GEMV"]
    fn bench_wave47c_vnni_gemv1() {
        use std::hint::black_box;
        use std::time::Instant;

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn old_avx2_1x16(
            w_q: &PackedI8Matrix,
            x_u7: &[u8],
            xs0: f32,
            xm0: f32,
            bias: &[f32],
            out: &mut [f32],
        ) {
            use core::arch::x86_64::*;
            let k_groups = w_q.k_pad4 / 4;
            let block_bytes = k_groups * 64;
            let w_base = w_q.weights.as_slice().as_ptr();
            let ws_base = w_q.w_scale.as_slice().as_ptr();
            let wc_base = w_q.w_sum_scaled.as_slice().as_ptr();
            let b_base = bias.as_ptr();
            let xp = x_u7.as_ptr().cast::<i32>();
            let ones = _mm256_set1_epi16(1);
            let xs = _mm256_set1_ps(xs0);
            let xm = _mm256_set1_ps(xm0);
            let ob_end = w_q.o_pad16 / 16;
            unsafe {
                for ob in 0..ob_end {
                    let col = ob * 16;
                    let mut al = _mm256_setzero_si256();
                    let mut ah = _mm256_setzero_si256();
                    let mut wp = w_base.add(ob * block_bytes);
                    for kg in 0..k_groups {
                        let xv = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        let w_lo = _mm256_load_si256(wp.cast::<__m256i>());
                        let w_hi = _mm256_load_si256(wp.add(32).cast::<__m256i>());
                        al = _mm256_add_epi32(al, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w_lo), ones));
                        ah = _mm256_add_epi32(ah, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w_hi), ones));
                        wp = wp.add(64);
                    }
                    let op = out.as_mut_ptr().add(col);
                    avx2_u7::store_dequant_8::<false>(
                        al, xs, xm, _mm256_loadu_ps(ws_base.add(col)),
                        _mm256_loadu_ps(wc_base.add(col)), b_base.add(col), op, 8,
                    );
                    avx2_u7::store_dequant_8::<false>(
                        ah, xs, xm, _mm256_loadu_ps(ws_base.add(col + 8)),
                        _mm256_loadu_ps(wc_base.add(col + 8)), b_base.add(col + 8), op.add(8), 8,
                    );
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma,avxvnni")]
        unsafe fn old_avxvnni_1x16(
            w_q: &PackedI8Matrix,
            x_u7: &[u8],
            xs0: f32,
            xm0: f32,
            bias: &[f32],
            out: &mut [f32],
        ) {
            use core::arch::x86_64::*;
            let k_groups = w_q.k_pad4 / 4;
            let block_bytes = k_groups * 64;
            let w_base = w_q.weights.as_slice().as_ptr();
            let ws_base = w_q.w_scale.as_slice().as_ptr();
            let wc_base = w_q.w_sum_scaled.as_slice().as_ptr();
            let b_base = bias.as_ptr();
            let xp = x_u7.as_ptr().cast::<i32>();
            let xs = _mm256_set1_ps(xs0);
            let xm = _mm256_set1_ps(xm0);
            let ob_end = w_q.o_pad16 / 16;
            unsafe {
                for ob in 0..ob_end {
                    let col = ob * 16;
                    let mut al = _mm256_setzero_si256();
                    let mut ah = _mm256_setzero_si256();
                    let mut wp = w_base.add(ob * block_bytes);
                    for kg in 0..k_groups {
                        let xv = _mm256_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        let w_lo = _mm256_load_si256(wp.cast::<__m256i>());
                        let w_hi = _mm256_load_si256(wp.add(32).cast::<__m256i>());
                        al = _mm256_dpbusd_avx_epi32(al, xv, w_lo);
                        ah = _mm256_dpbusd_avx_epi32(ah, xv, w_hi);
                        wp = wp.add(64);
                    }
                    let op = out.as_mut_ptr().add(col);
                    avx2_u7::store_dequant_8::<false>(
                        al, xs, xm, _mm256_loadu_ps(ws_base.add(col)),
                        _mm256_loadu_ps(wc_base.add(col)), b_base.add(col), op, 8,
                    );
                    avx2_u7::store_dequant_8::<false>(
                        ah, xs, xm, _mm256_loadu_ps(ws_base.add(col + 8)),
                        _mm256_loadu_ps(wc_base.add(col + 8)), b_base.add(col + 8), op.add(8), 8,
                    );
                }
            }
        }

        let mut rng = cortex_env::SplitMix64::new(0x47C0_BE42);
        let shapes = [
            (192usize, 192usize, 20_000usize),
            (192, 512, 10_000),
            (384, 384, 8_000),
            (512, 512, 5_000),
        ];
        println!(
            "\n=== Wave 47C Part 2 Interleaved A/B W8/u7 GEMV (n=1, avx2={}, avxvnni={}, avx512vnni={}) ===",
            has_avx2_u7(),
            has_avx_vnni(),
            has_avx512_vnni()
        );
        println!(
            "{:<10} {:<10} {:>10} {:>10} {:>9}",
            "SHAPE", "BACKEND", "OLD16_us", "NEW64_us", "DELTA_%"
        );
        let rounds = 21usize;
        for &(k, m, iters) in &shapes {
            let x: Vec<f32> = (0..k).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let w: Vec<f32> = (0..k * m).map(|_| rng.next_f32() * 0.5 - 0.25).collect();
            let b: Vec<f32> = (0..m).map(|_| rng.next_f32() * 0.2 - 0.1).collect();
            let w_q = PackedI8Matrix::from_f32(&w, k, m);
            let k_pad4 = w_q.k_pad4;
            let mut x_u7 = vec![0u8; k_pad4];
            let mut xs = [0.0f32; 1];
            let mut xm = [0.0f32; 1];
            quantize_activations_u7(VnniBackend::Scalar, 1, k, &x, &mut x_u7, &mut xs, &mut xm);
            let mut out_old = vec![0.0f32; m];
            let mut out_new = vec![0.0f32; m];

            #[cfg(target_arch = "x86_64")]
            if has_avx2_u7() {
                unsafe { old_avx2_1x16(&w_q, &x_u7, xs[0], xm[0], &b, &mut out_old) };
                gemm_w8u7(VnniBackend::Avx2, 1, &w_q, &x_u7, &xs, &xm, Some(&b), &mut out_new);
                for j in 0..m {
                    assert_eq!(out_old[j].to_bits(), out_new[j].to_bits());
                }
                let mut o_us = Vec::with_capacity(rounds);
                let mut n_us = Vec::with_capacity(rounds);
                for r in 0..rounds {
                    let run_o = |o: &mut [f32]| -> f64 {
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            unsafe {
                                old_avx2_1x16(black_box(&w_q), black_box(&x_u7), xs[0], xm[0], black_box(&b), black_box(o));
                            }
                        }
                        black_box(o[0]);
                        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
                    };
                    let run_n = |o: &mut [f32]| -> f64 {
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            gemm_w8u7(VnniBackend::Avx2, 1, black_box(&w_q), black_box(&x_u7), black_box(&xs), black_box(&xm), Some(black_box(&b)), black_box(o));
                        }
                        black_box(o[0]);
                        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
                    };
                    if r % 2 == 0 {
                        o_us.push(run_o(&mut out_old));
                        n_us.push(run_n(&mut out_new));
                    } else {
                        n_us.push(run_n(&mut out_new));
                        o_us.push(run_o(&mut out_old));
                    }
                }
                o_us.sort_by(f64::total_cmp);
                n_us.sort_by(f64::total_cmp);
                let o50 = o_us[rounds / 2];
                let n50 = n_us[rounds / 2];
                println!(
                    "{:<10} {:<10} {:>10.3} {:>10.3} {:>+8.2}%",
                    format!("{k}x{m}"), "AVX2", o50, n50, (n50 - o50) / o50 * 100.0
                );
            }

            #[cfg(target_arch = "x86_64")]
            if has_avx_vnni() {
                unsafe { old_avxvnni_1x16(&w_q, &x_u7, xs[0], xm[0], &b, &mut out_old) };
                gemm_w8u7(VnniBackend::AvxVnni, 1, &w_q, &x_u7, &xs, &xm, Some(&b), &mut out_new);
                for j in 0..m {
                    assert_eq!(out_old[j].to_bits(), out_new[j].to_bits());
                }
                let mut o_us = Vec::with_capacity(rounds);
                let mut n_us = Vec::with_capacity(rounds);
                for r in 0..rounds {
                    let run_o = |o: &mut [f32]| -> f64 {
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            unsafe {
                                old_avxvnni_1x16(black_box(&w_q), black_box(&x_u7), xs[0], xm[0], black_box(&b), black_box(o));
                            }
                        }
                        black_box(o[0]);
                        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
                    };
                    let run_n = |o: &mut [f32]| -> f64 {
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            gemm_w8u7(VnniBackend::AvxVnni, 1, black_box(&w_q), black_box(&x_u7), black_box(&xs), black_box(&xm), Some(black_box(&b)), black_box(o));
                        }
                        black_box(o[0]);
                        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
                    };
                    if r % 2 == 0 {
                        o_us.push(run_o(&mut out_old));
                        n_us.push(run_n(&mut out_new));
                    } else {
                        n_us.push(run_n(&mut out_new));
                        o_us.push(run_o(&mut out_old));
                    }
                }
                o_us.sort_by(f64::total_cmp);
                n_us.sort_by(f64::total_cmp);
                let o50 = o_us[rounds / 2];
                let n50 = n_us[rounds / 2];
                println!(
                    "{:<10} {:<10} {:>10.3} {:>10.3} {:>+8.2}%",
                    format!("{k}x{m}"), "AVX-VNNI", o50, n50, (n50 - o50) / o50 * 100.0
                );
            }
        }
    }
}
