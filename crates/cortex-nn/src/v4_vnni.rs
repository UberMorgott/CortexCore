//! Optional AVX-512 VNNI W8A8 (`_mm512_dpbusd_epi32`) accelerator for `CpuV4Net`
//! with portable scalar fallback and zero-allocation hot forward path.
//!
//! Quantizes ONLY the four heavy transformer linear GEMMs (`qkv`, `o_proj`, `gate_up`, `down`):
//! - Weights: symmetric per-output-channel `i8` packed as `[O/16, K/4, 16, 4]` with
//!   precomputed zero-point correction `w_sum_scaled[o] = w_scale[o] * sum_k(W_q[k, o])`.
//! - Activations: dynamic per-token `u8` (`x_u8 = round((x - x_min) / x_scale)`).
//!
//! Encoder, Goal-FiLM, RMSNorm, Multi-Head Self-Attention (`Q@K^T`, PairBias, `@V`),
//! SwiGLU SiLU, and all Value / Policy / Sibling-Q heads remain in exact FP32.

use std::io;
use std::path::Path;

use crate::simd::{self, AlignedBuf, SimdTier};
use crate::v4_config::{RMS_NORM_EPS, V4Config, V4WeightLayout};
use crate::v4_cpu::{CpuV4Net, CpuV4Scratch, CpuV4Value};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// 64-byte aligned `i8` storage for `[O/16, K/4, 16, 4]` VNNI weight panels (zero unsafe alloc).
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
        unsafe { core::slice::from_raw_parts(self.blocks.as_ptr().cast::<i8>(), self.blocks.len() * 64) }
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

/// Active W8A8 execution backend detected at runtime (or forced for parity tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VnniBackend {
    Avx512Vnni,
    Scalar,
}

impl VnniBackend {
    pub const fn name(self) -> &'static str {
        match self {
            VnniBackend::Avx512Vnni => "AVX-512 VNNI W8A8",
            VnniBackend::Scalar => "Scalar W8A8",
        }
    }
}

/// Returns `true` if the current CPU supports `avx512f + avx512bw + avx512vl + avx512vnni`.
#[inline]
pub fn has_avx512_vnni() -> bool {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512vnni"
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
            target_feature = "avx512vnni"
        ))
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Detects the fastest safe W8A8 backend for the current CPU without `SIGILL`.
#[inline]
pub fn active_vnni_backend() -> VnniBackend {
    if has_avx512_vnni() {
        VnniBackend::Avx512Vnni
    } else {
        VnniBackend::Scalar
    }
}

/// Symmetric per-output-channel `i8` weight matrix packed as `[O/16, K/4, 16, 4]`.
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
    pub(crate) fn from_f32(src: &[f32], d_in: usize, d_out: usize) -> Self {
        let k_pad4 = d_in.div_ceil(4) * 4;
        let o_pad16 = d_out.div_ceil(16) * 16;
        let mut mat = Self {
            d_in,
            d_out,
            k_pad4,
            o_pad16,
            weights: AlignedI8Buf::zeros(o_pad16 * k_pad4),
            w_scale: AlignedBuf::zeros(o_pad16),
            w_sum_scaled: AlignedBuf::zeros(o_pad16),
        };
        mat.update_from_f32(src);
        mat
    }

    /// Re-quantizes and repacks `[d_in, d_out]` FP32 weights in-place with **0 heap allocations**.
    pub(crate) fn update_from_f32(&mut self, src: &[f32]) {
        debug_assert_eq!(src.len(), self.d_in * self.d_out);
        let d_in = self.d_in;
        let d_out = self.d_out;
        let k_groups = self.k_pad4 / 4;
        let o_blocks = self.o_pad16 / 16;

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
            sums_scaled[o] = (col_sum as f32) * scale;
        }
        debug_assert_eq!(o_blocks * k_groups * 64, self.o_pad16 * self.k_pad4);
    }
}

/// Quantizes `x_f32: [n, d_in]` per token into `x_u8: [n, k_pad4]` + `(x_scales[n], x_mins[n])`.
pub(crate) fn quantize_activations_u8(
    backend: VnniBackend,
    n: usize,
    d_in: usize,
    x_f32: &[f32],
    x_u8: &mut [u8],
    x_scales: &mut [f32],
    x_mins: &mut [f32],
) {
    let k_pad4 = d_in.div_ceil(4) * 4;
    debug_assert!(x_f32.len() >= n * d_in);
    debug_assert!(x_u8.len() >= n * k_pad4);
    debug_assert!(x_scales.len() >= n && x_mins.len() >= n);
    #[cfg(target_arch = "x86_64")]
    match backend {
        VnniBackend::Avx512Vnni => unsafe {
            avx512_vnni::quantize_activations_u8(n, d_in, k_pad4, x_f32, x_u8, x_scales, x_mins)
        },
        VnniBackend::Scalar => {
            scalar_vnni::quantize_activations_u8(n, d_in, k_pad4, x_f32, x_u8, x_scales, x_mins)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = backend;
        scalar_vnni::quantize_activations_u8(n, d_in, k_pad4, x_f32, x_u8, x_scales, x_mins);
    }
}

/// Executes W8A8 GEMM `out[n, d_out] = dequant(x_u8[n, k_pad4] @ w_q[O/16, K/4, 16, 4])`.
pub(crate) fn gemm_w8a8(
    backend: VnniBackend,
    n: usize,
    w_q: &PackedI8Matrix,
    x_u8: &[u8],
    x_scales: &[f32],
    x_mins: &[f32],
    out: &mut [f32],
) {
    debug_assert!(x_u8.len() >= n * w_q.k_pad4);
    debug_assert!(x_scales.len() >= n && x_mins.len() >= n);
    debug_assert!(out.len() >= n * w_q.d_out);
    #[cfg(target_arch = "x86_64")]
    match backend {
        VnniBackend::Avx512Vnni => unsafe {
            avx512_vnni::gemm_w8a8(n, w_q, x_u8, x_scales, x_mins, out)
        },
        VnniBackend::Scalar => scalar_vnni::gemm_w8a8(n, w_q, x_u8, x_scales, x_mins, out),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = backend;
        scalar_vnni::gemm_w8a8(n, w_q, x_u8, x_scales, x_mins, out);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512_vnni {
    use super::*;

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(crate) unsafe fn quantize_activations_u8(
        n: usize,
        d_in: usize,
        k_pad4: usize,
        x_f32: &[f32],
        x_u8: &mut [u8],
        x_scales: &mut [f32],
        x_mins: &mut [f32],
    ) {
        let zero = _mm512_setzero_ps();
        let v255 = _mm512_set1_ps(255.0);
        unsafe {
            for r in 0..n {
                let xp = x_f32.as_ptr().add(r * d_in);
                let dp = x_u8.as_mut_ptr().add(r * k_pad4);

                let (mut x_min, mut x_max) = if d_in >= 16 {
                    let mut vmin = _mm512_loadu_ps(xp);
                    let mut vmax = vmin;
                    let mut i = 16usize;
                    while i + 16 <= d_in {
                        let v = _mm512_loadu_ps(xp.add(i));
                        vmin = _mm512_min_ps(vmin, v);
                        vmax = _mm512_max_ps(vmax, v);
                        i += 16;
                    }
                    let mut mn = _mm512_reduce_min_ps(vmin);
                    let mut mx = _mm512_reduce_max_ps(vmax);
                    while i < d_in {
                        let v = *xp.add(i);
                        if v < mn {
                            mn = v;
                        }
                        if v > mx {
                            mx = v;
                        }
                        i += 1;
                    }
                    (mn, mx)
                } else if d_in > 0 {
                    let mut mn = *xp;
                    let mut mx = mn;
                    for i in 1..d_in {
                        let v = *xp.add(i);
                        if v < mn {
                            mn = v;
                        }
                        if v > mx {
                            mx = v;
                        }
                    }
                    (mn, mx)
                } else {
                    (0.0, 0.0)
                };

                if !x_min.is_finite() || !x_max.is_finite() {
                    x_min = 0.0;
                    x_max = 0.0;
                }
                let range = x_max - x_min;
                let (scale, inv_scale) = if range > 1e-12 {
                    (range / 255.0, 255.0 / range)
                } else {
                    (0.0, 0.0)
                };
                x_scales[r] = scale;
                x_mins[r] = x_min;

                let vmin = _mm512_set1_ps(x_min);
                let vinv = _mm512_set1_ps(inv_scale);
                let mut i = 0usize;
                while i + 16 <= d_in {
                    let v = _mm512_loadu_ps(xp.add(i));
                    let qf = _mm512_min_ps(
                        _mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(v, vmin), vinv), zero),
                        v255,
                    );
                    let qi = _mm512_cvtps_epi32(qf);
                    let qb = _mm512_cvtusepi32_epi8(qi);
                    _mm_storeu_si128(dp.add(i).cast::<__m128i>(), qb);
                    i += 16;
                }
                while i < d_in {
                    let q = ((*xp.add(i) - x_min) * inv_scale)
                        .round_ties_even()
                        .clamp(0.0, 255.0) as u8;
                    *dp.add(i) = q;
                    i += 1;
                }
                while i < k_pad4 {
                    *dp.add(i) = 0;
                    i += 1;
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn store_dequant_16(
        acc: __m512i,
        xs: __m512,
        xm: __m512,
        ws: __m512,
        wc: __m512,
        dst: *mut f32,
        valid: usize,
    ) {
        let f = _mm512_cvtepi32_ps(acc);
        let y = _mm512_fmadd_ps(f, _mm512_mul_ps(xs, ws), _mm512_mul_ps(xm, wc));
        unsafe {
            if valid >= 16 {
                _mm512_storeu_ps(dst, y);
            } else {
                let mut tmp = [0.0f32; 16];
                _mm512_storeu_ps(tmp.as_mut_ptr(), y);
                core::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, valid);
            }
        }
    }

    /// 4x64 register-blocked AVX-512 VNNI W8A8 GEMM (`16 ZMM accumulators`, `_mm512_dpbusd_epi32`).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(crate) unsafe fn gemm_w8a8(
        n: usize,
        w_q: &PackedI8Matrix,
        x_u8: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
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
        let x_base = x_u8.as_ptr();

        unsafe {
            let mut ob = 0usize;
            while ob + 4 <= o_blocks && (ob + 4) * 16 <= d_out {
                let col = ob * 16;
                let ws0 = _mm512_loadu_ps(ws_base.add(col));
                let ws1 = _mm512_loadu_ps(ws_base.add(col + 16));
                let ws2 = _mm512_loadu_ps(ws_base.add(col + 32));
                let ws3 = _mm512_loadu_ps(ws_base.add(col + 48));
                let wc0 = _mm512_loadu_ps(wc_base.add(col));
                let wc1 = _mm512_loadu_ps(wc_base.add(col + 16));
                let wc2 = _mm512_loadu_ps(wc_base.add(col + 32));
                let wc3 = _mm512_loadu_ps(wc_base.add(col + 48));

                let wb0 = w_base.add(ob * block_bytes);
                let wb1 = wb0.add(block_bytes);
                let wb2 = wb1.add(block_bytes);
                let wb3 = wb2.add(block_bytes);

                let mut row = 0usize;
                while row + 4 <= n {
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
                    ];
                    for (r, r0, r1, r2, r3) in rows_acc {
                        let xs = _mm512_set1_ps(x_scales[r]);
                        let xm = _mm512_set1_ps(x_mins[r]);
                        let op = out.as_mut_ptr().add(r * d_out + col);
                        store_dequant_16(r0, xs, xm, ws0, wc0, op, 16);
                        store_dequant_16(r1, xs, xm, ws1, wc1, op.add(16), 16);
                        store_dequant_16(r2, xs, xm, ws2, wc2, op.add(32), 16);
                        store_dequant_16(r3, xs, xm, ws3, wc3, op.add(48), 16);
                    }
                    row += 4;
                }

                while row < n {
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
                    let xs = _mm512_set1_ps(x_scales[row]);
                    let xm = _mm512_set1_ps(x_mins[row]);
                    let op = out.as_mut_ptr().add(row * d_out + col);
                    store_dequant_16(a0, xs, xm, ws0, wc0, op, 16);
                    store_dequant_16(a1, xs, xm, ws1, wc1, op.add(16), 16);
                    store_dequant_16(a2, xs, xm, ws2, wc2, op.add(32), 16);
                    store_dequant_16(a3, xs, xm, ws3, wc3, op.add(48), 16);
                    row += 1;
                }
                ob += 4;
            }

            while ob < o_blocks {
                let col = ob * 16;
                let valid = (d_out - col).min(16);
                let ws0 = _mm512_loadu_ps(ws_base.add(col));
                let wc0 = _mm512_loadu_ps(wc_base.add(col));
                let wb0 = w_base.add(ob * block_bytes);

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
                    for (r, acc) in [(row, a0), (row + 1, a1), (row + 2, a2), (row + 3, a3)] {
                        let xs = _mm512_set1_ps(x_scales[r]);
                        let xm = _mm512_set1_ps(x_mins[r]);
                        let op = out.as_mut_ptr().add(r * d_out + col);
                        store_dequant_16(acc, xs, xm, ws0, wc0, op, valid);
                    }
                    row += 4;
                }
                while row < n {
                    let mut a0 = _mm512_setzero_si512();
                    let xp = x_base.add(row * k_pad4).cast::<i32>();
                    let mut wp = wb0;
                    for kg in 0..k_groups {
                        let xv = _mm512_set1_epi32(core::ptr::read_unaligned(xp.add(kg)));
                        a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_load_si512(wp.cast::<__m512i>()));
                        wp = wp.add(64);
                    }
                    let xs = _mm512_set1_ps(x_scales[row]);
                    let xm = _mm512_set1_ps(x_mins[row]);
                    let op = out.as_mut_ptr().add(row * d_out + col);
                    store_dequant_16(a0, xs, xm, ws0, wc0, op, valid);
                    row += 1;
                }
                ob += 1;
            }
        }
    }
}

mod scalar_vnni {
    use super::*;

    pub(crate) fn quantize_activations_u8(
        n: usize,
        d_in: usize,
        k_pad4: usize,
        x_f32: &[f32],
        x_u8: &mut [u8],
        x_scales: &mut [f32],
        x_mins: &mut [f32],
    ) {
        for r in 0..n {
            let row = &x_f32[r * d_in..(r + 1) * d_in];
            let dst = &mut x_u8[r * k_pad4..(r + 1) * k_pad4];
            let (mut x_min, mut x_max) = if let Some(&first) = row.first() {
                (first, first)
            } else {
                (0.0, 0.0)
            };
            for &v in row.iter().skip(1) {
                if v < x_min {
                    x_min = v;
                }
                if v > x_max {
                    x_max = v;
                }
            }
            if !x_min.is_finite() || !x_max.is_finite() {
                x_min = 0.0;
                x_max = 0.0;
            }
            let range = x_max - x_min;
            let (scale, inv_scale) = if range > 1e-12 {
                (range / 255.0, 255.0 / range)
            } else {
                (0.0, 0.0)
            };
            x_scales[r] = scale;
            x_mins[r] = x_min;
            for (d, &v) in dst[..d_in].iter_mut().zip(row.iter()) {
                *d = ((v - x_min) * inv_scale)
                    .round_ties_even()
                    .clamp(0.0, 255.0) as u8;
            }
            dst[d_in..k_pad4].fill(0);
        }
    }

    pub(crate) fn gemm_w8a8(
        n: usize,
        w_q: &PackedI8Matrix,
        x_u8: &[u8],
        x_scales: &[f32],
        x_mins: &[f32],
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
                let xr = &x_u8[r * k_pad4..(r + 1) * k_pad4];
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
                let xs = x_scales[r];
                let xm = x_mins[r];
                let orow = &mut out[r * d_out + col..r * d_out + col + valid];
                for lane in 0..valid {
                    let o = col + lane;
                    orow[lane] = (acc[lane] as f32).mul_add(xs * ws[o], xm * wc[o]);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct QuantizedLayerV4 {
    qkv: PackedI8Matrix,
    o_proj: PackedI8Matrix,
    gate_up: PackedI8Matrix,
    down: PackedI8Matrix,
}

/// Zero-allocation scratch buffers for `CpuV4VnniNet` (embeds `CpuV4Scratch` + `u8` activation buf).
#[derive(Debug, Clone)]
pub struct CpuV4VnniScratch {
    pub v4: CpuV4Scratch,
    max_k_pad4: usize,
    act_u8: Vec<u8>,
    act_scales: Vec<f32>,
    act_mins: Vec<f32>,
}

impl CpuV4VnniScratch {
    /// Pre-allocates all FP32 + quantized `u8` scratch buffers so repeated forward passes
    /// with `n_entities <= max_entities` and `n_actions <= max_actions` perform **0 heap allocs**.
    pub fn for_config(
        cfg: &V4Config,
        max_entities: usize,
        max_actions: usize,
        trunk_cache_slots: usize,
    ) -> Self {
        let max_e = max_entities.max(1);
        let max_k_pad4 = cfg.d_model.max(cfg.d_ff).div_ceil(4) * 4;
        Self {
            v4: CpuV4Scratch::for_config(cfg, max_e, max_actions, trunk_cache_slots),
            max_k_pad4,
            act_u8: vec![0u8; max_e * max_k_pad4],
            act_scales: vec![0.0f32; max_e],
            act_mins: vec![0.0f32; max_e],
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
    fn ensure_vnni_capacity(&mut self, n_entities: usize, k_pad4: usize) {
        let needed_u8 = n_entities * k_pad4.max(self.max_k_pad4);
        if self.act_u8.len() < needed_u8 {
            self.act_u8.resize(needed_u8, 0);
        }
        if self.act_scales.len() < n_entities {
            self.act_scales.resize(n_entities, 0.0);
            self.act_mins.resize(n_entities, 0.0);
        }
    }
}

/// Optional W8A8 AVX-512 VNNI accelerator wrapping `CpuV4Net`.
///
/// Heavy transformer linear GEMMs (`qkv`, `o_proj`, `gate_up`, `down`) run in symmetric-weight /
/// dynamic-per-token-activation W8A8 (`_mm512_dpbusd_epi32` or scalar fallback), while the
/// encoder, Goal-FiLM, RMSNorm, Attention (`Q@K^T`, PairBias, `@V`), SwiGLU SiLU, Value head,
/// and Policy/Q head execute in exact FP32.
#[derive(Debug, Clone)]
pub struct CpuV4VnniNet {
    base: CpuV4Net,
    q_layers: Vec<QuantizedLayerV4>,
    backend: VnniBackend,
}

impl CpuV4VnniNet {
    /// Quantizes the heavy transformer GEMMs of an existing FP32 `CpuV4Net`.
    pub fn from_cpu_v4(base: CpuV4Net) -> Self {
        let cfg = *base.config();
        let layout = V4WeightLayout::compute(cfg);
        let flat = base.weights();
        let q_layers = layout
            .layers
            .iter()
            .map(|l| QuantizedLayerV4 {
                qkv: PackedI8Matrix::from_f32(
                    &flat[l.qkv.w_off..l.qkv.w_off + l.qkv.d_in * l.qkv.d_out],
                    l.qkv.d_in,
                    l.qkv.d_out,
                ),
                o_proj: PackedI8Matrix::from_f32(
                    &flat[l.o_proj.w_off..l.o_proj.w_off + l.o_proj.d_in * l.o_proj.d_out],
                    l.o_proj.d_in,
                    l.o_proj.d_out,
                ),
                gate_up: PackedI8Matrix::from_f32(
                    &flat[l.gate_up.w_off..l.gate_up.w_off + l.gate_up.d_in * l.gate_up.d_out],
                    l.gate_up.d_in,
                    l.gate_up.d_out,
                ),
                down: PackedI8Matrix::from_f32(
                    &flat[l.down.w_off..l.down.w_off + l.down.d_in * l.down.d_out],
                    l.down.d_in,
                    l.down.d_out,
                ),
            })
            .collect();
        Self {
            base,
            q_layers,
            backend: active_vnni_backend(),
        }
    }

    pub fn from_weights(config: V4Config, weights: Vec<f32>) -> Result<Self, String> {
        Ok(Self::from_cpu_v4(CpuV4Net::from_weights(config, weights)?))
    }

    pub fn load_cbin_v4(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        Ok(Self::from_cpu_v4(CpuV4Net::load_cbin_v4(
            path,
            expected_schema_hash,
        )?))
    }

    /// Updates both FP32 weights and quantized W8 panels in-place with **0 heap allocations**.
    pub fn update_weights_inplace(&mut self, weights: &[f32]) -> Result<(), String> {
        self.base.update_weights_inplace(weights)?;
        let layout = self.base.config().layout();
        for (dst, l) in self.q_layers.iter_mut().zip(layout.layers.iter()) {
            dst.qkv
                .update_from_f32(&weights[l.qkv.w_off..l.qkv.w_off + l.qkv.d_in * l.qkv.d_out]);
            dst.o_proj.update_from_f32(
                &weights[l.o_proj.w_off..l.o_proj.w_off + l.o_proj.d_in * l.o_proj.d_out],
            );
            dst.gate_up.update_from_f32(
                &weights[l.gate_up.w_off..l.gate_up.w_off + l.gate_up.d_in * l.gate_up.d_out],
            );
            dst.down
                .update_from_f32(&weights[l.down.w_off..l.down.w_off + l.down.d_in * l.down.d_out]);
        }
        Ok(())
    }

    #[inline]
    pub const fn config(&self) -> &V4Config {
        self.base.config()
    }

    #[inline]
    pub const fn backend(&self) -> VnniBackend {
        self.backend
    }

    #[inline]
    pub fn with_backend(mut self, backend: VnniBackend) -> Self {
        self.backend = backend;
        self
    }

    #[inline]
    pub fn with_fp32_tier(mut self, tier: SimdTier) -> Self {
        self.base = self.base.with_tier(tier);
        self
    }

    #[inline]
    pub fn fp32_net(&self) -> &CpuV4Net {
        &self.base
    }

    #[inline]
    fn net_ptr(&self) -> usize {
        self as *const Self as usize
    }

    /// Evaluates the hybrid W8A8/FP32 trunk into the ring-buffered `TrunkCache`.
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
        let ptr = self.net_ptr();
        for (idx, slot) in scratch.v4.slots.iter().enumerate() {
            if slot.valid
                && slot.keyed
                && slot.net_ptr == ptr
                && slot.state_hash == state_hash
                && slot.goal_hash == goal_hash
            {
                scratch.v4.active_slot = idx;
                return true;
            }
        }
        let slot_idx = scratch.v4.next_evict;
        scratch.v4.next_evict = (slot_idx + 1) % scratch.v4.slots.len();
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

    /// Evaluates the hybrid W8A8/FP32 trunk directly into slot 0 without hash caching.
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
        let cfg = self.base.config();
        let n = entity_mask.len();
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();
        let lut_entries = cfg.pair_lut_entries();
        let tier = self.base.tier();
        let backend = self.backend;
        let packed = &self.base.packed;
        let baked_lut = self.base.baked_pair_lut();

        debug_assert!(n >= 1, "at least GlobalSummary token 0 is required");
        debug_assert_eq!(entities_flat.len(), n * cfg.entity_dim);
        debug_assert_eq!(pair_codes.len(), n * n);

        scratch.ensure_vnni_capacity(n, d.max(d_ff).div_ceil(4) * 4);
        let v4 = &mut scratch.v4;
        v4.ensure_trunk_capacity(n);
        v4.slots[slot_idx].ensure_entities(n, d, cfg.d_pol);
        let act_u8 = &mut scratch.act_u8;
        let act_scales = &mut scratch.act_scales;
        let act_mins = &mut scratch.act_mins;

        // Exact FP32 Goal-FiLM
        let has_film = if let Some(ref film_lin) = packed.film_proj {
            debug_assert_eq!(goal.len(), cfg.goal_dim);
            let film_dim = cfg.film_out_dim();
            if v4.film.len() < film_dim {
                v4.film.resize(film_dim, 0.0);
            }
            simd::gemm_packed64(
                tier,
                1,
                cfg.goal_dim,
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

        let zero_b = packed.zero_bias.as_slice();
        let h_buf = &mut v4.slots[slot_idx].h[..n * d];

        // 1. Exact FP32 input encoder: H = entities @ enc_w
        simd::gemm_packed64(
            tier,
            n,
            cfg.entity_dim,
            d,
            entities_flat,
            packed.enc_w.as_slice(),
            zero_b,
            h_buf,
        );

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let qkv_stride = 3 * d;
        let lut1_total = cfg.baked_pair_lut_single_len();

        // 2. Transformer layers: W8A8 for QKV/O/GateUp/Down; exact FP32 for RMSNorm/Smolgen/Attn/SwiGLU
        for (l_idx, (layer, qlayer)) in packed.layers.iter().zip(self.q_layers.iter()).enumerate() {
            let film_base = l_idx * 4 * d;

            // Optional Variable-N Smolgen in exact FP32 from pre-layer global token h_0.
            let has_smolgen = if let Some(ref sg) = layer.smolgen {
                let h0 = &h_buf[..d];
                let wt = sg.w_t.as_slice();
                let sb = sg.b.as_slice();
                for head in 0..n_heads {
                    let alpha =
                        simd::dot_f32(tier, h0, &wt[head * d..(head + 1) * d]) + sb[head];
                    let beta = simd::dot_f32(
                        tier,
                        h0,
                        &wt[(n_heads + head) * d..(n_heads + head + 1) * d],
                    ) + sb[n_heads + head];
                    v4.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    v4.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            // 2a. Exact FP32 Pre-RMSNorm (+ optional Goal-FiLM)
            let n1_g = layer.norm1.as_slice();
            if has_film {
                let fg = &v4.film[film_base..film_base + d];
                let fb = &v4.film[film_base + d..film_base + 2 * d];
                for i in 0..n {
                    simd::rms_norm_film_into(
                        tier,
                        &h_buf[i * d..(i + 1) * d],
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        &mut v4.normed[i * d..(i + 1) * d],
                    );
                }
            } else {
                for i in 0..n {
                    simd::rms_norm_into(
                        tier,
                        &h_buf[i * d..(i + 1) * d],
                        n1_g,
                        RMS_NORM_EPS,
                        &mut v4.normed[i * d..(i + 1) * d],
                    );
                }
            }

            // W8A8 QKV projection: [N, d] -> [N, 3*d]
            quantize_activations_u8(
                backend,
                n,
                d,
                &v4.normed[..n * d],
                act_u8,
                act_scales,
                act_mins,
            );
            gemm_w8a8(
                backend,
                n,
                &qlayer.qkv,
                act_u8,
                act_scales,
                act_mins,
                &mut v4.qkv[..n * qkv_stride],
            );

            // Exact FP32 Multi-Head Self-Attention + baked 2D PairBias
            let qkv = &v4.qkv[..n * qkv_stride];
            let scores = &mut v4.scores[..n];
            let attn_ctx = &mut v4.attn_ctx[..n * d];

            for head in 0..n_heads {
                let h_off = head * head_dim;
                let lut_off = (l_idx * n_heads + head) * lut_entries;
                let lut_lh = &baked_lut[lut_off..lut_off + lut_entries];
                let (lut2_lh, g1, g2) = if has_smolgen {
                    (
                        &baked_lut[lut1_total + lut_off..lut1_total + lut_off + lut_entries],
                        v4.smolgen_g1[head],
                        v4.smolgen_g2[head],
                    )
                } else {
                    (lut_lh, 1.0, 0.0)
                };

                for i in 0..n {
                    let qi = &qkv[i * qkv_stride + h_off..i * qkv_stride + h_off + head_dim];
                    let pair_row = &pair_codes[i * n..(i + 1) * n];

                    let mut max_s = f32::NEG_INFINITY;
                    if has_smolgen {
                        for j in 0..n {
                            let k_off = j * qkv_stride + d + h_off;
                            let kj = &qkv[k_off..k_off + head_dim];
                            let code = (pair_row[j] as usize).min(lut_entries - 1);
                            let bias = g1 * lut_lh[code] + g2 * lut2_lh[code];
                            let s = simd::dot_f32(tier, qi, kj) * scale
                                + bias
                                + (1.0 - entity_mask[j]) * (-1e9f32);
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
                            let s = simd::dot_f32(tier, qi, kj) * scale
                                + lut_lh[code]
                                + (1.0 - entity_mask[j]) * (-1e9f32);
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
                    let inv_sum = 1.0 / sum_exp.max(1e-20);

                    let ctx_ih = &mut attn_ctx[i * d + h_off..i * d + h_off + head_dim];
                    ctx_ih.fill(0.0);
                    for (j, &w_raw) in scores.iter().enumerate() {
                        let w = w_raw * inv_sum;
                        let v_off = j * qkv_stride + 2 * d + h_off;
                        let vj = &qkv[v_off..v_off + head_dim];
                        simd::axpy_f32(tier, w, vj, ctx_ih);
                    }
                }
            }

            // W8A8 Output projection + FP32 residual
            quantize_activations_u8(backend, n, d, attn_ctx, act_u8, act_scales, act_mins);
            gemm_w8a8(
                backend,
                n,
                &qlayer.o_proj,
                act_u8,
                act_scales,
                act_mins,
                &mut v4.attn_out[..n * d],
            );
            simd::add_inplace(tier, h_buf, &v4.attn_out[..n * d]);

            // 2b. Exact FP32 Pre-RMSNorm (+ optional Goal-FiLM) for FFN
            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &v4.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &v4.film[film_base + 3 * d..film_base + 4 * d];
                for i in 0..n {
                    simd::rms_norm_film_into(
                        tier,
                        &h_buf[i * d..(i + 1) * d],
                        n2_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        &mut v4.normed[i * d..(i + 1) * d],
                    );
                }
            } else {
                for i in 0..n {
                    simd::rms_norm_into(
                        tier,
                        &h_buf[i * d..(i + 1) * d],
                        n2_g,
                        RMS_NORM_EPS,
                        &mut v4.normed[i * d..(i + 1) * d],
                    );
                }
            }

            // W8A8 Gate+Up -> exact FP32 SwiGLU SiLU -> W8A8 Down + FP32 residual
            quantize_activations_u8(
                backend,
                n,
                d,
                &v4.normed[..n * d],
                act_u8,
                act_scales,
                act_mins,
            );
            gemm_w8a8(
                backend,
                n,
                &qlayer.gate_up,
                act_u8,
                act_scales,
                act_mins,
                &mut v4.gate_up[..n * 2 * d_ff],
            );
            for i in 0..n {
                simd::swiglu_into(
                    tier,
                    &v4.gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                    &mut v4.swiglu[i * d_ff..(i + 1) * d_ff],
                );
            }
            quantize_activations_u8(
                backend,
                n,
                d_ff,
                &v4.swiglu[..n * d_ff],
                act_u8,
                act_scales,
                act_mins,
            );
            gemm_w8a8(
                backend,
                n,
                &qlayer.down,
                act_u8,
                act_scales,
                act_mins,
                &mut v4.ffn_out[..n * d],
            );
            simd::add_inplace(tier, h_buf, &v4.ffn_out[..n * d]);
        }

        // 3. Exact FP32 Final RMSNorm -> H
        let fn_g = packed.final_norm.as_slice();
        for i in 0..n {
            simd::rms_norm_into(
                tier,
                &h_buf[i * d..(i + 1) * d],
                fn_g,
                RMS_NORM_EPS,
                &mut v4.normed[i * d..(i + 1) * d],
            );
        }
        h_buf.copy_from_slice(&v4.normed[..n * d]);

        let slot = &mut v4.slots[slot_idx];
        slot.entity_mask[..n].copy_from_slice(entity_mask);
        slot.n_entities = n;
        slot.valid = true;
        slot.keyed = keyed;
        slot.net_ptr = self.net_ptr();
        slot.state_hash = state_hash;
        slot.goal_hash = goal_hash;
        slot.kv_valid = false;
        v4.active_slot = slot_idx;
    }

    /// Exact FP32 Value + Multi-Task head from GlobalSummary token `H[0]`.
    #[inline]
    pub fn forward_value(&self, scratch: &mut CpuV4VnniScratch) -> CpuV4Value {
        self.base.forward_value(&mut scratch.v4)
    }

    /// Exact FP32 Action Cross-Attention + Sibling Q-Head into caller-provided slices.
    #[inline]
    pub fn forward_policy_q_into(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &mut CpuV4VnniScratch,
        out_policy: &mut [f32],
        out_q: &mut [f32],
    ) {
        self.base.forward_policy_q_into(
            actions_flat,
            actor_indices,
            target_indices,
            &mut scratch.v4,
            out_policy,
            out_q,
        );
    }

    /// Exact FP32 Action Cross-Attention + Sibling Q-Head storing outputs inside `scratch`.
    #[inline]
    pub fn forward_policy_q<'a>(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &'a mut CpuV4VnniScratch,
    ) -> (&'a [f32], &'a [f32]) {
        self.base
            .forward_policy_q(actions_flat, actor_indices, target_indices, &mut scratch.v4)
    }
}
