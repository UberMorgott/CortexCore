//! Universal compact 2D spatial stencil network (`DW3x3 -> optional FiLM -> SiLU -> PW1x1`)
//! supporting both `DirectResidual` and exact finite-volume `ConservativeFlux` (`div(F) = 0`)
//! integrators, plus schema-versioned `.cbin` (`CSP2` v1) binary checkpoints.
//!
//! Always compiled under `default = []` with **zero Burn/CubeCL dependencies**, minimal `unsafe`
//! limited strictly to runtime `#[target_feature]` AVX-512/AVX2 SIMD kernels for `all_finite`,
//! `dw3x3_interior_row_c16`, and `apply_flux_row_c16` (all strip streaming, halo indexing, and
//! boundary logic is 100% safe Rust), **0 steady-state heap allocations**, contiguous NHWC
//! `[B, H, W, C]` runtime layout, and optional `PointwiseW8` (`W8/u7`) / `PointwiseW4`
//! (`W4Group32/u7`) quantization reusing [`QuantLinearW8`] and [`QuantLinearW4`].

use std::fs::File;
use std::io::{self, BufWriter, Cursor, Read, Write};
use std::path::Path;

use cortex_env::{SplitMix64, fnv1a_schema_hash};
use serde::{Deserialize, Serialize};

use crate::dense_net::{
    PackedFp32Linear, assert_vnni_backend_supported, read_finite_f32_vec, write_f32_slice,
};
use crate::dense_quant::{QuantLinearScratch, QuantLinearW4, QuantLinearW8};
use crate::simd::{self, SimdTier, active_tier};
use crate::v4_vnni::{VnniBackend, active_vnni_backend};

pub const CBIN_SPATIAL2D_MAGIC: [u8; 4] = *b"CSP2";
pub const CBIN_SPATIAL2D_VERSION: u32 = 1;
pub const CBIN_SPATIAL2D_LAYOUT_NHWC: u8 = 0;
pub const CBIN_SPATIAL2D_HEADER_BYTES: usize = 48;

/// Contiguous image rows processed per PW1x1 / conservative-flux streaming strip.
/// Bounds double-buffered rolling flux (`2 * STRIP_ROWS * W * 4 * C`, zero halo copies)
/// and `QuantLinearScratch` (`STRIP_ROWS * W`) to L2 cache while preserving bit-exact outputs.
const STRIP_ROWS: usize = 4;

const _: () = assert!(STRIP_ROWS >= 2);

#[inline]
const fn flux_buf_rows(h: usize) -> usize {
    let max_rows = 2 * STRIP_ROWS;
    if h < max_rows { h } else { max_rows }
}

/// Boundary condition for the 3×3 depthwise spatial stencil.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum Spatial2dBoundary {
    /// Out-of-bounds neighbors evaluate to `0.0`.
    #[default]
    ZeroPad = 0,
    /// Out-of-bounds neighbor coordinates clamp to `[0, H-1]` / `[0, W-1]`.
    ClampEdge = 1,
}

impl Spatial2dBoundary {
    #[inline]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::ZeroPad),
            1 => Ok(Self::ClampEdge),
            _ => Err(format!("unsupported spatial2d boundary code {v}")),
        }
    }
}

/// Weight storage / compute precision for pointwise 1×1 layers.
///
/// Depthwise 3×3 weights/biases, FiLM projections, and pointwise biases always stay FP32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum Spatial2dQuantMode {
    #[default]
    Fp32 = 0,
    PointwiseW8 = 1,
    PointwiseW4 = 2,
}

impl Spatial2dQuantMode {
    #[inline]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Fp32),
            1 => Ok(Self::PointwiseW8),
            2 => Ok(Self::PointwiseW4),
            _ => Err(format!("unsupported spatial2d quant_mode code {v}")),
        }
    }
}

/// State update law for a 2D spatial stencil network step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum Spatial2dStepMode {
    /// Standard per-block residual update: `x <- x + PW1x1(SiLU(FiLM(DW3x3(x))))`.
    #[default]
    DirectResidual = 0,
    /// Finite-volume conservative shared-face flux update (`div(F) = 0` interior conservation).
    ///
    /// Blocks `0..blocks-1` refine features with standard `C -> C` residual updates, and the
    /// final block's pointwise 1×1 layer predicts `4 * C` directional face-flux potentials
    /// `(fx_p, fx_m, fy_p, fy_m)` (Lax-Friedrichs / Godunov flux-splitting, zero checkerboard
    /// null-space). Shared interior faces combine adjacent cells:
    /// - `F_x(y, x+1/2) = 0.5 * (fx_p(y, x) - fx_m(y, x+1))`
    /// - `F_y(y+1/2, x) = 0.5 * (fy_p(y, x) - fy_m(y+1, x))`
    ///
    /// With zero normal flux at outer domain walls, updating the input state `x_0` via
    /// opposite-sign divergence keeps total per-channel mass `sum_{y,x} x[b, y, x, c]`
    /// algebraically invariant on every step.
    ConservativeFlux = 1,
}

impl Spatial2dStepMode {
    #[inline]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::DirectResidual),
            1 => Ok(Self::ConservativeFlux),
            _ => Err(format!("unsupported spatial2d step_mode code {v}")),
        }
    }
}

/// Configuration for a resolution-agnostic 2D stencil network (`C -> C`, stride 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Spatial2dConfig {
    pub channels: usize,
    pub blocks: usize,
    pub cond_dim: usize,
    pub boundary: Spatial2dBoundary,
    #[serde(default)]
    pub step_mode: Spatial2dStepMode,
    pub schema_hash: u64,
}

impl Spatial2dConfig {
    /// Deterministic 64-bit FNV-1a schema hash binding a domain tag and this structural contract.
    #[inline]
    pub const fn compute_schema_hash(&self, tag: &str) -> u64 {
        let h = fnv1a_schema_hash(tag, self.channels, self.blocks, self.cond_dim);
        let h = (h ^ (self.boundary.to_u8() as u64)).wrapping_mul(0x0000_0100_0000_01B3);
        match self.step_mode {
            Spatial2dStepMode::DirectResidual => h,
            Spatial2dStepMode::ConservativeFlux => {
                (h ^ (self.step_mode.to_u8() as u64)).wrapping_mul(0x0000_0100_0000_01B3)
            }
        }
    }

    /// Pointwise 1×1 output dimension for `blk_idx` (`4 * C` on the final block in
    /// [`Spatial2dStepMode::ConservativeFlux`], otherwise `C`).
    #[inline]
    pub(crate) fn block_pw_out_dim(&self, blk_idx: usize) -> Result<usize, String> {
        if self.step_mode == Spatial2dStepMode::ConservativeFlux && blk_idx + 1 == self.blocks {
            self.channels.checked_mul(4).ok_or_else(|| {
                "ConservativeFlux PW1x1 output dimension (4 * channels) overflow".to_string()
            })
        } else {
            Ok(self.channels)
        }
    }

    /// Validates dimensions and overflow safety across all supported quantization codecs.
    pub fn validate(&self) -> Result<(), String> {
        if self.channels == 0 {
            return Err("channels must be > 0".into());
        }
        if self.blocks == 0 {
            return Err("blocks must be > 0".into());
        }
        for (name, v) in [
            ("channels", self.channels),
            ("blocks", self.blocks),
            ("cond_dim", self.cond_dim),
        ] {
            if v > u32::MAX as usize {
                return Err(format!("{name} ({v}) exceeds u32::MAX"));
            }
        }
        let _ = self.block_pw_out_dim(self.blocks - 1)?;
        let _ = self.checked_param_count()?;
        for q in [
            Spatial2dQuantMode::Fp32,
            Spatial2dQuantMode::PointwiseW8,
            Spatial2dQuantMode::PointwiseW4,
        ] {
            let _ = self.expected_payload_len(q)?;
        }
        Ok(())
    }

    /// Output dimension of the global FiLM projection (`blocks * 2 * channels`), or `0` if unconditioned.
    #[inline]
    pub(crate) fn checked_film_out_dim(&self) -> Result<usize, String> {
        if self.cond_dim == 0 {
            return Ok(0);
        }
        self.blocks
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.channels))
            .ok_or_else(|| "FiLM output dimension overflow".to_string())
    }

    /// Total canonical FP32 parameter count with overflow checking.
    ///
    /// Canonical flat layout:
    /// 1. Optional global FiLM linear (`cond_dim > 0`): `weight[cond_dim, blocks*2*C]`, `bias[blocks*2*C]`
    /// 2. For each block `blk_idx in 0..blocks` (with `out_c = 4*C` on the last block in
    ///    `ConservativeFlux`, else `C`):
    ///    - `dw_w[9, C]` (cross-correlation offsets `(-1,-1)..(+1,+1)`, row-major `[ky*3+kx, c]`)
    ///    - `dw_b[C]`
    ///    - `pw_w[C, out_c]` (row-major `[in_c, out_c]`)
    ///    - `pw_b[out_c]`
    pub fn checked_param_count(&self) -> Result<usize, String> {
        let c = self.channels;
        let total = if self.cond_dim > 0 {
            let film_out = self.checked_film_out_dim()?;
            self.cond_dim
                .checked_mul(film_out)
                .and_then(|w| w.checked_add(film_out))
                .ok_or_else(|| "FiLM parameter count overflow".to_string())?
        } else {
            0
        };
        if self.blocks == 0 {
            return Ok(total);
        }
        let dw_params = 10usize
            .checked_mul(c)
            .ok_or_else(|| "DW3x3 parameter count overflow".to_string())?;
        let block_params = |out_c: usize| -> Result<usize, String> {
            let pw_params = c
                .checked_mul(out_c)
                .and_then(|w| w.checked_add(out_c))
                .ok_or_else(|| "PW1x1 parameter count overflow".to_string())?;
            dw_params
                .checked_add(pw_params)
                .ok_or_else(|| "block parameter count overflow".to_string())
        };
        let ordinary_blk = block_params(c)?;
        let final_out_c = self.block_pw_out_dim(self.blocks - 1)?;
        let final_blk = block_params(final_out_c)?;
        let ordinary_total = ordinary_blk
            .checked_mul(self.blocks - 1)
            .ok_or_else(|| "total parameter count overflow".to_string())?;
        total
            .checked_add(ordinary_total)
            .and_then(|v| v.checked_add(final_blk))
            .ok_or_else(|| "total parameter count overflow".to_string())
    }

    /// Total canonical FP32 parameter count. Panics if configuration overflows `usize`.
    pub fn param_count(&self) -> usize {
        self.checked_param_count()
            .expect("valid non-overflowing Spatial2dConfig")
    }

    /// Exact byte length of the serialized `.cbin` (`CSP2` v1) payload for `quant_mode` in O(1).
    pub fn expected_payload_len(&self, quant_mode: Spatial2dQuantMode) -> Result<u64, String> {
        let c = self.channels as u64;
        let total = if self.cond_dim > 0 {
            let film_out = self.checked_film_out_dim()? as u64;
            (self.cond_dim as u64)
                .checked_mul(film_out)
                .and_then(|w| w.checked_add(film_out))
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| "FiLM payload byte length overflow".to_string())?
        } else {
            0
        };
        if self.blocks == 0 {
            return Ok(total);
        }
        let dw_bytes = c
            .checked_mul(10)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "DW3x3 payload byte length overflow".to_string())?;
        let block_bytes = |out_c: u64| -> Result<u64, String> {
            let pw_w_bytes = match quant_mode {
                Spatial2dQuantMode::Fp32 => c
                    .checked_mul(out_c)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| "PW1x1 FP32 payload byte length overflow".to_string())?,
                Spatial2dQuantMode::PointwiseW8 => {
                    let scales = out_c.checked_mul(4);
                    let weights = c.checked_mul(out_c);
                    scales
                        .zip(weights)
                        .and_then(|(s, w)| s.checked_add(w))
                        .ok_or_else(|| "PW1x1 W8 payload byte length overflow".to_string())?
                }
                Spatial2dQuantMode::PointwiseW4 => {
                    let n_groups = c.div_ceil(32);
                    let packed_col = c.div_ceil(2);
                    let scales = out_c.checked_mul(n_groups).and_then(|v| v.checked_mul(2));
                    let nibs = out_c.checked_mul(packed_col);
                    scales
                        .zip(nibs)
                        .and_then(|(s, n)| s.checked_add(n))
                        .ok_or_else(|| "PW1x1 W4 payload byte length overflow".to_string())?
                }
            };
            let pw_b_bytes = out_c
                .checked_mul(4)
                .ok_or_else(|| "PW1x1 bias payload byte length overflow".to_string())?;
            dw_bytes
                .checked_add(pw_w_bytes)
                .and_then(|v| v.checked_add(pw_b_bytes))
                .ok_or_else(|| "block payload byte length overflow".to_string())
        };
        let ordinary_blk = block_bytes(c)?;
        let final_out_c = self.block_pw_out_dim(self.blocks - 1)? as u64;
        let final_blk = block_bytes(final_out_c)?;
        let ordinary_total = ordinary_blk
            .checked_mul((self.blocks - 1) as u64)
            .ok_or_else(|| "total payload byte length overflow".to_string())?;
        total
            .checked_add(ordinary_total)
            .and_then(|v| v.checked_add(final_blk))
            .ok_or_else(|| "total payload byte length overflow".to_string())
    }
}

/// Parsed `.cbin` (`CSP2` v1) 2D spatial stencil checkpoint header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Spatial2dCbinHeader {
    pub version: u32,
    pub quant_mode: Spatial2dQuantMode,
    pub layout: u8,
    pub flags: u32,
    pub config: Spatial2dConfig,
    pub payload_len: u64,
}

/// Parses and validates a 48-byte `.cbin` (`CSP2` v1) header from a byte slice.
pub fn parse_spatial2d_cbin_header(bytes: &[u8]) -> Result<Spatial2dCbinHeader, String> {
    if bytes.len() < CBIN_SPATIAL2D_HEADER_BYTES {
        return Err(format!(
            "spatial2d .cbin too short for header: {} < {CBIN_SPATIAL2D_HEADER_BYTES}",
            bytes.len()
        ));
    }
    if bytes[0..4] != CBIN_SPATIAL2D_MAGIC {
        return Err(format!("invalid spatial2d .cbin magic: {:?}", &bytes[0..4]));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != CBIN_SPATIAL2D_VERSION {
        return Err(format!(
            "unsupported spatial2d .cbin version {version} (expected {CBIN_SPATIAL2D_VERSION})"
        ));
    }
    let boundary = Spatial2dBoundary::from_u8(bytes[8])?;
    let quant_mode = Spatial2dQuantMode::from_u8(bytes[9])?;
    let layout = bytes[10];
    if layout != CBIN_SPATIAL2D_LAYOUT_NHWC {
        return Err(format!(
            "unsupported spatial2d .cbin layout code {layout} (expected {CBIN_SPATIAL2D_LAYOUT_NHWC} NHWC)"
        ));
    }
    let step_mode = Spatial2dStepMode::from_u8(bytes[11])?;
    let flags = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if flags != 0 {
        return Err(format!(
            "unsupported non-zero spatial2d .cbin flags: 0x{flags:08x}"
        ));
    }
    let channels = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
    let blocks = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
    let cond_dim = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]) as usize;
    let reserved_u32 = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
    if reserved_u32 != 0 {
        return Err(format!(
            "unsupported non-zero spatial2d .cbin reserved_u32: 0x{reserved_u32:08x}"
        ));
    }
    let schema_hash = u64::from_le_bytes([
        bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38], bytes[39],
    ]);
    let payload_len = u64::from_le_bytes([
        bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46], bytes[47],
    ]);

    let config = Spatial2dConfig {
        channels,
        blocks,
        cond_dim,
        boundary,
        step_mode,
        schema_hash,
    };
    config.validate()?;
    let expected = config.expected_payload_len(quant_mode)?;
    if payload_len != expected {
        return Err(format!(
            "spatial2d .cbin header payload_len mismatch: header={payload_len}, expected={expected}"
        ));
    }

    Ok(Spatial2dCbinHeader {
        version,
        quant_mode,
        layout,
        flags,
        config,
        payload_len,
    })
}

/// Reads and validates only the 48-byte header of a `.cbin` (`CSP2` v1) file.
pub fn read_spatial2d_cbin_header(path: impl AsRef<Path>) -> Result<Spatial2dCbinHeader, String> {
    let mut f = File::open(path).map_err(|e| format!("failed to open spatial2d .cbin: {e}"))?;
    let mut buf = [0u8; CBIN_SPATIAL2D_HEADER_BYTES];
    f.read_exact(&mut buf)
        .map_err(|e| format!("failed to read spatial2d .cbin header: {e}"))?;
    parse_spatial2d_cbin_header(&buf)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Branchless auto-vectorizable IEEE-754 finiteness check (exponent bits != `0xFF`).
#[inline(always)]
fn all_finite_inner(xs: &[f32]) -> bool {
    const EXP_MASK: u32 = 0x7F80_0000;
    let mut bad = [0u32; 16];
    let (chunks, rem) = xs.as_chunks::<16>();
    for c in chunks {
        for i in 0..16 {
            bad[i] |= u32::from((c[i].to_bits() & EXP_MASK) == EXP_MASK);
        }
    }
    let mut any_bad = 0u32;
    for v in bad {
        any_bad |= v;
    }
    for &v in rem {
        any_bad |= u32::from((v.to_bits() & EXP_MASK) == EXP_MASK);
    }
    any_bad == 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn all_finite_avx512(xs: &[f32]) -> bool {
    use core::arch::x86_64::*;
    let exp_mask = _mm512_set1_epi32(0x7F80_0000u32 as i32);
    let mut bad_mask: __mmask16 = 0;
    let (chunks, rem) = xs.as_chunks::<16>();
    for c in chunks {
        // SAFETY: `c` is a 16-f32 (64-byte) readable slice; unaligned load needs no alignment.
        let v = unsafe { _mm512_loadu_si512(c.as_ptr().cast()) };
        bad_mask |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(v, exp_mask), exp_mask);
    }
    if bad_mask != 0 {
        return false;
    }
    rem.iter()
        .all(|v| (v.to_bits() & 0x7F80_0000) != 0x7F80_0000)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn all_finite_avx2(xs: &[f32]) -> bool {
    use core::arch::x86_64::*;
    let exp_mask = _mm256_set1_epi32(0x7F80_0000u32 as i32);
    let mut bad = _mm256_setzero_si256();
    let (chunks, rem) = xs.as_chunks::<8>();
    for c in chunks {
        // SAFETY: `c` is an 8-f32 (32-byte) readable slice; unaligned load needs no alignment.
        let v = unsafe { _mm256_loadu_si256(c.as_ptr().cast()) };
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(v, exp_mask), exp_mask));
    }
    if _mm256_movemask_epi8(bad) != 0 {
        return false;
    }
    rem.iter()
        .all(|v| (v.to_bits() & 0x7F80_0000) != 0x7F80_0000)
}

#[inline]
fn all_finite(tier: SimdTier, xs: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    match tier {
        // SAFETY: `tier` is validated by `active_tier()` or `SimdTier::assert_supported()`.
        SimdTier::Avx512 => unsafe { all_finite_avx512(xs) },
        // SAFETY: `tier` is validated by `active_tier()` or `SimdTier::assert_supported()`.
        SimdTier::Avx2 => unsafe { all_finite_avx2(xs) },
        SimdTier::Scalar => all_finite_inner(xs),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        all_finite_inner(xs)
    }
}

#[derive(Debug, Clone)]
enum PointwiseLinear {
    Fp32(PackedFp32Linear),
    W8(QuantLinearW8),
    W4(QuantLinearW4),
}

impl PointwiseLinear {
    fn from_row_major(
        quant: Spatial2dQuantMode,
        w: &[f32],
        b: &[f32],
        in_c: usize,
        out_c: usize,
    ) -> Result<Self, String> {
        match quant {
            Spatial2dQuantMode::Fp32 => {
                Ok(Self::Fp32(PackedFp32Linear::from_row_major(w, b, in_c, out_c)))
            }
            Spatial2dQuantMode::PointwiseW8 => {
                let lin = QuantLinearW8::try_from_f32_row_major(w, Some(b), in_c, out_c)
                    .map_err(str::to_string)?;
                if !lin.has_all_finite_scales() {
                    return Err("non-finite W8 scale produced during PW1x1 quantization".into());
                }
                Ok(Self::W8(lin))
            }
            Spatial2dQuantMode::PointwiseW4 => {
                let lin = QuantLinearW4::try_from_f32_row_major(w, Some(b), in_c, out_c)
                    .map_err(str::to_string)?;
                if !lin.has_all_finite_scales() {
                    return Err("non-finite W4 scale produced during PW1x1 quantization".into());
                }
                Ok(Self::W4(lin))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward_add_residual(
        &self,
        tier: SimdTier,
        backend: VnniBackend,
        z: &[f32],
        pixels: usize,
        q_sc: &mut QuantLinearScratch,
        tmp: &mut [f32],
        out: &mut [f32],
    ) {
        match self {
            Self::Fp32(l) => {
                l.forward(tier, z, pixels, tmp);
                simd::add_inplace(tier, out, tmp);
            }
            Self::W8(l) => {
                if backend == l.backend() {
                    l.forward_add_residual(z, pixels, q_sc, out);
                } else {
                    l.forward_add_residual_with_backend(z, pixels, q_sc, out, backend);
                }
            }
            Self::W4(l) => {
                if backend == l.backend() {
                    l.forward_add_residual(z, pixels, q_sc, out);
                } else {
                    l.forward_add_residual_with_backend(z, pixels, q_sc, out, backend);
                }
            }
        }
    }

    #[inline]
    fn forward_into(
        &self,
        tier: SimdTier,
        backend: VnniBackend,
        z: &[f32],
        pixels: usize,
        q_sc: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        match self {
            Self::Fp32(l) => l.forward(tier, z, pixels, out),
            Self::W8(l) => {
                if backend == l.backend() {
                    l.forward(z, pixels, q_sc, out);
                } else {
                    l.forward_with_backend(z, pixels, q_sc, out, backend);
                }
            }
            Self::W4(l) => {
                if backend == l.backend() {
                    l.forward(z, pixels, q_sc, out);
                } else {
                    l.forward_with_backend(z, pixels, q_sc, out, backend);
                }
            }
        }
    }

    #[inline]
    fn ram_bytes(&self) -> usize {
        match self {
            Self::Fp32(l) => l.ram_bytes(),
            Self::W8(l) => l.ram_bytes(),
            Self::W4(l) => l.ram_bytes(),
        }
    }

    fn unpack_fp32_into(&self, dst: &mut Vec<f32>) -> Result<(), String> {
        match self {
            Self::Fp32(l) => {
                l.unpack_into(dst);
                Ok(())
            }
            Self::W8(_) | Self::W4(_) => {
                Err("to_fp32_weights is only supported for Spatial2dQuantMode::Fp32 models".into())
            }
        }
    }

    fn write_cbin<W: Write>(&self, w: &mut W) -> io::Result<()> {
        match self {
            Self::Fp32(l) => l.write_cbin(w),
            Self::W8(l) => {
                l.write_w8_weights(w)?;
                write_f32_slice(w, l.bias().expect("spatial2d PW1x1 linear has bias"))
            }
            Self::W4(l) => {
                l.write_w4_group32_weights(w)?;
                write_f32_slice(w, l.bias().expect("spatial2d PW1x1 linear has bias"))
            }
        }
    }

    fn read_cbin<R: Read>(
        r: &mut R,
        quant: Spatial2dQuantMode,
        in_c: usize,
        out_c: usize,
    ) -> Result<Self, String> {
        match quant {
            Spatial2dQuantMode::Fp32 => Ok(Self::Fp32(PackedFp32Linear::read_cbin(r, in_c, out_c)?)),
            Spatial2dQuantMode::PointwiseW8 => {
                let lin = QuantLinearW8::read_w8(r, in_c, out_c, None)
                    .map_err(|e| format!("failed to read PW1x1 W8 weights: {e}"))?;
                let bias = read_finite_f32_vec(r, out_c)?.into_boxed_slice();
                Ok(Self::W8(lin.with_bias(bias)))
            }
            Spatial2dQuantMode::PointwiseW4 => {
                let lin = QuantLinearW4::read_w4_group32(r, in_c, out_c, None)
                    .map_err(|e| format!("failed to read PW1x1 W4 weights: {e}"))?;
                let bias = read_finite_f32_vec(r, out_c)?.into_boxed_slice();
                Ok(Self::W4(lin.with_bias(bias)))
            }
        }
    }
}

#[derive(Debug, Clone)]
struct Spatial2dBlock {
    /// `[9, C]` row-major FP32 depthwise 3×3 weights for offsets `(-1,-1)..(+1,+1)`.
    dw_w: Box<[f32]>,
    /// `[C]` FP32 depthwise bias.
    dw_b: Box<[f32]>,
    /// `[C, C]` + `[C]` pointwise 1×1 projection (FP32 or `W8/u7`).
    pw: PointwiseLinear,
}

impl Spatial2dBlock {
    #[inline]
    fn ram_bytes(&self) -> usize {
        (self.dw_w.len() + self.dw_b.len()) * core::mem::size_of::<f32>() + self.pw.ram_bytes()
    }
}

// ---------------------------------------------------------------------------
// Direct NHWC Depthwise 3x3 Cross-Correlation + Fused Optional FiLM
// ---------------------------------------------------------------------------

#[inline(always)]
fn apply_film_slice(dst: &mut [f32], gamma: &[f32], beta: &[f32]) {
    let c = dst.len();
    let dst = &mut dst[..c];
    let gamma = &gamma[..c];
    let beta = &beta[..c];
    let (d16, d_rem) = dst.as_chunks_mut::<16>();
    let (g16, g_rem) = gamma.as_chunks::<16>();
    let (b16, b_rem) = beta.as_chunks::<16>();
    for ((dv, gv), bv) in d16.iter_mut().zip(g16.iter()).zip(b16.iter()) {
        for i in 0..16 {
            dv[i] = (1.0 + gv[i]) * dv[i] + bv[i];
        }
    }
    for ((dv, &gv), &bv) in d_rem.iter_mut().zip(g_rem.iter()).zip(b_rem.iter()) {
        *dv = (1.0 + gv) * (*dv) + bv;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dw3x3_border_pixel(
    top: Option<&[f32]>,
    mid: &[f32],
    bot: Option<&[f32]>,
    w: usize,
    c: usize,
    x: usize,
    boundary: Spatial2dBoundary,
    dw_w: &[f32],
    dw_b: &[f32],
    film: Option<(&[f32], &[f32])>,
    dst: &mut [f32],
) {
    let dst = &mut dst[..c];
    dst.copy_from_slice(&dw_b[..c]);
    let rows: [Option<&[f32]>; 3] = match boundary {
        Spatial2dBoundary::ZeroPad => [top, Some(mid), bot],
        Spatial2dBoundary::ClampEdge => [
            Some(top.unwrap_or(mid)),
            Some(mid),
            Some(bot.unwrap_or(mid)),
        ],
    };
    let xi = x as isize;
    let wi = w as isize;

    for (ky, row_opt) in rows.into_iter().enumerate() {
        let Some(src_row) = row_opt else {
            continue;
        };
        for kx in 0..3usize {
            let nx = xi + kx as isize - 1;
            let sx = match boundary {
                Spatial2dBoundary::ZeroPad => {
                    if nx < 0 || nx >= wi {
                        continue;
                    }
                    nx as usize
                }
                Spatial2dBoundary::ClampEdge => nx.clamp(0, wi - 1) as usize,
            };
            let src = &src_row[sx * c..(sx + 1) * c];
            let k_off = (ky * 3 + kx) * c;
            let wk = &dw_w[k_off..k_off + c];
            let (d8, d_rem) = dst.as_chunks_mut::<8>();
            let (s8, s_rem) = src.as_chunks::<8>();
            let (w8, w_rem) = wk.as_chunks::<8>();
            for ((dv, sv), wv) in d8.iter_mut().zip(s8.iter()).zip(w8.iter()) {
                for i in 0..8 {
                    dv[i] += sv[i] * wv[i];
                }
            }
            for ((dv, &sv), &wv) in d_rem.iter_mut().zip(s_rem.iter()).zip(w_rem.iter()) {
                *dv += sv * wv;
            }
        }
    }

    if let Some((gamma, beta)) = film {
        apply_film_slice(dst, gamma, beta);
    }
}

/// Branch-free interior row `(1..w-1)` specialized for `C % 16 == 0` with hoisted weights and
/// 3-pixel horizontal register reuse (3 loads/pixel instead of 9, 0 bounds checks).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dw3x3_interior_row_c16<const HAS_FILM: bool>(
    top_row: &[f32],
    mid_row: &[f32],
    bot_row: &[f32],
    out_row: &mut [f32],
    w: usize,
    n16: usize,
    dw_w: &[f32],
    dw_b: &[f32],
    gamma: &[f32],
    beta: &[f32],
) {
    let c = n16 * 16;
    let row_chunks = w * n16;
    let top_c = &top_row.as_chunks::<16>().0[..row_chunks];
    let mid_c = &mid_row.as_chunks::<16>().0[..row_chunks];
    let bot_c = &bot_row.as_chunks::<16>().0[..row_chunks];
    let out_c = &mut out_row.as_chunks_mut::<16>().0[..row_chunks];

    let w0_c = &dw_w[0..c].as_chunks::<16>().0[..n16];
    let w1_c = &dw_w[c..2 * c].as_chunks::<16>().0[..n16];
    let w2_c = &dw_w[2 * c..3 * c].as_chunks::<16>().0[..n16];
    let w3_c = &dw_w[3 * c..4 * c].as_chunks::<16>().0[..n16];
    let w4_c = &dw_w[4 * c..5 * c].as_chunks::<16>().0[..n16];
    let w5_c = &dw_w[5 * c..6 * c].as_chunks::<16>().0[..n16];
    let w6_c = &dw_w[6 * c..7 * c].as_chunks::<16>().0[..n16];
    let w7_c = &dw_w[7 * c..8 * c].as_chunks::<16>().0[..n16];
    let w8_c = &dw_w[8 * c..9 * c].as_chunks::<16>().0[..n16];
    let bias_c = &dw_b[..c].as_chunks::<16>().0[..n16];

    let gamma_c = if HAS_FILM {
        &gamma[..c].as_chunks::<16>().0[..n16]
    } else {
        &[][..]
    };
    let beta_c = if HAS_FILM {
        &beta[..c].as_chunks::<16>().0[..n16]
    } else {
        &[][..]
    };

    let out_end = (w - 1) * n16;
    for g in 0..n16 {
        let w0 = w0_c[g];
        let w1 = w1_c[g];
        let w2 = w2_c[g];
        let w3 = w3_c[g];
        let w4 = w4_c[g];
        let w5 = w5_c[g];
        let w6 = w6_c[g];
        let w7 = w7_c[g];
        let w8 = w8_c[g];
        let bv = bias_c[g];
        let (sv, fb) = if HAS_FILM {
            let mut s = [0.0f32; 16];
            let gg = gamma_c[g];
            for i in 0..16 {
                s[i] = 1.0 + gg[i];
            }
            (s, beta_c[g])
        } else {
            ([1.0f32; 16], [0.0f32; 16])
        };

        let mut t0 = top_c[g];
        let mut t1 = top_c[n16 + g];
        let mut m0 = mid_c[g];
        let mut m1 = mid_c[n16 + g];
        let mut b0 = bot_c[g];
        let mut b1 = bot_c[n16 + g];

        let top_iter = top_c[2 * n16 + g..].iter().step_by(n16);
        let mid_iter = mid_c[2 * n16 + g..].iter().step_by(n16);
        let bot_iter = bot_c[2 * n16 + g..].iter().step_by(n16);
        let out_iter = out_c[n16 + g..out_end].iter_mut().step_by(n16);

        for (((t2, m2), b2), dst) in top_iter.zip(mid_iter).zip(bot_iter).zip(out_iter) {
            let mut acc = bv;
            for i in 0..16 {
                acc[i] = acc[i]
                    + t0[i] * w0[i]
                    + t1[i] * w1[i]
                    + t2[i] * w2[i]
                    + m0[i] * w3[i]
                    + m1[i] * w4[i]
                    + m2[i] * w5[i]
                    + b0[i] * w6[i]
                    + b1[i] * w7[i]
                    + b2[i] * w8[i];
            }
            if HAS_FILM {
                for i in 0..16 {
                    acc[i] = sv[i] * acc[i] + fb[i];
                }
            }
            *dst = acc;
            t0 = t1;
            t1 = *t2;
            m0 = m1;
            m1 = *m2;
            b0 = b1;
            b1 = *b2;
        }
    }
}

/// Branch-free interior row `(1..w-1)` for arbitrary channel count `C` (handles odd/small `C` tails).
#[allow(clippy::too_many_arguments)]
#[inline]
fn dw3x3_interior_row_generic<const HAS_FILM: bool>(
    top_row: &[f32],
    mid_row: &[f32],
    bot_row: &[f32],
    out_row: &mut [f32],
    w: usize,
    c: usize,
    dw_w: &[f32],
    dw_b: &[f32],
    gamma: &[f32],
    beta: &[f32],
) {
    let w0 = &dw_w[0..c];
    let w1 = &dw_w[c..2 * c];
    let w2 = &dw_w[2 * c..3 * c];
    let w3 = &dw_w[3 * c..4 * c];
    let w4 = &dw_w[4 * c..5 * c];
    let w5 = &dw_w[5 * c..6 * c];
    let w6 = &dw_w[6 * c..7 * c];
    let w7 = &dw_w[7 * c..8 * c];
    let w8 = &dw_w[8 * c..9 * c];
    let bias = &dw_b[..c];

    for x in 1..(w - 1) {
        let p0 = (x - 1) * c;
        let p1 = x * c;
        let p2 = (x + 1) * c;
        let t0 = &top_row[p0..p1];
        let t1 = &top_row[p1..p2];
        let t2 = &top_row[p2..p2 + c];
        let m0 = &mid_row[p0..p1];
        let m1 = &mid_row[p1..p2];
        let m2 = &mid_row[p2..p2 + c];
        let b0 = &bot_row[p0..p1];
        let b1 = &bot_row[p1..p2];
        let b2 = &bot_row[p2..p2 + c];
        let dst = &mut out_row[p1..p2];

        for ch in 0..c {
            let mut v = bias[ch]
                + t0[ch] * w0[ch]
                + t1[ch] * w1[ch]
                + t2[ch] * w2[ch]
                + m0[ch] * w3[ch]
                + m1[ch] * w4[ch]
                + m2[ch] * w5[ch]
                + b0[ch] * w6[ch]
                + b1[ch] * w7[ch]
                + b2[ch] * w8[ch];
            if HAS_FILM {
                v = (1.0 + gamma[ch]) * v + beta[ch];
            }
            dst[ch] = v;
        }
    }
}

/// Exact 0-ULP AVX-512 interior row `(1..w-1)` for `C % 16 == 0` using `vmulps`+`vaddps`
/// (no FMA contraction) with all 9 weights and 6 sliding-window vectors pinned in ZMM registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn dw3x3_interior_row_c16_avx512<const HAS_FILM: bool>(
    top_row: &[f32],
    mid_row: &[f32],
    bot_row: &[f32],
    out_row: &mut [f32],
    w: usize,
    n16: usize,
    dw_w: &[f32],
    dw_b: &[f32],
    gamma: &[f32],
    beta: &[f32],
) {
    use core::arch::x86_64::*;
    let c = n16 * 16;
    let row_len = w * c;
    assert!(
        w >= 3
            && top_row.len() >= row_len
            && mid_row.len() >= row_len
            && bot_row.len() >= row_len
            && out_row.len() >= row_len
            && dw_w.len() >= 9 * c
            && dw_b.len() >= c
    );
    if HAS_FILM {
        assert!(gamma.len() >= c && beta.len() >= c);
    }

    let tp = top_row.as_ptr();
    let mp = mid_row.as_ptr();
    let btmp = bot_row.as_ptr();
    let op = out_row.as_mut_ptr();
    let wp = dw_w.as_ptr();
    let bp = dw_b.as_ptr();
    let gp = gamma.as_ptr();
    let btp = beta.as_ptr();
    let one = _mm512_set1_ps(1.0);
    let zero = _mm512_setzero_ps();

    // SAFETY: All slice bounds are proven by the upfront assertions above; every offset is in
    // `[0, row_len - 16]` for rows and `[0, 9*c - 16]` / `[0, c - 16]` for weights/FiLM.
    unsafe {
        for g in 0..n16 {
            let off = g * 16;
            let w0 = _mm512_loadu_ps(wp.add(off));
            let w1 = _mm512_loadu_ps(wp.add(c + off));
            let w2 = _mm512_loadu_ps(wp.add(2 * c + off));
            let w3 = _mm512_loadu_ps(wp.add(3 * c + off));
            let w4 = _mm512_loadu_ps(wp.add(4 * c + off));
            let w5 = _mm512_loadu_ps(wp.add(5 * c + off));
            let w6 = _mm512_loadu_ps(wp.add(6 * c + off));
            let w7 = _mm512_loadu_ps(wp.add(7 * c + off));
            let w8 = _mm512_loadu_ps(wp.add(8 * c + off));
            let bv = _mm512_loadu_ps(bp.add(off));
            let (sv, fb) = if HAS_FILM {
                (
                    _mm512_add_ps(one, _mm512_loadu_ps(gp.add(off))),
                    _mm512_loadu_ps(btp.add(off)),
                )
            } else {
                (one, zero)
            };

            let mut t0 = _mm512_loadu_ps(tp.add(off));
            let mut t1 = _mm512_loadu_ps(tp.add(c + off));
            let mut m0 = _mm512_loadu_ps(mp.add(off));
            let mut m1 = _mm512_loadu_ps(mp.add(c + off));
            let mut b0 = _mm512_loadu_ps(btmp.add(off));
            let mut b1 = _mm512_loadu_ps(btmp.add(c + off));

            let mut cur_off = c + off;
            let mut nxt_off = 2 * c + off;
            for _ in 1..(w - 1) {
                let t2 = _mm512_loadu_ps(tp.add(nxt_off));
                let m2 = _mm512_loadu_ps(mp.add(nxt_off));
                let b2 = _mm512_loadu_ps(btmp.add(nxt_off));

                let mut acc = _mm512_add_ps(bv, _mm512_mul_ps(t0, w0));
                acc = _mm512_add_ps(acc, _mm512_mul_ps(t1, w1));
                acc = _mm512_add_ps(acc, _mm512_mul_ps(t2, w2));
                acc = _mm512_add_ps(acc, _mm512_mul_ps(m0, w3));
                acc = _mm512_add_ps(acc, _mm512_mul_ps(m1, w4));
                acc = _mm512_add_ps(acc, _mm512_mul_ps(m2, w5));
                acc = _mm512_add_ps(acc, _mm512_mul_ps(b0, w6));
                acc = _mm512_add_ps(acc, _mm512_mul_ps(b1, w7));
                acc = _mm512_add_ps(acc, _mm512_mul_ps(b2, w8));
                if HAS_FILM {
                    acc = _mm512_add_ps(_mm512_mul_ps(sv, acc), fb);
                }
                _mm512_storeu_ps(op.add(cur_off), acc);

                t0 = t1;
                t1 = t2;
                m0 = m1;
                m1 = m2;
                b0 = b1;
                b1 = b2;
                cur_off += c;
                nxt_off += c;
            }
        }
    }
}

/// Exact 0-ULP AVX2 interior row `(1..w-1)` for `C % 16 == 0` using 8-lane `vmulps`+`vaddps`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn dw3x3_interior_row_c16_avx2<const HAS_FILM: bool>(
    top_row: &[f32],
    mid_row: &[f32],
    bot_row: &[f32],
    out_row: &mut [f32],
    w: usize,
    n16: usize,
    dw_w: &[f32],
    dw_b: &[f32],
    gamma: &[f32],
    beta: &[f32],
) {
    use core::arch::x86_64::*;
    let c = n16 * 16;
    let n8 = n16 * 2;
    let row_len = w * c;
    assert!(
        w >= 3
            && top_row.len() >= row_len
            && mid_row.len() >= row_len
            && bot_row.len() >= row_len
            && out_row.len() >= row_len
            && dw_w.len() >= 9 * c
            && dw_b.len() >= c
    );
    if HAS_FILM {
        assert!(gamma.len() >= c && beta.len() >= c);
    }

    let tp = top_row.as_ptr();
    let mp = mid_row.as_ptr();
    let btmp = bot_row.as_ptr();
    let op = out_row.as_mut_ptr();
    let wp = dw_w.as_ptr();
    let bp = dw_b.as_ptr();
    let gp = gamma.as_ptr();
    let btp = beta.as_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();

    // SAFETY: All slice bounds are proven by the upfront assertions above.
    unsafe {
        for g in 0..n8 {
            let off = g * 8;
            let w0 = _mm256_loadu_ps(wp.add(off));
            let w1 = _mm256_loadu_ps(wp.add(c + off));
            let w2 = _mm256_loadu_ps(wp.add(2 * c + off));
            let w3 = _mm256_loadu_ps(wp.add(3 * c + off));
            let w4 = _mm256_loadu_ps(wp.add(4 * c + off));
            let w5 = _mm256_loadu_ps(wp.add(5 * c + off));
            let w6 = _mm256_loadu_ps(wp.add(6 * c + off));
            let w7 = _mm256_loadu_ps(wp.add(7 * c + off));
            let w8 = _mm256_loadu_ps(wp.add(8 * c + off));
            let bv = _mm256_loadu_ps(bp.add(off));
            let (sv, fb) = if HAS_FILM {
                (
                    _mm256_add_ps(one, _mm256_loadu_ps(gp.add(off))),
                    _mm256_loadu_ps(btp.add(off)),
                )
            } else {
                (one, zero)
            };

            let mut t0 = _mm256_loadu_ps(tp.add(off));
            let mut t1 = _mm256_loadu_ps(tp.add(c + off));
            let mut m0 = _mm256_loadu_ps(mp.add(off));
            let mut m1 = _mm256_loadu_ps(mp.add(c + off));
            let mut b0 = _mm256_loadu_ps(btmp.add(off));
            let mut b1 = _mm256_loadu_ps(btmp.add(c + off));

            let mut cur_off = c + off;
            let mut nxt_off = 2 * c + off;
            for _ in 1..(w - 1) {
                let t2 = _mm256_loadu_ps(tp.add(nxt_off));
                let m2 = _mm256_loadu_ps(mp.add(nxt_off));
                let b2 = _mm256_loadu_ps(btmp.add(nxt_off));

                let mut acc = _mm256_add_ps(bv, _mm256_mul_ps(t0, w0));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(t1, w1));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(t2, w2));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(m0, w3));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(m1, w4));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(m2, w5));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(b0, w6));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(b1, w7));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(b2, w8));
                if HAS_FILM {
                    acc = _mm256_add_ps(_mm256_mul_ps(sv, acc), fb);
                }
                _mm256_storeu_ps(op.add(cur_off), acc);

                t0 = t1;
                t1 = t2;
                m0 = m1;
                m1 = m2;
                b0 = b1;
                b1 = b2;
                cur_off += c;
                nxt_off += c;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dw3x3_strip_with_c16<const HAS_FILM: bool, F>(
    img: &[f32],
    halo_top: Option<&[f32]>,
    z_strip: &mut [f32],
    y0: usize,
    sh: usize,
    h: usize,
    w: usize,
    c: usize,
    boundary: Spatial2dBoundary,
    dw_w: &[f32],
    dw_b: &[f32],
    gamma: &[f32],
    beta: &[f32],
    mut interior_c16: F,
) where
    F: FnMut(&[f32], &[f32], &[f32], &mut [f32], usize, usize, &[f32], &[f32], &[f32], &[f32]),
{
    let row_c = w * c;
    let use_c16 = c.is_multiple_of(16);
    let n16 = c / 16;
    let film_opt = if HAS_FILM { Some((gamma, beta)) } else { None };
    for r in 0..sh {
        let y = y0 + r;
        let mid_off = y * row_c;
        let top = if r > 0 {
            Some(&img[mid_off - row_c..mid_off])
        } else {
            halo_top
        };
        let mid = &img[mid_off..mid_off + row_c];
        let bot = if y + 1 < h {
            Some(&img[mid_off + row_c..mid_off + 2 * row_c])
        } else {
            None
        };
        let out_row = &mut z_strip[r * row_c..(r + 1) * row_c];
        if let (Some(top_row), Some(bot_row)) = (top, bot) {
            dw3x3_border_pixel(
                top,
                mid,
                bot,
                w,
                c,
                0,
                boundary,
                dw_w,
                dw_b,
                film_opt,
                &mut out_row[..c],
            );
            if w >= 3 {
                if use_c16 {
                    interior_c16(
                        top_row, mid, bot_row, out_row, w, n16, dw_w, dw_b, gamma, beta,
                    );
                } else {
                    dw3x3_interior_row_generic::<HAS_FILM>(
                        top_row, mid, bot_row, out_row, w, c, dw_w, dw_b, gamma, beta,
                    );
                }
            }
            if w >= 2 {
                let right_off = (w - 1) * c;
                dw3x3_border_pixel(
                    top,
                    mid,
                    bot,
                    w,
                    c,
                    w - 1,
                    boundary,
                    dw_w,
                    dw_b,
                    film_opt,
                    &mut out_row[right_off..right_off + c],
                );
            }
        } else {
            for x in 0..w {
                let off = x * c;
                dw3x3_border_pixel(
                    top,
                    mid,
                    bot,
                    w,
                    c,
                    x,
                    boundary,
                    dw_w,
                    dw_b,
                    film_opt,
                    &mut out_row[off..off + c],
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw3x3_strip_avx512<const HAS_FILM: bool>(
    img: &[f32],
    halo_top: Option<&[f32]>,
    z_strip: &mut [f32],
    y0: usize,
    sh: usize,
    h: usize,
    w: usize,
    c: usize,
    boundary: Spatial2dBoundary,
    dw_w: &[f32],
    dw_b: &[f32],
    gamma: &[f32],
    beta: &[f32],
) {
    dw3x3_strip_with_c16::<HAS_FILM, _>(
        img,
        halo_top,
        z_strip,
        y0,
        sh,
        h,
        w,
        c,
        boundary,
        dw_w,
        dw_b,
        gamma,
        beta,
        |top, mid, bot, out, w, n16, dw_w, dw_b, gamma, beta| {
            // SAFETY: caller guarantees avx512f + fma.
            unsafe {
                dw3x3_interior_row_c16_avx512::<HAS_FILM>(
                    top, mid, bot, out, w, n16, dw_w, dw_b, gamma, beta,
                );
            }
        },
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dw3x3_strip_avx2<const HAS_FILM: bool>(
    img: &[f32],
    halo_top: Option<&[f32]>,
    z_strip: &mut [f32],
    y0: usize,
    sh: usize,
    h: usize,
    w: usize,
    c: usize,
    boundary: Spatial2dBoundary,
    dw_w: &[f32],
    dw_b: &[f32],
    gamma: &[f32],
    beta: &[f32],
) {
    dw3x3_strip_with_c16::<HAS_FILM, _>(
        img,
        halo_top,
        z_strip,
        y0,
        sh,
        h,
        w,
        c,
        boundary,
        dw_w,
        dw_b,
        gamma,
        beta,
        |top, mid, bot, out, w, n16, dw_w, dw_b, gamma, beta| {
            // SAFETY: caller guarantees avx2 + fma.
            unsafe {
                dw3x3_interior_row_c16_avx2::<HAS_FILM>(
                    top, mid, bot, out, w, n16, dw_w, dw_b, gamma, beta,
                );
            }
        },
    );
}

/// Dispatches DW3×3 (+ optional FiLM) once per strip/frame on `tier`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn dw3x3_strip<const HAS_FILM: bool>(
    tier: SimdTier,
    img: &[f32],
    halo_top: Option<&[f32]>,
    z_strip: &mut [f32],
    y0: usize,
    sh: usize,
    h: usize,
    w: usize,
    c: usize,
    boundary: Spatial2dBoundary,
    dw_w: &[f32],
    dw_b: &[f32],
    gamma: &[f32],
    beta: &[f32],
) {
    #[cfg(target_arch = "x86_64")]
    match tier {
        // SAFETY: `tier` is validated by `active_tier()` or `SimdTier::assert_supported()`.
        SimdTier::Avx512 => unsafe {
            dw3x3_strip_avx512::<HAS_FILM>(
                img, halo_top, z_strip, y0, sh, h, w, c, boundary, dw_w, dw_b, gamma, beta,
            );
        },
        // SAFETY: `tier` is validated by `active_tier()` or `SimdTier::assert_supported()`.
        SimdTier::Avx2 => unsafe {
            dw3x3_strip_avx2::<HAS_FILM>(
                img, halo_top, z_strip, y0, sh, h, w, c, boundary, dw_w, dw_b, gamma, beta,
            );
        },
        SimdTier::Scalar => dw3x3_strip_with_c16::<HAS_FILM, _>(
            img,
            halo_top,
            z_strip,
            y0,
            sh,
            h,
            w,
            c,
            boundary,
            dw_w,
            dw_b,
            gamma,
            beta,
            dw3x3_interior_row_c16::<HAS_FILM>,
        ),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        dw3x3_strip_with_c16::<HAS_FILM, _>(
            img,
            halo_top,
            z_strip,
            y0,
            sh,
            h,
            w,
            c,
            boundary,
            dw_w,
            dw_b,
            gamma,
            beta,
            dw3x3_interior_row_c16::<HAS_FILM>,
        );
    }
}

// ---------------------------------------------------------------------------
// Finite-Volume Conservative Shared-Face Flux Divergence (0 alloc)
// ---------------------------------------------------------------------------

/// Computes `div_y = F_y(y+1/2, x) - F_y(y-1/2, x)` for a 16-channel chunk `g` at cell `x`,
/// where `F_y(y+1/2, x) = 0.5 * (fy_p(y, x) - fy_m(y+1, x))`.
#[inline(always)]
fn flux_div_y_c16<const HAS_TOP: bool, const HAS_BOT: bool>(
    top_f: &[[f32; 16]],
    cur_f: &[[f32; 16]],
    bot_f: &[[f32; 16]],
    fy_p_idx: usize,
    fy_m_idx: usize,
) -> [f32; 16] {
    match (HAS_TOP, HAS_BOT) {
        (true, true) => {
            let top_p = top_f[fy_p_idx];
            let cur_p = cur_f[fy_p_idx];
            let cur_m = cur_f[fy_m_idx];
            let bot_m = bot_f[fy_m_idx];
            let mut d = [0.0f32; 16];
            for i in 0..16 {
                let fy_top = 0.5 * (top_p[i] - cur_m[i]);
                let fy_bot = 0.5 * (cur_p[i] - bot_m[i]);
                d[i] = fy_bot - fy_top;
            }
            d
        }
        (false, true) => {
            let cur_p = cur_f[fy_p_idx];
            let bot_m = bot_f[fy_m_idx];
            let mut d = [0.0f32; 16];
            for i in 0..16 {
                d[i] = 0.5 * (cur_p[i] - bot_m[i]);
            }
            d
        }
        (true, false) => {
            let top_p = top_f[fy_p_idx];
            let cur_m = cur_f[fy_m_idx];
            let mut d = [0.0f32; 16];
            for i in 0..16 {
                d[i] = -0.5 * (top_p[i] - cur_m[i]);
            }
            d
        }
        (false, false) => [0.0f32; 16],
    }
}

/// Vectorized branch-free row divergence for `C % 16 == 0`, carrying shared `F_x(y, x-1/2)` in
/// registers across `x = 0..w` so every interior face uses the exact bit-identical IEEE-754 float.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn apply_flux_row_c16<const HAS_TOP: bool, const HAS_BOT: bool>(
    x0_row: &[f32],
    top_f_row: &[f32],
    cur_f_row: &[f32],
    bot_f_row: &[f32],
    out_row: &mut [f32],
    w: usize,
    n16: usize,
) {
    let row_chunks = w * n16;
    let flux_chunks = w * 4 * n16;
    let x0_c = &x0_row.as_chunks::<16>().0[..row_chunks];
    let out_c = &mut out_row.as_chunks_mut::<16>().0[..row_chunks];
    let cur_f = &cur_f_row.as_chunks::<16>().0[..flux_chunks];
    let top_f = if HAS_TOP {
        &top_f_row.as_chunks::<16>().0[..flux_chunks]
    } else {
        &[][..]
    };
    let bot_f = if HAS_BOT {
        &bot_f_row.as_chunks::<16>().0[..flux_chunks]
    } else {
        &[][..]
    };

    let stride_f = 4 * n16;
    let fy_p_off = 2 * n16;
    let fy_m_off = 3 * n16;
    if w == 1 {
        for g in 0..n16 {
            let div_y = flux_div_y_c16::<HAS_TOP, HAS_BOT>(
                top_f,
                cur_f,
                bot_f,
                fy_p_off + g,
                fy_m_off + g,
            );
            let x0 = x0_c[g];
            let mut dst = [0.0f32; 16];
            for i in 0..16 {
                dst[i] = x0[i] - div_y[i];
            }
            out_c[g] = dst;
        }
        return;
    }

    for g in 0..n16 {
        // x = 0 (left domain wall: F_x(-1/2) = 0)
        let fx_p0 = cur_f[g];
        let fx_m1 = cur_f[stride_f + n16 + g];
        let mut fx_left = [0.0f32; 16];
        for i in 0..16 {
            fx_left[i] = 0.5 * (fx_p0[i] - fx_m1[i]);
        }
        let div_y0 = flux_div_y_c16::<HAS_TOP, HAS_BOT>(
            top_f,
            cur_f,
            bot_f,
            fy_p_off + g,
            fy_m_off + g,
        );
        let x0_0 = x0_c[g];
        let mut dst0 = [0.0f32; 16];
        for i in 0..16 {
            dst0[i] = x0_0[i] - fx_left[i] - div_y0[i];
        }
        out_c[g] = dst0;

        // Interior x = 1..w-1 (branch-free)
        for x in 1..(w - 1) {
            let f_base = x * stride_f;
            let fx_p = cur_f[f_base + g];
            let fx_m_next = cur_f[f_base + stride_f + n16 + g];
            let mut fx_right = [0.0f32; 16];
            for i in 0..16 {
                fx_right[i] = 0.5 * (fx_p[i] - fx_m_next[i]);
            }
            let div_y = flux_div_y_c16::<HAS_TOP, HAS_BOT>(
                top_f,
                cur_f,
                bot_f,
                f_base + fy_p_off + g,
                f_base + fy_m_off + g,
            );
            let x0 = x0_c[x * n16 + g];
            let mut dst = [0.0f32; 16];
            for i in 0..16 {
                dst[i] = x0[i] - (fx_right[i] - fx_left[i]) - div_y[i];
            }
            out_c[x * n16 + g] = dst;
            fx_left = fx_right;
        }

        // x = w - 1 (right domain wall: F_x(W-1/2) = 0)
        let last_x = w - 1;
        let last_base = last_x * stride_f;
        let div_yl = flux_div_y_c16::<HAS_TOP, HAS_BOT>(
            top_f,
            cur_f,
            bot_f,
            last_base + fy_p_off + g,
            last_base + fy_m_off + g,
        );
        let x0_l = x0_c[last_x * n16 + g];
        let mut dst_l = [0.0f32; 16];
        for i in 0..16 {
            dst_l[i] = x0_l[i] - (-fx_left[i]) - div_yl[i];
        }
        out_c[last_x * n16 + g] = dst_l;
    }
}

/// Generic branch-free interior row divergence for arbitrary channel count `C`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_flux_row_generic<const HAS_TOP: bool, const HAS_BOT: bool>(
    x0_row: &[f32],
    top_f_row: &[f32],
    cur_f_row: &[f32],
    bot_f_row: &[f32],
    out_row: &mut [f32],
    w: usize,
    c: usize,
) {
    let stride_f = 4 * c;
    for x in 0..w {
        let cell_off = x * c;
        let f_off = x * stride_f;
        let x0_cell = &x0_row[cell_off..cell_off + c];
        let out_cell = &mut out_row[cell_off..cell_off + c];
        let fx_p_cur = &cur_f_row[f_off..f_off + c];
        let fx_m_cur = &cur_f_row[f_off + c..f_off + 2 * c];
        let fy_p_cur = &cur_f_row[f_off + 2 * c..f_off + 3 * c];
        let fy_m_cur = &cur_f_row[f_off + 3 * c..f_off + 4 * c];

        let has_left = x > 0;
        let has_right = x + 1 < w;
        let fx_p_prev = if has_left {
            let po = (x - 1) * stride_f;
            &cur_f_row[po..po + c]
        } else {
            &[][..]
        };
        let fx_m_next = if has_right {
            let no = (x + 1) * stride_f + c;
            &cur_f_row[no..no + c]
        } else {
            &[][..]
        };
        let fy_p_top = if HAS_TOP {
            &top_f_row[f_off + 2 * c..f_off + 3 * c]
        } else {
            &[][..]
        };
        let fy_m_bot = if HAS_BOT {
            &bot_f_row[f_off + 3 * c..f_off + 4 * c]
        } else {
            &[][..]
        };

        for ch in 0..c {
            let div_x = match (has_left, has_right) {
                (true, true) => {
                    let fl = 0.5 * (fx_p_prev[ch] - fx_m_cur[ch]);
                    let fr = 0.5 * (fx_p_cur[ch] - fx_m_next[ch]);
                    fr - fl
                }
                (false, true) => 0.5 * (fx_p_cur[ch] - fx_m_next[ch]),
                (true, false) => -0.5 * (fx_p_prev[ch] - fx_m_cur[ch]),
                (false, false) => 0.0,
            };
            let div_y = match (HAS_TOP, HAS_BOT) {
                (true, true) => {
                    let ft = 0.5 * (fy_p_top[ch] - fy_m_cur[ch]);
                    let fb = 0.5 * (fy_p_cur[ch] - fy_m_bot[ch]);
                    fb - ft
                }
                (false, true) => 0.5 * (fy_p_cur[ch] - fy_m_bot[ch]),
                (true, false) => -0.5 * (fy_p_top[ch] - fy_m_cur[ch]),
                (false, false) => 0.0,
            };
            out_cell[ch] = x0_cell[ch] - div_x - div_y;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline(always)]
unsafe fn flux_div_y_zmm<const HAS_TOP: bool, const HAS_BOT: bool>(
    tp: *const f32,
    cp: *const f32,
    bp: *const f32,
    fy_p_off: usize,
    fy_m_off: usize,
    half: core::arch::x86_64::__m512,
    neg_half: core::arch::x86_64::__m512,
) -> core::arch::x86_64::__m512 {
    use core::arch::x86_64::*;
    // SAFETY: Caller proves slice bounds for top/cur/bot flux rows when HAS_TOP/HAS_BOT hold.
    unsafe {
        match (HAS_TOP, HAS_BOT) {
            (true, true) => {
                let fy_top = _mm512_mul_ps(
                    half,
                    _mm512_sub_ps(_mm512_loadu_ps(tp.add(fy_p_off)), _mm512_loadu_ps(cp.add(fy_m_off))),
                );
                let fy_bot = _mm512_mul_ps(
                    half,
                    _mm512_sub_ps(_mm512_loadu_ps(cp.add(fy_p_off)), _mm512_loadu_ps(bp.add(fy_m_off))),
                );
                _mm512_sub_ps(fy_bot, fy_top)
            }
            (false, true) => _mm512_mul_ps(
                half,
                _mm512_sub_ps(_mm512_loadu_ps(cp.add(fy_p_off)), _mm512_loadu_ps(bp.add(fy_m_off))),
            ),
            (true, false) => _mm512_mul_ps(
                neg_half,
                _mm512_sub_ps(_mm512_loadu_ps(tp.add(fy_p_off)), _mm512_loadu_ps(cp.add(fy_m_off))),
            ),
            (false, false) => _mm512_setzero_ps(),
        }
    }
}

/// Exact 0-ULP AVX-512 row divergence for `C % 16 == 0` carrying shared `F_x(y, x-1/2)` in ZMM.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn apply_flux_row_c16_avx512<const HAS_TOP: bool, const HAS_BOT: bool>(
    x0_row: &[f32],
    top_f_row: &[f32],
    cur_f_row: &[f32],
    bot_f_row: &[f32],
    out_row: &mut [f32],
    w: usize,
    n16: usize,
) {
    use core::arch::x86_64::*;
    let c = n16 * 16;
    let row_len = w * c;
    let flux_len = w * 4 * c;
    assert!(
        w >= 1
            && x0_row.len() >= row_len
            && out_row.len() >= row_len
            && cur_f_row.len() >= flux_len
            && (!HAS_TOP || top_f_row.len() >= flux_len)
            && (!HAS_BOT || bot_f_row.len() >= flux_len)
    );

    let x0p = x0_row.as_ptr();
    let op = out_row.as_mut_ptr();
    let cp = cur_f_row.as_ptr();
    let tp = top_f_row.as_ptr();
    let bp = bot_f_row.as_ptr();
    let stride_f = 4 * c;
    let fy_p_base = 2 * c;
    let fy_m_base = 3 * c;
    let half = _mm512_set1_ps(0.5);
    let neg_half = _mm512_set1_ps(-0.5);
    let neg_zero = _mm512_set1_ps(-0.0);

    // SAFETY: All slice bounds are proven by the upfront assertions above.
    unsafe {
        if w == 1 {
            for g in 0..n16 {
                let off = g * 16;
                let div_y = flux_div_y_zmm::<HAS_TOP, HAS_BOT>(
                    tp,
                    cp,
                    bp,
                    fy_p_base + off,
                    fy_m_base + off,
                    half,
                    neg_half,
                );
                let dst = _mm512_sub_ps(_mm512_loadu_ps(x0p.add(off)), div_y);
                _mm512_storeu_ps(op.add(off), dst);
            }
            return;
        }

        for g in 0..n16 {
            let off = g * 16;
            let mut fx_left = _mm512_mul_ps(
                half,
                _mm512_sub_ps(
                    _mm512_loadu_ps(cp.add(off)),
                    _mm512_loadu_ps(cp.add(stride_f + c + off)),
                ),
            );
            let div_y0 = flux_div_y_zmm::<HAS_TOP, HAS_BOT>(
                tp,
                cp,
                bp,
                fy_p_base + off,
                fy_m_base + off,
                half,
                neg_half,
            );
            let dst0 = _mm512_sub_ps(
                _mm512_sub_ps(_mm512_loadu_ps(x0p.add(off)), fx_left),
                div_y0,
            );
            _mm512_storeu_ps(op.add(off), dst0);

            let mut f_base = stride_f;
            let mut c_off = c + off;
            for _ in 1..(w - 1) {
                let fx_right = _mm512_mul_ps(
                    half,
                    _mm512_sub_ps(
                        _mm512_loadu_ps(cp.add(f_base + off)),
                        _mm512_loadu_ps(cp.add(f_base + stride_f + c + off)),
                    ),
                );
                let div_y = flux_div_y_zmm::<HAS_TOP, HAS_BOT>(
                    tp,
                    cp,
                    bp,
                    f_base + fy_p_base + off,
                    f_base + fy_m_base + off,
                    half,
                    neg_half,
                );
                let dst = _mm512_sub_ps(
                    _mm512_sub_ps(_mm512_loadu_ps(x0p.add(c_off)), _mm512_sub_ps(fx_right, fx_left)),
                    div_y,
                );
                _mm512_storeu_ps(op.add(c_off), dst);
                fx_left = fx_right;
                f_base += stride_f;
                c_off += c;
            }

            let div_yl = flux_div_y_zmm::<HAS_TOP, HAS_BOT>(
                tp,
                cp,
                bp,
                f_base + fy_p_base + off,
                f_base + fy_m_base + off,
                half,
                neg_half,
            );
            let neg_fx_left = _mm512_xor_ps(fx_left, neg_zero);
            let dst_l = _mm512_sub_ps(
                _mm512_sub_ps(_mm512_loadu_ps(x0p.add(c_off)), neg_fx_left),
                div_yl,
            );
            _mm512_storeu_ps(op.add(c_off), dst_l);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(always)]
unsafe fn flux_div_y_ymm<const HAS_TOP: bool, const HAS_BOT: bool>(
    tp: *const f32,
    cp: *const f32,
    bp: *const f32,
    fy_p_off: usize,
    fy_m_off: usize,
    half: core::arch::x86_64::__m256,
    neg_half: core::arch::x86_64::__m256,
) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    // SAFETY: Caller proves slice bounds for top/cur/bot flux rows when HAS_TOP/HAS_BOT hold.
    unsafe {
        match (HAS_TOP, HAS_BOT) {
            (true, true) => {
                let fy_top = _mm256_mul_ps(
                    half,
                    _mm256_sub_ps(_mm256_loadu_ps(tp.add(fy_p_off)), _mm256_loadu_ps(cp.add(fy_m_off))),
                );
                let fy_bot = _mm256_mul_ps(
                    half,
                    _mm256_sub_ps(_mm256_loadu_ps(cp.add(fy_p_off)), _mm256_loadu_ps(bp.add(fy_m_off))),
                );
                _mm256_sub_ps(fy_bot, fy_top)
            }
            (false, true) => _mm256_mul_ps(
                half,
                _mm256_sub_ps(_mm256_loadu_ps(cp.add(fy_p_off)), _mm256_loadu_ps(bp.add(fy_m_off))),
            ),
            (true, false) => _mm256_mul_ps(
                neg_half,
                _mm256_sub_ps(_mm256_loadu_ps(tp.add(fy_p_off)), _mm256_loadu_ps(cp.add(fy_m_off))),
            ),
            (false, false) => _mm256_setzero_ps(),
        }
    }
}

/// Exact 0-ULP AVX2 row divergence for `C % 16 == 0` carrying shared `F_x(y, x-1/2)` in YMM.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn apply_flux_row_c16_avx2<const HAS_TOP: bool, const HAS_BOT: bool>(
    x0_row: &[f32],
    top_f_row: &[f32],
    cur_f_row: &[f32],
    bot_f_row: &[f32],
    out_row: &mut [f32],
    w: usize,
    n16: usize,
) {
    use core::arch::x86_64::*;
    let c = n16 * 16;
    let n8 = n16 * 2;
    let row_len = w * c;
    let flux_len = w * 4 * c;
    assert!(
        w >= 1
            && x0_row.len() >= row_len
            && out_row.len() >= row_len
            && cur_f_row.len() >= flux_len
            && (!HAS_TOP || top_f_row.len() >= flux_len)
            && (!HAS_BOT || bot_f_row.len() >= flux_len)
    );

    let x0p = x0_row.as_ptr();
    let op = out_row.as_mut_ptr();
    let cp = cur_f_row.as_ptr();
    let tp = top_f_row.as_ptr();
    let bp = bot_f_row.as_ptr();
    let stride_f = 4 * c;
    let fy_p_base = 2 * c;
    let fy_m_base = 3 * c;
    let half = _mm256_set1_ps(0.5);
    let neg_half = _mm256_set1_ps(-0.5);
    let neg_zero = _mm256_set1_ps(-0.0);

    // SAFETY: All slice bounds are proven by the upfront assertions above.
    unsafe {
        if w == 1 {
            for g in 0..n8 {
                let off = g * 8;
                let div_y = flux_div_y_ymm::<HAS_TOP, HAS_BOT>(
                    tp,
                    cp,
                    bp,
                    fy_p_base + off,
                    fy_m_base + off,
                    half,
                    neg_half,
                );
                let dst = _mm256_sub_ps(_mm256_loadu_ps(x0p.add(off)), div_y);
                _mm256_storeu_ps(op.add(off), dst);
            }
            return;
        }

        for g in 0..n8 {
            let off = g * 8;
            let mut fx_left = _mm256_mul_ps(
                half,
                _mm256_sub_ps(
                    _mm256_loadu_ps(cp.add(off)),
                    _mm256_loadu_ps(cp.add(stride_f + c + off)),
                ),
            );
            let div_y0 = flux_div_y_ymm::<HAS_TOP, HAS_BOT>(
                tp,
                cp,
                bp,
                fy_p_base + off,
                fy_m_base + off,
                half,
                neg_half,
            );
            let dst0 = _mm256_sub_ps(
                _mm256_sub_ps(_mm256_loadu_ps(x0p.add(off)), fx_left),
                div_y0,
            );
            _mm256_storeu_ps(op.add(off), dst0);

            let mut f_base = stride_f;
            let mut c_off = c + off;
            for _ in 1..(w - 1) {
                let fx_right = _mm256_mul_ps(
                    half,
                    _mm256_sub_ps(
                        _mm256_loadu_ps(cp.add(f_base + off)),
                        _mm256_loadu_ps(cp.add(f_base + stride_f + c + off)),
                    ),
                );
                let div_y = flux_div_y_ymm::<HAS_TOP, HAS_BOT>(
                    tp,
                    cp,
                    bp,
                    f_base + fy_p_base + off,
                    f_base + fy_m_base + off,
                    half,
                    neg_half,
                );
                let dst = _mm256_sub_ps(
                    _mm256_sub_ps(_mm256_loadu_ps(x0p.add(c_off)), _mm256_sub_ps(fx_right, fx_left)),
                    div_y,
                );
                _mm256_storeu_ps(op.add(c_off), dst);
                fx_left = fx_right;
                f_base += stride_f;
                c_off += c;
            }

            let div_yl = flux_div_y_ymm::<HAS_TOP, HAS_BOT>(
                tp,
                cp,
                bp,
                f_base + fy_p_base + off,
                f_base + fy_m_base + off,
                half,
                neg_half,
            );
            let neg_fx_left = _mm256_xor_ps(fx_left, neg_zero);
            let dst_l = _mm256_sub_ps(
                _mm256_sub_ps(_mm256_loadu_ps(x0p.add(c_off)), neg_fx_left),
                div_yl,
            );
            _mm256_storeu_ps(op.add(c_off), dst_l);
        }
    }
}

/// Emits conservative shared-face flux divergence rows for strip `y0..y0+sh` (or the entire
/// frame when `y0 == 0 && sh == h`), parameterized by the 4 `(HAS_TOP, HAS_BOT)` row kernels.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn apply_flux_strip_with<F00, F01, F11, F10>(
    x0_img: &[f32],
    prev_top: &[f32],
    prev_cur: &[f32],
    cur_buf: &[f32],
    out_img: &mut [f32],
    y0: usize,
    sh: usize,
    h: usize,
    w: usize,
    c: usize,
    mut row_00: F00,
    mut row_01: F01,
    mut row_11: F11,
    mut row_10: F10,
) where
    F00: FnMut(&[f32], &[f32], &[f32], &[f32], &mut [f32]),
    F01: FnMut(&[f32], &[f32], &[f32], &[f32], &mut [f32]),
    F11: FnMut(&[f32], &[f32], &[f32], &[f32], &mut [f32]),
    F10: FnMut(&[f32], &[f32], &[f32], &[f32], &mut [f32]),
{
    let row_c = w * c;
    let flux_row_c = w * 4 * c;

    if h == 1 {
        row_00(&x0_img[..row_c], &[], &cur_buf[..flux_row_c], &[], &mut out_img[..row_c]);
        return;
    }

    if y0 == 0 {
        row_01(
            &x0_img[..row_c],
            &[],
            &cur_buf[..flux_row_c],
            &cur_buf[flux_row_c..2 * flux_row_c],
            &mut out_img[..row_c],
        );
        for r in 1..(sh - 1) {
            let r_off = r * row_c;
            let f_off = r * flux_row_c;
            row_11(
                &x0_img[r_off..r_off + row_c],
                &cur_buf[f_off - flux_row_c..f_off],
                &cur_buf[f_off..f_off + flux_row_c],
                &cur_buf[f_off + flux_row_c..f_off + 2 * flux_row_c],
                &mut out_img[r_off..r_off + row_c],
            );
        }
        if sh == h {
            let r_off = (h - 1) * row_c;
            let f_off = (h - 1) * flux_row_c;
            row_10(
                &x0_img[r_off..r_off + row_c],
                &cur_buf[f_off - flux_row_c..f_off],
                &cur_buf[f_off..f_off + flux_row_c],
                &[],
                &mut out_img[r_off..r_off + row_c],
            );
        }
        return;
    }

    let r_prev = (y0 - 1) * row_c;
    row_11(
        &x0_img[r_prev..r_prev + row_c],
        prev_top,
        prev_cur,
        &cur_buf[..flux_row_c],
        &mut out_img[r_prev..r_prev + row_c],
    );

    if sh == 1 {
        let r_off = y0 * row_c;
        row_10(
            &x0_img[r_off..r_off + row_c],
            prev_cur,
            &cur_buf[..flux_row_c],
            &[],
            &mut out_img[r_off..r_off + row_c],
        );
        return;
    }

    let r0 = y0 * row_c;
    row_11(
        &x0_img[r0..r0 + row_c],
        prev_cur,
        &cur_buf[..flux_row_c],
        &cur_buf[flux_row_c..2 * flux_row_c],
        &mut out_img[r0..r0 + row_c],
    );

    for r in 1..(sh - 1) {
        let r_off = (y0 + r) * row_c;
        let f_off = r * flux_row_c;
        row_11(
            &x0_img[r_off..r_off + row_c],
            &cur_buf[f_off - flux_row_c..f_off],
            &cur_buf[f_off..f_off + flux_row_c],
            &cur_buf[f_off + flux_row_c..f_off + 2 * flux_row_c],
            &mut out_img[r_off..r_off + row_c],
        );
    }

    if y0 + sh == h {
        let r_off = (h - 1) * row_c;
        let f_off = (sh - 1) * flux_row_c;
        row_10(
            &x0_img[r_off..r_off + row_c],
            &cur_buf[f_off - flux_row_c..f_off],
            &cur_buf[f_off..f_off + flux_row_c],
            &[],
            &mut out_img[r_off..r_off + row_c],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_flux_strip_c16_avx512(
    x0_img: &[f32],
    prev_top: &[f32],
    prev_cur: &[f32],
    cur_buf: &[f32],
    out_img: &mut [f32],
    y0: usize,
    sh: usize,
    h: usize,
    w: usize,
    c: usize,
) {
    let n16 = c / 16;
    apply_flux_strip_with(
        x0_img,
        prev_top,
        prev_cur,
        cur_buf,
        out_img,
        y0,
        sh,
        h,
        w,
        c,
        |x0, t, cur, b, o| unsafe { apply_flux_row_c16_avx512::<false, false>(x0, t, cur, b, o, w, n16) },
        |x0, t, cur, b, o| unsafe { apply_flux_row_c16_avx512::<false, true>(x0, t, cur, b, o, w, n16) },
        |x0, t, cur, b, o| unsafe { apply_flux_row_c16_avx512::<true, true>(x0, t, cur, b, o, w, n16) },
        |x0, t, cur, b, o| unsafe { apply_flux_row_c16_avx512::<true, false>(x0, t, cur, b, o, w, n16) },
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn apply_flux_strip_c16_avx2(
    x0_img: &[f32],
    prev_top: &[f32],
    prev_cur: &[f32],
    cur_buf: &[f32],
    out_img: &mut [f32],
    y0: usize,
    sh: usize,
    h: usize,
    w: usize,
    c: usize,
) {
    let n16 = c / 16;
    apply_flux_strip_with(
        x0_img,
        prev_top,
        prev_cur,
        cur_buf,
        out_img,
        y0,
        sh,
        h,
        w,
        c,
        |x0, t, cur, b, o| unsafe { apply_flux_row_c16_avx2::<false, false>(x0, t, cur, b, o, w, n16) },
        |x0, t, cur, b, o| unsafe { apply_flux_row_c16_avx2::<false, true>(x0, t, cur, b, o, w, n16) },
        |x0, t, cur, b, o| unsafe { apply_flux_row_c16_avx2::<true, true>(x0, t, cur, b, o, w, n16) },
        |x0, t, cur, b, o| unsafe { apply_flux_row_c16_avx2::<true, false>(x0, t, cur, b, o, w, n16) },
    );
}

/// Dispatches conservative flux divergence once per strip/frame on `tier`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_flux_strip(
    tier: SimdTier,
    x0_img: &[f32],
    prev_top: &[f32],
    prev_cur: &[f32],
    cur_buf: &[f32],
    out_img: &mut [f32],
    y0: usize,
    sh: usize,
    h: usize,
    w: usize,
    c: usize,
) {
    if !c.is_multiple_of(16) {
        apply_flux_strip_with(
            x0_img,
            prev_top,
            prev_cur,
            cur_buf,
            out_img,
            y0,
            sh,
            h,
            w,
            c,
            |x0, t, cur, b, o| apply_flux_row_generic::<false, false>(x0, t, cur, b, o, w, c),
            |x0, t, cur, b, o| apply_flux_row_generic::<false, true>(x0, t, cur, b, o, w, c),
            |x0, t, cur, b, o| apply_flux_row_generic::<true, true>(x0, t, cur, b, o, w, c),
            |x0, t, cur, b, o| apply_flux_row_generic::<true, false>(x0, t, cur, b, o, w, c),
        );
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        // SAFETY: `tier` is validated by `active_tier()` or `SimdTier::assert_supported()`.
        SimdTier::Avx512 => unsafe {
            apply_flux_strip_c16_avx512(
                x0_img, prev_top, prev_cur, cur_buf, out_img, y0, sh, h, w, c,
            );
        },
        // SAFETY: `tier` is validated by `active_tier()` or `SimdTier::assert_supported()`.
        SimdTier::Avx2 => unsafe {
            apply_flux_strip_c16_avx2(
                x0_img, prev_top, prev_cur, cur_buf, out_img, y0, sh, h, w, c,
            );
        },
        SimdTier::Scalar => {
            let n16 = c / 16;
            apply_flux_strip_with(
                x0_img,
                prev_top,
                prev_cur,
                cur_buf,
                out_img,
                y0,
                sh,
                h,
                w,
                c,
                |x0, t, cur, b, o| apply_flux_row_c16::<false, false>(x0, t, cur, b, o, w, n16),
                |x0, t, cur, b, o| apply_flux_row_c16::<false, true>(x0, t, cur, b, o, w, n16),
                |x0, t, cur, b, o| apply_flux_row_c16::<true, true>(x0, t, cur, b, o, w, n16),
                |x0, t, cur, b, o| apply_flux_row_c16::<true, false>(x0, t, cur, b, o, w, n16),
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = tier;
        let n16 = c / 16;
        apply_flux_strip_with(
            x0_img,
            prev_top,
            prev_cur,
            cur_buf,
            out_img,
            y0,
            sh,
            h,
            w,
            c,
            |x0, t, cur, b, o| apply_flux_row_c16::<false, false>(x0, t, cur, b, o, w, n16),
            |x0, t, cur, b, o| apply_flux_row_c16::<false, true>(x0, t, cur, b, o, w, n16),
            |x0, t, cur, b, o| apply_flux_row_c16::<true, true>(x0, t, cur, b, o, w, n16),
            |x0, t, cur, b, o| apply_flux_row_c16::<true, false>(x0, t, cur, b, o, w, n16),
        );
    }
}

/// Streams optional DW3×3 (+ FiLM) + SiLU + PW1x1 flux projection in `STRIP_ROWS`-row strips
/// through a zero-copy ping-pong `2 * STRIP_ROWS`-row buffer, emitting exact shared-face
/// conservative divergence rows immediately as strips complete.
#[allow(clippy::too_many_arguments)]
fn stream_conservative_flux_image<const HAS_FILM: bool>(
    blk: &Spatial2dBlock,
    tier: SimdTier,
    backend: VnniBackend,
    boundary: Spatial2dBoundary,
    fused_strip_dw: bool,
    src_is_x0: bool,
    x0_img: &[f32],
    z_buf: &mut [f32],
    out_img: &mut [f32],
    flux_buf: &mut [f32],
    q_sc: &mut QuantLinearScratch,
    gamma: &[f32],
    beta: &[f32],
    h: usize,
    w: usize,
    c: usize,
) {
    if h == 1 && w == 1 {
        out_img.copy_from_slice(x0_img);
        return;
    }
    let row_c = w * c;
    let flux_row_c = w * 4 * c;
    let half = STRIP_ROWS * flux_row_c;
    let prev_top_off = (STRIP_ROWS - 2) * flux_row_c;
    let prev_cur_off = (STRIP_ROWS - 1) * flux_row_c;

    let mut cur_is_hi = false;
    let mut y0 = 0usize;

    while y0 < h {
        let sh = STRIP_ROWS.min(h - y0);
        let s_elems = sh * row_c;
        let z_strip: &[f32] = if fused_strip_dw {
            let z_s = &mut z_buf[..s_elems];
            // When blocks > 1, apply_flux_strip lags by 1 row so out_img[y0-1..h] is still untouched.
            let src_img: &[f32] = if src_is_x0 { x0_img } else { &*out_img };
            let halo_top = (y0 > 0).then(|| &src_img[(y0 - 1) * row_c..y0 * row_c]);
            dw3x3_strip::<HAS_FILM>(
                tier,
                src_img,
                halo_top,
                z_s,
                y0,
                sh,
                h,
                w,
                c,
                boundary,
                &blk.dw_w,
                &blk.dw_b,
                gamma,
                beta,
            );
            simd::silu_inplace(tier, z_s);
            z_s
        } else {
            let z_off = y0 * row_c;
            &z_buf[z_off..z_off + s_elems]
        };

        if y0 == 0 {
            let cur_buf = &mut flux_buf[..sh * flux_row_c];
            blk.pw
                .forward_into(tier, backend, z_strip, sh * w, q_sc, cur_buf);
            apply_flux_strip(tier, x0_img, &[], &[], cur_buf, out_img, 0, sh, h, w, c);
            cur_is_hi = true;
        } else {
            let (lo, hi) = flux_buf.split_at_mut(half);
            let (prev_buf, cur_buf): (&[f32], &mut [f32]) =
                if cur_is_hi { (lo, hi) } else { (hi, lo) };
            let cur_active = &mut cur_buf[..sh * flux_row_c];
            blk.pw
                .forward_into(tier, backend, z_strip, sh * w, q_sc, cur_active);
            let prev_top = &prev_buf[prev_top_off..prev_cur_off];
            let prev_cur = &prev_buf[prev_cur_off..half];
            apply_flux_strip(
                tier, x0_img, prev_top, prev_cur, cur_active, out_img, y0, sh, h, w, c,
            );
            cur_is_hi = !cur_is_hi;
        }

        y0 += sh;
    }
}

/// Fused 4-row strip residual block: DW3×3 (+ FiLM) -> 1-row halo save -> SiLU -> PW1x1 residual add.
#[allow(clippy::too_many_arguments)]
fn stream_residual_image<const HAS_FILM: bool>(
    blk: &Spatial2dBlock,
    tier: SimdTier,
    backend: VnniBackend,
    quant_mode: Spatial2dQuantMode,
    boundary: Spatial2dBoundary,
    out_img: &mut [f32],
    z_buf: &mut [f32],
    halo_row: &mut [f32],
    pw_tmp_buf: &mut [f32],
    q_sc: &mut QuantLinearScratch,
    gamma: &[f32],
    beta: &[f32],
    h: usize,
    w: usize,
    c: usize,
) {
    let row_c = w * c;
    let mut y0 = 0usize;
    while y0 < h {
        let sh = STRIP_ROWS.min(h - y0);
        let s_pixels = sh * w;
        let s_elems = s_pixels * c;
        let z_strip = &mut z_buf[..s_elems];
        let halo_top = (y0 > 0).then(|| &halo_row[..row_c]);
        dw3x3_strip::<HAS_FILM>(
            tier,
            &*out_img,
            halo_top,
            z_strip,
            y0,
            sh,
            h,
            w,
            c,
            boundary,
            &blk.dw_w,
            &blk.dw_b,
            gamma,
            beta,
        );
        if y0 + sh < h {
            let save_off = (y0 + sh - 1) * row_c;
            halo_row[..row_c].copy_from_slice(&out_img[save_off..save_off + row_c]);
        }
        simd::silu_inplace(tier, z_strip);
        let pw_tmp = if quant_mode == Spatial2dQuantMode::Fp32 {
            &mut pw_tmp_buf[..s_elems]
        } else {
            &mut [][..]
        };
        let s_off = y0 * row_c;
        blk.pw.forward_add_residual(
            tier,
            backend,
            z_strip,
            s_pixels,
            q_sc,
            pw_tmp,
            &mut out_img[s_off..s_off + s_elems],
        );
        y0 += sh;
    }
}

// ---------------------------------------------------------------------------
// Public Zero-Alloc Scratch & CPU Runtime
// ---------------------------------------------------------------------------

/// Caller-owned reusable scratch buffer for zero-allocation [`CpuSpatial2dNet::forward_into`].
#[derive(Debug, Clone, Default)]
pub struct Spatial2dScratch {
    z: Vec<f32>,
    halo_row: Vec<f32>,
    pw_tmp: Vec<f32>,
    film: Vec<f32>,
    quant: QuantLinearScratch,
}

impl Spatial2dScratch {
    /// Creates an empty scratch buffer that sizes itself once on first call / warmup.
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocates scratch buffers sufficient for `(max_b, max_h, max_w)` on `cfg` + `quant_mode`.
    pub fn for_shape(
        cfg: &Spatial2dConfig,
        quant_mode: Spatial2dQuantMode,
        max_b: usize,
        max_h: usize,
        max_w: usize,
    ) -> Self {
        let mut sc = Self::new();
        let film_elems = if cfg.cond_dim > 0 {
            let film_out = cfg
                .checked_film_out_dim()
                .expect("Spatial2dScratch::for_shape: film_out overflow");
            max_b
                .checked_mul(film_out)
                .expect("Spatial2dScratch::for_shape: max_b * film_out overflow")
        } else {
            0
        };
        let has_residual_block =
            cfg.step_mode == Spatial2dStepMode::DirectResidual || cfg.blocks > 1;
        sc.ensure_capacity(
            max_b,
            max_h,
            max_w,
            cfg.channels,
            film_elems,
            quant_mode,
            cfg.step_mode,
            has_residual_block,
        );
        sc
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn ensure_capacity(
        &mut self,
        b: usize,
        h: usize,
        w: usize,
        channels: usize,
        film_elems: usize,
        quant_mode: Spatial2dQuantMode,
        step_mode: Spatial2dStepMode,
        has_residual_block: bool,
    ) {
        let hw = h
            .checked_mul(w)
            .expect("Spatial2dScratch::ensure_capacity: h * w overflow");
        let pixels = b
            .checked_mul(hw)
            .expect("Spatial2dScratch::ensure_capacity: b * h * w overflow");
        let n_elems = pixels
            .checked_mul(channels)
            .expect("Spatial2dScratch::ensure_capacity: pixels * channels overflow");
        let row_c = w
            .checked_mul(channels)
            .expect("Spatial2dScratch::ensure_capacity: w * channels overflow");
        let strip_h = STRIP_ROWS.min(h);
        let strip_pixels = if b > 0 {
            strip_h
                .checked_mul(w)
                .expect("Spatial2dScratch::ensure_capacity: strip_h * w overflow")
        } else {
            0
        };
        let fused_strip_dw = row_c.is_multiple_of(16);
        let need_z = if n_elems == 0 {
            0
        } else if fused_strip_dw {
            strip_pixels
                .checked_mul(channels)
                .expect("Spatial2dScratch::ensure_capacity: strip_pixels * channels overflow")
        } else {
            n_elems
        };
        let need_halo = if n_elems == 0 || !fused_strip_dw || h <= STRIP_ROWS || !has_residual_block
        {
            0
        } else {
            row_c
        };
        let need_pw_tmp = if n_elems == 0 {
            0
        } else {
            match step_mode {
                Spatial2dStepMode::ConservativeFlux => flux_buf_rows(h)
                    .checked_mul(w)
                    .and_then(|v| v.checked_mul(4))
                    .and_then(|v| v.checked_mul(channels))
                    .expect("Spatial2dScratch::ensure_capacity: flux strip overflow"),
                Spatial2dStepMode::DirectResidual => {
                    if quant_mode == Spatial2dQuantMode::Fp32 {
                        strip_pixels
                            .checked_mul(channels)
                            .expect("Spatial2dScratch::ensure_capacity: strip_pixels * channels overflow")
                    } else {
                        0
                    }
                }
            }
        };
        if self.z.len() < need_z
            || self.halo_row.len() < need_halo
            || self.pw_tmp.len() < need_pw_tmp
            || self.film.len() < film_elems
        {
            self.grow_cold(need_z, need_halo, need_pw_tmp, film_elems);
        }
        if quant_mode != Spatial2dQuantMode::Fp32 && strip_pixels > 0 {
            self.quant.ensure_capacity(strip_pixels, channels);
        }
    }

    #[inline]
    fn ensure_capacity_full_frame(
        &mut self,
        n_elems: usize,
        pixels: usize,
        channels: usize,
        film_elems: usize,
        quant_mode: Spatial2dQuantMode,
        step_mode: Spatial2dStepMode,
    ) {
        let need_pw_tmp = match step_mode {
            Spatial2dStepMode::ConservativeFlux => n_elems
                .checked_mul(4)
                .expect("Spatial2dScratch::ensure_capacity_full_frame: 4 * n_elems overflow"),
            Spatial2dStepMode::DirectResidual => {
                if quant_mode == Spatial2dQuantMode::Fp32 {
                    n_elems
                } else {
                    0
                }
            }
        };
        if self.z.len() < n_elems || self.pw_tmp.len() < need_pw_tmp || self.film.len() < film_elems
        {
            self.grow_cold(n_elems, 0, need_pw_tmp, film_elems);
        }
        if quant_mode != Spatial2dQuantMode::Fp32 {
            self.quant.ensure_capacity(pixels, channels);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_cold(&mut self, need_z: usize, need_halo: usize, need_pw_tmp: usize, need_film: usize) {
        if self.z.len() < need_z {
            self.z.resize(need_z, 0.0);
        }
        if self.halo_row.len() < need_halo {
            self.halo_row.resize(need_halo, 0.0);
        }
        if self.pw_tmp.len() < need_pw_tmp {
            self.pw_tmp.resize(need_pw_tmp, 0.0);
        }
        if self.film.len() < need_film {
            self.film.resize(need_film, 0.0);
        }
    }

    /// Resident heap bytes currently held by this scratch buffer.
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        (self.z.capacity()
            + self.halo_row.capacity()
            + self.pw_tmp.capacity()
            + self.film.capacity())
            * core::mem::size_of::<f32>()
            + self.quant.ram_bytes()
    }
}

/// Runtime-SIMD, zero-allocation (once warmed) CPU runtime for 2D stencil networks
/// (`DW3x3 + FiLM + SiLU + PW1x1`, `DirectResidual` or `ConservativeFlux`).
#[derive(Debug, Clone)]
pub struct CpuSpatial2dNet {
    config: Spatial2dConfig,
    quant_mode: Spatial2dQuantMode,
    film_linear: Option<PackedFp32Linear>,
    blocks: Vec<Spatial2dBlock>,
    fp32_tier: SimdTier,
    backend: VnniBackend,
}

impl CpuSpatial2dNet {
    /// Builds a [`CpuSpatial2dNet`] from canonical flat FP32 weights, validating finiteness and
    /// quantizing PW1x1 matrices according to `quant_mode` (DW3x3 & FiLM always stay FP32).
    pub fn from_fp32_weights(
        cfg: Spatial2dConfig,
        weights: &[f32],
        quant_mode: Spatial2dQuantMode,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let expected = cfg.checked_param_count()?;
        if weights.len() != expected {
            return Err(format!(
                "spatial2d weight length mismatch: got {}, expected {expected}",
                weights.len()
            ));
        }
        let fp32_tier = active_tier();
        if !all_finite(fp32_tier, weights) {
            return Err("non-finite FP32 value in spatial2d weights".into());
        }

        let c = cfg.channels;
        let mut cursor = 0usize;
        let mut take = |n: usize| -> &[f32] {
            let sl = &weights[cursor..cursor + n];
            cursor += n;
            sl
        };

        let film_linear = if cfg.cond_dim > 0 {
            let film_out = cfg.checked_film_out_dim()?;
            let fw = take(cfg.cond_dim * film_out);
            let fb = take(film_out);
            Some(PackedFp32Linear::from_row_major(
                fw,
                fb,
                cfg.cond_dim,
                film_out,
            ))
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(cfg.blocks);
        for blk_idx in 0..cfg.blocks {
            let out_c = cfg.block_pw_out_dim(blk_idx)?;
            let dw_w = Box::<[f32]>::from(take(9 * c));
            let dw_b = Box::<[f32]>::from(take(c));
            let pw_w = take(c * out_c);
            let pw_b = take(out_c);
            let pw = PointwiseLinear::from_row_major(quant_mode, pw_w, pw_b, c, out_c)?;
            blocks.push(Spatial2dBlock { dw_w, dw_b, pw });
        }
        debug_assert_eq!(cursor, expected);

        Ok(Self {
            config: cfg,
            quant_mode,
            film_linear,
            blocks,
            fp32_tier,
            backend: active_vnni_backend(),
        })
    }

    /// Deterministic initialization (Xavier DW3x3/PW1x1, identity zero-initialized FiLM).
    pub fn deterministic_init(
        cfg: Spatial2dConfig,
        quant_mode: Spatial2dQuantMode,
        seed: u64,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let expected = cfg.checked_param_count()?;
        let mut flat = Vec::with_capacity(expected);
        let mut rng = SplitMix64::new(seed);
        let c = cfg.channels;

        if cfg.cond_dim > 0 {
            let film_out = cfg.checked_film_out_dim()?;
            flat.extend(core::iter::repeat_n(0.0f32, cfg.cond_dim * film_out + film_out));
        }

        let dw_bound = (1.0f32 / 9.0f32).sqrt();
        for blk_idx in 0..cfg.blocks {
            let out_c = cfg.block_pw_out_dim(blk_idx)?;
            let pw_bound = (6.0f32 / (c + out_c) as f32).sqrt() * 0.25;
            for _ in 0..(9 * c) {
                flat.push((rng.next_f32() * 2.0 - 1.0) * dw_bound);
            }
            for _ in 0..c {
                flat.push((rng.next_f32() * 2.0 - 1.0) * 0.02);
            }
            for _ in 0..(c * out_c) {
                flat.push((rng.next_f32() * 2.0 - 1.0) * pw_bound);
            }
            for _ in 0..out_c {
                flat.push((rng.next_f32() * 2.0 - 1.0) * 0.02);
            }
        }
        Self::from_fp32_weights(cfg, &flat, quant_mode)
    }

    #[inline]
    pub const fn config(&self) -> &Spatial2dConfig {
        &self.config
    }

    #[inline]
    pub const fn quant_mode(&self) -> Spatial2dQuantMode {
        self.quant_mode
    }

    #[inline]
    pub const fn fp32_tier(&self) -> SimdTier {
        self.fp32_tier
    }

    #[inline]
    pub fn with_fp32_tier(mut self, tier: SimdTier) -> Self {
        tier.assert_supported();
        self.fp32_tier = tier;
        self
    }

    #[inline]
    pub const fn backend(&self) -> VnniBackend {
        self.backend
    }

    #[inline]
    pub fn with_backend(mut self, backend: VnniBackend) -> Self {
        assert_vnni_backend_supported(backend);
        self.backend = backend;
        self
    }

    /// Resident heap bytes held by weights, scales, biases, and optional FiLM projection.
    pub fn ram_bytes(&self) -> usize {
        let film_bytes = self.film_linear.as_ref().map_or(0, PackedFp32Linear::ram_bytes);
        let blk_bytes: usize = self.blocks.iter().map(Spatial2dBlock::ram_bytes).sum();
        film_bytes + blk_bytes
    }

    /// Returns an empty reusable scratch buffer (sizes itself on first call / warmup).
    pub fn scratch(&self) -> Spatial2dScratch {
        Spatial2dScratch::new()
    }

    /// Pre-allocates a reusable scratch buffer for up to `(max_b, max_h, max_w)`.
    pub fn scratch_for(&self, max_b: usize, max_h: usize, max_w: usize) -> Spatial2dScratch {
        Spatial2dScratch::for_shape(&self.config, self.quant_mode, max_b, max_h, max_w)
    }

    /// Unpacks canonical flat FP32 weights (supported when `quant_mode == Spatial2dQuantMode::Fp32`).
    pub fn to_fp32_weights(&self) -> Result<Vec<f32>, String> {
        let mut flat = Vec::with_capacity(self.config.checked_param_count()?);
        if let Some(ref fl) = self.film_linear {
            fl.unpack_into(&mut flat);
        }
        for blk in &self.blocks {
            flat.extend_from_slice(&blk.dw_w);
            flat.extend_from_slice(&blk.dw_b);
            blk.pw.unpack_fp32_into(&mut flat)?;
        }
        Ok(flat)
    }

    /// Zero-allocation (once warmed) forward pass on contiguous NHWC `[b, h, w, C]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_into(
        &self,
        input_nhwc: &[f32],
        b: usize,
        h: usize,
        w: usize,
        cond_opt: Option<&[f32]>,
        out_nhwc: &mut [f32],
        scratch: &mut Spatial2dScratch,
    ) -> Result<(), String> {
        self.forward_into_impl::<true>(input_nhwc, b, h, w, cond_opt, out_nhwc, scratch)
    }

    /// Unchunked full-frame reference path for bit-exact parity tests and interleaved benchmarks.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_into_full_frame_ref(
        &self,
        input_nhwc: &[f32],
        b: usize,
        h: usize,
        w: usize,
        cond_opt: Option<&[f32]>,
        out_nhwc: &mut [f32],
        scratch: &mut Spatial2dScratch,
    ) -> Result<(), String> {
        self.forward_into_impl::<false>(input_nhwc, b, h, w, cond_opt, out_nhwc, scratch)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_into_impl<const STREAM_STRIPS: bool>(
        &self,
        input_nhwc: &[f32],
        b: usize,
        h: usize,
        w: usize,
        cond_opt: Option<&[f32]>,
        out_nhwc: &mut [f32],
        scratch: &mut Spatial2dScratch,
    ) -> Result<(), String> {
        let cfg = &self.config;
        let c = cfg.channels;
        match (cfg.cond_dim > 0, cond_opt) {
            (true, None) => {
                return Err(format!(
                    "cond tensor is required when cond_dim={} > 0",
                    cfg.cond_dim
                ));
            }
            (false, Some(_)) => {
                return Err("unexpected cond tensor when cond_dim == 0".into());
            }
            _ => {}
        }

        let hw = h
            .checked_mul(w)
            .ok_or_else(|| "h * w overflow".to_string())?;
        let pixels = b
            .checked_mul(hw)
            .ok_or_else(|| "b * h * w overflow".to_string())?;
        let n_elems = pixels
            .checked_mul(c)
            .ok_or_else(|| "b * h * w * channels overflow".to_string())?;

        if input_nhwc.len() < n_elems {
            return Err(format!(
                "input_nhwc slice too short: {} < b*h*w*c={n_elems}",
                input_nhwc.len()
            ));
        }
        if out_nhwc.len() < n_elems {
            return Err(format!(
                "out_nhwc slice too short: {} < b*h*w*c={n_elems}",
                out_nhwc.len()
            ));
        }

        let cond_elems = if let Some(cond) = cond_opt {
            let need_c = b
                .checked_mul(cfg.cond_dim)
                .ok_or_else(|| "b * cond_dim overflow".to_string())?;
            if cond.len() < need_c {
                return Err(format!(
                    "cond slice too short: {} < b*cond_dim={need_c}",
                    cond.len()
                ));
            }
            if !all_finite(self.fp32_tier, &cond[..need_c]) {
                return Err("non-finite value in spatial2d cond input".into());
            }
            need_c
        } else {
            0
        };

        if !all_finite(self.fp32_tier, &input_nhwc[..n_elems]) {
            return Err("non-finite value in spatial2d input_nhwc".into());
        }

        if n_elems == 0 {
            return Ok(());
        }

        let film_stride = cfg.checked_film_out_dim()?;
        let film_elems = b
            .checked_mul(film_stride)
            .ok_or_else(|| "b * film_out overflow".to_string())?;
        let is_conservative = cfg.step_mode == Spatial2dStepMode::ConservativeFlux;
        let has_residual_block = !is_conservative || self.blocks.len() > 1;
        if STREAM_STRIPS {
            scratch.ensure_capacity(
                b,
                h,
                w,
                c,
                film_elems,
                self.quant_mode,
                cfg.step_mode,
                has_residual_block,
            );
        } else {
            scratch.ensure_capacity_full_frame(
                n_elems,
                pixels,
                c,
                film_elems,
                self.quant_mode,
                cfg.step_mode,
            );
        }

        let tier = self.fp32_tier;
        let backend = self.backend;
        let row_c = w * c;
        let img_elems = hw * c;
        let in_slice = &input_nhwc[..n_elems];

        if let (Some(film_lin), Some(cond)) = (&self.film_linear, cond_opt) {
            film_lin.forward(tier, &cond[..cond_elems], b, &mut scratch.film[..film_elems]);
        }

        let out_slice = &mut out_nhwc[..n_elems];
        let last_idx = self.blocks.len() - 1;
        // Skip initial input copy when a single ConservativeFlux block reads directly from input_nhwc.
        if !(is_conservative && self.blocks.len() == 1) {
            out_slice.copy_from_slice(in_slice);
        }

        let has_film = self.film_linear.is_some();
        // Fused 4-row DW3×3 + FiLM + SiLU strip streaming is 0-ULP bit-exact with full-frame
        // iff every row length is a multiple of 16 floats (AVX-512/AVX2 SiLU vector width).
        let fused_strip_dw = STREAM_STRIPS && row_c.is_multiple_of(16);
        let strip_z_len = STRIP_ROWS.min(h) * row_c;

        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            let is_flux_head = is_conservative && blk_idx == last_idx;
            let blk_film_off = blk_idx * 2 * c;

            if fused_strip_dw {
                if is_flux_head {
                    let flux_buf_len = flux_buf_rows(h) * w * 4 * c;
                    let flux_buf = &mut scratch.pw_tmp[..flux_buf_len];
                    let z_buf = &mut scratch.z[..strip_z_len];
                    let src_is_x0 = self.blocks.len() == 1;
                    for bi in 0..b {
                        let img_off = bi * img_elems;
                        if has_film {
                            let f_base = bi * film_stride + blk_film_off;
                            let gamma = &scratch.film[f_base..f_base + c];
                            let beta = &scratch.film[f_base + c..f_base + 2 * c];
                            stream_conservative_flux_image::<true>(
                                blk,
                                tier,
                                backend,
                                cfg.boundary,
                                true,
                                src_is_x0,
                                &in_slice[img_off..img_off + img_elems],
                                z_buf,
                                &mut out_slice[img_off..img_off + img_elems],
                                flux_buf,
                                &mut scratch.quant,
                                gamma,
                                beta,
                                h,
                                w,
                                c,
                            );
                        } else {
                            stream_conservative_flux_image::<false>(
                                blk,
                                tier,
                                backend,
                                cfg.boundary,
                                true,
                                src_is_x0,
                                &in_slice[img_off..img_off + img_elems],
                                z_buf,
                                &mut out_slice[img_off..img_off + img_elems],
                                flux_buf,
                                &mut scratch.quant,
                                &[],
                                &[],
                                h,
                                w,
                                c,
                            );
                        }
                    }
                } else {
                    let z_buf = &mut scratch.z[..strip_z_len];
                    let halo_row = if h > STRIP_ROWS {
                        &mut scratch.halo_row[..row_c]
                    } else {
                        &mut [][..]
                    };
                    for bi in 0..b {
                        let img_off = bi * img_elems;
                        if has_film {
                            let f_base = bi * film_stride + blk_film_off;
                            let gamma = &scratch.film[f_base..f_base + c];
                            let beta = &scratch.film[f_base + c..f_base + 2 * c];
                            stream_residual_image::<true>(
                                blk,
                                tier,
                                backend,
                                self.quant_mode,
                                cfg.boundary,
                                &mut out_slice[img_off..img_off + img_elems],
                                z_buf,
                                halo_row,
                                &mut scratch.pw_tmp,
                                &mut scratch.quant,
                                gamma,
                                beta,
                                h,
                                w,
                                c,
                            );
                        } else {
                            stream_residual_image::<false>(
                                blk,
                                tier,
                                backend,
                                self.quant_mode,
                                cfg.boundary,
                                &mut out_slice[img_off..img_off + img_elems],
                                z_buf,
                                halo_row,
                                &mut scratch.pw_tmp,
                                &mut scratch.quant,
                                &[],
                                &[],
                                h,
                                w,
                                c,
                            );
                        }
                    }
                }
                continue;
            }

            let src_state: &[f32] = if is_flux_head && self.blocks.len() == 1 {
                in_slice
            } else {
                out_slice
            };

            let z_slice = &mut scratch.z[..n_elems];
            if has_film {
                for bi in 0..b {
                    let img_off = bi * img_elems;
                    let f_base = bi * film_stride + blk_film_off;
                    let gamma = &scratch.film[f_base..f_base + c];
                    let beta = &scratch.film[f_base + c..f_base + 2 * c];
                    dw3x3_strip::<true>(
                        tier,
                        &src_state[img_off..img_off + img_elems],
                        None,
                        &mut z_slice[img_off..img_off + img_elems],
                        0,
                        h,
                        h,
                        w,
                        c,
                        cfg.boundary,
                        &blk.dw_w,
                        &blk.dw_b,
                        gamma,
                        beta,
                    );
                }
            } else {
                for bi in 0..b {
                    let img_off = bi * img_elems;
                    dw3x3_strip::<false>(
                        tier,
                        &src_state[img_off..img_off + img_elems],
                        None,
                        &mut z_slice[img_off..img_off + img_elems],
                        0,
                        h,
                        h,
                        w,
                        c,
                        cfg.boundary,
                        &blk.dw_w,
                        &blk.dw_b,
                        &[],
                        &[],
                    );
                }
            }

            simd::silu_inplace(tier, z_slice);

            if STREAM_STRIPS {
                if is_flux_head {
                    let flux_buf_len = flux_buf_rows(h) * w * 4 * c;
                    let flux_buf = &mut scratch.pw_tmp[..flux_buf_len];
                    for bi in 0..b {
                        let img_off = bi * img_elems;
                        stream_conservative_flux_image::<false>(
                            blk,
                            tier,
                            backend,
                            cfg.boundary,
                            false,
                            self.blocks.len() == 1,
                            &in_slice[img_off..img_off + img_elems],
                            &mut z_slice[img_off..img_off + img_elems],
                            &mut out_slice[img_off..img_off + img_elems],
                            flux_buf,
                            &mut scratch.quant,
                            &[],
                            &[],
                            h,
                            w,
                            c,
                        );
                    }
                } else {
                    for bi in 0..b {
                        let img_off = bi * img_elems;
                        let mut y0 = 0usize;
                        while y0 < h {
                            let sh = STRIP_ROWS.min(h - y0);
                            let s_pixels = sh * w;
                            let s_elems = s_pixels * c;
                            let s_off = img_off + y0 * row_c;
                            let z_strip = &z_slice[s_off..s_off + s_elems];
                            let pw_tmp = if self.quant_mode == Spatial2dQuantMode::Fp32 {
                                &mut scratch.pw_tmp[..s_elems]
                            } else {
                                &mut [][..]
                            };
                            blk.pw.forward_add_residual(
                                tier,
                                backend,
                                z_strip,
                                s_pixels,
                                &mut scratch.quant,
                                pw_tmp,
                                &mut out_slice[s_off..s_off + s_elems],
                            );
                            y0 += sh;
                        }
                    }
                }
            } else if is_flux_head {
                let flux_slice = &mut scratch.pw_tmp[..4 * n_elems];
                blk.pw.forward_into(
                    tier,
                    backend,
                    z_slice,
                    pixels,
                    &mut scratch.quant,
                    flux_slice,
                );
                let flux_img_elems = 4 * img_elems;
                for bi in 0..b {
                    let img_off = bi * img_elems;
                    let flux_off = bi * flux_img_elems;
                    if h == 1 && w == 1 {
                        out_slice[img_off..img_off + img_elems]
                            .copy_from_slice(&in_slice[img_off..img_off + img_elems]);
                    } else {
                        apply_flux_strip(
                            tier,
                            &in_slice[img_off..img_off + img_elems],
                            &[],
                            &[],
                            &flux_slice[flux_off..flux_off + flux_img_elems],
                            &mut out_slice[img_off..img_off + img_elems],
                            0,
                            h,
                            h,
                            w,
                            c,
                        );
                    }
                }
            } else {
                let pw_tmp = if self.quant_mode == Spatial2dQuantMode::Fp32 {
                    &mut scratch.pw_tmp[..n_elems]
                } else {
                    &mut [][..]
                };
                blk.pw.forward_add_residual(
                    tier,
                    backend,
                    z_slice,
                    pixels,
                    &mut scratch.quant,
                    pw_tmp,
                    out_slice,
                );
            }
        }

        Ok(())
    }

    /// Serializes this model in `.cbin` (`CSP2` v1) format into `dst`.
    pub fn write_cbin(&self, dst: &mut Vec<u8>) -> Result<(), String> {
        let cfg = &self.config;
        cfg.validate()?;
        let payload_len = cfg.expected_payload_len(self.quant_mode)?;
        let total_bytes = (CBIN_SPATIAL2D_HEADER_BYTES as u64)
            .checked_add(payload_len)
            .ok_or_else(|| "spatial2d .cbin total size overflow".to_string())?
            as usize;
        dst.reserve(total_bytes);
        let start_len = dst.len();

        dst.extend_from_slice(&CBIN_SPATIAL2D_MAGIC);
        dst.extend_from_slice(&CBIN_SPATIAL2D_VERSION.to_le_bytes());
        dst.push(cfg.boundary.to_u8());
        dst.push(self.quant_mode.to_u8());
        dst.push(CBIN_SPATIAL2D_LAYOUT_NHWC);
        dst.push(cfg.step_mode.to_u8());
        dst.extend_from_slice(&0u32.to_le_bytes()); // flags = 0
        dst.extend_from_slice(&(cfg.channels as u32).to_le_bytes());
        dst.extend_from_slice(&(cfg.blocks as u32).to_le_bytes());
        dst.extend_from_slice(&(cfg.cond_dim as u32).to_le_bytes());
        dst.extend_from_slice(&0u32.to_le_bytes()); // reserved_u32 = 0
        dst.extend_from_slice(&cfg.schema_hash.to_le_bytes());
        dst.extend_from_slice(&payload_len.to_le_bytes());
        debug_assert_eq!(dst.len() - start_len, CBIN_SPATIAL2D_HEADER_BYTES);

        let write_payload = |w: &mut Vec<u8>| -> io::Result<()> {
            if let Some(ref fl) = self.film_linear {
                fl.write_cbin(w)?;
            }
            for blk in &self.blocks {
                write_f32_slice(w, &blk.dw_w)?;
                write_f32_slice(w, &blk.dw_b)?;
                blk.pw.write_cbin(w)?;
            }
            Ok(())
        };

        write_payload(dst).map_err(|e| format!("failed to write spatial2d .cbin payload: {e}"))?;
        let written_payload = (dst.len() - start_len - CBIN_SPATIAL2D_HEADER_BYTES) as u64;
        if written_payload != payload_len {
            return Err(format!(
                "internal spatial2d .cbin payload mismatch: wrote {written_payload}, expected {payload_len}"
            ));
        }
        Ok(())
    }

    /// Serializes this model into a standalone `.cbin` (`CSP2` v1) byte vector.
    pub fn to_cbin_bytes(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        self.write_cbin(&mut out)?;
        Ok(out)
    }

    /// Writes this model to disk in `.cbin` (`CSP2` v1) format with explicit flush.
    pub fn save_cbin(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let bytes = self
            .to_cbin_bytes()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&bytes)?;
        writer.flush()
    }

    /// Parses and validates a `.cbin` (`CSP2` v1) byte buffer into a ready-to-run [`CpuSpatial2dNet`].
    pub fn from_cbin_bytes(
        bytes: &[u8],
        expected_schema_hash: Option<u64>,
    ) -> Result<Self, String> {
        let hdr = parse_spatial2d_cbin_header(bytes)?;
        if let Some(expected) = expected_schema_hash
            && hdr.config.schema_hash != expected
        {
            return Err(format!(
                "spatial2d .cbin schema_hash mismatch: file=0x{:016x}, expected=0x{expected:016x}",
                hdr.config.schema_hash
            ));
        }
        let expected_total = (CBIN_SPATIAL2D_HEADER_BYTES as u64)
            .checked_add(hdr.payload_len)
            .ok_or_else(|| "spatial2d .cbin total byte length overflow".to_string())?;
        if (bytes.len() as u64) != expected_total {
            return Err(format!(
                "spatial2d .cbin byte length mismatch: actual={}, expected={expected_total}",
                bytes.len()
            ));
        }

        let cfg = hdr.config;
        let q = hdr.quant_mode;
        let c = cfg.channels;
        let mut cursor = Cursor::new(&bytes[CBIN_SPATIAL2D_HEADER_BYTES..]);

        let film_linear = if cfg.cond_dim > 0 {
            let film_out = cfg.checked_film_out_dim()?;
            Some(PackedFp32Linear::read_cbin(
                &mut cursor,
                cfg.cond_dim,
                film_out,
            )?)
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(cfg.blocks);
        for blk_idx in 0..cfg.blocks {
            let out_c = cfg.block_pw_out_dim(blk_idx)?;
            let dw_w = read_finite_f32_vec(&mut cursor, 9 * c)?.into_boxed_slice();
            let dw_b = read_finite_f32_vec(&mut cursor, c)?.into_boxed_slice();
            let pw = PointwiseLinear::read_cbin(&mut cursor, q, c, out_c)?;
            blocks.push(Spatial2dBlock { dw_w, dw_b, pw });
        }

        if cursor.position() != hdr.payload_len {
            return Err(format!(
                "spatial2d .cbin payload cursor mismatch: consumed={}, expected={}",
                cursor.position(),
                hdr.payload_len
            ));
        }

        Ok(Self {
            config: cfg,
            quant_mode: q,
            film_linear,
            blocks,
            fp32_tier: active_tier(),
            backend: active_vnni_backend(),
        })
    }

    /// Loads and validates a `.cbin` (`CSP2` v1) file from disk.
    pub fn load_cbin(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> Result<Self, String> {
        let bytes =
            std::fs::read(path).map_err(|e| format!("failed to read spatial2d .cbin: {e}"))?;
        Self::from_cbin_bytes(&bytes, expected_schema_hash)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave47b_kernels_0ulp_across_simd_tiers() {
        let mut tiers = vec![SimdTier::Scalar];
        for t in [SimdTier::Avx2, SimdTier::Avx512] {
            if t.is_supported_on_host() {
                tiers.push(t);
            }
        }
        let mut rng = SplitMix64::new(47_001);
        let make_vec = |rng: &mut SplitMix64, n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.next_f32() * 2.0 - 1.0).collect()
        };

        for &c in &[7usize, 16, 32] {
            for &(h, w) in &[(5usize, 7usize), (7, 8), (17, 16)] {
                let img = make_vec(&mut rng, h * w * c);
                let dw_w = make_vec(&mut rng, 9 * c);
                let dw_b = make_vec(&mut rng, c);
                let gamma = make_vec(&mut rng, c);
                let beta = make_vec(&mut rng, c);
                let flux = make_vec(&mut rng, h * w * 4 * c);

                let mut fin_bad = img.clone();
                fin_bad[img.len() / 2] = f32::NAN;
                for &t in &tiers {
                    assert!(all_finite(t, &img));
                    assert!(!all_finite(t, &fin_bad));
                }

                for boundary in [Spatial2dBoundary::ZeroPad, Spatial2dBoundary::ClampEdge] {
                    let mut z_ref = vec![0.0f32; h * w * c];
                    dw3x3_strip::<true>(
                        SimdTier::Scalar,
                        &img,
                        None,
                        &mut z_ref,
                        0,
                        h,
                        h,
                        w,
                        c,
                        boundary,
                        &dw_w,
                        &dw_b,
                        &gamma,
                        &beta,
                    );
                    for &t in &tiers[1..] {
                        let mut z_t = vec![0.0f32; h * w * c];
                        dw3x3_strip::<true>(
                            t,
                            &img,
                            None,
                            &mut z_t,
                            0,
                            h,
                            h,
                            w,
                            c,
                            boundary,
                            &dw_w,
                            &dw_b,
                            &gamma,
                            &beta,
                        );
                        for (i, (a, b)) in z_t.iter().zip(z_ref.iter()).enumerate() {
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "dw3x3_strip {t:?} vs Scalar mismatch at {i} ({boundary:?} {h}x{w}x{c})"
                            );
                        }
                    }
                }

                let mut out_ref = vec![0.0f32; h * w * c];
                apply_flux_strip(
                    SimdTier::Scalar,
                    &img,
                    &[],
                    &[],
                    &flux,
                    &mut out_ref,
                    0,
                    h,
                    h,
                    w,
                    c,
                );
                for &t in &tiers[1..] {
                    let mut out_t = vec![0.0f32; h * w * c];
                    apply_flux_strip(t, &img, &[], &[], &flux, &mut out_t, 0, h, h, w, c);
                    for (i, (a, b)) in out_t.iter().zip(out_ref.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "apply_flux_strip {t:?} vs Scalar mismatch at {i} ({h}x{w}x{c})"
                        );
                    }
                }
            }
        }
    }
}
