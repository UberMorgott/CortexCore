//! Universal compact dense neural primitives (`DenseArch`, `DenseQuantMode`, `DenseConfig`,
//! `CpuDenseNet`, `CpuDenseScratch`) and schema-versioned `.cbin` (`CDNS` v1) binary checkpoints.
//!
//! Always compiled under `default = []` with **zero Burn/CubeCL dependencies**, **zero `unsafe`**,
//! **0 steady-state heap allocations**, and **0-ULP bit-exact** `W8`/`W4Group32` parity across
//! `Scalar == Avx2 == AvxVnni == Avx512Vnni`.

use std::fs::File;
use std::io::{self, BufWriter, Cursor, Read, Write};
use std::path::Path;

use cortex_env::{SplitMix64, fnv1a_schema_hash};
use serde::{Deserialize, Serialize};

use crate::config::LAYER_NORM_EPS;
use crate::dense_quant::{QuantLinearScratch, QuantLinearW4, QuantLinearW8};
use crate::math::gelu_f32;
use crate::simd::{self, AlignedBuf, SimdTier, active_tier, pack_matrix_o64};
use crate::v4_vnni::{
    VnniBackend, active_vnni_backend, has_avx2_u7, has_avx512_vnni, has_avx_vnni,
};

pub const CBIN_DENSE_MAGIC: [u8; 4] = *b"CDNS";
pub const CBIN_DENSE_VERSION: u32 = 1;
pub const CBIN_DENSE_HEADER_BYTES: usize = 48;
/// Header flag bit (bit 1 = `0x0002`) selecting [`DenseActivation::ReluSq`] in `.cbin` (`CDNS`).
/// Bit 0 (`0x0001`) remains reserved/rejected for v1 compatibility.
pub const CBIN_DENSE_FLAG_ACT_RELU_SQ: u16 = 0x0002;
/// Numerical epsilon for `SimBaV2` hyperspherical L2 normalization.
pub const SIMBAV2_NORM_EPS: f32 = 1e-6;
/// Default `SimBaV2` hyperspherical shift anchor (`c_shift`) preserving input magnitude.
pub const SIMBAV2_DEFAULT_C_SHIFT: f32 = 3.0;

/// Supported hidden activation functions for compact dense models (`CpuDenseNet`, `DenseMlp`,
/// `SimBaFilmNet`, `SimBaV2Net`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum DenseActivation {
    #[default]
    Gelu = 0,
    /// Squared ReLU (`max(x, 0)^2`): induces 70–90% activation sparsity, enabling 0-ULP
    /// Stockfish-NNUE NNZ chunk-skipping VNNI inference on `W8` and `W4Group32` layers.
    ReluSq = 1,
}

impl DenseActivation {
    #[inline]
    pub const fn to_flag_bits(self) -> u16 {
        match self {
            Self::Gelu => 0,
            Self::ReluSq => CBIN_DENSE_FLAG_ACT_RELU_SQ,
        }
    }

    #[inline]
    pub const fn from_flag_bits(flags: u16) -> Self {
        if (flags & CBIN_DENSE_FLAG_ACT_RELU_SQ) != 0 {
            Self::ReluSq
        } else {
            Self::Gelu
        }
    }
}

/// Supported standalone compact dense model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum DenseArch {
    /// Stacked `Linear -> act` hidden blocks (`blocks >= 1`) followed by an FP32 `Linear` head.
    MlpGelu = 0,
    /// Input `Linear` -> optional FP32 FiLM(`cond_dim`) -> `blocks` × `SimBaResBlock`
    /// (`LayerNorm -> Linear(H -> 2H) -> act -> Linear(2H -> H) + residual`) -> final `LayerNorm`
    /// -> FP32 `Linear` head (mirroring `burn_model::SimBaResBlock` & `cpu_net`).
    SimBaFilm = 1,
    /// Hyperspherical SimBaV2 (ICML 2025, `arXiv:2502.15280`):
    /// shifted L2-normalized input encoder (`c_shift` scalar anchor preserving physical magnitude)
    /// -> optional FP32 FiLM + L2-norm -> `blocks` × hyperspherical LERP residual blocks
    /// (`h = norm(W2(act(W1(x))))`, `x = norm((1 - alpha) * x + alpha * h)`) -> FP32 `Linear` head.
    SimBaV2 = 2,
}

impl DenseArch {
    #[inline]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::MlpGelu),
            1 => Ok(Self::SimBaFilm),
            2 => Ok(Self::SimBaV2),
            _ => Err(format!("unsupported dense architecture code {v}")),
        }
    }
}

/// Weight storage / compute mode for hidden body linear layers.
///
/// Biases, LayerNorm `gamma`/`beta`, FiLM projections, and the final output head always stay FP32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum DenseQuantMode {
    Fp32 = 0,
    W8 = 1,
    W4Group32 = 2,
}

impl DenseQuantMode {
    #[inline]
    pub const fn to_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Fp32),
            1 => Ok(Self::W8),
            2 => Ok(Self::W4Group32),
            _ => Err(format!("unsupported dense quant_mode code {v}")),
        }
    }
}

/// Configuration for a standalone dense model (`DenseMlp` / `SimBaFilmNet` / `CpuDenseNet`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DenseConfig {
    pub arch: DenseArch,
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub output_dim: usize,
    pub cond_dim: usize,
    pub blocks: usize,
    pub schema_hash: u64,
}

impl DenseConfig {
    /// Deterministic 64-bit FNV-1a schema hash binding a consumer domain tag + schema version.
    #[inline]
    pub const fn compute_schema_hash(domain_tag: &str, version: u32) -> u64 {
        fnv1a_schema_hash(domain_tag, version as usize, 0, 0)
    }

    /// Validates dimensions, architecture invariants, and overflow safety across all quant codecs.
    pub fn validate(&self) -> Result<(), String> {
        if self.input_dim == 0 || self.hidden_dim == 0 || self.output_dim == 0 {
            return Err("input_dim, hidden_dim, and output_dim must all be > 0".into());
        }
        if self.blocks == 0 {
            return Err("blocks must be >= 1".into());
        }
        if self.arch == DenseArch::MlpGelu && self.cond_dim != 0 {
            return Err("MlpGelu does not support conditioning (cond_dim must be 0)".into());
        }
        for (name, v) in [
            ("input_dim", self.input_dim),
            ("hidden_dim", self.hidden_dim),
            ("output_dim", self.output_dim),
            ("cond_dim", self.cond_dim),
            ("blocks", self.blocks),
        ] {
            if v > u32::MAX as usize {
                return Err(format!("{name} ({v}) exceeds u32::MAX"));
            }
        }
        if matches!(self.arch, DenseArch::SimBaFilm | DenseArch::SimBaV2) {
            self.hidden_dim
                .checked_mul(2)
                .ok_or_else(|| "hidden_dim * 2 overflow".to_string())?;
        }
        let _ = self.checked_param_count()?;
        for q in [
            DenseQuantMode::Fp32,
            DenseQuantMode::W8,
            DenseQuantMode::W4Group32,
        ] {
            let _ = self.expected_payload_len(q)?;
        }
        Ok(())
    }

    /// Total canonical FP32 parameter count with overflow checking.
    pub fn checked_param_count(&self) -> Result<usize, String> {
        let lin = |d_in: usize, d_out: usize| -> Result<usize, String> {
            d_in.checked_mul(d_out)
                .and_then(|w| w.checked_add(d_out))
                .ok_or_else(|| format!("parameter count overflow for Linear({d_in}, {d_out})"))
        };
        let mut total = 0usize;
        let mut add = |n: usize| -> Result<(), String> {
            total = total
                .checked_add(n)
                .ok_or_else(|| "total parameter count overflow".to_string())?;
            Ok(())
        };

        match self.arch {
            DenseArch::MlpGelu => {
                add(lin(self.input_dim, self.hidden_dim)?)?;
                if self.blocks > 1 {
                    let mid = lin(self.hidden_dim, self.hidden_dim)?;
                    let rest = mid
                        .checked_mul(self.blocks - 1)
                        .ok_or_else(|| "MLP block parameter overflow".to_string())?;
                    add(rest)?;
                }
                add(lin(self.hidden_dim, self.output_dim)?)?;
            }
            DenseArch::SimBaFilm => {
                let h = self.hidden_dim;
                let wide = h
                    .checked_mul(2)
                    .ok_or_else(|| "hidden_dim * 2 overflow".to_string())?;
                add(lin(self.input_dim, h)?)?;
                if self.cond_dim > 0 {
                    add(lin(self.cond_dim, wide)?)?;
                }
                let fc1_p = lin(h, wide)?;
                let fc2_p = lin(wide, h)?;
                let blk_params = wide
                    .checked_add(fc1_p)
                    .and_then(|v| v.checked_add(fc2_p))
                    .ok_or_else(|| "SimBaResBlock parameter overflow".to_string())?;
                let all_blks = blk_params
                    .checked_mul(self.blocks)
                    .ok_or_else(|| "SimBaResBlock stack overflow".to_string())?;
                add(all_blks)?;
                add(wide)?; // final_norm gamma + beta
                add(lin(h, self.output_dim)?)?;
            }
            DenseArch::SimBaV2 => {
                let h = self.hidden_dim;
                let wide = h
                    .checked_mul(2)
                    .ok_or_else(|| "hidden_dim * 2 overflow".to_string())?;
                add(1)?; // c_shift scalar anchor
                add(h)?; // c_anchor_proj [H]
                add(lin(self.input_dim, h)?)?;
                if self.cond_dim > 0 {
                    add(lin(self.cond_dim, wide)?)?;
                }
                let fc1_p = lin(h, wide)?;
                let fc2_p = lin(wide, h)?;
                let blk_params = fc1_p
                    .checked_add(fc2_p)
                    .and_then(|v| v.checked_add(1)) // alpha_logit scalar
                    .ok_or_else(|| "SimBaV2 block parameter overflow".to_string())?;
                let all_blks = blk_params
                    .checked_mul(self.blocks)
                    .ok_or_else(|| "SimBaV2 block stack overflow".to_string())?;
                add(all_blks)?;
                add(lin(h, self.output_dim)?)?;
            }
        }
        Ok(total)
    }

    /// Total canonical FP32 parameter count. Panics if configuration overflows `usize`.
    pub fn param_count(&self) -> usize {
        self.checked_param_count()
            .expect("valid non-overflowing DenseConfig")
    }

    /// Exact byte length of the serialized `.cbin` (`CDNS` v1) payload for `quant_mode`.
    pub fn expected_payload_len(&self, quant_mode: DenseQuantMode) -> Result<u64, String> {
        let f32_bytes = |elems: usize| -> Result<u64, String> {
            (elems as u64)
                .checked_mul(4)
                .ok_or_else(|| "payload byte length overflow".to_string())
        };
        let body_mat_bytes = |d_in: usize, d_out: usize| -> Result<u64, String> {
            let di = d_in as u64;
            let do_ = d_out as u64;
            match quant_mode {
                DenseQuantMode::Fp32 => di
                    .checked_mul(do_)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| "FP32 matrix byte length overflow".to_string()),
                DenseQuantMode::W8 => {
                    let scales = do_.checked_mul(4);
                    let weights = di.checked_mul(do_);
                    scales
                        .zip(weights)
                        .and_then(|(s, w)| s.checked_add(w))
                        .ok_or_else(|| "W8 matrix byte length overflow".to_string())
                }
                DenseQuantMode::W4Group32 => {
                    let n_groups = di.div_ceil(32);
                    let packed_col = di.div_ceil(2);
                    let scales = do_.checked_mul(n_groups).and_then(|v| v.checked_mul(2));
                    let nibs = do_.checked_mul(packed_col);
                    scales
                        .zip(nibs)
                        .and_then(|(s, n)| s.checked_add(n))
                        .ok_or_else(|| "W4Group32 matrix byte length overflow".to_string())
                }
            }
        };
        let body_lin_bytes = |d_in: usize, d_out: usize| -> Result<u64, String> {
            body_mat_bytes(d_in, d_out)?
                .checked_add(f32_bytes(d_out)?)
                .ok_or_else(|| "body linear byte length overflow".to_string())
        };
        let fp32_lin_bytes = |d_in: usize, d_out: usize| -> Result<u64, String> {
            let elems = (d_in as u64)
                .checked_mul(d_out as u64)
                .and_then(|v| v.checked_add(d_out as u64))
                .ok_or_else(|| "FP32 linear byte length overflow".to_string())?;
            elems
                .checked_mul(4)
                .ok_or_else(|| "FP32 linear byte length overflow".to_string())
        };

        let mut total = 0u64;
        let mut add = |n: u64| -> Result<(), String> {
            total = total
                .checked_add(n)
                .ok_or_else(|| "total payload byte length overflow".to_string())?;
            Ok(())
        };

        match self.arch {
            DenseArch::MlpGelu => {
                add(body_lin_bytes(self.input_dim, self.hidden_dim)?)?;
                if self.blocks > 1 {
                    let mid = body_lin_bytes(self.hidden_dim, self.hidden_dim)?;
                    let rest = mid
                        .checked_mul((self.blocks - 1) as u64)
                        .ok_or_else(|| "MLP payload byte length overflow".to_string())?;
                    add(rest)?;
                }
                add(fp32_lin_bytes(self.hidden_dim, self.output_dim)?)?;
            }
            DenseArch::SimBaFilm => {
                let h = self.hidden_dim;
                let wide = h
                    .checked_mul(2)
                    .ok_or_else(|| "hidden_dim * 2 overflow".to_string())?;
                add(body_lin_bytes(self.input_dim, h)?)?;
                if self.cond_dim > 0 {
                    add(fp32_lin_bytes(self.cond_dim, wide)?)?;
                }
                let fc1_b = body_lin_bytes(h, wide)?;
                let fc2_b = body_lin_bytes(wide, h)?;
                let blk_bytes = f32_bytes(wide)?
                    .checked_add(fc1_b)
                    .and_then(|v| v.checked_add(fc2_b))
                    .ok_or_else(|| "SimBaResBlock payload overflow".to_string())?;
                let all_blks = blk_bytes
                    .checked_mul(self.blocks as u64)
                    .ok_or_else(|| "SimBaResBlock stack payload overflow".to_string())?;
                add(all_blks)?;
                add(f32_bytes(wide)?)?; // final_norm gamma + beta
                add(fp32_lin_bytes(h, self.output_dim)?)?;
            }
            DenseArch::SimBaV2 => {
                let h = self.hidden_dim;
                let wide = h
                    .checked_mul(2)
                    .ok_or_else(|| "hidden_dim * 2 overflow".to_string())?;
                add(f32_bytes(1)?)?; // c_shift
                add(f32_bytes(h)?)?; // c_anchor_proj
                add(body_lin_bytes(self.input_dim, h)?)?;
                if self.cond_dim > 0 {
                    add(fp32_lin_bytes(self.cond_dim, wide)?)?;
                }
                let fc1_b = body_lin_bytes(h, wide)?;
                let fc2_b = body_lin_bytes(wide, h)?;
                let blk_bytes = fc1_b
                    .checked_add(fc2_b)
                    .and_then(|v| v.checked_add(4)) // alpha_logit f32
                    .ok_or_else(|| "SimBaV2 block payload overflow".to_string())?;
                let all_blks = blk_bytes
                    .checked_mul(self.blocks as u64)
                    .ok_or_else(|| "SimBaV2 block stack payload overflow".to_string())?;
                add(all_blks)?;
                add(fp32_lin_bytes(h, self.output_dim)?)?;
            }
        }
        Ok(total)
    }

    #[inline]
    fn max_body_in_dim(&self) -> usize {
        match self.arch {
            DenseArch::MlpGelu => {
                if self.blocks > 1 {
                    self.input_dim.max(self.hidden_dim)
                } else {
                    self.input_dim
                }
            }
            DenseArch::SimBaFilm | DenseArch::SimBaV2 => self.input_dim.max(self.hidden_dim * 2),
        }
    }
}

/// Parsed `.cbin` (`CDNS` v1) dense checkpoint header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DenseCbinHeader {
    pub version: u32,
    pub quant_mode: DenseQuantMode,
    pub flags: u16,
    pub config: DenseConfig,
    pub payload_len: u64,
}

impl DenseCbinHeader {
    #[inline]
    pub const fn activation(&self) -> DenseActivation {
        DenseActivation::from_flag_bits(self.flags)
    }
}

/// Parses and validates a 48-byte `.cbin` (`CDNS` v1) header from a byte slice.
pub fn parse_dense_cbin_header(bytes: &[u8]) -> Result<DenseCbinHeader, String> {
    if bytes.len() < CBIN_DENSE_HEADER_BYTES {
        return Err(format!(
            "dense .cbin too short for header: {} < {CBIN_DENSE_HEADER_BYTES}",
            bytes.len()
        ));
    }
    if bytes[0..4] != CBIN_DENSE_MAGIC {
        return Err(format!("invalid dense .cbin magic: {:?}", &bytes[0..4]));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != CBIN_DENSE_VERSION {
        return Err(format!(
            "unsupported dense .cbin version {version} (expected {CBIN_DENSE_VERSION})"
        ));
    }
    let arch = DenseArch::from_u8(bytes[8])?;
    let quant_mode = DenseQuantMode::from_u8(bytes[9])?;
    let flags = u16::from_le_bytes([bytes[10], bytes[11]]);
    if (flags & !CBIN_DENSE_FLAG_ACT_RELU_SQ) != 0 {
        return Err(format!(
            "unsupported non-zero dense .cbin flags: 0x{flags:04x}"
        ));
    }
    let input_dim = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let hidden_dim = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
    let output_dim = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
    let cond_dim = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]) as usize;
    let blocks = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
    let schema_hash = u64::from_le_bytes([
        bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38], bytes[39],
    ]);
    let payload_len = u64::from_le_bytes([
        bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46], bytes[47],
    ]);

    let config = DenseConfig {
        arch,
        input_dim,
        hidden_dim,
        output_dim,
        cond_dim,
        blocks,
        schema_hash,
    };
    config.validate()?;
    let expected = config.expected_payload_len(quant_mode)?;
    if payload_len != expected {
        return Err(format!(
            "dense .cbin header payload_len mismatch: header={payload_len}, expected={expected}"
        ));
    }

    Ok(DenseCbinHeader {
        version,
        quant_mode,
        flags,
        config,
        payload_len,
    })
}

/// Reads and validates only the 48-byte header of a `.cbin` (`CDNS` v1) file.
pub fn read_dense_cbin_header(path: impl AsRef<Path>) -> Result<DenseCbinHeader, String> {
    let mut f = File::open(path).map_err(|e| format!("failed to open dense .cbin: {e}"))?;
    let mut buf = [0u8; CBIN_DENSE_HEADER_BYTES];
    f.read_exact(&mut buf)
        .map_err(|e| format!("failed to read dense .cbin header: {e}"))?;
    parse_dense_cbin_header(&buf)
}

// ---------------------------------------------------------------------------
// Internal helpers (zero unsafe)
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn assert_vnni_backend_supported(backend: VnniBackend) {
    let ok = match backend {
        VnniBackend::Scalar => true,
        VnniBackend::Avx2 => has_avx2_u7(),
        VnniBackend::AvxVnni => has_avx_vnni(),
        VnniBackend::Avx512Vnni => has_avx512_vnni(),
    };
    assert!(
        ok,
        "requested VnniBackend::{backend:?} is not supported on this CPU"
    );
}

#[inline]
pub(crate) fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> io::Result<()> {
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

pub(crate) fn read_finite_f32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>, String> {
    let byte_len = len
        .checked_mul(4)
        .ok_or_else(|| "f32 buffer byte length overflow".to_string())?;
    let mut raw = vec![0u8; byte_len];
    r.read_exact(&mut raw)
        .map_err(|e| format!("unexpected EOF reading FP32 tensor: {e}"))?;
    let mut out = Vec::with_capacity(len);
    for &chunk in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        if !v.is_finite() {
            return Err("non-finite FP32 value in dense .cbin payload".into());
        }
        out.push(v);
    }
    Ok(out)
}

#[inline]
fn gelu_inplace_any(tier: SimdTier, buf: &mut [f32]) {
    let n16 = (buf.len() / 16) * 16;
    if n16 > 0 {
        simd::gelu_inplace(tier, &mut buf[..n16]);
    }
    for v in &mut buf[n16..] {
        *v = gelu_f32(*v);
    }
}

#[inline]
fn activation_inplace_any(tier: SimdTier, act: DenseActivation, buf: &mut [f32]) {
    match act {
        DenseActivation::Gelu => gelu_inplace_any(tier, buf),
        DenseActivation::ReluSq => simd::relu_sq_inplace(tier, buf),
    }
}

#[inline]
fn sigmoid_exact(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline]
fn layer_norm_batch_out_any(
    tier: SimdTier,
    rows: usize,
    d: usize,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    out: &mut [f32],
) {
    if d.is_multiple_of(16) {
        simd::layer_norm_batch_out(tier, rows, d, x, gamma, beta, out);
        return;
    }
    let df = d as f32;
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let or = &mut out[r * d..(r + 1) * d];
        let mean = xr.iter().sum::<f32>() / df;
        let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / df;
        let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();
        for (((dst, &xv), &g), &b) in or
            .iter_mut()
            .zip(xr.iter())
            .zip(gamma.iter())
            .zip(beta.iter())
        {
            *dst = (xv - mean) * inv_std * g + b;
        }
    }
}

#[inline]
fn layer_norm_row_inplace(tier: SimdTier, row: &mut [f32], gamma: &[f32], beta: &[f32]) {
    if row.len().is_multiple_of(16) {
        simd::layer_norm_inplace(tier, row, gamma, beta);
        return;
    }
    let d = row.len() as f32;
    let mean = row.iter().sum::<f32>() / d;
    let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d;
    let inv_std = 1.0 / (var + LAYER_NORM_EPS).sqrt();
    for ((x, &g), &b) in row.iter_mut().zip(gamma.iter()).zip(beta.iter()) {
        *x = (*x - mean) * inv_std * g + b;
    }
}

#[inline]
fn film_apply_row(tier: SimdTier, h: &mut [f32], film: &[f32]) {
    let d = h.len();
    if d.is_multiple_of(16) {
        simd::film_apply(tier, h, film);
        return;
    }
    let (gamma, beta) = film[..2 * d].split_at(d);
    for ((hv, &g), &b) in h.iter_mut().zip(gamma.iter()).zip(beta.iter()) {
        *hv = (1.0 + g) * (*hv) + b;
    }
}

// ---------------------------------------------------------------------------
// Internal packed layers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct PackedFp32Linear {
    d_in: usize,
    d_out: usize,
    w_packed: AlignedBuf,
    bias: Box<[f32]>,
}

impl PackedFp32Linear {
    pub(crate) fn from_row_major(w: &[f32], b: &[f32], d_in: usize, d_out: usize) -> Self {
        debug_assert_eq!(w.len(), d_in * d_out);
        debug_assert_eq!(b.len(), d_out);
        Self {
            d_in,
            d_out,
            w_packed: pack_matrix_o64(w, d_in, d_out),
            bias: Box::<[f32]>::from(b),
        }
    }

    #[inline]
    pub(crate) fn forward(&self, tier: SimdTier, x: &[f32], rows: usize, out: &mut [f32]) {
        if rows == 0 {
            return;
        }
        simd::gemm_packed64(
            tier,
            rows,
            self.d_in,
            self.d_out,
            x,
            self.w_packed.as_slice(),
            &self.bias,
            out,
        );
    }

    #[inline]
    pub(crate) fn ram_bytes(&self) -> usize {
        (self.w_packed.as_slice().len() + self.bias.len()) * core::mem::size_of::<f32>()
    }

    pub(crate) fn unpack_into(&self, dst: &mut Vec<f32>) {
        let start = dst.len();
        dst.resize(start + self.d_in * self.d_out, 0.0);
        let out = &mut dst[start..];
        let packed = self.w_packed.as_slice();
        let panel_elems = self.d_in * 64;
        let n_panels = self.d_out.div_ceil(64);
        for p in 0..n_panels {
            let col = p * 64;
            let valid = (self.d_out - col).min(64);
            let p_src = &packed[p * panel_elems..(p + 1) * panel_elems];
            for k in 0..self.d_in {
                let s = k * 64;
                let d = k * self.d_out + col;
                out[d..d + valid].copy_from_slice(&p_src[s..s + valid]);
            }
        }
        dst.extend_from_slice(&self.bias);
    }

    pub(crate) fn write_cbin<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let packed = self.w_packed.as_slice();
        let panel_elems = self.d_in * 64;
        let mut row = vec![0.0f32; self.d_out];
        let n_panels = self.d_out.div_ceil(64);
        for k in 0..self.d_in {
            for p in 0..n_panels {
                let col = p * 64;
                let valid = (self.d_out - col).min(64);
                let s = p * panel_elems + k * 64;
                row[col..col + valid].copy_from_slice(&packed[s..s + valid]);
            }
            write_f32_slice(w, &row)?;
        }
        write_f32_slice(w, &self.bias)
    }

    pub(crate) fn read_cbin<R: Read>(r: &mut R, d_in: usize, d_out: usize) -> Result<Self, String> {
        let w = read_finite_f32_vec(r, d_in * d_out)?;
        let b = read_finite_f32_vec(r, d_out)?;
        Ok(Self::from_row_major(&w, &b, d_in, d_out))
    }
}

#[derive(Debug, Clone)]
enum BodyLinear {
    Fp32(PackedFp32Linear),
    W8(QuantLinearW8),
    W4(QuantLinearW4),
}

impl BodyLinear {
    fn from_row_major(
        quant: DenseQuantMode,
        w: &[f32],
        b: &[f32],
        d_in: usize,
        d_out: usize,
    ) -> Result<Self, String> {
        match quant {
            DenseQuantMode::Fp32 => Ok(Self::Fp32(PackedFp32Linear::from_row_major(
                w, b, d_in, d_out,
            ))),
            DenseQuantMode::W8 => {
                let lin = QuantLinearW8::try_from_f32_row_major(w, Some(b), d_in, d_out)
                    .map_err(str::to_string)?;
                if !lin.has_all_finite_scales() {
                    return Err("non-finite W8 scale produced during quantization".into());
                }
                Ok(Self::W8(lin))
            }
            DenseQuantMode::W4Group32 => {
                let lin = QuantLinearW4::try_from_f32_row_major(w, Some(b), d_in, d_out)
                    .map_err(str::to_string)?;
                if !lin.has_all_finite_scales() {
                    return Err(
                        "W4Group32 FP16 scale overflow or non-finite scale during quantization"
                            .into(),
                    );
                }
                Ok(Self::W4(lin))
            }
        }
    }

    #[inline]
    fn forward(
        &self,
        tier: SimdTier,
        backend: VnniBackend,
        x: &[f32],
        rows: usize,
        q_sc: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        match self {
            Self::Fp32(l) => l.forward(tier, x, rows, out),
            Self::W8(l) => {
                if backend == l.backend() {
                    l.forward(x, rows, q_sc, out);
                } else {
                    l.forward_with_backend(x, rows, q_sc, out, backend);
                }
            }
            Self::W4(l) => {
                if backend == l.backend() {
                    l.forward(x, rows, q_sc, out);
                } else {
                    l.forward_with_backend(x, rows, q_sc, out, backend);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward_add_residual(
        &self,
        tier: SimdTier,
        backend: VnniBackend,
        x: &[f32],
        rows: usize,
        q_sc: &mut QuantLinearScratch,
        tmp: &mut [f32],
        out: &mut [f32],
    ) {
        match self {
            Self::Fp32(l) => {
                l.forward(tier, x, rows, tmp);
                for (dst, &delta) in out.iter_mut().zip(tmp.iter()) {
                    *dst += delta;
                }
            }
            Self::W8(l) => {
                if backend == l.backend() {
                    l.forward_add_residual(x, rows, q_sc, out);
                } else {
                    l.forward_add_residual_with_backend(x, rows, q_sc, out, backend);
                }
            }
            Self::W4(l) => {
                if backend == l.backend() {
                    l.forward_add_residual(x, rows, q_sc, out);
                } else {
                    l.forward_add_residual_with_backend(x, rows, q_sc, out, backend);
                }
            }
        }
    }

    #[inline]
    fn forward_nnz(
        &self,
        tier: SimdTier,
        backend: VnniBackend,
        x: &[f32],
        rows: usize,
        q_sc: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        match self {
            Self::Fp32(l) => l.forward(tier, x, rows, out),
            Self::W8(l) => {
                if backend == l.backend() {
                    l.forward_nnz(x, rows, q_sc, out);
                } else {
                    l.forward_nnz_with_backend(x, rows, q_sc, out, backend);
                }
            }
            Self::W4(l) => {
                if backend == l.backend() {
                    l.forward_nnz(x, rows, q_sc, out);
                } else {
                    l.forward_nnz_with_backend(x, rows, q_sc, out, backend);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward_nnz_add_residual(
        &self,
        tier: SimdTier,
        backend: VnniBackend,
        x: &[f32],
        rows: usize,
        q_sc: &mut QuantLinearScratch,
        tmp: &mut [f32],
        out: &mut [f32],
    ) {
        match self {
            Self::Fp32(l) => {
                l.forward(tier, x, rows, tmp);
                for (dst, &delta) in out.iter_mut().zip(tmp.iter()) {
                    *dst += delta;
                }
            }
            Self::W8(l) => {
                if backend == l.backend() {
                    l.forward_nnz_add_residual(x, rows, q_sc, out);
                } else {
                    l.forward_nnz_add_residual_with_backend(x, rows, q_sc, out, backend);
                }
            }
            Self::W4(l) => {
                if backend == l.backend() {
                    l.forward_nnz_add_residual(x, rows, q_sc, out);
                } else {
                    l.forward_nnz_add_residual_with_backend(x, rows, q_sc, out, backend);
                }
            }
        }
    }

    #[inline]
    fn forward_prequant(
        &self,
        backend: VnniBackend,
        rows: usize,
        q_sc: &QuantLinearScratch,
        out: &mut [f32],
    ) {
        match self {
            Self::W8(l) => {
                if backend == l.backend() {
                    l.forward_prequant(rows, q_sc, out);
                } else {
                    l.forward_prequant_with_backend(rows, q_sc, out, backend);
                }
            }
            Self::W4(l) => {
                if backend == l.backend() {
                    l.forward_prequant(rows, q_sc, out);
                } else {
                    l.forward_prequant_with_backend(rows, q_sc, out, backend);
                }
            }
            Self::Fp32(_) => unreachable!("forward_prequant called on FP32 BodyLinear"),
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
            _ => Err("to_fp32_weights is only supported for DenseQuantMode::Fp32 models".into()),
        }
    }

    pub(crate) fn write_cbin<W: Write>(&self, w: &mut W) -> io::Result<()> {
        match self {
            Self::Fp32(l) => l.write_cbin(w),
            Self::W8(l) => {
                l.write_w8_weights(w)?;
                write_f32_slice(w, l.bias().expect("dense body linear has bias"))
            }
            Self::W4(l) => {
                l.write_w4_group32_weights(w)?;
                write_f32_slice(w, l.bias().expect("dense body linear has bias"))
            }
        }
    }

    fn read_cbin<R: Read>(
        r: &mut R,
        quant: DenseQuantMode,
        d_in: usize,
        d_out: usize,
    ) -> Result<Self, String> {
        match quant {
            DenseQuantMode::Fp32 => Ok(Self::Fp32(PackedFp32Linear::read_cbin(r, d_in, d_out)?)),
            DenseQuantMode::W8 => {
                let lin = QuantLinearW8::read_w8(r, d_in, d_out, None)
                    .map_err(|e| format!("failed to read W8 weights: {e}"))?;
                let bias = read_finite_f32_vec(r, d_out)?.into_boxed_slice();
                Ok(Self::W8(lin.with_bias(bias)))
            }
            DenseQuantMode::W4Group32 => {
                let lin = QuantLinearW4::read_w4_group32(r, d_in, d_out, None)
                    .map_err(|e| format!("failed to read W4Group32 weights: {e}"))?;
                let bias = read_finite_f32_vec(r, d_out)?.into_boxed_slice();
                Ok(Self::W4(lin.with_bias(bias)))
            }
        }
    }
}

#[derive(Debug, Clone)]
struct CpuLayerNorm {
    gamma: Box<[f32]>,
    beta: Box<[f32]>,
}

impl CpuLayerNorm {
    fn from_slices(gamma: &[f32], beta: &[f32]) -> Self {
        debug_assert_eq!(gamma.len(), beta.len());
        Self {
            gamma: Box::<[f32]>::from(gamma),
            beta: Box::<[f32]>::from(beta),
        }
    }

    #[inline]
    fn ram_bytes(&self) -> usize {
        (self.gamma.len() + self.beta.len()) * core::mem::size_of::<f32>()
    }

    pub(crate) fn write_cbin<W: Write>(&self, w: &mut W) -> io::Result<()> {
        write_f32_slice(w, &self.gamma)?;
        write_f32_slice(w, &self.beta)
    }

    fn read_cbin<R: Read>(r: &mut R, dim: usize) -> Result<Self, String> {
        let gamma = read_finite_f32_vec(r, dim)?.into_boxed_slice();
        let beta = read_finite_f32_vec(r, dim)?.into_boxed_slice();
        Ok(Self { gamma, beta })
    }
}

#[derive(Debug, Clone)]
struct CpuSimBaBlock {
    norm: CpuLayerNorm,
    fc1: BodyLinear,
    fc2: BodyLinear,
}

#[derive(Debug, Clone)]
struct SimBaFilmBody {
    in_proj: BodyLinear,
    film_linear: Option<PackedFp32Linear>,
    blocks: Vec<CpuSimBaBlock>,
    final_norm: CpuLayerNorm,
}

#[derive(Debug, Clone)]
struct CpuSimBaV2Block {
    fc1: BodyLinear,
    fc2: BodyLinear,
    alpha_logit: f32,
}

#[derive(Debug, Clone)]
struct SimBaV2Body {
    c_shift: f32,
    c_anchor_proj: Box<[f32]>,
    in_proj: BodyLinear,
    film_linear: Option<PackedFp32Linear>,
    blocks: Vec<CpuSimBaV2Block>,
}

#[derive(Debug, Clone)]
enum CpuDenseBody {
    MlpGelu { layers: Vec<BodyLinear> },
    SimBaFilm(Box<SimBaFilmBody>),
    SimBaV2(Box<SimBaV2Body>),
}

// ---------------------------------------------------------------------------
// Public Zero-Alloc Scratch & Runtime
// ---------------------------------------------------------------------------

/// Caller-owned reusable scratch buffer for zero-allocation [`CpuDenseNet::forward_into`].
#[derive(Debug, Clone)]
pub struct CpuDenseScratch {
    max_rows: usize,
    input_dim: usize,
    hidden_dim: usize,
    wide_dim: usize,
    max_quant_in_dim: usize,
    in_buf: Vec<f32>,
    c_hats: Vec<f32>,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    wide: Vec<f32>,
    quant: QuantLinearScratch,
}

impl CpuDenseScratch {
    /// Pre-allocates scratch buffers sufficient for `0..=max_rows` on `config` + `quant_mode`.
    pub fn for_config(config: &DenseConfig, quant_mode: DenseQuantMode, max_rows: usize) -> Self {
        let h = config.hidden_dim;
        let need_h = max_rows
            .checked_mul(h)
            .expect("CpuDenseScratch: max_rows * hidden_dim overflow");
        let wide_dim = match config.arch {
            DenseArch::MlpGelu => 0,
            DenseArch::SimBaFilm | DenseArch::SimBaV2 => h
                .checked_mul(2)
                .expect("CpuDenseScratch: hidden_dim * 2 overflow"),
        };
        let need_wide = max_rows
            .checked_mul(wide_dim)
            .expect("CpuDenseScratch: max_rows * wide_dim overflow");
        let (in_dim_need, c_hat_need) = if config.arch == DenseArch::SimBaV2 {
            (
                max_rows
                    .checked_mul(config.input_dim)
                    .expect("CpuDenseScratch: max_rows * input_dim overflow"),
                max_rows,
            )
        } else {
            (0, 0)
        };
        let max_quant_in_dim = if quant_mode == DenseQuantMode::Fp32 {
            0
        } else {
            config.max_body_in_dim()
        };
        let quant = if max_quant_in_dim > 0 {
            QuantLinearScratch::for_dims(max_rows, max_quant_in_dim)
        } else {
            QuantLinearScratch::for_dims(0, 0)
        };
        Self {
            max_rows,
            input_dim: if config.arch == DenseArch::SimBaV2 {
                config.input_dim
            } else {
                0
            },
            hidden_dim: h,
            wide_dim,
            max_quant_in_dim,
            in_buf: vec![0.0f32; in_dim_need],
            c_hats: vec![0.0f32; c_hat_need],
            buf_a: vec![0.0f32; need_h],
            buf_b: vec![0.0f32; need_h],
            wide: vec![0.0f32; need_wide],
            quant,
        }
    }

    #[inline]
    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    #[inline]
    pub fn ram_bytes(&self) -> usize {
        (self.in_buf.capacity()
            + self.c_hats.capacity()
            + self.buf_a.capacity()
            + self.buf_b.capacity()
            + self.wide.capacity())
            * core::mem::size_of::<f32>()
            + self.quant.ram_bytes()
    }
}

/// Zero-`unsafe`, zero-allocation CPU runtime for `DenseArch::MlpGelu`, `DenseArch::SimBaFilm`,
/// and `DenseArch::SimBaV2`.
#[derive(Debug, Clone)]
pub struct CpuDenseNet {
    config: DenseConfig,
    quant_mode: DenseQuantMode,
    activation: DenseActivation,
    body: CpuDenseBody,
    head: PackedFp32Linear,
    fp32_tier: SimdTier,
    backend: VnniBackend,
}

impl CpuDenseNet {
    /// Builds a [`CpuDenseNet`] from canonical flat FP32 weights, validating finiteness and
    /// quantizing body matrices according to `quant_mode` (head & FiLM always stay FP32).
    pub fn from_fp32_weights(
        config: DenseConfig,
        quant_mode: DenseQuantMode,
        flat: &[f32],
    ) -> Result<Self, String> {
        config.validate()?;
        let expected = config.checked_param_count()?;
        if flat.len() != expected {
            return Err(format!(
                "dense weight length mismatch: got {}, expected {expected}",
                flat.len()
            ));
        }
        if !flat.iter().all(|v| v.is_finite()) {
            return Err("non-finite FP32 value in dense weights".into());
        }

        let mut cursor = 0usize;
        let mut take = |n: usize| -> &[f32] {
            let sl = &flat[cursor..cursor + n];
            cursor += n;
            sl
        };

        let body = match config.arch {
            DenseArch::MlpGelu => {
                let mut layers = Vec::with_capacity(config.blocks);
                for b_idx in 0..config.blocks {
                    let d_in = if b_idx == 0 {
                        config.input_dim
                    } else {
                        config.hidden_dim
                    };
                    let d_out = config.hidden_dim;
                    let w = take(d_in * d_out);
                    let b = take(d_out);
                    layers.push(BodyLinear::from_row_major(quant_mode, w, b, d_in, d_out)?);
                }
                CpuDenseBody::MlpGelu { layers }
            }
            DenseArch::SimBaFilm => {
                let h = config.hidden_dim;
                let wide = h * 2;
                let in_w = take(config.input_dim * h);
                let in_b = take(h);
                let in_proj = BodyLinear::from_row_major(quant_mode, in_w, in_b, config.input_dim, h)?;

                let film_linear = if config.cond_dim > 0 {
                    let fw = take(config.cond_dim * wide);
                    let fb = take(wide);
                    Some(PackedFp32Linear::from_row_major(fw, fb, config.cond_dim, wide))
                } else {
                    None
                };

                let mut blocks = Vec::with_capacity(config.blocks);
                for _ in 0..config.blocks {
                    let ng = take(h);
                    let nb = take(h);
                    let norm = CpuLayerNorm::from_slices(ng, nb);
                    let fc1_w = take(h * wide);
                    let fc1_b = take(wide);
                    let fc1 = BodyLinear::from_row_major(quant_mode, fc1_w, fc1_b, h, wide)?;
                    let fc2_w = take(wide * h);
                    let fc2_b = take(h);
                    let fc2 = BodyLinear::from_row_major(quant_mode, fc2_w, fc2_b, wide, h)?;
                    blocks.push(CpuSimBaBlock { norm, fc1, fc2 });
                }

                let fg = take(h);
                let fb = take(h);
                let final_norm = CpuLayerNorm::from_slices(fg, fb);
                CpuDenseBody::SimBaFilm(Box::new(SimBaFilmBody {
                    in_proj,
                    film_linear,
                    blocks,
                    final_norm,
                }))
            }
            DenseArch::SimBaV2 => {
                let h = config.hidden_dim;
                let wide = h * 2;
                let c_shift = take(1)[0];
                let c_anchor_proj = Box::<[f32]>::from(take(h));
                let in_w = take(config.input_dim * h);
                let in_b = take(h);
                let in_proj =
                    BodyLinear::from_row_major(quant_mode, in_w, in_b, config.input_dim, h)?;

                let film_linear = if config.cond_dim > 0 {
                    let fw = take(config.cond_dim * wide);
                    let fb = take(wide);
                    Some(PackedFp32Linear::from_row_major(
                        fw,
                        fb,
                        config.cond_dim,
                        wide,
                    ))
                } else {
                    None
                };

                let mut blocks = Vec::with_capacity(config.blocks);
                for _ in 0..config.blocks {
                    let fc1_w = take(h * wide);
                    let fc1_b = take(wide);
                    let fc1 = BodyLinear::from_row_major(quant_mode, fc1_w, fc1_b, h, wide)?;
                    let fc2_w = take(wide * h);
                    let fc2_b = take(h);
                    let fc2 = BodyLinear::from_row_major(quant_mode, fc2_w, fc2_b, wide, h)?;
                    let alpha_logit = take(1)[0];
                    blocks.push(CpuSimBaV2Block {
                        fc1,
                        fc2,
                        alpha_logit,
                    });
                }

                CpuDenseBody::SimBaV2(Box::new(SimBaV2Body {
                    c_shift,
                    c_anchor_proj,
                    in_proj,
                    film_linear,
                    blocks,
                }))
            }
        };

        let head_w = take(config.hidden_dim * config.output_dim);
        let head_b = take(config.output_dim);
        let head = PackedFp32Linear::from_row_major(head_w, head_b, config.hidden_dim, config.output_dim);
        debug_assert_eq!(cursor, expected);

        Ok(Self {
            config,
            quant_mode,
            activation: DenseActivation::Gelu,
            body,
            head,
            fp32_tier: active_tier(),
            backend: active_vnni_backend(),
        })
    }

    /// Deterministic Xavier-scaled initialization (zero Burn dependency required).
    pub fn deterministic_init(
        config: DenseConfig,
        quant_mode: DenseQuantMode,
        seed: u64,
    ) -> Result<Self, String> {
        config.validate()?;
        let mut flat = Vec::with_capacity(config.checked_param_count()?);
        let mut rng = SplitMix64::new(seed);
        let push_lin = |flat: &mut Vec<f32>, rng: &mut SplitMix64, d_in: usize, d_out: usize| {
            let bound = (6.0f32 / (d_in + d_out) as f32).sqrt();
            for _ in 0..d_in * d_out {
                flat.push((rng.next_f32() * 2.0 - 1.0) * bound);
            }
            for _ in 0..d_out {
                flat.push((rng.next_f32() * 2.0 - 1.0) * 0.05);
            }
        };

        match config.arch {
            DenseArch::MlpGelu => {
                for b_idx in 0..config.blocks {
                    let d_in = if b_idx == 0 {
                        config.input_dim
                    } else {
                        config.hidden_dim
                    };
                    push_lin(&mut flat, &mut rng, d_in, config.hidden_dim);
                }
            }
            DenseArch::SimBaFilm => {
                let h = config.hidden_dim;
                let wide = h * 2;
                push_lin(&mut flat, &mut rng, config.input_dim, h);
                if config.cond_dim > 0 {
                    push_lin(&mut flat, &mut rng, config.cond_dim, wide);
                }
                for _ in 0..config.blocks {
                    flat.extend(core::iter::repeat_n(1.0f32, h));
                    flat.extend(core::iter::repeat_n(0.0f32, h));
                    push_lin(&mut flat, &mut rng, h, wide);
                    push_lin(&mut flat, &mut rng, wide, h);
                }
                flat.extend(core::iter::repeat_n(1.0f32, h));
                flat.extend(core::iter::repeat_n(0.0f32, h));
            }
            DenseArch::SimBaV2 => {
                let h = config.hidden_dim;
                let wide = h * 2;
                let push_unit_lin =
                    |flat: &mut Vec<f32>, rng: &mut SplitMix64, d_in: usize, d_out: usize| {
                        let start = flat.len();
                        for _ in 0..d_in * d_out {
                            flat.push(rng.next_f32() * 2.0 - 1.0);
                        }
                        // Normalize each output column to unit L2 norm onto the hypersphere.
                        for o in 0..d_out {
                            let mut sq = 0.0f32;
                            for k in 0..d_in {
                                let v = flat[start + k * d_out + o];
                                sq += v * v;
                            }
                            let inv = 1.0 / (sq + SIMBAV2_NORM_EPS).sqrt();
                            for k in 0..d_in {
                                flat[start + k * d_out + o] *= inv;
                            }
                        }
                        for _ in 0..d_out {
                            flat.push((rng.next_f32() * 2.0 - 1.0) * 0.02);
                        }
                    };
                flat.push(SIMBAV2_DEFAULT_C_SHIFT);
                let anchor_start = flat.len();
                for _ in 0..h {
                    flat.push(rng.next_f32() * 2.0 - 1.0);
                }
                let in_start = flat.len();
                for _ in 0..config.input_dim * h {
                    flat.push(rng.next_f32() * 2.0 - 1.0);
                }
                // Jointly normalize each output column of [in_proj; c_anchor_proj].
                for o in 0..h {
                    let mut sq = flat[anchor_start + o] * flat[anchor_start + o];
                    for k in 0..config.input_dim {
                        let v = flat[in_start + k * h + o];
                        sq += v * v;
                    }
                    let inv = 1.0 / (sq + SIMBAV2_NORM_EPS).sqrt();
                    flat[anchor_start + o] *= inv;
                    for k in 0..config.input_dim {
                        flat[in_start + k * h + o] *= inv;
                    }
                }
                for _ in 0..h {
                    flat.push((rng.next_f32() * 2.0 - 1.0) * 0.02);
                }
                if config.cond_dim > 0 {
                    push_lin(&mut flat, &mut rng, config.cond_dim, wide);
                }
                let p = 1.0f32 / (config.blocks as f32 + 1.0);
                let alpha_logit = (p / (1.0 - p)).ln();
                for _ in 0..config.blocks {
                    push_unit_lin(&mut flat, &mut rng, h, wide);
                    push_unit_lin(&mut flat, &mut rng, wide, h);
                    flat.push(alpha_logit);
                }
            }
        }
        push_lin(&mut flat, &mut rng, config.hidden_dim, config.output_dim);
        Self::from_fp32_weights(config, quant_mode, &flat)
    }

    #[inline]
    pub const fn config(&self) -> &DenseConfig {
        &self.config
    }

    #[inline]
    pub const fn quant_mode(&self) -> DenseQuantMode {
        self.quant_mode
    }

    #[inline]
    pub const fn activation(&self) -> DenseActivation {
        self.activation
    }

    #[inline]
    pub fn with_activation(mut self, activation: DenseActivation) -> Self {
        self.activation = activation;
        self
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

    /// Resident heap bytes held by packed weights, scales, biases, norms, FiLM, and head.
    pub fn ram_bytes(&self) -> usize {
        let body_bytes = match &self.body {
            CpuDenseBody::MlpGelu { layers } => layers.iter().map(BodyLinear::ram_bytes).sum(),
            CpuDenseBody::SimBaFilm(sb) => {
                let mut total = sb.in_proj.ram_bytes();
                if let Some(f) = &sb.film_linear {
                    total += f.ram_bytes();
                }
                for blk in &sb.blocks {
                    total += blk.norm.ram_bytes() + blk.fc1.ram_bytes() + blk.fc2.ram_bytes();
                }
                total + sb.final_norm.ram_bytes()
            }
            CpuDenseBody::SimBaV2(sb) => {
                let mut total =
                    (1 + sb.c_anchor_proj.len()) * core::mem::size_of::<f32>() + sb.in_proj.ram_bytes();
                if let Some(f) = &sb.film_linear {
                    total += f.ram_bytes();
                }
                for blk in &sb.blocks {
                    total += blk.fc1.ram_bytes() + blk.fc2.ram_bytes() + core::mem::size_of::<f32>();
                }
                total
            }
        };
        body_bytes + self.head.ram_bytes()
    }

    /// Pre-allocates a reusable zero-alloc scratch buffer for up to `max_rows` rows.
    pub fn scratch(&self, max_rows: usize) -> CpuDenseScratch {
        CpuDenseScratch::for_config(&self.config, self.quant_mode, max_rows)
    }

    /// Unpacks canonical flat FP32 weights (supported when `quant_mode == DenseQuantMode::Fp32`).
    pub fn to_fp32_weights(&self) -> Result<Vec<f32>, String> {
        let mut flat = Vec::with_capacity(self.config.checked_param_count()?);
        match &self.body {
            CpuDenseBody::MlpGelu { layers } => {
                for l in layers {
                    l.unpack_fp32_into(&mut flat)?;
                }
            }
            CpuDenseBody::SimBaFilm(sb) => {
                sb.in_proj.unpack_fp32_into(&mut flat)?;
                if let Some(f) = &sb.film_linear {
                    f.unpack_into(&mut flat);
                }
                for blk in &sb.blocks {
                    flat.extend_from_slice(&blk.norm.gamma);
                    flat.extend_from_slice(&blk.norm.beta);
                    blk.fc1.unpack_fp32_into(&mut flat)?;
                    blk.fc2.unpack_fp32_into(&mut flat)?;
                }
                flat.extend_from_slice(&sb.final_norm.gamma);
                flat.extend_from_slice(&sb.final_norm.beta);
            }
            CpuDenseBody::SimBaV2(sb) => {
                flat.push(sb.c_shift);
                flat.extend_from_slice(&sb.c_anchor_proj);
                sb.in_proj.unpack_fp32_into(&mut flat)?;
                if let Some(f) = &sb.film_linear {
                    f.unpack_into(&mut flat);
                }
                for blk in &sb.blocks {
                    blk.fc1.unpack_fp32_into(&mut flat)?;
                    blk.fc2.unpack_fp32_into(&mut flat)?;
                    flat.push(blk.alpha_logit);
                }
            }
        }
        self.head.unpack_into(&mut flat);
        Ok(flat)
    }

    /// Zero-allocation forward pass writing `out[..rows * output_dim]`.
    pub fn forward_into(
        &self,
        x: &[f32],
        cond: Option<&[f32]>,
        rows: usize,
        sc: &mut CpuDenseScratch,
        out: &mut [f32],
    ) -> Result<(), String> {
        let cfg = &self.config;
        match (cfg.cond_dim > 0, cond) {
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
        if rows > sc.max_rows {
            return Err(format!(
                "rows ({rows}) exceeds scratch max_rows ({})",
                sc.max_rows
            ));
        }
        if sc.hidden_dim < cfg.hidden_dim {
            return Err(format!(
                "scratch hidden_dim ({}) < model hidden_dim ({})",
                sc.hidden_dim, cfg.hidden_dim
            ));
        }
        if matches!(cfg.arch, DenseArch::SimBaFilm | DenseArch::SimBaV2)
            && sc.wide_dim < cfg.hidden_dim * 2
        {
            return Err(format!(
                "scratch wide_dim ({}) < required 2*hidden_dim ({})",
                sc.wide_dim,
                cfg.hidden_dim * 2
            ));
        }
        if cfg.arch == DenseArch::SimBaV2 && sc.input_dim < cfg.input_dim {
            return Err(format!(
                "scratch input_dim ({}) < required input_dim ({})",
                sc.input_dim, cfg.input_dim
            ));
        }
        if self.quant_mode != DenseQuantMode::Fp32
            && sc.max_quant_in_dim < cfg.max_body_in_dim()
        {
            return Err(format!(
                "scratch quant in_dim ({}) < required ({})",
                sc.max_quant_in_dim,
                cfg.max_body_in_dim()
            ));
        }

        let need_x = rows
            .checked_mul(cfg.input_dim)
            .ok_or_else(|| "rows * input_dim overflow".to_string())?;
        if x.len() < need_x {
            return Err(format!(
                "x slice too short: {} < rows*input_dim={need_x}",
                x.len()
            ));
        }
        let need_out = rows
            .checked_mul(cfg.output_dim)
            .ok_or_else(|| "rows * output_dim overflow".to_string())?;
        if out.len() < need_out {
            return Err(format!(
                "out slice too short: {} < rows*output_dim={need_out}",
                out.len()
            ));
        }
        if let Some(c) = cond {
            let need_c = rows
                .checked_mul(cfg.cond_dim)
                .ok_or_else(|| "rows * cond_dim overflow".to_string())?;
            if c.len() < need_c {
                return Err(format!(
                    "cond slice too short: {} < rows*cond_dim={need_c}",
                    c.len()
                ));
            }
        }
        if rows == 0 {
            return Ok(());
        }

        let tier = self.fp32_tier;
        let backend = self.backend;
        let act = self.activation;
        let use_nnz = act == DenseActivation::ReluSq && self.quant_mode != DenseQuantMode::Fp32;
        let h = cfg.hidden_dim;
        let rh = rows * h;

        match &self.body {
            CpuDenseBody::MlpGelu { layers } => {
                layers[0].forward(
                    tier,
                    backend,
                    &x[..need_x],
                    rows,
                    &mut sc.quant,
                    &mut sc.buf_a[..rh],
                );
                activation_inplace_any(tier, act, &mut sc.buf_a[..rh]);
                for layer in &layers[1..] {
                    if use_nnz {
                        layer.forward_nnz(
                            tier,
                            backend,
                            &sc.buf_a[..rh],
                            rows,
                            &mut sc.quant,
                            &mut sc.buf_b[..rh],
                        );
                    } else {
                        layer.forward(
                            tier,
                            backend,
                            &sc.buf_a[..rh],
                            rows,
                            &mut sc.quant,
                            &mut sc.buf_b[..rh],
                        );
                    }
                    activation_inplace_any(tier, act, &mut sc.buf_b[..rh]);
                    core::mem::swap(&mut sc.buf_a, &mut sc.buf_b);
                }
                self.head
                    .forward(tier, &sc.buf_a[..rh], rows, &mut out[..need_out]);
            }
            CpuDenseBody::SimBaFilm(sb) => {
                let wide = h * 2;
                let rwide = rows * wide;

                sb.in_proj.forward(
                    tier,
                    backend,
                    &x[..need_x],
                    rows,
                    &mut sc.quant,
                    &mut sc.buf_a[..rh],
                );

                if let (Some(film_lin), Some(c)) = (&sb.film_linear, cond) {
                    let need_c = rows * cfg.cond_dim;
                    film_lin.forward(tier, &c[..need_c], rows, &mut sc.wide[..rwide]);
                    for r in 0..rows {
                        film_apply_row(
                            tier,
                            &mut sc.buf_a[r * h..(r + 1) * h],
                            &sc.wide[r * wide..(r + 1) * wide],
                        );
                    }
                }

                for blk in &sb.blocks {
                    match self.quant_mode {
                        DenseQuantMode::Fp32 => {
                            layer_norm_batch_out_any(
                                tier,
                                rows,
                                h,
                                &sc.buf_a[..rh],
                                &blk.norm.gamma,
                                &blk.norm.beta,
                                &mut sc.buf_b[..rh],
                            );
                            blk.fc1.forward(
                                tier,
                                backend,
                                &sc.buf_b[..rh],
                                rows,
                                &mut sc.quant,
                                &mut sc.wide[..rwide],
                            );
                        }
                        DenseQuantMode::W8 => {
                            sc.quant.layer_norm_quantize_w8_with_backend(
                                tier,
                                backend,
                                &sc.buf_a[..rh],
                                &blk.norm.gamma,
                                &blk.norm.beta,
                                rows,
                                h,
                                &mut sc.buf_b[..rh],
                            );
                            blk.fc1.forward_prequant(
                                backend,
                                rows,
                                &sc.quant,
                                &mut sc.wide[..rwide],
                            );
                        }
                        DenseQuantMode::W4Group32 => {
                            sc.quant.layer_norm_quantize_w4_with_backend(
                                tier,
                                backend,
                                &sc.buf_a[..rh],
                                &blk.norm.gamma,
                                &blk.norm.beta,
                                rows,
                                h,
                                &mut sc.buf_b[..rh],
                            );
                            blk.fc1.forward_prequant(
                                backend,
                                rows,
                                &sc.quant,
                                &mut sc.wide[..rwide],
                            );
                        }
                    }
                    activation_inplace_any(tier, act, &mut sc.wide[..rwide]);
                    if use_nnz {
                        blk.fc2.forward_nnz_add_residual(
                            tier,
                            backend,
                            &sc.wide[..rwide],
                            rows,
                            &mut sc.quant,
                            &mut sc.buf_b[..rh],
                            &mut sc.buf_a[..rh],
                        );
                    } else {
                        blk.fc2.forward_add_residual(
                            tier,
                            backend,
                            &sc.wide[..rwide],
                            rows,
                            &mut sc.quant,
                            &mut sc.buf_b[..rh],
                            &mut sc.buf_a[..rh],
                        );
                    }
                }

                for r in 0..rows {
                    layer_norm_row_inplace(
                        tier,
                        &mut sc.buf_a[r * h..(r + 1) * h],
                        &sb.final_norm.gamma,
                        &sb.final_norm.beta,
                    );
                }
                self.head
                    .forward(tier, &sc.buf_a[..rh], rows, &mut out[..need_out]);
            }
            CpuDenseBody::SimBaV2(sb) => {
                let wide = h * 2;
                let rwide = rows * wide;
                let d_in = cfg.input_dim;

                // 1. Hyperspherical input shift + L2-normalized embedding onto unit sphere.
                for r in 0..rows {
                    let c_hat = simd::l2_shift_row_into(
                        tier,
                        &x[r * d_in..(r + 1) * d_in],
                        sb.c_shift,
                        SIMBAV2_NORM_EPS,
                        &mut sc.in_buf[r * d_in..(r + 1) * d_in],
                    );
                    sc.c_hats[r] = c_hat;
                }
                sb.in_proj.forward(
                    tier,
                    backend,
                    &sc.in_buf[..need_x],
                    rows,
                    &mut sc.quant,
                    &mut sc.buf_a[..rh],
                );
                for r in 0..rows {
                    let row = &mut sc.buf_a[r * h..(r + 1) * h];
                    simd::axpy_f32_slice(tier, sc.c_hats[r], &sb.c_anchor_proj, row);
                    simd::l2_norm_row_inplace(tier, row, SIMBAV2_NORM_EPS);
                }

                // 2. Optional FiLM conditioning followed by unit-sphere re-projection.
                if let (Some(film_lin), Some(c)) = (&sb.film_linear, cond) {
                    let need_c = rows * cfg.cond_dim;
                    film_lin.forward(tier, &c[..need_c], rows, &mut sc.wide[..rwide]);
                    for r in 0..rows {
                        let row = &mut sc.buf_a[r * h..(r + 1) * h];
                        film_apply_row(tier, row, &sc.wide[r * wide..(r + 1) * wide]);
                        simd::l2_norm_row_inplace(tier, row, SIMBAV2_NORM_EPS);
                    }
                }

                // 3. SimBaV2 hyperspherical LERP residual blocks.
                for blk in &sb.blocks {
                    blk.fc1.forward(
                        tier,
                        backend,
                        &sc.buf_a[..rh],
                        rows,
                        &mut sc.quant,
                        &mut sc.wide[..rwide],
                    );
                    activation_inplace_any(tier, act, &mut sc.wide[..rwide]);
                    if use_nnz {
                        blk.fc2.forward_nnz(
                            tier,
                            backend,
                            &sc.wide[..rwide],
                            rows,
                            &mut sc.quant,
                            &mut sc.buf_b[..rh],
                        );
                    } else {
                        blk.fc2.forward(
                            tier,
                            backend,
                            &sc.wide[..rwide],
                            rows,
                            &mut sc.quant,
                            &mut sc.buf_b[..rh],
                        );
                    }
                    let alpha = sigmoid_exact(blk.alpha_logit);
                    for r in 0..rows {
                        let h_row = &mut sc.buf_b[r * h..(r + 1) * h];
                        simd::l2_norm_row_inplace(tier, h_row, SIMBAV2_NORM_EPS);
                        simd::lerp_l2_norm_inplace(
                            tier,
                            &mut sc.buf_a[r * h..(r + 1) * h],
                            h_row,
                            alpha,
                            SIMBAV2_NORM_EPS,
                        );
                    }
                }

                // 4. FP32 linear head.
                self.head
                    .forward(tier, &sc.buf_a[..rh], rows, &mut out[..need_out]);
            }
        }
        Ok(())
    }

    /// Serializes this model in `.cbin` (`CDNS` v1) format into `dst`.
    pub fn write_cbin(&self, dst: &mut Vec<u8>) -> Result<(), String> {
        let cfg = &self.config;
        cfg.validate()?;
        let payload_len = cfg.expected_payload_len(self.quant_mode)?;
        let total_bytes = (CBIN_DENSE_HEADER_BYTES as u64)
            .checked_add(payload_len)
            .ok_or_else(|| "dense .cbin total size overflow".to_string())?
            as usize;
        dst.reserve(total_bytes);
        let start_len = dst.len();

        dst.extend_from_slice(&CBIN_DENSE_MAGIC);
        dst.extend_from_slice(&CBIN_DENSE_VERSION.to_le_bytes());
        dst.push(cfg.arch.to_u8());
        dst.push(self.quant_mode.to_u8());
        dst.extend_from_slice(&self.activation.to_flag_bits().to_le_bytes());
        dst.extend_from_slice(&(cfg.input_dim as u32).to_le_bytes());
        dst.extend_from_slice(&(cfg.hidden_dim as u32).to_le_bytes());
        dst.extend_from_slice(&(cfg.output_dim as u32).to_le_bytes());
        dst.extend_from_slice(&(cfg.cond_dim as u32).to_le_bytes());
        dst.extend_from_slice(&(cfg.blocks as u32).to_le_bytes());
        dst.extend_from_slice(&cfg.schema_hash.to_le_bytes());
        dst.extend_from_slice(&payload_len.to_le_bytes());
        debug_assert_eq!(dst.len() - start_len, CBIN_DENSE_HEADER_BYTES);

        let write_payload = |w: &mut Vec<u8>| -> io::Result<()> {
            match &self.body {
                CpuDenseBody::MlpGelu { layers } => {
                    for layer in layers {
                        layer.write_cbin(w)?;
                    }
                }
                CpuDenseBody::SimBaFilm(sb) => {
                    sb.in_proj.write_cbin(w)?;
                    if let Some(film) = &sb.film_linear {
                        film.write_cbin(w)?;
                    }
                    for blk in &sb.blocks {
                        blk.norm.write_cbin(w)?;
                        blk.fc1.write_cbin(w)?;
                        blk.fc2.write_cbin(w)?;
                    }
                    sb.final_norm.write_cbin(w)?;
                }
                CpuDenseBody::SimBaV2(sb) => {
                    write_f32_slice(w, &[sb.c_shift])?;
                    write_f32_slice(w, &sb.c_anchor_proj)?;
                    sb.in_proj.write_cbin(w)?;
                    if let Some(film) = &sb.film_linear {
                        film.write_cbin(w)?;
                    }
                    for blk in &sb.blocks {
                        blk.fc1.write_cbin(w)?;
                        blk.fc2.write_cbin(w)?;
                        write_f32_slice(w, &[blk.alpha_logit])?;
                    }
                }
            }
            self.head.write_cbin(w)
        };

        write_payload(dst).map_err(|e| format!("failed to write dense .cbin payload: {e}"))?;
        let written_payload = (dst.len() - start_len - CBIN_DENSE_HEADER_BYTES) as u64;
        if written_payload != payload_len {
            return Err(format!(
                "internal dense .cbin payload mismatch: wrote {written_payload}, expected {payload_len}"
            ));
        }
        Ok(())
    }

    /// Writes this model to disk in `.cbin` (`CDNS` v1) format with explicit flush.
    pub fn save_cbin(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut bytes = Vec::new();
        self.write_cbin(&mut bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&bytes)?;
        writer.flush()
    }

    /// Parses and validates a `.cbin` (`CDNS` v1) byte buffer into a ready-to-run [`CpuDenseNet`].
    pub fn from_cbin_bytes(
        bytes: &[u8],
        expected_schema_hash: Option<u64>,
    ) -> Result<Self, String> {
        let hdr = parse_dense_cbin_header(bytes)?;
        if let Some(expected) = expected_schema_hash
            && hdr.config.schema_hash != expected
        {
            return Err(format!(
                "dense .cbin schema_hash mismatch: file=0x{:016x}, expected=0x{expected:016x}",
                hdr.config.schema_hash
            ));
        }
        let expected_total = (CBIN_DENSE_HEADER_BYTES as u64)
            .checked_add(hdr.payload_len)
            .ok_or_else(|| "dense .cbin total byte length overflow".to_string())?;
        if (bytes.len() as u64) != expected_total {
            return Err(format!(
                "dense .cbin byte length mismatch: actual={}, expected={expected_total}",
                bytes.len()
            ));
        }

        let cfg = hdr.config;
        let q = hdr.quant_mode;
        let mut cursor = Cursor::new(&bytes[CBIN_DENSE_HEADER_BYTES..]);

        let body = match cfg.arch {
            DenseArch::MlpGelu => {
                let mut layers = Vec::with_capacity(cfg.blocks);
                for b_idx in 0..cfg.blocks {
                    let d_in = if b_idx == 0 {
                        cfg.input_dim
                    } else {
                        cfg.hidden_dim
                    };
                    layers.push(BodyLinear::read_cbin(&mut cursor, q, d_in, cfg.hidden_dim)?);
                }
                CpuDenseBody::MlpGelu { layers }
            }
            DenseArch::SimBaFilm => {
                let h = cfg.hidden_dim;
                let wide = h * 2;
                let in_proj = BodyLinear::read_cbin(&mut cursor, q, cfg.input_dim, h)?;
                let film_linear = if cfg.cond_dim > 0 {
                    Some(PackedFp32Linear::read_cbin(&mut cursor, cfg.cond_dim, wide)?)
                } else {
                    None
                };
                let mut blocks = Vec::with_capacity(cfg.blocks);
                for _ in 0..cfg.blocks {
                    let norm = CpuLayerNorm::read_cbin(&mut cursor, h)?;
                    let fc1 = BodyLinear::read_cbin(&mut cursor, q, h, wide)?;
                    let fc2 = BodyLinear::read_cbin(&mut cursor, q, wide, h)?;
                    blocks.push(CpuSimBaBlock { norm, fc1, fc2 });
                }
                let final_norm = CpuLayerNorm::read_cbin(&mut cursor, h)?;
                CpuDenseBody::SimBaFilm(Box::new(SimBaFilmBody {
                    in_proj,
                    film_linear,
                    blocks,
                    final_norm,
                }))
            }
            DenseArch::SimBaV2 => {
                let h = cfg.hidden_dim;
                let wide = h * 2;
                let c_shift = read_finite_f32_vec(&mut cursor, 1)?[0];
                let c_anchor_proj = read_finite_f32_vec(&mut cursor, h)?.into_boxed_slice();
                let in_proj = BodyLinear::read_cbin(&mut cursor, q, cfg.input_dim, h)?;
                let film_linear = if cfg.cond_dim > 0 {
                    Some(PackedFp32Linear::read_cbin(&mut cursor, cfg.cond_dim, wide)?)
                } else {
                    None
                };
                let mut blocks = Vec::with_capacity(cfg.blocks);
                for _ in 0..cfg.blocks {
                    let fc1 = BodyLinear::read_cbin(&mut cursor, q, h, wide)?;
                    let fc2 = BodyLinear::read_cbin(&mut cursor, q, wide, h)?;
                    let alpha_logit = read_finite_f32_vec(&mut cursor, 1)?[0];
                    blocks.push(CpuSimBaV2Block {
                        fc1,
                        fc2,
                        alpha_logit,
                    });
                }
                CpuDenseBody::SimBaV2(Box::new(SimBaV2Body {
                    c_shift,
                    c_anchor_proj,
                    in_proj,
                    film_linear,
                    blocks,
                }))
            }
        };

        let head = PackedFp32Linear::read_cbin(&mut cursor, cfg.hidden_dim, cfg.output_dim)?;
        if cursor.position() != hdr.payload_len {
            return Err(format!(
                "dense .cbin payload cursor mismatch: consumed={}, expected={}",
                cursor.position(),
                hdr.payload_len
            ));
        }

        Ok(Self {
            config: cfg,
            quant_mode: q,
            activation: hdr.activation(),
            body,
            head,
            fp32_tier: active_tier(),
            backend: active_vnni_backend(),
        })
    }

    /// Loads and validates a `.cbin` (`CDNS` v1) file from disk.
    pub fn load_cbin(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("failed to read dense .cbin: {e}"))?;
        Self::from_cbin_bytes(&bytes, expected_schema_hash)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn supported_backends() -> Vec<VnniBackend> {
        let mut out = vec![VnniBackend::Scalar];
        if has_avx2_u7() {
            out.push(VnniBackend::Avx2);
        }
        if has_avx_vnni() {
            out.push(VnniBackend::AvxVnni);
        }
        if has_avx512_vnni() {
            out.push(VnniBackend::Avx512Vnni);
        }
        out
    }

    fn gen_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
            .collect()
    }

    fn mae_and_cos(a: &[f32], b: &[f32]) -> (f32, f32) {
        assert_eq!(a.len(), b.len());
        let mut sum_abs = 0.0f64;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            sum_abs += (xf - yf).abs();
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let mae = (sum_abs / a.len().max(1) as f64) as f32;
        let cos = if na > 0.0 && nb > 0.0 {
            (dot / (na.sqrt() * nb.sqrt())) as f32
        } else {
            1.0
        };
        (mae, cos)
    }

    #[test]
    fn dense_config_validation_and_schema_hash() {
        let h1 = DenseConfig::compute_schema_hash("codedungeon_motion_residual", 1);
        let h2 = DenseConfig::compute_schema_hash("codedungeon_motion_residual", 1);
        let h3 = DenseConfig::compute_schema_hash("codedungeon_motion_residual", 2);
        let h4 = DenseConfig::compute_schema_hash("itemforge_recipe_mlp", 1);
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
        assert_ne!(h1, h4);

        let valid_mlp = DenseConfig {
            arch: DenseArch::MlpGelu,
            input_dim: 768,
            hidden_dim: 1344,
            output_dim: 32,
            cond_dim: 0,
            blocks: 1,
            schema_hash: h4,
        };
        valid_mlp.validate().expect("valid ItemForge MLP");
        assert_eq!(
            valid_mlp.param_count(),
            768 * 1344 + 1344 + 1344 * 32 + 32
        );

        let mut bad = valid_mlp;
        bad.input_dim = 0;
        assert!(bad.validate().is_err());

        bad = valid_mlp;
        bad.blocks = 0;
        assert!(bad.validate().is_err());

        bad = valid_mlp;
        bad.cond_dim = 16;
        assert!(bad.validate().is_err());

        bad = DenseConfig {
            arch: DenseArch::SimBaFilm,
            input_dim: 1 << 30,
            hidden_dim: 1 << 30,
            output_dim: 48,
            cond_dim: 16,
            blocks: 2,
            schema_hash: h1,
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn dense_cpu_parity_mlp_and_simba_film_all_backends_and_shapes() {
        let configs = [
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 768,
                hidden_dim: 1344,
                output_dim: 32,
                cond_dim: 0,
                blocks: 1,
                schema_hash: DenseConfig::compute_schema_hash("itemforge", 1),
            },
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 64,
                hidden_dim: 48,
                output_dim: 12,
                cond_dim: 0,
                blocks: 3,
                schema_hash: DenseConfig::compute_schema_hash("mlp_deep", 1),
            },
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 13,
                hidden_dim: 19,
                output_dim: 7,
                cond_dim: 0,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("mlp_odd", 1),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 96,
                hidden_dim: 64,
                output_dim: 48,
                cond_dim: 16,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("cd_64x2", 1),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 96,
                hidden_dim: 128,
                output_dim: 48,
                cond_dim: 16,
                blocks: 3,
                schema_hash: DenseConfig::compute_schema_hash("cd_128x3", 1),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 96,
                hidden_dim: 64,
                output_dim: 48,
                cond_dim: 0,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("cd_nocond", 1),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 17,
                hidden_dim: 19,
                output_dim: 11,
                cond_dim: 5,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("simba_odd", 1),
            },
        ];

        let backends = supported_backends();
        let mut rng = SplitMix64::new(36_001);

        for (idx, cfg) in configs.iter().enumerate() {
            let fp32 = CpuDenseNet::deterministic_init(*cfg, DenseQuantMode::Fp32, 3600 + idx as u64)
                .expect("fp32 init");
            let flat = fp32.to_fp32_weights().expect("unpack fp32");
            let w8 = CpuDenseNet::from_fp32_weights(*cfg, DenseQuantMode::W8, &flat).expect("w8");
            let w4 =
                CpuDenseNet::from_fp32_weights(*cfg, DenseQuantMode::W4Group32, &flat).expect("w4");

            let fp32_scalar = fp32.clone().with_fp32_tier(SimdTier::Scalar);
            let mut sc_fp = fp32.scratch(64);
            let mut sc_w8 = w8.scratch(64);
            let mut sc_w4 = w4.scratch(64);

            for &rows in &[0usize, 1, 7, 64] {
                let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.0);
                let cond_vec = if cfg.cond_dim > 0 {
                    Some(gen_vec(&mut rng, rows * cfg.cond_dim, 1.0))
                } else {
                    None
                };
                let cond = cond_vec.as_deref();

                let mut out_fp = vec![0.0f32; rows * cfg.output_dim];
                let mut out_scalar = vec![0.0f32; rows * cfg.output_dim];
                fp32.forward_into(&x, cond, rows, &mut sc_fp, &mut out_fp)
                    .expect("fp32 fwd");
                fp32_scalar
                    .forward_into(&x, cond, rows, &mut sc_fp, &mut out_scalar)
                    .expect("scalar fwd");

                for (a, b) in out_fp.iter().zip(out_scalar.iter()) {
                    assert!(a.is_finite());
                    assert!(
                        (a - b).abs() < 1e-5,
                        "FP32 tier drift on cfg[{idx}] rows={rows}: {a} vs {b}"
                    );
                }

                // 0-ULP bit-exact parity across all VnniBackends for W8 and W4Group32.
                for (qname, net, sc) in [("W8", &w8, &mut sc_w8), ("W4", &w4, &mut sc_w4)] {
                    let ref_net = net.clone().with_backend(VnniBackend::Scalar);
                    let mut ref_out = vec![0.0f32; rows * cfg.output_dim];
                    ref_net
                        .forward_into(&x, cond, rows, sc, &mut ref_out)
                        .expect("ref quant fwd");
                    for &be in &backends {
                        let bnet = net.clone().with_backend(be);
                        let mut bout = vec![0.0f32; rows * cfg.output_dim];
                        bnet.forward_into(&x, cond, rows, sc, &mut bout)
                            .expect("backend quant fwd");
                        for i in 0..bout.len() {
                            assert_eq!(
                                bout[i].to_bits(),
                                ref_out[i].to_bits(),
                                "{qname} 0-ULP mismatch on cfg[{idx}] rows={rows} backend={be:?} idx={i}: {} vs {}",
                                bout[i],
                                ref_out[i]
                            );
                        }
                    }
                }
            }

            // Input validation checks.
            let small_x = vec![0.0f32; cfg.input_dim];
            let mut small_out = vec![0.0f32; cfg.output_dim];
            assert!(
                fp32.forward_into(&small_x, None, 65, &mut sc_fp, &mut small_out)
                    .is_err()
            );
            if cfg.cond_dim > 0 {
                assert!(
                    fp32.forward_into(&small_x, None, 1, &mut sc_fp, &mut small_out)
                        .is_err()
                );
            } else {
                let dummy = [0.0f32; 4];
                assert!(
                    fp32.forward_into(&small_x, Some(&dummy), 1, &mut sc_fp, &mut small_out)
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn dense_cbin_roundtrip_and_corruption_rejection() {
        let cfgs = [
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 47,
                hidden_dim: 64,
                output_dim: 13,
                cond_dim: 0,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("cbin_mlp", 3),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 35,
                hidden_dim: 32,
                output_dim: 17,
                cond_dim: 9,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("cbin_simba", 7),
            },
        ];

        let mut rng = SplitMix64::new(36_002);
        for (ci, cfg) in cfgs.iter().enumerate() {
            let x = gen_vec(&mut rng, 5 * cfg.input_dim, 1.0);
            let cond_vec = if cfg.cond_dim > 0 {
                Some(gen_vec(&mut rng, 5 * cfg.cond_dim, 1.0))
            } else {
                None
            };
            let cond = cond_vec.as_deref();

            for q in [
                DenseQuantMode::Fp32,
                DenseQuantMode::W8,
                DenseQuantMode::W4Group32,
            ] {
                let net = CpuDenseNet::deterministic_init(*cfg, q, 7000 + ci as u64).expect("init");
                let mut bytes = Vec::new();
                net.write_cbin(&mut bytes).expect("write_cbin");
                let hdr = parse_dense_cbin_header(&bytes).expect("parse header");
                assert_eq!(hdr.version, CBIN_DENSE_VERSION);
                assert_eq!(hdr.quant_mode, q);
                assert_eq!(hdr.flags, 0);
                assert_eq!(hdr.config, *cfg);
                assert_eq!(
                    bytes.len() as u64,
                    CBIN_DENSE_HEADER_BYTES as u64 + hdr.payload_len
                );

                let reloaded =
                    CpuDenseNet::from_cbin_bytes(&bytes, Some(cfg.schema_hash)).expect("reload");
                let mut bytes2 = Vec::new();
                reloaded.write_cbin(&mut bytes2).expect("rewrite");
                assert_eq!(bytes, bytes2, "cbin bytes must roundtrip bit-identically");

                let mut sc = net.scratch(5);
                let mut out1 = vec![0.0f32; 5 * cfg.output_dim];
                let mut out2 = vec![0.0f32; 5 * cfg.output_dim];
                net.forward_into(&x, cond, 5, &mut sc, &mut out1).unwrap();
                reloaded
                    .forward_into(&x, cond, 5, &mut sc, &mut out2)
                    .unwrap();
                for (a, b) in out1.iter().zip(out2.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "roundtrip output must be bit-exact");
                }

                // Disk save/load + header read.
                let path = std::env::temp_dir()
                    .join(format!("cortex_dense_rt_{ci}_{}.cbin", q.to_u8()));
                net.save_cbin(&path).expect("save_cbin");
                let disk_hdr = read_dense_cbin_header(&path).expect("read header");
                assert_eq!(disk_hdr, hdr);
                let disk_net =
                    CpuDenseNet::load_cbin(&path, Some(cfg.schema_hash)).expect("load_cbin");
                let mut out3 = vec![0.0f32; 5 * cfg.output_dim];
                disk_net
                    .forward_into(&x, cond, 5, &mut sc, &mut out3)
                    .unwrap();
                assert_eq!(out1, out3);
                let _ = std::fs::remove_file(&path);

                // Rejection: schema_hash mismatch.
                assert!(CpuDenseNet::from_cbin_bytes(&bytes, Some(cfg.schema_hash ^ 1)).is_err());

                // Rejection: corrupted magic.
                let mut bad = bytes.clone();
                bad[0] = b'X';
                assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());

                // Rejection: bad version.
                let mut bad = bytes.clone();
                bad[4..8].copy_from_slice(&2u32.to_le_bytes());
                assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());

                // Rejection: invalid arch & quant_mode.
                let mut bad = bytes.clone();
                bad[8] = 9;
                assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());
                let mut bad = bytes.clone();
                bad[9] = 9;
                assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());

                // Rejection: unknown non-zero flags.
                let mut bad = bytes.clone();
                bad[10..12].copy_from_slice(&1u16.to_le_bytes());
                assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());

                // Rejection: trailing bytes & truncated payload.
                let mut bad = bytes.clone();
                bad.push(0);
                assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());
                let bad_trunc = &bytes[..bytes.len() - 1];
                assert!(CpuDenseNet::from_cbin_bytes(bad_trunc, None).is_err());
                assert!(CpuDenseNet::from_cbin_bytes(&bytes[..16], None).is_err());

                // Rejection: payload_len mismatch in header.
                let mut bad = bytes.clone();
                bad[40..48].copy_from_slice(&(hdr.payload_len + 4).to_le_bytes());
                assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());

                // Rejection: non-finite weights/scales in payload.
                match q {
                    DenseQuantMode::Fp32 => {
                        let mut bad = bytes.clone();
                        bad[CBIN_DENSE_HEADER_BYTES..CBIN_DENSE_HEADER_BYTES + 4]
                            .copy_from_slice(&f32::NAN.to_le_bytes());
                        assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());
                    }
                    DenseQuantMode::W8 => {
                        // First 4 payload bytes are the first W8 scale f32.
                        let mut bad = bytes.clone();
                        bad[CBIN_DENSE_HEADER_BYTES..CBIN_DENSE_HEADER_BYTES + 4]
                            .copy_from_slice(&f32::INFINITY.to_le_bytes());
                        assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());
                    }
                    DenseQuantMode::W4Group32 => {
                        // First 2 payload bytes are the first f16 group scale: 0x7C00 = +Inf, 0x7E00 = NaN.
                        for bad_f16 in [0x7C00u16, 0x7E00u16, 0xFC00u16] {
                            let mut bad = bytes.clone();
                            bad[CBIN_DENSE_HEADER_BYTES..CBIN_DENSE_HEADER_BYTES + 2]
                                .copy_from_slice(&bad_f16.to_le_bytes());
                            assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());
                        }
                        // Invalid nibble (> 14, e.g. 0xFF) right after the first matrix's f16 scales.
                        let first_scales_bytes = cfg.hidden_dim * cfg.input_dim.div_ceil(32) * 2;
                        let mut bad = bytes.clone();
                        bad[CBIN_DENSE_HEADER_BYTES + first_scales_bytes] = 0xFF;
                        assert!(CpuDenseNet::from_cbin_bytes(&bad, None).is_err());
                    }
                }
            }
        }

        // Rejection of non-finite FP32 weights & W4Group32 FP16 scale overflow on construction.
        let cfg = cfgs[0];
        let mut flat = vec![0.1f32; cfg.param_count()];
        flat[0] = f32::NAN;
        assert!(CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::Fp32, &flat).is_err());
        flat[0] = 500_000.0; // max_abs / 7 = 71,428 > FP16 max (65,504) -> +Inf in f16!
        assert!(CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::W4Group32, &flat).is_err());
    }

    #[ignore]
    #[test]
    fn wave36c_dense_factory_bench() {
        let mut rng = SplitMix64::new(36_2026);
        eprintln!(
            "[Wave 36C Dense Factory Zen-5 Bench] fp32_tier={:?} vnni_backend={:?}",
            active_tier(),
            active_vnni_backend()
        );

        // 1. CodeDungeon SimBaFilmNet shapes (B=1 and B=64).
        let cd_configs = [
            (
                "CD_SimBaFilm_96x64x48_c16_b2",
                DenseConfig {
                    arch: DenseArch::SimBaFilm,
                    input_dim: 96,
                    hidden_dim: 64,
                    output_dim: 48,
                    cond_dim: 16,
                    blocks: 2,
                    schema_hash: DenseConfig::compute_schema_hash("cd_motion", 1),
                },
            ),
            (
                "CD_SimBaFilm_96x128x48_c16_b3",
                DenseConfig {
                    arch: DenseArch::SimBaFilm,
                    input_dim: 96,
                    hidden_dim: 128,
                    output_dim: 48,
                    cond_dim: 16,
                    blocks: 3,
                    schema_hash: DenseConfig::compute_schema_hash("cd_motion", 2),
                },
            ),
        ];

        for (name, cfg) in cd_configs {
            let fp32 =
                CpuDenseNet::deterministic_init(cfg, DenseQuantMode::Fp32, 36_100).unwrap();
            let flat = fp32.to_fp32_weights().unwrap();
            let w8 = CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::W8, &flat).unwrap();
            let w4 =
                CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::W4Group32, &flat).unwrap();

            for &rows in &[1usize, 64] {
                let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.0);
                let cond = gen_vec(&mut rng, rows * cfg.cond_dim, 1.0);
                let mut sc_fp = fp32.scratch(rows);
                let mut ref_out = vec![0.0f32; rows * cfg.output_dim];
                fp32.forward_into(&x, Some(&cond), rows, &mut sc_fp, &mut ref_out)
                    .unwrap();

                let iters = if rows == 1 { 4000 } else { 400 };
                for (qname, net) in [("FP32", &fp32), ("W8", &w8), ("W4G32", &w4)] {
                    let mut sc = net.scratch(rows);
                    let mut out = vec![0.0f32; rows * cfg.output_dim];
                    for _ in 0..50 {
                        net.forward_into(
                            black_box(&x),
                            Some(black_box(&cond)),
                            rows,
                            &mut sc,
                            black_box(&mut out),
                        )
                        .unwrap();
                    }
                    let mut samples_us = Vec::with_capacity(41);
                    let inner = (iters / 40).max(1);
                    for _ in 0..41 {
                        let t0 = Instant::now();
                        for _ in 0..inner {
                            net.forward_into(
                                black_box(&x),
                                Some(black_box(&cond)),
                                rows,
                                &mut sc,
                                black_box(&mut out),
                            )
                            .unwrap();
                        }
                        samples_us.push(t0.elapsed().as_secs_f64() * 1e6 / inner as f64);
                    }
                    samples_us.sort_by(f64::total_cmp);
                    let p50 = samples_us[samples_us.len() / 2];
                    let p95 = samples_us[(samples_us.len() * 95) / 100];
                    let us_per_unit = p50 / rows as f64;
                    let ms_64 = us_per_unit * 64.0 / 1000.0;
                    let (mae, cos) = mae_and_cos(&ref_out, &out);
                    let mut cbin = Vec::new();
                    net.write_cbin(&mut cbin).unwrap();
                    eprintln!(
                        "{name} B={rows:2} {qname:5} | p50={p50:7.3}us p95={p95:7.3}us | {us_per_unit:6.3}us/u | 64u={ms_64:6.4}ms | ram={:7}B cbin={:7}B | mae={mae:.5} cos={cos:.5}",
                        net.ram_bytes(),
                        cbin.len()
                    );
                }
            }
        }

        // 2. ItemForge DenseMlp shape (768->1344->32, B=1 and B=16).
        let if_cfg = DenseConfig {
            arch: DenseArch::MlpGelu,
            input_dim: 768,
            hidden_dim: 1344,
            output_dim: 32,
            cond_dim: 0,
            blocks: 1,
            schema_hash: DenseConfig::compute_schema_hash("itemforge_recipe", 1),
        };
        let fp32 = CpuDenseNet::deterministic_init(if_cfg, DenseQuantMode::Fp32, 36_200).unwrap();
        let flat = fp32.to_fp32_weights().unwrap();
        let w8 = CpuDenseNet::from_fp32_weights(if_cfg, DenseQuantMode::W8, &flat).unwrap();
        let w4 = CpuDenseNet::from_fp32_weights(if_cfg, DenseQuantMode::W4Group32, &flat).unwrap();

        for &rows in &[1usize, 16] {
            let x = gen_vec(&mut rng, rows * if_cfg.input_dim, 1.0);
            let mut sc_fp = fp32.scratch(rows);
            let mut ref_out = vec![0.0f32; rows * if_cfg.output_dim];
            fp32.forward_into(&x, None, rows, &mut sc_fp, &mut ref_out)
                .unwrap();

            let iters = if rows == 1 { 2000 } else { 400 };
            for (qname, net) in [("FP32", &fp32), ("W8", &w8), ("W4G32", &w4)] {
                let mut sc = net.scratch(rows);
                let mut out = vec![0.0f32; rows * if_cfg.output_dim];
                for _ in 0..50 {
                    net.forward_into(black_box(&x), None, rows, &mut sc, black_box(&mut out))
                        .unwrap();
                }
                let mut samples_us = Vec::with_capacity(41);
                let inner = (iters / 40).max(1);
                for _ in 0..41 {
                    let t0 = Instant::now();
                    for _ in 0..inner {
                        net.forward_into(black_box(&x), None, rows, &mut sc, black_box(&mut out))
                            .unwrap();
                    }
                    samples_us.push(t0.elapsed().as_secs_f64() * 1e6 / inner as f64);
                }
                samples_us.sort_by(f64::total_cmp);
                let p50 = samples_us[samples_us.len() / 2];
                let p95 = samples_us[(samples_us.len() * 95) / 100];
                let (mae, cos) = mae_and_cos(&ref_out, &out);
                let mut cbin = Vec::new();
                net.write_cbin(&mut cbin).unwrap();
                eprintln!(
                    "ItemForge_Mlp_768x1344x32 B={rows:2} {qname:5} | p50={p50:7.3}us p95={p95:7.3}us | ram={:7}B cbin={:7}B | mae={mae:.5} cos={cos:.5}",
                    net.ram_bytes(),
                    cbin.len()
                );
            }
        }
    }

    fn supported_tiers() -> Vec<SimdTier> {
        let mut out = vec![SimdTier::Scalar];
        match active_tier() {
            SimdTier::Avx512 => {
                out.push(SimdTier::Avx2);
                out.push(SimdTier::Avx512);
            }
            SimdTier::Avx2 => out.push(SimdTier::Avx2),
            SimdTier::Scalar => {}
        }
        out
    }

    /// Pre-Wave-38D unfused reference forward pass (exact copy_from_slice + inplace LN +
    /// unfused GELU + separate quantize) for 0-ULP old-vs-new parity & interleaved A/B timing.
    fn forward_into_unfused_ref(
        net: &CpuDenseNet,
        x: &[f32],
        cond: Option<&[f32]>,
        rows: usize,
        sc: &mut CpuDenseScratch,
        out: &mut [f32],
    ) {
        if rows == 0 {
            return;
        }
        let cfg = &net.config;
        let tier = net.fp32_tier;
        let backend = net.backend;
        let h = cfg.hidden_dim;
        let rh = rows * h;
        let need_x = rows * cfg.input_dim;
        let need_out = rows * cfg.output_dim;

        match &net.body {
            CpuDenseBody::MlpGelu { layers } => {
                layers[0].forward(
                    tier,
                    backend,
                    &x[..need_x],
                    rows,
                    &mut sc.quant,
                    &mut sc.buf_a[..rh],
                );
                gelu_inplace_any(tier, &mut sc.buf_a[..rh]);
                for layer in &layers[1..] {
                    layer.forward(
                        tier,
                        backend,
                        &sc.buf_a[..rh],
                        rows,
                        &mut sc.quant,
                        &mut sc.buf_b[..rh],
                    );
                    gelu_inplace_any(tier, &mut sc.buf_b[..rh]);
                    core::mem::swap(&mut sc.buf_a, &mut sc.buf_b);
                }
                net.head
                    .forward(tier, &sc.buf_a[..rh], rows, &mut out[..need_out]);
            }
            CpuDenseBody::SimBaFilm(sb) => {
                let wide = h * 2;
                let rwide = rows * wide;
                sb.in_proj.forward(
                    tier,
                    backend,
                    &x[..need_x],
                    rows,
                    &mut sc.quant,
                    &mut sc.buf_a[..rh],
                );
                if let (Some(film_lin), Some(c)) = (&sb.film_linear, cond) {
                    let need_c = rows * cfg.cond_dim;
                    film_lin.forward(tier, &c[..need_c], rows, &mut sc.wide[..rwide]);
                    for r in 0..rows {
                        film_apply_row(
                            tier,
                            &mut sc.buf_a[r * h..(r + 1) * h],
                            &sc.wide[r * wide..(r + 1) * wide],
                        );
                    }
                }
                for blk in &sb.blocks {
                    sc.buf_b[..rh].copy_from_slice(&sc.buf_a[..rh]);
                    for r in 0..rows {
                        layer_norm_row_inplace(
                            tier,
                            &mut sc.buf_b[r * h..(r + 1) * h],
                            &blk.norm.gamma,
                            &blk.norm.beta,
                        );
                    }
                    blk.fc1.forward(
                        tier,
                        backend,
                        &sc.buf_b[..rh],
                        rows,
                        &mut sc.quant,
                        &mut sc.wide[..rwide],
                    );
                    gelu_inplace_any(tier, &mut sc.wide[..rwide]);
                    blk.fc2.forward_add_residual(
                        tier,
                        backend,
                        &sc.wide[..rwide],
                        rows,
                        &mut sc.quant,
                        &mut sc.buf_b[..rh],
                        &mut sc.buf_a[..rh],
                    );
                }
                for r in 0..rows {
                    layer_norm_row_inplace(
                        tier,
                        &mut sc.buf_a[r * h..(r + 1) * h],
                        &sb.final_norm.gamma,
                        &sb.final_norm.beta,
                    );
                }
                net.head
                    .forward(tier, &sc.buf_a[..rh], rows, &mut out[..need_out]);
            }
            CpuDenseBody::SimBaV2(_) => {
                net.forward_into(x, cond, rows, sc, out).unwrap();
            }
        }
    }

    #[test]
    fn wave38d_old_vs_new_bitwise_parity_all_tiers_backends_and_edges() {
        let cfgs = [
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 96,
                hidden_dim: 64,
                output_dim: 48,
                cond_dim: 16,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("w38d_cd64", 1),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 96,
                hidden_dim: 96,
                output_dim: 48,
                cond_dim: 16,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("w38d_cd96", 1),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 96,
                hidden_dim: 128,
                output_dim: 48,
                cond_dim: 16,
                blocks: 3,
                schema_hash: DenseConfig::compute_schema_hash("w38d_cd128", 1),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 64,
                hidden_dim: 192,
                output_dim: 32,
                cond_dim: 0,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("w38d_cd192", 1),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 48,
                hidden_dim: 48,
                output_dim: 16,
                cond_dim: 8,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("w38d_cd48", 1),
            },
            DenseConfig {
                arch: DenseArch::SimBaFilm,
                input_dim: 17,
                hidden_dim: 19,
                output_dim: 11,
                cond_dim: 5,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("w38d_odd", 1),
            },
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 64,
                hidden_dim: 64,
                output_dim: 16,
                cond_dim: 0,
                blocks: 3,
                schema_hash: DenseConfig::compute_schema_hash("w38d_mlp64", 1),
            },
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 96,
                hidden_dim: 128,
                output_dim: 32,
                cond_dim: 0,
                blocks: 3,
                schema_hash: DenseConfig::compute_schema_hash("w38d_mlp128", 1),
            },
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 64,
                hidden_dim: 256,
                output_dim: 16,
                cond_dim: 0,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("w38d_mlp256", 1),
            },
            DenseConfig {
                arch: DenseArch::MlpGelu,
                input_dim: 13,
                hidden_dim: 19,
                output_dim: 7,
                cond_dim: 0,
                blocks: 2,
                schema_hash: DenseConfig::compute_schema_hash("w38d_mlp_odd", 1),
            },
        ];

        let tiers = supported_tiers();
        let backends = supported_backends();
        let mut rng = SplitMix64::new(38_001);

        for (ci, cfg) in cfgs.iter().enumerate() {
            let fp32 = CpuDenseNet::deterministic_init(*cfg, DenseQuantMode::Fp32, 38_100 + ci as u64)
                .unwrap();
            let flat = fp32.to_fp32_weights().unwrap();
            let w8 = CpuDenseNet::from_fp32_weights(*cfg, DenseQuantMode::W8, &flat).unwrap();
            let w4 =
                CpuDenseNet::from_fp32_weights(*cfg, DenseQuantMode::W4Group32, &flat).unwrap();

            for &rows in &[0usize, 1, 4, 16] {
                let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.25);
                let cond_vec = (cfg.cond_dim > 0).then(|| gen_vec(&mut rng, rows * cfg.cond_dim, 1.0));
                let cond = cond_vec.as_deref();

                for (qname, base_net) in [("FP32", &fp32), ("W8", &w8), ("W4", &w4)] {
                    let mut sc_new = base_net.scratch(16);
                    let mut sc_old = base_net.scratch(16);

                    for &tier in &tiers {
                        let be_list: &[VnniBackend] = if qname == "FP32" {
                            &[VnniBackend::Scalar]
                        } else {
                            &backends
                        };
                        let mut scalar_ref_bits: Option<Vec<u32>> = None;
                        for &be in be_list {
                            let net = base_net.clone().with_fp32_tier(tier).with_backend(be);
                            let mut out_new = vec![0.0f32; rows * cfg.output_dim];
                            let mut out_old = vec![0.0f32; rows * cfg.output_dim];
                            net.forward_into(&x, cond, rows, &mut sc_new, &mut out_new)
                                .unwrap();
                            forward_into_unfused_ref(&net, &x, cond, rows, &mut sc_old, &mut out_old);

                            for i in 0..out_new.len() {
                                assert_eq!(
                                    out_new[i].to_bits(),
                                    out_old[i].to_bits(),
                                    "old vs new 0-ULP mismatch cfg[{ci}] {qname} tier={tier:?} be={be:?} rows={rows} idx={i}: new={} old={}",
                                    out_new[i],
                                    out_old[i]
                                );
                            }
                            if qname != "FP32" {
                                let bits: Vec<u32> = out_new.iter().map(|v| v.to_bits()).collect();
                                if let Some(ref ref_bits) = scalar_ref_bits {
                                    assert_eq!(
                                        &bits, ref_bits,
                                        "cross-backend 0-ULP mismatch cfg[{ci}] {qname} tier={tier:?} be={be:?} rows={rows}"
                                    );
                                } else {
                                    scalar_ref_bits = Some(bits);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Edge-case direct kernel parity: constant rows, negative zeros, 1e-12 threshold, NaN/Inf.
        let edge_dims = [19usize, 48, 64, 96, 128, 192, 256];
        for &d in &edge_dims {
            let mut rows_data: Vec<Vec<f32>> = vec![
                vec![0.0f32; d],
                vec![-0.0f32; d],
                vec![3.25f32; d],
                (0..d).map(|j| if j % 2 == 0 { -0.0f32 } else { 0.0f32 }).collect(),
                // Below 1e-12 range threshold
                (0..d).map(|j| 1.0 + (j as f32) * 1e-15).collect(),
                // Just above 1e-12 range threshold
                (0..d).map(|j| if j == 0 { 0.0 } else { 2e-12 }).collect(),
                // NaN & Inf edge cases
                {
                    let mut v = gen_vec(&mut rng, d, 1.0);
                    v[d / 2] = f32::NAN;
                    v
                },
                {
                    let mut v = gen_vec(&mut rng, d, 1.0);
                    v[0] = f32::INFINITY;
                    v
                },
                {
                    let mut v = gen_vec(&mut rng, d, 1.0);
                    v[d - 1] = f32::NEG_INFINITY;
                    v
                },
            ];
            let n = rows_data.len();
            let x_flat: Vec<f32> = rows_data.drain(..).flatten().collect();
            let gamma = vec![1.0f32; d];
            let beta = vec![0.0f32; d];
            let mut buf_out = vec![0.0f32; n * d];

            // Test LayerNorm -> u7 (W8) & LayerNorm -> u7 + neg_gsum (W4) vs unfused reference.
            let mut sc_fused = QuantLinearScratch::for_dims(n, d);
            let mut sc_old = QuantLinearScratch::for_dims(n, d);
            let w = gen_vec(&mut rng, d * 32, 0.2);
            let b = gen_vec(&mut rng, 32, 0.05);
            let l_w8 = QuantLinearW8::from_f32_row_major(&w, Some(&b), d, 32);
            let l_w4 = QuantLinearW4::from_f32_row_major(&w, Some(&b), d, 32);

            for &tier in &tiers {
                let mut ln_unfused = x_flat.clone();
                for r in 0..n {
                    layer_norm_row_inplace(
                        tier,
                        &mut ln_unfused[r * d..(r + 1) * d],
                        &gamma,
                        &beta,
                    );
                }

                let mut ref_w8_out = vec![0.0f32; n * 32];
                let mut ref_w4_out = vec![0.0f32; n * 32];
                l_w8.forward_with_backend(
                    &ln_unfused,
                    n,
                    &mut sc_old,
                    &mut ref_w8_out,
                    VnniBackend::Scalar,
                );
                l_w4.forward_with_backend(
                    &ln_unfused,
                    n,
                    &mut sc_old,
                    &mut ref_w4_out,
                    VnniBackend::Scalar,
                );

                for &be in &backends {
                    sc_fused.layer_norm_quantize_w8_with_backend(
                        tier,
                        be,
                        &x_flat,
                        &gamma,
                        &beta,
                        n,
                        d,
                        &mut buf_out,
                    );
                    let mut got_w8 = vec![0.0f32; n * 32];
                    l_w8.forward_prequant_with_backend(n, &sc_fused, &mut got_w8, be);
                    for i in 0..got_w8.len() {
                        assert_eq!(
                            got_w8[i].to_bits(),
                            ref_w8_out[i].to_bits(),
                            "LN->W8 edge mismatch d={d} tier={tier:?} be={be:?} idx={i}: {} vs {}",
                            got_w8[i],
                            ref_w8_out[i]
                        );
                    }

                    sc_fused.layer_norm_quantize_w4_with_backend(
                        tier,
                        be,
                        &x_flat,
                        &gamma,
                        &beta,
                        n,
                        d,
                        &mut buf_out,
                    );
                    let mut got_w4 = vec![0.0f32; n * 32];
                    l_w4.forward_prequant_with_backend(n, &sc_fused, &mut got_w4, be);
                    for i in 0..got_w4.len() {
                        assert_eq!(
                            got_w4[i].to_bits(),
                            ref_w4_out[i].to_bits(),
                            "LN->W4 edge mismatch d={d} tier={tier:?} be={be:?} idx={i}: {} vs {}",
                            got_w4[i],
                            ref_w4_out[i]
                        );
                    }
                }
            }
        }
    }

    #[ignore]
    #[test]
    fn wave38d_dense_fuse_ab_bench() {
        let mut rng = SplitMix64::new(38_2026);
        eprintln!(
            "[Wave 38D Zen-5 Interleaved A/B Bench] fp32_tier={:?} vnni_backend={:?}",
            active_tier(),
            active_vnni_backend()
        );

        let pct = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };

        // 1. CodeDungeon SimBaFilm 96->64->48 (b=2) and 96->128->48 (b=3), B=1,4,16,64 (1T) + D1 vs D1+D2 ablation.
        let cd_configs = [
            (
                "SimBa_96x64x48_b2",
                DenseConfig {
                    arch: DenseArch::SimBaFilm,
                    input_dim: 96,
                    hidden_dim: 64,
                    output_dim: 48,
                    cond_dim: 16,
                    blocks: 2,
                    schema_hash: DenseConfig::compute_schema_hash("cd_motion", 1),
                },
            ),
            (
                "SimBa_96x128x48_b3",
                DenseConfig {
                    arch: DenseArch::SimBaFilm,
                    input_dim: 96,
                    hidden_dim: 128,
                    output_dim: 48,
                    cond_dim: 16,
                    blocks: 3,
                    schema_hash: DenseConfig::compute_schema_hash("cd_motion", 2),
                },
            ),
        ];

        for (name, cfg) in cd_configs {
            let fp32 = CpuDenseNet::deterministic_init(cfg, DenseQuantMode::Fp32, 38_100).unwrap();
            let flat = fp32.to_fp32_weights().unwrap();
            let w8 = CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::W8, &flat).unwrap();
            let w4 =
                CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::W4Group32, &flat).unwrap();

            for &rows in &[1usize, 4, 16, 64] {
                let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.0);
                let cond = gen_vec(&mut rng, rows * cfg.cond_dim, 1.0);
                let inner = match rows {
                    1 => 200,
                    4 => 100,
                    16 => 40,
                    _ => 15,
                };
                let samples = 41usize;

                for (qname, net) in [("FP32", &fp32), ("W8", &w8), ("W4G32", &w4)] {
                    let mut sc_old = net.scratch(rows);
                    let mut sc_new = net.scratch(rows);
                    let mut out_old = vec![0.0f32; rows * cfg.output_dim];
                    let mut out_new = vec![0.0f32; rows * cfg.output_dim];

                    for _ in 0..32 {
                        forward_into_unfused_ref(
                            net,
                            black_box(&x),
                            Some(black_box(&cond)),
                            rows,
                            &mut sc_old,
                            black_box(&mut out_old),
                        );
                        net.forward_into(
                            black_box(&x),
                            Some(black_box(&cond)),
                            rows,
                            &mut sc_new,
                            black_box(&mut out_new),
                        )
                        .unwrap();
                    }
                    assert_eq!(
                        out_new.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        out_old.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );

                    let mut t_old = Vec::with_capacity(samples);
                    let mut t_new = Vec::with_capacity(samples);
                    for _ in 0..samples {
                        let t0 = Instant::now();
                        for _ in 0..inner {
                            forward_into_unfused_ref(
                                net,
                                black_box(&x),
                                Some(black_box(&cond)),
                                rows,
                                &mut sc_old,
                                black_box(&mut out_old),
                            );
                        }
                        t_old.push(t0.elapsed().as_secs_f64() * 1e6 / inner as f64);

                        let t1 = Instant::now();
                        for _ in 0..inner {
                            net.forward_into(
                                black_box(&x),
                                Some(black_box(&cond)),
                                rows,
                                &mut sc_new,
                                black_box(&mut out_new),
                            )
                            .unwrap();
                        }
                        t_new.push(t1.elapsed().as_secs_f64() * 1e6 / inner as f64);
                    }
                    let p_old = pct(&mut t_old);
                    let p_new = pct(&mut t_new);
                    eprintln!(
                        "1T {name:18} B={rows:2} {qname:5} | old={p_old:7.3}us new={p_new:7.3}us ({:.3}x)",
                        p_old / p_new,
                    );
                }
            }

            // 16T throughput scaling on B=16 and B=64 (independent scratch per thread, shared model).
            let threads = 16usize;
            for &rows in &[16usize, 64] {
                let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.0);
                let cond = gen_vec(&mut rng, rows * cfg.cond_dim, 1.0);
                let iters_per_thread = if rows == 16 { 400 } else { 150 };
                let samples = 9usize;

                for (qname, net) in [("FP32", &fp32), ("W8", &w8), ("W4G32", &w4)] {
                    let mut t_old = Vec::with_capacity(samples);
                    let mut t_new = Vec::with_capacity(samples);
                    for _ in 0..samples {
                        let t0 = Instant::now();
                        std::thread::scope(|s| {
                            for _ in 0..threads {
                                s.spawn(|| {
                                    let mut sc = net.scratch(rows);
                                    let mut out = vec![0.0f32; rows * cfg.output_dim];
                                    for _ in 0..iters_per_thread {
                                        forward_into_unfused_ref(
                                            net,
                                            black_box(&x),
                                            Some(black_box(&cond)),
                                            rows,
                                            &mut sc,
                                            black_box(&mut out),
                                        );
                                    }
                                });
                            }
                        });
                        t_old.push(
                            t0.elapsed().as_secs_f64() * 1e6
                                / (threads * iters_per_thread) as f64,
                        );

                        let t1 = Instant::now();
                        std::thread::scope(|s| {
                            for _ in 0..threads {
                                s.spawn(|| {
                                    let mut sc = net.scratch(rows);
                                    let mut out = vec![0.0f32; rows * cfg.output_dim];
                                    for _ in 0..iters_per_thread {
                                        net.forward_into(
                                            black_box(&x),
                                            Some(black_box(&cond)),
                                            rows,
                                            &mut sc,
                                            black_box(&mut out),
                                        )
                                        .unwrap();
                                    }
                                });
                            }
                        });
                        t_new.push(
                            t1.elapsed().as_secs_f64() * 1e6
                                / (threads * iters_per_thread) as f64,
                        );
                    }
                    let p_old = pct(&mut t_old);
                    let p_new = pct(&mut t_new);
                    eprintln!(
                        "16T {name:17} B={rows:2} {qname:5} | old={p_old:7.3}us/call new={p_new:7.3}us/call ({:.3}x)",
                        p_old / p_new
                    );
                }
            }
        }

        // 2. ItemForge DenseMlp 768->1344->32 (b=1) and DeepMlp 96->128->48 (b=3), B=1 and B=16.
        let mlp_configs = [
            (
                "ItemForge_768x1344",
                DenseConfig {
                    arch: DenseArch::MlpGelu,
                    input_dim: 768,
                    hidden_dim: 1344,
                    output_dim: 32,
                    cond_dim: 0,
                    blocks: 1,
                    schema_hash: DenseConfig::compute_schema_hash("itemforge_recipe", 1),
                },
            ),
            (
                "DeepMlp_96x128_b3",
                DenseConfig {
                    arch: DenseArch::MlpGelu,
                    input_dim: 96,
                    hidden_dim: 128,
                    output_dim: 48,
                    cond_dim: 0,
                    blocks: 3,
                    schema_hash: DenseConfig::compute_schema_hash("deep_mlp", 1),
                },
            ),
        ];

        for (name, cfg) in mlp_configs {
            let fp32 = CpuDenseNet::deterministic_init(cfg, DenseQuantMode::Fp32, 38_200).unwrap();
            let flat = fp32.to_fp32_weights().unwrap();
            let w8 = CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::W8, &flat).unwrap();
            let w4 =
                CpuDenseNet::from_fp32_weights(cfg, DenseQuantMode::W4Group32, &flat).unwrap();

            for &rows in &[1usize, 16] {
                let x = gen_vec(&mut rng, rows * cfg.input_dim, 1.0);
                let inner = if cfg.hidden_dim > 512 {
                    if rows == 1 { 40 } else { 10 }
                } else if rows == 1 {
                    200
                } else {
                    40
                };
                let samples = 41usize;

                for (qname, net) in [("FP32", &fp32), ("W8", &w8), ("W4G32", &w4)] {
                    let mut sc_old = net.scratch(rows);
                    let mut sc_new = net.scratch(rows);
                    let mut out_old = vec![0.0f32; rows * cfg.output_dim];
                    let mut out_new = vec![0.0f32; rows * cfg.output_dim];
                    for _ in 0..20 {
                        forward_into_unfused_ref(
                            net,
                            black_box(&x),
                            None,
                            rows,
                            &mut sc_old,
                            black_box(&mut out_old),
                        );
                        net.forward_into(
                            black_box(&x),
                            None,
                            rows,
                            &mut sc_new,
                            black_box(&mut out_new),
                        )
                        .unwrap();
                    }
                    assert_eq!(
                        out_new.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        out_old.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );

                    let mut t_old = Vec::with_capacity(samples);
                    let mut t_new = Vec::with_capacity(samples);
                    for _ in 0..samples {
                        let t0 = Instant::now();
                        for _ in 0..inner {
                            forward_into_unfused_ref(
                                net,
                                black_box(&x),
                                None,
                                rows,
                                &mut sc_old,
                                black_box(&mut out_old),
                            );
                        }
                        t_old.push(t0.elapsed().as_secs_f64() * 1e6 / inner as f64);

                        let t1 = Instant::now();
                        for _ in 0..inner {
                            net.forward_into(
                                black_box(&x),
                                None,
                                rows,
                                &mut sc_new,
                                black_box(&mut out_new),
                            )
                            .unwrap();
                        }
                        t_new.push(t1.elapsed().as_secs_f64() * 1e6 / inner as f64);
                    }
                    let p_old = pct(&mut t_old);
                    let p_new = pct(&mut t_new);
                    eprintln!(
                        "1T {name:18} B={rows:2} {qname:5} | old={p_old:7.3}us new={p_new:7.3}us ({:.3}x)",
                        p_old / p_new
                    );
                }
            }
        }
    }
}
