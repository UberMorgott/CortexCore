//! Standalone, zero-`unsafe`, zero-allocation quantized dense linear primitives (`QuantLinearW8`
//! and `QuantLinearW4`) backed by the crate's bit-exact `W8/u7` and `W4Group32/u7` SIMD kernels.
//!
//! Designed for standalone MLPs and embeddings (e.g. `768 -> 1344 -> 32` batch=1 GEMV or
//! `96 -> 128 -> 48` batch=1..64 motion MLPs) with zero V4 transformer overhead.
//!
//! - All `VnniBackend`s (`Avx512Vnni`, `AvxVnni`, `Avx2`, `Scalar`) produce **0-ULP bit-exact**
//!   identical outputs for both `QuantLinearW8` and `QuantLinearW4`.
//! - Steady-state inference performs **0 heap allocations** when reusing `QuantLinearScratch`.

use std::io::{self, Read, Write};

use crate::simd::w8_w4_nnz::{
    MAX_SAFE_W8_IN_DIM as SIMD_MAX_SAFE_W8_IN_DIM, PackedW8NnzMatrix, build_w4_active_groups,
    find_nnz_u32_chunks, gemm_w4u7_nnz, gemm_w8u7_dense, gemm_w8u7_nnz,
};

/// Maximum input dimension guaranteed never to overflow `i32` in `W8/u7` VNNI dot products:
/// `floor(i32::MAX / (127 * 127)) = 133_144`.
pub const MAX_SAFE_W8_IN_DIM: usize = SIMD_MAX_SAFE_W8_IN_DIM;
use crate::simd::{self, AlignedBuf, SimdTier, active_tier};
use crate::v4_config::f16_to_f32;
use crate::v4_vnni::{
    VnniBackend, active_vnni_backend, has_avx2_u7, has_avx512_vnni, has_avx_vnni,
    layer_norm_batch_u7, quantize_activations_u7,
};
use crate::v4_w4_vnni::{
    PackedW4Group32Matrix, gemm_w4u7_add_residual_gsum, gemm_w4u7_gsum, layer_norm_batch_u7_gsum,
    quantize_activations_u7_gsum,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuantScratchMode {
    Empty,
    W8,
    W4,
}

#[inline]
fn assert_backend_supported(backend: VnniBackend) {
    let supported = match backend {
        VnniBackend::Scalar => true,
        VnniBackend::Avx2 => has_avx2_u7(),
        VnniBackend::AvxVnni => has_avx_vnni(),
        VnniBackend::Avx512Vnni => has_avx512_vnni(),
    };
    assert!(
        supported,
        "requested VnniBackend::{backend:?} is not supported on this CPU"
    );
}

#[inline]
fn validate_matrix_args(
    weights: &[f32],
    bias: Option<&[f32]>,
    in_dim: usize,
    out_dim: usize,
) -> Result<(), &'static str> {
    if in_dim == 0 || out_dim == 0 {
        return Err("in_dim and out_dim must be non-zero");
    }
    let expected = in_dim
        .checked_mul(out_dim)
        .ok_or("in_dim * out_dim overflow")?;
    if weights.len() != expected {
        return Err("weights length must equal in_dim * out_dim");
    }
    if weights.iter().any(|v| !v.is_finite()) {
        return Err("weights contain non-finite value (NaN or Inf)");
    }
    if let Some(b) = bias {
        if b.len() != out_dim {
            return Err("bias length must equal out_dim");
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err("bias contains non-finite value (NaN or Inf)");
        }
    }
    Ok(())
}

/// Caller-owned reusable activation-quantization scratch buffer shared across `QuantLinearW8`
/// and `QuantLinearW4` calls for **0 heap allocations** in steady state.
///
/// Callers with multiple projections sharing the same input tensor (e.g. `gate` + `up` or
/// multi-head projections) can call [`Self::quantize_w8`] or [`Self::quantize_w4`] once and
/// invoke `forward_prequant` / `forward_prequant_add_residual` on each projection.
#[derive(Debug, Clone)]
pub struct QuantLinearScratch {
    x_u7: Vec<u8>,
    x_scale: Vec<f32>,
    x_min: Vec<f32>,
    x_neg_gsum: Vec<i32>,
    nnz_idx: Vec<u16>,
    nnz_counts: Vec<usize>,
    nnz_row_stride: usize,
    w4_active_groups: Vec<u32>,
    w4_group_counts: Vec<usize>,
    w4_group_row_stride: usize,
    nnz_ready: bool,
    quant_rows: usize,
    quant_in_dim: usize,
    quant_mode: QuantScratchMode,
    backend: VnniBackend,
}

impl Default for QuantLinearScratch {
    fn default() -> Self {
        Self::for_dims(0, 0)
    }
}

impl QuantLinearScratch {
    /// Pre-allocates scratch buffers sufficient for up to `max_rows` rows of width `max_in_dim`
    /// for both `QuantLinearW8` and `QuantLinearW4` (dense and NNZ-sparse).
    pub fn for_dims(max_rows: usize, max_in_dim: usize) -> Self {
        let k_pad32 = max_in_dim.div_ceil(32) * 32;
        let n_groups = k_pad32 / 32;
        let need_u7 = max_rows
            .checked_mul(k_pad32)
            .expect("QuantLinearScratch::for_dims: max_rows * k_pad32 overflow");
        let need_gsum = max_rows
            .checked_mul(n_groups)
            .expect("QuantLinearScratch::for_dims: max_rows * n_groups overflow");
        let nnz_row_stride = if max_in_dim > 0 { k_pad32 / 4 + 8 } else { 0 };
        let need_nnz = max_rows
            .checked_mul(nnz_row_stride)
            .expect("QuantLinearScratch::for_dims: max_rows * nnz_row_stride overflow");
        Self {
            x_u7: vec![0u8; need_u7],
            x_scale: vec![0.0f32; max_rows],
            x_min: vec![0.0f32; max_rows],
            x_neg_gsum: vec![0i32; need_gsum],
            nnz_idx: vec![0u16; need_nnz],
            nnz_counts: vec![0usize; max_rows],
            nnz_row_stride,
            w4_active_groups: vec![0u32; need_gsum],
            w4_group_counts: vec![0usize; max_rows],
            w4_group_row_stride: n_groups,
            nnz_ready: false,
            quant_rows: 0,
            quant_in_dim: 0,
            quant_mode: QuantScratchMode::Empty,
            backend: active_vnni_backend(),
        }
    }

    /// Ensures internal buffers can hold `rows` activations of width `in_dim` for both W8 and W4.
    /// Does zero allocations when already sized.
    #[inline]
    pub fn ensure_capacity(&mut self, rows: usize, in_dim: usize) {
        let k_pad32 = in_dim.div_ceil(32) * 32;
        let n_groups = k_pad32 / 32;
        let need_u7 = rows
            .checked_mul(k_pad32)
            .expect("QuantLinearScratch::ensure_capacity: rows * k_pad32 overflow");
        let need_gsum = rows
            .checked_mul(n_groups)
            .expect("QuantLinearScratch::ensure_capacity: rows * n_groups overflow");
        let nnz_stride = if in_dim > 0 { k_pad32 / 4 + 8 } else { 0 };
        let need_nnz = rows
            .checked_mul(nnz_stride)
            .expect("QuantLinearScratch::ensure_capacity: rows * nnz_stride overflow");
        if self.x_u7.len() < need_u7
            || self.x_scale.len() < rows
            || self.x_min.len() < rows
            || self.x_neg_gsum.len() < need_gsum
            || self.nnz_idx.len() < need_nnz
            || self.nnz_counts.len() < rows
            || self.w4_active_groups.len() < need_gsum
            || self.w4_group_counts.len() < rows
        {
            self.grow_cold(rows, need_u7, need_gsum, need_nnz);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_cold(&mut self, rows: usize, need_u7: usize, need_gsum: usize, need_nnz: usize) {
        if self.x_u7.len() < need_u7 {
            self.x_u7.resize(need_u7, 0);
        }
        if self.x_scale.len() < rows {
            self.x_scale.resize(rows, 0.0);
        }
        if self.x_min.len() < rows {
            self.x_min.resize(rows, 0.0);
        }
        if self.x_neg_gsum.len() < need_gsum {
            self.x_neg_gsum.resize(need_gsum, 0);
        }
        if self.nnz_idx.len() < need_nnz {
            self.nnz_idx.resize(need_nnz, 0);
        }
        if self.nnz_counts.len() < rows {
            self.nnz_counts.resize(rows, 0);
        }
        if self.w4_active_groups.len() < need_gsum {
            self.w4_active_groups.resize(need_gsum, 0);
        }
        if self.w4_group_counts.len() < rows {
            self.w4_group_counts.resize(rows, 0);
        }
    }

    /// Resident heap bytes currently held by this scratch buffer.
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.x_u7.capacity()
            + (self.x_scale.capacity() + self.x_min.capacity()) * core::mem::size_of::<f32>()
            + self.x_neg_gsum.capacity() * core::mem::size_of::<i32>()
            + self.nnz_idx.capacity() * core::mem::size_of::<u16>()
            + (self.nnz_counts.capacity() + self.w4_group_counts.capacity())
                * core::mem::size_of::<usize>()
            + self.w4_active_groups.capacity() * core::mem::size_of::<u32>()
    }

    /// Number of non-zero 4-byte activation chunks extracted for `row` in the last `*_nnz` call.
    #[inline]
    pub fn nnz_count(&self, row: usize) -> usize {
        assert!(self.nnz_ready && row < self.quant_rows);
        self.nnz_counts[row]
    }

    /// Quantizes row-major `x[rows, in_dim]` into `u7` (`0..=127`) for [`QuantLinearW8`]
    /// using the active CPU VNNI backend.
    #[inline]
    pub fn quantize_w8(&mut self, x: &[f32], rows: usize, in_dim: usize) {
        self.quantize_w8_impl(x, rows, in_dim, self.backend);
    }

    /// Deterministic backend-explicit variant of [`Self::quantize_w8`] for parity testing.
    #[inline]
    pub fn quantize_w8_with_backend(
        &mut self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.quantize_w8_impl(x, rows, in_dim, backend);
    }

    #[inline]
    fn quantize_w8_impl(&mut self, x: &[f32], rows: usize, in_dim: usize, backend: VnniBackend) {
        assert!(in_dim > 0, "QuantLinearScratch::quantize_w8: in_dim must be > 0");
        let need_x = rows
            .checked_mul(in_dim)
            .expect("QuantLinearScratch::quantize_w8: rows * in_dim overflow");
        assert!(
            x.len() >= need_x,
            "QuantLinearScratch::quantize_w8: x.len()={} < rows*in_dim={need_x}",
            x.len()
        );
        self.quant_rows = rows;
        self.quant_in_dim = in_dim;
        self.quant_mode = QuantScratchMode::W8;
        self.nnz_ready = false;
        if rows == 0 {
            return;
        }
        self.ensure_capacity(rows, in_dim);
        quantize_activations_u7(
            backend,
            rows,
            in_dim,
            &x[..need_x],
            &mut self.x_u7,
            &mut self.x_scale,
            &mut self.x_min,
        );
    }

    /// Quantizes `x[rows, in_dim]` into `u7` and extracts non-zero 4-byte chunk indices for
    /// [`QuantLinearW8::forward_prequant_nnz`] with 0 steady-state allocations.
    #[inline]
    pub fn quantize_w8_nnz(&mut self, x: &[f32], rows: usize, in_dim: usize) {
        self.quantize_w8_nnz_impl(x, rows, in_dim, self.backend);
    }

    /// Backend-explicit [`Self::quantize_w8_nnz`] for cross-backend parity testing.
    #[inline]
    pub fn quantize_w8_nnz_with_backend(
        &mut self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.quantize_w8_nnz_impl(x, rows, in_dim, backend);
    }

    #[inline]
    fn quantize_w8_nnz_impl(&mut self, x: &[f32], rows: usize, in_dim: usize, backend: VnniBackend) {
        self.quantize_w8_impl(x, rows, in_dim, backend);
        if rows == 0 {
            self.nnz_ready = true;
            return;
        }
        let k_pad4 = in_dim.div_ceil(4) * 4;
        let k_groups = k_pad4 / 4;
        if k_groups > u16::MAX as usize {
            self.nnz_ready = false;
            return;
        }
        let stride = k_groups + 8;
        self.nnz_row_stride = stride;
        find_nnz_u32_chunks(
            backend,
            &self.x_u7,
            rows,
            k_pad4,
            k_groups,
            &mut self.nnz_idx,
            &mut self.nnz_counts,
            stride,
        );
        self.nnz_ready = true;
    }

    /// Quantizes row-major `x[rows, in_dim]` into `u7` (`0..=127`) + per-32-group `-8 * sum`
    /// for [`QuantLinearW4`] using the active CPU VNNI backend.
    #[inline]
    pub fn quantize_w4(&mut self, x: &[f32], rows: usize, in_dim: usize) {
        self.quantize_w4_impl(x, rows, in_dim, self.backend);
    }

    /// Deterministic backend-explicit variant of [`Self::quantize_w4`] for parity testing.
    #[inline]
    pub fn quantize_w4_with_backend(
        &mut self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.quantize_w4_impl(x, rows, in_dim, backend);
    }

    #[inline]
    fn quantize_w4_impl(&mut self, x: &[f32], rows: usize, in_dim: usize, backend: VnniBackend) {
        assert!(in_dim > 0, "QuantLinearScratch::quantize_w4: in_dim must be > 0");
        let need_x = rows
            .checked_mul(in_dim)
            .expect("QuantLinearScratch::quantize_w4: rows * in_dim overflow");
        assert!(
            x.len() >= need_x,
            "QuantLinearScratch::quantize_w4: x.len()={} < rows*in_dim={need_x}",
            x.len()
        );
        self.quant_rows = rows;
        self.quant_in_dim = in_dim;
        self.quant_mode = QuantScratchMode::W4;
        self.nnz_ready = false;
        if rows == 0 {
            return;
        }
        self.ensure_capacity(rows, in_dim);
        quantize_activations_u7_gsum(
            backend,
            rows,
            in_dim,
            &x[..need_x],
            &mut self.x_u7,
            &mut self.x_scale,
            &mut self.x_min,
            &mut self.x_neg_gsum,
        );
    }

    /// Quantizes `x[rows, in_dim]` into `u7` + per-32-group sum + active NNZ group descriptors
    /// for [`QuantLinearW4::forward_prequant_nnz`] with 0 steady-state allocations.
    #[inline]
    pub fn quantize_w4_nnz(&mut self, x: &[f32], rows: usize, in_dim: usize) {
        self.quantize_w4_nnz_impl(x, rows, in_dim, self.backend);
    }

    /// Backend-explicit [`Self::quantize_w4_nnz`] for cross-backend parity testing.
    #[inline]
    pub fn quantize_w4_nnz_with_backend(
        &mut self,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.quantize_w4_nnz_impl(x, rows, in_dim, backend);
    }

    #[inline]
    fn quantize_w4_nnz_impl(&mut self, x: &[f32], rows: usize, in_dim: usize, backend: VnniBackend) {
        self.quantize_w4_impl(x, rows, in_dim, backend);
        if rows == 0 {
            self.nnz_ready = true;
            return;
        }
        let k_pad32 = in_dim.div_ceil(32) * 32;
        let k_groups = k_pad32 / 4;
        let n_groups = k_pad32 / 32;
        if k_groups > u16::MAX as usize {
            self.nnz_ready = false;
            return;
        }
        let stride = k_groups + 8;
        self.nnz_row_stride = stride;
        self.w4_group_row_stride = n_groups;
        find_nnz_u32_chunks(
            backend,
            &self.x_u7,
            rows,
            k_pad32,
            k_groups,
            &mut self.nnz_idx,
            &mut self.nnz_counts,
            stride,
        );
        build_w4_active_groups(
            &self.nnz_idx,
            &self.nnz_counts,
            rows,
            stride,
            &mut self.w4_active_groups,
            &mut self.w4_group_counts,
            n_groups,
        );
        self.nnz_ready = true;
    }

    /// Fused out-of-place `LayerNorm -> u7` quantization directly into `W8` scratch.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn layer_norm_quantize_w8_with_backend(
        &mut self,
        tier: SimdTier,
        backend: VnniBackend,
        x: &[f32],
        gamma: &[f32],
        beta: &[f32],
        rows: usize,
        in_dim: usize,
        buf_out: &mut [f32],
    ) {
        assert_backend_supported(backend);
        assert!(in_dim > 0, "QuantLinearScratch::layer_norm_quantize_w8: in_dim must be > 0");
        let need_x = rows
            .checked_mul(in_dim)
            .expect("QuantLinearScratch::layer_norm_quantize_w8: rows * in_dim overflow");
        assert!(x.len() >= need_x && buf_out.len() >= need_x && gamma.len() >= in_dim && beta.len() >= in_dim);
        self.quant_rows = rows;
        self.quant_in_dim = in_dim;
        self.quant_mode = QuantScratchMode::W8;
        if rows == 0 {
            return;
        }
        self.ensure_capacity(rows, in_dim);
        let d_pad4 = in_dim.div_ceil(4) * 4;
        layer_norm_batch_u7(
            tier,
            backend,
            rows,
            in_dim,
            d_pad4,
            &x[..need_x],
            &gamma[..in_dim],
            &beta[..in_dim],
            &mut buf_out[..need_x],
            &mut self.x_u7,
            &mut self.x_scale,
            &mut self.x_min,
        );
    }

    /// Fused out-of-place `LayerNorm -> u7 + neg_gsum` quantization directly into `W4` scratch.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn layer_norm_quantize_w4_with_backend(
        &mut self,
        tier: SimdTier,
        backend: VnniBackend,
        x: &[f32],
        gamma: &[f32],
        beta: &[f32],
        rows: usize,
        in_dim: usize,
        buf_out: &mut [f32],
    ) {
        assert_backend_supported(backend);
        assert!(in_dim > 0, "QuantLinearScratch::layer_norm_quantize_w4: in_dim must be > 0");
        let need_x = rows
            .checked_mul(in_dim)
            .expect("QuantLinearScratch::layer_norm_quantize_w4: rows * in_dim overflow");
        assert!(x.len() >= need_x && buf_out.len() >= need_x && gamma.len() >= in_dim && beta.len() >= in_dim);
        self.quant_rows = rows;
        self.quant_in_dim = in_dim;
        self.quant_mode = QuantScratchMode::W4;
        if rows == 0 {
            return;
        }
        self.ensure_capacity(rows, in_dim);
        let d_pad32 = in_dim.div_ceil(32) * 32;
        layer_norm_batch_u7_gsum(
            tier,
            backend,
            rows,
            in_dim,
            d_pad32,
            &x[..need_x],
            &gamma[..in_dim],
            &beta[..in_dim],
            &mut buf_out[..need_x],
            &mut self.x_u7,
            &mut self.x_scale,
            &mut self.x_min,
            &mut self.x_neg_gsum,
        );
    }
}

/// Standalone `W8 / u7` quantized dense linear layer (`out = x @ W (+ bias)`).
///
/// Stores symmetric per-output-channel `i8` weights packed in `[O/16, K/4, 16, 4]` VNNI panels
/// (~4× smaller RAM than FP32) and runs bit-exact across `Avx512Vnni`, `AvxVnni`, `Avx2`,
/// and `Scalar`.
#[derive(Debug, Clone)]
pub struct QuantLinearW8 {
    weights: PackedW8NnzMatrix,
    bias: Option<Box<[f32]>>,
    backend: VnniBackend,
}

impl QuantLinearW8 {
    /// Quantizes row-major `[in_dim, out_dim]` FP32 weights (and optional `[out_dim]` bias) into
    /// packed `W8` VNNI panels, returning an error on invalid dimensions or mismatched lengths.
    pub fn try_from_f32_row_major(
        weights: &[f32],
        bias: Option<&[f32]>,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self, &'static str> {
        if in_dim > MAX_SAFE_W8_IN_DIM {
            return Err(
                "in_dim exceeds MAX_SAFE_W8_IN_DIM (133144) for overflow-free i32 VNNI accumulation",
            );
        }
        validate_matrix_args(weights, bias, in_dim, out_dim)?;
        let packed = PackedW8NnzMatrix::try_from_f32(weights, in_dim, out_dim)?;
        if !packed.w_scale_slice().iter().all(|s| s.is_finite())
            || !packed.w_sum_scaled_slice().iter().all(|s| s.is_finite())
        {
            return Err("non-finite W8 scale or w_sum_scaled (weight magnitude overflow)");
        }
        Ok(Self {
            weights: packed,
            bias: bias.map(Box::<[f32]>::from),
            backend: active_vnni_backend(),
        })
    }

    /// Quantizes row-major `[in_dim, out_dim]` FP32 weights (and optional `[out_dim]` bias) into
    /// packed `W8` VNNI panels. Panics with a descriptive message on invalid dims/lengths.
    pub fn from_f32_row_major(
        weights: &[f32],
        bias: Option<&[f32]>,
        in_dim: usize,
        out_dim: usize,
    ) -> Self {
        Self::try_from_f32_row_major(weights, bias, in_dim, out_dim).unwrap_or_else(|err| {
            panic!(
                "QuantLinearW8::from_f32_row_major: {err} (in_dim={in_dim}, out_dim={out_dim}, weights_len={}, bias_len={:?})",
                weights.len(),
                bias.map(<[f32]>::len)
            )
        })
    }

    #[inline]
    pub const fn in_dim(&self) -> usize {
        self.weights.d_in
    }

    #[inline]
    pub const fn out_dim(&self) -> usize {
        self.weights.d_out
    }

    #[inline]
    pub const fn backend(&self) -> VnniBackend {
        self.backend
    }

    #[inline]
    pub fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    #[inline]
    pub(crate) fn has_all_finite_scales(&self) -> bool {
        // Keep v4_vnni::PackedI8Matrix::w_scale_slice referenced without touching v4_vnni.rs.
        let _ = crate::v4_vnni::PackedI8Matrix::w_scale_slice;
        self.weights.w_scale_slice().iter().all(|s| s.is_finite())
            && self
                .weights
                .w_sum_scaled_slice()
                .iter()
                .all(|s| s.is_finite())
    }

    pub(crate) fn write_w8_weights<W: Write>(&self, w: &mut W) -> io::Result<()> {
        self.weights.write_w8(w)
    }

    #[inline]
    pub(crate) fn with_bias(mut self, bias: Box<[f32]>) -> Self {
        debug_assert_eq!(bias.len(), self.weights.d_out);
        self.bias = Some(bias);
        self
    }

    pub(crate) fn read_w8<R: Read>(
        r: &mut R,
        in_dim: usize,
        out_dim: usize,
        bias: Option<Box<[f32]>>,
    ) -> io::Result<Self> {
        let weights = PackedW8NnzMatrix::read_w8(r, in_dim, out_dim)?;
        if !weights.w_scale_slice().iter().all(|s| s.is_finite())
            || !weights.w_sum_scaled_slice().iter().all(|s| s.is_finite())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "non-finite W8 scale or w_sum_scaled in checkpoint",
            ));
        }
        Ok(Self {
            weights,
            bias,
            backend: active_vnni_backend(),
        })
    }

    /// Resident heap bytes held by packed weights, scales, zero-point terms, and optional bias.
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.weights.resident_bytes()
            + self
                .bias
                .as_ref()
                .map_or(0, |b| b.len() * core::mem::size_of::<f32>())
    }

    /// Quantizes `x[rows, in_dim]` into `scratch` and writes `out[rows, out_dim] = x @ W (+ bias)`.
    #[inline]
    pub fn forward(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_impl::<false>(x, rows, scratch, out, self.backend);
    }

    /// Quantizes `x[rows, in_dim]` into `scratch` and fuses `out[rows, out_dim] += x @ W (+ bias)`.
    #[inline]
    pub fn forward_add_residual(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_impl::<true>(x, rows, scratch, out, self.backend);
    }

    /// Projects inputs previously quantized with [`QuantLinearScratch::quantize_w8`].
    #[inline]
    pub fn forward_prequant(&self, rows: usize, scratch: &QuantLinearScratch, out: &mut [f32]) {
        self.forward_prequant_impl::<false>(rows, scratch, out, self.backend);
    }

    /// Residual-accumulating projection for inputs previously quantized with
    /// [`QuantLinearScratch::quantize_w8`].
    #[inline]
    pub fn forward_prequant_add_residual(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_prequant_impl::<true>(rows, scratch, out, self.backend);
    }

    /// Backend-explicit [`Self::forward`] for deterministic cross-backend parity testing.
    #[inline]
    pub fn forward_with_backend(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_impl::<false>(x, rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_add_residual`] for deterministic cross-backend parity testing.
    #[inline]
    pub fn forward_add_residual_with_backend(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_impl::<true>(x, rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_prequant`] for deterministic cross-backend parity testing.
    #[inline]
    pub fn forward_prequant_with_backend(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_prequant_impl::<false>(rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_prequant_add_residual`] for deterministic cross-backend
    /// parity testing.
    #[inline]
    pub fn forward_prequant_add_residual_with_backend(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_prequant_impl::<true>(rows, scratch, out, backend);
    }

    /// Activation-sparse Stockfish-NNUE NNZ `u7` GEMV/GEMM (`out = x @ W (+ bias)`).
    /// 0-ULP bit-exact with [`Self::forward`] across all backends and sparsity levels.
    #[inline]
    pub fn forward_nnz(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_nnz_impl::<false>(x, rows, scratch, out, self.backend);
    }

    /// Activation-sparse Stockfish-NNUE NNZ `u7` residual GEMV/GEMM (`out += x @ W (+ bias)`).
    /// 0-ULP bit-exact with [`Self::forward_add_residual`] across all backends and sparsity levels.
    #[inline]
    pub fn forward_nnz_add_residual(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_nnz_impl::<true>(x, rows, scratch, out, self.backend);
    }

    /// Projects sparse activations previously quantized with [`QuantLinearScratch::quantize_w8_nnz`].
    #[inline]
    pub fn forward_prequant_nnz(&self, rows: usize, scratch: &QuantLinearScratch, out: &mut [f32]) {
        self.forward_prequant_nnz_impl::<false>(rows, scratch, out, self.backend);
    }

    /// Residual-accumulating projection for sparse activations previously quantized with
    /// [`QuantLinearScratch::quantize_w8_nnz`].
    #[inline]
    pub fn forward_prequant_nnz_add_residual(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_prequant_nnz_impl::<true>(rows, scratch, out, self.backend);
    }

    /// Backend-explicit [`Self::forward_nnz`] for deterministic cross-backend parity testing.
    #[inline]
    pub fn forward_nnz_with_backend(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_nnz_impl::<false>(x, rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_nnz_add_residual`] for cross-backend parity testing.
    #[inline]
    pub fn forward_nnz_add_residual_with_backend(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_nnz_impl::<true>(x, rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_prequant_nnz`] for cross-backend parity testing.
    #[inline]
    pub fn forward_prequant_nnz_with_backend(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_prequant_nnz_impl::<false>(rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_prequant_nnz_add_residual`] for parity testing.
    #[inline]
    pub fn forward_prequant_nnz_add_residual_with_backend(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_prequant_nnz_impl::<true>(rows, scratch, out, backend);
    }

    #[inline]
    fn forward_nnz_impl<const ADD_RESIDUAL: bool>(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        if rows == 0 {
            return;
        }
        scratch.quantize_w8_nnz_impl(x, rows, self.weights.d_in, backend);
        self.forward_prequant_nnz_impl::<ADD_RESIDUAL>(rows, scratch, out, backend);
    }

    #[inline]
    fn forward_prequant_nnz_impl<const ADD_RESIDUAL: bool>(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        if rows == 0 {
            return;
        }
        assert_eq!(
            scratch.quant_mode,
            QuantScratchMode::W8,
            "QuantLinearW8: scratch was not quantized for W8"
        );
        assert_eq!(
            scratch.quant_in_dim, self.weights.d_in,
            "QuantLinearW8: scratch in_dim={} != layer in_dim={}",
            scratch.quant_in_dim, self.weights.d_in
        );
        assert!(
            scratch.quant_rows >= rows,
            "QuantLinearW8: scratch quantized rows={} < requested rows={rows}",
            scratch.quant_rows
        );
        let need_out = rows
            .checked_mul(self.weights.d_out)
            .expect("QuantLinearW8: rows * out_dim overflow");
        assert!(
            out.len() >= need_out,
            "QuantLinearW8: out.len()={} < rows*out_dim={need_out}",
            out.len()
        );
        if !scratch.nnz_ready {
            gemm_w8u7_dense::<ADD_RESIDUAL>(
                backend,
                rows,
                &self.weights,
                &scratch.x_u7,
                &scratch.x_scale,
                &scratch.x_min,
                self.bias.as_deref(),
                &mut out[..need_out],
            );
            return;
        }
        gemm_w8u7_nnz::<ADD_RESIDUAL>(
            backend,
            rows,
            &self.weights,
            &scratch.x_u7,
            &scratch.x_scale,
            &scratch.x_min,
            &scratch.nnz_idx,
            &scratch.nnz_counts,
            scratch.nnz_row_stride,
            self.bias.as_deref(),
            &mut out[..need_out],
        );
    }

    #[inline]
    fn forward_impl<const ADD_RESIDUAL: bool>(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        if rows == 0 {
            return;
        }
        scratch.quantize_w8_impl(x, rows, self.weights.d_in, backend);
        self.forward_prequant_impl::<ADD_RESIDUAL>(rows, scratch, out, backend);
    }

    #[inline]
    fn forward_prequant_impl<const ADD_RESIDUAL: bool>(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        if rows == 0 {
            return;
        }
        assert_eq!(
            scratch.quant_mode,
            QuantScratchMode::W8,
            "QuantLinearW8: scratch was not quantized for W8 (call scratch.quantize_w8 first)"
        );
        assert_eq!(
            scratch.quant_in_dim, self.weights.d_in,
            "QuantLinearW8: scratch in_dim={} != layer in_dim={}",
            scratch.quant_in_dim, self.weights.d_in
        );
        assert!(
            scratch.quant_rows >= rows,
            "QuantLinearW8: scratch quantized rows={} < requested rows={rows}",
            scratch.quant_rows
        );
        let need_out = rows
            .checked_mul(self.weights.d_out)
            .expect("QuantLinearW8: rows * out_dim overflow");
        assert!(
            out.len() >= need_out,
            "QuantLinearW8: out.len()={} < rows*out_dim={need_out}",
            out.len()
        );
        gemm_w8u7_dense::<ADD_RESIDUAL>(
            backend,
            rows,
            &self.weights,
            &scratch.x_u7,
            &scratch.x_scale,
            &scratch.x_min,
            self.bias.as_deref(),
            &mut out[..need_out],
        );
    }
}

fn compute_w4_total_w_sum_scaled(w: &PackedW4Group32Matrix) -> AlignedBuf {
    let d_out = w.d_out();
    let n_groups = w.n_groups();
    let nibs = w.nibbles.as_slice();
    let scs = w.group_scales_f16.as_slice();
    let mut out = AlignedBuf::zeros(w.o_pad16());
    let dst = out.as_mut_slice();
    for (o, dst_slot) in dst.iter_mut().enumerate().take(d_out) {
        let ob = o / 16;
        let lane = o % 16;
        let mut total_sum = 0.0f32;
        for g in 0..n_groups {
            let ob_g = ob * n_groups + g;
            let eff_scale = f16_to_f32(scs[ob_g * 16 + lane]);
            let base = ob_g * 256;
            let mut g_qsum = 0i32;
            for p in 0..4 {
                let p_base = base + p * 64 + lane * 4;
                for kb in 0..4 {
                    let b = nibs[p_base + kb];
                    let q_lo = ((b & 0x0F) as i32) - 8;
                    let q_hi = ((b >> 4) as i32) - 8;
                    g_qsum += q_lo + q_hi;
                }
            }
            total_sum += (g_qsum as f32) * eff_scale;
        }
        *dst_slot = total_sum;
    }
    out
}

/// Standalone native `W4Group32 / u7` quantized dense linear layer (`out = x @ W (+ bias)`).
///
/// Stores 4-bit weights (`q in -7..=+7`) with per-32-element `f16` group scales in direct
/// nibble-unpacking VNNI panels (~7× smaller RAM than FP32, ~1.8× smaller than W8) and runs
/// bit-exact across `Avx512Vnni`, `AvxVnni`, `Avx2`, and `Scalar`.
#[derive(Debug, Clone)]
pub struct QuantLinearW4 {
    weights: PackedW4Group32Matrix,
    w_sum_scaled: AlignedBuf,
    bias: Option<Box<[f32]>>,
    backend: VnniBackend,
}

impl QuantLinearW4 {
    /// Quantizes row-major `[in_dim, out_dim]` FP32 weights (and optional `[out_dim]` bias) into
    /// native `W4Group32` panels, returning an error on invalid dimensions or mismatched lengths.
    pub fn try_from_f32_row_major(
        weights: &[f32],
        bias: Option<&[f32]>,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self, &'static str> {
        validate_matrix_args(weights, bias, in_dim, out_dim)?;
        let mat = PackedW4Group32Matrix::try_from_f32(weights, in_dim, out_dim)?;
        let w_sum_scaled = compute_w4_total_w_sum_scaled(&mat);
        if !w_sum_scaled.as_slice()[..out_dim]
            .iter()
            .all(|s| s.is_finite())
        {
            return Err("non-finite W4 w_sum_scaled (weight magnitude overflow)");
        }
        Ok(Self {
            weights: mat,
            w_sum_scaled,
            bias: bias.map(Box::<[f32]>::from),
            backend: active_vnni_backend(),
        })
    }

    /// Quantizes row-major `[in_dim, out_dim]` FP32 weights (and optional `[out_dim]` bias) into
    /// native `W4Group32` panels. Panics with a descriptive message on invalid dims/lengths.
    pub fn from_f32_row_major(
        weights: &[f32],
        bias: Option<&[f32]>,
        in_dim: usize,
        out_dim: usize,
    ) -> Self {
        Self::try_from_f32_row_major(weights, bias, in_dim, out_dim).unwrap_or_else(|err| {
            panic!(
                "QuantLinearW4::from_f32_row_major: {err} (in_dim={in_dim}, out_dim={out_dim}, weights_len={}, bias_len={:?})",
                weights.len(),
                bias.map(<[f32]>::len)
            )
        })
    }

    #[inline]
    pub const fn in_dim(&self) -> usize {
        self.weights.d_in()
    }

    #[inline]
    pub const fn out_dim(&self) -> usize {
        self.weights.d_out()
    }

    #[inline]
    pub const fn backend(&self) -> VnniBackend {
        self.backend
    }

    #[inline]
    pub fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }

    pub(crate) fn has_all_finite_scales(&self) -> bool {
        let d_out = self.weights.d_out();
        let n_groups = self.weights.n_groups();
        let sc = self.weights.group_scales_f16.as_slice();
        for o in 0..d_out {
            let ob = o / 16;
            let lane = o % 16;
            for g in 0..n_groups {
                let sh = sc[(ob * n_groups + g) * 16 + lane];
                if !f16_to_f32(sh).is_finite() {
                    return false;
                }
            }
        }
        true
    }

    /// Writes `W4Group32` (`d_out * n_groups` LE `f16` scales + `d_out * ceil(d_in/2)` nibbles)
    /// in canonical `.cbin` v5 format so [`Self::read_w4_group32`] roundtrips bit-identically.
    pub(crate) fn write_w4_group32_weights<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let d_in = self.weights.d_in();
        let d_out = self.weights.d_out();
        let n_groups = self.weights.n_groups();
        let sc = self.weights.group_scales_f16.as_slice();
        for o in 0..d_out {
            let ob = o / 16;
            let lane = o % 16;
            for g in 0..n_groups {
                let sh = sc[(ob * n_groups + g) * 16 + lane];
                w.write_all(&sh.to_le_bytes())?;
            }
        }
        let nibbles = self.weights.nibbles.as_slice();
        let packed_col_bytes = d_in.div_ceil(2);
        let mut col = vec![0u8; packed_col_bytes];
        for o in 0..d_out {
            let ob = o / 16;
            let lane = o % 16;
            col.fill(0x77);
            for k in 0..d_in {
                let g = k / 32;
                let rem = k % 32;
                let p = rem / 8;
                let within8 = rem % 8;
                let kb = within8 & 3;
                let byte = nibbles[(ob * n_groups + g) * 256 + p * 64 + lane * 4 + kb];
                let nib8 = if within8 >= 4 { byte >> 4 } else { byte & 0x0F };
                let q = (nib8 as i8) - 8;
                debug_assert!((-7..=7).contains(&q));
                let disk_nib = (q + 7) as u8;
                let slot = &mut col[k / 2];
                if (k & 1) == 0 {
                    *slot = (*slot & 0xF0) | (disk_nib & 0x0F);
                } else {
                    *slot = (*slot & 0x0F) | ((disk_nib & 0x0F) << 4);
                }
            }
            w.write_all(&col)?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn with_bias(mut self, bias: Box<[f32]>) -> Self {
        debug_assert_eq!(bias.len(), self.weights.d_out());
        self.bias = Some(bias);
        self
    }

    pub(crate) fn read_w4_group32<R: Read>(
        r: &mut R,
        in_dim: usize,
        out_dim: usize,
        bias: Option<Box<[f32]>>,
    ) -> io::Result<Self> {
        let weights = PackedW4Group32Matrix::read_cbin_v5_w4_group32(r, in_dim, out_dim)?;
        let w_sum_scaled = compute_w4_total_w_sum_scaled(&weights);
        let out = Self {
            weights,
            w_sum_scaled,
            bias,
            backend: active_vnni_backend(),
        };
        if !out.has_all_finite_scales()
            || !out.w_sum_scaled.as_slice()[..out_dim]
                .iter()
                .all(|s| s.is_finite())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "non-finite or overflowed FP16 W4Group32 scale or w_sum_scaled in checkpoint",
            ));
        }
        Ok(out)
    }

    /// Resident heap bytes held by packed nibbles, `f16` group scales, zero-point terms, and bias.
    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.weights.resident_bytes()
            + self
                .bias
                .as_ref()
                .map_or(0, |b| b.len() * core::mem::size_of::<f32>())
    }

    /// Quantizes `x[rows, in_dim]` into `scratch` (fused `u7` + per-32-group sum) and writes
    /// `out[rows, out_dim] = x @ W (+ bias)`.
    #[inline]
    pub fn forward(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_impl::<false>(x, rows, scratch, out, self.backend);
    }

    /// Quantizes `x[rows, in_dim]` into `scratch` and fuses `out[rows, out_dim] += x @ W (+ bias)`.
    #[inline]
    pub fn forward_add_residual(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_impl::<true>(x, rows, scratch, out, self.backend);
    }

    /// Projects inputs previously quantized with [`QuantLinearScratch::quantize_w4`].
    #[inline]
    pub fn forward_prequant(&self, rows: usize, scratch: &QuantLinearScratch, out: &mut [f32]) {
        self.forward_prequant_impl::<false>(rows, scratch, out, self.backend);
    }

    /// Residual-accumulating projection for inputs previously quantized with
    /// [`QuantLinearScratch::quantize_w4`].
    #[inline]
    pub fn forward_prequant_add_residual(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_prequant_impl::<true>(rows, scratch, out, self.backend);
    }

    /// Backend-explicit [`Self::forward`] for deterministic cross-backend parity testing.
    #[inline]
    pub fn forward_with_backend(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_impl::<false>(x, rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_add_residual`] for deterministic cross-backend parity testing.
    #[inline]
    pub fn forward_add_residual_with_backend(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_impl::<true>(x, rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_prequant`] for deterministic cross-backend parity testing.
    #[inline]
    pub fn forward_prequant_with_backend(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_prequant_impl::<false>(rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_prequant_add_residual`] for deterministic cross-backend
    /// parity testing.
    #[inline]
    pub fn forward_prequant_add_residual_with_backend(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_prequant_impl::<true>(rows, scratch, out, backend);
    }

    /// Activation-sparse Stockfish-NNUE NNZ `W4Group32/u7` GEMV/GEMM (`out = x @ W (+ bias)`).
    /// 0-ULP bit-exact with [`Self::forward`] across all backends and sparsity levels.
    #[inline]
    pub fn forward_nnz(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_nnz_impl::<false>(x, rows, scratch, out, self.backend);
    }

    /// Activation-sparse Stockfish-NNUE NNZ `W4Group32/u7` residual GEMV/GEMM (`out += x @ W (+ bias)`).
    /// 0-ULP bit-exact with [`Self::forward_add_residual`] across all backends and sparsity levels.
    #[inline]
    pub fn forward_nnz_add_residual(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_nnz_impl::<true>(x, rows, scratch, out, self.backend);
    }

    /// Projects sparse activations previously quantized with [`QuantLinearScratch::quantize_w4_nnz`].
    #[inline]
    pub fn forward_prequant_nnz(&self, rows: usize, scratch: &QuantLinearScratch, out: &mut [f32]) {
        self.forward_prequant_nnz_impl::<false>(rows, scratch, out, self.backend);
    }

    /// Residual-accumulating projection for sparse activations previously quantized with
    /// [`QuantLinearScratch::quantize_w4_nnz`].
    #[inline]
    pub fn forward_prequant_nnz_add_residual(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_prequant_nnz_impl::<true>(rows, scratch, out, self.backend);
    }

    /// Backend-explicit [`Self::forward_nnz`] for cross-backend parity testing.
    #[inline]
    pub fn forward_nnz_with_backend(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_nnz_impl::<false>(x, rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_nnz_add_residual`] for cross-backend parity testing.
    #[inline]
    pub fn forward_nnz_add_residual_with_backend(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_nnz_impl::<true>(x, rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_prequant_nnz`] for cross-backend parity testing.
    #[inline]
    pub fn forward_prequant_nnz_with_backend(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_prequant_nnz_impl::<false>(rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_prequant_nnz_add_residual`] for parity testing.
    #[inline]
    pub fn forward_prequant_nnz_add_residual_with_backend(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_prequant_nnz_impl::<true>(rows, scratch, out, backend);
    }

    #[inline]
    fn forward_nnz_impl<const ADD_RESIDUAL: bool>(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        if rows == 0 {
            return;
        }
        scratch.quantize_w4_nnz_impl(x, rows, self.weights.d_in(), backend);
        self.forward_prequant_nnz_impl::<ADD_RESIDUAL>(rows, scratch, out, backend);
    }

    #[inline]
    fn forward_prequant_nnz_impl<const ADD_RESIDUAL: bool>(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        if rows == 0 {
            return;
        }
        assert_eq!(
            scratch.quant_mode,
            QuantScratchMode::W4,
            "QuantLinearW4: scratch was not quantized for W4"
        );
        assert_eq!(
            scratch.quant_in_dim,
            self.weights.d_in(),
            "QuantLinearW4: scratch in_dim={} != layer in_dim={}",
            scratch.quant_in_dim,
            self.weights.d_in()
        );
        assert!(
            scratch.quant_rows >= rows,
            "QuantLinearW4: scratch quantized rows={} < requested rows={rows}",
            scratch.quant_rows
        );
        let need_out = rows
            .checked_mul(self.weights.d_out())
            .expect("QuantLinearW4: rows * out_dim overflow");
        assert!(
            out.len() >= need_out,
            "QuantLinearW4: out.len()={} < rows*out_dim={need_out}",
            out.len()
        );
        let k_groups = self.weights.k_pad32() / 4;
        // Adaptive 0-ULP dense fallback:
        // - B==1: dense W4 wins when >68% of 4B chunks are active.
        // - B>=2: 6x32 multi-row W4 reuse wins when >28% of 4B chunks are active.
        let thresh = if rows == 1 { 68 } else { 28 };
        let use_dense = !scratch.nnz_ready
            || (k_groups > 0
                && scratch.nnz_counts.iter().take(rows).sum::<usize>() * 100
                    > rows * k_groups * thresh);
        if use_dense {
            self.forward_prequant_impl::<ADD_RESIDUAL>(rows, scratch, out, backend);
            return;
        }
        gemm_w4u7_nnz::<ADD_RESIDUAL>(
            backend,
            rows,
            self.weights.d_out(),
            self.weights.k_pad32(),
            self.weights.o_pad16(),
            self.weights.n_groups(),
            self.weights.nibbles.as_slice(),
            self.weights.group_scales_f16.as_slice(),
            self.w_sum_scaled.as_slice(),
            &scratch.x_u7,
            &scratch.x_scale,
            &scratch.x_min,
            &scratch.x_neg_gsum,
            &scratch.w4_active_groups,
            &scratch.w4_group_counts,
            scratch.w4_group_row_stride,
            self.bias.as_deref(),
            &mut out[..need_out],
        );
    }

    #[inline]
    fn forward_impl<const ADD_RESIDUAL: bool>(
        &self,
        x: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        if rows == 0 {
            return;
        }
        scratch.quantize_w4_impl(x, rows, self.weights.d_in(), backend);
        self.forward_prequant_impl::<ADD_RESIDUAL>(rows, scratch, out, backend);
    }

    #[inline]
    fn forward_prequant_impl<const ADD_RESIDUAL: bool>(
        &self,
        rows: usize,
        scratch: &QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        if rows == 0 {
            return;
        }
        assert_eq!(
            scratch.quant_mode,
            QuantScratchMode::W4,
            "QuantLinearW4: scratch was not quantized for W4 (call scratch.quantize_w4 first)"
        );
        assert_eq!(
            scratch.quant_in_dim,
            self.weights.d_in(),
            "QuantLinearW4: scratch in_dim={} != layer in_dim={}",
            scratch.quant_in_dim,
            self.weights.d_in()
        );
        assert!(
            scratch.quant_rows >= rows,
            "QuantLinearW4: scratch quantized rows={} < requested rows={rows}",
            scratch.quant_rows
        );
        let need_out = rows
            .checked_mul(self.weights.d_out())
            .expect("QuantLinearW4: rows * out_dim overflow");
        assert!(
            out.len() >= need_out,
            "QuantLinearW4: out.len()={} < rows*out_dim={need_out}",
            out.len()
        );
        if ADD_RESIDUAL {
            gemm_w4u7_add_residual_gsum(
                backend,
                rows,
                &self.weights,
                &scratch.x_u7,
                &scratch.x_scale,
                &scratch.x_min,
                &scratch.x_neg_gsum,
                self.bias.as_deref(),
                &mut out[..need_out],
            );
        } else {
            gemm_w4u7_gsum(
                backend,
                rows,
                &self.weights,
                &scratch.x_u7,
                &scratch.x_scale,
                &scratch.x_min,
                &scratch.x_neg_gsum,
                self.bias.as_deref(),
                &mut out[..need_out],
            );
        }
    }
}

#[derive(Debug, Clone)]
struct ContextGateProj {
    weight: Box<[f32]>,
    bias: Box<[f32]>,
    cond_dim: usize,
}

/// Factorized Low-Rank Hypernetwork Modulation (`W0 x + U(g(c) ⊙ V x)`).
///
/// Preserves 100% VNNI prepacking on the fixed base `QuantLinearW8` `W0` while adding
/// context-dependent low-rank specialization (`V: [r, in_dim]`, `U: [out_dim, r]`, slow cached
/// context gate `g(c): [r]`) with **0 heap allocations** and `< 5%` compute overhead for
/// `r ∈ {4, 8, 16}`.
#[derive(Debug, Clone)]
pub struct FactorizedModulator {
    base: QuantLinearW8,
    v: Box<[f32]>,
    /// Stored transposed as `[rank, out_dim]` for contiguous SIMD AXPY into output rows.
    u_t: Box<[f32]>,
    rank: usize,
    gate_proj: Option<ContextGateProj>,
    fp32_tier: SimdTier,
}

impl FactorizedModulator {
    /// Builds a [`FactorizedModulator`] from a prepacked base [`QuantLinearW8`],
    /// `v` (`[rank, in_dim]` row-major), and `u` (`[out_dim, rank]` row-major).
    pub fn try_from_f32(
        base: QuantLinearW8,
        v: &[f32],
        u: &[f32],
        rank: usize,
    ) -> Result<Self, &'static str> {
        if rank == 0 {
            return Err("FactorizedModulator: rank must be > 0");
        }
        let in_dim = base.in_dim();
        let out_dim = base.out_dim();
        let need_v = rank
            .checked_mul(in_dim)
            .ok_or("FactorizedModulator: rank * in_dim overflow")?;
        let need_u = out_dim
            .checked_mul(rank)
            .ok_or("FactorizedModulator: out_dim * rank overflow")?;
        if v.len() != need_v {
            return Err("FactorizedModulator: v.len() must equal rank * in_dim");
        }
        if u.len() != need_u {
            return Err("FactorizedModulator: u.len() must equal out_dim * rank");
        }
        if v.iter().any(|x| !x.is_finite()) || u.iter().any(|x| !x.is_finite()) {
            return Err("FactorizedModulator: non-finite value in v or u");
        }
        let mut u_t = vec![0.0f32; need_u];
        for o in 0..out_dim {
            for k in 0..rank {
                u_t[k * out_dim + o] = u[o * rank + k];
            }
        }
        Ok(Self {
            base,
            v: Box::<[f32]>::from(v),
            u_t: u_t.into_boxed_slice(),
            rank,
            gate_proj: None,
            fp32_tier: active_tier(),
        })
    }

    /// Panicking convenience wrapper around [`Self::try_from_f32`].
    pub fn from_f32(base: QuantLinearW8, v: &[f32], u: &[f32], rank: usize) -> Self {
        Self::try_from_f32(base, v, u, rank).expect("valid FactorizedModulator arguments")
    }

    /// Attaches an optional slow context gate linear projection `g(c) = c @ gate_w + gate_b`
    /// (`gate_w: [cond_dim, rank]`, `gate_b: [rank]`) for cached [`Self::eval_gate_into`].
    pub fn with_context_gate(
        mut self,
        gate_w: &[f32],
        gate_b: &[f32],
        cond_dim: usize,
    ) -> Result<Self, &'static str> {
        if cond_dim == 0 {
            return Err("FactorizedModulator: cond_dim must be > 0");
        }
        let need_w = cond_dim
            .checked_mul(self.rank)
            .ok_or("FactorizedModulator: cond_dim * rank overflow")?;
        if gate_w.len() != need_w || gate_b.len() != self.rank {
            return Err("FactorizedModulator: gate_w/gate_b length mismatch");
        }
        if gate_w.iter().any(|x| !x.is_finite()) || gate_b.iter().any(|x| !x.is_finite()) {
            return Err("FactorizedModulator: non-finite value in gate_w or gate_b");
        }
        self.gate_proj = Some(ContextGateProj {
            weight: Box::<[f32]>::from(gate_w),
            bias: Box::<[f32]>::from(gate_b),
            cond_dim,
        });
        Ok(self)
    }

    #[inline]
    pub fn with_fp32_tier(mut self, tier: SimdTier) -> Self {
        tier.assert_supported();
        self.fp32_tier = tier;
        self
    }

    #[inline]
    pub const fn in_dim(&self) -> usize {
        self.base.in_dim()
    }

    #[inline]
    pub const fn out_dim(&self) -> usize {
        self.base.out_dim()
    }

    #[inline]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub const fn base(&self) -> &QuantLinearW8 {
        &self.base
    }

    #[inline]
    pub fn ram_bytes(&self) -> usize {
        let gate_bytes = self.gate_proj.as_ref().map_or(0, |gp| {
            (gp.weight.len() + gp.bias.len()) * core::mem::size_of::<f32>()
        });
        self.base.ram_bytes()
            + (self.v.len() + self.u_t.len()) * core::mem::size_of::<f32>()
            + gate_bytes
    }

    /// Evaluates slow context gate `out_gate[..rank] = cond @ gate_w + gate_b` with 0 heap allocs.
    /// Rejects non-finite conditioning inputs or overflowing gate outputs without writing NaN/Inf.
    #[inline]
    pub fn eval_gate_into(&self, cond: &[f32], out_gate: &mut [f32]) -> Result<(), &'static str> {
        let gp = self
            .gate_proj
            .as_ref()
            .ok_or("FactorizedModulator: no context gate projection attached")?;
        if cond.len() < gp.cond_dim || out_gate.len() < self.rank {
            return Err("FactorizedModulator::eval_gate_into: buffer too short");
        }
        let cond = &cond[..gp.cond_dim];
        if cond.iter().any(|v| !v.is_finite()) {
            return Err("FactorizedModulator::eval_gate_into: non-finite conditioning input");
        }
        if self.rank <= 64 {
            let mut tmp = [0.0f32; 64];
            for (k, slot) in tmp.iter_mut().enumerate().take(self.rank) {
                let mut acc = gp.bias[k];
                for (i, &ci) in cond.iter().enumerate() {
                    acc = ci.mul_add(gp.weight[i * self.rank + k], acc);
                }
                if !acc.is_finite() {
                    return Err(
                        "FactorizedModulator::eval_gate_into: non-finite gate output (overflow)",
                    );
                }
                *slot = acc;
            }
            out_gate[..self.rank].copy_from_slice(&tmp[..self.rank]);
        } else {
            for k in 0..self.rank {
                let mut acc = gp.bias[k];
                for (i, &ci) in cond.iter().enumerate() {
                    acc = ci.mul_add(gp.weight[i * self.rank + k], acc);
                }
                if !acc.is_finite() {
                    return Err(
                        "FactorizedModulator::eval_gate_into: non-finite gate output (overflow)",
                    );
                }
            }
            for (k, dst) in out_gate.iter_mut().enumerate().take(self.rank) {
                let mut acc = gp.bias[k];
                for (i, &ci) in cond.iter().enumerate() {
                    acc = ci.mul_add(gp.weight[i * self.rank + k], acc);
                }
                *dst = acc;
            }
        }
        Ok(())
    }

    /// Zero-allocation modulated forward pass: `out = W0 x (+ bias) + U(gate ⊙ (V x))`
    /// using cached slow context gate `gate[..rank]`.
    #[inline]
    pub fn forward_modulated_into(
        &self,
        x: &[f32],
        gate: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_modulated_impl::<false>(x, gate, rows, scratch, out, self.base.backend());
    }

    /// Zero-allocation NNZ-sparse modulated forward pass using `base.forward_nnz` for `W0 x`.
    #[inline]
    pub fn forward_modulated_nnz_into(
        &self,
        x: &[f32],
        gate: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
    ) {
        self.forward_modulated_impl::<true>(x, gate, rows, scratch, out, self.base.backend());
    }

    /// Backend-explicit [`Self::forward_modulated_into`] for parity testing.
    #[inline]
    pub fn forward_modulated_with_backend(
        &self,
        x: &[f32],
        gate: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_modulated_impl::<false>(x, gate, rows, scratch, out, backend);
    }

    /// Backend-explicit [`Self::forward_modulated_nnz_into`] for parity testing.
    #[inline]
    pub fn forward_modulated_nnz_with_backend(
        &self,
        x: &[f32],
        gate: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert_backend_supported(backend);
        self.forward_modulated_impl::<true>(x, gate, rows, scratch, out, backend);
    }

    #[inline]
    fn forward_modulated_impl<const USE_NNZ: bool>(
        &self,
        x: &[f32],
        gate: &[f32],
        rows: usize,
        scratch: &mut QuantLinearScratch,
        out: &mut [f32],
        backend: VnniBackend,
    ) {
        assert!(
            gate.len() >= self.rank,
            "FactorizedModulator: gate.len()={} < rank={}",
            gate.len(),
            self.rank
        );
        let gate_sl = &gate[..self.rank];
        assert!(
            gate_sl.iter().all(|v| v.is_finite()),
            "FactorizedModulator: non-finite value in cached gate"
        );
        if rows == 0 {
            return;
        }
        let in_dim = self.in_dim();
        let out_dim = self.out_dim();
        if USE_NNZ {
            self.base.forward_nnz_impl::<false>(x, rows, scratch, out, backend);
        } else {
            self.base.forward_impl::<false>(x, rows, scratch, out, backend);
        }
        for r in 0..rows {
            let xr = &x[r * in_dim..(r + 1) * in_dim];
            let or = &mut out[r * out_dim..(r + 1) * out_dim];
            simd::low_rank_modulate_row(
                self.fp32_tier,
                xr,
                &self.v,
                &self.u_t,
                gate_sl,
                self.rank,
                in_dim,
                out_dim,
                or,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{active_tier, gemm_packed64, pack_matrix_o64};
    use cortex_env::SplitMix64;

    fn supported_backends() -> Vec<VnniBackend> {
        let mut backends = vec![VnniBackend::Scalar];
        if has_avx2_u7() {
            backends.push(VnniBackend::Avx2);
        }
        if has_avx_vnni() {
            backends.push(VnniBackend::AvxVnni);
        }
        if has_avx512_vnni() {
            backends.push(VnniBackend::Avx512Vnni);
        }
        backends
    }

    fn gen_vec(rng: &mut SplitMix64, len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
            .collect()
    }

    fn fp32_matmul_ref(
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * out_dim];
        for r in 0..rows {
            for o in 0..out_dim {
                let mut acc = bias.map_or(0.0f64, |b| b[o] as f64);
                for k in 0..in_dim {
                    acc += (x[r * in_dim + k] as f64) * (w[k * out_dim + o] as f64);
                }
                out[r * out_dim + o] = acc as f32;
            }
        }
        out
    }

    fn mae_and_cosine(pred: &[f32], target: &[f32]) -> (f32, f32) {
        assert_eq!(pred.len(), target.len());
        let mut abs_sum = 0.0f64;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in pred.iter().zip(target.iter()) {
            let af = a as f64;
            let bf = b as f64;
            abs_sum += (af - bf).abs();
            dot += af * bf;
            na += af * af;
            nb += bf * bf;
        }
        let mae = (abs_sum / pred.len().max(1) as f64) as f32;
        let cos = if na > 0.0 && nb > 0.0 {
            (dot / (na.sqrt() * nb.sqrt())) as f32
        } else {
            1.0
        };
        (mae, cos)
    }

    #[test]
    fn quant_linear_validation_errors_and_zero_rows() {
        assert!(QuantLinearW8::try_from_f32_row_major(&[], None, 0, 8).is_err());
        assert!(QuantLinearW8::try_from_f32_row_major(&[], None, 8, 0).is_err());
        assert!(QuantLinearW8::try_from_f32_row_major(&[0.0; 15], None, 4, 4).is_err());
        assert!(QuantLinearW8::try_from_f32_row_major(&[0.0; 16], Some(&[0.0; 3]), 4, 4).is_err());

        assert!(QuantLinearW4::try_from_f32_row_major(&[], None, 0, 8).is_err());
        assert!(QuantLinearW4::try_from_f32_row_major(&[], None, 8, 0).is_err());
        assert!(QuantLinearW4::try_from_f32_row_major(&[0.0; 17], None, 4, 4).is_err());
        assert!(QuantLinearW4::try_from_f32_row_major(&[0.0; 16], Some(&[0.0; 5]), 4, 4).is_err());

        // Non-finite weights / bias must be rejected cleanly with Err instead of silently zeroing.
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_w = [0.25f32; 16];
            bad_w[5] = bad_val;
            let all_bad = [bad_val; 16];
            let mut bad_b = [0.0f32; 4];
            bad_b[2] = bad_val;
            assert!(QuantLinearW8::try_from_f32_row_major(&bad_w, None, 4, 4).is_err());
            assert!(QuantLinearW8::try_from_f32_row_major(&all_bad, None, 4, 4).is_err());
            assert!(QuantLinearW8::try_from_f32_row_major(&[0.25; 16], Some(&bad_b), 4, 4).is_err());
            assert!(QuantLinearW4::try_from_f32_row_major(&bad_w, None, 4, 4).is_err());
            assert!(QuantLinearW4::try_from_f32_row_major(&all_bad, None, 4, 4).is_err());
            assert!(QuantLinearW4::try_from_f32_row_major(&[0.25; 16], Some(&bad_b), 4, 4).is_err());
        }
        // Finite weight overflowing FP16 group scale (`1e6 / 7 > 65504`) must fail QuantLinearW4 cleanly.
        let mut f16_overflow = [0.25f32; 16];
        f16_overflow[3] = 1e6f32;
        assert!(QuantLinearW4::try_from_f32_row_major(&f16_overflow, None, 4, 4).is_err());

        let w8 = QuantLinearW8::from_f32_row_major(&[0.25; 16], Some(&[1.0; 4]), 4, 4);
        let w4 = QuantLinearW4::from_f32_row_major(&[0.25; 16], Some(&[1.0; 4]), 4, 4);
        assert_eq!((w8.in_dim(), w8.out_dim()), (4, 4));
        assert_eq!((w4.in_dim(), w4.out_dim()), (4, 4));

        // rows == 0 is a clean no-op without touching out.
        let mut scratch = QuantLinearScratch::default();
        let mut out = [42.0f32; 4];
        w8.forward(&[], 0, &mut scratch, &mut out);
        w8.forward_add_residual(&[], 0, &mut scratch, &mut out);
        scratch.quantize_w8(&[], 0, 4);
        w8.forward_prequant(0, &scratch, &mut out);
        w8.forward_prequant_add_residual(0, &scratch, &mut out);
        w4.forward(&[], 0, &mut scratch, &mut out);
        w4.forward_add_residual(&[], 0, &mut scratch, &mut out);
        scratch.quantize_w4(&[], 0, 4);
        w4.forward_prequant(0, &scratch, &mut out);
        w4.forward_prequant_add_residual(0, &scratch, &mut out);
        assert_eq!(out, [42.0f32; 4]);
    }

    #[test]
    fn quant_linear_w8_and_w4_bit_exact_across_all_backends() {
        let backends = supported_backends();
        let shapes: &[(usize, usize, usize)] = &[
            (1, 13, 7),
            (3, 13, 7),
            (7, 32, 32),
            (16, 32, 48),
            (1, 96, 64),
            (7, 96, 128),
            (64, 96, 128),
            (64, 128, 48),
            (1, 768, 1344),
            (3, 768, 32),
        ];

        let mut rng = SplitMix64::new(33_001);
        let mut scratch = QuantLinearScratch::default();

        for &(rows, in_dim, out_dim) in shapes {
            let w_f32 = gen_vec(&mut rng, in_dim * out_dim, 0.5 / (in_dim as f32).sqrt());
            let b_f32 = gen_vec(&mut rng, out_dim, 0.25);
            let x_f32 = gen_vec(&mut rng, rows * in_dim, 1.5);
            let res_init = gen_vec(&mut rng, rows * out_dim, 0.75);

            for &with_bias in &[false, true] {
                let bias_opt = with_bias.then_some(b_f32.as_slice());
                let l_w8 = QuantLinearW8::from_f32_row_major(&w_f32, bias_opt, in_dim, out_dim);
                let l_w4 = QuantLinearW4::from_f32_row_major(&w_f32, bias_opt, in_dim, out_dim);

                // Scalar reference for W8 and W4 (both direct and residual).
                let mut ref_w8 = vec![0.0f32; rows * out_dim];
                let mut ref_w8_res = res_init.clone();
                l_w8.forward_with_backend(&x_f32, rows, &mut scratch, &mut ref_w8, VnniBackend::Scalar);
                l_w8.forward_add_residual_with_backend(
                    &x_f32,
                    rows,
                    &mut scratch,
                    &mut ref_w8_res,
                    VnniBackend::Scalar,
                );

                let mut ref_w4 = vec![0.0f32; rows * out_dim];
                let mut ref_w4_res = res_init.clone();
                l_w4.forward_with_backend(&x_f32, rows, &mut scratch, &mut ref_w4, VnniBackend::Scalar);
                l_w4.forward_add_residual_with_backend(
                    &x_f32,
                    rows,
                    &mut scratch,
                    &mut ref_w4_res,
                    VnniBackend::Scalar,
                );

                for &backend in &backends {
                    // --- W8 direct + prequant + residual ---
                    let mut got_w8 = vec![0.0f32; rows * out_dim];
                    l_w8.forward_with_backend(&x_f32, rows, &mut scratch, &mut got_w8, backend);
                    for i in 0..got_w8.len() {
                        assert_eq!(
                            got_w8[i].to_bits(),
                            ref_w8[i].to_bits(),
                            "W8 forward mismatch: shape=({rows},{in_dim},{out_dim}) bias={with_bias} backend={backend:?} idx={i}: {} vs {}",
                            got_w8[i],
                            ref_w8[i]
                        );
                    }

                    let mut got_w8_res = res_init.clone();
                    l_w8.forward_add_residual_with_backend(
                        &x_f32,
                        rows,
                        &mut scratch,
                        &mut got_w8_res,
                        backend,
                    );
                    for i in 0..got_w8_res.len() {
                        assert_eq!(
                            got_w8_res[i].to_bits(),
                            ref_w8_res[i].to_bits(),
                            "W8 residual mismatch: shape=({rows},{in_dim},{out_dim}) bias={with_bias} backend={backend:?} idx={i}"
                        );
                    }

                    scratch.quantize_w8_with_backend(&x_f32, rows, in_dim, backend);
                    let mut got_w8_pq = vec![0.0f32; rows * out_dim];
                    l_w8.forward_prequant_with_backend(rows, &scratch, &mut got_w8_pq, backend);
                    let mut got_w8_pq_res = res_init.clone();
                    l_w8.forward_prequant_add_residual_with_backend(
                        rows,
                        &scratch,
                        &mut got_w8_pq_res,
                        backend,
                    );
                    for i in 0..got_w8_pq.len() {
                        assert_eq!(got_w8_pq[i].to_bits(), ref_w8[i].to_bits());
                        assert_eq!(got_w8_pq_res[i].to_bits(), ref_w8_res[i].to_bits());
                    }

                    // --- W4 direct + prequant + residual ---
                    let mut got_w4 = vec![0.0f32; rows * out_dim];
                    l_w4.forward_with_backend(&x_f32, rows, &mut scratch, &mut got_w4, backend);
                    for i in 0..got_w4.len() {
                        assert_eq!(
                            got_w4[i].to_bits(),
                            ref_w4[i].to_bits(),
                            "W4 forward mismatch: shape=({rows},{in_dim},{out_dim}) bias={with_bias} backend={backend:?} idx={i}: {} vs {}",
                            got_w4[i],
                            ref_w4[i]
                        );
                    }

                    let mut got_w4_res = res_init.clone();
                    l_w4.forward_add_residual_with_backend(
                        &x_f32,
                        rows,
                        &mut scratch,
                        &mut got_w4_res,
                        backend,
                    );
                    for i in 0..got_w4_res.len() {
                        assert_eq!(
                            got_w4_res[i].to_bits(),
                            ref_w4_res[i].to_bits(),
                            "W4 residual mismatch: shape=({rows},{in_dim},{out_dim}) bias={with_bias} backend={backend:?} idx={i}"
                        );
                    }

                    scratch.quantize_w4_with_backend(&x_f32, rows, in_dim, backend);
                    let mut got_w4_pq = vec![0.0f32; rows * out_dim];
                    l_w4.forward_prequant_with_backend(rows, &scratch, &mut got_w4_pq, backend);
                    let mut got_w4_pq_res = res_init.clone();
                    l_w4.forward_prequant_add_residual_with_backend(
                        rows,
                        &scratch,
                        &mut got_w4_pq_res,
                        backend,
                    );
                    for i in 0..got_w4_pq.len() {
                        assert_eq!(got_w4_pq[i].to_bits(), ref_w4[i].to_bits());
                        assert_eq!(got_w4_pq_res[i].to_bits(), ref_w4_res[i].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn quant_linear_w8_and_w4_accuracy_vs_fp32_and_ram_savings() {
        let mut rng = SplitMix64::new(33_002);
        let shapes: &[(usize, usize, usize)] = &[
            (1, 768, 1344),
            (1, 96, 128),
            (64, 96, 128),
            (64, 128, 48),
            (5, 13, 7),
        ];

        for &(rows, in_dim, out_dim) in shapes {
            let w_f32 = gen_vec(&mut rng, in_dim * out_dim, 0.5 / (in_dim as f32).sqrt());
            let b_f32 = gen_vec(&mut rng, out_dim, 0.1);
            let x_f32 = gen_vec(&mut rng, rows * in_dim, 1.0);

            let ref_fp32 = fp32_matmul_ref(&x_f32, &w_f32, Some(&b_f32), rows, in_dim, out_dim);
            let l_w8 = QuantLinearW8::from_f32_row_major(&w_f32, Some(&b_f32), in_dim, out_dim);
            let l_w4 = QuantLinearW4::from_f32_row_major(&w_f32, Some(&b_f32), in_dim, out_dim);

            let mut scratch = QuantLinearScratch::for_dims(rows, in_dim);
            let mut out_w8 = vec![0.0f32; rows * out_dim];
            let mut out_w4 = vec![0.0f32; rows * out_dim];
            l_w8.forward(&x_f32, rows, &mut scratch, &mut out_w8);
            l_w4.forward(&x_f32, rows, &mut scratch, &mut out_w4);

            let (mae_w8, cos_w8) = mae_and_cosine(&out_w8, &ref_fp32);
            let (mae_w4, cos_w4) = mae_and_cosine(&out_w4, &ref_fp32);

            assert!(
                cos_w8 > 0.999,
                "W8 cosine too low on ({rows},{in_dim},{out_dim}): cos={cos_w8} mae={mae_w8}"
            );
            assert!(
                cos_w4 > 0.98,
                "W4 cosine too low on ({rows},{in_dim},{out_dim}): cos={cos_w4} mae={mae_w4}"
            );
            if in_dim >= 96 && out_dim >= 48 {
                let fp32_bytes = (in_dim * out_dim + out_dim) * 4;
                assert!(
                    l_w4.ram_bytes() < l_w8.ram_bytes() && l_w8.ram_bytes() < fp32_bytes,
                    "expected W4 < W8 < FP32 RAM on ({in_dim}->{out_dim}): w4={} w8={} fp32={}",
                    l_w4.ram_bytes(),
                    l_w8.ram_bytes(),
                    fp32_bytes
                );
            }
        }
    }

    #[test]
    fn quant_linear_prequant_shared_input_matches_direct() {
        let mut rng = SplitMix64::new(33_003);
        let rows = 8usize;
        let in_dim = 96usize;
        let w_a = gen_vec(&mut rng, in_dim * 128, 0.08);
        let b_a = gen_vec(&mut rng, 128, 0.05);
        let w_b = gen_vec(&mut rng, in_dim * 48, 0.08);
        let x = gen_vec(&mut rng, rows * in_dim, 1.0);

        let w8_a = QuantLinearW8::from_f32_row_major(&w_a, Some(&b_a), in_dim, 128);
        let w8_b = QuantLinearW8::from_f32_row_major(&w_b, None, in_dim, 48);
        let w4_a = QuantLinearW4::from_f32_row_major(&w_a, Some(&b_a), in_dim, 128);
        let w4_b = QuantLinearW4::from_f32_row_major(&w_b, None, in_dim, 48);

        let mut scratch = QuantLinearScratch::default();
        let (mut d_w8_a, mut d_w8_b) = (vec![0.0; rows * 128], vec![0.0; rows * 48]);
        w8_a.forward(&x, rows, &mut scratch, &mut d_w8_a);
        w8_b.forward(&x, rows, &mut scratch, &mut d_w8_b);

        scratch.quantize_w8(&x, rows, in_dim);
        let (mut p_w8_a, mut p_w8_b) = (vec![0.0; rows * 128], vec![0.0; rows * 48]);
        w8_a.forward_prequant(rows, &scratch, &mut p_w8_a);
        w8_b.forward_prequant(rows, &scratch, &mut p_w8_b);
        assert_eq!(
            d_w8_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            p_w8_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            d_w8_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            p_w8_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        let (mut d_w4_a, mut d_w4_b) = (vec![0.0; rows * 128], vec![0.0; rows * 48]);
        w4_a.forward(&x, rows, &mut scratch, &mut d_w4_a);
        w4_b.forward(&x, rows, &mut scratch, &mut d_w4_b);

        scratch.quantize_w4(&x, rows, in_dim);
        let (mut p_w4_a, mut p_w4_b) = (vec![0.0; rows * 128], vec![0.0; rows * 48]);
        w4_a.forward_prequant(rows, &scratch, &mut p_w4_a);
        w4_b.forward_prequant(rows, &scratch, &mut p_w4_b);
        assert_eq!(
            d_w4_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            p_w4_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            d_w4_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            p_w4_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    #[ignore]
    fn wave33b_dense_quant_bench() {
        use std::hint::black_box;
        use std::time::Instant;

        let fp32_tier = active_tier();
        let vnni_backend = active_vnni_backend();
        eprintln!(
            "[Wave 33B Dense Quant Bench] fp32_tier={:?} ({}) | vnni_backend={:?} ({})",
            fp32_tier,
            fp32_tier.name(),
            vnni_backend,
            vnni_backend.name()
        );

        let cases: &[(&str, usize, usize, usize, usize, usize)] = &[
            // (label, rows, in_dim, out_dim, inner_iters, samples)
            ("ItemForge_768x1344_b1", 1, 768, 1344, 32, 200),
            ("CodeDungeon_96x128_b1", 1, 96, 128, 256, 200),
            ("CodeDungeon_96x128_b64", 64, 96, 128, 32, 200),
            ("CodeDungeon_128x48_b1", 1, 128, 48, 256, 200),
            ("CodeDungeon_128x48_b64", 64, 128, 48, 32, 200),
        ];

        let mut rng = SplitMix64::new(33_9800);
        for &(label, rows, in_dim, out_dim, inner_iters, samples) in cases {
            let w_f32 = gen_vec(&mut rng, in_dim * out_dim, 0.5 / (in_dim as f32).sqrt());
            let b_f32 = gen_vec(&mut rng, out_dim, 0.1);
            let x_f32 = gen_vec(&mut rng, rows * in_dim, 1.0);

            let w_packed = pack_matrix_o64(&w_f32, in_dim, out_dim);
            let fp32_ram = w_packed.as_slice().len() * 4 + b_f32.len() * 4;
            let l_w8 = QuantLinearW8::from_f32_row_major(&w_f32, Some(&b_f32), in_dim, out_dim);
            let l_w4 = QuantLinearW4::from_f32_row_major(&w_f32, Some(&b_f32), in_dim, out_dim);

            let mut scratch = QuantLinearScratch::for_dims(rows, in_dim);
            let mut out_fp32 = vec![0.0f32; rows * out_dim];
            let mut out_w8 = vec![0.0f32; rows * out_dim];
            let mut out_w4 = vec![0.0f32; rows * out_dim];

            // Reference outputs + accuracy
            gemm_packed64(
                fp32_tier,
                rows,
                in_dim,
                out_dim,
                &x_f32,
                w_packed.as_slice(),
                &b_f32,
                &mut out_fp32,
            );
            l_w8.forward(&x_f32, rows, &mut scratch, &mut out_w8);
            l_w4.forward(&x_f32, rows, &mut scratch, &mut out_w4);

            let (mae_w8, cos_w8) = mae_and_cosine(&out_w8, &out_fp32);
            let (mae_w4, cos_w4) = mae_and_cosine(&out_w4, &out_fp32);

            // Warmup
            for _ in 0..inner_iters * 4 {
                gemm_packed64(
                    fp32_tier,
                    rows,
                    in_dim,
                    out_dim,
                    black_box(&x_f32),
                    black_box(w_packed.as_slice()),
                    black_box(&b_f32),
                    black_box(&mut out_fp32),
                );
                l_w8.forward(
                    black_box(&x_f32),
                    rows,
                    &mut scratch,
                    black_box(&mut out_w8),
                );
                l_w4.forward(
                    black_box(&x_f32),
                    rows,
                    &mut scratch,
                    black_box(&mut out_w4),
                );
            }

            // Interleaved A/B/C timing (every sample includes u7 activation quantization!).
            let mut t_fp32 = Vec::with_capacity(samples);
            let mut t_w8 = Vec::with_capacity(samples);
            let mut t_w4 = Vec::with_capacity(samples);

            for _ in 0..samples {
                let t0 = Instant::now();
                for _ in 0..inner_iters {
                    gemm_packed64(
                        fp32_tier,
                        rows,
                        in_dim,
                        out_dim,
                        black_box(&x_f32),
                        black_box(w_packed.as_slice()),
                        black_box(&b_f32),
                        black_box(&mut out_fp32),
                    );
                }
                t_fp32.push(t0.elapsed().as_secs_f64() * 1e6 / inner_iters as f64);

                let t1 = Instant::now();
                for _ in 0..inner_iters {
                    l_w8.forward(
                        black_box(&x_f32),
                        rows,
                        &mut scratch,
                        black_box(&mut out_w8),
                    );
                }
                t_w8.push(t1.elapsed().as_secs_f64() * 1e6 / inner_iters as f64);

                let t2 = Instant::now();
                for _ in 0..inner_iters {
                    l_w4.forward(
                        black_box(&x_f32),
                        rows,
                        &mut scratch,
                        black_box(&mut out_w4),
                    );
                }
                t_w4.push(t2.elapsed().as_secs_f64() * 1e6 / inner_iters as f64);
            }

            let pct = |v: &mut Vec<f64>| -> (f64, f64) {
                v.sort_by(|a, b| a.total_cmp(b));
                let p50 = v[v.len() / 2];
                let p95 = v[(v.len() * 95) / 100];
                (p50, p95)
            };

            let (fp_p50, fp_p95) = pct(&mut t_fp32);
            let (w8_p50, w8_p95) = pct(&mut t_w8);
            let (w4_p50, w4_p95) = pct(&mut t_w4);

            eprintln!(
                "[{label}] rows={rows} {in_dim}->{out_dim} | \
                 FP32: p50={fp_p50:.3}us p95={fp_p95:.3}us ({:.4}us/u) ram={fp32_ram}B | \
                 W8: p50={w8_p50:.3}us p95={w8_p95:.3}us ({:.4}us/u) {:.2}x ram={}B ({:.2}x) mae={mae_w8:.5} cos={cos_w8:.5} | \
                 W4: p50={w4_p50:.3}us p95={w4_p95:.3}us ({:.4}us/u) {:.2}x ram={}B ({:.2}x) mae={mae_w4:.5} cos={cos_w4:.5}",
                fp_p50 / rows as f64,
                w8_p50 / rows as f64,
                fp_p50 / w8_p50,
                l_w8.ram_bytes(),
                fp32_ram as f64 / l_w8.ram_bytes() as f64,
                w4_p50 / rows as f64,
                fp_p50 / w4_p50,
                l_w4.ram_bytes(),
                fp32_ram as f64 / l_w4.ram_bytes() as f64,
            );
        }
    }
}
