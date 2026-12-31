//! Zero-allocation, portable SIMD `CpuV4Net` (`AVX-512F+FMA` -> `AVX2+FMA` -> `Scalar`)
//! mirroring Burn `V4Model` with 1-lookup baked 2D PairBias LUT, lazy policy K/V cache,
//! and a ring-buffered `TrunkCache` keyed by `u64` state hash.

use core::sync::atomic::{AtomicUsize, Ordering};
use std::io;
use std::path::Path;

static NEXT_MODEL_GEN: AtomicUsize = AtomicUsize::new(1);

/// Allocates a globally unique, non-zero monotonic generation ID for CPU V4/MoE models.
/// Called only on construction, `Clone`, successful weight refresh, tier/backend change,
/// and mutable FFN access — never on the per-evaluation hot path.
#[inline]
pub(crate) fn next_model_gen() -> usize {
    loop {
        let id = NEXT_MODEL_GEN.fetch_add(1, Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

use cortex_env::SplitMix64;

use crate::config::LinearSlice;
use crate::layer0_delta_cache::Layer0DeltaCache;
use crate::math::{hl_gauss_expectation, sigmoid_f32};
use crate::simd::{self, AlignedBuf, SimdTier};
use crate::v4_config::{
    CbinFormat, MAX_V4_AUX_PROBS, MAX_V4_AUX_SCALARS, MatrixSlice, PairBiasSpec, RMS_NORM_EPS,
    V4Config, V4WeightLayout, VecSlice, load_cbin_v4, save_cbin_v4,
};

#[derive(Debug, Clone)]
pub(crate) struct PackedLinear {
    pub(crate) w: AlignedBuf,
    pub(crate) b: AlignedBuf,
}

#[derive(Debug, Clone)]
pub(crate) struct PackedSmolgen {
    /// Pre-transposed `[2 * n_heads, d_model]` rows for direct SIMD dot products against `h_0`.
    pub(crate) w_t: AlignedBuf,
    pub(crate) b: AlignedBuf,
}

impl PackedSmolgen {
    pub(crate) fn from_flat(sl: LinearSlice, flat: &[f32]) -> Self {
        let mut out = Self {
            w_t: AlignedBuf::zeros(sl.d_out * sl.d_in),
            b: AlignedBuf::zeros(sl.d_out),
        };
        out.update_from_flat(sl, flat);
        out
    }

    pub(crate) fn from_slices(w: &[f32], b: &[f32], d_in: usize, d_out: usize) -> Self {
        let mut out = Self {
            w_t: AlignedBuf::zeros(d_out * d_in),
            b: AlignedBuf::zeros(d_out),
        };
        out.update_from_slices(w, b, d_in, d_out);
        out
    }

    pub(crate) fn update_from_flat(&mut self, sl: LinearSlice, flat: &[f32]) {
        self.update_from_slices(
            &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
            &flat[sl.b_off..sl.b_off + sl.d_out],
            sl.d_in,
            sl.d_out,
        );
    }

    pub(crate) fn update_from_slices(&mut self, w: &[f32], b: &[f32], d_in: usize, d_out: usize) {
        let dst = self.w_t.as_mut_slice();
        for o in 0..d_out {
            let row = &mut dst[o * d_in..(o + 1) * d_in];
            for k in 0..d_in {
                row[k] = w[k * d_out + o];
            }
        }
        self.b.copy_from_slice_padded(b);
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PackedLayerV4 {
    pub(crate) norm1: AlignedBuf,
    pub(crate) qkv_w: AlignedBuf,
    pub(crate) o_w: AlignedBuf,
    pub(crate) norm2: AlignedBuf,
    pub(crate) gate_up_w: AlignedBuf,
    pub(crate) down_w: AlignedBuf,
    pub(crate) smolgen: Option<PackedSmolgen>,
}

#[derive(Debug, Clone)]
pub(crate) struct PackedV4Weights {
    pub(crate) enc_w: AlignedBuf,
    pub(crate) film_proj: Option<PackedLinear>,
    pub(crate) layers: Vec<PackedLayerV4>,
    pub(crate) final_norm: AlignedBuf,
    pub(crate) val_fc1: PackedLinear,
    pub(crate) val_fc2_w_pad: AlignedBuf,
    pub(crate) val_fc2_b_pad: AlignedBuf,
    pub(crate) val_out_pad: usize,
    pub(crate) act_proj: PackedLinear,
    /// Concatenated `[d_model, 4 * d_pol]` packed panels for `[pol_k | pol_v | actor | target]`.
    pub(crate) pol_kvat_w: AlignedBuf,
    pub(crate) pol_o: PackedLinear,
    pub(crate) pol_fc1: PackedLinear,
    pub(crate) pol_fc2_w0: AlignedBuf,
    pub(crate) pol_fc2_w1: AlignedBuf,
    pub(crate) pol_fc2_b: [f32; 2],
    /// Shared zero bias buffer for bias-free GEMMs (`len >= max(3*d_model, 2*d_ff, d_pol)`).
    pub(crate) zero_bias: AlignedBuf,
}

impl PackedV4Weights {
    fn from_flat(cfg: &V4Config, flat: &[f32]) -> Self {
        let layout = V4WeightLayout::compute(*cfg);
        assert_eq!(flat.len(), layout.total_params);

        let pack_mat = |sl: MatrixSlice| {
            simd::pack_matrix_o64(&flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out], sl.d_in, sl.d_out)
        };
        let pack_lin = |sl: LinearSlice| PackedLinear {
            w: simd::pack_matrix_o64(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                sl.d_in,
                sl.d_out,
            ),
            b: AlignedBuf::from_slice_padded(&flat[sl.b_off..sl.b_off + sl.d_out]),
        };
        let pack_vec =
            |sl: VecSlice| AlignedBuf::from_slice_padded(&flat[sl.off..sl.off + sl.len]);

        let layers = layout
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| PackedLayerV4 {
                norm1: pack_vec(l.norm1),
                qkv_w: pack_mat(l.qkv),
                o_w: pack_mat(l.o_proj),
                norm2: pack_vec(l.norm2),
                gate_up_w: pack_mat(l.gate_up),
                down_w: pack_mat(l.down),
                smolgen: layout
                    .smolgen_projs
                    .get(i)
                    .map(|&sl| PackedSmolgen::from_flat(sl, flat)),
            })
            .collect();

        // Pad val_fc2 output dim to a multiple of 16 and pack into [O/64, K, 64] panels.
        let val_out = cfg.val_out_dim();
        let val_out_pad = val_out.div_ceil(16) * 16;
        let mut val_fc2_w_pad = AlignedBuf::zeros(simd::pack_o64_len(cfg.d_model, val_out_pad));
        let mut val_fc2_b_pad = AlignedBuf::zeros(val_out_pad);
        Self::pack_val_fc2(
            cfg,
            layout.val_fc2,
            flat,
            val_out_pad,
            &mut val_fc2_w_pad,
            &mut val_fc2_b_pad,
        );

        // Pre-transpose pol_fc2 [d_pol, 2] -> two [d_pol] rows for SIMD dot products.
        let mut pol_fc2_w0 = AlignedBuf::zeros(cfg.d_pol);
        let mut pol_fc2_w1 = AlignedBuf::zeros(cfg.d_pol);
        let pol_fc2_b = Self::pack_pol_fc2(
            cfg,
            layout.pol_fc2,
            flat,
            &mut pol_fc2_w0,
            &mut pol_fc2_w1,
        );

        let zero_len = (3 * cfg.d_model).max(2 * cfg.d_ff).max(4 * cfg.d_pol);

        let mut pol_kvat_w = AlignedBuf::zeros(simd::pack_o64_len(cfg.d_model, 4 * cfg.d_pol));
        Self::pack_kvat_o64_into(
            &flat[layout.pol_k.w_off..layout.pol_k.w_off + cfg.d_model * cfg.d_pol],
            &flat[layout.pol_v.w_off..layout.pol_v.w_off + cfg.d_model * cfg.d_pol],
            &flat[layout.actor_proj.w_off..layout.actor_proj.w_off + cfg.d_model * cfg.d_pol],
            &flat[layout.target_proj.w_off..layout.target_proj.w_off + cfg.d_model * cfg.d_pol],
            cfg.d_model,
            cfg.d_pol,
            pol_kvat_w.as_mut_slice(),
        );

        Self {
            enc_w: pack_mat(layout.enc_proj),
            film_proj: layout.film_proj.map(pack_lin),
            layers,
            final_norm: pack_vec(layout.final_norm),
            val_fc1: pack_lin(layout.val_fc1),
            val_fc2_w_pad,
            val_fc2_b_pad,
            val_out_pad,
            act_proj: pack_lin(layout.act_proj),
            pol_kvat_w,
            pol_o: pack_lin(layout.pol_o),
            pol_fc1: pack_lin(layout.pol_fc1),
            pol_fc2_w0,
            pol_fc2_w1,
            pol_fc2_b,
            zero_bias: AlignedBuf::zeros(zero_len),
        }
    }

    /// Zero-allocation in-place repack for live Burn -> CPU weight sync.
    fn update_from_flat(&mut self, cfg: &V4Config, layout: &V4WeightLayout, flat: &[f32]) {
        assert_eq!(flat.len(), layout.total_params);

        let upd_mat = |dst: &mut AlignedBuf, sl: MatrixSlice| {
            simd::pack_matrix_o64_into(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                sl.d_in,
                sl.d_out,
                dst.as_mut_slice(),
            );
        };
        let upd_lin = |dst: &mut PackedLinear, sl: LinearSlice| {
            simd::pack_matrix_o64_into(
                &flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out],
                sl.d_in,
                sl.d_out,
                dst.w.as_mut_slice(),
            );
            dst.b
                .copy_from_slice_padded(&flat[sl.b_off..sl.b_off + sl.d_out]);
        };
        let upd_vec = |dst: &mut AlignedBuf, sl: VecSlice| {
            dst.copy_from_slice_padded(&flat[sl.off..sl.off + sl.len]);
        };

        upd_mat(&mut self.enc_w, layout.enc_proj);
        if let (Some(dst), Some(sl)) = (self.film_proj.as_mut(), layout.film_proj) {
            upd_lin(dst, sl);
        }
        for (i, (dst, sl)) in self.layers.iter_mut().zip(layout.layers.iter()).enumerate() {
            upd_vec(&mut dst.norm1, sl.norm1);
            upd_mat(&mut dst.qkv_w, sl.qkv);
            upd_mat(&mut dst.o_w, sl.o_proj);
            upd_vec(&mut dst.norm2, sl.norm2);
            upd_mat(&mut dst.gate_up_w, sl.gate_up);
            upd_mat(&mut dst.down_w, sl.down);
            if let (Some(sg_dst), Some(&sg_sl)) = (dst.smolgen.as_mut(), layout.smolgen_projs.get(i))
            {
                sg_dst.update_from_flat(sg_sl, flat);
            }
        }
        upd_vec(&mut self.final_norm, layout.final_norm);
        upd_lin(&mut self.val_fc1, layout.val_fc1);
        Self::pack_val_fc2(
            cfg,
            layout.val_fc2,
            flat,
            self.val_out_pad,
            &mut self.val_fc2_w_pad,
            &mut self.val_fc2_b_pad,
        );
        upd_lin(&mut self.act_proj, layout.act_proj);
        Self::pack_kvat_o64_into(
            &flat[layout.pol_k.w_off..layout.pol_k.w_off + cfg.d_model * cfg.d_pol],
            &flat[layout.pol_v.w_off..layout.pol_v.w_off + cfg.d_model * cfg.d_pol],
            &flat[layout.actor_proj.w_off..layout.actor_proj.w_off + cfg.d_model * cfg.d_pol],
            &flat[layout.target_proj.w_off..layout.target_proj.w_off + cfg.d_model * cfg.d_pol],
            cfg.d_model,
            cfg.d_pol,
            self.pol_kvat_w.as_mut_slice(),
        );
        upd_lin(&mut self.pol_o, layout.pol_o);
        upd_lin(&mut self.pol_fc1, layout.pol_fc1);
        self.pol_fc2_b = Self::pack_pol_fc2(
            cfg,
            layout.pol_fc2,
            flat,
            &mut self.pol_fc2_w0,
            &mut self.pol_fc2_w1,
        );
    }

    pub(crate) fn pack_kvat_o64_into(
        k_src: &[f32],
        v_src: &[f32],
        a_src: &[f32],
        t_src: &[f32],
        d_in: usize,
        d_pol: usize,
        dst: &mut [f32],
    ) {
        let total_out = 4 * d_pol;
        let n_panels = total_out.div_ceil(64);
        let panel_elems = d_in * 64;
        let srcs = [k_src, v_src, a_src, t_src];
        for p in 0..n_panels {
            let col0 = p * 64;
            let p_dst = &mut dst[p * panel_elems..(p + 1) * panel_elems];
            let s_idx = col0 / d_pol;
            let local_col = col0 % d_pol;
            if col0 + 64 <= total_out && local_col + 64 <= d_pol {
                let src = srcs[s_idx];
                for k in 0..d_in {
                    let s = k * d_pol + local_col;
                    let d = k * 64;
                    p_dst[d..d + 64].copy_from_slice(&src[s..s + 64]);
                }
            } else {
                for k in 0..d_in {
                    let d = k * 64;
                    for j in 0..64 {
                        let col = col0 + j;
                        p_dst[d + j] = if col < total_out {
                            srcs[col / d_pol][k * d_pol + (col % d_pol)]
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
    }

    pub(crate) fn pack_val_fc2_slices(
        cfg: &V4Config,
        vw: &[f32],
        vb: &[f32],
        val_out_pad: usize,
        w_pad: &mut AlignedBuf,
        b_pad: &mut AlignedBuf,
    ) {
        let val_out = cfg.val_out_dim();
        let vdst = w_pad.as_mut_slice();
        let n_panels = val_out_pad.div_ceil(64);
        let panel_elems = cfg.d_model * 64;
        for p in 0..n_panels {
            let col = p * 64;
            let valid = val_out.saturating_sub(col).min(64);
            let p_dst = &mut vdst[p * panel_elems..(p + 1) * panel_elems];
            for k in 0..cfg.d_model {
                let d = k * 64;
                if valid > 0 {
                    let s = k * val_out + col;
                    p_dst[d..d + valid].copy_from_slice(&vw[s..s + valid]);
                }
                if valid < 64 {
                    p_dst[d + valid..d + 64].fill(0.0);
                }
            }
        }
        let bdst = b_pad.as_mut_slice();
        bdst.fill(0.0);
        bdst[..val_out].copy_from_slice(vb);
    }

    pub(crate) fn pack_val_fc2(
        cfg: &V4Config,
        vsl: LinearSlice,
        flat: &[f32],
        val_out_pad: usize,
        w_pad: &mut AlignedBuf,
        b_pad: &mut AlignedBuf,
    ) {
        let val_out = cfg.val_out_dim();
        Self::pack_val_fc2_slices(
            cfg,
            &flat[vsl.w_off..vsl.w_off + cfg.d_model * val_out],
            &flat[vsl.b_off..vsl.b_off + val_out],
            val_out_pad,
            w_pad,
            b_pad,
        );
    }

    pub(crate) fn pack_pol_fc2_slices(
        cfg: &V4Config,
        pw: &[f32],
        pb: [f32; 2],
        w0: &mut AlignedBuf,
        w1: &mut AlignedBuf,
    ) -> [f32; 2] {
        let d0 = w0.as_mut_slice();
        let d1 = w1.as_mut_slice();
        for i in 0..cfg.d_pol {
            d0[i] = pw[i * 2];
            d1[i] = pw[i * 2 + 1];
        }
        pb
    }

    pub(crate) fn pack_pol_fc2(
        cfg: &V4Config,
        psl: LinearSlice,
        flat: &[f32],
        w0: &mut AlignedBuf,
        w1: &mut AlignedBuf,
    ) -> [f32; 2] {
        Self::pack_pol_fc2_slices(
            cfg,
            &flat[psl.w_off..psl.w_off + cfg.d_pol * 2],
            [flat[psl.b_off], flat[psl.b_off + 1]],
            w0,
            w1,
        )
    }
}

/// Default per-chunk token cap for batched FP32 `CpuV4Net` inference (empirically optimal L2 cap on Zen-5).
pub const DEFAULT_FP32_BATCH_CHUNK_TOKENS: usize = 128;

/// Borrowed view of one V4 state for zero-copy multi-state batched inference.
#[derive(Debug, Clone, Copy)]
pub struct V4StateRef<'a> {
    pub entities_flat: &'a [f32],
    pub entity_mask: &'a [f32],
    pub pair_codes: &'a [u32],
    pub goal: &'a [f32],
}

/// Maximum supported recursive refinement passes (`K in 1..=4`).
pub const MAX_V4_REFINEMENT_PASSES: u8 = 4;

/// Configuration for parameter-free weight-tied recursive trunk refinement (`TRM`-style unroll).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V4Refinement {
    max_passes: u8,
    tau_margin: f32,
    tau_entropy: f32,
    fixed: bool,
}

impl V4Refinement {
    /// Creates an adaptive refinement config with `max_passes in 1..=4`, finite `tau_margin >= 0.0`
    /// (`0.0` disables the policy margin trigger), and finite `tau_entropy in [0.0, 1.0]`
    /// (`1.0` disables the HL-Gauss entropy trigger).
    pub fn new(max_passes: u8, tau_margin: f32, tau_entropy: f32) -> Result<Self, String> {
        if !(1..=MAX_V4_REFINEMENT_PASSES).contains(&max_passes) {
            return Err(format!(
                "V4Refinement: max_passes {max_passes} must be in 1..={MAX_V4_REFINEMENT_PASSES}"
            ));
        }
        if !tau_margin.is_finite() || tau_margin < 0.0 {
            return Err(format!(
                "V4Refinement: tau_margin {tau_margin} must be finite and >= 0.0"
            ));
        }
        if !tau_entropy.is_finite() || !(0.0..=1.0).contains(&tau_entropy) {
            return Err(format!(
                "V4Refinement: tau_entropy {tau_entropy} must be finite and in [0.0, 1.0]"
            ));
        }
        Ok(Self {
            max_passes,
            tau_margin,
            tau_entropy,
            fixed: false,
        })
    }

    /// Fixed-pass refinement: always executes exactly `passes` (`1..=4`) passes without early exit.
    pub fn fixed(passes: u8) -> Result<Self, String> {
        if !(1..=MAX_V4_REFINEMENT_PASSES).contains(&passes) {
            return Err(format!(
                "V4Refinement: fixed passes {passes} must be in 1..={MAX_V4_REFINEMENT_PASSES}"
            ));
        }
        Ok(Self {
            max_passes: passes,
            tau_margin: f32::INFINITY,
            tau_entropy: 0.0,
            fixed: true,
        })
    }

    /// Adaptive refinement up to `MAX_V4_REFINEMENT_PASSES` (`4`) passes.
    pub fn adaptive(tau_margin: f32, tau_entropy: f32) -> Result<Self, String> {
        Self::new(MAX_V4_REFINEMENT_PASSES, tau_margin, tau_entropy)
    }

    #[inline]
    pub const fn max_passes(&self) -> u8 {
        self.max_passes
    }

    #[inline]
    pub const fn tau_margin(&self) -> f32 {
        self.tau_margin
    }

    #[inline]
    pub const fn tau_entropy(&self) -> f32 {
        self.tau_entropy
    }

    #[inline]
    pub const fn is_fixed(&self) -> bool {
        self.fixed
    }

    /// Returns `true` if another recursive refinement pass should run after `pass`.
    ///
    /// Continues iff `pass < max_passes && (fixed || margin < tau_margin || H > tau_entropy)`,
    /// short-circuiting HL-Gauss entropy when margin already triggers. Non-finite policy or HL
    /// logits never silently claim confidence.
    #[inline]
    pub fn should_continue(&self, pass: u8, policy_logits: &[f32], hl_logits: &[f32]) -> bool {
        if pass >= self.max_passes {
            return false;
        }
        if self.fixed {
            return true;
        }
        if policy_logits.len() >= 2 && self.tau_margin > 0.0 {
            match policy_top2_margin(policy_logits) {
                Some(margin) if margin < self.tau_margin => return true,
                None => return true,
                Some(_) => {}
            }
        } else if policy_logits.iter().any(|v| !v.is_finite()) {
            return true;
        }
        if self.tau_entropy < 1.0 {
            match hl_normalized_entropy(hl_logits) {
                Some(h) => h > self.tau_entropy,
                None => true,
            }
        } else {
            hl_logits.iter().any(|v| !v.is_finite())
        }
    }
}

/// Output from `forward_adaptive_into`: final pass value, total passes executed (`1..=4`),
/// and whether all emitted outputs (policy logits, sibling-Q, HL logits, value, and aux) are finite.
#[derive(Debug, Clone, Copy)]
pub struct V4AdaptiveOutput {
    pub value: CpuV4Value,
    pub passes: u8,
    pub all_finite: bool,
}

#[inline]
pub(crate) fn adaptive_outputs_all_finite(
    value: &CpuV4Value,
    policy_logits: &[f32],
    sibling_q: &[f32],
    hl_logits: &[f32],
) -> bool {
    value.value_unit.is_finite()
        && value.aux_probs[..value.aux_probs_len as usize]
            .iter()
            .all(|v| v.is_finite())
        && value.aux_scalars[..value.aux_scalars_len as usize]
            .iter()
            .all(|v| v.is_finite())
        && hl_logits.iter().all(|v| v.is_finite())
        && policy_logits.iter().all(|v| v.is_finite())
        && sibling_q.iter().all(|v| v.is_finite())
}

/// Single linear scan for top-2 raw policy logit margin (`max1 - max2`).
/// Ties yield `Some(0.0)`; `len < 2` disables margin (`Some(f32::INFINITY)` if finite);
/// any non-finite logit returns `None`.
#[inline]
pub fn policy_top2_margin(policy_logits: &[f32]) -> Option<f32> {
    if policy_logits.len() < 2 {
        return if policy_logits.iter().all(|v| v.is_finite()) {
            Some(f32::INFINITY)
        } else {
            None
        };
    }
    let mut max1 = f32::NEG_INFINITY;
    let mut max2 = f32::NEG_INFINITY;
    for &v in policy_logits {
        if !v.is_finite() {
            return None;
        }
        if v >= max1 {
            max2 = max1;
            max1 = v;
        } else if v > max2 {
            max2 = v;
        }
    }
    Some(max1 - max2)
}

/// Normalized HL-Gauss entropy `H = (ln(Z) - sum(exp(u_i) * u_i) / Z) / ln(bins)` in `[0.0, 1.0]`
/// (`u_i = logit_i - max`). Returns `Some(0.0)` for `bins <= 1` (if finite) and `None` if any
/// logit is non-finite. Zero heap allocations.
#[inline]
pub fn hl_normalized_entropy(hl_logits: &[f32]) -> Option<f32> {
    let bins = hl_logits.len();
    let mut max_l = f32::NEG_INFINITY;
    for &v in hl_logits {
        if !v.is_finite() {
            return None;
        }
        if v > max_l {
            max_l = v;
        }
    }
    if bins <= 1 {
        return Some(0.0);
    }
    let max_f64 = max_l as f64;
    let mut z = 0.0f64;
    let mut weighted = 0.0f64;
    for &v in hl_logits {
        let u = (v as f64) - max_f64;
        let e = u.exp();
        if e > 0.0 {
            z += e;
            weighted += e * u;
        }
    }
    let h = (z.ln() - weighted / z) / (bins as f64).ln();
    if h.is_finite() {
        Some((h as f32).clamp(0.0, 1.0))
    } else {
        None
    }
}

/// In-place FP32 recurrent state blend `h[i] = 0.5 * z[i] + 0.5 * h[i]`.
#[inline]
pub(crate) fn blend_half_inplace(h: &mut [f32], z: &[f32]) {
    debug_assert_eq!(h.len(), z.len());
    for (hi, &zi) in h.iter_mut().zip(z.iter()) {
        *hi = 0.5 * zi + 0.5 * *hi;
    }
}

/// Decoded output from `CpuV4Net::forward_value` / `eval_batch`.
#[derive(Debug, Clone, Copy)]
pub struct CpuV4Value {
    /// Expected HL-Gauss scalar value in `[-1.0, 1.0]`.
    pub value_unit: f32,
    /// Sigmoid-decoded auxiliary probabilities in `[0.0, 1.0]`.
    pub aux_probs: [f32; MAX_V4_AUX_PROBS],
    pub aux_probs_len: u8,
    /// Linear auxiliary scalar predictions.
    pub aux_scalars: [f32; MAX_V4_AUX_SCALARS],
    pub aux_scalars_len: u8,
}

#[inline]
pub(crate) fn decode_v4_value(cfg: &V4Config, out_raw: &[f32]) -> CpuV4Value {
    let hl_bins = cfg.hl_bins;
    let value_unit = hl_gauss_expectation(&out_raw[..hl_bins]);

    let mut aux_probs = [0.0f32; MAX_V4_AUX_PROBS];
    for (i, dst) in aux_probs.iter_mut().take(cfg.aux_probs).enumerate() {
        *dst = sigmoid_f32(out_raw[hl_bins + i]);
    }
    let mut aux_scalars = [0.0f32; MAX_V4_AUX_SCALARS];
    let sc_off = hl_bins + cfg.aux_probs;
    for (i, dst) in aux_scalars.iter_mut().take(cfg.aux_scalars).enumerate() {
        *dst = out_raw[sc_off + i];
    }

    CpuV4Value {
        value_unit,
        aux_probs,
        aux_probs_len: cfg.aux_probs as u8,
        aux_scalars,
        aux_scalars_len: cfg.aux_scalars as u8,
    }
}

/// Picks the largest contiguous chunk `inputs[start..end]` with at least 1 state,
/// `end - start <= max_batch`, and total entities `<= max_tokens` (unless `end - start == 1`).
#[inline]
pub(crate) fn next_batch_chunk_end(
    inputs: &[V4StateRef<'_>],
    start: usize,
    max_batch: usize,
    max_tokens: usize,
) -> (usize, usize, usize) {
    let n0 = inputs[start].entity_mask.len();
    let mut end = start + 1;
    let mut tok_sum = n0;
    let mut max_n = n0;
    let b_cap = max_batch.max(1);
    while end < inputs.len() && (end - start) < b_cap {
        let n_next = inputs[end].entity_mask.len();
        if tok_sum + n_next > max_tokens {
            break;
        }
        tok_sum += n_next;
        max_n = max_n.max(n_next);
        end += 1;
    }
    (end, tok_sum, max_n)
}

/// Pre-allocated zero-allocation scratch buffers for multi-state batched `CpuV4Net` inference.
#[derive(Debug, Clone)]
pub struct CpuV4BatchScratch {
    d_model: usize,
    d_ff: usize,
    entity_dim: usize,
    goal_dim: usize,
    film_dim: usize,
    val_out_pad: usize,
    max_hd: usize,
    max_batch: usize,
    max_entities_per_state: usize,
    max_total_entities: usize,
    max_chunk_tokens: usize,

    batch_len: usize,
    total_tokens: usize,
    pub(crate) offsets: Vec<usize>,
    pub(crate) chunk_offsets: Vec<usize>,

    pub(crate) entities_batch: Vec<f32>,
    pub(crate) goals_batch: Vec<f32>,
    pub(crate) film_batch: Vec<f32>,
    pub(crate) h: Vec<f32>,
    /// Reusable `[chunk_m, d_model]` workspace (`normed` / `attn_ctx`).
    pub(crate) buf_d0: Vec<f32>,
    /// Reusable `[chunk_m, d_model]` workspace (`attn_out` / `ffn_out`).
    pub(crate) buf_d1: Vec<f32>,
    pub(crate) qkv: Vec<f32>,
    pub(crate) gate_up: Vec<f32>,
    pub(crate) swiglu: Vec<f32>,

    // Single-state attention workspace reused per state
    pub(crate) attn_kt: Vec<f32>,
    pub(crate) attn_vh: Vec<f32>,
    pub(crate) attn_mask_bias: Vec<f32>,
    pub(crate) attn_probs: Vec<f32>,
    pub(crate) smolgen_g1: Vec<f32>,
    pub(crate) smolgen_g2: Vec<f32>,

    // Batched value head buffers
    pub(crate) val_h0_batch: Vec<f32>,
    pub(crate) val_h_batch: Vec<f32>,
    pub(crate) val_out_batch: Vec<f32>,
}

impl CpuV4BatchScratch {
    /// Pre-allocates contiguous buffers for `(max_batch, max_entities_per_state)` so repeated
    /// `forward_trunk_batch` and `eval_batch` calls perform **0 heap allocations**.
    pub fn for_net(net: &CpuV4Net, max_batch: usize, max_entities_per_state: usize) -> Self {
        let cfg = net.config();
        let max_b = max_batch.max(1);
        let max_e = max_entities_per_state.max(1);
        let max_total = max_b * max_e;
        let max_chunk_tokens = DEFAULT_FP32_BATCH_CHUNK_TOKENS;
        let chunk_tok_cap = max_total.min(max_chunk_tokens).max(max_e);
        let max_e_pad16 = max_e.div_ceil(16) * 16;

        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let entity_dim = cfg.entity_dim;
        let goal_dim = cfg.goal_dim;
        let film_dim = if goal_dim > 0 { cfg.film_out_dim() } else { 0 };
        let val_out_pad = net.packed.val_out_pad;
        let max_hd = cfg.head_dim().max(cfg.pol_head_dim());

        let mut offsets = vec![0usize; max_b + 1];
        offsets[0] = 0;

        Self {
            d_model: d,
            d_ff,
            entity_dim,
            goal_dim,
            film_dim,
            val_out_pad,
            max_hd,
            max_batch: max_b,
            max_entities_per_state: max_e,
            max_total_entities: max_total,
            max_chunk_tokens,
            batch_len: 0,
            total_tokens: 0,
            offsets,
            chunk_offsets: vec![0usize; max_b + 1],
            entities_batch: vec![0.0; chunk_tok_cap * entity_dim],
            goals_batch: vec![0.0; max_b * goal_dim],
            film_batch: vec![0.0; max_b * film_dim],
            h: vec![0.0; max_total * d],
            buf_d0: vec![0.0; chunk_tok_cap * d],
            buf_d1: vec![0.0; chunk_tok_cap * d],
            qkv: vec![0.0; chunk_tok_cap * 3 * d],
            gate_up: vec![0.0; chunk_tok_cap * 2 * d_ff],
            swiglu: vec![0.0; chunk_tok_cap * d_ff],
            attn_kt: vec![0.0; max_hd * max_e_pad16],
            attn_vh: vec![0.0; max_e * max_hd],
            attn_mask_bias: vec![-1e9; max_e_pad16],
            attn_probs: vec![0.0; 4 * max_e_pad16],
            smolgen_g1: vec![1.0; cfg.n_heads],
            smolgen_g2: vec![0.0; cfg.n_heads],
            val_h0_batch: vec![0.0; max_b * d],
            val_h_batch: vec![0.0; max_b * d],
            val_out_batch: vec![0.0; max_b * val_out_pad],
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
        let max_n_pad16 = max_n.div_ceil(16) * 16;
        if self.chunk_offsets.len() > chunk_b
            && self.entities_batch.len() >= chunk_m * self.entity_dim
            && (self.goal_dim == 0 || self.goals_batch.len() >= chunk_b * self.goal_dim)
            && (self.film_dim == 0 || self.film_batch.len() >= chunk_b * self.film_dim)
            && self.buf_d0.len() >= chunk_m * d
            && self.val_h0_batch.len() >= chunk_b * d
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
        if self.entities_batch.len() < chunk_m * self.entity_dim {
            self.entities_batch.resize(chunk_m * self.entity_dim, 0.0);
        }
        if self.goal_dim > 0 && self.goals_batch.len() < chunk_b * self.goal_dim {
            self.goals_batch.resize(chunk_b * self.goal_dim, 0.0);
        }
        if self.film_dim > 0 && self.film_batch.len() < chunk_b * self.film_dim {
            self.film_batch.resize(chunk_b * self.film_dim, 0.0);
        }
        if self.buf_d0.len() < chunk_m * d {
            self.buf_d0.resize(chunk_m * d, 0.0);
            self.buf_d1.resize(chunk_m * d, 0.0);
            self.qkv.resize(chunk_m * 3 * d, 0.0);
            self.gate_up.resize(chunk_m * 2 * d_ff, 0.0);
            self.swiglu.resize(chunk_m * d_ff, 0.0);
        }
        if self.val_h0_batch.len() < chunk_b * d {
            self.val_h0_batch.resize(chunk_b * d, 0.0);
            self.val_h_batch.resize(chunk_b * d, 0.0);
            self.val_out_batch.resize(chunk_b * self.val_out_pad, 0.0);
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

/// Hot 32-byte lookup key split out of `TrunkCacheSlot` (2 keys per 64-byte cache line).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TrunkSlotKey {
    pub(crate) state_hash: u64,
    pub(crate) goal_hash: u64,
    pub(crate) model_gen: usize,
    pub(crate) valid: bool,
    pub(crate) keyed: bool,
}

const _: () = assert!(core::mem::size_of::<TrunkSlotKey>() <= 32);

/// One ring-buffer entry inside `TrunkCache` storing trunk token states + lazy policy K/V projections.
#[derive(Debug, Clone)]
pub(crate) struct TrunkCacheSlot {
    pub(crate) n_entities: usize,
    /// Final trunk hidden states `H: [n_entities, d_model]`.
    pub(crate) h: Vec<f32>,
    /// Entity validity mask `[n_entities]` (1.0 valid, 0.0 padded).
    pub(crate) entity_mask: Vec<f32>,
    /// Lazy policy/Q entity projections (computed only on first `forward_policy_q` call for this slot).
    pub(crate) kv_valid: bool,
    pub(crate) kv_tier: SimdTier,
    pub(crate) kv_model_gen: usize,
    /// Prepacked per-head transposed keys `[n_pol_heads * pol_head_dim * max_e_pad16]`.
    pub(crate) pol_kt: Vec<f32>,
    /// Prepacked per-head contiguous values `[n_pol_heads * max_e * pol_head_dim]`.
    pub(crate) pol_vh: Vec<f32>,
    /// Precomputed key padding mask bias `[max_e_pad16]`.
    pub(crate) pol_mask_bias: Vec<f32>,
    pub(crate) pol_actor: Vec<f32>,
    pub(crate) pol_target: Vec<f32>,
}

impl TrunkCacheSlot {
    fn new(max_entities: usize, d_model: usize, d_pol: usize) -> Self {
        let max_e_pad16 = max_entities.div_ceil(16) * 16;
        Self {
            n_entities: 0,
            h: vec![0.0; max_entities * d_model],
            entity_mask: vec![0.0; max_entities],
            kv_valid: false,
            kv_tier: SimdTier::Scalar,
            kv_model_gen: 0,
            pol_kt: vec![0.0; d_pol * max_e_pad16],
            pol_vh: vec![0.0; max_entities * d_pol],
            pol_mask_bias: vec![-1e9; max_e_pad16],
            pol_actor: vec![0.0; max_entities * d_pol],
            pol_target: vec![0.0; max_entities * d_pol],
        }
    }

    #[inline]
    pub(crate) fn ensure_entities(&mut self, n: usize, d_model: usize, d_pol: usize) {
        let n_pad16 = n.div_ceil(16) * 16;
        if self.h.len() >= n * d_model
            && self.entity_mask.len() >= n
            && self.pol_kt.len() >= d_pol * n_pad16
            && self.pol_mask_bias.len() >= n_pad16
            && self.pol_vh.len() >= n * d_pol
        {
            return;
        }
        self.grow_entities(n, d_model, d_pol);
    }

    #[cold]
    #[inline(never)]
    fn grow_entities(&mut self, n: usize, d_model: usize, d_pol: usize) {
        let n_pad16 = n.div_ceil(16) * 16;
        if self.h.len() < n * d_model {
            self.h.resize(n * d_model, 0.0);
        }
        if self.entity_mask.len() < n {
            self.entity_mask.resize(n, 0.0);
        }
        if self.pol_kt.len() < d_pol * n_pad16 {
            self.pol_kt.resize(d_pol * n_pad16, 0.0);
        }
        if self.pol_mask_bias.len() < n_pad16 {
            self.pol_mask_bias.resize(n_pad16, -1e9);
        }
        if self.pol_vh.len() < n * d_pol {
            self.pol_vh.resize(n * d_pol, 0.0);
            self.pol_actor.resize(n * d_pol, 0.0);
            self.pol_target.resize(n * d_pol, 0.0);
        }
    }
}

/// Reusable zero-allocation scratch buffers + ring-buffered `TrunkCache` for `CpuV4Net`.
#[derive(Debug, Clone)]
pub struct CpuV4Scratch {
    pub(crate) slot_keys: Vec<TrunkSlotKey>,
    pub(crate) slots: Vec<TrunkCacheSlot>,
    pub(crate) active_slot: usize,
    pub(crate) next_evict: usize,
    pub(crate) d_model: usize,
    d_ff: usize,
    d_pol: usize,
    max_hd: usize,
    hl_bins: usize,
    aux_probs: usize,
    aux_scalars: usize,

    // Trunk scratch
    pub(crate) normed: Vec<f32>,
    pub(crate) qkv: Vec<f32>,
    pub(crate) attn_ctx: Vec<f32>,
    pub(crate) attn_out: Vec<f32>,
    pub(crate) attn_kt: Vec<f32>,
    pub(crate) attn_vh: Vec<f32>,
    pub(crate) attn_mask_bias: Vec<f32>,
    pub(crate) attn_probs: Vec<f32>,
    pub(crate) gate_up: Vec<f32>,
    pub(crate) swiglu: Vec<f32>,
    pub(crate) ffn_out: Vec<f32>,
    pub(crate) film: Vec<f32>,
    pub(crate) smolgen_g1: Vec<f32>,
    pub(crate) smolgen_g2: Vec<f32>,

    // Value head scratch
    pub(crate) val_h: Vec<f32>,
    pub(crate) val_out_pad: Vec<f32>,

    // Policy/Q head scratch
    pub(crate) pol_kvat_tmp: Vec<f32>,
    pub(crate) q_act: Vec<f32>,
    pub(crate) pol_ctx: Vec<f32>,
    pub(crate) pol_o_out: Vec<f32>,
    pub(crate) pol_h: Vec<f32>,
    pub(crate) policy_logits: Vec<f32>,
    pub(crate) sibling_q: Vec<f32>,
}

impl CpuV4Scratch {
    /// Pre-allocates all scratch and `TrunkCache` ring buffers so repeated forward passes
    /// with `n_entities <= max_entities` and `n_actions <= max_actions` perform **0 heap allocs**.
    pub fn for_config(
        cfg: &V4Config,
        max_entities: usize,
        max_actions: usize,
        trunk_cache_slots: usize,
    ) -> Self {
        let slots_n = trunk_cache_slots.max(1);
        let max_e = max_entities.max(1);
        let max_e_pad16 = max_e.div_ceil(16) * 16;
        let max_a = max_actions.max(1);
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let d_pol = cfg.d_pol;
        let max_hd = cfg.head_dim().max(cfg.pol_head_dim());
        let val_out_pad = cfg.val_out_dim().div_ceil(16) * 16;
        let film_dim = if cfg.goal_dim > 0 {
            cfg.film_out_dim()
        } else {
            0
        };

        let slot_keys = vec![TrunkSlotKey::default(); slots_n];
        let slots = (0..slots_n)
            .map(|_| TrunkCacheSlot::new(max_e, d, d_pol))
            .collect();

        Self {
            slot_keys,
            slots,
            active_slot: 0,
            next_evict: 0,
            d_model: d,
            d_ff,
            d_pol,
            max_hd,
            hl_bins: cfg.hl_bins,
            aux_probs: cfg.aux_probs,
            aux_scalars: cfg.aux_scalars,
            normed: vec![0.0; max_e * d],
            qkv: vec![0.0; max_e * 3 * d],
            attn_ctx: vec![0.0; max_e * d],
            attn_out: vec![0.0; max_e * d],
            attn_kt: vec![0.0; max_hd * max_e_pad16],
            attn_vh: vec![0.0; max_e * max_hd],
            attn_mask_bias: vec![-1e9; max_e_pad16],
            attn_probs: vec![0.0; 4 * max_e_pad16],
            gate_up: vec![0.0; max_e * 2 * d_ff],
            swiglu: vec![0.0; max_e * d_ff],
            ffn_out: vec![0.0; max_e * d],
            film: vec![0.0; film_dim],
            smolgen_g1: vec![1.0; cfg.n_heads],
            smolgen_g2: vec![0.0; cfg.n_heads],
            val_h: vec![0.0; d],
            val_out_pad: vec![0.0; val_out_pad],
            pol_kvat_tmp: vec![0.0; max_e * 4 * d_pol],
            q_act: vec![0.0; max_a * d_pol],
            pol_ctx: vec![0.0; max_a * d_pol],
            pol_o_out: vec![0.0; max_a * d_pol],
            pol_h: vec![0.0; max_a * d_pol],
            policy_logits: vec![0.0; max_a],
            sibling_q: vec![0.0; max_a],
        }
    }

    /// Invalidates all cached trunk entries (call after mutating weights in-place).
    pub fn clear_cache(&mut self) {
        for key in &mut self.slot_keys {
            key.valid = false;
            key.keyed = false;
        }
        for slot in &mut self.slots {
            slot.kv_valid = false;
            slot.kv_model_gen = 0;
        }
        self.active_slot = 0;
        self.next_evict = 0;
    }

    /// Number of slots in the `TrunkCache` ring buffer.
    #[inline]
    pub fn cache_capacity(&self) -> usize {
        self.slots.len()
    }

    /// Returns whether the currently active slot already has its lazy policy K/V cache populated.
    #[inline]
    pub fn active_kv_cached(&self) -> bool {
        self.slots[self.active_slot].kv_valid
    }

    /// Active trunk output tokens `H: [n_entities * d_model]`.
    #[inline]
    pub fn active_tokens(&self) -> &[f32] {
        let slot = &self.slots[self.active_slot];
        &slot.h[..slot.n_entities * self.d_model]
    }

    /// Raw HL-Gauss value logits from the most recent `forward_value` call.
    #[inline]
    pub fn hl_logits(&self) -> &[f32] {
        &self.val_out_pad[..self.hl_bins]
    }

    /// Raw auxiliary probability logits (pre-sigmoid) from the most recent `forward_value` call.
    #[inline]
    pub fn aux_prob_logits(&self) -> &[f32] {
        &self.val_out_pad[self.hl_bins..self.hl_bins + self.aux_probs]
    }

    /// Raw auxiliary scalar outputs from the most recent `forward_value` call.
    #[inline]
    pub fn aux_scalar_outputs(&self) -> &[f32] {
        let start = self.hl_bins + self.aux_probs;
        &self.val_out_pad[start..start + self.aux_scalars]
    }

    /// Inserts precomputed final normalized trunk tokens `h_normed[..n_entities * d_model]`
    /// and `entity_mask[..n_entities]` into the keyed ring-buffer `TrunkCache` slot (updating
    /// an existing matching key in-place or evicting `next_evict`), sets `active_slot`, and
    /// returns the slot index (`0` heap allocations when `n_entities <= max_entities`).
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
        let d = self.d_model;
        assert!(n_entities >= 1, "at least GlobalSummary token 0 is required");
        assert!(
            h_normed.len() >= n_entities * d,
            "insert_keyed_trunk_slot: h_normed len {} < {}",
            h_normed.len(),
            n_entities * d
        );
        assert!(
            entity_mask.len() >= n_entities,
            "insert_keyed_trunk_slot: entity_mask len {} < {}",
            entity_mask.len(),
            n_entities
        );

        let slot_idx = if let Some(idx) = self.slot_keys.iter().position(|key| {
            key.valid
                && key.keyed
                && key.model_gen == model_gen
                && key.state_hash == state_hash
                && key.goal_hash == goal_hash
        }) {
            idx
        } else {
            let idx = self.next_evict;
            let next = idx + 1;
            self.next_evict = if next == self.slot_keys.len() { 0 } else { next };
            idx
        };

        self.ensure_trunk_capacity(n_entities);
        let slot = &mut self.slots[slot_idx];
        slot.ensure_entities(n_entities, d, self.d_pol);
        slot.h[..n_entities * d].copy_from_slice(&h_normed[..n_entities * d]);
        slot.entity_mask[..n_entities].copy_from_slice(&entity_mask[..n_entities]);
        slot.n_entities = n_entities;
        slot.kv_valid = false;
        slot.kv_model_gen = 0;
        let key = &mut self.slot_keys[slot_idx];
        key.valid = true;
        key.keyed = true;
        key.model_gen = model_gen;
        key.state_hash = state_hash;
        key.goal_hash = goal_hash;
        self.active_slot = slot_idx;
        slot_idx
    }

    #[inline]
    pub(crate) fn ensure_trunk_capacity(&mut self, n_entities: usize) {
        let d = self.d_model;
        let d_pol = self.d_pol;
        let n_pad16 = n_entities.div_ceil(16) * 16;
        if self.normed.len() >= n_entities * d
            && self.pol_kvat_tmp.len() >= n_entities * 4 * d_pol
            && self.attn_mask_bias.len() >= n_pad16
            && self.attn_probs.len() >= 4 * n_pad16
            && self.attn_kt.len() >= self.max_hd * n_pad16
            && self.attn_vh.len() >= n_entities * self.max_hd
        {
            return;
        }
        self.grow_trunk_capacity(n_entities);
    }

    #[cold]
    #[inline(never)]
    fn grow_trunk_capacity(&mut self, n_entities: usize) {
        let d = self.d_model;
        let d_ff = self.d_ff;
        let d_pol = self.d_pol;
        if self.normed.len() < n_entities * d {
            self.normed.resize(n_entities * d, 0.0);
            self.qkv.resize(n_entities * 3 * d, 0.0);
            self.attn_ctx.resize(n_entities * d, 0.0);
            self.attn_out.resize(n_entities * d, 0.0);
            self.gate_up.resize(n_entities * 2 * d_ff, 0.0);
            self.swiglu.resize(n_entities * d_ff, 0.0);
            self.ffn_out.resize(n_entities * d, 0.0);
        }
        if self.pol_kvat_tmp.len() < n_entities * 4 * d_pol {
            self.pol_kvat_tmp.resize(n_entities * 4 * d_pol, 0.0);
        }
        let n_pad16 = n_entities.div_ceil(16) * 16;
        if self.attn_mask_bias.len() < n_pad16 {
            self.attn_mask_bias.resize(n_pad16, -1e9);
        }
        if self.attn_probs.len() < 4 * n_pad16 {
            self.attn_probs.resize(4 * n_pad16, 0.0);
        }
        if self.attn_kt.len() < self.max_hd * n_pad16 {
            self.attn_kt.resize(self.max_hd * n_pad16, 0.0);
        }
        if self.attn_vh.len() < n_entities * self.max_hd {
            self.attn_vh.resize(n_entities * self.max_hd, 0.0);
        }
    }

    #[inline]
    pub(crate) fn ensure_action_capacity(&mut self, n_actions: usize) {
        if self.q_act.len() >= n_actions * self.d_pol && self.policy_logits.len() >= n_actions {
            return;
        }
        self.grow_action_capacity(n_actions);
    }

    #[cold]
    #[inline(never)]
    fn grow_action_capacity(&mut self, n_actions: usize) {
        let d_pol = self.d_pol;
        if self.q_act.len() < n_actions * d_pol {
            self.q_act.resize(n_actions * d_pol, 0.0);
            self.pol_ctx.resize(n_actions * d_pol, 0.0);
            self.pol_o_out.resize(n_actions * d_pol, 0.0);
            self.pol_h.resize(n_actions * d_pol, 0.0);
        }
        if self.policy_logits.len() < n_actions {
            self.policy_logits.resize(n_actions, 0.0);
            self.sibling_q.resize(n_actions, 0.0);
        }
    }
}

/// Portable SIMD CPU inference engine for PPNN v4 Transformer + 2D PairBias + Action Cross-Attn + Sibling Q-Head.
#[derive(Debug)]
pub struct CpuV4Net {
    config: V4Config,
    layout: V4WeightLayout,
    weights: Vec<f32>,
    baked_pair_lut: Vec<f32>,
    pub(crate) packed: PackedV4Weights,
    tier: SimdTier,
    model_gen: usize,
}

impl Clone for CpuV4Net {
    fn clone(&self) -> Self {
        Self {
            config: self.config,
            layout: self.layout.clone(),
            weights: self.weights.clone(),
            baked_pair_lut: self.baked_pair_lut.clone(),
            packed: self.packed.clone(),
            tier: self.tier,
            model_gen: next_model_gen(),
        }
    }
}

impl CpuV4Net {
    /// Builds `CpuV4Net` from canonical flat weights and automatically bakes the 2D pair-bias LUT.
    pub fn from_weights(config: V4Config, weights: Vec<f32>) -> Result<Self, String> {
        config.validate()?;
        let layout = config.layout();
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
        let pt = &weights[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len];
        let mut baked_pair_lut =
            PairBiasSpec::bake_lut(pt, config.n_layers, config.n_heads, config.pair_buckets);
        if let Some(ptd) = layout.pair_table_dyn {
            let lut2 = PairBiasSpec::bake_lut(
                &weights[ptd.off..ptd.off + ptd.len],
                config.n_layers,
                config.n_heads,
                config.pair_buckets,
            );
            baked_pair_lut.extend_from_slice(&lut2);
        }
        let packed = PackedV4Weights::from_flat(&config, &weights);
        Ok(Self {
            config,
            layout,
            weights,
            baked_pair_lut,
            packed,
            tier: simd::active_tier(),
            model_gen: next_model_gen(),
        })
    }

    /// Builds `CpuV4Net` from canonical flat weights + pre-baked pair-bias LUT (e.g. loaded from `.cbin` v4).
    pub fn from_weights_and_lut(
        config: V4Config,
        weights: Vec<f32>,
        baked_pair_lut: Vec<f32>,
    ) -> Result<Self, String> {
        config.validate()?;
        let layout = config.layout();
        let expected_params = layout.total_params;
        if weights.len() != expected_params {
            return Err(format!(
                "v4 weight length {} != expected {}",
                weights.len(),
                expected_params
            ));
        }
        let expected_lut = config.baked_pair_lut_len();
        if baked_pair_lut.len() != expected_lut {
            return Err(format!(
                "v4 baked_pair_lut length {} != expected {}",
                baked_pair_lut.len(),
                expected_lut
            ));
        }
        if let Some(idx) = weights.iter().position(|v| !v.is_finite()) {
            return Err(format!("v4 weight at index {idx} is non-finite (NaN or Inf)"));
        }
        if let Some(idx) = baked_pair_lut.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "v4 baked_pair_lut at index {idx} is non-finite (NaN or Inf)"
            ));
        }
        let packed = PackedV4Weights::from_flat(&config, &weights);
        Ok(Self {
            config,
            layout,
            weights,
            baked_pair_lut,
            packed,
            tier: simd::active_tier(),
            model_gen: next_model_gen(),
        })
    }

    /// Updates weights and re-bakes the pair-bias LUT **in-place with 0 heap allocations**.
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
        self.weights.copy_from_slice(weights);
        let pt = &weights[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len];
        let single_len = self.config.baked_pair_lut_single_len();
        PairBiasSpec::bake_lut_into(
            pt,
            self.config.n_layers,
            self.config.n_heads,
            self.config.pair_buckets,
            &mut self.baked_pair_lut[..single_len],
        );
        if let Some(ptd) = layout.pair_table_dyn {
            PairBiasSpec::bake_lut_into(
                &weights[ptd.off..ptd.off + ptd.len],
                self.config.n_layers,
                self.config.n_heads,
                self.config.pair_buckets,
                &mut self.baked_pair_lut[single_len..2 * single_len],
            );
        }
        self.packed.update_from_flat(&self.config, &self.layout, weights);
        self.model_gen = next_model_gen();
        Ok(())
    }

    /// Deterministic initialization suitable for tests and benchmarks (unit RMSNorm gammas,
    /// zero-init FiLM projection, small non-zero Xavier-like projections and pair-bias table).
    pub fn deterministic_init(config: V4Config, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let layout = config.layout();
        let mut w = vec![0.0f32; layout.total_params];
        let mut rng = SplitMix64::new(seed);

        let fill_mat = |w: &mut [f32], rng: &mut SplitMix64, sl: MatrixSlice| {
            let scale = (1.0 / (sl.d_in as f32)).sqrt();
            for v in &mut w[sl.w_off..sl.w_off + sl.d_in * sl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * scale;
            }
        };
        let fill_lin = |w: &mut [f32], rng: &mut SplitMix64, sl: LinearSlice| {
            let scale = (1.0 / (sl.d_in as f32)).sqrt();
            for v in &mut w[sl.w_off..sl.w_off + sl.d_in * sl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * scale;
            }
            for v in &mut w[sl.b_off..sl.b_off + sl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * 0.05;
            }
        };
        let fill_ones = |w: &mut [f32], sl: VecSlice| {
            w[sl.off..sl.off + sl.len].fill(1.0);
        };

        fill_mat(&mut w, &mut rng, layout.enc_proj);
        // FiLM starts zero-initialized (identity modulation).
        for v in &mut w[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len] {
            *v = (rng.next_f32() * 2.0 - 1.0) * 0.2;
        }
        for l in &layout.layers {
            fill_ones(&mut w, l.norm1);
            fill_mat(&mut w, &mut rng, l.qkv);
            fill_mat(&mut w, &mut rng, l.o_proj);
            fill_ones(&mut w, l.norm2);
            fill_mat(&mut w, &mut rng, l.gate_up);
            fill_mat(&mut w, &mut rng, l.down);
        }
        fill_ones(&mut w, layout.final_norm);
        fill_lin(&mut w, &mut rng, layout.val_fc1);
        fill_lin(&mut w, &mut rng, layout.val_fc2);
        fill_lin(&mut w, &mut rng, layout.act_proj);
        fill_mat(&mut w, &mut rng, layout.actor_proj);
        fill_mat(&mut w, &mut rng, layout.target_proj);
        fill_mat(&mut w, &mut rng, layout.pol_k);
        fill_mat(&mut w, &mut rng, layout.pol_v);
        fill_lin(&mut w, &mut rng, layout.pol_o);
        fill_lin(&mut w, &mut rng, layout.pol_fc1);
        fill_lin(&mut w, &mut rng, layout.pol_fc2);

        Self::from_weights(config, w)
    }

    pub fn save_cbin_v4(&self, path: impl AsRef<Path>) -> io::Result<()> {
        save_cbin_v4(path, &self.config, &self.weights, &self.baked_pair_lut)
    }

    /// Exports a compressed `.cbin` v5 (`W8` or `W4Group32`) deployment checkpoint directly from
    /// FP32 weights (no baked 2,304-entry PairBias LUT stored on disk).
    pub fn save_cbin_v5_compressed(
        &self,
        path: impl AsRef<Path>,
        format: CbinFormat,
    ) -> io::Result<()> {
        crate::v4_vnni::save_cbin_v5_compressed(path, &self.config, &self.weights, format)
    }

    pub fn load_cbin_v4(
        path: impl AsRef<Path>,
        expected_schema_hash: Option<u64>,
    ) -> io::Result<Self> {
        let (cfg, weights, baked_lut) = load_cbin_v4(path, expected_schema_hash)?;
        Self::from_weights_and_lut(cfg, weights, baked_lut)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    #[inline]
    pub const fn config(&self) -> &V4Config {
        &self.config
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.weights.len()
    }

    #[inline]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    #[inline]
    pub fn baked_pair_lut(&self) -> &[f32] {
        &self.baked_pair_lut
    }

    #[inline]
    pub const fn tier(&self) -> SimdTier {
        self.tier
    }

    /// Forces a specific SIMD tier (`Scalar`, `Avx2`, `Avx512`) for parity testing.
    ///
    /// # Panics
    /// Panics if the requested tier is not supported by the host CPU.
    #[inline]
    pub fn with_tier(mut self, tier: SimdTier) -> Self {
        tier.assert_supported();
        if self.tier != tier {
            self.tier = tier;
            self.model_gen = next_model_gen();
        }
        self
    }

    /// Forces a specific SIMD tier (`Scalar`, `Avx2`, `Avx512`) for parity testing.
    ///
    /// # Panics
    /// Panics if the requested tier is not supported by the host CPU.
    #[inline]
    pub fn set_tier(&mut self, tier: SimdTier) {
        tier.assert_supported();
        if self.tier != tier {
            self.tier = tier;
            self.model_gen = next_model_gen();
        }
    }

    /// Monotonic generation ID uniquely identifying this model instance and weight version.
    #[inline]
    pub const fn model_gen(&self) -> usize {
        self.model_gen
    }

    /// Seeds a keyed `TrunkCache` slot in `scratch` from precomputed final normalized trunk
    /// tokens (e.g. `CpuV4BatchScratch::state_tokens(i)`), setting `active_slot` so subsequent
    /// `forward_value`, `forward_policy_q_into`, and `forward_trunk_cached` hits work with 0 allocs.
    #[allow(clippy::too_many_arguments)]
    pub fn seed_keyed_trunk_slot(
        &self,
        scratch: &mut CpuV4Scratch,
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

    /// Evaluates the Transformer trunk into the ring-buffered `TrunkCache` keyed by
    /// `(state_hash, goal_hash)`. Returns `true` on cache hit (skipping trunk compute and
    /// preserving any lazy policy K/V cache), `false` on miss.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_trunk_cached(
        &self,
        state_hash: u64,
        goal_hash: u64,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4Scratch,
    ) -> bool {
        let model_gen = self.model_gen;
        for (idx, key) in scratch.slot_keys.iter().enumerate() {
            if key.valid
                && key.keyed
                && key.model_gen == model_gen
                && key.state_hash == state_hash
                && key.goal_hash == goal_hash
            {
                scratch.active_slot = idx;
                return true;
            }
        }
        let slot_idx = scratch.next_evict;
        let next = slot_idx + 1;
        scratch.next_evict = if next == scratch.slot_keys.len() { 0 } else { next };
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

    /// Evaluates the Transformer trunk directly into slot 0 without hash caching.
    pub fn forward_trunk(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4Scratch,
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
        scratch: &mut CpuV4Scratch,
    ) {
        let n = entity_mask.len();
        let d = self.config.d_model;
        let tier = self.tier;

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * self.config.entity_dim);
        assert_eq!(pair_codes.len(), n * n);

        scratch.ensure_trunk_capacity(n);
        scratch.slots[slot_idx].ensure_entities(n, d, self.config.d_pol);

        let has_film = if let Some(ref film_lin) = self.packed.film_proj {
            assert_eq!(goal.len(), self.config.goal_dim);
            let film_dim = self.config.film_out_dim();
            if scratch.film.len() < film_dim {
                scratch.film.resize(film_dim, 0.0);
            }
            simd::gemm_packed64(
                tier,
                1,
                self.config.goal_dim,
                film_dim,
                goal,
                film_lin.w.as_slice(),
                film_lin.b.as_slice(),
                &mut scratch.film[..film_dim],
            );
            true
        } else {
            false
        };

        let zero_b = self.packed.zero_bias.as_slice();
        let h_buf = &mut scratch.slots[slot_idx].h[..n * d];

        // 1. Bias-free input projection: H = entities @ enc_w
        simd::gemm_packed64(
            tier,
            n,
            self.config.entity_dim,
            d,
            entities_flat,
            self.packed.enc_w.as_slice(),
            zero_b,
            h_buf,
        );

        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            scratch.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        scratch.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        self.run_blocks_inplace(slot_idx, n, has_film, pair_codes, scratch);

        let slot = &mut scratch.slots[slot_idx];
        slot.entity_mask[..n].copy_from_slice(entity_mask);
        slot.n_entities = n;
        slot.kv_valid = false;
        slot.kv_model_gen = 0;
        let key = &mut scratch.slot_keys[slot_idx];
        key.valid = true;
        key.keyed = keyed;
        key.model_gen = self.model_gen;
        key.state_hash = state_hash;
        key.goal_hash = goal_hash;
        scratch.active_slot = slot_idx;
    }

    /// Executes the V4 transformer block stack + final RMSNorm in-place on `scratch.slots[slot_idx].h[..n * d]`.
    /// Assumes `scratch.film` (when `has_film`) and `scratch.attn_mask_bias[..n_pad16]` are already prepared.
    /// Smolgen gates are recomputed per layer from the current global token `h_0`.
    fn run_blocks_inplace(
        &self,
        slot_idx: usize,
        n: usize,
        has_film: bool,
        pair_codes: &[u32],
        scratch: &mut CpuV4Scratch,
    ) {
        let d = self.config.d_model;
        let d_ff = self.config.d_ff;
        let n_heads = self.config.n_heads;
        let head_dim = self.config.head_dim();
        let lut_entries = self.config.pair_lut_entries();
        let tier = self.tier;
        let zero_b = self.packed.zero_bias.as_slice();
        let qkv_stride = 3 * d;
        let lut1_total = self.config.baked_pair_lut_single_len();
        let n_pad16 = n.div_ceil(16) * 16;
        let h_buf = &mut scratch.slots[slot_idx].h[..n * d];

        // 2. N Pre-RMSNorm Transformer blocks (Goal-FiLM + 2D PairBias/Smolgen Self-Attn + SwiGLU FFN)
        for (l_idx, layer) in self.packed.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;

            // Optional Variable-N Smolgen: compute per-head gates (g1, g2) from pre-layer global token h_0.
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
                    scratch.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    scratch.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            // 2a. Pre-RMSNorm (+ optional Goal-FiLM) for Self-Attention
            let n1_g = layer.norm1.as_slice();
            if has_film {
                let fg = &scratch.film[film_base..film_base + d];
                let fb = &scratch.film[film_base + d..film_base + 2 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..n * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..n * d],
                );
            }

            // Packed QKV projection: [N, d] -> [N, 3*d]
            simd::gemm_packed64(
                tier,
                n,
                d,
                qkv_stride,
                &scratch.normed[..n * d],
                layer.qkv_w.as_slice(),
                zero_b,
                &mut scratch.qkv[..n * qkv_stride],
            );

            // Multi-head self-attention with 1-lookup baked 2D PairBias + key padding mask
            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &self.baked_pair_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &self.baked_pair_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &scratch.smolgen_g1[..n_heads],
                    &scratch.smolgen_g2[..n_heads],
                ))
            } else {
                None
            };
            simd::self_attend_v4(
                tier,
                n,
                n_heads,
                head_dim,
                &scratch.qkv[..n * qkv_stride],
                pair_codes,
                lut_layer1,
                lut_layer2,
                lut_entries,
                &scratch.attn_mask_bias[..n_pad16],
                &mut scratch.attn_kt,
                &mut scratch.attn_vh,
                &mut scratch.attn_probs,
                &mut scratch.attn_ctx[..n * d],
            );

            // Output projection + residual
            simd::gemm_packed64(
                tier,
                n,
                d,
                d,
                &scratch.attn_ctx[..n * d],
                layer.o_w.as_slice(),
                zero_b,
                &mut scratch.attn_out[..n * d],
            );
            simd::add_inplace(tier, h_buf, &scratch.attn_out[..n * d]);

            // 2b. Pre-RMSNorm (+ optional Goal-FiLM) for SwiGLU FFN
            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &scratch.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &scratch.film[film_base + 3 * d..film_base + 4 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..n * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n2_g,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..n * d],
                );
            }

            // SwiGLU: gate_up [N, 2*d_ff] -> silu(gate) * up [N, d_ff] -> down [N, d] + residual
            simd::gemm_packed64(
                tier,
                n,
                d,
                2 * d_ff,
                &scratch.normed[..n * d],
                layer.gate_up_w.as_slice(),
                zero_b,
                &mut scratch.gate_up[..n * 2 * d_ff],
            );
            simd::swiglu_batch_into(
                tier,
                n,
                d_ff,
                &scratch.gate_up[..n * 2 * d_ff],
                &mut scratch.swiglu[..n * d_ff],
            );
            simd::gemm_packed64(
                tier,
                n,
                d_ff,
                d,
                &scratch.swiglu[..n * d_ff],
                layer.down_w.as_slice(),
                zero_b,
                &mut scratch.ffn_out[..n * d],
            );
            simd::add_inplace(tier, h_buf, &scratch.ffn_out[..n * d]);
        }

        // 3. Final RMSNorm -> H (in-place)
        let fn_g = self.packed.final_norm.as_slice();
        simd::rms_norm_batch_inplace(tier, n, d, h_buf, fn_g, RMS_NORM_EPS);
    }

    /// Zero-allocation parameter-free recursive trunk refinement (`TRM`-style weight-tied unroll).
    ///
    /// - `cfg.max_passes() == 1`: accepts empty `z_init` and delegates directly to
    ///   `forward_trunk -> forward_value -> forward_policy_q_into` (bit-exact with single-pass).
    /// - `cfg.max_passes() > 1`: encodes `z = enc_w(entities)` and Goal-FiLM once, saves `z` into
    ///   `z_init[..n * d]`, runs `h_1 = F(z)` and `h_t = F(0.5 * z + 0.5 * h_{t-1})` in unkeyed
    ///   slot 0, recomputing Smolgen gates and value/policy/Q heads each pass, and never
    ///   contaminates keyed trunk caches or leaves `kv_valid = true`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_adaptive_into(
        &self,
        state: V4StateRef<'_>,
        actions: &[f32],
        actors: &[i16],
        targets: &[i16],
        cfg: V4Refinement,
        scratch: &mut CpuV4Scratch,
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
            scratch.slots[0].kv_valid = false;
            scratch.slots[0].kv_model_gen = 0;
            return V4AdaptiveOutput {
                value,
                passes: 1,
                all_finite,
            };
        }

        let n = state.entity_mask.len();
        let d = self.config.d_model;
        let n_act = actors.len();
        let tier = self.tier;

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(state.entities_flat.len(), n * self.config.entity_dim);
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
            n_act * self.config.action_dim,
            "actions_flat length mismatch"
        );
        assert!(
            out_policy.len() >= n_act && out_q.len() >= n_act,
            "forward_adaptive_into output slice too short"
        );

        scratch.ensure_trunk_capacity(n);
        scratch.slots[0].ensure_entities(n, d, self.config.d_pol);

        let has_film = if let Some(ref film_lin) = self.packed.film_proj {
            assert_eq!(state.goal.len(), self.config.goal_dim);
            let film_dim = self.config.film_out_dim();
            if scratch.film.len() < film_dim {
                scratch.film.resize(film_dim, 0.0);
            }
            simd::gemm_packed64(
                tier,
                1,
                self.config.goal_dim,
                film_dim,
                state.goal,
                film_lin.w.as_slice(),
                film_lin.b.as_slice(),
                &mut scratch.film[..film_dim],
            );
            true
        } else {
            false
        };

        let zero_b = self.packed.zero_bias.as_slice();
        simd::gemm_packed64(
            tier,
            n,
            self.config.entity_dim,
            d,
            state.entities_flat,
            self.packed.enc_w.as_slice(),
            zero_b,
            &mut scratch.slots[0].h[..n * d],
        );
        z_init[..n * d].copy_from_slice(&scratch.slots[0].h[..n * d]);

        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            scratch.attn_mask_bias[j] = (1.0 - state.entity_mask[j]) * (-1e9f32);
        }
        scratch.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        let max_passes = cfg.max_passes();
        for pass in 1..=max_passes {
            if pass > 1 {
                blend_half_inplace(&mut scratch.slots[0].h[..n * d], &z_init[..n * d]);
            }
            self.run_blocks_inplace(0, n, has_film, state.pair_codes, scratch);

            let slot = &mut scratch.slots[0];
            slot.entity_mask[..n].copy_from_slice(state.entity_mask);
            slot.n_entities = n;
            slot.kv_valid = false;
            slot.kv_model_gen = 0;
            let key = &mut scratch.slot_keys[0];
            key.valid = true;
            key.keyed = false;
            key.model_gen = self.model_gen;
            key.state_hash = 0;
            key.goal_hash = 0;
            scratch.active_slot = 0;

            let value = self.forward_value(scratch);
            self.forward_policy_q_into(actions, actors, targets, scratch, out_policy, out_q);
            let all_finite = adaptive_outputs_all_finite(
                &value,
                &out_policy[..n_act],
                &out_q[..n_act],
                scratch.hl_logits(),
            );

            if !all_finite || !cfg.should_continue(pass, &out_policy[..n_act], scratch.hl_logits()) {
                scratch.slots[0].kv_valid = false;
                scratch.slots[0].kv_model_gen = 0;
                return V4AdaptiveOutput {
                    value,
                    passes: pass,
                    all_finite,
                };
            }
        }
        unreachable!("max_passes >= 1 guarantees termination on pass == max_passes")
    }

    /// Evaluates the Value + Multi-Task head from GlobalSummary token `H[0]` in the active slot.
    /// Raw HL-Gauss logits, aux prob logits, and aux scalars are also readable via `scratch`.
    pub fn forward_value(&self, scratch: &mut CpuV4Scratch) -> CpuV4Value {
        let d = self.config.d_model;
        let tier = self.tier;
        assert!(
            scratch.slot_keys[scratch.active_slot].valid,
            "forward_trunk must run before forward_value"
        );
        let slot = &scratch.slots[scratch.active_slot];

        let h0 = &slot.h[..d];
        let val_h = &mut scratch.val_h[..d];
        simd::gemm_packed64(
            tier,
            1,
            d,
            d,
            h0,
            self.packed.val_fc1.w.as_slice(),
            self.packed.val_fc1.b.as_slice(),
            val_h,
        );
        simd::silu_inplace(tier, val_h);

        let val_out_pad = self.packed.val_out_pad;
        let out_raw = &mut scratch.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.packed.val_fc2_w_pad.as_slice(),
            self.packed.val_fc2_b_pad.as_slice(),
            out_raw,
        );

        decode_v4_value(&self.config, out_raw)
    }

    /// Evaluates value + multi-task outputs for a single state without populating the `TrunkCache`,
    /// pruning the final transformer layer to GlobalSummary token `0` (`O(N)` final attention and
    /// 1-row final `o_proj`/FFN/`final_norm`; **0 steady-state heap allocations**).
    ///
    /// Invalidates slot 0 of `scratch` so subsequent `forward_policy_q` or `forward_trunk_cached`
    /// calls cannot observe partial non-zero tokens.
    pub fn eval_value_only(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        pair_codes: &[u32],
        goal: &[f32],
        scratch: &mut CpuV4Scratch,
    ) -> CpuV4Value {
        let n = entity_mask.len();
        let d = self.config.d_model;
        let d_ff = self.config.d_ff;
        let n_heads = self.config.n_heads;
        let head_dim = self.config.head_dim();
        let lut_entries = self.config.pair_lut_entries();
        let tier = self.tier;

        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * self.config.entity_dim);
        assert_eq!(pair_codes.len(), n * n);

        scratch.ensure_trunk_capacity(n);
        scratch.slots[0].ensure_entities(n, d, self.config.d_pol);
        scratch.slot_keys[0].valid = false;
        scratch.slot_keys[0].keyed = false;
        scratch.slots[0].kv_valid = false;
        scratch.slots[0].kv_model_gen = 0;

        let has_film = if let Some(ref film_lin) = self.packed.film_proj {
            assert_eq!(goal.len(), self.config.goal_dim);
            let film_dim = self.config.film_out_dim();
            if scratch.film.len() < film_dim {
                scratch.film.resize(film_dim, 0.0);
            }
            simd::gemm_packed64(
                tier,
                1,
                self.config.goal_dim,
                film_dim,
                goal,
                film_lin.w.as_slice(),
                film_lin.b.as_slice(),
                &mut scratch.film[..film_dim],
            );
            true
        } else {
            false
        };

        let zero_b = self.packed.zero_bias.as_slice();
        let h_buf = &mut scratch.slots[0].h[..n * d];

        simd::gemm_packed64(
            tier,
            n,
            self.config.entity_dim,
            d,
            entities_flat,
            self.packed.enc_w.as_slice(),
            zero_b,
            h_buf,
        );

        let qkv_stride = 3 * d;
        let lut1_total = self.config.baked_pair_lut_single_len();
        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            scratch.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        scratch.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        let last_layer = self.packed.layers.len() - 1;
        for (l_idx, layer) in self.packed.layers.iter().enumerate() {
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
                    scratch.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    scratch.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            let n1_g = layer.norm1.as_slice();
            if has_film {
                let fg = &scratch.film[film_base..film_base + d];
                let fb = &scratch.film[film_base + d..film_base + 2 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..n * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    n,
                    d,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..n * d],
                );
            }

            simd::gemm_packed64(
                tier,
                n,
                d,
                qkv_stride,
                &scratch.normed[..n * d],
                layer.qkv_w.as_slice(),
                zero_b,
                &mut scratch.qkv[..n * qkv_stride],
            );

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &self.baked_pair_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &self.baked_pair_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &scratch.smolgen_g1[..n_heads],
                    &scratch.smolgen_g2[..n_heads],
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
                    &scratch.qkv[..n * qkv_stride],
                    &pair_codes[..n],
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &scratch.attn_mask_bias[..n_pad16],
                    &mut scratch.attn_probs,
                    &mut scratch.attn_ctx[..d],
                );
                1
            } else {
                simd::self_attend_v4(
                    tier,
                    n,
                    n_heads,
                    head_dim,
                    &scratch.qkv[..n * qkv_stride],
                    pair_codes,
                    lut_layer1,
                    lut_layer2,
                    lut_entries,
                    &scratch.attn_mask_bias[..n_pad16],
                    &mut scratch.attn_kt,
                    &mut scratch.attn_vh,
                    &mut scratch.attn_probs,
                    &mut scratch.attn_ctx[..n * d],
                );
                n
            };

            simd::gemm_packed64(
                tier,
                m_out,
                d,
                d,
                &scratch.attn_ctx[..m_out * d],
                layer.o_w.as_slice(),
                zero_b,
                &mut scratch.attn_out[..m_out * d],
            );
            simd::add_inplace(tier, &mut h_buf[..m_out * d], &scratch.attn_out[..m_out * d]);

            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &scratch.film[film_base + 2 * d..film_base + 3 * d];
                let fb = &scratch.film[film_base + 3 * d..film_base + 4 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    m_out,
                    d,
                    &h_buf[..m_out * d],
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..m_out * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    m_out,
                    d,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..m_out * d],
                );
            }

            simd::gemm_packed64(
                tier,
                m_out,
                d,
                2 * d_ff,
                &scratch.normed[..m_out * d],
                layer.gate_up_w.as_slice(),
                zero_b,
                &mut scratch.gate_up[..m_out * 2 * d_ff],
            );
            simd::swiglu_batch_into(
                tier,
                m_out,
                d_ff,
                &scratch.gate_up[..m_out * 2 * d_ff],
                &mut scratch.swiglu[..m_out * d_ff],
            );
            simd::gemm_packed64(
                tier,
                m_out,
                d_ff,
                d,
                &scratch.swiglu[..m_out * d_ff],
                layer.down_w.as_slice(),
                zero_b,
                &mut scratch.ffn_out[..m_out * d],
            );
            simd::add_inplace(tier, &mut h_buf[..m_out * d], &scratch.ffn_out[..m_out * d]);
        }

        // Final RMSNorm on token 0 -> val_fc1 -> SiLU -> val_fc2
        simd::rms_norm_into(
            tier,
            &h_buf[..d],
            self.packed.final_norm.as_slice(),
            RMS_NORM_EPS,
            &mut scratch.normed[..d],
        );
        let val_h = &mut scratch.val_h[..d];
        simd::gemm_packed64(
            tier,
            1,
            d,
            d,
            &scratch.normed[..d],
            self.packed.val_fc1.w.as_slice(),
            self.packed.val_fc1.b.as_slice(),
            val_h,
        );
        simd::silu_inplace(tier, val_h);
        let val_out_pad = self.packed.val_out_pad;
        let out_raw = &mut scratch.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.packed.val_fc2_w_pad.as_slice(),
            self.packed.val_fc2_b_pad.as_slice(),
            out_raw,
        );
        decode_v4_value(&self.config, out_raw)
    }

    /// Evaluates the Transformer trunk into slot 0 using an NNUE-style [`Layer0DeltaCache`].
    ///
    /// When `(net_ptr, goal_hash, n_entities)` match and `k < n` entities changed signature,
    /// skips `film_proj` and recomputes `enc_w`, Layer-0 `norm1(±FiLM)`, and Layer-0 `qkv_w`
    /// ONLY on the `k` dirty entity rows while running Layer-0 self-attention and Layers `1..L-1`
    /// identically (**0 steady-state heap allocations**).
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
        scratch: &mut CpuV4Scratch,
    ) {
        let n = entity_mask.len();
        let d = self.config.d_model;
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * self.config.entity_dim);
        assert_eq!(pair_codes.len(), n * n);
        assert_eq!(entity_sigs.len(), n);

        scratch.ensure_trunk_capacity(n);
        scratch.slots[0].ensure_entities(n, d, self.config.d_pol);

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

        let h_buf = &mut scratch.slots[0].h[..n * d];
        simd::rms_norm_batch_inplace(
            self.tier,
            n,
            d,
            h_buf,
            self.packed.final_norm.as_slice(),
            RMS_NORM_EPS,
        );

        let slot = &mut scratch.slots[0];
        slot.entity_mask[..n].copy_from_slice(entity_mask);
        slot.n_entities = n;
        slot.kv_valid = false;
        slot.kv_model_gen = 0;
        let key = &mut scratch.slot_keys[0];
        key.valid = true;
        key.keyed = false;
        key.model_gen = self.model_gen;
        key.state_hash = 0;
        key.goal_hash = 0;
        scratch.active_slot = 0;
    }

    /// Evaluates value + multi-task outputs using BOTH the NNUE-style [`Layer0DeltaCache`]
    /// (skipping `enc_w`, `film_proj`, Layer-0 `norm1`, and Layer-0 `qkv_w` on clean entities)
    /// AND final-layer `GlobalSummary` (`H[0]`) pruning (**0 steady-state heap allocations**).
    ///
    /// Invalidates slot 0 of `scratch` so subsequent `forward_policy_q` or `forward_trunk_cached`
    /// calls cannot observe partial non-zero tokens.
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
        scratch: &mut CpuV4Scratch,
    ) -> CpuV4Value {
        let n = entity_mask.len();
        let d = self.config.d_model;
        let tier = self.tier;
        assert!(n >= 1, "at least GlobalSummary token 0 is required");
        assert_eq!(entities_flat.len(), n * self.config.entity_dim);
        assert_eq!(pair_codes.len(), n * n);
        assert_eq!(entity_sigs.len(), n);

        scratch.ensure_trunk_capacity(n);
        scratch.slots[0].ensure_entities(n, d, self.config.d_pol);
        scratch.slot_keys[0].valid = false;
        scratch.slot_keys[0].keyed = false;
        scratch.slots[0].kv_valid = false;
        scratch.slots[0].kv_model_gen = 0;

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

        let h0 = &scratch.slots[0].h[..d];
        simd::rms_norm_into(
            tier,
            h0,
            self.packed.final_norm.as_slice(),
            RMS_NORM_EPS,
            &mut scratch.normed[..d],
        );
        let val_h = &mut scratch.val_h[..d];
        simd::gemm_packed64(
            tier,
            1,
            d,
            d,
            &scratch.normed[..d],
            self.packed.val_fc1.w.as_slice(),
            self.packed.val_fc1.b.as_slice(),
            val_h,
        );
        simd::silu_inplace(tier, val_h);
        let val_out_pad = self.packed.val_out_pad;
        let out_raw = &mut scratch.val_out_pad[..val_out_pad];
        simd::gemm_packed64(
            tier,
            1,
            d,
            val_out_pad,
            val_h,
            self.packed.val_fc2_w_pad.as_slice(),
            self.packed.val_fc2_b_pad.as_slice(),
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
        scratch: &mut CpuV4Scratch,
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
        let tier = self.tier;
        let zero_b = self.packed.zero_bias.as_slice();
        let layer0 = &self.packed.layers[0];
        let n1_g = layer0.norm1.as_slice();

        assert_eq!(delta.d_model, d, "Layer0DeltaCache d_model mismatch");
        assert_eq!(delta.entity_dim, ed, "Layer0DeltaCache entity_dim mismatch");
        assert_eq!(delta.film_dim, film_dim, "Layer0DeltaCache film_dim mismatch");
        if self.packed.film_proj.is_some() {
            assert_eq!(goal.len(), cfg.goal_dim);
        }

        let has_film = self.packed.film_proj.is_some();
        let hit = delta.prepare_dirty_rows(self.model_gen, goal_hash, n, entity_sigs);

        if hit {
            let k = delta.dirty_idx.len();
            if k == 0 {
                return has_film;
            }
            if k == 1 {
                let row = delta.dirty_idx[0];
                let ent_row = &entities_flat[row * ed..(row + 1) * ed];
                let h0_row = &mut delta.h0_enc[row * d..(row + 1) * d];
                simd::gemm_packed64(
                    tier,
                    1,
                    ed,
                    d,
                    ent_row,
                    self.packed.enc_w.as_slice(),
                    zero_b,
                    h0_row,
                );
                if has_film {
                    let fg = &delta.film[..d];
                    let fb = &delta.film[d..2 * d];
                    simd::rms_norm_film_batch_into(
                        tier,
                        1,
                        d,
                        h0_row,
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        &mut scratch.normed[..d],
                    );
                } else {
                    simd::rms_norm_batch_into(
                        tier,
                        1,
                        d,
                        h0_row,
                        n1_g,
                        RMS_NORM_EPS,
                        &mut scratch.normed[..d],
                    );
                }
                simd::gemm_packed64(
                    tier,
                    1,
                    d,
                    qkv_stride,
                    &scratch.normed[..d],
                    layer0.qkv_w.as_slice(),
                    zero_b,
                    &mut delta.qkv0[row * qkv_stride..(row + 1) * qkv_stride],
                );
                return has_film;
            }

            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.dirty_ent[idx * ed..(idx + 1) * ed]
                    .copy_from_slice(&entities_flat[row * ed..(row + 1) * ed]);
            }
            simd::gemm_packed64(
                tier,
                k,
                ed,
                d,
                &delta.dirty_ent[..k * ed],
                self.packed.enc_w.as_slice(),
                zero_b,
                &mut delta.dirty_h0[..k * d],
            );
            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.h0_enc[row * d..(row + 1) * d]
                    .copy_from_slice(&delta.dirty_h0[idx * d..(idx + 1) * d]);
            }
            if has_film {
                let fg = &delta.film[..d];
                let fb = &delta.film[d..2 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    k,
                    d,
                    &delta.dirty_h0[..k * d],
                    n1_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..k * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    k,
                    d,
                    &delta.dirty_h0[..k * d],
                    n1_g,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..k * d],
                );
            }
            simd::gemm_packed64(
                tier,
                k,
                d,
                qkv_stride,
                &scratch.normed[..k * d],
                layer0.qkv_w.as_slice(),
                zero_b,
                &mut delta.dirty_qkv0[..k * qkv_stride],
            );
            for (idx, &row) in delta.dirty_idx.iter().enumerate() {
                delta.qkv0[row * qkv_stride..(row + 1) * qkv_stride]
                    .copy_from_slice(&delta.dirty_qkv0[idx * qkv_stride..(idx + 1) * qkv_stride]);
            }
            return has_film;
        }

        if let Some(ref film_lin) = self.packed.film_proj {
            simd::gemm_packed64(
                tier,
                1,
                cfg.goal_dim,
                film_dim,
                goal,
                film_lin.w.as_slice(),
                film_lin.b.as_slice(),
                &mut delta.film[..film_dim],
            );
        }
        simd::gemm_packed64(
            tier,
            n,
            ed,
            d,
            entities_flat,
            self.packed.enc_w.as_slice(),
            zero_b,
            &mut delta.h0_enc[..n * d],
        );
        if has_film {
            let fg = &delta.film[..d];
            let fb = &delta.film[d..2 * d];
            simd::rms_norm_film_batch_into(
                tier,
                n,
                d,
                &delta.h0_enc[..n * d],
                n1_g,
                fg,
                fb,
                RMS_NORM_EPS,
                &mut scratch.normed[..n * d],
            );
        } else {
            simd::rms_norm_batch_into(
                tier,
                n,
                d,
                &delta.h0_enc[..n * d],
                n1_g,
                RMS_NORM_EPS,
                &mut scratch.normed[..n * d],
            );
        }
        simd::gemm_packed64(
            tier,
            n,
            d,
            qkv_stride,
            &scratch.normed[..n * d],
            layer0.qkv_w.as_slice(),
            zero_b,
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
        scratch: &mut CpuV4Scratch,
    ) {
        let d = self.config.d_model;
        let d_ff = self.config.d_ff;
        let n_heads = self.config.n_heads;
        let head_dim = self.config.head_dim();
        let lut_entries = self.config.pair_lut_entries();
        let tier = self.tier;
        let zero_b = self.packed.zero_bias.as_slice();
        let qkv_stride = 3 * d;
        let lut1_total = self.config.baked_pair_lut_single_len();
        let last_layer = self.packed.layers.len() - 1;

        let h_copy_len = if VALUE_ONLY && last_layer == 0 {
            d
        } else {
            n * d
        };
        let h_buf = &mut scratch.slots[0].h[..n * d];
        h_buf[..h_copy_len].copy_from_slice(&h0_enc[..h_copy_len]);

        let n_pad16 = n.div_ceil(16) * 16;
        for j in 0..n {
            scratch.attn_mask_bias[j] = (1.0 - entity_mask[j]) * (-1e9f32);
        }
        scratch.attn_mask_bias[n..n_pad16].fill(-1e9f32);

        for (l_idx, layer) in self.packed.layers.iter().enumerate() {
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
                    scratch.smolgen_g1[head] = 1.0 + 0.5 * alpha.tanh();
                    scratch.smolgen_g2[head] = 0.5 * beta.tanh();
                }
                true
            } else {
                false
            };

            let qkv_slice: &[f32] = if l_idx == 0 {
                qkv0
            } else {
                let n1_g = layer.norm1.as_slice();
                if has_film {
                    let fg = &film[film_base..film_base + d];
                    let fb = &film[film_base + d..film_base + 2 * d];
                    simd::rms_norm_film_batch_into(
                        tier,
                        n,
                        d,
                        h_buf,
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        &mut scratch.normed[..n * d],
                    );
                } else {
                    simd::rms_norm_batch_into(
                        tier,
                        n,
                        d,
                        h_buf,
                        n1_g,
                        RMS_NORM_EPS,
                        &mut scratch.normed[..n * d],
                    );
                }
                simd::gemm_packed64(
                    tier,
                    n,
                    d,
                    qkv_stride,
                    &scratch.normed[..n * d],
                    layer.qkv_w.as_slice(),
                    zero_b,
                    &mut scratch.qkv[..n * qkv_stride],
                );
                &scratch.qkv[..n * qkv_stride]
            };

            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &self.baked_pair_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut_layer2 = if has_smolgen {
                Some((
                    &self.baked_pair_lut
                        [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len],
                    &scratch.smolgen_g1[..n_heads],
                    &scratch.smolgen_g2[..n_heads],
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
                    &scratch.attn_mask_bias[..n_pad16],
                    &mut scratch.attn_probs,
                    &mut scratch.attn_ctx[..d],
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
                    &scratch.attn_mask_bias[..n_pad16],
                    &mut scratch.attn_kt,
                    &mut scratch.attn_vh,
                    &mut scratch.attn_probs,
                    &mut scratch.attn_ctx[..n * d],
                );
                n
            };

            simd::gemm_packed64(
                tier,
                m_out,
                d,
                d,
                &scratch.attn_ctx[..m_out * d],
                layer.o_w.as_slice(),
                zero_b,
                &mut scratch.attn_out[..m_out * d],
            );
            simd::add_inplace(tier, &mut h_buf[..m_out * d], &scratch.attn_out[..m_out * d]);

            let n2_g = layer.norm2.as_slice();
            if has_film {
                let fg = &film[film_base + 2 * d..film_base + 3 * d];
                let fb = &film[film_base + 3 * d..film_base + 4 * d];
                simd::rms_norm_film_batch_into(
                    tier,
                    m_out,
                    d,
                    &h_buf[..m_out * d],
                    n2_g,
                    fg,
                    fb,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..m_out * d],
                );
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    m_out,
                    d,
                    &h_buf[..m_out * d],
                    n2_g,
                    RMS_NORM_EPS,
                    &mut scratch.normed[..m_out * d],
                );
            }

            simd::gemm_packed64(
                tier,
                m_out,
                d,
                2 * d_ff,
                &scratch.normed[..m_out * d],
                layer.gate_up_w.as_slice(),
                zero_b,
                &mut scratch.gate_up[..m_out * 2 * d_ff],
            );
            simd::swiglu_batch_into(
                tier,
                m_out,
                d_ff,
                &scratch.gate_up[..m_out * 2 * d_ff],
                &mut scratch.swiglu[..m_out * d_ff],
            );
            simd::gemm_packed64(
                tier,
                m_out,
                d_ff,
                d,
                &scratch.swiglu[..m_out * d_ff],
                layer.down_w.as_slice(),
                zero_b,
                &mut scratch.ffn_out[..m_out * d],
            );
            simd::add_inplace(tier, &mut h_buf[..m_out * d], &scratch.ffn_out[..m_out * d]);
        }
    }

    /// Evaluates the Transformer trunk across `inputs.len()` independent states (supporting
    /// mixed entity counts `N_i`) by concatenating token rows into batched GEMMs and chunking
    /// internally for L2 locality. Populates `scratch.tokens()` / `scratch.state_tokens(i)`.
    pub fn forward_trunk_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4BatchScratch,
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

    /// Evaluates trunk + value head across `inputs.len()` independent states (supporting mixed
    /// entity counts `N_i`) into `out[..inputs.len()]` with **0 steady-state heap allocations**,
    /// automatically chunking when `inputs.len() > scratch.max_batch` or total tokens exceed
    /// `scratch.max_chunk_tokens`.
    pub fn eval_batch(
        &self,
        inputs: &[V4StateRef<'_>],
        scratch: &mut CpuV4BatchScratch,
        out: &mut [CpuV4Value],
    ) {
        let b_total = inputs.len();
        assert!(
            out.len() >= b_total,
            "CpuV4Net::eval_batch: output slice len {} < inputs len {}",
            out.len(),
            b_total
        );
        if b_total == 0 {
            return;
        }

        let d = self.config.d_model;
        let tier = self.tier;
        let val_out_pad = self.packed.val_out_pad;
        let fn_g = self.packed.final_norm.as_slice();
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

            // Final RMSNorm on the compacted post-layer-(L-1) GlobalSummary tokens in val_h0_batch.
            simd::rms_norm_batch_inplace(
                tier,
                chunk_b,
                d,
                &mut scratch.val_h0_batch[..chunk_b * d],
                fn_g,
                RMS_NORM_EPS,
            );

            // Batched Value MLP: val_fc1 -> SiLU -> val_fc2
            simd::gemm_packed64(
                tier,
                chunk_b,
                d,
                d,
                &scratch.val_h0_batch[..chunk_b * d],
                self.packed.val_fc1.w.as_slice(),
                self.packed.val_fc1.b.as_slice(),
                &mut scratch.val_h_batch[..chunk_b * d],
            );
            simd::silu_inplace(tier, &mut scratch.val_h_batch[..chunk_b * d]);
            simd::gemm_packed64(
                tier,
                chunk_b,
                d,
                val_out_pad,
                &scratch.val_h_batch[..chunk_b * d],
                self.packed.val_fc2_w_pad.as_slice(),
                self.packed.val_fc2_b_pad.as_slice(),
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
        scratch: &mut CpuV4BatchScratch,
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
        let tier = self.tier;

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

        // 0. Batched Goal-FiLM: [chunk_b, goal_dim] -> [chunk_b, film_dim]
        let film_dim = if goal_dim > 0 { cfg.film_out_dim() } else { 0 };
        let has_film = if let Some(ref film_lin) = self.packed.film_proj {
            let goals_src: &[f32] = if chunk_b == 1 {
                chunk[0].goal
            } else {
                for (b, s) in chunk.iter().enumerate() {
                    scratch.goals_batch[b * goal_dim..(b + 1) * goal_dim].copy_from_slice(s.goal);
                }
                &scratch.goals_batch[..chunk_b * goal_dim]
            };
            simd::gemm_packed64(
                tier,
                chunk_b,
                goal_dim,
                film_dim,
                goals_src,
                film_lin.w.as_slice(),
                film_lin.b.as_slice(),
                &mut scratch.film_batch[..chunk_b * film_dim],
            );
            true
        } else {
            false
        };

        let zero_b = self.packed.zero_bias.as_slice();
        let h_buf = &mut scratch.h[tok_base * d..(tok_base + chunk_m) * d];

        // 1. Batched input projection: H = entities @ enc_w ([chunk_m, entity_dim] -> [chunk_m, d])
        let entities_src: &[f32] = if chunk_b == 1 {
            chunk[0].entities_flat
        } else {
            for (b, s) in chunk.iter().enumerate() {
                let off = scratch.chunk_offsets[b];
                let n_b = scratch.chunk_offsets[b + 1] - off;
                scratch.entities_batch[off * entity_dim..(off + n_b) * entity_dim]
                    .copy_from_slice(s.entities_flat);
            }
            &scratch.entities_batch[..chunk_m * entity_dim]
        };
        simd::gemm_packed64(
            tier,
            chunk_m,
            entity_dim,
            d,
            entities_src,
            self.packed.enc_w.as_slice(),
            zero_b,
            h_buf,
        );

        let qkv_stride = 3 * d;
        let lut1_total = cfg.baked_pair_lut_single_len();

        // 2. Transformer layers: batched GEMMs across chunk_m, per-state FiLM/Smolgen/Self-Attn.
        // In value-only mode (!apply_final_norm), the final layer prunes to GlobalSummary token 0
        // per state (O(N) attention + chunk_b rows for o_proj/norm2/FFN written into val_h0_batch).
        let last_layer = self.packed.layers.len() - 1;
        for (l_idx, layer) in self.packed.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;
            let prune_to_tok0 = !apply_final_norm && l_idx == last_layer;

            // 2a. Pre-RMSNorm (+ per-state Goal-FiLM) for Self-Attention
            let n1_g = layer.norm1.as_slice();
            if has_film {
                for b in 0..chunk_b {
                    let off = scratch.chunk_offsets[b];
                    let end_off = scratch.chunk_offsets[b + 1];
                    let n_b = end_off - off;
                    let f_off = b * film_dim + film_base;
                    let fg = &scratch.film_batch[f_off..f_off + d];
                    let fb = &scratch.film_batch[f_off + d..f_off + 2 * d];
                    simd::rms_norm_film_batch_into(
                        tier,
                        n_b,
                        d,
                        &h_buf[off * d..end_off * d],
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        &mut scratch.buf_d0[off * d..end_off * d],
                    );
                }
            } else {
                simd::rms_norm_batch_into(
                    tier,
                    chunk_m,
                    d,
                    h_buf,
                    n1_g,
                    RMS_NORM_EPS,
                    &mut scratch.buf_d0[..chunk_m * d],
                );
            }

            // Batched QKV projection: [chunk_m, d] -> [chunk_m, 3*d]
            simd::gemm_packed64(
                tier,
                chunk_m,
                d,
                qkv_stride,
                &scratch.buf_d0[..chunk_m * d],
                layer.qkv_w.as_slice(),
                zero_b,
                &mut scratch.qkv[..chunk_m * qkv_stride],
            );

            // Per-state Smolgen + 2D PairBias Self-Attention (h_buf still holds pre-layer tokens!)
            let layer_lut_off = l_idx * n_heads * lut_entries;
            let layer_lut_len = n_heads * lut_entries;
            let lut_layer1 = &self.baked_pair_lut[layer_lut_off..layer_lut_off + layer_lut_len];
            let lut2_slice = layer.smolgen.as_ref().map(|_| {
                &self.baked_pair_lut
                    [lut1_total + layer_lut_off..lut1_total + layer_lut_off + layer_lut_len]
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
                        &mut scratch.buf_d0[b * d..(b + 1) * d],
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
                        &mut scratch.buf_d0[off * d..(off + n_b) * d],
                    );
                }
            }

            if prune_to_tok0 {
                // Compacted final-layer o_proj + residual + norm2 + SwiGLU FFN on ONLY chunk_b rows.
                let h0_out = &mut scratch.val_h0_batch[..chunk_b * d];
                simd::gemm_packed64(
                    tier,
                    chunk_b,
                    d,
                    d,
                    &scratch.buf_d0[..chunk_b * d],
                    layer.o_w.as_slice(),
                    zero_b,
                    &mut scratch.buf_d1[..chunk_b * d],
                );
                simd::add_inplace(tier, h0_out, &scratch.buf_d1[..chunk_b * d]);

                let n2_g = layer.norm2.as_slice();
                if has_film {
                    for b in 0..chunk_b {
                        let f_off = b * film_dim + film_base;
                        let fg = &scratch.film_batch[f_off + 2 * d..f_off + 3 * d];
                        let fb = &scratch.film_batch[f_off + 3 * d..f_off + 4 * d];
                        simd::rms_norm_film_batch_into(
                            tier,
                            1,
                            d,
                            &h0_out[b * d..(b + 1) * d],
                            n2_g,
                            fg,
                            fb,
                            RMS_NORM_EPS,
                            &mut scratch.buf_d0[b * d..(b + 1) * d],
                        );
                    }
                } else {
                    simd::rms_norm_batch_into(
                        tier,
                        chunk_b,
                        d,
                        h0_out,
                        n2_g,
                        RMS_NORM_EPS,
                        &mut scratch.buf_d0[..chunk_b * d],
                    );
                }

                simd::gemm_packed64(
                    tier,
                    chunk_b,
                    d,
                    2 * d_ff,
                    &scratch.buf_d0[..chunk_b * d],
                    layer.gate_up_w.as_slice(),
                    zero_b,
                    &mut scratch.gate_up[..chunk_b * 2 * d_ff],
                );
                simd::swiglu_batch_into(
                    tier,
                    chunk_b,
                    d_ff,
                    &scratch.gate_up[..chunk_b * 2 * d_ff],
                    &mut scratch.swiglu[..chunk_b * d_ff],
                );
                simd::gemm_packed64(
                    tier,
                    chunk_b,
                    d_ff,
                    d,
                    &scratch.swiglu[..chunk_b * d_ff],
                    layer.down_w.as_slice(),
                    zero_b,
                    &mut scratch.buf_d1[..chunk_b * d],
                );
                simd::add_inplace(tier, h0_out, &scratch.buf_d1[..chunk_b * d]);
            } else {
                // Batched output projection + residual
                simd::gemm_packed64(
                    tier,
                    chunk_m,
                    d,
                    d,
                    &scratch.buf_d0[..chunk_m * d],
                    layer.o_w.as_slice(),
                    zero_b,
                    &mut scratch.buf_d1[..chunk_m * d],
                );
                simd::add_inplace(tier, h_buf, &scratch.buf_d1[..chunk_m * d]);

                // 2b. Pre-RMSNorm (+ per-state Goal-FiLM) for SwiGLU FFN
                let n2_g = layer.norm2.as_slice();
                if has_film {
                    for b in 0..chunk_b {
                        let off = scratch.chunk_offsets[b];
                        let end_off = scratch.chunk_offsets[b + 1];
                        let n_b = end_off - off;
                        let f_off = b * film_dim + film_base;
                        let fg = &scratch.film_batch[f_off + 2 * d..f_off + 3 * d];
                        let fb = &scratch.film_batch[f_off + 3 * d..f_off + 4 * d];
                        simd::rms_norm_film_batch_into(
                            tier,
                            n_b,
                            d,
                            &h_buf[off * d..end_off * d],
                            n2_g,
                            fg,
                            fb,
                            RMS_NORM_EPS,
                            &mut scratch.buf_d0[off * d..end_off * d],
                        );
                    }
                } else {
                    simd::rms_norm_batch_into(
                        tier,
                        chunk_m,
                        d,
                        h_buf,
                        n2_g,
                        RMS_NORM_EPS,
                        &mut scratch.buf_d0[..chunk_m * d],
                    );
                }

                // Batched SwiGLU FFN: gate_up [chunk_m, 2*d_ff] -> swiglu [chunk_m, d_ff] -> down [chunk_m, d] + residual
                simd::gemm_packed64(
                    tier,
                    chunk_m,
                    d,
                    2 * d_ff,
                    &scratch.buf_d0[..chunk_m * d],
                    layer.gate_up_w.as_slice(),
                    zero_b,
                    &mut scratch.gate_up[..chunk_m * 2 * d_ff],
                );
                simd::swiglu_batch_into(
                    tier,
                    chunk_m,
                    d_ff,
                    &scratch.gate_up[..chunk_m * 2 * d_ff],
                    &mut scratch.swiglu[..chunk_m * d_ff],
                );
                simd::gemm_packed64(
                    tier,
                    chunk_m,
                    d_ff,
                    d,
                    &scratch.swiglu[..chunk_m * d_ff],
                    layer.down_w.as_slice(),
                    zero_b,
                    &mut scratch.buf_d1[..chunk_m * d],
                );
                simd::add_inplace(tier, h_buf, &scratch.buf_d1[..chunk_m * d]);
            }
        }

        // 3. Optional final RMSNorm across all tokens (skipped in eval_batch, which norms token-0 directly).
        if apply_final_norm {
            let fn_g = self.packed.final_norm.as_slice();
            simd::rms_norm_batch_inplace(tier, chunk_m, d, h_buf, fn_g, RMS_NORM_EPS);
        }
    }

    /// Lazily populates prepacked entity `K_t, V_h, mask_bias` and `Actor, Target` projections
    /// for the active trunk slot.
    fn ensure_policy_kv(&self, scratch: &mut CpuV4Scratch) {
        let tier = self.tier;
        let active = scratch.active_slot;
        assert!(
            scratch.slot_keys[active].valid,
            "forward_trunk must run before forward_policy_q"
        );
        if scratch.slots[active].kv_valid
            && scratch.slots[active].kv_tier == tier
            && scratch.slots[active].kv_model_gen == self.model_gen
            && scratch.slot_keys[active].model_gen == self.model_gen
        {
            return;
        }
        let n = scratch.slots[active].n_entities;
        let d = self.config.d_model;
        let d_pol = self.config.d_pol;
        let n_pol_heads = self.config.n_pol_heads;
        let pol_head_dim = self.config.pol_head_dim();
        let zero_b = self.packed.zero_bias.as_slice();

        scratch.ensure_trunk_capacity(n);
        let slot = &mut scratch.slots[active];
        slot.ensure_entities(n, d, d_pol);
        let h = &slot.h[..n * d];
        let kvat_stride = 4 * d_pol;
        let pol_kvat = &mut scratch.pol_kvat_tmp[..n * kvat_stride];

        simd::gemm_packed64(
            tier,
            n,
            d,
            kvat_stride,
            h,
            self.packed.pol_kvat_w.as_slice(),
            zero_b,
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

    /// Shared cross-attention + residual + MLP body computing `scratch.pol_h[..n_act * d_pol]`.
    fn run_policy_q_hidden(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &mut CpuV4Scratch,
    ) {
        let n_act = actor_indices.len();
        assert_eq!(target_indices.len(), n_act, "target_indices length mismatch");
        assert_eq!(
            actions_flat.len(),
            n_act * self.config.action_dim,
            "actions_flat length mismatch"
        );

        self.ensure_policy_kv(scratch);
        scratch.ensure_action_capacity(n_act);

        let d_pol = self.config.d_pol;
        let n_pol_heads = self.config.n_pol_heads;
        let pol_head_dim = self.config.pol_head_dim();
        let tier = self.tier;

        // 1. Q_a = W_act(action_feat) + b_act
        simd::gemm_packed64(
            tier,
            n_act,
            self.config.action_dim,
            d_pol,
            actions_flat,
            self.packed.act_proj.w.as_slice(),
            self.packed.act_proj.b.as_slice(),
            &mut scratch.q_act[..n_act * d_pol],
        );

        let slot = &scratch.slots[scratch.active_slot];
        let n_ent = slot.n_entities;
        let pol_actor = &slot.pol_actor[..n_ent * d_pol];
        let pol_target = &slot.pol_target[..n_ent * d_pol];

        // 2. Add W_actor(H[actor_idx]) + W_target(H[target_idx]) (-1 -> zero)
        for a in 0..n_act {
            let qa = &mut scratch.q_act[a * d_pol..(a + 1) * d_pol];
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

        // Batched multi-head Cross-Attention over prepacked per-head entity K_t / V_h
        simd::attend_shared_kv_prepacked(
            tier,
            n_act,
            n_ent,
            n_pol_heads,
            pol_head_dim,
            &scratch.q_act[..n_act * d_pol],
            &slot.pol_kt,
            &slot.pol_vh,
            &slot.pol_mask_bias,
            &mut scratch.attn_probs,
            &mut scratch.pol_ctx[..n_act * d_pol],
        );

        // 3. Residual O: res_a = Q_a + pol_o(ctx_a)
        simd::gemm_packed64(
            tier,
            n_act,
            d_pol,
            d_pol,
            &scratch.pol_ctx[..n_act * d_pol],
            self.packed.pol_o.w.as_slice(),
            self.packed.pol_o.b.as_slice(),
            &mut scratch.pol_o_out[..n_act * d_pol],
        );
        simd::add_inplace(
            tier,
            &mut scratch.pol_o_out[..n_act * d_pol],
            &scratch.q_act[..n_act * d_pol],
        );

        // 4. Linear(d_pol -> d_pol) + SiLU
        simd::gemm_packed64(
            tier,
            n_act,
            d_pol,
            d_pol,
            &scratch.pol_o_out[..n_act * d_pol],
            self.packed.pol_fc1.w.as_slice(),
            self.packed.pol_fc1.b.as_slice(),
            &mut scratch.pol_h[..n_act * d_pol],
        );
        simd::silu_inplace(tier, &mut scratch.pol_h[..n_act * d_pol]);
    }

    /// Evaluates Action-to-Entity Cross-Attention + Sibling Q-Head into caller-provided slices
    /// (`0` heap allocations when `scratch` was sized for `>= n_actions`).
    pub fn forward_policy_q_into(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &mut CpuV4Scratch,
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
        let tier = self.tier;
        let w0 = &self.packed.pol_fc2_w0.as_slice()[..d_pol];
        let w1 = &self.packed.pol_fc2_w1.as_slice()[..d_pol];
        let [b0, b1] = self.packed.pol_fc2_b;
        simd::dot2_batch_bias(
            tier,
            n_act,
            d_pol,
            &scratch.pol_h[..n_act * d_pol],
            w0,
            w1,
            b0,
            b1,
            &mut out_policy[..n_act],
            &mut out_q[..n_act],
        );
    }

    /// Convenience zero-allocation wrapper storing `(policy_logits, sibling_q)` inside `scratch`.
    pub fn forward_policy_q<'a>(
        &self,
        actions_flat: &[f32],
        actor_indices: &[i16],
        target_indices: &[i16],
        scratch: &'a mut CpuV4Scratch,
    ) -> (&'a [f32], &'a [f32]) {
        let n_act = actor_indices.len();
        if n_act == 0 {
            return (&[], &[]);
        }
        self.run_policy_q_hidden(actions_flat, actor_indices, target_indices, scratch);
        let d_pol = self.config.d_pol;
        let tier = self.tier;
        let w0 = &self.packed.pol_fc2_w0.as_slice()[..d_pol];
        let w1 = &self.packed.pol_fc2_w1.as_slice()[..d_pol];
        let [b0, b1] = self.packed.pol_fc2_b;
        simd::dot2_batch_bias(
            tier,
            n_act,
            d_pol,
            &scratch.pol_h[..n_act * d_pol],
            w0,
            w1,
            b0,
            b1,
            &mut scratch.policy_logits[..n_act],
            &mut scratch.sibling_q[..n_act],
        );
        (&scratch.policy_logits[..n_act], &scratch.sibling_q[..n_act])
    }
}

#[cfg(test)]
mod wave40a_tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    type Wave40aInputs = (
        Vec<f32>,
        Vec<f32>,
        Vec<u32>,
        Vec<f32>,
        Vec<f32>,
        Vec<i16>,
        Vec<i16>,
        Vec<u64>,
    );

    fn make_inputs(cfg: &V4Config, n: usize, a: usize, seed: u64) -> Wave40aInputs {
        let mut rng = SplitMix64::new(seed);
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
        let sigs: Vec<u64> = (0..n as u64).map(|i| 100 + i).collect();
        (entities, mask, pair_codes, goal, actions, actor_idx, target_idx, sigs)
    }

    fn assert_slice_bits_eq(got: &[f32], expected: &[f32], label: &str) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}[{i}] bit mismatch: got={a} ({:#010x}) != expected={b} ({:#010x})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }

    #[test]
    fn wave40a_cpu_v4_monotonic_gen_refresh_clone_same_addr_and_transactional_reject() {
        let cfg = V4Config::student_96x2().with_smolgen(true);
        let (entities, mask, pair_codes, goal, actions, actor_idx, target_idx, sigs) =
            make_inputs(&cfg, 8, 5, 40_001);
        let a = actor_idx.len();

        let mut net = CpuV4Net::deterministic_init(cfg, 40_100).expect("init net1");
        let net2 = CpuV4Net::deterministic_init(cfg, 40_200).expect("init net2");
        let w1 = net.weights().to_vec();
        let w2 = net2.weights().to_vec();

        let mut scratch = CpuV4Scratch::for_config(&cfg, 8, a, 4);
        let mut delta: Layer0DeltaCache<u64> = Layer0DeltaCache::new(&cfg, 8);
        let mut pol_reused = vec![0.0f32; a];
        let mut q_reused = vec![0.0f32; a];

        // Warm trunk cache, delta cache, and lazy policy K/V under net1.
        let hit0 = net.forward_trunk_cached(11, 22, &entities, &mask, &pair_codes, &goal, &mut scratch);
        assert!(!hit0);
        let hit1 = net.forward_trunk_cached(11, 22, &entities, &mask, &pair_codes, &goal, &mut scratch);
        assert!(hit1);
        let v1_before = net.forward_value(&mut scratch);
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut scratch, &mut pol_reused, &mut q_reused);
        assert!(scratch.active_kv_cached());
        net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 22, &sigs, &mut delta, &mut scratch);
        let recomputes_before = delta.stats().full_recomputes;
        // Re-populate keyed slot (incremental overwrote slot 0) with warm K/V for post-refresh tests.
        let _ = net.forward_trunk_cached(11, 22, &entities, &mask, &pair_codes, &goal, &mut scratch);
        assert!(net.forward_trunk_cached(11, 22, &entities, &mask, &pair_codes, &goal, &mut scratch));
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut scratch, &mut pol_reused, &mut q_reused);
        let pol_before = pol_reused.clone();
        let q_before = q_reused.clone();

        // 1. Transactional non-finite rejection must NOT mutate weights, LUT, or model_gen.
        let gen_before = net.model_gen();
        let lut_before = net.baked_pair_lut().to_vec();
        let layout = cfg.layout();
        for (bad_val, bad_idx) in [
            (f32::NAN, layout.pair_table.off),
            (f32::INFINITY, layout.enc_proj.w_off + 3),
            (f32::NEG_INFINITY, layout.pol_fc2.b_off),
        ] {
            let mut bad_w = w2.clone();
            bad_w[bad_idx] = bad_val;
            assert!(
                net.update_weights_inplace(&bad_w).is_err(),
                "expected Err for non-finite weight {bad_val} at idx {bad_idx}"
            );
            assert_eq!(net.model_gen(), gen_before);
            assert_slice_bits_eq(net.weights(), &w1, "weights preserved on reject");
            assert_slice_bits_eq(net.baked_pair_lut(), &lut_before, "lut preserved on reject");
        }
        // Outputs & cache hit remain bit-exact after rejected reload.
        assert!(net.forward_trunk_cached(11, 22, &entities, &mask, &pair_codes, &goal, &mut scratch));
        let v_after_reject = net.forward_value(&mut scratch);
        assert_eq!(v_after_reject.value_unit.to_bits(), v1_before.value_unit.to_bits());
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut scratch, &mut pol_reused, &mut q_reused);
        assert_slice_bits_eq(&pol_reused, &pol_before, "policy preserved after reject");
        assert_slice_bits_eq(&q_reused, &q_before, "q preserved after reject");

        // Construction also rejects non-finite cleanly.
        let mut bad_ctor = w1.clone();
        bad_ctor[0] = f32::NAN;
        assert!(CpuV4Net::from_weights(cfg, bad_ctor).is_err());

        // 2. Successful in-place refresh (same address, same hashes & entity sigs) bumps model_gen
        //    and invalidates trunk cache, Layer0DeltaCache, AND lazy K/V cache.
        net.update_weights_inplace(&w2).expect("valid refresh");
        assert_ne!(net.model_gen(), gen_before);

        // Fresh reference outputs under w2.
        let mut fresh_sc = CpuV4Scratch::for_config(&cfg, 8, a, 2);
        let mut pol_fresh = vec![0.0f32; a];
        let mut q_fresh = vec![0.0f32; a];
        net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut fresh_sc);
        let v2_fresh = net.forward_value(&mut fresh_sc);
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut fresh_sc, &mut pol_fresh, &mut q_fresh);
        let h2_fresh = fresh_sc.active_tokens().to_vec();
        assert_ne!(v2_fresh.value_unit.to_bits(), v1_before.value_unit.to_bits());

        // Direct lazy K/V check before re-running trunk: active slot's old K/V must NOT be reused!
        let old_slot_tokens = scratch.active_tokens().to_vec();
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut scratch, &mut pol_reused, &mut q_reused);
        let mut kv_ref_sc = CpuV4Scratch::for_config(&cfg, 8, a, 2);
        net.seed_keyed_trunk_slot(&mut kv_ref_sc, 999, 999, 8, &old_slot_tokens, &mask);
        let mut pol_kv_ref = vec![0.0f32; a];
        let mut q_kv_ref = vec![0.0f32; a];
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut kv_ref_sc, &mut pol_kv_ref, &mut q_kv_ref);
        assert_slice_bits_eq(&pol_reused, &pol_kv_ref, "lazy kv recomputed after gen bump (pol)");
        assert_slice_bits_eq(&q_reused, &q_kv_ref, "lazy kv recomputed after gen bump (q)");

        // Reused trunk cache MUST miss and match fresh scratch bit-for-bit.
        let hit_after_refresh =
            net.forward_trunk_cached(11, 22, &entities, &mask, &pair_codes, &goal, &mut scratch);
        assert!(!hit_after_refresh, "same hash after refresh must miss TrunkCache");
        assert_slice_bits_eq(scratch.active_tokens(), &h2_fresh, "trunk after refresh");
        let v2_reused = net.forward_value(&mut scratch);
        assert_eq!(v2_reused.value_unit.to_bits(), v2_fresh.value_unit.to_bits());
        net.forward_policy_q_into(&actions, &actor_idx, &target_idx, &mut scratch, &mut pol_reused, &mut q_reused);
        assert_slice_bits_eq(&pol_reused, &pol_fresh, "policy after refresh");
        assert_slice_bits_eq(&q_reused, &q_fresh, "q after refresh");

        // Reused Layer0DeltaCache with identical entity_sigs MUST force full recompute and match fresh.
        net.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 22, &sigs, &mut delta, &mut scratch);
        assert!(delta.stats().full_recomputes > recomputes_before);
        assert_slice_bits_eq(scratch.active_tokens(), &h2_fresh, "delta trunk after refresh");
        let v2_inc = net.eval_value_incremental(&entities, &mask, &pair_codes, &goal, 22, &sigs, &mut delta, &mut scratch);
        let v2_val_only_fresh = net.eval_value_only(&entities, &mask, &pair_codes, &goal, &mut fresh_sc);
        assert_eq!(v2_inc.value_unit.to_bits(), v2_val_only_fresh.value_unit.to_bits());

        // 3. Clone gets a distinct generation and does not alias original's caches.
        let cloned = net.clone();
        assert_ne!(cloned.model_gen(), net.model_gen());
        let _ = net.forward_trunk_cached(77, 88, &entities, &mask, &pair_codes, &goal, &mut scratch);
        assert!(
            !cloned.forward_trunk_cached(77, 88, &entities, &mask, &pair_codes, &goal, &mut scratch),
            "clone must not hit original's TrunkCache slot"
        );

        // 4. Same-address replacement (*boxed = other) must NOT alias cached trunk or delta rows.
        let mut boxed = Box::new(CpuV4Net::deterministic_init(cfg, 40_300).expect("box a"));
        let addr_before = (&*boxed as *const CpuV4Net) as usize;
        let _ = boxed.forward_trunk_cached(55, 66, &entities, &mask, &pair_codes, &goal, &mut scratch);
        boxed.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 66, &sigs, &mut delta, &mut scratch);
        let v_box_a = boxed.forward_value(&mut scratch);

        *boxed = CpuV4Net::deterministic_init(cfg, 40_400).expect("box b");
        assert_eq!((&*boxed as *const CpuV4Net) as usize, addr_before);

        let mut fresh_b = CpuV4Scratch::for_config(&cfg, 8, a, 2);
        boxed.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut fresh_b);
        let v_box_b_ref = boxed.forward_value(&mut fresh_b);
        let h_box_b_ref = fresh_b.active_tokens().to_vec();
        assert_ne!(v_box_b_ref.value_unit.to_bits(), v_box_a.value_unit.to_bits());

        assert!(
            !boxed.forward_trunk_cached(55, 66, &entities, &mask, &pair_codes, &goal, &mut scratch),
            "same-address replacement must miss TrunkCache"
        );
        assert_slice_bits_eq(scratch.active_tokens(), &h_box_b_ref, "same-addr trunk");
        assert_eq!(
            boxed.forward_value(&mut scratch).value_unit.to_bits(),
            v_box_b_ref.value_unit.to_bits()
        );
        boxed.forward_trunk_incremental(&entities, &mask, &pair_codes, &goal, 66, &sigs, &mut delta, &mut scratch);
        assert_slice_bits_eq(scratch.active_tokens(), &h_box_b_ref, "same-addr delta trunk");
    }

    #[test]
    fn wave40a_cpu_v4_malformed_input_bounds_panic_cleanly() {
        let cfg = V4Config::student_96x2();
        let net = CpuV4Net::deterministic_init(cfg, 40_500).expect("init");
        let (entities, mask, pair_codes, goal, actions, actor_idx, target_idx, _) =
            make_inputs(&cfg, 6, 4, 40_501);
        let mut scratch = CpuV4Scratch::for_config(&cfg, 6, 4, 2);
        net.forward_trunk(&entities, &mask, &pair_codes, &goal, &mut scratch);

        let mut out_pol = [0.0f32; 4];
        let mut out_q = [0.0f32; 4];

        // Short actions_flat
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                net.forward_policy_q_into(
                    &actions[..actions.len() - 1],
                    &actor_idx,
                    &target_idx,
                    &mut scratch,
                    &mut out_pol,
                    &mut out_q,
                );
            }))
            .is_err()
        );
        // Mismatched target_indices
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                net.forward_policy_q_into(
                    &actions,
                    &actor_idx,
                    &target_idx[..target_idx.len() - 1],
                    &mut scratch,
                    &mut out_pol,
                    &mut out_q,
                );
            }))
            .is_err()
        );
        // Short out_policy
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                net.forward_policy_q_into(
                    &actions,
                    &actor_idx,
                    &target_idx,
                    &mut scratch,
                    &mut out_pol[..3],
                    &mut out_q,
                );
            }))
            .is_err()
        );
        // Short entities_flat
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                net.forward_trunk(
                    &entities[..entities.len() - 1],
                    &mask,
                    &pair_codes,
                    &goal,
                    &mut scratch,
                );
            }))
            .is_err()
        );
        // Short pair_codes
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                net.eval_value_only(
                    &entities,
                    &mask,
                    &pair_codes[..pair_codes.len() - 1],
                    &goal,
                    &mut scratch,
                );
            }))
            .is_err()
        );
    }
}
