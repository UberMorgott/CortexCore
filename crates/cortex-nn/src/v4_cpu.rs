//! Zero-allocation, portable SIMD `CpuV4Net` (`AVX-512F+FMA` -> `AVX2+FMA` -> `Scalar`)
//! mirroring Burn `V4Model` with 1-lookup baked 2D PairBias LUT, lazy policy K/V cache,
//! and a ring-buffered `TrunkCache` keyed by `u64` state hash.

use std::io;
use std::path::Path;

use cortex_env::SplitMix64;

use crate::config::LinearSlice;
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
    pub(crate) actor_w: AlignedBuf,
    pub(crate) target_w: AlignedBuf,
    pub(crate) pol_k_w: AlignedBuf,
    pub(crate) pol_v_w: AlignedBuf,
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

        let zero_len = (3 * cfg.d_model).max(2 * cfg.d_ff).max(cfg.d_pol);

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
            actor_w: pack_mat(layout.actor_proj),
            target_w: pack_mat(layout.target_proj),
            pol_k_w: pack_mat(layout.pol_k),
            pol_v_w: pack_mat(layout.pol_v),
            pol_o: pack_lin(layout.pol_o),
            pol_fc1: pack_lin(layout.pol_fc1),
            pol_fc2_w0,
            pol_fc2_w1,
            pol_fc2_b,
            zero_bias: AlignedBuf::zeros(zero_len),
        }
    }

    /// Zero-allocation in-place repack for live Burn -> CPU weight sync.
    fn update_from_flat(&mut self, cfg: &V4Config, flat: &[f32]) {
        let layout = V4WeightLayout::compute(*cfg);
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
        upd_mat(&mut self.actor_w, layout.actor_proj);
        upd_mat(&mut self.target_w, layout.target_proj);
        upd_mat(&mut self.pol_k_w, layout.pol_k);
        upd_mat(&mut self.pol_v_w, layout.pol_v);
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

/// Decoded output from `CpuV4Net::forward_value`.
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

/// One ring-buffer entry inside `TrunkCache` storing trunk token states + lazy policy K/V projections.
#[derive(Debug, Clone)]
pub(crate) struct TrunkCacheSlot {
    pub(crate) valid: bool,
    pub(crate) keyed: bool,
    pub(crate) net_ptr: usize,
    pub(crate) state_hash: u64,
    pub(crate) goal_hash: u64,
    pub(crate) n_entities: usize,
    /// Final trunk hidden states `H: [n_entities, d_model]`.
    pub(crate) h: Vec<f32>,
    /// Entity validity mask `[n_entities]` (1.0 valid, 0.0 padded).
    pub(crate) entity_mask: Vec<f32>,
    /// Lazy policy/Q entity projections (computed only on first `forward_policy_q` call for this slot).
    pub(crate) kv_valid: bool,
    pub(crate) pol_k: Vec<f32>,
    pub(crate) pol_v: Vec<f32>,
    pub(crate) pol_actor: Vec<f32>,
    pub(crate) pol_target: Vec<f32>,
}

impl TrunkCacheSlot {
    fn new(max_entities: usize, d_model: usize, d_pol: usize) -> Self {
        Self {
            valid: false,
            keyed: false,
            net_ptr: 0,
            state_hash: 0,
            goal_hash: 0,
            n_entities: 0,
            h: vec![0.0; max_entities * d_model],
            entity_mask: vec![0.0; max_entities],
            kv_valid: false,
            pol_k: vec![0.0; max_entities * d_pol],
            pol_v: vec![0.0; max_entities * d_pol],
            pol_actor: vec![0.0; max_entities * d_pol],
            pol_target: vec![0.0; max_entities * d_pol],
        }
    }

    #[inline]
    pub(crate) fn ensure_entities(&mut self, n: usize, d_model: usize, d_pol: usize) {
        if self.h.len() < n * d_model {
            self.h.resize(n * d_model, 0.0);
        }
        if self.entity_mask.len() < n {
            self.entity_mask.resize(n, 0.0);
        }
        if self.pol_k.len() < n * d_pol {
            self.pol_k.resize(n * d_pol, 0.0);
            self.pol_v.resize(n * d_pol, 0.0);
            self.pol_actor.resize(n * d_pol, 0.0);
            self.pol_target.resize(n * d_pol, 0.0);
        }
    }
}

/// Reusable zero-allocation scratch buffers + ring-buffered `TrunkCache` for `CpuV4Net`.
#[derive(Debug, Clone)]
pub struct CpuV4Scratch {
    pub(crate) slots: Vec<TrunkCacheSlot>,
    pub(crate) active_slot: usize,
    pub(crate) next_evict: usize,
    d_model: usize,
    d_ff: usize,
    d_pol: usize,
    hl_bins: usize,
    aux_probs: usize,
    aux_scalars: usize,

    // Trunk scratch
    pub(crate) normed: Vec<f32>,
    pub(crate) qkv: Vec<f32>,
    pub(crate) attn_ctx: Vec<f32>,
    pub(crate) attn_out: Vec<f32>,
    pub(crate) scores: Vec<f32>,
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
        let max_a = max_actions.max(1);
        let d = cfg.d_model;
        let d_ff = cfg.d_ff;
        let d_pol = cfg.d_pol;
        let val_out_pad = cfg.val_out_dim().div_ceil(16) * 16;
        let film_dim = if cfg.goal_dim > 0 {
            cfg.film_out_dim()
        } else {
            0
        };

        let slots = (0..slots_n)
            .map(|_| TrunkCacheSlot::new(max_e, d, d_pol))
            .collect();

        Self {
            slots,
            active_slot: 0,
            next_evict: 0,
            d_model: d,
            d_ff,
            d_pol,
            hl_bins: cfg.hl_bins,
            aux_probs: cfg.aux_probs,
            aux_scalars: cfg.aux_scalars,
            normed: vec![0.0; max_e * d],
            qkv: vec![0.0; max_e * 3 * d],
            attn_ctx: vec![0.0; max_e * d],
            attn_out: vec![0.0; max_e * d],
            scores: vec![0.0; max_e],
            gate_up: vec![0.0; max_e * 2 * d_ff],
            swiglu: vec![0.0; max_e * d_ff],
            ffn_out: vec![0.0; max_e * d],
            film: vec![0.0; film_dim],
            smolgen_g1: vec![1.0; cfg.n_heads],
            smolgen_g2: vec![0.0; cfg.n_heads],
            val_h: vec![0.0; d],
            val_out_pad: vec![0.0; val_out_pad],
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
        for slot in &mut self.slots {
            slot.valid = false;
            slot.keyed = false;
            slot.kv_valid = false;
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

    #[inline]
    pub(crate) fn ensure_trunk_capacity(&mut self, n_entities: usize) {
        let d = self.d_model;
        let d_ff = self.d_ff;
        if self.normed.len() < n_entities * d {
            self.normed.resize(n_entities * d, 0.0);
            self.qkv.resize(n_entities * 3 * d, 0.0);
            self.attn_ctx.resize(n_entities * d, 0.0);
            self.attn_out.resize(n_entities * d, 0.0);
            self.scores.resize(n_entities, 0.0);
            self.gate_up.resize(n_entities * 2 * d_ff, 0.0);
            self.swiglu.resize(n_entities * d_ff, 0.0);
            self.ffn_out.resize(n_entities * d, 0.0);
        }
    }

    #[inline]
    pub(crate) fn ensure_action_capacity(&mut self, n_actions: usize) {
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
#[derive(Debug, Clone)]
pub struct CpuV4Net {
    config: V4Config,
    weights: Vec<f32>,
    baked_pair_lut: Vec<f32>,
    pub(crate) packed: PackedV4Weights,
    tier: SimdTier,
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
            weights,
            baked_pair_lut,
            packed,
            tier: simd::active_tier(),
        })
    }

    /// Builds `CpuV4Net` from canonical flat weights + pre-baked pair-bias LUT (e.g. loaded from `.cbin` v4).
    pub fn from_weights_and_lut(
        config: V4Config,
        weights: Vec<f32>,
        baked_pair_lut: Vec<f32>,
    ) -> Result<Self, String> {
        config.validate()?;
        let expected_params = config.param_count();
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
        let packed = PackedV4Weights::from_flat(&config, &weights);
        Ok(Self {
            config,
            weights,
            baked_pair_lut,
            packed,
            tier: simd::active_tier(),
        })
    }

    /// Updates weights and re-bakes the pair-bias LUT **in-place with 0 heap allocations**.
    pub fn update_weights_inplace(&mut self, weights: &[f32]) -> Result<(), String> {
        let layout = self.config.layout();
        if weights.len() != layout.total_params {
            return Err(format!(
                "v4 weight length {} != expected {}",
                weights.len(),
                layout.total_params
            ));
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
        self.packed.update_from_flat(&self.config, weights);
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
    #[inline]
    pub fn with_tier(mut self, tier: SimdTier) -> Self {
        self.tier = tier;
        self
    }

    #[inline]
    pub fn set_tier(&mut self, tier: SimdTier) {
        self.tier = tier;
    }

    #[inline]
    fn net_ptr(&self) -> usize {
        self as *const Self as usize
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
        let ptr = self.net_ptr();
        for (idx, slot) in scratch.slots.iter().enumerate() {
            if slot.valid
                && slot.keyed
                && slot.net_ptr == ptr
                && slot.state_hash == state_hash
                && slot.goal_hash == goal_hash
            {
                scratch.active_slot = idx;
                return true;
            }
        }
        let slot_idx = scratch.next_evict;
        scratch.next_evict = (slot_idx + 1) % scratch.slots.len();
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
        let d_ff = self.config.d_ff;
        let n_heads = self.config.n_heads;
        let head_dim = self.config.head_dim();
        let lut_entries = self.config.pair_lut_entries();
        let tier = self.tier;

        debug_assert!(n >= 1, "at least GlobalSummary token 0 is required");
        debug_assert_eq!(entities_flat.len(), n * self.config.entity_dim);
        debug_assert_eq!(pair_codes.len(), n * n);

        scratch.ensure_trunk_capacity(n);
        scratch.slots[slot_idx].ensure_entities(n, d, self.config.d_pol);

        let has_film = if let Some(ref film_lin) = self.packed.film_proj {
            debug_assert_eq!(goal.len(), self.config.goal_dim);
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

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let qkv_stride = 3 * d;
        let lut1_total = self.config.baked_pair_lut_single_len();

        // 2. N Pre-RMSNorm Transformer blocks (Goal-FiLM + 2D PairBias/Smolgen Self-Attn + SwiGLU FFN)
        for (l_idx, layer) in self.packed.layers.iter().enumerate() {
            let film_base = l_idx * 4 * d;

            // Optional Variable-N Smolgen: compute per-head gates (g1, g2) from pre-layer global token h_0.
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
                for i in 0..n {
                    simd::rms_norm_film_into(
                        tier,
                        &h_buf[i * d..(i + 1) * d],
                        n1_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        &mut scratch.normed[i * d..(i + 1) * d],
                    );
                }
            } else {
                for i in 0..n {
                    simd::rms_norm_into(
                        tier,
                        &h_buf[i * d..(i + 1) * d],
                        n1_g,
                        RMS_NORM_EPS,
                        &mut scratch.normed[i * d..(i + 1) * d],
                    );
                }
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
            let qkv = &scratch.qkv[..n * qkv_stride];
            let scores = &mut scratch.scores[..n];
            let attn_ctx = &mut scratch.attn_ctx[..n * d];

            for head in 0..n_heads {
                let h_off = head * head_dim;
                let lut_off = (l_idx * n_heads + head) * lut_entries;
                let lut_lh = &self.baked_pair_lut[lut_off..lut_off + lut_entries];
                let (lut2_lh, g1, g2) = if has_smolgen {
                    (
                        &self.baked_pair_lut[lut1_total + lut_off..lut1_total + lut_off + lut_entries],
                        scratch.smolgen_g1[head],
                        scratch.smolgen_g2[head],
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

            // Output projection + residual
            simd::gemm_packed64(
                tier,
                n,
                d,
                d,
                attn_ctx,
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
                for i in 0..n {
                    simd::rms_norm_film_into(
                        tier,
                        &h_buf[i * d..(i + 1) * d],
                        n2_g,
                        fg,
                        fb,
                        RMS_NORM_EPS,
                        &mut scratch.normed[i * d..(i + 1) * d],
                    );
                }
            } else {
                for i in 0..n {
                    simd::rms_norm_into(
                        tier,
                        &h_buf[i * d..(i + 1) * d],
                        n2_g,
                        RMS_NORM_EPS,
                        &mut scratch.normed[i * d..(i + 1) * d],
                    );
                }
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
            for i in 0..n {
                simd::swiglu_into(
                    tier,
                    &scratch.gate_up[i * 2 * d_ff..(i + 1) * 2 * d_ff],
                    &mut scratch.swiglu[i * d_ff..(i + 1) * d_ff],
                );
            }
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

        // 3. Final RMSNorm -> H
        let fn_g = self.packed.final_norm.as_slice();
        for i in 0..n {
            simd::rms_norm_into(
                tier,
                &h_buf[i * d..(i + 1) * d],
                fn_g,
                RMS_NORM_EPS,
                &mut scratch.normed[i * d..(i + 1) * d],
            );
        }
        h_buf.copy_from_slice(&scratch.normed[..n * d]);

        let slot = &mut scratch.slots[slot_idx];
        slot.entity_mask[..n].copy_from_slice(entity_mask);
        slot.n_entities = n;
        slot.valid = true;
        slot.keyed = keyed;
        slot.net_ptr = self.net_ptr();
        slot.state_hash = state_hash;
        slot.goal_hash = goal_hash;
        slot.kv_valid = false;
        scratch.active_slot = slot_idx;
    }

    /// Evaluates the Value + Multi-Task head from GlobalSummary token `H[0]` in the active slot.
    /// Raw HL-Gauss logits, aux prob logits, and aux scalars are also readable via `scratch`.
    pub fn forward_value(&self, scratch: &mut CpuV4Scratch) -> CpuV4Value {
        let d = self.config.d_model;
        let tier = self.tier;
        let slot = &scratch.slots[scratch.active_slot];
        debug_assert!(slot.valid, "forward_trunk must run before forward_value");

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

        let hl_bins = self.config.hl_bins;
        let value_unit = hl_gauss_expectation(&out_raw[..hl_bins]);

        let mut aux_probs = [0.0f32; MAX_V4_AUX_PROBS];
        for (i, dst) in aux_probs.iter_mut().take(self.config.aux_probs).enumerate() {
            *dst = sigmoid_f32(out_raw[hl_bins + i]);
        }
        let mut aux_scalars = [0.0f32; MAX_V4_AUX_SCALARS];
        let sc_off = hl_bins + self.config.aux_probs;
        for (i, dst) in aux_scalars
            .iter_mut()
            .take(self.config.aux_scalars)
            .enumerate()
        {
            *dst = out_raw[sc_off + i];
        }

        CpuV4Value {
            value_unit,
            aux_probs,
            aux_probs_len: self.config.aux_probs as u8,
            aux_scalars,
            aux_scalars_len: self.config.aux_scalars as u8,
        }
    }

    /// Lazily populates entity `K, V, Actor, Target` projections for the active trunk slot.
    fn ensure_policy_kv(&self, scratch: &mut CpuV4Scratch) {
        let slot = &mut scratch.slots[scratch.active_slot];
        debug_assert!(slot.valid, "forward_trunk must run before forward_policy_q");
        if slot.kv_valid {
            return;
        }
        let n = slot.n_entities;
        let d = self.config.d_model;
        let d_pol = self.config.d_pol;
        let tier = self.tier;
        let zero_b = self.packed.zero_bias.as_slice();
        let h = &slot.h[..n * d];

        simd::gemm_packed64(
            tier,
            n,
            d,
            d_pol,
            h,
            self.packed.pol_k_w.as_slice(),
            zero_b,
            &mut slot.pol_k[..n * d_pol],
        );
        simd::gemm_packed64(
            tier,
            n,
            d,
            d_pol,
            h,
            self.packed.pol_v_w.as_slice(),
            zero_b,
            &mut slot.pol_v[..n * d_pol],
        );
        simd::gemm_packed64(
            tier,
            n,
            d,
            d_pol,
            h,
            self.packed.actor_w.as_slice(),
            zero_b,
            &mut slot.pol_actor[..n * d_pol],
        );
        simd::gemm_packed64(
            tier,
            n,
            d,
            d_pol,
            h,
            self.packed.target_w.as_slice(),
            zero_b,
            &mut slot.pol_target[..n * d_pol],
        );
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
        debug_assert_eq!(target_indices.len(), n_act);
        debug_assert_eq!(actions_flat.len(), n_act * self.config.action_dim);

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
        let mask = &slot.entity_mask[..n_ent];
        let pol_k = &slot.pol_k[..n_ent * d_pol];
        let pol_v = &slot.pol_v[..n_ent * d_pol];
        let pol_actor = &slot.pol_actor[..n_ent * d_pol];
        let pol_target = &slot.pol_target[..n_ent * d_pol];
        let scores = &mut scratch.scores[..n_ent];

        // 2. Add W_actor(H[actor_idx]) + W_target(H[target_idx]) (-1 -> zero) + 4-head Cross-Attn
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
            simd::attend_shared_kv(
                tier,
                n_pol_heads,
                pol_head_dim,
                qa,
                pol_k,
                pol_v,
                mask,
                scores,
                &mut scratch.pol_ctx[a * d_pol..(a + 1) * d_pol],
            );
        }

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
        debug_assert!(out_policy.len() >= n_act && out_q.len() >= n_act);
        if n_act == 0 {
            return;
        }
        self.run_policy_q_hidden(actions_flat, actor_indices, target_indices, scratch);
        let d_pol = self.config.d_pol;
        let tier = self.tier;
        let w0 = &self.packed.pol_fc2_w0.as_slice()[..d_pol];
        let w1 = &self.packed.pol_fc2_w1.as_slice()[..d_pol];
        let [b0, b1] = self.packed.pol_fc2_b;
        for a in 0..n_act {
            let ha = &scratch.pol_h[a * d_pol..(a + 1) * d_pol];
            out_policy[a] = simd::dot_f32(tier, ha, w0) + b0;
            out_q[a] = simd::dot_f32(tier, ha, w1) + b1;
        }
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
        for a in 0..n_act {
            let ha = &scratch.pol_h[a * d_pol..(a + 1) * d_pol];
            scratch.policy_logits[a] = simd::dot_f32(tier, ha, w0) + b0;
            scratch.sibling_q[a] = simd::dot_f32(tier, ha, w1) + b1;
        }
        (&scratch.policy_logits[..n_act], &scratch.sibling_q[..n_act])
    }
}
