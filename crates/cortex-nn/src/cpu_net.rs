//! Zero-allocation SIMD `CpuNet` mirroring `EntitySetSoftMoE` bit-for-bit across any `ModelConfig`.

use std::io;
use std::path::Path;

use cortex_env::{MAX_AUX_HEADS, SplitMix64};

use crate::config::{
    CbinDtype, LayerNormSlice, LinearSlice, ModelConfig, OutputSchema, WeightLayout, load_cbin,
    save_cbin, save_cbin_with_options,
};
use crate::math::{hl_gauss_expectation, sigmoid_f32};
use crate::simd::{self, AlignedBuf, SimdTier};

#[derive(Debug, Clone)]
struct PackedLinear {
    w: AlignedBuf,
    b: AlignedBuf,
}

#[derive(Debug, Clone)]
struct PackedLayerNorm {
    g: AlignedBuf,
    b: AlignedBuf,
}

#[derive(Debug, Clone)]
struct PackedWeights {
    enc_linear: PackedLinear,
    enc_norm: PackedLayerNorm,
    k_proj: PackedLinear,
    v_proj: PackedLinear,
    q1_proj: PackedLinear,
    o1_proj: PackedLinear,
    attn1_norm: PackedLayerNorm,
    q2_proj: PackedLinear,
    o2_proj: PackedLinear,
    attn2_norm: PackedLayerNorm,
    film_linear: Option<PackedLinear>,
    /// Pre-transposed `[num_experts, router_in_dim]` for SIMD dot products.
    router_wt: Vec<AlignedBuf>,
    router_b: Vec<f32>,
    experts_norm: Vec<PackedLayerNorm>,
    experts_fc1: Vec<PackedLinear>,
    experts_fc2: Vec<PackedLinear>,
    final_norm: PackedLayerNorm,
    val_fc1: PackedLinear,
    /// Padded `[d_model, val_out_pad]` and `[val_out_pad]` where `val_out_pad % 16 == 0`.
    val_fc2_w_pad: AlignedBuf,
    val_fc2_b_pad: AlignedBuf,
    val_out_pad: usize,
    /// Factored `prior_fc1`: `[action_dim, d_model]` + `[d_model + goal_dim, d_model]` + `[d_model]`.
    prior_act_w: AlignedBuf,
    prior_ctx_w: AlignedBuf,
    prior_fc1_b: AlignedBuf,
    prior_fc2_w: AlignedBuf,
    prior_fc2_b: f32,
}

impl PackedWeights {
    fn from_flat(cfg: &ModelConfig, flat: &[f32]) -> Self {
        let layout = WeightLayout::compute(*cfg);
        assert_eq!(flat.len(), layout.total_params);

        let pack_lin = |sl: LinearSlice| PackedLinear {
            w: AlignedBuf::from_slice_padded(&flat[sl.w_off..sl.w_off + sl.d_in * sl.d_out]),
            b: AlignedBuf::from_slice_padded(&flat[sl.b_off..sl.b_off + sl.d_out]),
        };
        let pack_ln = |sl: LayerNormSlice| PackedLayerNorm {
            g: AlignedBuf::from_slice_padded(&flat[sl.g_off..sl.g_off + sl.d]),
            b: AlignedBuf::from_slice_padded(&flat[sl.b_off..sl.b_off + sl.d]),
        };

        // Pre-transpose router [router_in_dim, num_experts] -> num_experts rows of [router_in_dim].
        let rsl = layout.router;
        let r_in = cfg.router_in_dim();
        let n_exp = cfg.num_experts;
        let rw = &flat[rsl.w_off..rsl.w_off + r_in * n_exp];
        let mut router_wt = Vec::with_capacity(n_exp);
        for o in 0..n_exp {
            let mut row = vec![0.0f32; r_in];
            for i in 0..r_in {
                row[i] = rw[i * n_exp + o];
            }
            router_wt.push(AlignedBuf::from_slice_padded(&row));
        }
        let router_b = flat[rsl.b_off..rsl.b_off + n_exp].to_vec();

        // Pad val_fc2 output dimension to a multiple of 16 for zero-tail SIMD GEMV.
        let vsl = layout.val_fc2;
        let val_out = cfg.value_out_dim();
        let val_out_pad = val_out.div_ceil(16) * 16;
        let vw = &flat[vsl.w_off..vsl.w_off + cfg.d_model * val_out];
        let mut val_fc2_w_pad = AlignedBuf::zeros(cfg.d_model * val_out_pad);
        let vdst = val_fc2_w_pad.as_mut_slice();
        for i in 0..cfg.d_model {
            vdst[i * val_out_pad..i * val_out_pad + val_out]
                .copy_from_slice(&vw[i * val_out..(i + 1) * val_out]);
        }
        let mut val_fc2_b_pad = AlignedBuf::zeros(val_out_pad);
        val_fc2_b_pad.as_mut_slice()[..val_out]
            .copy_from_slice(&flat[vsl.b_off..vsl.b_off + val_out]);

        // Split prior_fc1 [action_dim + d_model + goal_dim, d_model] into action & context weights.
        let psl = layout.prior_fc1;
        let pw = &flat[psl.w_off..psl.w_off + cfg.prior_in_dim() * cfg.d_model];
        let act_split = cfg.action_dim * cfg.d_model;
        let prior_act_w = AlignedBuf::from_slice_padded(&pw[..act_split]);
        let prior_ctx_w = AlignedBuf::from_slice_padded(&pw[act_split..]);
        let prior_fc1_b = AlignedBuf::from_slice_padded(&flat[psl.b_off..psl.b_off + cfg.d_model]);

        let p2sl = layout.prior_fc2;
        let prior_fc2_w = AlignedBuf::from_slice_padded(&flat[p2sl.w_off..p2sl.w_off + cfg.d_model]);
        let prior_fc2_b = flat[p2sl.b_off];

        Self {
            enc_linear: pack_lin(layout.enc_linear),
            enc_norm: pack_ln(layout.enc_norm),
            k_proj: pack_lin(layout.k_proj),
            v_proj: pack_lin(layout.v_proj),
            q1_proj: pack_lin(layout.q1_proj),
            o1_proj: pack_lin(layout.o1_proj),
            attn1_norm: pack_ln(layout.attn1_norm),
            q2_proj: pack_lin(layout.q2_proj),
            o2_proj: pack_lin(layout.o2_proj),
            attn2_norm: pack_ln(layout.attn2_norm),
            film_linear: layout.film_linear.map(pack_lin),
            router_wt,
            router_b,
            experts_norm: layout.experts_norm.into_iter().map(pack_ln).collect(),
            experts_fc1: layout.experts_fc1.into_iter().map(pack_lin).collect(),
            experts_fc2: layout.experts_fc2.into_iter().map(pack_lin).collect(),
            final_norm: pack_ln(layout.final_norm),
            val_fc1: pack_lin(layout.val_fc1),
            val_fc2_w_pad,
            val_fc2_b_pad,
            val_out_pad,
            prior_act_w,
            prior_ctx_w,
            prior_fc1_b,
            prior_fc2_w,
            prior_fc2_b,
        }
    }
}

/// Zero-allocation decoded value output from `CpuNet::eval_decoded_scratch`.
#[derive(Debug, Clone, Copy)]
pub struct CpuValueDecoded {
    /// Expected HL-Gauss scalar value in `[-1.0, 1.0]`.
    pub value_unit: f32,
    /// Sigmoid-decoded auxiliary head predictions in `[0.0, 1.0]`.
    pub aux: [f32; MAX_AUX_HEADS],
    pub aux_len: u8,
}

/// Reusable scratch buffers for zero-allocation `CpuNet` forward passes.
#[derive(Debug, Clone)]
pub struct CpuScratch {
    enc: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    scores: Vec<f32>,

    pub state_embed: Vec<f32>,
    pub router_gates: Vec<f32>,
    pool: Vec<f32>,
    q1_in: Vec<f32>,
    q: Vec<f32>,
    ctx: Vec<f32>,
    h1: Vec<f32>,
    h2: Vec<f32>,
    h_std: Vec<f32>,
    h_moe: Vec<f32>,
    h_tmp: Vec<f32>,
    film: Vec<f32>,
    router_in: Vec<f32>,
    mlp: Vec<f32>,
    val_h: Vec<f32>,
    pub val_out_pad: Vec<f32>,
    prior_ctx_in: Vec<f32>,
    prior_base: Vec<f32>,
    prior_base_valid: bool,

    // 1-entry trunk cache keyed by (net_ptr, state_hash, goal_hash).
    cache_net_ptr: usize,
    cache_state_hash: u64,
    cache_goal_hash: u64,
    cache_valid: bool,
}

impl CpuScratch {
    pub fn for_config(cfg: &ModelConfig, max_entities: usize) -> Self {
        let d = cfg.d_model;
        let mlp = cfg.mlp_dim();
        let val_out_pad = cfg.value_out_dim().div_ceil(16) * 16;
        let r_in = cfg.router_in_dim();
        Self {
            enc: Vec::with_capacity(max_entities * d),
            k: Vec::with_capacity(max_entities * d),
            v: Vec::with_capacity(max_entities * d),
            scores: Vec::with_capacity(max_entities),
            state_embed: vec![0.0; d],
            router_gates: vec![0.0; cfg.num_experts],
            pool: vec![0.0; d],
            q1_in: vec![0.0; 2 * d],
            q: vec![0.0; d],
            ctx: vec![0.0; d],
            h1: vec![0.0; d],
            h2: vec![0.0; d],
            h_std: vec![0.0; d],
            h_moe: vec![0.0; d],
            h_tmp: vec![0.0; d],
            film: vec![0.0; 2 * d],
            router_in: vec![0.0; r_in],
            mlp: vec![0.0; mlp],
            val_h: vec![0.0; d],
            val_out_pad: vec![0.0; val_out_pad],
            prior_ctx_in: vec![0.0; r_in],
            prior_base: vec![0.0; d],
            prior_base_valid: false,
            cache_net_ptr: 0,
            cache_state_hash: 0,
            cache_goal_hash: 0,
            cache_valid: false,
        }
    }

    /// Resizes internal fixed buffers if switched to a `CpuNet` with a different `ModelConfig`.
    pub fn ensure_config(&mut self, cfg: &ModelConfig) {
        let d = cfg.d_model;
        let val_out_pad = cfg.value_out_dim().div_ceil(16) * 16;
        let r_in = cfg.router_in_dim();
        if self.state_embed.len() == d
            && self.router_gates.len() == cfg.num_experts
            && self.val_out_pad.len() == val_out_pad
            && self.router_in.len() == r_in
        {
            return;
        }
        *self = Self::for_config(cfg, 64);
    }

    pub fn invalidate_cache(&mut self) {
        self.cache_valid = false;
        self.prior_base_valid = false;
    }

    pub fn matches_cache(&self, net_ptr: usize, state_hash: u64, goal_hash: u64) -> bool {
        self.cache_valid
            && self.cache_net_ptr == net_ptr
            && self.cache_state_hash == state_hash
            && self.cache_goal_hash == goal_hash
    }

    pub fn mark_cache(&mut self, net_ptr: usize, state_hash: u64, goal_hash: u64) {
        self.cache_net_ptr = net_ptr;
        self.cache_state_hash = state_hash;
        self.cache_goal_hash = goal_hash;
        self.cache_valid = true;
        self.prior_base_valid = false;
    }
}

/// Pure-Rust, zero-dependency SIMD CPU inference engine (`AVX-512F+FMA` / `AVX2+FMA` / scalar).
#[derive(Debug, Clone)]
pub struct CpuNet {
    config: ModelConfig,
    weights: Vec<f32>,
    packed: PackedWeights,
    tier: SimdTier,
}

impl CpuNet {
    pub fn from_weights(config: ModelConfig, weights: Vec<f32>) -> Result<Self, String> {
        config.validate()?;
        let expected = config.param_count();
        if weights.len() != expected {
            return Err(format!(
                "expected {expected} weights for config, got {}",
                weights.len()
            ));
        }
        let packed = PackedWeights::from_flat(&config, &weights);
        let tier = simd::active_tier();
        Ok(Self {
            config,
            weights,
            packed,
            tier,
        })
    }

    /// Deterministic Xavier-like initialization (no Burn dependency required).
    pub fn deterministic_init(config: ModelConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let layout = config.layout();
        let mut weights = vec![0.0f32; layout.total_params];
        let mut rng = SplitMix64::new(seed);

        let init_lin = |weights: &mut [f32], sl: LinearSlice, scale: f32, rng: &mut SplitMix64| {
            let bound = scale / (sl.d_in.max(1) as f32).sqrt();
            for v in &mut weights[sl.w_off..sl.w_off + sl.d_in * sl.d_out] {
                *v = (rng.next_f32() * 2.0 - 1.0) * bound;
            }
        };
        let init_ln = |weights: &mut [f32], sl: LayerNormSlice| {
            weights[sl.g_off..sl.g_off + sl.d].fill(1.0);
            weights[sl.b_off..sl.b_off + sl.d].fill(0.0);
        };

        init_lin(&mut weights, layout.enc_linear, 1.0, &mut rng);
        init_ln(&mut weights, layout.enc_norm);
        init_lin(&mut weights, layout.k_proj, 1.0, &mut rng);
        init_lin(&mut weights, layout.v_proj, 1.0, &mut rng);
        init_lin(&mut weights, layout.q1_proj, 1.0, &mut rng);
        init_lin(&mut weights, layout.o1_proj, 1.0, &mut rng);
        init_ln(&mut weights, layout.attn1_norm);
        init_lin(&mut weights, layout.q2_proj, 1.0, &mut rng);
        init_lin(&mut weights, layout.o2_proj, 1.0, &mut rng);
        init_ln(&mut weights, layout.attn2_norm);
        if let Some(film) = layout.film_linear {
            init_lin(&mut weights, film, 0.25, &mut rng);
        }
        // Small router weights with zero bias -> initial MoE gates start near uniform.
        init_lin(&mut weights, layout.router, 0.05, &mut rng);
        for i in 0..config.num_experts {
            init_ln(&mut weights, layout.experts_norm[i]);
            init_lin(&mut weights, layout.experts_fc1[i], 1.0, &mut rng);
            init_lin(&mut weights, layout.experts_fc2[i], 0.5, &mut rng);
        }
        init_ln(&mut weights, layout.final_norm);
        init_lin(&mut weights, layout.val_fc1, 1.0, &mut rng);
        init_lin(&mut weights, layout.val_fc2, 0.5, &mut rng);
        init_lin(&mut weights, layout.prior_fc1, 1.0, &mut rng);
        init_lin(&mut weights, layout.prior_fc2, 0.5, &mut rng);

        Self::from_weights(config, weights)
    }

    /// Overrides the SIMD tier (primarily for cross-tier numerical parity testing).
    pub fn with_tier(mut self, tier: SimdTier) -> Self {
        self.tier = tier;
        self
    }

    #[inline]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    #[inline]
    pub fn tier(&self) -> SimdTier {
        self.tier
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
    pub fn weights_ptr(&self) -> usize {
        self.weights.as_ptr() as usize
    }

    pub fn save_cbin(&self, path: impl AsRef<Path>) -> io::Result<()> {
        save_cbin(path, &self.config, &self.weights)
    }

    pub fn save_cbin_with_options(
        &self,
        path: impl AsRef<Path>,
        dtype: CbinDtype,
        output_schema: OutputSchema,
    ) -> io::Result<()> {
        save_cbin_with_options(path, &self.config, &self.weights, dtype, output_schema)
    }

    pub fn load_cbin(path: impl AsRef<Path>, expected_schema_hash: Option<u64>) -> io::Result<Self> {
        let (cfg, weights) = load_cbin(path, expected_schema_hash)?;
        Self::from_weights(cfg, weights).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Runs the full trunk (`EntityEncoder -> Shared K/V -> 2x CrossAttention -> FiLM -> Soft-MoE -> LayerNorm`)
    /// into `scratch.state_embed` and `scratch.router_gates` with zero heap allocations after warmup.
    pub fn forward_trunk_scratch(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        goal: &[f32],
        scratch: &mut CpuScratch,
    ) {
        let cfg = &self.config;
        let d = cfg.d_model;
        let n = entity_mask.len();
        assert!(n > 0, "entities must be non-empty");
        assert_eq!(entities_flat.len(), n * cfg.entity_dim);
        assert_eq!(goal.len(), cfg.goal_dim);

        scratch.ensure_config(cfg);
        scratch.enc.resize(n * d, 0.0);
        scratch.k.resize(n * d, 0.0);
        scratch.v.resize(n * d, 0.0);
        scratch.scores.resize(n, 0.0);

        let tier = self.tier;
        let p = &self.packed;

        // 1. EntityEncoder: tiled GEMM [N, entity_dim] -> [N, d_model] + fused LayerNorm + GELU + masked pool.
        simd::gemm_tiled_pad16(
            tier,
            n,
            cfg.entity_dim,
            d,
            entities_flat,
            p.enc_linear.w.as_slice(),
            p.enc_linear.b.as_slice(),
            &mut scratch.enc,
        );

        scratch.pool.fill(0.0);
        let mut mask_sum = 0.0f32;
        let enc_g = p.enc_norm.g.as_slice();
        let enc_b = p.enc_norm.b.as_slice();
        for i in 0..n {
            let enc_i = &mut scratch.enc[i * d..(i + 1) * d];
            let m = entity_mask[i];
            mask_sum += m;
            simd::layer_norm_gelu_pool_inplace(tier, enc_i, enc_g, enc_b, m, &mut scratch.pool);
        }
        let inv_mask = 1.0 / mask_sum.max(1.0);
        for po in &mut scratch.pool {
            *po *= inv_mask;
        }

        // 2. Shared Entity K/V (computed once per state, O(N)).
        simd::gemm_tiled_pad16(
            tier,
            n,
            d,
            d,
            &scratch.enc,
            p.k_proj.w.as_slice(),
            p.k_proj.b.as_slice(),
            &mut scratch.k,
        );
        simd::gemm_tiled_pad16(
            tier,
            n,
            d,
            d,
            &scratch.enc,
            p.v_proj.w.as_slice(),
            p.v_proj.b.as_slice(),
            &mut scratch.v,
        );

        // 3. CrossAttention Layer 1 (query from [e0 (GlobalSummary), masked_pool]).
        scratch.q1_in[..d].copy_from_slice(&scratch.enc[..d]);
        scratch.q1_in[d..2 * d].copy_from_slice(&scratch.pool);
        simd::gemv_pad16(
            tier,
            &scratch.q1_in,
            p.q1_proj.w.as_slice(),
            p.q1_proj.b.as_slice(),
            &mut scratch.q,
        );
        simd::attend_shared_kv(
            tier,
            cfg.num_heads,
            cfg.head_dim(),
            &scratch.q,
            &scratch.k,
            &scratch.v,
            entity_mask,
            &mut scratch.scores,
            &mut scratch.ctx,
        );
        simd::gemv_pad16(
            tier,
            &scratch.ctx,
            p.o1_proj.w.as_slice(),
            p.o1_proj.b.as_slice(),
            &mut scratch.h1,
        );
        for j in 0..d {
            scratch.h1[j] += scratch.enc[j] + scratch.pool[j];
        }
        simd::layer_norm_inplace(
            tier,
            &mut scratch.h1,
            p.attn1_norm.g.as_slice(),
            p.attn1_norm.b.as_slice(),
        );

        // 4. CrossAttention Layer 2 (reuses shared K/V).
        simd::gemv_pad16(
            tier,
            &scratch.h1,
            p.q2_proj.w.as_slice(),
            p.q2_proj.b.as_slice(),
            &mut scratch.q,
        );
        simd::attend_shared_kv(
            tier,
            cfg.num_heads,
            cfg.head_dim(),
            &scratch.q,
            &scratch.k,
            &scratch.v,
            entity_mask,
            &mut scratch.scores,
            &mut scratch.ctx,
        );
        simd::gemv_pad16(
            tier,
            &scratch.ctx,
            p.o2_proj.w.as_slice(),
            p.o2_proj.b.as_slice(),
            &mut scratch.h2,
        );
        for j in 0..d {
            scratch.h2[j] += scratch.h1[j];
        }
        simd::layer_norm_inplace(
            tier,
            &mut scratch.h2,
            p.attn2_norm.g.as_slice(),
            p.attn2_norm.b.as_slice(),
        );

        // 5. Optional FiLM(goal).
        if let Some(ref film) = p.film_linear {
            simd::gemv_pad16(
                tier,
                goal,
                film.w.as_slice(),
                film.b.as_slice(),
                &mut scratch.film,
            );
            simd::film_apply(tier, &mut scratch.h2, &scratch.film);
        }

        // 6. Soft-MoE: router(h2, goal) + weighted SimBaResBlock experts.
        scratch.router_in[..d].copy_from_slice(&scratch.h2);
        if cfg.goal_dim > 0 {
            scratch.router_in[d..d + cfg.goal_dim].copy_from_slice(goal);
        }
        let r_in_len = cfg.router_in_dim();
        let mut max_g = f32::NEG_INFINITY;
        for e in 0..cfg.num_experts {
            let g = p.router_b[e]
                + simd::dot_f32(tier, &scratch.router_in, &p.router_wt[e].as_slice()[..r_in_len]);
            scratch.router_gates[e] = g;
            if g > max_g {
                max_g = g;
            }
        }
        let mut sum_g = 0.0f32;
        for g in &mut scratch.router_gates {
            *g = (*g - max_g).exp();
            sum_g += *g;
        }
        let inv_g = 1.0 / sum_g.max(1e-20);
        for g in &mut scratch.router_gates {
            *g *= inv_g;
        }

        // Standardize h2 ONCE (shared across all experts) and fold sum_e gate_e * h2 = h2.
        simd::standardize(tier, &scratch.h2, &mut scratch.h_std);
        scratch.h_moe.copy_from_slice(&scratch.h2);
        for e in 0..cfg.num_experts {
            simd::affine(
                tier,
                &scratch.h_std,
                p.experts_norm[e].g.as_slice(),
                p.experts_norm[e].b.as_slice(),
                &mut scratch.h_tmp,
            );
            simd::gemv_pad16(
                tier,
                &scratch.h_tmp,
                p.experts_fc1[e].w.as_slice(),
                p.experts_fc1[e].b.as_slice(),
                &mut scratch.mlp,
            );
            simd::gelu_inplace(tier, &mut scratch.mlp);
            simd::gemv_add_scaled_pad16(
                tier,
                &scratch.mlp,
                p.experts_fc2[e].w.as_slice(),
                p.experts_fc2[e].b.as_slice(),
                scratch.router_gates[e],
                &mut scratch.h_moe,
            );
        }

        // Final LayerNorm -> state_embed.
        scratch.state_embed.copy_from_slice(&scratch.h_moe);
        simd::layer_norm_inplace(
            tier,
            &mut scratch.state_embed,
            p.final_norm.g.as_slice(),
            p.final_norm.b.as_slice(),
        );
        scratch.prior_base_valid = false;
    }

    /// Evaluates the value head from `scratch.state_embed`, writing raw logits into `scratch.val_out_pad`
    /// and returning zero-alloc decoded HL-Gauss expectation + sigmoid aux outputs.
    pub fn forward_value_scratch(&self, scratch: &mut CpuScratch) -> CpuValueDecoded {
        let cfg = &self.config;
        let tier = self.tier;
        let p = &self.packed;

        simd::gemv_pad16(
            tier,
            &scratch.state_embed,
            p.val_fc1.w.as_slice(),
            p.val_fc1.b.as_slice(),
            &mut scratch.val_h,
        );
        simd::gelu_inplace(tier, &mut scratch.val_h);
        simd::gemv_pad16(
            tier,
            &scratch.val_h,
            p.val_fc2_w_pad.as_slice(),
            p.val_fc2_b_pad.as_slice(),
            &mut scratch.val_out_pad[..p.val_out_pad],
        );

        let value_unit = hl_gauss_expectation(&scratch.val_out_pad[..cfg.value_bins]);
        let mut aux = [0.0f32; MAX_AUX_HEADS];
        for (i, slot) in aux.iter_mut().enumerate().take(cfg.num_aux_heads) {
            *slot = sigmoid_f32(scratch.val_out_pad[cfg.value_bins + i]);
        }
        CpuValueDecoded {
            value_unit,
            aux,
            aux_len: cfg.num_aux_heads as u8,
        }
    }

    /// Precomputes `prior_base = bias + [state_embed, goal] @ W_ctx` once per state,
    /// then scores `n_actions` candidates directly into caller-provided `out[..n_actions]`
    /// with **0 heap allocations**.
    pub fn forward_priors_into(
        &self,
        n_actions: usize,
        actions_flat: &[f32],
        goal: &[f32],
        scratch: &mut CpuScratch,
        out: &mut [f32],
    ) {
        if n_actions == 0 {
            return;
        }
        let cfg = &self.config;
        assert_eq!(actions_flat.len(), n_actions * cfg.action_dim);
        assert_eq!(goal.len(), cfg.goal_dim);
        assert!(out.len() >= n_actions);

        if !scratch.prior_base_valid {
            let d = cfg.d_model;
            scratch.prior_ctx_in[..d].copy_from_slice(&scratch.state_embed);
            if cfg.goal_dim > 0 {
                scratch.prior_ctx_in[d..d + cfg.goal_dim].copy_from_slice(goal);
            }
            simd::gemv_pad16(
                self.tier,
                &scratch.prior_ctx_in,
                self.packed.prior_ctx_w.as_slice(),
                self.packed.prior_fc1_b.as_slice(),
                &mut scratch.prior_base,
            );
            scratch.prior_base_valid = true;
        }

        simd::score_priors_batch(
            self.tier,
            n_actions,
            cfg.action_dim,
            cfg.d_model,
            actions_flat,
            self.packed.prior_act_w.as_slice(),
            &scratch.prior_base,
            self.packed.prior_fc2_w.as_slice(),
            self.packed.prior_fc2_b,
            &mut out[..n_actions],
        );
    }

    /// Precomputes `prior_base = bias + [state_embed, goal] @ W_ctx` once per state,
    /// then scores `n_actions` candidates in a fused SIMD batch.
    pub fn forward_priors_scratch(
        &self,
        n_actions: usize,
        actions_flat: &[f32],
        goal: &[f32],
        scratch: &mut CpuScratch,
        out: &mut Vec<f32>,
    ) {
        out.clear();
        if n_actions == 0 {
            return;
        }
        out.resize(n_actions, 0.0);
        self.forward_priors_into(n_actions, actions_flat, goal, scratch, out);
    }

    /// Convenience one-shot state evaluation on flat `[num_entities * entity_dim]` + `[goal_dim]`.
    pub fn eval_state_raw(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        goal: &[f32],
        scratch: &mut CpuScratch,
    ) -> CpuValueDecoded {
        self.forward_trunk_scratch(entities_flat, entity_mask, goal, scratch);
        self.forward_value_scratch(scratch)
    }

    /// Convenience one-shot batched prior scoring (computes trunk + factored priors).
    #[allow(clippy::too_many_arguments)]
    pub fn prior_actions_raw(
        &self,
        entities_flat: &[f32],
        entity_mask: &[f32],
        goal: &[f32],
        n_actions: usize,
        actions_flat: &[f32],
        scratch: &mut CpuScratch,
        out: &mut Vec<f32>,
    ) {
        self.forward_trunk_scratch(entities_flat, entity_mask, goal, scratch);
        self.forward_priors_scratch(n_actions, actions_flat, goal, scratch, out);
    }
}
