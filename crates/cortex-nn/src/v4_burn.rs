//! Feature-gated Burn 0.21 GPU/CPU training module for PPNN v4 Transformer + 2D PairBias
//! + Action-to-Entity Cross-Attention + Sibling Q-Head.
//!
//! Uses explicit FP32 `(Q @ K^T) * inv_sqrt_d + pair_bias + pad_mask -> softmax -> @ V`
//! (never `flash_attention`, which silently drops additive `attn_bias` in Burn 0.21).

use std::io;
use std::path::Path;

use burn::module::{Initializer, Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData};

use crate::v4_config::{
    PAIR_BUCKETS_TACTICAL, PairBiasSpec, RMS_NORM_EPS, V4Config, load_cbin_v4, save_cbin_v4,
};
use crate::v4_cpu::CpuV4Net;

/// Explicit FP32 Pre-RMSNorm (`x * rsqrt(mean(x^2) + eps) * gamma`) matching `CpuV4Net`.
#[derive(Module, Debug)]
pub struct V4RmsNorm<B: Backend> {
    pub gamma: Param<Tensor<B, 1>>,
    #[module(skip)]
    pub eps: f32,
}

impl<B: Backend> V4RmsNorm<B> {
    pub fn new(d_model: usize, device: &B::Device) -> Self {
        Self {
            gamma: Param::from_tensor(Tensor::ones([d_model], device)),
            eps: RMS_NORM_EPS,
        }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [_, _, d] = x.dims();
        let ms = (x.clone() * x.clone()).mean_dim(2);
        let inv_rms = (ms + self.eps).sqrt().recip();
        x * inv_rms * self.gamma.val().reshape([1, 1, d])
    }
}

/// One Pre-RMSNorm Transformer block: Goal-FiLM + 2D PairBias Self-Attention + Goal-FiLM + SwiGLU FFN.
#[derive(Module, Debug)]
pub struct V4TransformerBlock<B: Backend> {
    pub norm1: V4RmsNorm<B>,
    pub qkv: Linear<B>,
    pub o_proj: Linear<B>,
    pub norm2: V4RmsNorm<B>,
    pub gate_up: Linear<B>,
    pub down: Linear<B>,
}

impl<B: Backend> V4TransformerBlock<B> {
    pub fn new(d_model: usize, d_ff: usize, device: &B::Device) -> Self {
        Self {
            norm1: V4RmsNorm::new(d_model, device),
            qkv: LinearConfig::new(d_model, 3 * d_model)
                .with_bias(false)
                .init(device),
            o_proj: LinearConfig::new(d_model, d_model)
                .with_bias(false)
                .init(device),
            norm2: V4RmsNorm::new(d_model, device),
            gate_up: LinearConfig::new(d_model, 2 * d_ff)
                .with_bias(false)
                .init(device),
            down: LinearConfig::new(d_ff, d_model)
                .with_bias(false)
                .init(device),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        n_heads: usize,
        d_ff: usize,
        pair_bias: Tensor<B, 4>,
        pad_penalty: Tensor<B, 4>,
        film_layer: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 3> {
        let [b, n, d] = x.dims();
        let head_dim = d / n_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // 1. Pre-RMSNorm + optional Goal-FiLM -> Self-Attention with additive 2D pair_bias
        let mut h = self.norm1.forward(x.clone());
        if let Some(ref fl) = film_layer {
            let fg = fl.clone().slice([0..b, 0..d]).reshape([b, 1, d]);
            let fb = fl.clone().slice([0..b, d..2 * d]).reshape([b, 1, d]);
            h = (fg + 1.0) * h + fb;
        }

        let qkv = self.qkv.forward(h);
        let q = qkv
            .clone()
            .slice([0..b, 0..n, 0..d])
            .reshape([b, n, n_heads, head_dim])
            .swap_dims(1, 2);
        let k_t = qkv
            .clone()
            .slice([0..b, 0..n, d..2 * d])
            .reshape([b, n, n_heads, head_dim])
            .swap_dims(1, 2)
            .swap_dims(2, 3);
        let v = qkv
            .slice([0..b, 0..n, 2 * d..3 * d])
            .reshape([b, n, n_heads, head_dim])
            .swap_dims(1, 2);

        // Explicit FP32 attention (never flash_attention — Burn 0.21 drops attn_bias in flash).
        let scores = q.matmul(k_t) * scale + pair_bias + pad_penalty;
        let attn = softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, n, d]);
        let x = x + self.o_proj.forward(ctx);

        // 2. Pre-RMSNorm + optional Goal-FiLM -> SwiGLU FFN
        let mut h2 = self.norm2.forward(x.clone());
        if let Some(fl) = film_layer {
            let fg = fl.clone().slice([0..b, 2 * d..3 * d]).reshape([b, 1, d]);
            let fb = fl.slice([0..b, 3 * d..4 * d]).reshape([b, 1, d]);
            h2 = (fg + 1.0) * h2 + fb;
        }
        let gu = self.gate_up.forward(h2);
        let gate = gu.clone().slice([0..b, 0..n, 0..d_ff]);
        let up = gu.slice([0..b, 0..n, d_ff..2 * d_ff]);
        let ffn = self.down.forward(silu(gate) * up);
        x + ffn
    }
}

/// Value + Multi-Task Head outputs from GlobalSummary token 0.
#[derive(Debug, Clone)]
pub struct V4ValueOutput<B: Backend> {
    /// `[B, hl_bins]` HL-Gauss distributional value logits.
    pub hl_logits: Tensor<B, 2>,
    /// `[B, aux_probs]` raw auxiliary probability logits (pre-sigmoid).
    pub aux_prob_logits: Option<Tensor<B, 2>>,
    /// `[B, aux_scalars]` linear auxiliary scalar predictions.
    pub aux_scalars: Option<Tensor<B, 2>>,
}

/// Action-to-Entity Cross-Attention + Sibling Q-Head outputs.
#[derive(Debug, Clone)]
pub struct V4PolicyQOutput<B: Backend> {
    /// `[B, A]` action policy logits.
    pub policy_logits: Tensor<B, 2>,
    /// `[B, A]` sibling Q-priority predictions from parent trunk.
    pub sibling_q: Tensor<B, 2>,
}

/// Full forward output of `V4Model`.
#[derive(Debug, Clone)]
pub struct V4Output<B: Backend> {
    /// `[B, N, d_model]` final trunk entity representations.
    pub tokens: Tensor<B, 3>,
    pub value: V4ValueOutput<B>,
    pub policy_q: V4PolicyQOutput<B>,
}

/// PPNN v4 Transformer + 2D PairBias + Action Cross-Attention + Sibling Q-Head Burn module.
#[derive(Module, Debug)]
pub struct V4Model<B: Backend> {
    #[module(skip)]
    pub config: V4Config,

    pub enc_linear: Linear<B>,
    pub film_proj: Option<Linear<B>>,
    /// `[n_layers, n_heads, pair_buckets]` trainable additive factorized pair-bias weights.
    pub pair_table: Param<Tensor<B, 3>>,
    pub layers: Vec<V4TransformerBlock<B>>,
    pub final_norm: V4RmsNorm<B>,

    pub val_fc1: Linear<B>,
    pub val_fc2: Linear<B>,

    pub act_proj: Linear<B>,
    pub actor_proj: Linear<B>,
    pub target_proj: Linear<B>,
    pub pol_k: Linear<B>,
    pub pol_v: Linear<B>,
    pub pol_o: Linear<B>,
    pub pol_fc1: Linear<B>,
    pub pol_fc2: Linear<B>,
}

impl<B: Backend> V4Model<B> {
    pub fn new(config: V4Config, device: &B::Device) -> Self {
        config.validate().expect("valid V4Config");
        let d = config.d_model;
        let d_ff = config.d_ff;
        let d_pol = config.d_pol;

        // Zero-initialized FiLM linear so initial modulation is exact identity: (1 + 0)*x + 0.
        let film_proj = if config.goal_dim > 0 {
            let mut lin = LinearConfig::new(config.goal_dim, config.film_out_dim())
                .with_initializer(Initializer::Zeros)
                .init(device);
            if let Some(bias) = lin.bias.take() {
                lin.bias = Some(bias.map(|b| {
                    let req = b.is_require_grad();
                    Tensor::zeros(b.dims(), device).set_require_grad(req)
                }));
            }
            Some(lin)
        } else {
            None
        };

        let pair_table = Param::from_tensor(Tensor::zeros(
            [config.n_layers, config.n_heads, config.pair_buckets],
            device,
        ));

        let layers = (0..config.n_layers)
            .map(|_| V4TransformerBlock::new(d, d_ff, device))
            .collect();

        Self {
            config,
            enc_linear: LinearConfig::new(config.entity_dim, d)
                .with_bias(false)
                .init(device),
            film_proj,
            pair_table,
            layers,
            final_norm: V4RmsNorm::new(d, device),
            val_fc1: LinearConfig::new(d, d).init(device),
            val_fc2: LinearConfig::new(d, config.val_out_dim()).init(device),
            act_proj: LinearConfig::new(config.action_dim, d_pol).init(device),
            actor_proj: LinearConfig::new(d, d_pol).with_bias(false).init(device),
            target_proj: LinearConfig::new(d, d_pol).with_bias(false).init(device),
            pol_k: LinearConfig::new(d, d_pol).with_bias(false).init(device),
            pol_v: LinearConfig::new(d, d_pol).with_bias(false).init(device),
            pol_o: LinearConfig::new(d_pol, d_pol).init(device),
            pol_fc1: LinearConfig::new(d_pol, d_pol).init(device),
            pol_fc2: LinearConfig::new(d_pol, 2).init(device),
        }
    }

    /// Computes `[n_layers, B, n_heads, N, N]` additive 2D pair-bias tensor purely on-device
    /// from dense `pair_codes: [B, N, N]` (`0..2304` for the 32-bucket tactical spec, or
    /// `0..pair_buckets` otherwise). Uses an untracked 0/1 indicator GEMM instead of `select`
    /// so CubeCL backward dispatches a matmul rather than serial `select_assign`.
    fn gather_pair_bias(&self, pair_codes: Tensor<B, 3, Int>) -> Tensor<B, 5> {
        let [b, n, _] = pair_codes.dims();
        let l = self.config.n_layers;
        let h = self.config.n_heads;
        let pb = self.config.pair_buckets;
        let lh = l * h;
        let bnn = b * n * n;
        let device = pair_codes.device();

        let pt = self.pair_table.val().reshape([lh, pb]);
        let flat_codes = pair_codes.reshape([bnn]);

        let indicator = if pb == PAIR_BUCKETS_TACTICAL {
            // Unpack dense code 0..2304 on-device matching PairBiasSpec::unpack_pair_code:
            // dist[0..16], los[16..18], lof[18..20], faction[20..22], elev[22..31], special[31].
            let c = flat_codes.clamp(0, (PairBiasSpec::JOINT_COUNT - 1) as i32);
            let t1 = c.clone().div_scalar(2);
            let special = c - t1.clone().mul_scalar(2);
            let t2 = t1.clone().div_scalar(9);
            let elev = t1 - t2.clone().mul_scalar(9);
            let t3 = t2.clone().div_scalar(2);
            let faction = t2 - t3.clone().mul_scalar(2);
            let t4 = t3.clone().div_scalar(2);
            let lof = t3 - t4.clone().mul_scalar(2);
            let dist = t4.clone().div_scalar(2);
            let los = t4 - dist.clone().mul_scalar(2);

            let r16 = Tensor::<B, 1, Int>::arange(0..16, &device).reshape([1, 16]);
            let r2 = Tensor::<B, 1, Int>::arange(0..2, &device).reshape([1, 2]);
            let r9 = Tensor::<B, 1, Int>::arange(0..9, &device).reshape([1, 9]);

            let dist_oh = dist.reshape([bnn, 1]).equal(r16).float();
            let los_oh = los.reshape([bnn, 1]).equal(r2.clone()).float();
            let lof_oh = lof.reshape([bnn, 1]).equal(r2.clone()).float();
            let fac_oh = faction.reshape([bnn, 1]).equal(r2).float();
            let elev_oh = elev.reshape([bnn, 1]).equal(r9).float();
            let sp_col = special.reshape([bnn, 1]).float();

            Tensor::cat(vec![dist_oh, los_oh, lof_oh, fac_oh, elev_oh, sp_col], 1)
        } else {
            let c = flat_codes.clamp(0, (pb - 1) as i32);
            let r_pb = Tensor::<B, 1, Int>::arange(0..pb as i64, &device).reshape([1, pb]);
            c.reshape([bnn, 1]).equal(r_pb).float()
        };

        // [B*N*N, pb] @ [pb, pad_lh] -> [B*N*N, lh] -> [B, N, N, L, H] -> [L, B, H, N, N]
        // Right-pad L*H to a multiple of 16 (e.g. 18 -> 32) so Blackwell MMA/TMA tiles stay 16-aligned.
        let pt_t = pt.swap_dims(0, 1);
        let pad_lh = lh.div_ceil(16) * 16;
        let out_flat = if pad_lh > lh {
            let zeros = Tensor::<B, 2>::zeros([pb, pad_lh - lh], &device);
            let pt_padded = Tensor::cat(vec![pt_t, zeros], 1);
            indicator.matmul(pt_padded).slice([0..bnn, 0..lh])
        } else {
            indicator.matmul(pt_t)
        };
        out_flat
            .reshape([b, n, n, l, h])
            .permute([3, 0, 4, 1, 2])
    }

    pub fn forward_trunk(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 3> {
        let [b, n, _] = entities.dims();
        let d = self.config.d_model;
        let n_heads = self.config.n_heads;
        let d_ff = self.config.d_ff;

        let mut x = self.enc_linear.forward(entities);
        let pad_penalty = ((entity_mask.neg() + 1.0) * (-1e9f32)).reshape([b, 1, 1, n]);
        let all_pair_bias = self.gather_pair_bias(pair_codes);

        let all_film = match (&self.film_proj, goal) {
            (Some(fp), Some(g)) => Some(fp.forward(g)),
            _ => None,
        };

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let pb_l = all_pair_bias
                .clone()
                .slice([l_idx..(l_idx + 1), 0..b, 0..n_heads, 0..n, 0..n])
                .reshape([b, n_heads, n, n]);
            let film_l = all_film.as_ref().map(|f| {
                let start = l_idx * 4 * d;
                f.clone().slice([0..b, start..(start + 4 * d)])
            });
            x = layer.forward(x, n_heads, d_ff, pb_l, pad_penalty.clone(), film_l);
        }

        self.final_norm.forward(x)
    }

    /// Evaluates Value + Multi-Task head from GlobalSummary token `H[:, 0, :]`.
    pub fn forward_value(&self, tokens: &Tensor<B, 3>) -> V4ValueOutput<B> {
        let [b, _, d] = tokens.dims();
        let h0 = tokens.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
        let h = silu(self.val_fc1.forward(h0));
        let raw = self.val_fc2.forward(h);

        let hl_bins = self.config.hl_bins;
        let aux_p = self.config.aux_probs;
        let aux_s = self.config.aux_scalars;

        let hl_logits = raw.clone().slice([0..b, 0..hl_bins]);
        let aux_prob_logits = if aux_p > 0 {
            Some(raw.clone().slice([0..b, hl_bins..(hl_bins + aux_p)]))
        } else {
            None
        };
        let aux_scalars = if aux_s > 0 {
            Some(raw.slice([0..b, (hl_bins + aux_p)..(hl_bins + aux_p + aux_s)]))
        } else {
            None
        };

        V4ValueOutput {
            hl_logits,
            aux_prob_logits,
            aux_scalars,
        }
    }

    /// Evaluates Action-to-Entity Cross-Attention + Sibling Q-Head.
    /// `actor_idx` and `target_idx` are `[B, A]` integer tensors where `< 0` or `>= N` gathers zero.
    pub fn forward_policy_q(
        &self,
        tokens: &Tensor<B, 3>,
        entity_mask: &Tensor<B, 2>,
        actions: Tensor<B, 3>,
        actor_idx: Tensor<B, 2, Int>,
        target_idx: Tensor<B, 2, Int>,
    ) -> V4PolicyQOutput<B> {
        let [b, n, _] = tokens.dims();
        let [_, a, _] = actions.dims();
        let d_pol = self.config.d_pol;
        let n_pol_heads = self.config.n_pol_heads;
        let pol_head_dim = self.config.pol_head_dim();
        let device = tokens.device();

        // Untracked [B, A, N] 0/1 masks map both `< 0` and `>= N` to zero (matching CpuV4Net)
        // and replace CubeCL's slow `select_assign` backward with batched GEMM.
        let n_range = Tensor::<B, 1, Int>::arange(0..n as i64, &device).reshape([1, 1, n]);
        let actor_oh = actor_idx.reshape([b, a, 1]).equal(n_range.clone()).float();
        let target_oh = target_idx.reshape([b, a, 1]).equal(n_range).float();

        let g_actor = actor_oh.matmul(self.actor_proj.forward(tokens.clone()));
        let g_target = target_oh.matmul(self.target_proj.forward(tokens.clone()));

        let q_a = self.act_proj.forward(actions) + g_actor + g_target;

        // Entity K, V for cross-attention
        let k_t = self
            .pol_k
            .forward(tokens.clone())
            .reshape([b, n, n_pol_heads, pol_head_dim])
            .swap_dims(1, 2)
            .swap_dims(2, 3);
        let v = self
            .pol_v
            .forward(tokens.clone())
            .reshape([b, n, n_pol_heads, pol_head_dim])
            .swap_dims(1, 2);

        let q_h = q_a
            .clone()
            .reshape([b, a, n_pol_heads, pol_head_dim])
            .swap_dims(1, 2);
        let scale = 1.0f32 / (pol_head_dim as f32).sqrt();
        let pad_penalty = ((entity_mask.clone().neg() + 1.0) * (-1e9f32)).reshape([b, 1, 1, n]);

        let scores = q_h.matmul(k_t) * scale + pad_penalty;
        let attn = softmax(scores, 3);
        let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, a, d_pol]);

        let res = q_a + self.pol_o.forward(ctx);
        let h = silu(self.pol_fc1.forward(res));
        let out = self.pol_fc2.forward(h);

        let policy_logits = out.clone().slice([0..b, 0..a, 0..1]).reshape([b, a]);
        let sibling_q = out.slice([0..b, 0..a, 1..2]).reshape([b, a]);

        V4PolicyQOutput {
            policy_logits,
            sibling_q,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
        actions: Tensor<B, 3>,
        actor_idx: Tensor<B, 2, Int>,
        target_idx: Tensor<B, 2, Int>,
    ) -> V4Output<B> {
        let tokens = self.forward_trunk(entities, entity_mask.clone(), pair_codes, goal);
        let value = self.forward_value(&tokens);
        let policy_q = self.forward_policy_q(&tokens, &entity_mask, actions, actor_idx, target_idx);
        V4Output {
            tokens,
            value,
            policy_q,
        }
    }

    /// Extracts all weights in canonical `V4WeightLayout` order matching `CpuV4Net`.
    pub fn flatten_weights(&self) -> Vec<f32> {
        let expected = self.config.param_count();
        let mut out = Vec::with_capacity(expected);
        self.flatten_weights_into(&mut out);
        out
    }

    /// Appends canonical weights into a reusable buffer (clears `out` first).
    pub fn flatten_weights_into(&self, out: &mut Vec<f32>) {
        let expected = self.config.param_count();
        out.clear();
        if out.capacity() < expected {
            out.reserve(expected - out.len());
        }
        push_linear_weight(&self.enc_linear, out);
        if let Some(ref fp) = self.film_proj {
            push_linear(fp, out);
        }
        out.extend_from_slice(
            &self
                .pair_table
                .val()
                .into_data()
                .convert::<f32>()
                .to_vec::<f32>()
                .expect("f32"),
        );
        for layer in &self.layers {
            push_rmsnorm(&layer.norm1, out);
            push_linear_weight(&layer.qkv, out);
            push_linear_weight(&layer.o_proj, out);
            push_rmsnorm(&layer.norm2, out);
            push_linear_weight(&layer.gate_up, out);
            push_linear_weight(&layer.down, out);
        }
        push_rmsnorm(&self.final_norm, out);
        push_linear(&self.val_fc1, out);
        push_linear(&self.val_fc2, out);
        push_linear(&self.act_proj, out);
        push_linear_weight(&self.actor_proj, out);
        push_linear_weight(&self.target_proj, out);
        push_linear_weight(&self.pol_k, out);
        push_linear_weight(&self.pol_v, out);
        push_linear(&self.pol_o, out);
        push_linear(&self.pol_fc1, out);
        push_linear(&self.pol_fc2, out);
        assert_eq!(out.len(), expected, "v4 flattened parameter count mismatch");
    }

    pub fn load_weights_from_flat(&self, flat: &[f32], device: &B::Device) -> Result<Self, String> {
        let expected = self.config.param_count();
        if flat.len() != expected {
            return Err(format!("expected {expected} weights, got {}", flat.len()));
        }
        let mut cursor = 0usize;
        let loaded = Self {
            config: self.config,
            enc_linear: load_linear_nobias(&self.enc_linear, flat, &mut cursor, device),
            film_proj: self
                .film_proj
                .as_ref()
                .map(|fp| load_linear(fp, flat, &mut cursor, device)),
            pair_table: load_param(&self.pair_table, flat, &mut cursor, device),
            layers: self
                .layers
                .iter()
                .map(|l| V4TransformerBlock {
                    norm1: load_rmsnorm(&l.norm1, flat, &mut cursor, device),
                    qkv: load_linear_nobias(&l.qkv, flat, &mut cursor, device),
                    o_proj: load_linear_nobias(&l.o_proj, flat, &mut cursor, device),
                    norm2: load_rmsnorm(&l.norm2, flat, &mut cursor, device),
                    gate_up: load_linear_nobias(&l.gate_up, flat, &mut cursor, device),
                    down: load_linear_nobias(&l.down, flat, &mut cursor, device),
                })
                .collect(),
            final_norm: load_rmsnorm(&self.final_norm, flat, &mut cursor, device),
            val_fc1: load_linear(&self.val_fc1, flat, &mut cursor, device),
            val_fc2: load_linear(&self.val_fc2, flat, &mut cursor, device),
            act_proj: load_linear(&self.act_proj, flat, &mut cursor, device),
            actor_proj: load_linear_nobias(&self.actor_proj, flat, &mut cursor, device),
            target_proj: load_linear_nobias(&self.target_proj, flat, &mut cursor, device),
            pol_k: load_linear_nobias(&self.pol_k, flat, &mut cursor, device),
            pol_v: load_linear_nobias(&self.pol_v, flat, &mut cursor, device),
            pol_o: load_linear(&self.pol_o, flat, &mut cursor, device),
            pol_fc1: load_linear(&self.pol_fc1, flat, &mut cursor, device),
            pol_fc2: load_linear(&self.pol_fc2, flat, &mut cursor, device),
        };
        if cursor != expected {
            return Err(format!("v4 loader consumed {cursor} floats, expected {expected}"));
        }
        Ok(loaded)
    }

    /// Exports this Burn `V4Model` directly into a ready-to-run SIMD `CpuV4Net` (baking the 2D pair-bias LUT).
    pub fn to_cpu_v4(&self) -> CpuV4Net {
        CpuV4Net::from_weights(self.config, self.flatten_weights()).expect("valid v4 weights")
    }

    /// Transfers weights into an existing `CpuV4Net` reusing `scratch_flat` and `dst`'s aligned buffers.
    pub fn copy_weights_into_cpu_v4(&self, dst: &mut CpuV4Net, scratch_flat: &mut Vec<f32>) {
        self.flatten_weights_into(scratch_flat);
        dst.update_weights_inplace(scratch_flat)
            .expect("matching v4 config");
    }

    /// Exports `.cbin` v4 checkpoint with full `V4Config`, exact FP32 weights, and baked pair-bias LUT.
    pub fn save_cbin_v4(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let flat = self.flatten_weights();
        let layout = self.config.layout();
        let pt = &flat[layout.pair_table.off..layout.pair_table.off + layout.pair_table.len];
        let baked_lut = PairBiasSpec::bake_lut(
            pt,
            self.config.n_layers,
            self.config.n_heads,
            self.config.pair_buckets,
        );
        save_cbin_v4(path, &self.config, &flat, &baked_lut)
    }

    pub fn load_cbin_v4(
        &self,
        path: impl AsRef<Path>,
        device: &B::Device,
    ) -> Result<Self, String> {
        let (cfg, flat, _lut) =
            load_cbin_v4(path, Some(self.config.schema_hash)).map_err(|e| e.to_string())?;
        if cfg != self.config {
            return Err(format!(
                "v4 config mismatch: file={cfg:?}, model={:?}",
                self.config
            ));
        }
        self.load_weights_from_flat(&flat, device)
    }
}

// --- helpers ---

fn push_linear_weight<B: Backend>(lin: &Linear<B>, out: &mut Vec<f32>) {
    out.extend_from_slice(
        &lin.weight
            .val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32"),
    );
}

fn push_linear<B: Backend>(lin: &Linear<B>, out: &mut Vec<f32>) {
    push_linear_weight(lin, out);
    out.extend_from_slice(
        &lin.bias
            .as_ref()
            .expect("bias")
            .val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32"),
    );
}

fn push_rmsnorm<B: Backend>(rn: &V4RmsNorm<B>, out: &mut Vec<f32>) {
    out.extend_from_slice(
        &rn.gamma
            .val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32"),
    );
}

fn load_param<B: Backend, const D: usize>(
    param: &Param<Tensor<B, D>>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Param<Tensor<B, D>> {
    let old = param.val();
    let dims = old.dims();
    let req_grad = old.is_require_grad();
    let count: usize = dims.iter().product();
    let slice = &flat[*cursor..*cursor + count];
    *cursor += count;
    let tensor = Tensor::<B, D>::from_data(TensorData::new(slice.to_vec(), dims), device)
        .set_require_grad(req_grad);
    Param::initialized(param.id, tensor)
}

fn load_linear_nobias<B: Backend>(
    lin: &Linear<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Linear<B> {
    let mut out = lin.clone();
    out.weight = load_param(&lin.weight, flat, cursor, device);
    out
}

fn load_linear<B: Backend>(
    lin: &Linear<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Linear<B> {
    let mut out = lin.clone();
    out.weight = load_param(&lin.weight, flat, cursor, device);
    let b = lin.bias.as_ref().expect("bias");
    out.bias = Some(load_param(b, flat, cursor, device));
    out
}

fn load_rmsnorm<B: Backend>(
    rn: &V4RmsNorm<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> V4RmsNorm<B> {
    let mut out = rn.clone();
    out.gamma = load_param(&rn.gamma, flat, cursor, device);
    out
}
