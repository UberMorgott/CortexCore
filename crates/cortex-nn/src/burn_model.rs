//! Feature-gated Burn 0.21 GPU/CPU training module (`EntitySetSoftMoE`, `GpuEma`,
//! factored `forward_prior`, HL-Gauss + multi-task losses, and Depth-0 pairwise ranking `L_rank`).

use std::io;
use std::path::Path;

use burn_core as burn;
use burn_core::module::{Initializer, Module, Param};
use burn_core::tensor::activation::{gelu, log_softmax, softmax};
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Tensor, TensorData};
use burn_nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};

use crate::config::{LAYER_NORM_EPS, ModelConfig, load_cbin, save_cbin};
use crate::cpu_net::CpuNet;
use crate::math::hl_gauss_bin_centers;
use crate::v4_burn::{
    cubek_safe_matmul_2d, cubek_safe_matmul_3d, linear_forward_2d, linear_forward_3d,
};

#[derive(Module, Debug)]
pub struct SimBaResBlock<B: Backend> {
    pub norm: LayerNorm<B>,
    pub fc1: Linear<B>,
    pub fc2: Linear<B>,
}

impl<B: Backend> SimBaResBlock<B> {
    pub fn new(d_model: usize, mlp_dim: usize, device: &B::Device) -> Self {
        Self {
            norm: LayerNormConfig::new(d_model)
                .with_epsilon(LAYER_NORM_EPS as f64)
                .init(device),
            fc1: LinearConfig::new(d_model, mlp_dim).init(device),
            fc2: LinearConfig::new(mlp_dim, d_model).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let h = self.norm.forward(x.clone());
        let h = gelu(linear_forward_2d(&self.fc1, h, false, false));
        let h = linear_forward_2d(&self.fc2, h, false, false);
        x + h
    }
}

#[derive(Debug, Clone)]
pub struct ValueOutput<B: Backend> {
    /// `[B, value_bins]` HL-Gauss distributional value logits.
    pub value_logits: Tensor<B, 2>,
    /// `[B, num_aux_heads]` raw logits for sigmoid-bounded `[0, 1]` auxiliary heads (when `num_aux_heads > 0`).
    pub aux_logits: Option<Tensor<B, 2>>,
}

#[derive(Debug, Clone)]
pub struct NetOutput<B: Backend> {
    pub state_embed: Tensor<B, 2>,
    /// `[B, num_experts]` Soft-MoE router gate probabilities.
    pub router_gates: Tensor<B, 2>,
    pub value: ValueOutput<B>,
    /// `[B, A]` action prior logits.
    pub prior_logits: Tensor<B, 2>,
}

#[derive(Module, Debug)]
pub struct EntitySetSoftMoE<B: Backend> {
    #[module(skip)]
    pub config: ModelConfig,

    pub enc_linear: Linear<B>,
    pub enc_norm: LayerNorm<B>,

    pub k_proj: Linear<B>,
    pub v_proj: Linear<B>,

    pub q1_proj: Linear<B>,
    pub o1_proj: Linear<B>,
    pub attn1_norm: LayerNorm<B>,

    pub q2_proj: Linear<B>,
    pub o2_proj: Linear<B>,
    pub attn2_norm: LayerNorm<B>,

    pub film_linear: Option<Linear<B>>,

    pub router: Linear<B>,
    pub experts: Vec<SimBaResBlock<B>>,
    pub final_norm: LayerNorm<B>,

    pub val_fc1: Linear<B>,
    pub val_fc2: Linear<B>,

    pub prior_fc1: Linear<B>,
    pub prior_fc2: Linear<B>,
}

impl<B: Backend> EntitySetSoftMoE<B> {
    pub fn new(config: ModelConfig, device: &B::Device) -> Self {
        config.validate().expect("valid ModelConfig");
        let d = config.d_model;
        let mlp = config.mlp_dim();

        let mut router = LinearConfig::new(config.router_in_dim(), config.num_experts)
            .with_initializer(Initializer::Normal {
                mean: 0.0,
                std: 0.01,
            })
            .init(device);
        // Zero router bias so initial MoE gates start near uniform.
        if let Some(bias) = router.bias.take() {
            router.bias = Some(bias.map(|b| {
                let req = b.is_require_grad();
                Tensor::zeros(b.dims(), device).set_require_grad(req)
            }));
        }

        let experts = (0..config.num_experts)
            .map(|_| SimBaResBlock::new(d, mlp, device))
            .collect();

        let film_linear = if config.goal_dim > 0 {
            Some(LinearConfig::new(config.goal_dim, 2 * d).init(device))
        } else {
            None
        };

        Self {
            config,
            enc_linear: LinearConfig::new(config.entity_dim, d).init(device),
            enc_norm: LayerNormConfig::new(d)
                .with_epsilon(LAYER_NORM_EPS as f64)
                .init(device),
            k_proj: LinearConfig::new(d, d).init(device),
            v_proj: LinearConfig::new(d, d).init(device),
            q1_proj: LinearConfig::new(2 * d, d).init(device),
            o1_proj: LinearConfig::new(d, d).init(device),
            attn1_norm: LayerNormConfig::new(d)
                .with_epsilon(LAYER_NORM_EPS as f64)
                .init(device),
            q2_proj: LinearConfig::new(d, d).init(device),
            o2_proj: LinearConfig::new(d, d).init(device),
            attn2_norm: LayerNormConfig::new(d)
                .with_epsilon(LAYER_NORM_EPS as f64)
                .init(device),
            film_linear,
            router,
            experts,
            final_norm: LayerNormConfig::new(d)
                .with_epsilon(LAYER_NORM_EPS as f64)
                .init(device),
            val_fc1: LinearConfig::new(d, d).init(device),
            val_fc2: LinearConfig::new(d, config.value_out_dim()).init(device),
            prior_fc1: LinearConfig::new(config.prior_in_dim(), d).init(device),
            prior_fc2: LinearConfig::new(d, 1).init(device),
        }
    }

    pub fn forward_trunk(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        goal: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let [b, n, _] = entities.dims();
        let d = self.config.d_model;
        let n_heads = self.config.num_heads;
        let head_dim = self.config.head_dim();
        let bh = b * n_heads;

        // 1. EntityEncoder
        let e = gelu(
            self.enc_norm
                .forward(linear_forward_3d(&self.enc_linear, entities, false, false)),
        );

        // Masked mean pool + entity 0 (GlobalSummary token).
        let mask_3d = entity_mask.clone().reshape([b, n, 1]);
        let mask_sum = mask_3d.clone().sum_dim(1).reshape([b, 1]).clamp_min(1.0);
        let pool = (e.clone() * mask_3d).sum_dim(1).reshape([b, d]) / mask_sum;
        let e0 = e.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);

        // 2. Shared Entity K/V (O(N)), flattened to [B*H, ...] for cubek-safe 3D matmuls.
        let k_t = linear_forward_3d(&self.k_proj, e.clone(), false, false)
            .reshape([b, n, n_heads, head_dim])
            .swap_dims(1, 2)
            .reshape([bh, n, head_dim])
            .swap_dims(1, 2);
        let v = linear_forward_3d(&self.v_proj, e, false, false)
            .reshape([b, n, n_heads, head_dim])
            .swap_dims(1, 2)
            .reshape([bh, n, head_dim]);

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let pad_penalty = ((entity_mask.neg() + 1.0) * (-1e9f32)).reshape([b, 1, 1, n]);

        // 3. CrossAttention Layer 1
        let q1 = linear_forward_2d(
            &self.q1_proj,
            Tensor::cat(vec![e0.clone(), pool.clone()], 1),
            false,
            false,
        )
        .reshape([bh, 1, head_dim]);
        let attn1 = softmax(
            cubek_safe_matmul_3d(q1, k_t.clone()).reshape([b, n_heads, 1, n]) * scale
                + pad_penalty.clone(),
            3,
        )
        .reshape([bh, 1, n]);
        let ctx1 = cubek_safe_matmul_3d(attn1, v.clone()).reshape([b, d]);
        let h1 = self
            .attn1_norm
            .forward(linear_forward_2d(&self.o1_proj, ctx1, false, false) + e0 + pool);

        // 4. CrossAttention Layer 2 (reuses shared K/V)
        let q2 =
            linear_forward_2d(&self.q2_proj, h1.clone(), false, false).reshape([bh, 1, head_dim]);
        let attn2 = softmax(
            cubek_safe_matmul_3d(q2, k_t).reshape([b, n_heads, 1, n]) * scale + pad_penalty,
            3,
        )
        .reshape([bh, 1, n]);
        let ctx2 = cubek_safe_matmul_3d(attn2, v).reshape([b, d]);
        let h2 = self
            .attn2_norm
            .forward(linear_forward_2d(&self.o2_proj, ctx2, false, false) + h1);

        // 5. Optional FiLM(goal)
        let h = match (&self.film_linear, goal.as_ref()) {
            (Some(film_lin), Some(g)) => {
                assert_eq!(
                    g.dims(),
                    [b, self.config.goal_dim],
                    "EntitySetSoftMoE::forward_trunk: goal dims {:?} != expected [{b}, {}]",
                    g.dims(),
                    self.config.goal_dim
                );
                let film = linear_forward_2d(film_lin, g.clone(), false, false);
                let gamma = film.clone().slice([0..b, 0..d]);
                let beta = film.slice([0..b, d..(2 * d)]);
                (gamma + 1.0) * h2 + beta
            }
            _ => h2,
        };

        // 6. Soft-MoE
        let router_in = match goal {
            Some(g) if self.config.goal_dim > 0 => Tensor::cat(vec![h.clone(), g], 1),
            _ => h.clone(),
        };
        let router_gates = softmax(linear_forward_2d(&self.router, router_in, false, false), 1);
        let mut h_moe =
            self.experts[0].forward(h.clone()) * router_gates.clone().slice([0..b, 0..1]);
        for (e_idx, expert) in self.experts.iter().enumerate().skip(1) {
            let g_e = router_gates.clone().slice([0..b, e_idx..(e_idx + 1)]);
            h_moe = h_moe + expert.forward(h.clone()) * g_e;
        }
        let state_embed = self.final_norm.forward(h_moe);
        (state_embed, router_gates)
    }

    pub fn forward_value(&self, state_embed: Tensor<B, 2>) -> ValueOutput<B> {
        let [b, _] = state_embed.dims();
        let h = gelu(linear_forward_2d(&self.val_fc1, state_embed, false, false));
        let raw = linear_forward_2d(&self.val_fc2, h, false, false);
        let vb = self.config.value_bins;
        let value_logits = raw.clone().slice([0..b, 0..vb]);
        let aux_logits = if self.config.num_aux_heads > 0 {
            Some(raw.slice([0..b, vb..(vb + self.config.num_aux_heads)]))
        } else {
            None
        };
        ValueOutput {
            value_logits,
            aux_logits,
        }
    }

    /// Factored action prior head: computes `base = [state_embed, goal] @ W_ctx + bias` once per state
    /// instead of repeating `[state_embed, goal]` `A` times (~3x fewer GEMM FLOPs).
    pub fn forward_prior(
        &self,
        state_embed: Tensor<B, 2>,
        actions: Tensor<B, 3>,
        goal: Option<Tensor<B, 2>>,
    ) -> Tensor<B, 2> {
        let [b, a, _] = actions.dims();
        let act_d = self.config.action_dim;
        let d = self.config.d_model;
        let prior_in = self.config.prior_in_dim();

        let w = self.prior_fc1.weight.val();
        let w_act = w.clone().slice([0..act_d, 0..d]);
        let w_ctx = w.slice([act_d..prior_in, 0..d]);

        let ctx = match goal {
            Some(g) if self.config.goal_dim > 0 => Tensor::cat(vec![state_embed, g], 1),
            _ => state_embed,
        };
        let mut base = cubek_safe_matmul_2d(ctx, w_ctx);
        if let Some(bias) = &self.prior_fc1.bias {
            base = base + bias.val().unsqueeze::<2>();
        }

        let act_proj =
            cubek_safe_matmul_2d(actions.reshape([b * a, act_d]), w_act).reshape([b, a, d]);
        let h = gelu(act_proj + base.reshape([b, 1, d]));
        linear_forward_2d(&self.prior_fc2, h.reshape([b * a, d]), false, false).reshape([b, a])
    }

    pub fn forward(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        goal: Option<Tensor<B, 2>>,
        actions: Tensor<B, 3>,
    ) -> NetOutput<B> {
        let (state_embed, router_gates) =
            self.forward_trunk(entities, entity_mask, goal.clone());
        let value = self.forward_value(state_embed.clone());
        let prior_logits = self.forward_prior(state_embed.clone(), actions, goal);
        NetOutput {
            state_embed,
            router_gates,
            value,
            prior_logits,
        }
    }

    /// Extracts all model weights in canonical flat f32 layout matching `CpuNet`.
    pub fn flatten_weights(&self) -> Vec<f32> {
        let expected = self.config.param_count();
        let mut out = Vec::with_capacity(expected);
        push_linear(&self.enc_linear, &mut out);
        push_layer_norm(&self.enc_norm, &mut out);
        push_linear(&self.k_proj, &mut out);
        push_linear(&self.v_proj, &mut out);
        push_linear(&self.q1_proj, &mut out);
        push_linear(&self.o1_proj, &mut out);
        push_layer_norm(&self.attn1_norm, &mut out);
        push_linear(&self.q2_proj, &mut out);
        push_linear(&self.o2_proj, &mut out);
        push_layer_norm(&self.attn2_norm, &mut out);
        if let Some(ref film) = self.film_linear {
            push_linear(film, &mut out);
        }
        push_linear(&self.router, &mut out);
        for expert in &self.experts {
            push_layer_norm(&expert.norm, &mut out);
            push_linear(&expert.fc1, &mut out);
            push_linear(&expert.fc2, &mut out);
        }
        push_layer_norm(&self.final_norm, &mut out);
        push_linear(&self.val_fc1, &mut out);
        push_linear(&self.val_fc2, &mut out);
        push_linear(&self.prior_fc1, &mut out);
        push_linear(&self.prior_fc2, &mut out);
        assert_eq!(out.len(), expected, "flattened parameter count mismatch");
        out
    }

    pub fn load_weights_from_flat(&self, flat: &[f32], device: &B::Device) -> Result<Self, String> {
        let expected = self.config.param_count();
        if flat.len() != expected {
            return Err(format!("expected {expected} weights, got {}", flat.len()));
        }
        let mut cursor = 0usize;
        let loaded = Self {
            config: self.config,
            enc_linear: load_linear(&self.enc_linear, flat, &mut cursor, device),
            enc_norm: load_layer_norm(&self.enc_norm, flat, &mut cursor, device),
            k_proj: load_linear(&self.k_proj, flat, &mut cursor, device),
            v_proj: load_linear(&self.v_proj, flat, &mut cursor, device),
            q1_proj: load_linear(&self.q1_proj, flat, &mut cursor, device),
            o1_proj: load_linear(&self.o1_proj, flat, &mut cursor, device),
            attn1_norm: load_layer_norm(&self.attn1_norm, flat, &mut cursor, device),
            q2_proj: load_linear(&self.q2_proj, flat, &mut cursor, device),
            o2_proj: load_linear(&self.o2_proj, flat, &mut cursor, device),
            attn2_norm: load_layer_norm(&self.attn2_norm, flat, &mut cursor, device),
            film_linear: self
                .film_linear
                .as_ref()
                .map(|fl| load_linear(fl, flat, &mut cursor, device)),
            router: load_linear(&self.router, flat, &mut cursor, device),
            experts: self
                .experts
                .iter()
                .map(|ex| SimBaResBlock {
                    norm: load_layer_norm(&ex.norm, flat, &mut cursor, device),
                    fc1: load_linear(&ex.fc1, flat, &mut cursor, device),
                    fc2: load_linear(&ex.fc2, flat, &mut cursor, device),
                })
                .collect(),
            final_norm: load_layer_norm(&self.final_norm, flat, &mut cursor, device),
            val_fc1: load_linear(&self.val_fc1, flat, &mut cursor, device),
            val_fc2: load_linear(&self.val_fc2, flat, &mut cursor, device),
            prior_fc1: load_linear(&self.prior_fc1, flat, &mut cursor, device),
            prior_fc2: load_linear(&self.prior_fc2, flat, &mut cursor, device),
        };
        if cursor != expected {
            return Err(format!("loader consumed {cursor} floats, expected {expected}"));
        }
        Ok(loaded)
    }

    pub fn to_cpu_net(&self) -> CpuNet {
        CpuNet::from_weights(self.config, self.flatten_weights()).expect("valid weights")
    }

    pub fn save_cbin(&self, path: impl AsRef<Path>) -> io::Result<()> {
        save_cbin(path, &self.config, &self.flatten_weights())
    }

    pub fn load_cbin(&self, path: impl AsRef<Path>, device: &B::Device) -> Result<Self, String> {
        let (cfg, flat) = load_cbin(path, Some(self.config.schema_hash)).map_err(|e| e.to_string())?;
        if cfg != self.config {
            return Err(format!("config mismatch: file={cfg:?}, model={:?}", self.config));
        }
        self.load_weights_from_flat(&flat, device)
    }
}

/// On-device Polyak EMA shadow model with warmup ramp (`eff_decay = decay.min((1+step)/(10+step))`).
#[derive(Debug, Clone)]
pub struct GpuEma<B: Backend> {
    model: EntitySetSoftMoE<B>,
    steps: u64,
}

impl<B: Backend> GpuEma<B> {
    pub fn new(initial: EntitySetSoftMoE<B>) -> Self {
        Self {
            model: initial,
            steps: 0,
        }
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn set_steps(&mut self, steps: u64) {
        self.steps = steps;
    }

    pub fn sync_from(&mut self, live: &EntitySetSoftMoE<B>) {
        self.model = live.clone();
    }

    pub fn update(&mut self, live: &EntitySetSoftMoE<B>, decay: f32) {
        self.steps = self.steps.saturating_add(1);
        let eff_decay = decay.min((1.0 + self.steps as f32) / (10.0 + self.steps as f32));
        let one_minus = 1.0 - eff_decay;

        ema_linear(&mut self.model.enc_linear, &live.enc_linear, eff_decay, one_minus);
        ema_ln(&mut self.model.enc_norm, &live.enc_norm, eff_decay, one_minus);
        ema_linear(&mut self.model.k_proj, &live.k_proj, eff_decay, one_minus);
        ema_linear(&mut self.model.v_proj, &live.v_proj, eff_decay, one_minus);
        ema_linear(&mut self.model.q1_proj, &live.q1_proj, eff_decay, one_minus);
        ema_linear(&mut self.model.o1_proj, &live.o1_proj, eff_decay, one_minus);
        ema_ln(&mut self.model.attn1_norm, &live.attn1_norm, eff_decay, one_minus);
        ema_linear(&mut self.model.q2_proj, &live.q2_proj, eff_decay, one_minus);
        ema_linear(&mut self.model.o2_proj, &live.o2_proj, eff_decay, one_minus);
        ema_ln(&mut self.model.attn2_norm, &live.attn2_norm, eff_decay, one_minus);
        if let (Some(ef), Some(lf)) = (self.model.film_linear.as_mut(), live.film_linear.as_ref()) {
            ema_linear(ef, lf, eff_decay, one_minus);
        }
        ema_linear(&mut self.model.router, &live.router, eff_decay, one_minus);
        for (ee, le) in self.model.experts.iter_mut().zip(live.experts.iter()) {
            ema_ln(&mut ee.norm, &le.norm, eff_decay, one_minus);
            ema_linear(&mut ee.fc1, &le.fc1, eff_decay, one_minus);
            ema_linear(&mut ee.fc2, &le.fc2, eff_decay, one_minus);
        }
        ema_ln(&mut self.model.final_norm, &live.final_norm, eff_decay, one_minus);
        ema_linear(&mut self.model.val_fc1, &live.val_fc1, eff_decay, one_minus);
        ema_linear(&mut self.model.val_fc2, &live.val_fc2, eff_decay, one_minus);
        ema_linear(&mut self.model.prior_fc1, &live.prior_fc1, eff_decay, one_minus);
        ema_linear(&mut self.model.prior_fc2, &live.prior_fc2, eff_decay, one_minus);
    }

    pub fn model(&self) -> &EntitySetSoftMoE<B> {
        &self.model
    }

    pub fn to_cpu_net(&self) -> CpuNet {
        self.model.to_cpu_net()
    }

    pub fn save_cbin(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.model.save_cbin(path)
    }
}

/// Multi-task training losses computed purely on device (zero host sync).
pub struct MultiTaskLosses<B: Backend> {
    pub total: Tensor<B, 1>,
    pub prior: Tensor<B, 1>,
    pub hl_value: Tensor<B, 1>,
    pub aux: Tensor<B, 1>,
    pub moe_kl: Tensor<B, 1>,
    pub moe_entropy: Tensor<B, 1>,
}

/// Computes masked Policy KL + HL-Gauss CE + masked Aux BCE + Soft-MoE load-balancing KL.
#[allow(clippy::too_many_arguments)]
pub fn compute_multitask_losses<B: Backend>(
    out: &NetOutput<B>,
    action_mask: Tensor<B, 2>,
    target_probs: Tensor<B, 2>,
    policy_mask: Tensor<B, 2>,
    hl_targets: Tensor<B, 2>,
    aux_targets: Option<Tensor<B, 2>>,
    aux_masks: Option<Tensor<B, 2>>,
    head_weights: [f32; 3],
    moe_kl_weight: f32,
) -> MultiTaskLosses<B> {
    let device = out.prior_logits.device();

    // 1. Masked Policy KL(target_probs || softmax(prior_logits)).
    let masked_logits = out.prior_logits.clone() + (action_mask.clone().neg() + 1.0) * (-1e9f32);
    let log_prior = log_softmax(masked_logits, 1) * action_mask;
    let target_ent = target_probs
        .clone()
        .mul(target_probs.clone().clamp_min(1e-8).log())
        .sum_dim(1);
    let kl = (target_ent - (target_probs * log_prior).sum_dim(1)).clamp_min(0.0);
    let prior = (kl * policy_mask.clone()).sum() / policy_mask.sum().clamp_min(1.0);

    // 2. HL-Gauss distributional value cross-entropy.
    let log_val = log_softmax(out.value.value_logits.clone(), 1);
    let hl_value = (hl_targets * log_val).sum_dim(1).neg().mean();

    // 3. Per-column masked BCE over sigmoid-bounded aux heads.
    let aux = match (&out.value.aux_logits, aux_targets, aux_masks) {
        (Some(ax), Some(t), Some(m)) => {
            let [_, k] = ax.dims();
            let bce_elem =
                ax.clone().clamp_min(0.0) - ax.clone() * t + (ax.clone().abs().neg().exp() + 1.0).log();
            let col_masks = m.clone().sum_dim(0).reshape([k]);
            let col_loss = (bce_elem * m).sum_dim(0).reshape([k]) / col_masks.clone().clamp_min(1.0);
            let active = col_masks.greater_elem(0.0).float();
            (col_loss * active.clone()).sum() / active.sum().clamp_min(1.0)
        }
        _ => Tensor::<B, 1>::zeros([1], &device),
    };

    // 4. Soft-MoE load balancing KL(mean_gates || uniform) + per-sample entropy.
    let [_, n_exp] = out.router_gates.dims();
    let mean_gates = out.router_gates.clone().mean_dim(0).reshape([n_exp]).clamp_min(1e-7);
    let h_bal = (mean_gates.clone() * mean_gates.log()).sum().neg();
    let moe_kl = (h_bal.neg() + (n_exp as f32).ln()).clamp_min(0.0);

    let rg = out.router_gates.clone().clamp_min(1e-7);
    let moe_entropy = (rg.clone() * rg.log()).sum_dim(1).neg().mean();

    let total = prior.clone() * head_weights[0]
        + hl_value.clone() * head_weights[1]
        + aux.clone() * head_weights[2]
        + moe_kl.clone() * moe_kl_weight;

    MultiTaskLosses {
        total,
        prior,
        hl_value,
        aux,
        moe_kl,
        moe_entropy,
    }
}

/// Builds the constant `[1, value_bins]` scaled HL-Gauss bin centers tensor once per device.
/// Cache this across training steps and pass to `compute_ranking_loss_with_centers` to avoid
/// per-step host-to-device uploads.
pub fn hl_bin_centers_tensor<B: Backend>(
    value_bins: usize,
    value_scale: f32,
    device: &B::Device,
) -> Tensor<B, 2> {
    let centers: Vec<f32> = hl_gauss_bin_centers(value_bins)
        .into_iter()
        .map(|c| c * value_scale)
        .collect();
    Tensor::<B, 2>::from_data(TensorData::new(centers, [1, value_bins]), device)
}

/// Depth-0 pairwise contrastive ranking loss `L_rank` on stacked `[good; bad]` sibling states
/// (`2 * P` rows evaluated in a single GPU forward pass), reusing a cached `centers_t` tensor
/// built via `hl_bin_centers_tensor`.
#[allow(clippy::too_many_arguments)]
pub fn compute_ranking_loss_with_centers<B: Backend>(
    model: &EntitySetSoftMoE<B>,
    entities: Tensor<B, 3>,
    entity_mask: Tensor<B, 2>,
    goal: Option<Tensor<B, 2>>,
    target_delta_val: Tensor<B, 1>,
    target_sign: Tensor<B, 1>,
    sign_mask: Tensor<B, 1>,
    centers_t: &Tensor<B, 2>,
    value_scale: f32,
) -> Tensor<B, 1> {
    let [total_rows, _, _] = entities.dims();
    let p = total_rows / 2;

    let (state_embed, _) = model.forward_trunk(entities, entity_mask, goal);
    let val_out = model.forward_value(state_embed);
    let pred_val = (softmax(val_out.value_logits, 1) * centers_t.clone())
        .sum_dim(1)
        .reshape([total_rows]);

    let pred_diff = pred_val.clone().slice(0..p) - pred_val.slice(p..total_rows);

    let diff_err = (pred_diff.clone() - target_delta_val) / (value_scale * 0.04).max(1e-3);
    let ax = diff_err.abs();
    let quad = ax.clone().clamp_max(1.0);
    let lin = ax - quad.clone();
    let loss_smooth_l1 = (quad.clone() * quad * 0.5 + lin) * 0.5;

    let margin_arg = (pred_diff / value_scale.max(1.0) * 12.0 * target_sign).neg();
    let softplus = margin_arg.clone().clamp_min(0.0) + (margin_arg.abs().neg().exp() + 1.0).log();
    let loss_margin = softplus * sign_mask * 0.5;

    (loss_smooth_l1 + loss_margin).mean()
}

/// Depth-0 pairwise contrastive ranking loss `L_rank` on stacked `[good; bad]` sibling states
/// (`2 * P` rows evaluated in a single GPU forward pass).
#[allow(clippy::too_many_arguments)]
pub fn compute_ranking_loss<B: Backend>(
    model: &EntitySetSoftMoE<B>,
    entities: Tensor<B, 3>,
    entity_mask: Tensor<B, 2>,
    goal: Option<Tensor<B, 2>>,
    target_delta_val: Tensor<B, 1>,
    target_sign: Tensor<B, 1>,
    sign_mask: Tensor<B, 1>,
    value_scale: f32,
) -> Tensor<B, 1> {
    let device = entities.device();
    let centers_t = hl_bin_centers_tensor::<B>(model.config.value_bins, value_scale, &device);
    compute_ranking_loss_with_centers(
        model,
        entities,
        entity_mask,
        goal,
        target_delta_val,
        target_sign,
        sign_mask,
        &centers_t,
        value_scale,
    )
}

// --- helpers ---

fn push_linear<B: Backend>(lin: &Linear<B>, out: &mut Vec<f32>) {
    out.extend_from_slice(
        &lin.weight
            .val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32"),
    );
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

fn push_layer_norm<B: Backend>(ln: &LayerNorm<B>, out: &mut Vec<f32>) {
    out.extend_from_slice(
        &ln.gamma
            .val()
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("f32"),
    );
    out.extend_from_slice(
        &ln.beta
            .as_ref()
            .expect("beta")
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

fn load_layer_norm<B: Backend>(
    ln: &LayerNorm<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> LayerNorm<B> {
    let mut out = ln.clone();
    out.gamma = load_param(&ln.gamma, flat, cursor, device);
    let b = ln.beta.as_ref().expect("beta");
    out.beta = Some(load_param(b, flat, cursor, device));
    out
}

#[inline]
fn ema_param<B: Backend, const D: usize>(
    ema: &mut Param<Tensor<B, D>>,
    live: &Param<Tensor<B, D>>,
    decay: f32,
    one_minus: f32,
) {
    let next = ema.val() * decay + live.val() * one_minus;
    *ema = Param::initialized(ema.id, next);
}

#[inline]
fn ema_linear<B: Backend>(ema: &mut Linear<B>, live: &Linear<B>, decay: f32, one_minus: f32) {
    ema_param(&mut ema.weight, &live.weight, decay, one_minus);
    if let (Some(eb), Some(lb)) = (ema.bias.as_mut(), live.bias.as_ref()) {
        ema_param(eb, lb, decay, one_minus);
    }
}

#[inline]
fn ema_ln<B: Backend>(ema: &mut LayerNorm<B>, live: &LayerNorm<B>, decay: f32, one_minus: f32) {
    ema_param(&mut ema.gamma, &live.gamma, decay, one_minus);
    if let (Some(eb), Some(lb)) = (ema.beta.as_mut(), live.beta.as_ref()) {
        ema_param(eb, lb, decay, one_minus);
    }
}
