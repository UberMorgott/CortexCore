//! Feature-gated Burn 0.21 differentiable Sparse SwiGLU MoE block (`V4MoeFfn<B>`),
//! mirroring `CpuV4MoeFfn` / `CpuV4VnniMoeFfn` with DeepSeek-V3 aux-loss-free routing bias.
//!
//! Wave 27A: `V4MoeFfn::forward_device` executes routing, unbiased weight normalization,
//! expert load counting, and shared + routed SwiGLU experts 100% on-device with zero host syncs.

use std::io;
use std::path::Path;

use burn_core as burn;
use burn_core::module::{Initializer, Module, Param};
use burn_core::tensor::activation::{sigmoid, silu, softmax};
use burn_core::tensor::backend::Backend;
#[cfg(feature = "gpu-cuda")]
use burn_core::tensor::DType;
use burn_core::tensor::{Int, Tensor, TensorData, Transaction};
use burn_nn::{Linear, LinearConfig};

use crate::v4_burn::{
    V4Output, V4PolicyQOutput, V4RmsNorm, V4ValueOutput, linear_forward_3d,
};
use crate::v4_config::{PAIR_BUCKETS_TACTICAL, PairBiasSpec};
use crate::v4_moe::{
    CpuV4MoeFfn, CpuV4MoeNet, CpuV4VnniMoeFfn, CpuV4VnniMoeNet, V4MoeConfig, V4MoeTrunkLayout,
    update_routing_bias,
};

/// Device-resident exact Top-`top_k` selection over `biased: [t, k]` with deterministic
/// smaller-index tie-breaking matching `CpuV4MoeFfn` across every backend (NdArray & CUDA).
///
/// Computes exact strict total-order ranks `(b_j > b_i) || (b_j == b_i && j < i)` in O(1) depth,
/// completely immune to backend-specific parallel reduction tie-break ordering.
fn select_top_k_mask_pairwise<B: Backend>(
    biased: Tensor<B, 2>,
    top_k: usize,
) -> Tensor<B, 2> {
    let [t, k] = biased.dims();
    let device = biased.device();
    if top_k >= k {
        return Tensor::<B, 2>::ones([t, k], &device).set_require_grad(false);
    }
    let b_i = biased.clone().unsqueeze_dim::<3>(2); // [t, k, 1]
    let b_j = biased.unsqueeze_dim::<3>(1); // [t, 1, k]
    let strictly_better = b_j.clone().greater(b_i.clone());
    let tied = b_j.equal(b_i);
    let idx = Tensor::<B, 1, Int>::arange(0..k as i64, &device);
    let j_lt_i = idx.clone().reshape([1, 1, k]).lower(idx.reshape([1, k, 1]));
    let beats = strictly_better.bool_or(tied.bool_and(j_lt_i));
    let rank = beats.float().sum_dim(2).reshape([t, k]);
    rank.lower_elem(top_k as f32).float().set_require_grad(false)
}

/// Iterative `O(top_k * t * k)` exact smaller-index tie-breaking Top-`top_k` mask for large `k > 32`.
fn select_top_k_mask_iterative<B: Backend>(
    biased: Tensor<B, 2>,
    top_k: usize,
) -> Tensor<B, 2> {
    let [t, k] = biased.dims();
    let device = biased.device();
    if top_k >= k {
        return Tensor::<B, 2>::ones([t, k], &device).set_require_grad(false);
    }
    let idx_row = Tensor::<B, 1, Int>::arange(0..k as i64, &device).reshape([1, k]);
    let idx_grid = idx_row.clone().expand([t, k]);
    let mut work = biased;
    let mut sel_mask = Tensor::<B, 2>::zeros([t, k], &device);
    for step in 0..top_k {
        let max_val = work.clone().max_dim(1); // [t, 1]
        let is_max = work.clone().equal(max_val); // [t, k]
        let cand_idx = idx_grid.clone().mask_fill(is_max.bool_not(), k as i64);
        let best_idx = cand_idx.min_dim(1); // [t, 1]
        let one_hot = idx_row.clone().equal(best_idx); // [t, k]
        sel_mask = sel_mask + one_hot.clone().float();
        if step + 1 < top_k {
            work = work.mask_fill(one_hot, f32::NEG_INFINITY);
        }
    }
    sel_mask.set_require_grad(false)
}

#[inline]
fn select_top_k_mask_device<B: Backend>(biased: Tensor<B, 2>, top_k: usize) -> Tensor<B, 2> {
    let [_, k] = biased.dims();
    if k <= 32 {
        select_top_k_mask_pairwise(biased, top_k)
    } else {
        select_top_k_mask_iterative(biased, top_k)
    }
}

/// Single bias-free SwiGLU expert (`down(silu(gate) * up)`).
#[derive(Module, Debug)]
pub struct V4MoeExpertBurn<B: Backend> {
    pub gate_up: Linear<B>,
    pub down: Linear<B>,
}

impl<B: Backend> V4MoeExpertBurn<B> {
    pub fn new(d_model: usize, d_ff: usize, device: &B::Device) -> Self {
        Self {
            gate_up: LinearConfig::new(d_model, 2 * d_ff)
                .with_bias(false)
                .init(device),
            down: LinearConfig::new(d_ff, d_model)
                .with_bias(false)
                .init(device),
        }
    }

    pub fn forward(&self, x: Tensor<B, 2>, d_ff: usize) -> Tensor<B, 2> {
        let [_, d_in] = x.dims();
        // Slice small [d_in, 2*d_ff] weight instead of large [m, 2*d_ff] activation.
        let w_gu = self.gate_up.weight.val();
        let w_gate = w_gu.clone().slice([0..d_in, 0..d_ff]);
        let w_up = w_gu.slice([0..d_in, d_ff..2 * d_ff]);
        let gate = x.clone().matmul(w_gate);
        let up = x.matmul(w_up);
        (silu(gate) * up).matmul(self.down.weight.val())
    }
}

/// Differentiable DeepSeek-V3 style Sparse SwiGLU MoE FFN (`1 shared + Top-k of K` routed experts).
///
/// - `router` stays FP32; gradients flow through normalized unbiased selected `scores` (`p_i`)
///   and through the shared + selected routed experts.
/// - `routing_bias` is excluded from Burn's `Module` parameters (`#[module(skip)]`) so optimizers
///   never overwrite it; update it post-step via [`Self::apply_routing_bias_update`] or
///   [`Self::apply_routing_bias_update_device`].
#[derive(Module, Debug)]
pub struct V4MoeFfn<B: Backend> {
    pub router: Linear<B>,
    pub shared: V4MoeExpertBurn<B>,
    pub routed: Vec<V4MoeExpertBurn<B>>,
    #[module(skip)]
    pub routing_bias: Vec<f32>,
    #[module(skip)]
    pub d_model: usize,
    #[module(skip)]
    pub num_routed_experts: usize,
    #[module(skip)]
    pub top_k: usize,
    #[module(skip)]
    pub shared_d_ff: usize,
    #[module(skip)]
    pub expert_d_ff: usize,
    #[module(skip)]
    pub bias_update_rate: f32,
}

impl<B: Backend> V4MoeFfn<B> {
    pub fn new(cfg: &V4MoeConfig, device: &B::Device) -> Result<Self, String> {
        cfg.validate()?;
        let d = cfg.base.d_model;
        let k = cfg.num_routed_experts;
        let routed = (0..k)
            .map(|_| V4MoeExpertBurn::new(d, cfg.expert_d_ff, device))
            .collect();
        Ok(Self {
            router: LinearConfig::new(d, k).with_bias(true).init(device),
            shared: V4MoeExpertBurn::new(d, cfg.shared_d_ff, device),
            routed,
            routing_bias: vec![0.0f32; k],
            d_model: d,
            num_routed_experts: k,
            top_k: cfg.top_k,
            shared_d_ff: cfg.shared_d_ff,
            expert_d_ff: cfg.expert_d_ff,
            bias_update_rate: cfg.bias_update_rate,
        })
    }

    #[inline]
    pub fn routing_bias(&self) -> &[f32] {
        &self.routing_bias
    }

    #[inline]
    pub fn routing_bias_mut(&mut self) -> &mut [f32] {
        &mut self.routing_bias
    }

    /// Applies the training-only aux-loss-free load-balancing update `b_i += gamma * sign(avg - count_i)`.
    #[inline]
    pub fn apply_routing_bias_update(&mut self, counts: &[u64]) {
        update_routing_bias(&mut self.routing_bias, counts, self.bias_update_rate);
    }

    /// Syncs an accumulated device-resident `[K]` count tensor (summed across one or more calls to
    /// [`Self::forward_device`]) once to host and applies the DeepSeek-V3 routing bias update.
    pub fn apply_routing_bias_update_device(&mut self, counts_device: &Tensor<B, 1>) {
        let counts_f = counts_device
            .clone()
            .set_require_grad(false)
            .into_data()
            .to_vec::<f32>()
            .expect("expert_counts_device to_vec");
        let counts_u64: Vec<u64> = counts_f
            .into_iter()
            .map(|v| v.max(0.0).round() as u64)
            .collect();
        self.apply_routing_bias_update(&counts_u64);
    }

    /// Internal device-resident routing: computes `(weights: [t, k], counts_device: [k])` with
    /// zero host syncs.
    fn compute_routing_device(
        &self,
        x_flat: &Tensor<B, 2>,
        entity_mask: Option<&Tensor<B, 2>>,
    ) -> (Tensor<B, 2>, Tensor<B, 1>) {
        let [t, _] = x_flat.dims();
        let k = self.num_routed_experts;
        let device = x_flat.device();

        // Differentiable FP32 router scores: sigmoid(x @ W_r + b_r) in [T, K].
        let scores = sigmoid(self.router.forward(x_flat.clone()));

        // Untracked biased logits for deterministic Top-k selection.
        let scores_off = scores.clone().set_require_grad(false);
        let biased = if self.routing_bias.iter().all(|&b| b == 0.0) {
            scores_off
        } else {
            let bias_t = Tensor::<B, 2>::from_data(
                TensorData::new(self.routing_bias.clone(), [1, k]),
                &device,
            )
            .set_require_grad(false);
            scores_off + bias_t
        };

        let mut sel_mask = select_top_k_mask_device(biased, self.top_k);
        if let Some(mask) = entity_mask {
            let valid = mask
                .clone()
                .set_require_grad(false)
                .reshape([t, 1])
                .greater_elem(0.0f32)
                .float();
            sel_mask = (sel_mask * valid).set_require_grad(false);
        }

        // Device-resident expert load counts [K] (exact integer counts in FP32, untracked).
        let counts_dev = sel_mask
            .clone()
            .sum_dim(0)
            .reshape([k])
            .set_require_grad(false);

        // Differentiable unbiased combine weights: p_i = s_i / (Σ_{j in top_k} s_j).max(1e-20).
        let selected_scores = scores * sel_mask;
        let denom = selected_scores.clone().sum_dim(1).clamp_min(1e-20f32);
        let weights = selected_scores / denom;
        (weights, counts_dev)
    }

    /// 100% device-resident differentiable MoE forward returning
    /// `(y: [B, N, D], expert_counts_device: [K])` with **zero host syncs**.
    ///
    /// - Contains zero `.into_data()` / `.to_data()` calls: callers can run `N` GPU training steps
    ///   while accumulating `expert_counts_device` on GPU and sync once via
    ///   [`Self::apply_routing_bias_update_device`].
    /// - Padded/masked tokens (`entity_mask <= 0.0`) are excluded from `expert_counts_device` and
    ///   receive zero routed-expert contribution (matching `CpuV4MoeFfn` & `CpuV4VnniMoeFfn`).
    /// - Never drops valid tokens; deterministic smaller-index tie-breaking matches CPU.
    pub fn forward_device(
        &self,
        x: Tensor<B, 3>,
        entity_mask: Option<&Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, Tensor<B, 1>) {
        let [b, n, d] = x.dims();
        let t = b * n;
        let k = self.num_routed_experts;
        let device = x.device();

        if t == 0 {
            return (
                x.zeros_like(),
                Tensor::<B, 1>::zeros([k], &device).set_require_grad(false),
            );
        }

        let x_flat = x.reshape([t, d]);
        let (weights, counts_dev) = self.compute_routing_device(&x_flat, entity_mask);
        let y_flat = self.eval_experts_fused(x_flat, weights);
        (y_flat.reshape([b, n, d]), counts_dev)
    }

    /// Weight-split fused 2D expert evaluation: concatenates tiny `[d, e_ff]` weight slices
    /// (avoiding activation-slice backward buffers) and folds the combine sum `Σ_e w_e * (h_e @ W_dn_e)`
    /// directly into a single `down` GEMM. When `shared_d_ff == expert_d_ff`, fuses the shared
    /// expert into the same 3 total 2D GEMMs.
    fn eval_experts_fused(&self, x_flat: Tensor<B, 2>, weights: Tensor<B, 2>) -> Tensor<B, 2> {
        let [t, d] = x_flat.dims();
        let k = self.num_routed_experts;
        let e_ff = self.expert_d_ff;
        let s_ff = self.shared_d_ff;
        let device = x_flat.device();

        if s_ff == e_ff {
            let mut w_gates = Vec::with_capacity(k + 1);
            let mut w_ups = Vec::with_capacity(k + 1);
            let mut w_dns = Vec::with_capacity(k + 1);

            let s_gu = self.shared.gate_up.weight.val();
            w_gates.push(s_gu.clone().slice([0..d, 0..s_ff]));
            w_ups.push(s_gu.slice([0..d, s_ff..2 * s_ff]));
            w_dns.push(self.shared.down.weight.val());

            for expert in &self.routed {
                let gu = expert.gate_up.weight.val();
                w_gates.push(gu.clone().slice([0..d, 0..e_ff]));
                w_ups.push(gu.slice([0..d, e_ff..2 * e_ff]));
                w_dns.push(expert.down.weight.val());
            }

            let gate = x_flat.clone().matmul(Tensor::cat(w_gates, 1)).reshape([t, k + 1, e_ff]);
            let up = x_flat.matmul(Tensor::cat(w_ups, 1)).reshape([t, k + 1, e_ff]);
            #[cfg(feature = "gpu-cuda")]
            let swiglu = if gate.dtype() == DType::F32 {
                match crate::v4_cuda_kernels::try_fused_swiglu(gate, up) {
                    Ok(out) => out,
                    Err((g, u)) => silu(g) * u,
                }
            } else {
                silu(gate) * up
            };
            #[cfg(not(feature = "gpu-cuda"))]
            let swiglu = silu(gate) * up;
            let ones = Tensor::<B, 2>::ones([t, 1], &device).set_require_grad(false);
            let weights_all = Tensor::cat(vec![ones, weights], 1); // [t, k+1]
            let h = swiglu * weights_all.unsqueeze_dim::<3>(2);
            h.reshape([t, (k + 1) * e_ff]).matmul(Tensor::cat(w_dns, 0))
        } else {
            let y_shared = self.shared.forward(x_flat.clone(), s_ff);
            let mut w_gates = Vec::with_capacity(k);
            let mut w_ups = Vec::with_capacity(k);
            let mut w_dns = Vec::with_capacity(k);
            for expert in &self.routed {
                let gu = expert.gate_up.weight.val();
                w_gates.push(gu.clone().slice([0..d, 0..e_ff]));
                w_ups.push(gu.slice([0..d, e_ff..2 * e_ff]));
                w_dns.push(expert.down.weight.val());
            }
            let gate = x_flat.clone().matmul(Tensor::cat(w_gates, 1)).reshape([t, k, e_ff]);
            let up = x_flat.matmul(Tensor::cat(w_ups, 1)).reshape([t, k, e_ff]);
            #[cfg(feature = "gpu-cuda")]
            let swiglu = if gate.dtype() == DType::F32 {
                match crate::v4_cuda_kernels::try_fused_swiglu(gate, up) {
                    Ok(out) => out,
                    Err((g, u)) => silu(g) * u,
                }
            } else {
                silu(gate) * up
            };
            #[cfg(not(feature = "gpu-cuda"))]
            let swiglu = silu(gate) * up;
            let h = swiglu * weights.unsqueeze_dim::<3>(2);
            let y_routed = h.reshape([t, k * e_ff]).matmul(Tensor::cat(w_dns, 0));
            y_shared + y_routed
        }
    }

    /// Differentiable MoE forward returning `(y: [B, N, D], expert_counts: Vec<u64>)`.
    ///
    /// Executes the entire forward pass on device via [`Self::forward_device`] and transfers only
    /// the `[K]` load-count vector to host at the end. For zero-sync multi-step GPU training,
    /// prefer [`Self::forward_device`] and sync accumulated counts via
    /// [`Self::apply_routing_bias_update_device`].
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        entity_mask: Option<&Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, Vec<u64>) {
        let [b, n, _] = x.dims();
        if b * n == 0 {
            return (x.zeros_like(), vec![0u64; self.num_routed_experts]);
        }
        let (y, counts_dev) = self.forward_device(x, entity_mask);
        let counts_f = counts_dev
            .into_data()
            .to_vec::<f32>()
            .expect("expert_counts_device to_vec");
        let expert_counts = counts_f
            .into_iter()
            .map(|v| v.max(0.0).round() as u64)
            .collect();
        (y, expert_counts)
    }

    /// Exports Burn `V4MoeFfn<B>` parameters to a zero-alloc FP32 `CpuV4MoeFfn` in one batched `Transaction`.
    pub fn to_cpu_moe_ffn(&self) -> CpuV4MoeFfn {
        let mut tx = Transaction::default()
            .register(self.router.weight.val())
            .register(
                self.router
                    .bias
                    .as_ref()
                    .expect("router must have bias")
                    .val(),
            )
            .register(self.shared.gate_up.weight.val())
            .register(self.shared.down.weight.val());
        for expert in &self.routed {
            tx = tx
                .register(expert.gate_up.weight.val())
                .register(expert.down.weight.val());
        }
        let mut datas = tx.execute().into_iter();
        let mut next_vec = || -> Vec<f32> {
            datas
                .next()
                .expect("missing tensor in V4MoeFfn transaction")
                .to_vec::<f32>()
                .expect("tensor data to_vec::<f32>")
        };

        let router_w = next_vec();
        let router_bias = next_vec();
        let shared_gu = next_vec();
        let shared_dn = next_vec();
        let mut routed_vecs = Vec::with_capacity(self.num_routed_experts);
        for _ in 0..self.num_routed_experts {
            routed_vecs.push((next_vec(), next_vec()));
        }
        let routed_refs: Vec<(&[f32], &[f32])> = routed_vecs
            .iter()
            .map(|(gu, dn)| (gu.as_slice(), dn.as_slice()))
            .collect();

        CpuV4MoeFfn::from_parts(
            self.d_model,
            self.num_routed_experts,
            self.top_k,
            self.shared_d_ff,
            self.expert_d_ff,
            self.bias_update_rate,
            &router_w,
            &router_bias,
            &self.routing_bias,
            (&shared_gu, &shared_dn),
            &routed_refs,
        )
        .expect("V4MoeFfn::to_cpu_moe_ffn valid dimensions")
    }

    /// Exports Burn `V4MoeFfn<B>` directly to a quantized `W8/u7` `CpuV4VnniMoeFfn`.
    pub fn to_cpu_vnni_moe_ffn(&self) -> CpuV4VnniMoeFfn {
        self.to_cpu_moe_ffn().to_vnni()
    }

    fn register_in_tx(&self, mut tx: Transaction<B>) -> Transaction<B> {
        tx = tx
            .register(self.router.weight.val())
            .register(
                self.router
                    .bias
                    .as_ref()
                    .expect("router must have bias")
                    .val(),
            )
            .register(self.shared.gate_up.weight.val())
            .register(self.shared.down.weight.val());
        for expert in &self.routed {
            tx = tx
                .register(expert.gate_up.weight.val())
                .register(expert.down.weight.val());
        }
        tx
    }

    fn load_from_cpu_ffn(&self, cpu: &CpuV4MoeFfn, device: &B::Device) -> Self {
        let (router_w, router_bias, routing_bias, (s_gu, s_dn), routed_parts) =
            cpu.export_raw_parts();
        let router = Linear {
            weight: load_param_slice(&self.router.weight, &router_w, device),
            bias: Some(load_param_slice(
                self.router.bias.as_ref().expect("router bias"),
                &router_bias,
                device,
            )),
        };
        let shared = V4MoeExpertBurn {
            gate_up: Linear {
                weight: load_param_slice(&self.shared.gate_up.weight, &s_gu, device),
                bias: None,
            },
            down: Linear {
                weight: load_param_slice(&self.shared.down.weight, &s_dn, device),
                bias: None,
            },
        };
        let routed = self
            .routed
            .iter()
            .zip(routed_parts.iter())
            .map(|(dst, (gu, dn))| V4MoeExpertBurn {
                gate_up: Linear {
                    weight: load_param_slice(&dst.gate_up.weight, gu, device),
                    bias: None,
                },
                down: Linear {
                    weight: load_param_slice(&dst.down.weight, dn, device),
                    bias: None,
                },
            })
            .collect();
        Self {
            router,
            shared,
            routed,
            routing_bias,
            d_model: self.d_model,
            num_routed_experts: self.num_routed_experts,
            top_k: self.top_k,
            shared_d_ff: self.shared_d_ff,
            expert_d_ff: self.expert_d_ff,
            bias_update_rate: cpu.bias_update_rate(),
        }
    }
}

// ---------------------------------------------------------------------------
// Full-Trunk Sparse MoE Transformer: V4MoeTransformerBlock<B> & V4MoeModel<B>
// ---------------------------------------------------------------------------

#[inline]
fn choose_linear_groups(m: usize) -> usize {
    const MAX_G: usize = 32;
    const MIN_ROWS_PER_GROUP: usize = 256;
    let max_g = (m / MIN_ROWS_PER_GROUP).min(MAX_G);
    if max_g < 2 {
        return 1;
    }
    let mut g = max_g;
    while g >= 2 {
        if m.is_multiple_of(g) {
            return g;
        }
        g -= 1;
    }
    1
}

#[inline]
fn choose_split_k_groups(b: usize, bnn: usize) -> usize {
    const MAX_G: usize = 256;
    if b < 2 || bnn / b < 2 || !bnn.is_multiple_of(b) {
        return 1;
    }
    if b <= MAX_G {
        return b;
    }
    let mut g = MAX_G;
    while g >= 2 {
        if b.is_multiple_of(g) && bnn / g >= 2 {
            return g;
        }
        g -= 1;
    }
    1
}

#[inline]
fn linear_split_3d_fp32<B: Backend, const K: usize>(
    lin: &Linear<B>,
    x: Tensor<B, 3>,
    part_dim: usize,
) -> [Tensor<B, 3>; K] {
    let [b, seq, d_in] = x.dims();
    let m = b * seq;
    let g = choose_linear_groups(m);
    let w = lin.weight.val();
    if g >= 2 {
        let xg = x.reshape([g, m / g, d_in]);
        core::array::from_fn(|p| {
            let start = p * part_dim;
            let wp = w
                .clone()
                .slice([0..d_in, start..(start + part_dim)])
                .unsqueeze::<3>();
            xg.clone().matmul(wp).reshape([b, seq, part_dim])
        })
    } else {
        let x2 = x.reshape([m, d_in]);
        core::array::from_fn(|p| {
            let start = p * part_dim;
            let wp = w.clone().slice([0..d_in, start..(start + part_dim)]);
            x2.clone().matmul(wp).reshape([b, seq, part_dim])
        })
    }
}

#[inline]
fn linear_multi_3d_fp32<B: Backend, const K: usize>(
    lins: [&Linear<B>; K],
    x: Tensor<B, 3>,
) -> [Tensor<B, 3>; K] {
    let [b, seq, d_in] = x.dims();
    let m = b * seq;
    let g = choose_linear_groups(m);
    if g >= 2 {
        let xg = x.reshape([g, m / g, d_in]);
        core::array::from_fn(|i| {
            let w = lins[i].weight.val();
            let [_, d_out] = w.dims();
            xg.clone()
                .matmul(w.unsqueeze::<3>())
                .reshape([b, seq, d_out])
        })
    } else {
        let x2 = x.reshape([m, d_in]);
        core::array::from_fn(|i| {
            let w = lins[i].weight.val();
            let [_, d_out] = w.dims();
            x2.clone().matmul(w).reshape([b, seq, d_out])
        })
    }
}

fn init_linear_eager<B: Backend>(cfg: LinearConfig, device: &B::Device) -> Linear<B> {
    let mut lin = cfg.init(device);
    let w = lin.weight.val();
    lin.weight = Param::initialized(lin.weight.id, w);
    if let Some(b) = lin.bias.take() {
        let bv = b.val();
        lin.bias = Some(Param::initialized(b.id, bv));
    }
    lin
}

fn zero_init_linear<B: Backend>(d_in: usize, d_out: usize, device: &B::Device) -> Linear<B> {
    let mut lin = LinearConfig::new(d_in, d_out)
        .with_initializer(Initializer::Zeros)
        .init(device);
    let w_old = lin.weight.val();
    lin.weight = Param::initialized(
        lin.weight.id,
        Tensor::zeros(w_old.dims(), device).set_require_grad(w_old.is_require_grad()),
    );
    if let Some(b) = lin.bias.take() {
        let b_old = b.val();
        lin.bias = Some(Param::initialized(
            b.id,
            Tensor::zeros(b_old.dims(), device).set_require_grad(b_old.is_require_grad()),
        ));
    }
    lin
}

fn build_tactical_pair_lut<B: Backend>(device: &B::Device) -> Tensor<B, 2> {
    let mut data = vec![0.0f32; PairBiasSpec::JOINT_COUNT * PAIR_BUCKETS_TACTICAL];
    for code in 0..PairBiasSpec::JOINT_COUNT {
        let row = &mut data[code * PAIR_BUCKETS_TACTICAL..(code + 1) * PAIR_BUCKETS_TACTICAL];
        let ([b0, b1, b2, b3, b4], b5) = PairBiasSpec::bucket_indices(code as u32);
        row[b0] = 1.0;
        row[b1] = 1.0;
        row[b2] = 1.0;
        row[b3] = 1.0;
        row[b4] = 1.0;
        if let Some(sp) = b5 {
            row[sp] = 1.0;
        }
    }
    Tensor::from_data(
        TensorData::new(data, [PairBiasSpec::JOINT_COUNT, PAIR_BUCKETS_TACTICAL]),
        device,
    )
}

#[inline]
fn register_linear<B: Backend>(tx: Transaction<B>, lin: &Linear<B>) -> Transaction<B> {
    tx.register(lin.weight.val())
        .register(lin.bias.as_ref().expect("bias").val())
}

fn load_param_slice<B: Backend, const D: usize>(
    param: &Param<Tensor<B, D>>,
    slice: &[f32],
    device: &B::Device,
) -> Param<Tensor<B, D>> {
    let old = param.val();
    let dims = old.dims();
    let req_grad = old.is_require_grad();
    let expected: usize = dims.iter().product();
    assert_eq!(slice.len(), expected, "param slice length mismatch");
    let tensor = Tensor::<B, D>::from_data(TensorData::new(slice.to_vec(), dims), device)
        .set_require_grad(req_grad);
    Param::initialized(param.id, tensor)
}

fn load_param_cursor<B: Backend, const D: usize>(
    param: &Param<Tensor<B, D>>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Param<Tensor<B, D>> {
    let count: usize = param.val().dims().iter().product();
    let slice = &flat[*cursor..*cursor + count];
    *cursor += count;
    load_param_slice(param, slice, device)
}

fn load_linear_nobias<B: Backend>(
    lin: &Linear<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Linear<B> {
    let mut out = lin.clone();
    out.weight = load_param_cursor(&lin.weight, flat, cursor, device);
    out
}

fn load_linear<B: Backend>(
    lin: &Linear<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> Linear<B> {
    let mut out = lin.clone();
    out.weight = load_param_cursor(&lin.weight, flat, cursor, device);
    let b = lin.bias.as_ref().expect("bias");
    out.bias = Some(load_param_cursor(b, flat, cursor, device));
    out
}

fn load_rmsnorm<B: Backend>(
    rn: &V4RmsNorm<B>,
    flat: &[f32],
    cursor: &mut usize,
    device: &B::Device,
) -> V4RmsNorm<B> {
    let mut out = rn.clone();
    out.gamma = load_param_cursor(&rn.gamma, flat, cursor, device);
    out
}

/// One Pre-RMSNorm Sparse MoE Transformer block: Goal-FiLM + 2D PairBias (with optional
/// Variable-`N` Smolgen) Self-Attention + Goal-FiLM + device-resident [`V4MoeFfn`].
#[derive(Module, Debug)]
pub struct V4MoeTransformerBlock<B: Backend> {
    pub norm1: V4RmsNorm<B>,
    pub qkv: Linear<B>,
    pub o_proj: Linear<B>,
    pub norm2: V4RmsNorm<B>,
    pub moe: V4MoeFfn<B>,
    pub smolgen_proj: Option<Linear<B>>,
}

impl<B: Backend> V4MoeTransformerBlock<B> {
    pub fn new(cfg: &V4MoeConfig, device: &B::Device) -> Result<Self, String> {
        cfg.validate()?;
        let base = &cfg.base;
        let d = base.d_model;
        let smolgen_proj = if base.has_smolgen {
            Some(zero_init_linear(d, 2 * base.n_heads, device))
        } else {
            None
        };
        let mut moe = V4MoeFfn::new(cfg, device)?;
        // Eagerly materialize MoE Linear params so .clone() never diverges on lazy RNG.
        moe.router = Linear {
            weight: Param::initialized(moe.router.weight.id, moe.router.weight.val()),
            bias: moe
                .router
                .bias
                .map(|b| Param::initialized(b.id, b.val())),
        };
        moe.shared = V4MoeExpertBurn {
            gate_up: Linear {
                weight: Param::initialized(
                    moe.shared.gate_up.weight.id,
                    moe.shared.gate_up.weight.val(),
                ),
                bias: None,
            },
            down: Linear {
                weight: Param::initialized(moe.shared.down.weight.id, moe.shared.down.weight.val()),
                bias: None,
            },
        };
        for e in &mut moe.routed {
            e.gate_up.weight = Param::initialized(e.gate_up.weight.id, e.gate_up.weight.val());
            e.down.weight = Param::initialized(e.down.weight.id, e.down.weight.val());
        }
        Ok(Self {
            norm1: V4RmsNorm::new(d, device),
            qkv: init_linear_eager(LinearConfig::new(d, 3 * d).with_bias(false), device),
            o_proj: init_linear_eager(LinearConfig::new(d, d).with_bias(false), device),
            norm2: V4RmsNorm::new(d, device),
            moe,
            smolgen_proj,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn smolgen_pair_bias_factorized(
        &self,
        h0: Tensor<B, 2>,
        n: usize,
        n_heads: usize,
        indicator: &Tensor<B, 3>,
        w1_l: Tensor<B, 3>,
        w2_l: Tensor<B, 3>,
    ) -> Tensor<B, 4> {
        let [b, _] = h0.dims();
        let [_, _, pb] = indicator.dims();
        let sg = self
            .smolgen_proj
            .as_ref()
            .expect("smolgen_proj must exist for factorized Smolgen forward");
        let ab = sg.forward(h0);
        let alpha = ab
            .clone()
            .slice([0..b, 0..n_heads])
            .reshape([b, n_heads, 1]);
        let beta = ab
            .slice([0..b, n_heads..2 * n_heads])
            .reshape([b, n_heads, 1]);
        let g1 = alpha.tanh() * 0.5 + 1.0;
        let g2 = beta.tanh() * 0.5;
        let w_eff = w1_l * g1 + w2_l * g2;

        if n == 1 {
            (w_eff * indicator.clone())
                .sum_dim(2)
                .reshape([b, n_heads, 1, 1])
        } else if n_heads == 1 {
            (indicator.clone() * w_eff)
                .sum_dim(2)
                .reshape([b, 1, n, n])
        } else if pb == 1 {
            (w_eff * indicator.clone().swap_dims(1, 2)).reshape([b, n_heads, n, n])
        } else {
            indicator
                .clone()
                .matmul(w_eff.swap_dims(1, 2))
                .swap_dims(1, 2)
                .reshape([b, n_heads, n, n])
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_eff_pair_bias(
        &self,
        x: Tensor<B, 3>,
        entity_mask: &Tensor<B, 2>,
        n_heads: usize,
        eff_pair_bias: Tensor<B, 4>,
        pad_penalty: Tensor<B, 4>,
        film_layer: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, Tensor<B, 1>) {
        let [b, n, d] = x.dims();
        let head_dim = d / n_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let bh = b * n_heads;

        // 1. Pre-RMSNorm (+ optional Goal-FiLM) -> PairBias Self-Attention
        let mut h = self.norm1.forward(x.clone());
        if let Some(ref fl) = film_layer {
            let fg = fl.clone().slice([0..b, 0..d]).reshape([b, 1, d]);
            let fb = fl.clone().slice([0..b, d..2 * d]).reshape([b, 1, d]);
            h = (fg + 1.0) * h + fb;
        }

        let [q_raw, k_raw, v_raw] = linear_split_3d_fp32::<B, 3>(&self.qkv, h, d);

        #[cfg(feature = "gpu-cuda")]
        let ctx = {
            let flash_res = if q_raw.dtype() == DType::F32 {
                crate::v4_cuda_kernels::try_fused_flash_pair_attn_bnhd(
                    q_raw,
                    k_raw,
                    v_raw,
                    Some(eff_pair_bias.reshape([bh, n, n])),
                    pad_penalty.reshape([b, n]),
                    scale,
                    n_heads,
                )
            } else {
                Err((
                    q_raw,
                    k_raw,
                    v_raw,
                    Some(eff_pair_bias.reshape([bh, n, n])),
                    pad_penalty.reshape([b, n]),
                ))
            };
            match flash_res {
                Ok(out) => out,
                Err((q_raw, k_raw, v_raw, pb_opt, pad_2d)) => {
                    let q = q_raw
                        .reshape([b, n, n_heads, head_dim])
                        .swap_dims(1, 2)
                        .reshape([bh, n, head_dim]);
                    let k_t = k_raw
                        .reshape([b, n, n_heads, head_dim])
                        .swap_dims(1, 2)
                        .reshape([bh, n, head_dim])
                        .swap_dims(1, 2);
                    let v = v_raw
                        .reshape([b, n, n_heads, head_dim])
                        .swap_dims(1, 2)
                        .reshape([bh, n, head_dim]);
                    let qk = q.matmul(k_t);
                    let pb = pb_opt.unwrap();
                    let attn = match crate::v4_cuda_kernels::try_fused_scale_bias_mask_softmax(
                        qk,
                        pb,
                        pad_2d,
                        scale,
                        n_heads * n,
                    ) {
                        Ok(p) => p,
                        Err((qk, pb, pad)) => {
                            let scores = qk.reshape([b, n_heads, n, n]) * scale
                                + pb.reshape([b, n_heads, n, n])
                                + pad.reshape([b, 1, 1, n]);
                            softmax(scores, 3).reshape([bh, n, n])
                        }
                    };
                    attn.matmul(v)
                        .reshape([b, n_heads, n, head_dim])
                        .swap_dims(1, 2)
                        .reshape([b, n, d])
                }
            }
        };
        #[cfg(not(feature = "gpu-cuda"))]
        let ctx = {
            let q = q_raw
                .reshape([b, n, n_heads, head_dim])
                .swap_dims(1, 2)
                .reshape([bh, n, head_dim]);
            let k_t = k_raw
                .reshape([b, n, n_heads, head_dim])
                .swap_dims(1, 2)
                .reshape([bh, n, head_dim])
                .swap_dims(1, 2);
            let v = v_raw
                .reshape([b, n, n_heads, head_dim])
                .swap_dims(1, 2)
                .reshape([bh, n, head_dim]);
            let qk = q.matmul(k_t);
            let scores = qk.reshape([b, n_heads, n, n]) * scale + eff_pair_bias + pad_penalty;
            let attn = softmax(scores, 3).reshape([bh, n, n]);
            attn.matmul(v)
                .reshape([b, n_heads, n, head_dim])
                .swap_dims(1, 2)
                .reshape([b, n, d])
        };

        let x = x + linear_forward_3d(&self.o_proj, ctx, false, false);

        // 2. Pre-RMSNorm (+ optional Goal-FiLM) -> Zero-host-sync Sparse MoE FFN
        let mut h2 = self.norm2.forward(x.clone());
        if let Some(fl) = film_layer {
            let fg = fl.clone().slice([0..b, 2 * d..3 * d]).reshape([b, 1, d]);
            let fb = fl.slice([0..b, 3 * d..4 * d]).reshape([b, 1, d]);
            h2 = (fg + 1.0) * h2 + fb;
        }
        let (ffn_out, counts_dev) = self.moe.forward_device(h2, Some(entity_mask));
        (x + ffn_out, counts_dev)
    }
}

/// End-to-end Burn 0.21 GPU/NdArray Sparse MoE Transformer (`V4Model` encoder, FiLM,
/// PairBias/Smolgen attention, value head, policy/Q cross-attention head, and per-layer
/// zero-host-sync [`V4MoeFfn`]). Works seamlessly with [`crate::V4FusedAdamW`].
#[derive(Module, Debug)]
pub struct V4MoeModel<B: Backend> {
    #[module(skip)]
    pub config: V4MoeConfig,

    pub enc_linear: Linear<B>,
    pub film_proj: Option<Linear<B>>,
    pub pair_table: Param<Tensor<B, 3>>,
    pub pair_table_dyn: Option<Param<Tensor<B, 3>>>,
    pub(crate) tactical_pair_lut: Option<Tensor<B, 2>>,
    pub layers: Vec<V4MoeTransformerBlock<B>>,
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

    /// Training-only per-entity survival auxiliary head (`d_model -> 3`). Excluded from `.cbin` v6.
    pub survival_head: Linear<B>,
}

impl<B: Backend> V4MoeModel<B> {
    pub fn new(config: V4MoeConfig, device: &B::Device) -> Result<Self, String> {
        config.validate()?;
        let base = &config.base;
        let d = base.d_model;
        let d_pol = base.d_pol;

        let film_proj = if base.goal_dim > 0 {
            Some(zero_init_linear(base.goal_dim, base.film_out_dim(), device))
        } else {
            None
        };
        let pair_table = Param::from_tensor(Tensor::zeros(
            [base.n_layers, base.n_heads, base.pair_buckets],
            device,
        ));
        let pair_table_dyn = if base.has_smolgen {
            Some(Param::from_tensor(Tensor::zeros(
                [base.n_layers, base.n_heads, base.pair_buckets],
                device,
            )))
        } else {
            None
        };
        let tactical_pair_lut =
            (base.pair_buckets == PAIR_BUCKETS_TACTICAL).then(|| build_tactical_pair_lut(device));

        let mut layers = Vec::with_capacity(base.n_layers);
        for _ in 0..base.n_layers {
            layers.push(V4MoeTransformerBlock::new(&config, device)?);
        }

        Ok(Self {
            config,
            enc_linear: init_linear_eager(
                LinearConfig::new(base.entity_dim, d).with_bias(false),
                device,
            ),
            film_proj,
            pair_table,
            pair_table_dyn,
            tactical_pair_lut,
            layers,
            final_norm: V4RmsNorm::new(d, device),
            val_fc1: init_linear_eager(LinearConfig::new(d, d), device),
            val_fc2: init_linear_eager(LinearConfig::new(d, base.val_out_dim()), device),
            act_proj: init_linear_eager(LinearConfig::new(base.action_dim, d_pol), device),
            actor_proj: init_linear_eager(LinearConfig::new(d, d_pol).with_bias(false), device),
            target_proj: init_linear_eager(LinearConfig::new(d, d_pol).with_bias(false), device),
            pol_k: init_linear_eager(LinearConfig::new(d, d_pol).with_bias(false), device),
            pol_v: init_linear_eager(LinearConfig::new(d, d_pol).with_bias(false), device),
            pol_o: init_linear_eager(LinearConfig::new(d_pol, d_pol), device),
            pol_fc1: init_linear_eager(LinearConfig::new(d_pol, d_pol), device),
            pol_fc2: init_linear_eager(LinearConfig::new(d_pol, 2), device),
            survival_head: init_linear_eager(LinearConfig::new(d, 3), device),
        })
    }

    fn build_pair_indicator(&self, pair_codes: Tensor<B, 3, Int>) -> Tensor<B, 2> {
        let [b, n, _] = pair_codes.dims();
        let pb = self.config.base.pair_buckets;
        let bnn = b * n * n;
        let device = pair_codes.device();
        let flat_codes = pair_codes.reshape([bnn]);

        if pb == PAIR_BUCKETS_TACTICAL {
            let c = flat_codes.clamp(0, (PairBiasSpec::JOINT_COUNT - 1) as i32);
            self.tactical_pair_lut
                .as_ref()
                .expect("tactical_pair_lut must exist for PAIR_BUCKETS_TACTICAL")
                .clone()
                .select(0, c)
        } else {
            let c = flat_codes.clamp(0, (pb - 1) as i32);
            let r_pb = Tensor::<B, 1, Int>::arange(0..pb as i64, &device).reshape([1, pb]);
            c.reshape([bnn, 1]).equal(r_pb).float()
        }
    }

    fn gather_static_pair_biases(&self, pair_codes: Tensor<B, 3, Int>) -> Tensor<B, 5> {
        let [b, n, _] = pair_codes.dims();
        let base = &self.config.base;
        let l = base.n_layers;
        let h = base.n_heads;
        let pb = base.pair_buckets;
        let lh = l * h;
        let bnn = b * n * n;
        let device = pair_codes.device();

        let indicator = self.build_pair_indicator(pair_codes);
        let g = choose_split_k_groups(b, bnn);
        let pt1_t = self.pair_table.val().reshape([lh, pb]).swap_dims(0, 1);
        let pad_lh = lh.div_ceil(16) * 16;

        let split_matmul = |ind: Tensor<B, 2>, w: Tensor<B, 2>, cols: usize| {
            if g >= 2 {
                ind.reshape([g, bnn / g, pb])
                    .matmul(w.unsqueeze::<3>())
                    .reshape([bnn, cols])
            } else {
                ind.matmul(w)
            }
        };

        let out_flat = if pad_lh > lh {
            let zeros = Tensor::<B, 2>::zeros([pb, pad_lh - lh], &device);
            let pt_padded = Tensor::cat(vec![pt1_t, zeros], 1);
            split_matmul(indicator, pt_padded, pad_lh).slice([0..bnn, 0..lh])
        } else {
            split_matmul(indicator, pt1_t, lh)
        };
        out_flat
            .reshape([b, n, n, l, h])
            .permute([3, 0, 4, 1, 2])
    }

    /// 100% device-resident Sparse MoE Transformer trunk returning
    /// `(tokens: [B, N, d_model], layer_counts: Vec<Tensor<B, 1>>)` with **zero host syncs**.
    ///
    /// Each `layer_counts[l]` has shape `[K]` (untracked exact integer counts in FP32) and can be
    /// accumulated on GPU across `N` steps before calling [`Self::apply_routing_bias_updates_device`].
    pub fn forward_trunk_with_counts(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 1>>) {
        let [b, n, _] = entities.dims();
        let base = &self.config.base;
        let d = base.d_model;
        let n_heads = base.n_heads;
        let pb = base.pair_buckets;

        let mut x = linear_forward_3d(&self.enc_linear, entities, false, false);
        let pad_penalty = ((entity_mask.clone().neg() + 1.0) * (-1e9f32)).reshape([b, 1, 1, n]);
        let all_film = match (&self.film_proj, goal) {
            (Some(fp), Some(g)) => Some(fp.forward(g)),
            _ => None,
        };

        let mut layer_counts = Vec::with_capacity(self.layers.len());

        if let Some(ref pt_dyn) = self.pair_table_dyn {
            let indicator = self.build_pair_indicator(pair_codes).reshape([b, n * n, pb]);
            let pt1 = self.pair_table.val();
            let pt2 = pt_dyn.val();
            for (l_idx, layer) in self.layers.iter().enumerate() {
                let w1_l = pt1.clone().slice([l_idx..(l_idx + 1), 0..n_heads, 0..pb]);
                let w2_l = pt2.clone().slice([l_idx..(l_idx + 1), 0..n_heads, 0..pb]);
                let h0 = x.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
                let eff_pb =
                    layer.smolgen_pair_bias_factorized(h0, n, n_heads, &indicator, w1_l, w2_l);
                let film_l = all_film.as_ref().map(|f| {
                    let start = l_idx * 4 * d;
                    f.clone().slice([0..b, start..(start + 4 * d)])
                });
                let (next_x, cnt) = layer.forward_with_eff_pair_bias(
                    x,
                    &entity_mask,
                    n_heads,
                    eff_pb,
                    pad_penalty.clone(),
                    film_l,
                );
                x = next_x;
                layer_counts.push(cnt);
            }
        } else {
            let all_pb = self.gather_static_pair_biases(pair_codes);
            for (l_idx, layer) in self.layers.iter().enumerate() {
                let pb_l = all_pb
                    .clone()
                    .slice([l_idx..(l_idx + 1), 0..b, 0..n_heads, 0..n, 0..n])
                    .reshape([b, n_heads, n, n]);
                let film_l = all_film.as_ref().map(|f| {
                    let start = l_idx * 4 * d;
                    f.clone().slice([0..b, start..(start + 4 * d)])
                });
                let (next_x, cnt) = layer.forward_with_eff_pair_bias(
                    x,
                    &entity_mask,
                    n_heads,
                    pb_l,
                    pad_penalty.clone(),
                    film_l,
                );
                x = next_x;
                layer_counts.push(cnt);
            }
        }

        (self.final_norm.forward(x), layer_counts)
    }

    pub fn forward_survival(&self, tokens: Tensor<B, 3>) -> Tensor<B, 3> {
        linear_forward_3d(&self.survival_head, tokens, false, false)
    }

    pub fn forward_value(&self, tokens: &Tensor<B, 3>) -> V4ValueOutput<B> {
        let [b, _, d] = tokens.dims();
        let base = &self.config.base;
        let h0 = tokens.clone().slice([0..b, 0..1, 0..d]).reshape([b, d]);
        let h = silu(self.val_fc1.forward(h0));
        let raw = self.val_fc2.forward(h);

        let hl_bins = base.hl_bins;
        let aux_p = base.aux_probs;
        let aux_s = base.aux_scalars;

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
        let base = &self.config.base;
        let d_pol = base.d_pol;
        let n_pol_heads = base.n_pol_heads;
        let pol_head_dim = base.pol_head_dim();
        let device = tokens.device();

        let n_range = Tensor::<B, 1, Int>::arange(0..n as i64, &device).reshape([1, 1, n]);
        let actor_oh = actor_idx.reshape([b, a, 1]).equal(n_range.clone()).float();
        let target_oh = target_idx.reshape([b, a, 1]).equal(n_range).float();

        let [actor_e, target_e, pol_k_raw, pol_v_raw] = linear_multi_3d_fp32(
            [&self.actor_proj, &self.target_proj, &self.pol_k, &self.pol_v],
            tokens.clone(),
        );
        let g_actor = actor_oh.matmul(actor_e);
        let g_target = target_oh.matmul(target_e);

        let q_a = linear_forward_3d(&self.act_proj, actions, false, false) + g_actor + g_target;

        let bh = b * n_pol_heads;
        let k_t = pol_k_raw
            .reshape([b, n, n_pol_heads, pol_head_dim])
            .swap_dims(1, 2)
            .reshape([bh, n, pol_head_dim])
            .swap_dims(1, 2);
        let v = pol_v_raw
            .reshape([b, n, n_pol_heads, pol_head_dim])
            .swap_dims(1, 2)
            .reshape([bh, n, pol_head_dim]);
        let q_h = q_a
            .clone()
            .reshape([b, a, n_pol_heads, pol_head_dim])
            .swap_dims(1, 2)
            .reshape([bh, a, pol_head_dim]);

        let scale = 1.0f32 / (pol_head_dim as f32).sqrt();
        let pad_penalty_2d = (entity_mask.clone().neg() + 1.0) * (-1e9f32);
        let qk = q_h.matmul(k_t);

        #[cfg(feature = "gpu-cuda")]
        let attn = if qk.dtype() == DType::F32 {
            match crate::v4_cuda_kernels::try_fused_scale_mask_softmax(
                qk,
                pad_penalty_2d,
                scale,
                n_pol_heads * a,
            ) {
                Ok(p) => p,
                Err((qk, pad)) => {
                    let scores =
                        qk.reshape([b, n_pol_heads, a, n]) * scale + pad.reshape([b, 1, 1, n]);
                    softmax(scores, 3).reshape([bh, a, n])
                }
            }
        } else {
            let scores = qk.reshape([b, n_pol_heads, a, n]) * scale
                + pad_penalty_2d.reshape([b, 1, 1, n]);
            softmax(scores, 3).reshape([bh, a, n])
        };
        #[cfg(not(feature = "gpu-cuda"))]
        let attn = {
            let scores = qk.reshape([b, n_pol_heads, a, n]) * scale
                + pad_penalty_2d.reshape([b, 1, 1, n]);
            softmax(scores, 3).reshape([bh, a, n])
        };

        let ctx = attn
            .matmul(v)
            .reshape([b, n_pol_heads, a, pol_head_dim])
            .swap_dims(1, 2)
            .reshape([b, a, d_pol]);

        let res = q_a + linear_forward_3d(&self.pol_o, ctx, false, false);
        let h = silu(linear_forward_3d(&self.pol_fc1, res, false, false));
        let out = linear_forward_3d(&self.pol_fc2, h, false, false);

        let policy_logits = out.clone().slice([0..b, 0..a, 0..1]).reshape([b, a]);
        let sibling_q = out.slice([0..b, 0..a, 1..2]).reshape([b, a]);
        V4PolicyQOutput {
            policy_logits,
            sibling_q,
        }
    }

    /// Full zero-host-sync forward pass returning `(V4Output<B>, layer_counts: Vec<Tensor<B, 1>>)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_counts(
        &self,
        entities: Tensor<B, 3>,
        entity_mask: Tensor<B, 2>,
        pair_codes: Tensor<B, 3, Int>,
        goal: Option<Tensor<B, 2>>,
        actions: Tensor<B, 3>,
        actor_idx: Tensor<B, 2, Int>,
        target_idx: Tensor<B, 2, Int>,
    ) -> (V4Output<B>, Vec<Tensor<B, 1>>) {
        let (tokens, layer_counts) =
            self.forward_trunk_with_counts(entities, entity_mask.clone(), pair_codes, goal);
        let value = self.forward_value(&tokens);
        let policy_q = self.forward_policy_q(&tokens, &entity_mask, actions, actor_idx, target_idx);
        (
            V4Output {
                tokens,
                value,
                policy_q,
            },
            layer_counts,
        )
    }

    /// Applies DeepSeek-V3 aux-loss-free load-balancing bias updates across all layers from
    /// accumulated device-resident `[K]` count tensors using ONE batched `Transaction` sync.
    pub fn apply_routing_bias_updates_device(&mut self, layer_counts: &[Tensor<B, 1>]) {
        assert_eq!(
            layer_counts.len(),
            self.layers.len(),
            "layer_counts len mismatch"
        );
        let mut tx = Transaction::<B>::default();
        for c in layer_counts {
            tx = tx.register(c.clone().set_require_grad(false));
        }
        let datas = tx.execute();
        for (layer, data) in self.layers.iter_mut().zip(datas) {
            let counts_u64: Vec<u64> = data
                .to_vec::<f32>()
                .expect("layer_counts to_vec::<f32>")
                .into_iter()
                .map(|v| v.max(0.0).round() as u64)
                .collect();
            layer.moe.apply_routing_bias_update(&counts_u64);
        }
    }

    /// Applies DeepSeek-V3 aux-loss-free load-balancing bias updates from host count slices.
    pub fn apply_routing_bias_updates(&mut self, layer_counts: &[&[u64]]) {
        assert_eq!(layer_counts.len(), self.layers.len());
        for (layer, &counts) in self.layers.iter_mut().zip(layer_counts.iter()) {
            layer.moe.apply_routing_bias_update(counts);
        }
    }

    /// Exports the entire Burn `V4MoeModel<B>` into a zero-alloc FP32 [`CpuV4MoeNet`] using ONE
    /// single batched `Transaction` (zero per-tensor GPU->CPU sync stalls).
    pub fn to_cpu_moe_net(&self) -> CpuV4MoeNet {
        let base = &self.config.base;
        let trunk_layout = V4MoeTrunkLayout::compute(base);

        let mut tx = Transaction::<B>::default().register(self.enc_linear.weight.val());
        let mut trunk_tensors = 1usize;
        if let Some(ref fp) = self.film_proj {
            tx = register_linear(tx, fp);
            trunk_tensors += 2;
        }
        tx = tx.register(self.pair_table.val());
        trunk_tensors += 1;
        for layer in &self.layers {
            tx = tx
                .register(layer.norm1.gamma.val())
                .register(layer.qkv.weight.val())
                .register(layer.o_proj.weight.val())
                .register(layer.norm2.gamma.val());
            trunk_tensors += 4;
        }
        tx = tx.register(self.final_norm.gamma.val());
        tx = register_linear(tx, &self.val_fc1);
        tx = register_linear(tx, &self.val_fc2);
        tx = register_linear(tx, &self.act_proj);
        tx = tx
            .register(self.actor_proj.weight.val())
            .register(self.target_proj.weight.val())
            .register(self.pol_k.weight.val())
            .register(self.pol_v.weight.val());
        tx = register_linear(tx, &self.pol_o);
        tx = register_linear(tx, &self.pol_fc1);
        tx = register_linear(tx, &self.pol_fc2);
        trunk_tensors += 1 + 2 + 2 + 2 + 4 + 2 + 2 + 2;

        if base.has_smolgen {
            tx = tx.register(self.pair_table_dyn.as_ref().expect("pair_table_dyn").val());
            trunk_tensors += 1;
            for layer in &self.layers {
                tx = register_linear(tx, layer.smolgen_proj.as_ref().expect("smolgen_proj"));
                trunk_tensors += 2;
            }
        }

        // Register all per-layer MoE FFN parameters in the exact same batched Transaction!
        for layer in &self.layers {
            tx = layer.moe.register_in_tx(tx);
        }

        let mut datas = tx.execute().into_iter();
        let mut trunk_weights = Vec::with_capacity(trunk_layout.total_trunk_params);
        for _ in 0..trunk_tensors {
            let d = datas
                .next()
                .expect("missing trunk tensor in V4MoeModel transaction")
                .convert::<f32>();
            trunk_weights.extend_from_slice(d.as_slice::<f32>().expect("f32"));
        }
        assert_eq!(
            trunk_weights.len(),
            trunk_layout.total_trunk_params,
            "V4MoeModel trunk weight count mismatch"
        );

        let mut next_vec = || -> Vec<f32> {
            datas
                .next()
                .expect("missing MoE tensor in V4MoeModel transaction")
                .to_vec::<f32>()
                .expect("f32")
        };

        let mut layer_ffns = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let m = &layer.moe;
            let router_w = next_vec();
            let router_bias = next_vec();
            let shared_gu = next_vec();
            let shared_dn = next_vec();
            let mut routed_vecs = Vec::with_capacity(m.num_routed_experts);
            for _ in 0..m.num_routed_experts {
                routed_vecs.push((next_vec(), next_vec()));
            }
            let routed_refs: Vec<(&[f32], &[f32])> = routed_vecs
                .iter()
                .map(|(gu, dn)| (gu.as_slice(), dn.as_slice()))
                .collect();
            layer_ffns.push(
                CpuV4MoeFfn::from_parts(
                    m.d_model,
                    m.num_routed_experts,
                    m.top_k,
                    m.shared_d_ff,
                    m.expert_d_ff,
                    m.bias_update_rate,
                    &router_w,
                    &router_bias,
                    &m.routing_bias,
                    (&shared_gu, &shared_dn),
                    &routed_refs,
                )
                .expect("valid V4MoeFfn export"),
            );
        }

        CpuV4MoeNet::from_parts(self.config, trunk_weights, layer_ffns)
            .expect("valid CpuV4MoeNet export")
    }

    /// Exports this Burn `V4MoeModel<B>` directly to a quantized `W8/u7` [`CpuV4VnniMoeNet`].
    pub fn to_cpu_vnni_moe_net(&self) -> CpuV4VnniMoeNet {
        self.to_cpu_moe_net().to_vnni()
    }

    /// Saves this Burn `V4MoeModel<B>` straight to a `.cbin` v6 (`CORTEXM6`) full-model checkpoint.
    pub fn save_cbin_v6(&self, path: impl AsRef<Path>) -> io::Result<()> {
        self.to_cpu_moe_net().save_cbin_v6(path)
    }

    /// Constructs a fresh `V4MoeModel<B>` on `device` initialized from a [`CpuV4MoeNet`].
    pub fn from_cpu_moe_net(cpu: &CpuV4MoeNet, device: &B::Device) -> Self {
        Self::new(*cpu.config(), device)
            .expect("valid CpuV4MoeNet config")
            .load_from_cpu_moe_net(cpu, device)
            .expect("matching CpuV4MoeNet config")
    }

    /// Loads all trunk, head, and per-layer MoE weights + `routing_bias` from a [`CpuV4MoeNet`]
    /// while preserving existing `ParamId`s.
    pub fn load_from_cpu_moe_net(
        &self,
        cpu: &CpuV4MoeNet,
        device: &B::Device,
    ) -> Result<Self, String> {
        if *cpu.config() != self.config {
            return Err(format!(
                "V4MoeModel config mismatch: cpu={:?}, model={:?}",
                cpu.config(),
                self.config
            ));
        }
        let flat = cpu.trunk_weights();
        let mut cursor = 0usize;

        let enc_linear = load_linear_nobias(&self.enc_linear, flat, &mut cursor, device);
        let film_proj = self
            .film_proj
            .as_ref()
            .map(|fp| load_linear(fp, flat, &mut cursor, device));
        let pair_table = load_param_cursor(&self.pair_table, flat, &mut cursor, device);

        let mut layers: Vec<V4MoeTransformerBlock<B>> = self
            .layers
            .iter()
            .enumerate()
            .map(|(l_idx, l)| V4MoeTransformerBlock {
                norm1: load_rmsnorm(&l.norm1, flat, &mut cursor, device),
                qkv: load_linear_nobias(&l.qkv, flat, &mut cursor, device),
                o_proj: load_linear_nobias(&l.o_proj, flat, &mut cursor, device),
                norm2: load_rmsnorm(&l.norm2, flat, &mut cursor, device),
                moe: l.moe.load_from_cpu_ffn(cpu.layer_ffn(l_idx), device),
                smolgen_proj: l.smolgen_proj.clone(),
            })
            .collect();

        let final_norm = load_rmsnorm(&self.final_norm, flat, &mut cursor, device);
        let val_fc1 = load_linear(&self.val_fc1, flat, &mut cursor, device);
        let val_fc2 = load_linear(&self.val_fc2, flat, &mut cursor, device);
        let act_proj = load_linear(&self.act_proj, flat, &mut cursor, device);
        let actor_proj = load_linear_nobias(&self.actor_proj, flat, &mut cursor, device);
        let target_proj = load_linear_nobias(&self.target_proj, flat, &mut cursor, device);
        let pol_k = load_linear_nobias(&self.pol_k, flat, &mut cursor, device);
        let pol_v = load_linear_nobias(&self.pol_v, flat, &mut cursor, device);
        let pol_o = load_linear(&self.pol_o, flat, &mut cursor, device);
        let pol_fc1 = load_linear(&self.pol_fc1, flat, &mut cursor, device);
        let pol_fc2 = load_linear(&self.pol_fc2, flat, &mut cursor, device);

        let pair_table_dyn = self
            .pair_table_dyn
            .as_ref()
            .map(|ptd| load_param_cursor(ptd, flat, &mut cursor, device));

        if self.config.base.has_smolgen {
            for (dst_l, src_l) in layers.iter_mut().zip(self.layers.iter()) {
                let sg = src_l.smolgen_proj.as_ref().expect("smolgen_proj");
                dst_l.smolgen_proj = Some(load_linear(sg, flat, &mut cursor, device));
            }
        }

        if cursor != flat.len() {
            return Err(format!(
                "V4MoeModel loader consumed {cursor} floats, expected {}",
                flat.len()
            ));
        }

        Ok(Self {
            config: self.config,
            enc_linear,
            film_proj,
            pair_table,
            pair_table_dyn,
            tactical_pair_lut: self
                .tactical_pair_lut
                .as_ref()
                .map(|lut| lut.clone().to_device(device)),
            layers,
            final_norm,
            val_fc1,
            val_fc2,
            act_proj,
            actor_proj,
            target_proj,
            pol_k,
            pol_v,
            pol_o,
            pol_fc1,
            pol_fc2,
            survival_head: self.survival_head.clone(),
        })
    }
}

#[cfg(all(test, any(feature = "burn-ndarray", feature = "gpu-cuda")))]
mod tests {
    use super::*;
    use crate::v4_config::V4Config;
    use crate::v4_moe::CpuV4MoeScratch;
    use burn_core::tensor::backend::AutodiffBackend;
    use cortex_env::SplitMix64;

    fn assert_grad_nonzero_finite(name: &str, data: &[f32]) {
        assert!(
            data.iter().all(|v| v.is_finite()),
            "{name} grad has non-finite values"
        );
        let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            max_abs > 1e-7,
            "{name} grad is unexpectedly zero (max_abs={max_abs})"
        );
    }

    fn verify_moe_parity_and_grads<B: AutodiffBackend>(
        device: &B::Device,
        fwd_tol: f32,
        backend_name: &str,
    ) {
        // 1. Standard tactical 192x3 MoE (K=8, top_k=2, shared=128, expert=128) with skewed bias + mask
        let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
        let mut moe = V4MoeFfn::<B>::new(&cfg, device).expect("init burn moe");
        for (i, b) in moe.routing_bias_mut().iter_mut().enumerate() {
            *b = (i as f32 - 3.5) * 0.04;
        }

        let b = 2usize;
        let n = 16usize;
        let t = b * n;
        let d = cfg.base.d_model;
        let mut rng = SplitMix64::new(25_25_01);
        let x_vec: Vec<f32> = (0..t * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let mut mask_vec = vec![1.0f32; t];
        mask_vec[n - 1] = 0.0;
        mask_vec[t - 1] = 0.0;
        mask_vec[t - 2] = 0.0;

        let x_t = Tensor::<B, 3>::from_data(TensorData::new(x_vec.clone(), [b, n, d]), device)
            .require_grad();
        let mask_t =
            Tensor::<B, 2>::from_data(TensorData::new(mask_vec.clone(), [b, n]), device);

        let (y_burn, counts_dev) = moe.forward_device(x_t.clone(), Some(&mask_t));
        let y_burn_vec = y_burn
            .clone()
            .into_data()
            .to_vec::<f32>()
            .expect("y_burn to_vec");
        let counts_burn: Vec<u64> = counts_dev
            .clone()
            .into_data()
            .to_vec::<f32>()
            .expect("counts_dev to_vec")
            .into_iter()
            .map(|v| v.round() as u64)
            .collect();

        let cpu = moe.to_cpu_moe_ffn();
        let mut sc = CpuV4MoeScratch::for_config(&cfg, t);
        let mut y_cpu = vec![0.0f32; t * d];
        let mut counts_cpu = vec![0u64; 8];
        cpu.forward(
            &x_vec,
            Some(&mask_vec),
            &mut y_cpu,
            Some(&mut counts_cpu),
            &mut sc,
        );

        assert_eq!(
            counts_burn, counts_cpu,
            "{backend_name}: Burn vs CPU routing counts mismatch"
        );
        let valid_tokens = mask_vec.iter().filter(|&&m| m > 0.0).count() as u64;
        assert_eq!(counts_burn.iter().sum::<u64>(), valid_tokens * 2);

        let max_err = y_burn_vec
            .iter()
            .zip(y_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < fwd_tol,
            "{backend_name}: V4MoeFfn vs CpuV4MoeFfn max_err={max_err} (tol={fwd_tol})"
        );

        // 2. Autodiff gradient check: router, shared, selected routed experts, and input x
        let weights_loss: Vec<f32> = (0..t * d)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let w_loss = Tensor::<B, 3>::from_data(TensorData::new(weights_loss, [b, n, d]), device);
        let loss = (y_burn * w_loss).sum();
        let grads = loss.backward();

        let rw_g = moe
            .router
            .weight
            .grad(&grads)
            .expect("router.weight grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let rb_g = moe
            .router
            .bias
            .as_ref()
            .unwrap()
            .grad(&grads)
            .expect("router.bias grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let sg_g = moe
            .shared
            .gate_up
            .weight
            .grad(&grads)
            .expect("shared.gate_up grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let sd_g = moe
            .shared
            .down
            .weight
            .grad(&grads)
            .expect("shared.down grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();
        let x_g = x_t
            .grad(&grads)
            .expect("input x grad")
            .into_data()
            .to_vec::<f32>()
            .unwrap();

        assert_grad_nonzero_finite("router.weight", &rw_g);
        assert_grad_nonzero_finite("router.bias", &rb_g);
        assert_grad_nonzero_finite("shared.gate_up", &sg_g);
        assert_grad_nonzero_finite("shared.down", &sd_g);
        assert_grad_nonzero_finite("input x", &x_g);

        let mut selected_checked = 0usize;
        for (e, &cnt) in counts_burn.iter().enumerate() {
            let gu_g = moe.routed[e]
                .gate_up
                .weight
                .grad(&grads)
                .expect("routed expert gate_up grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let dn_g = moe.routed[e]
                .down
                .weight
                .grad(&grads)
                .expect("routed expert down grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            if cnt > 0 {
                assert_grad_nonzero_finite(&format!("routed[{e}].gate_up"), &gu_g);
                assert_grad_nonzero_finite(&format!("routed[{e}].down"), &dn_g);
                selected_checked += 1;
            } else {
                let max_gu = gu_g.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let max_dn = dn_g.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                assert!(
                    max_gu < 1e-6 && max_dn < 1e-6,
                    "{backend_name}: unselected routed[{e}] must have ~0 grad, got gu={max_gu}, dn={max_dn}"
                );
            }
        }
        assert!(selected_checked >= 2, "expected >= 2 active routed experts");

        // 3. Exact tie-breaking test (all-zero router & zero bias -> every expert ties at 0.5 -> must pick 0..top_k)
        //    Also exercises shared_d_ff (128) != expert_d_ff (64), zero-bias path, and top_k=1 / top_k=2.
        for &tk in &[1usize, 2usize] {
            let tie_cfg = V4Config::tactical_192x3().with_moe(8, tk, 128, 64);
            let mut tie_moe = V4MoeFfn::<B>::new(&tie_cfg, device).expect("init tie moe");
            tie_moe.router.weight = burn_core::module::Param::from_tensor(
                Tensor::<B, 2>::zeros([d, 8], device),
            );
            tie_moe.router.bias = Some(burn_core::module::Param::from_tensor(
                Tensor::<B, 1>::zeros([8], device),
            ));
            let x_tie =
                Tensor::<B, 3>::from_data(TensorData::new(x_vec.clone(), [b, n, d]), device);
            let (y_tie, c_tie) = tie_moe.forward(x_tie, Some(&mask_t));
            let mut expected_tie_counts = vec![0u64; 8];
            expected_tie_counts[..tk].fill(valid_tokens);
            assert_eq!(
                c_tie, expected_tie_counts,
                "{backend_name}: exact smaller-index tie-break failed for top_k={tk}"
            );

            let cpu_tie = tie_moe.to_cpu_moe_ffn();
            let mut sc_tie = CpuV4MoeScratch::for_config(&tie_cfg, t);
            let mut y_cpu_tie = vec![0.0f32; t * d];
            let mut c_cpu_tie = vec![0u64; 8];
            cpu_tie.forward(
                &x_vec,
                Some(&mask_vec),
                &mut y_cpu_tie,
                Some(&mut c_cpu_tie),
                &mut sc_tie,
            );
            assert_eq!(c_tie, c_cpu_tie);
            let y_tie_vec = y_tie.into_data().to_vec::<f32>().unwrap();
            let tie_err = y_tie_vec
                .iter()
                .zip(y_cpu_tie.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                tie_err < fwd_tol,
                "{backend_name}: tie/diff-shared-ff parity err={tie_err} (top_k={tk})"
            );
        }

        // 4. Device-resident multi-step count accumulation + apply_routing_bias_update_device
        let mut moe_host_upd = V4MoeFfn::<B>::new(&cfg, device).expect("init host upd");
        moe_host_upd.routing_bias.clone_from(&moe.routing_bias);
        let before = moe.routing_bias().to_vec();
        let acc_counts_dev = counts_dev.clone() + counts_dev;
        let doubled_host: Vec<u64> = counts_burn.iter().map(|&c| c * 2).collect();
        moe.apply_routing_bias_update_device(&acc_counts_dev);
        moe_host_upd.apply_routing_bias_update(&doubled_host);
        assert_eq!(moe.routing_bias(), moe_host_upd.routing_bias());
        if counts_burn.iter().any(|&c| c != counts_burn[0]) {
            assert_ne!(moe.routing_bias(), before.as_slice());
        }

        // 5. Export to VNNI smoke check
        let vnni = moe.to_cpu_vnni_moe_ffn();
        let mut y_vnni = vec![0.0f32; t * d];
        vnni.forward(&x_vec, Some(&mask_vec), &mut y_vnni, None, &mut sc);
        assert!(y_vnni.iter().all(|v| v.is_finite()));

        // 6. Iterative exact tie-break helper parity vs pairwise helper
        let tie_logits = Tensor::<B, 2>::from_data(
            TensorData::new(
                vec![
                    0.5f32, 0.5, 0.5, 0.2, 0.5, 0.1, 0.5, 0.0,
                    0.1, 0.9, 0.9, 0.3, 0.9, 0.2, 0.4, 0.8,
                ],
                [2, 8],
            ),
            device,
        );
        for &tk in &[1usize, 2, 3] {
            let p_mask = select_top_k_mask_pairwise(tie_logits.clone(), tk)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let i_mask = select_top_k_mask_iterative(tie_logits.clone(), tk)
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert_eq!(
                p_mask, i_mask,
                "{backend_name}: pairwise vs iterative mismatch for top_k={tk}"
            );
        }
    }

    #[test]
    fn v4_moe_forward_device_static_zero_host_sync_audit() {
        let src = include_str!("v4_moe_burn.rs");
        let device_fns = [
            "fn select_top_k_mask_pairwise",
            "fn select_top_k_mask_iterative",
            "fn select_top_k_mask_device",
            "fn compute_routing_device",
            "pub fn forward_device",
            "fn eval_experts_fused",
            "fn forward_with_eff_pair_bias",
            "pub fn forward_trunk_with_counts",
            "pub fn forward_value",
            "pub fn forward_policy_q",
            "pub fn forward_with_counts",
        ];
        for sig in device_fns {
            let start = src
                .find(sig)
                .unwrap_or_else(|| panic!("missing function `{sig}` in v4_moe_burn.rs"));
            let tail = &src[start..];
            let open = tail.find('{').expect("fn opening brace");
            let mut depth = 0usize;
            let mut end = open;
            for (idx, ch) in tail[open..].char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            end = open + idx + 1;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let body = &tail[..end];
            assert!(
                !body.contains(".into_data(") && !body.contains(".to_data("),
                "host sync found inside device-resident `{sig}`"
            );
        }
    }

    fn verify_full_moe_model_parity_grads_and_adamw<B: AutodiffBackend>(
        device: &B::Device,
        fwd_tol: f32,
        backend_name: &str,
    ) {
        use crate::v4_moe::{CpuV4MoeNetScratch, CpuV4VnniMoeNetScratch};
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};

        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            let base_cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
            let cfg = base_cfg.with_moe(8, 2, 128, 128);
            let mut model = V4MoeModel::<B>::new(cfg, device).expect("init V4MoeModel");

            // Populate non-zero pair_table, pair_table_dyn, film_proj, smolgen_proj, and routing_bias
            // so every single codepath & gradient is non-trivial.
            let mut rng = SplitMix64::new(30_500 + if smolgen { 1 } else { 0 });
            let fill_vec = |rng: &mut SplitMix64, len: usize, scale: f32| -> Vec<f32> {
                (0..len)
                    .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
                    .collect()
            };
            let pt_len = base_cfg.n_layers * base_cfg.n_heads * base_cfg.pair_buckets;
            model.pair_table = Param::initialized(
                model.pair_table.id,
                Tensor::<B, 3>::from_data(
                    TensorData::new(
                        fill_vec(&mut rng, pt_len, 0.2),
                        [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                    ),
                    device,
                )
                .require_grad(),
            );
            if let Some(ref ptd) = model.pair_table_dyn {
                model.pair_table_dyn = Some(Param::initialized(
                    ptd.id,
                    Tensor::<B, 3>::from_data(
                        TensorData::new(
                            fill_vec(&mut rng, pt_len, 0.15),
                            [base_cfg.n_layers, base_cfg.n_heads, base_cfg.pair_buckets],
                        ),
                        device,
                    )
                    .require_grad(),
                ));
            }
            if let Some(ref mut fp) = model.film_proj {
                let fd = base_cfg.film_out_dim();
                fp.weight = Param::initialized(
                    fp.weight.id,
                    Tensor::<B, 2>::from_data(
                        TensorData::new(
                            fill_vec(&mut rng, base_cfg.goal_dim * fd, 0.05),
                            [base_cfg.goal_dim, fd],
                        ),
                        device,
                    )
                    .require_grad(),
                );
            }
            for (l_idx, layer) in model.layers.iter_mut().enumerate() {
                if let Some(ref mut sg) = layer.smolgen_proj {
                    let sg_out = 2 * base_cfg.n_heads;
                    sg.weight = Param::initialized(
                        sg.weight.id,
                        Tensor::<B, 2>::from_data(
                            TensorData::new(
                                fill_vec(&mut rng, base_cfg.d_model * sg_out, 0.05),
                                [base_cfg.d_model, sg_out],
                            ),
                            device,
                        )
                        .require_grad(),
                    );
                }
                for (k, b) in layer.moe.routing_bias_mut().iter_mut().enumerate() {
                    *b = ((k as f32 - 3.5) + (l_idx as f32) * 0.25) * 0.03;
                }
            }

            let b = 2usize;
            let n = 16usize;
            let a = 8usize;
            let ent_vec = fill_vec(&mut rng, b * n * base_cfg.entity_dim, 1.0);
            let mut mask_vec = vec![1.0f32; b * n];
            mask_vec[n - 1] = 0.0;
            mask_vec[2 * n - 1] = 0.0;
            mask_vec[2 * n - 2] = 0.0;
            let pair_vec: Vec<i32> = (0..b * n * n).map(|k| (k % 2304) as i32).collect();
            let goal_vec = fill_vec(&mut rng, b * base_cfg.goal_dim, 0.5);
            let act_vec = fill_vec(&mut rng, b * a * base_cfg.action_dim, 1.0);
            let actor_vec: Vec<i32> = (0..b * a)
                .map(|i| if i % 5 == 0 { -1 } else { (i % (n - 2)) as i32 })
                .collect();
            let target_vec: Vec<i32> = (0..b * a)
                .map(|i| if i % 4 == 0 { -1 } else { ((i * 3 + 1) % (n - 2)) as i32 })
                .collect();

            let ent_t = Tensor::<B, 3>::from_data(
                TensorData::new(ent_vec.clone(), [b, n, base_cfg.entity_dim]),
                device,
            );
            let mask_t =
                Tensor::<B, 2>::from_data(TensorData::new(mask_vec.clone(), [b, n]), device);
            let pair_t = Tensor::<B, 3, Int>::from_data(
                TensorData::new(pair_vec.clone(), [b, n, n]),
                device,
            );
            let goal_t = Tensor::<B, 2>::from_data(
                TensorData::new(goal_vec.clone(), [b, base_cfg.goal_dim]),
                device,
            );
            let act_t = Tensor::<B, 3>::from_data(
                TensorData::new(act_vec.clone(), [b, a, base_cfg.action_dim]),
                device,
            );
            let actor_t =
                Tensor::<B, 2, Int>::from_data(TensorData::new(actor_vec.clone(), [b, a]), device);
            let target_t = Tensor::<B, 2, Int>::from_data(
                TensorData::new(target_vec.clone(), [b, a]),
                device,
            );

            // 1. Forward parity vs CpuV4MoeNet (single-Transaction export)
            let (out, layer_counts) = model.forward_with_counts(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                actor_t.clone(),
                target_t.clone(),
            );
            assert_eq!(layer_counts.len(), base_cfg.n_layers);

            let cpu = model.to_cpu_moe_net();
            let mut sc = CpuV4MoeNetScratch::for_config(&cfg, n, a, 2);

            let hl_burn = out.value.hl_logits.clone().into_data().to_vec::<f32>().unwrap();
            let aux_p_burn = out
                .value
                .aux_prob_logits
                .as_ref()
                .unwrap()
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let aux_s_burn = out
                .value
                .aux_scalars
                .as_ref()
                .unwrap()
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let pol_burn = out
                .policy_q
                .policy_logits
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            let q_burn = out
                .policy_q
                .sibling_q
                .clone()
                .into_data()
                .to_vec::<f32>()
                .unwrap();

            for bi in 0..b {
                let ent_b = &ent_vec[bi * n * base_cfg.entity_dim..(bi + 1) * n * base_cfg.entity_dim];
                let mask_b = &mask_vec[bi * n..(bi + 1) * n];
                let pair_b: Vec<u32> = pair_vec[bi * n * n..(bi + 1) * n * n]
                    .iter()
                    .map(|&v| v as u32)
                    .collect();
                let goal_b = &goal_vec[bi * base_cfg.goal_dim..(bi + 1) * base_cfg.goal_dim];
                let act_b = &act_vec[bi * a * base_cfg.action_dim..(bi + 1) * a * base_cfg.action_dim];
                let actor_b: Vec<i16> = actor_vec[bi * a..(bi + 1) * a]
                    .iter()
                    .map(|&v| v as i16)
                    .collect();
                let target_b: Vec<i16> = target_vec[bi * a..(bi + 1) * a]
                    .iter()
                    .map(|&v| v as i16)
                    .collect();

                cpu.forward_trunk(ent_b, mask_b, &pair_b, goal_b, &mut sc);
                let _ = cpu.forward_value(&mut sc);
                let mut pol_cpu = vec![0.0f32; a];
                let mut q_cpu = vec![0.0f32; a];
                cpu.forward_policy_q_into(act_b, &actor_b, &target_b, &mut sc, &mut pol_cpu, &mut q_cpu);

                let hl_err = sc
                    .hl_logits()
                    .iter()
                    .zip(&hl_burn[bi * base_cfg.hl_bins..(bi + 1) * base_cfg.hl_bins])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let ap_err = sc
                    .aux_prob_logits()
                    .iter()
                    .zip(&aux_p_burn[bi * base_cfg.aux_probs..(bi + 1) * base_cfg.aux_probs])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let as_err = sc
                    .aux_scalar_outputs()
                    .iter()
                    .zip(&aux_s_burn[bi * base_cfg.aux_scalars..(bi + 1) * base_cfg.aux_scalars])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let pol_err = pol_cpu
                    .iter()
                    .zip(&pol_burn[bi * a..(bi + 1) * a])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let q_err = q_cpu
                    .iter()
                    .zip(&q_burn[bi * a..(bi + 1) * a])
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);

                assert!(
                    hl_err < fwd_tol && ap_err < fwd_tol && as_err < fwd_tol && pol_err < fwd_tol && q_err < fwd_tol,
                    "{backend_name} ({label}) b={bi}: parity err hl={hl_err} ap={ap_err} as={as_err} pol={pol_err} q={q_err} (tol={fwd_tol})"
                );
            }

            // 2. Roundtrip from_cpu_moe_net + VNNI export smoke check
            let reloaded = V4MoeModel::<B>::from_cpu_moe_net(&cpu, device);
            let (out_rt, _) = reloaded.forward_with_counts(
                ent_t.clone(),
                mask_t.clone(),
                pair_t.clone(),
                Some(goal_t.clone()),
                act_t.clone(),
                actor_t.clone(),
                target_t.clone(),
            );
            let hl_rt = out_rt.value.hl_logits.into_data().to_vec::<f32>().unwrap();
            let rt_err = hl_rt
                .iter()
                .zip(hl_burn.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                rt_err < 1e-5,
                "{backend_name} ({label}): from_cpu_moe_net roundtrip err={rt_err}"
            );

            let vnni = model.to_cpu_vnni_moe_net();
            let mut vsc = CpuV4VnniMoeNetScratch::for_config(&cfg, n, a, 2);
            let pair_u32: Vec<u32> = pair_vec[..n * n].iter().map(|&v| v as u32).collect();
            let vv = vnni.eval_value_only(
                &ent_vec[..n * base_cfg.entity_dim],
                &mask_vec[..n],
                &pair_u32,
                &goal_vec[..base_cfg.goal_dim],
                &mut vsc,
            );
            assert!(vv.value_unit.is_finite());

            // 3. Full-model autodiff gradient check across encoder, attention, ALL layer MoE
            //    routers/shared/selected experts, value head, and policy/Q head
            let loss = (out.value.hl_logits.clone() * out.value.hl_logits.clone()).mean()
                + (out.value.aux_prob_logits.as_ref().unwrap().clone().powf_scalar(2.0)).mean()
                + (out.value.aux_scalars.as_ref().unwrap().clone().powf_scalar(2.0)).mean()
                + (out.policy_q.policy_logits.clone() * out.policy_q.policy_logits.clone()).mean()
                + (out.policy_q.sibling_q.clone() * out.policy_q.sibling_q.clone()).mean();
            let grads = loss.backward();

            let check_param_2d = |name: &str, p: &Param<Tensor<B, 2>>| {
                let g = p
                    .grad(&grads)
                    .unwrap_or_else(|| panic!("{backend_name} ({label}): missing grad for {name}"))
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                assert_grad_nonzero_finite(&format!("{backend_name}/{label}/{name}"), &g);
            };
            let check_param_1d = |name: &str, p: &Param<Tensor<B, 1>>| {
                let g = p
                    .grad(&grads)
                    .unwrap_or_else(|| panic!("{backend_name} ({label}): missing grad for {name}"))
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                assert_grad_nonzero_finite(&format!("{backend_name}/{label}/{name}"), &g);
            };

            check_param_2d("enc_linear", &model.enc_linear.weight);
            check_param_2d("film_proj", &model.film_proj.as_ref().unwrap().weight);
            let pt_g = model
                .pair_table
                .grad(&grads)
                .expect("pair_table grad")
                .into_data()
                .to_vec::<f32>()
                .unwrap();
            assert_grad_nonzero_finite(&format!("{backend_name}/{label}/pair_table"), &pt_g);
            if let Some(ref ptd) = model.pair_table_dyn {
                let ptd_g = ptd
                    .grad(&grads)
                    .expect("pair_table_dyn grad")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                assert_grad_nonzero_finite(
                    &format!("{backend_name}/{label}/pair_table_dyn"),
                    &ptd_g,
                );
            }

            for (l_idx, (layer, cnt_dev)) in
                model.layers.iter().zip(layer_counts.iter()).enumerate()
            {
                check_param_1d(&format!("L{l_idx}.norm1"), &layer.norm1.gamma);
                check_param_2d(&format!("L{l_idx}.qkv"), &layer.qkv.weight);
                check_param_2d(&format!("L{l_idx}.o_proj"), &layer.o_proj.weight);
                check_param_1d(&format!("L{l_idx}.norm2"), &layer.norm2.gamma);
                if let Some(ref sg) = layer.smolgen_proj {
                    check_param_2d(&format!("L{l_idx}.smolgen_proj"), &sg.weight);
                }
                check_param_2d(&format!("L{l_idx}.moe.router.w"), &layer.moe.router.weight);
                check_param_1d(
                    &format!("L{l_idx}.moe.router.b"),
                    layer.moe.router.bias.as_ref().unwrap(),
                );
                check_param_2d(
                    &format!("L{l_idx}.moe.shared.gu"),
                    &layer.moe.shared.gate_up.weight,
                );
                check_param_2d(
                    &format!("L{l_idx}.moe.shared.dn"),
                    &layer.moe.shared.down.weight,
                );

                let counts_host: Vec<u64> = cnt_dev
                    .clone()
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(|v| v.round() as u64)
                    .collect();
                let mut active_experts = 0usize;
                for (e, &c) in counts_host.iter().enumerate() {
                    if c > 0 {
                        check_param_2d(
                            &format!("L{l_idx}.moe.routed[{e}].gu"),
                            &layer.moe.routed[e].gate_up.weight,
                        );
                        check_param_2d(
                            &format!("L{l_idx}.moe.routed[{e}].dn"),
                            &layer.moe.routed[e].down.weight,
                        );
                        active_experts += 1;
                    }
                }
                assert!(
                    active_experts >= 2,
                    "{backend_name} ({label}) L{l_idx}: expected >=2 active routed experts"
                );
            }

            check_param_1d("final_norm", &model.final_norm.gamma);
            check_param_2d("val_fc1", &model.val_fc1.weight);
            check_param_2d("val_fc2", &model.val_fc2.weight);
            check_param_2d("act_proj", &model.act_proj.weight);
            check_param_2d("actor_proj", &model.actor_proj.weight);
            check_param_2d("target_proj", &model.target_proj.weight);
            check_param_2d("pol_k", &model.pol_k.weight);
            check_param_2d("pol_v", &model.pol_v.weight);
            check_param_2d("pol_o", &model.pol_o.weight);
            check_param_2d("pol_fc1", &model.pol_fc1.weight);
            check_param_2d("pol_fc2", &model.pol_fc2.weight);

            // 4. 5 consecutive training steps with V4FusedAdamW + on-device count accumulation
            //    + apply_routing_bias_updates_device (loss strictly decreases!)
            let mut optim = V4FusedAdamW::<B>::new(V4FusedAdamWConfig::default());
            let target_hl = Tensor::<B, 2>::zeros([b, base_cfg.hl_bins], device);
            let target_pol = Tensor::<B, 2>::zeros([b, a], device);
            let mut acc_counts: Option<Vec<Tensor<B, 1>>> = None;
            let biases_before: Vec<Vec<f32>> = model
                .layers
                .iter()
                .map(|l| l.moe.routing_bias().to_vec())
                .collect();

            let mut losses = Vec::with_capacity(5);
            for _step in 0..5 {
                let (o, lc) = model.forward_with_counts(
                    ent_t.clone(),
                    mask_t.clone(),
                    pair_t.clone(),
                    Some(goal_t.clone()),
                    act_t.clone(),
                    actor_t.clone(),
                    target_t.clone(),
                );
                let l = (o.value.hl_logits - target_hl.clone()).powf_scalar(2.0).mean()
                    + (o.policy_q.policy_logits - target_pol.clone())
                        .powf_scalar(2.0)
                        .mean()
                    + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                let lv = l.clone().into_data().to_vec::<f32>().unwrap()[0];
                assert!(lv.is_finite(), "{backend_name} ({label}): non-finite loss");
                losses.push(lv);

                let g = l.backward();
                model = optim.step(3e-4, model, g);

                acc_counts = Some(match acc_counts {
                    None => lc,
                    Some(prev) => prev
                        .into_iter()
                        .zip(lc)
                        .map(|(a_c, b_c)| a_c + b_c)
                        .collect(),
                });
            }
            assert!(
                losses[4] < losses[0],
                "{backend_name} ({label}): V4FusedAdamW 5-step loss did not decrease: {losses:?}"
            );

            model.apply_routing_bias_updates_device(acc_counts.as_ref().unwrap());
            let biases_after: Vec<Vec<f32>> = model
                .layers
                .iter()
                .map(|l| l.moe.routing_bias().to_vec())
                .collect();
            for (l_idx, b_vec) in biases_after.iter().enumerate() {
                assert!(
                    b_vec.iter().all(|v| v.is_finite()),
                    "{backend_name} ({label}) L{l_idx}: non-finite routing bias"
                );
            }
            assert_ne!(
                biases_before, biases_after,
                "{backend_name} ({label}): expected routing bias update across 5 steps"
            );
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_ndarray_moe_matches_cpu_and_backprops_router_and_experts() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        verify_moe_parity_and_grads::<B>(&device, 1e-4, "NdArray");
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_ndarray_v4_moe_model_parity_grads_and_fused_adamw() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        verify_full_moe_model_parity_grads_and_adamw::<B>(&device, 1e-4, "NdArray");
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn burn_cuda_moe_matches_cpu_and_backprops_router_and_experts() {
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();
        verify_moe_parity_and_grads::<B>(&device, 1e-3, "CUDA");
    }

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn burn_cuda_v4_moe_model_parity_grads_and_fused_adamw() {
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();
        verify_full_moe_model_parity_grads_and_adamw::<B>(&device, 1e-3, "CUDA");
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "Wave 30 RTX 5070 Ti full V4MoeModel + V4FusedAdamW benchmark (run with --release --features gpu-cuda -- --ignored --nocapture --test-threads=1)"]
    #[test]
    fn wave30_cuda_v4_moe_model_benchmark() {
        use crate::v4_optim_cuda::{V4FusedAdamW, V4FusedAdamWConfig};
        use burn_autodiff::Autodiff;
        use burn_cuda::{Cuda, CudaDevice};
        use std::time::Instant;

        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();
        let bs = 512usize;
        let a = 16usize;

        println!(
            "\n=== Wave 30 RTX 5070 Ti V4MoeModel (192x3, K=8, top_k=2, 128/128, 2.68M params) + V4FusedAdamW ==="
        );
        for &(label, smolgen) in &[("static", false), ("smolgen", true)] {
            for &(bn, iters) in &[(16usize, 20usize), (32, 15)] {
                let base_cfg = V4Config::tactical_192x3().with_smolgen(smolgen);
                let cfg = base_cfg.with_moe(8, 2, 128, 128);
                let mut model = V4MoeModel::<B>::new(cfg, &device).expect("init V4MoeModel");
                let mut optim = V4FusedAdamW::<B>::new(V4FusedAdamWConfig::default());

                let mut rng = SplitMix64::new(30_900 + bn as u64);
                let ent_vec: Vec<f32> = (0..bs * bn * base_cfg.entity_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let mask_vec: Vec<f32> = (0..bs * bn)
                    .map(|i| if i % bn == bn - 1 { 0.0 } else { 1.0 })
                    .collect();
                let pair_vec: Vec<i32> = (0..bs * bn * bn).map(|k| (k % 2304) as i32).collect();
                let goal_vec: Vec<f32> = (0..bs * base_cfg.goal_dim)
                    .map(|_| rng.next_f32() - 0.5)
                    .collect();
                let act_vec: Vec<f32> = (0..bs * a * base_cfg.action_dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0)
                    .collect();
                let actor_vec: Vec<i32> = (0..bs * a).map(|i| (i % (bn - 1)) as i32).collect();
                let target_vec: Vec<i32> =
                    (0..bs * a).map(|i| ((i * 3 + 1) % (bn - 1)) as i32).collect();

                let ent_t = Tensor::<B, 3>::from_data(
                    TensorData::new(ent_vec, [bs, bn, base_cfg.entity_dim]),
                    &device,
                );
                let mask_t =
                    Tensor::<B, 2>::from_data(TensorData::new(mask_vec, [bs, bn]), &device);
                let pair_t = Tensor::<B, 3, Int>::from_data(
                    TensorData::new(pair_vec, [bs, bn, bn]),
                    &device,
                );
                let goal_t = Tensor::<B, 2>::from_data(
                    TensorData::new(goal_vec, [bs, base_cfg.goal_dim]),
                    &device,
                );
                let act_t = Tensor::<B, 3>::from_data(
                    TensorData::new(act_vec, [bs, a, base_cfg.action_dim]),
                    &device,
                );
                let actor_t =
                    Tensor::<B, 2, Int>::from_data(TensorData::new(actor_vec, [bs, a]), &device);
                let target_t =
                    Tensor::<B, 2, Int>::from_data(TensorData::new(target_vec, [bs, a]), &device);

                // Warmup 4 steps
                for _ in 0..4 {
                    let (o, lc) = model.forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        actor_t.clone(),
                        target_t.clone(),
                    );
                    let loss = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let grads = loss.backward();
                    model = optim.step(1e-4, model, grads);
                    model.apply_routing_bias_updates_device(&lc);
                }

                // Timed loop: accumulate routing counts on-device (0 host syncs inside loop!)
                let mut acc_counts: Option<Vec<Tensor<B, 1>>> = None;
                B::sync(&device).expect("pre-sync");
                let t0 = Instant::now();
                for _ in 0..iters {
                    let (o, lc) = model.forward_with_counts(
                        ent_t.clone(),
                        mask_t.clone(),
                        pair_t.clone(),
                        Some(goal_t.clone()),
                        act_t.clone(),
                        actor_t.clone(),
                        target_t.clone(),
                    );
                    let loss = o.value.hl_logits.powf_scalar(2.0).mean()
                        + o.policy_q.policy_logits.powf_scalar(2.0).mean()
                        + o.policy_q.sibling_q.powf_scalar(2.0).mean();
                    let grads = loss.backward();
                    model = optim.step(1e-4, model, grads);
                    acc_counts = Some(match acc_counts {
                        None => lc,
                        Some(prev) => prev
                            .into_iter()
                            .zip(lc)
                            .map(|(a_c, b_c)| a_c + b_c)
                            .collect(),
                    });
                }
                B::sync(&device).expect("post-sync");
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let sps = (bs as f64) / (ms / 1000.0);

                model.apply_routing_bias_updates_device(acc_counts.as_ref().unwrap());
                // Verify post-bench outputs remain finite
                let (o_chk, _) = model.forward_with_counts(
                    ent_t,
                    mask_t,
                    pair_t,
                    Some(goal_t),
                    act_t,
                    actor_t,
                    target_t,
                );
                let chk = o_chk
                    .value
                    .hl_logits
                    .mean()
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()[0];
                assert!(chk.is_finite(), "{label} N={bn}: non-finite post-bench output");

                println!(
                    "  {label:<7} B={bs} N={bn:2} A={a} ({} params): {ms:6.2} ms/step | {sps:8.0} samp/s",
                    cfg.total_model_params(),
                );
            }
        }
    }

    #[cfg(feature = "gpu-cuda")]
    #[ignore = "Wave 27A RTX 5070 Ti CUDA A/B benchmark (run with --release --features gpu-cuda -- --ignored --nocapture --test-threads=1)"]
    #[test]
    fn wave27a_cuda_v4_moe_benchmark() {
        use crate::v4_moe::select_top_k_row;
        use burn_autodiff::Autodiff;
        use burn_core::tensor::IndexingUpdateOp;
        use burn_cuda::{Cuda, CudaDevice};
        use std::time::Instant;

        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();

        // Exact Wave 25B host-sync reference implementation.
        let forward_host_sync_old =
            |moe: &V4MoeFfn<B>, x: Tensor<B, 3>, entity_mask: Option<&Tensor<B, 2>>| -> Tensor<B, 3> {
                let [b, n, d] = x.dims();
                let t = b * n;
                let k = moe.num_routed_experts;
                let top_k = moe.top_k;
                let dev = x.device();
                let x_flat = x.reshape([t, d]);
                let mut acc = moe.shared.forward(x_flat.clone(), moe.shared_d_ff);
                let scores = sigmoid(moe.router.forward(x_flat.clone()));
                let scores_host: Vec<f32> = scores
                    .clone()
                    .set_require_grad(false)
                    .into_data()
                    .to_vec::<f32>()
                    .expect("scores");
                let mask_host: Option<Vec<f32>> = entity_mask.map(|m| {
                    m.clone()
                        .set_require_grad(false)
                        .into_data()
                        .to_vec::<f32>()
                        .expect("mask")
                });
                let mut per_expert_tokens: Vec<Vec<i32>> = vec![Vec::new(); k];
                let mut sel_mask_flat = vec![0.0f32; t * k];
                let mut sel_idx = vec![0usize; top_k];
                let mut sel_key = vec![0.0f32; top_k];
                let mut tok_e = vec![0u32; top_k];
                let mut tok_w = vec![0.0f32; top_k];
                for tok in 0..t {
                    if let Some(ref mh) = mask_host
                        && mh[tok] <= 0.0
                    {
                        continue;
                    }
                    select_top_k_row(
                        &scores_host[tok * k..(tok + 1) * k],
                        &moe.routing_bias,
                        top_k,
                        &mut sel_idx,
                        &mut sel_key,
                        &mut tok_e,
                        &mut tok_w,
                    );
                    for &e in &tok_e {
                        let ei = e as usize;
                        per_expert_tokens[ei].push(tok as i32);
                        sel_mask_flat[tok * k + ei] = 1.0;
                    }
                }
                let sel_mask =
                    Tensor::<B, 2>::from_data(TensorData::new(sel_mask_flat, [t, k]), &dev)
                        .set_require_grad(false);
                let selected_scores = scores * sel_mask;
                let denom = selected_scores.clone().sum_dim(1).clamp_min(1e-20f32);
                let weights = selected_scores / denom;
                for (e, tok_ids) in per_expert_tokens.into_iter().enumerate() {
                    let cnt = tok_ids.len();
                    if cnt == 0 {
                        continue;
                    }
                    let idx_t =
                        Tensor::<B, 1, Int>::from_data(TensorData::new(tok_ids, [cnt]), &dev);
                    let x_e = x_flat.clone().select(0, idx_t.clone());
                    let y_e = moe.routed[e].forward(x_e, moe.expert_d_ff);
                    let w_e = weights
                        .clone()
                        .slice([0..t, e..e + 1])
                        .select(0, idx_t.clone());
                    acc = acc.select_assign(0, idx_t, y_e * w_e, IndexingUpdateOp::Add);
                }
                acc.reshape([b, n, d])
            };

        let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
        let mut moe = V4MoeFfn::<B>::new(&cfg, &device).expect("init moe");
        for (i, b) in moe.routing_bias_mut().iter_mut().enumerate() {
            *b = (i as f32 - 3.5) * 0.03;
        }
        let d = cfg.base.d_model;

        let bench_fn = |label: &str,
                        moe: &V4MoeFfn<B>,
                        x_t: &Tensor<B, 3>,
                        mask_t: &Tensor<B, 2>,
                        w_loss: &Tensor<B, 3>,
                        iters: usize,
                        f: &dyn Fn(&V4MoeFfn<B>, Tensor<B, 3>, Option<&Tensor<B, 2>>) -> Tensor<B, 3>|
         -> f64 {
            for _ in 0..5 {
                let y = f(moe, x_t.clone().require_grad(), Some(mask_t));
                let loss = (y * w_loss.clone()).sum();
                let grads = loss.backward();
                let g_r = moe.router.weight.grad(&grads).expect("g_r");
                let g_s = moe.shared.down.weight.grad(&grads).expect("g_s");
                let g_e = moe.routed[0].down.weight.grad(&grads).expect("g_e");
                let _ = (g_r.sum() + g_s.sum() + g_e.sum())
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
            }
            B::sync(&device).expect("pre-sync");
            let t0 = Instant::now();
            for _ in 0..iters {
                let y = f(moe, x_t.clone().require_grad(), Some(mask_t));
                let loss = (y * w_loss.clone()).sum();
                let grads = loss.backward();
                let g_r = moe.router.weight.grad(&grads).expect("g_r");
                let g_s = moe.shared.down.weight.grad(&grads).expect("g_s");
                let g_e = moe.routed[0].down.weight.grad(&grads).expect("g_e");
                std::hint::black_box(g_r.sum() + g_s.sum() + g_e.sum());
            }
            B::sync(&device).expect("post-sync");
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let y = f(moe, x_t.clone().require_grad(), Some(mask_t));
            let grads = (y * w_loss.clone()).sum().backward();
            let check = moe
                .router
                .weight
                .grad(&grads)
                .unwrap()
                .sum()
                .into_data()
                .to_vec::<f32>()
                .unwrap()[0];
            assert!(check.is_finite(), "{label} non-finite grad");
            ms
        };

        println!("\n=== Wave 27A RTX 5070 Ti V4MoeFfn fwd+bwd benchmark (K=8, top_k=2, d=192, ff=128/128) ===");
        for &(bs, bn, iters) in &[(32usize, 16usize, 40usize), (128, 16, 30), (256, 32, 20)] {
            let t = bs * bn;
            let mut rng = SplitMix64::new(27_000 + t as u64);
            let x_vec: Vec<f32> = (0..t * d).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mask_vec: Vec<f32> = (0..t).map(|i| if i % 16 == 15 { 0.0 } else { 1.0 }).collect();
            let w_vec: Vec<f32> = (0..t * d).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();

            let x_t = Tensor::<B, 3>::from_data(TensorData::new(x_vec, [bs, bn, d]), &device);
            let mask_t = Tensor::<B, 2>::from_data(TensorData::new(mask_vec, [bs, bn]), &device);
            let w_loss = Tensor::<B, 3>::from_data(TensorData::new(w_vec, [bs, bn, d]), &device);

            let ms_old = bench_fn(
                "old_host_sync",
                &moe,
                &x_t,
                &mask_t,
                &w_loss,
                iters,
                &forward_host_sync_old,
            );
            let ms_new = bench_fn(
                "new_device_resident",
                &moe,
                &x_t,
                &mask_t,
                &w_loss,
                iters,
                &|m, x, mk| m.forward_device(x, mk).0,
            );

            println!(
                "T={t:4} (B={bs:3}xN={bn:2}): old_host_sync={ms_old:6.3}ms | new_device_resident={ms_new:6.3}ms | speedup={:5.2}x",
                ms_old / ms_new,
            );
        }
    }
}
