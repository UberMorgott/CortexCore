//! Feature-gated Burn 0.21 differentiable Sparse SwiGLU MoE block (`V4MoeFfn<B>`),
//! mirroring `CpuV4MoeFfn` / `CpuV4VnniMoeFfn` with DeepSeek-V3 aux-loss-free routing bias.
//!
//! Wave 27A: `V4MoeFfn::forward_device` executes routing, unbiased weight normalization,
//! expert load counting, and shared + routed SwiGLU experts 100% on-device with zero host syncs.

use burn_core as burn;
use burn_core::module::Module;
use burn_core::tensor::activation::{sigmoid, silu};
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{Int, Tensor, TensorData, Transaction};
use burn_nn::{Linear, LinearConfig};

use crate::v4_moe::{CpuV4MoeFfn, CpuV4VnniMoeFfn, V4MoeConfig, update_routing_bias};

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

            let gate = x_flat.clone().matmul(Tensor::cat(w_gates, 1));
            let up = x_flat.matmul(Tensor::cat(w_ups, 1));
            let ones = Tensor::<B, 2>::ones([t, 1], &device).set_require_grad(false);
            let weights_all = Tensor::cat(vec![ones, weights], 1); // [t, k+1]
            let h = (silu(gate) * up).reshape([t, k + 1, e_ff]) * weights_all.unsqueeze_dim::<3>(2);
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
            let gate = x_flat.clone().matmul(Tensor::cat(w_gates, 1));
            let up = x_flat.matmul(Tensor::cat(w_ups, 1));
            let h = (silu(gate) * up).reshape([t, k, e_ff]) * weights.unsqueeze_dim::<3>(2);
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
        moe_host_upd.routing_bias = moe.routing_bias.clone();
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

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_ndarray_moe_matches_cpu_and_backprops_router_and_experts() {
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        verify_moe_parity_and_grads::<B>(&device, 1e-4, "NdArray");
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
