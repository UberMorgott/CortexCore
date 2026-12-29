//! Feature-gated Burn 0.21 differentiable Sparse SwiGLU MoE block (`V4MoeFfn<B>`),
//! mirroring `CpuV4MoeFfn` / `CpuV4VnniMoeFfn` with DeepSeek-V3 aux-loss-free routing bias.

use burn_core as burn;
use burn_core::module::Module;
use burn_core::tensor::activation::{sigmoid, silu};
use burn_core::tensor::backend::Backend;
use burn_core::tensor::{IndexingUpdateOp, Int, Tensor, TensorData, Transaction};
use burn_nn::{Linear, LinearConfig};

use crate::v4_moe::{
    CpuV4MoeFfn, CpuV4VnniMoeFfn, V4MoeConfig, select_top_k_row, update_routing_bias,
};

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
        let [m, _] = x.dims();
        let gu = self.gate_up.forward(x);
        let gate = gu.clone().slice([0..m, 0..d_ff]);
        let up = gu.slice([0..m, d_ff..2 * d_ff]);
        self.down.forward(silu(gate) * up)
    }
}

/// Differentiable DeepSeek-V3 style Sparse SwiGLU MoE FFN (`1 shared + Top-k of K` routed experts).
///
/// - `router` stays FP32; gradients flow through normalized unbiased selected `scores` (`p_i`)
///   and through the shared + selected routed experts.
/// - `routing_bias` is excluded from Burn's `Module` parameters (`#[module(skip)]`) so optimizers
///   never overwrite it; update it post-step via [`Self::apply_routing_bias_update`].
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

    /// Differentiable MoE forward returning `(y: [B, N, D], expert_counts: Vec<u64>)`.
    ///
    /// - Padded/masked tokens (`entity_mask <= 0.0`) are excluded from `expert_counts` and receive
    ///   zero routed-expert contribution (matching `CpuV4MoeFfn` & `CpuV4VnniMoeFfn`).
    /// - Never drops valid tokens; accumulates routed experts in ascending expert index order.
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        entity_mask: Option<&Tensor<B, 2>>,
    ) -> (Tensor<B, 3>, Vec<u64>) {
        let [b, n, d] = x.dims();
        let t = b * n;
        let k = self.num_routed_experts;
        let top_k = self.top_k;
        let device = x.device();

        if t == 0 {
            return (x.zeros_like(), vec![0u64; k]);
        }

        let x_flat = x.reshape([t, d]);

        // 1. Always-on shared expert across all tokens.
        let mut acc = self.shared.forward(x_flat.clone(), self.shared_d_ff);

        // 2. Differentiable FP32 router scores: sigmoid(x @ W_r + b_r) in [T, K].
        let scores = sigmoid(self.router.forward(x_flat.clone()));

        // 3. Deterministic biased Top-k selection on untracked host copy (exact CPU tie-break parity).
        let scores_host: Vec<f32> = scores
            .clone()
            .set_require_grad(false)
            .into_data()
            .to_vec::<f32>()
            .expect("router scores to_vec");
        let mask_host: Option<Vec<f32>> = entity_mask.map(|m| {
            m.clone()
                .set_require_grad(false)
                .into_data()
                .to_vec::<f32>()
                .expect("entity_mask to_vec")
        });

        let mut expert_counts = vec![0u64; k];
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
                &self.routing_bias,
                top_k,
                &mut sel_idx,
                &mut sel_key,
                &mut tok_e,
                &mut tok_w,
            );
            for &e in &tok_e {
                let ei = e as usize;
                expert_counts[ei] += 1;
                per_expert_tokens[ei].push(tok as i32);
                sel_mask_flat[tok * k + ei] = 1.0;
            }
        }

        // 4. Differentiable unbiased combine weights: p_i = s_i / (Σ_{j in top_k} s_j).max(1e-20).
        let sel_mask = Tensor::<B, 2>::from_data(TensorData::new(sel_mask_flat, [t, k]), &device)
            .set_require_grad(false);
        let selected_scores = scores * sel_mask;
        let denom = selected_scores.clone().sum_dim(1).clamp_min(1e-20f32);
        let weights = selected_scores / denom; // [t, k]

        // 5. Sparse routed experts in ascending expert index order 0..K.
        for (e, tok_ids) in per_expert_tokens.into_iter().enumerate() {
            let cnt = tok_ids.len();
            if cnt == 0 {
                continue;
            }
            let idx_t =
                Tensor::<B, 1, Int>::from_data(TensorData::new(tok_ids, [cnt]), &device);
            let x_e = x_flat.clone().select(0, idx_t.clone());
            let y_e = self.routed[e].forward(x_e, self.expert_d_ff);
            let w_e = weights
                .clone()
                .slice([0..t, e..e + 1])
                .select(0, idx_t.clone());
            acc = acc.select_assign(0, idx_t, y_e * w_e, IndexingUpdateOp::Add);
        }

        (acc.reshape([b, n, d]), expert_counts)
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

#[cfg(all(test, feature = "burn-ndarray"))]
mod tests {
    use super::*;
    use crate::v4_config::V4Config;
    use crate::v4_moe::CpuV4MoeScratch;
    use burn_autodiff::Autodiff;
    use burn_ndarray::NdArray;
    use cortex_env::SplitMix64;

    #[test]
    fn burn_ndarray_moe_matches_cpu_and_backprops_router_and_experts() {
        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        let cfg = V4Config::tactical_192x3().with_moe(8, 2, 128, 128);
        let mut moe = V4MoeFfn::<B>::new(&cfg, &device).expect("init burn moe");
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

        let x_t = Tensor::<B, 3>::from_data(TensorData::new(x_vec.clone(), [b, n, d]), &device)
            .require_grad();
        let mask_t =
            Tensor::<B, 2>::from_data(TensorData::new(mask_vec.clone(), [b, n]), &device);

        // 1. Forward parity vs CpuV4MoeFfn (< 1e-4)
        let (y_burn, counts_burn) = moe.forward(x_t.clone(), Some(&mask_t));
        let y_burn_vec = y_burn
            .clone()
            .into_data()
            .to_vec::<f32>()
            .expect("y_burn to_vec");

        let cpu = moe.to_cpu_moe_ffn();
        let mut sc = CpuV4MoeScratch::for_config(&cfg, t);
        let mut y_cpu = vec![0.0f32; t * d];
        let mut counts_cpu = vec![0u64; 8];
        cpu.forward(&x_vec, Some(&mask_vec), &mut y_cpu, Some(&mut counts_cpu), &mut sc);

        assert_eq!(counts_burn, counts_cpu, "Burn vs CPU routing counts mismatch");
        let valid_tokens = mask_vec.iter().filter(|&&m| m > 0.0).count() as u64;
        assert_eq!(counts_burn.iter().sum::<u64>(), valid_tokens * 2);

        let max_err = y_burn_vec
            .iter()
            .zip(y_cpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "Burn NdArray V4MoeFfn vs CpuV4MoeFfn max_err={max_err}"
        );

        // 2. Autodiff gradient check: router, shared expert, and all selected routed experts
        //    must receive finite non-zero gradients!
        let weights_loss: Vec<f32> = (0..t * d)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let w_loss = Tensor::<B, 3>::from_data(TensorData::new(weights_loss, [b, n, d]), &device);
        let loss = (y_burn * w_loss).sum();
        let grads = loss.backward();

        let assert_grad_nonzero_finite = |name: &str, data: Vec<f32>| {
            assert!(
                data.iter().all(|v| v.is_finite()),
                "{name} grad has non-finite values"
            );
            let max_abs = data.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert!(max_abs > 1e-7, "{name} grad is unexpectedly zero (max_abs={max_abs})");
        };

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

        assert_grad_nonzero_finite("router.weight", rw_g);
        assert_grad_nonzero_finite("router.bias", rb_g);
        assert_grad_nonzero_finite("shared.gate_up", sg_g);
        assert_grad_nonzero_finite("shared.down", sd_g);
        assert_grad_nonzero_finite("input x", x_g);

        let mut selected_checked = 0usize;
        for (e, &cnt) in counts_burn.iter().enumerate() {
            if cnt > 0 {
                let gu_g = moe.routed[e]
                    .gate_up
                    .weight
                    .grad(&grads)
                    .expect("selected routed expert gate_up grad")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                let dn_g = moe.routed[e]
                    .down
                    .weight
                    .grad(&grads)
                    .expect("selected routed expert down grad")
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap();
                assert_grad_nonzero_finite(&format!("routed[{e}].gate_up"), gu_g);
                assert_grad_nonzero_finite(&format!("routed[{e}].down"), dn_g);
                selected_checked += 1;
            }
        }
        assert!(selected_checked >= 2, "expected >= 2 active routed experts");

        // 3. Export to VNNI + routing bias update helper smoke check
        let vnni = moe.to_cpu_vnni_moe_ffn();
        let mut y_vnni = vec![0.0f32; t * d];
        vnni.forward(&x_vec, Some(&mask_vec), &mut y_vnni, None, &mut sc);
        assert!(y_vnni.iter().all(|v| v.is_finite()));

        let before = moe.routing_bias().to_vec();
        moe.apply_routing_bias_update(&counts_burn);
        if counts_burn.iter().any(|&c| c != counts_burn[0]) {
            assert_ne!(moe.routing_bias(), before.as_slice());
        }
    }
}
