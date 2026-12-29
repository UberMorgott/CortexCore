//! Post-training structured first-order Taylor pruning (`|w * grad|`) for PPNN v4 SwiGLU FFN channels.
//!
//! Accumulates exact FP64 channel saliency `Σ |w * grad|` across `gate_up[:, j]`,
//! `gate_up[:, d_ff + j]`, and `down[j, :]` per transformer layer, selects independent
//! per-layer top-`M` channels (`16 <= M <= d_ff`, `M % 16 == 0`), and compacts weights via
//! [`cortex_nn::compact_v4_ffn_weights`].

use cortex_nn::{V4Config, compact_v4_ffn_weights};
use serde::{Deserialize, Serialize};

/// Configuration for post-training structured Taylor FFN channel pruning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaylorPruneConfig {
    /// Uniform post-pruning FFN hidden width (`16 <= target_d_ff <= cfg.d_ff`, `target_d_ff % 16 == 0`).
    pub target_d_ff: usize,
}

/// Summary report produced by [`TaylorChannelAccumulator::prune_flat_weights`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaylorPruneReport {
    pub old_d_ff: usize,
    pub new_d_ff: usize,
    pub old_params: usize,
    pub new_params: usize,
    pub param_reduction_pct: f32,
    pub kept_channels: Vec<Vec<usize>>,
    pub layer_retained_importance: Vec<f32>,
}

/// Per-layer FP64 first-order Taylor channel importance accumulator (`Σ |w * grad|`).
#[derive(Debug, Clone)]
pub struct TaylorChannelAccumulator {
    n_layers: usize,
    d_ff: usize,
    scores: Vec<Vec<f64>>,
    steps: usize,
}

impl TaylorChannelAccumulator {
    pub fn new(n_layers: usize, d_ff: usize) -> Self {
        Self {
            n_layers,
            d_ff,
            scores: vec![vec![0.0f64; d_ff]; n_layers],
            steps: 0,
        }
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    #[inline]
    pub fn d_ff(&self) -> usize {
        self.d_ff
    }

    #[inline]
    pub fn steps(&self) -> usize {
        self.steps
    }

    #[inline]
    pub fn scores(&self) -> &[Vec<f64>] {
        &self.scores
    }

    /// Accumulates exact FP64 `Σ |w * grad|` for one layer's SwiGLU FFN channels over
    /// `gate_up[:, j]`, `gate_up[:, d_ff + j]`, and `down[j, :]` in canonical `[d_in, d_out]` layout.
    ///
    /// Rejects length mismatches or any non-finite weight/gradient without mutating scores.
    pub fn accumulate_layer(
        &mut self,
        layer: usize,
        d_model: usize,
        gate_up_w: &[f32],
        gate_up_grad: &[f32],
        down_w: &[f32],
        down_grad: &[f32],
    ) -> Result<(), String> {
        if layer >= self.n_layers {
            return Err(format!("layer {layer} >= n_layers ({})", self.n_layers));
        }
        if d_model == 0 {
            return Err("d_model must be > 0".into());
        }
        let gu_cols = self
            .d_ff
            .checked_mul(2)
            .ok_or_else(|| "2 * d_ff overflow".to_string())?;
        let expected_gu = d_model
            .checked_mul(gu_cols)
            .ok_or_else(|| "d_model * 2 * d_ff overflow".to_string())?;
        let expected_dn = self
            .d_ff
            .checked_mul(d_model)
            .ok_or_else(|| "d_ff * d_model overflow".to_string())?;

        if gate_up_w.len() != expected_gu || gate_up_grad.len() != expected_gu {
            return Err(format!(
                "layer {layer}: gate_up len mismatch (w={}, grad={}, expected={expected_gu})",
                gate_up_w.len(),
                gate_up_grad.len()
            ));
        }
        if down_w.len() != expected_dn || down_grad.len() != expected_dn {
            return Err(format!(
                "layer {layer}: down len mismatch (w={}, grad={}, expected={expected_dn})",
                down_w.len(),
                down_grad.len()
            ));
        }

        // Validate finiteness before mutating accumulator state so failed calls leave scores intact.
        for (name, slice) in [
            ("gate_up_w", gate_up_w),
            ("gate_up_grad", gate_up_grad),
            ("down_w", down_w),
            ("down_grad", down_grad),
        ] {
            if slice.iter().any(|v| !v.is_finite()) {
                return Err(format!("layer {layer}: non-finite value in {name}"));
            }
        }

        let d_ff = self.d_ff;
        let dst = &mut self.scores[layer];
        for (w_row, g_row) in gate_up_w
            .chunks_exact(gu_cols)
            .zip(gate_up_grad.chunks_exact(gu_cols))
        {
            let (wg, wu) = w_row.split_at(d_ff);
            let (gg, gu) = g_row.split_at(d_ff);
            for j in 0..d_ff {
                let s_gate = (wg[j] as f64 * gg[j] as f64).abs();
                let s_up = (wu[j] as f64 * gu[j] as f64).abs();
                dst[j] += s_gate + s_up;
            }
        }

        for ((w_row, g_row), slot) in down_w
            .chunks_exact(d_model)
            .zip(down_grad.chunks_exact(d_model))
            .zip(dst.iter_mut())
        {
            let mut acc = 0.0f64;
            for (&w, &g) in w_row.iter().zip(g_row.iter()) {
                acc += (w as f64 * g as f64).abs();
            }
            *slot += acc;
        }

        Ok(())
    }

    /// Selects independent per-layer top-`target_d_ff` channels using deterministic
    /// `(score desc, channel_idx asc)` tie-breaking, then sorts each layer's kept indices
    /// back into strictly ascending original channel order.
    pub fn select_kept_channels(
        &self,
        target_d_ff: usize,
    ) -> Result<(Vec<Vec<usize>>, Vec<f32>), String> {
        if target_d_ff < 16 || !target_d_ff.is_multiple_of(16) || target_d_ff > self.d_ff {
            return Err(format!(
                "target_d_ff ({target_d_ff}) must be a multiple of 16 in 16..={}",
                self.d_ff
            ));
        }

        let mut kept_per_layer = Vec::with_capacity(self.n_layers);
        let mut retained_importance = Vec::with_capacity(self.n_layers);

        for (layer_idx, layer_scores) in self.scores.iter().enumerate() {
            if layer_scores.iter().any(|v| !v.is_finite()) {
                return Err(format!("layer {layer_idx}: non-finite accumulated score"));
            }

            let mut idx: Vec<usize> = (0..self.d_ff).collect();
            if target_d_ff < self.d_ff {
                idx.select_nth_unstable_by(target_d_ff - 1, |&a, &b| {
                    layer_scores[b]
                        .total_cmp(&layer_scores[a])
                        .then_with(|| a.cmp(&b))
                });
                idx.truncate(target_d_ff);
                idx.sort_unstable();
            }

            let total: f64 = layer_scores.iter().sum();
            let kept_sum: f64 = idx.iter().map(|&j| layer_scores[j]).sum();
            let retained = if total > 0.0 {
                (kept_sum / total).clamp(0.0, 1.0) as f32
            } else {
                1.0
            };

            kept_per_layer.push(idx);
            retained_importance.push(retained);
        }

        Ok((kept_per_layer, retained_importance))
    }

    /// Selects per-layer top-`target_d_ff` channels and structurally compacts `flat_weights`.
    pub fn prune_flat_weights(
        &self,
        cfg: &V4Config,
        flat_weights: &[f32],
        target_d_ff: usize,
    ) -> Result<(V4Config, Vec<f32>, TaylorPruneReport), String> {
        cfg.validate()?;
        if cfg.n_layers != self.n_layers || cfg.d_ff != self.d_ff {
            return Err(format!(
                "config (n_layers={}, d_ff={}) does not match accumulator (n_layers={}, d_ff={})",
                cfg.n_layers, cfg.d_ff, self.n_layers, self.d_ff
            ));
        }

        let (kept_channels, layer_retained_importance) = self.select_kept_channels(target_d_ff)?;
        let (new_cfg, new_weights) = compact_v4_ffn_weights(cfg, flat_weights, &kept_channels)?;

        let old_params = cfg.param_count();
        let new_params = new_cfg.param_count();
        let param_reduction_pct =
            ((old_params - new_params) as f64 / old_params as f64 * 100.0) as f32;

        let report = TaylorPruneReport {
            old_d_ff: cfg.d_ff,
            new_d_ff: target_d_ff,
            old_params,
            new_params,
            param_reduction_pct,
            kept_channels,
            layer_retained_importance,
        };
        Ok((new_cfg, new_weights, report))
    }

    /// Extracts all FFN `gate_up` and `down` weights + gradients from a Burn `V4Model<B>` in one
    /// batched `Transaction` (avoiding per-layer GPU sync stalls) and accumulates Taylor scores.
    #[cfg(feature = "burn-backend")]
    pub fn accumulate_v4_model_grads<B: burn_core::tensor::backend::AutodiffBackend>(
        &mut self,
        model: &cortex_nn::V4Model<B>,
        grads: &B::Gradients,
    ) -> Result<(), String> {
        use burn_core::tensor::Transaction;

        let cfg = model.config;
        if cfg.n_layers != self.n_layers || cfg.d_ff != self.d_ff {
            return Err(format!(
                "V4Model (n_layers={}, d_ff={}) does not match accumulator (n_layers={}, d_ff={})",
                cfg.n_layers, cfg.d_ff, self.n_layers, self.d_ff
            ));
        }

        let mut tx = Transaction::<B::InnerBackend>::default();
        for (l_idx, layer) in model.layers.iter().enumerate() {
            let gu_grad = layer
                .gate_up
                .weight
                .grad(grads)
                .ok_or_else(|| format!("layer {l_idx}: missing gate_up.weight gradient"))?;
            let dn_grad = layer
                .down
                .weight
                .grad(grads)
                .ok_or_else(|| format!("layer {l_idx}: missing down.weight gradient"))?;
            tx = tx
                .register(layer.gate_up.weight.val().inner())
                .register(gu_grad)
                .register(layer.down.weight.val().inner())
                .register(dn_grad);
        }

        let mut datas = tx.execute().into_iter();
        let mut extracted = Vec::with_capacity(self.n_layers);
        for l_idx in 0..self.n_layers {
            let gu_w = datas.next().expect("gu_w").convert::<f32>();
            let gu_g = datas.next().expect("gu_g").convert::<f32>();
            let dn_w = datas.next().expect("dn_w").convert::<f32>();
            let dn_g = datas.next().expect("dn_g").convert::<f32>();
            for (name, d) in [
                ("gate_up_w", &gu_w),
                ("gate_up_grad", &gu_g),
                ("down_w", &dn_w),
                ("down_grad", &dn_g),
            ] {
                if d.as_slice::<f32>()
                    .expect("f32")
                    .iter()
                    .any(|v| !v.is_finite())
                {
                    return Err(format!("layer {l_idx}: non-finite value in {name}"));
                }
            }
            extracted.push((gu_w, gu_g, dn_w, dn_g));
        }

        for (l_idx, (gu_w, gu_g, dn_w, dn_g)) in extracted.iter().enumerate() {
            self.accumulate_layer(
                l_idx,
                cfg.d_model,
                gu_w.as_slice::<f32>().expect("f32"),
                gu_g.as_slice::<f32>().expect("f32"),
                dn_w.as_slice::<f32>().expect("f32"),
                dn_g.as_slice::<f32>().expect("f32"),
            )?;
        }
        self.steps += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cortex_env::SplitMix64;
    use cortex_nn::{
        CbinFormat, CpuV4Net, CpuV4Scratch, CpuV4VnniBatchScratch, CpuV4VnniNet,
        CpuV4VnniScratch, PairBiasSpec, V4StateRef, mask_v4_ffn_weights,
    };

    #[test]
    fn taylor_accumulator_exact_scores_and_deterministic_tie_break() {
        let mut acc = TaylorChannelAccumulator::new(2, 32);
        let d_model = 2usize;
        let d_ff = 32usize;

        let mut gu_w = vec![0.0f32; d_model * 2 * d_ff];
        let mut gu_g = vec![0.0f32; d_model * 2 * d_ff];
        let mut dn_w = vec![0.0f32; d_ff * d_model];
        let mut dn_g = vec![0.0f32; d_ff * d_model];

        // Layer 0: give channels 20..32 strictly highest scores, and tie channels 0..20 at 1.0.
        for j in 0..d_ff {
            let weight = if j >= 20 { (j as f32) * 2.0 } else { 1.0 };
            // Row 0 gate: weight * 0.5, Row 1 up: -weight * 0.25, Down row j col 1: weight * 0.25
            gu_w[j] = weight;
            gu_g[j] = 0.5;
            gu_w[2 * d_ff + d_ff + j] = -weight;
            gu_g[2 * d_ff + d_ff + j] = 0.25;
            dn_w[j * d_model + 1] = weight;
            dn_g[j * d_model + 1] = -0.25;
        }
        acc.accumulate_layer(0, d_model, &gu_w, &gu_g, &dn_w, &dn_g)
            .expect("layer 0 step 1");
        acc.accumulate_layer(0, d_model, &gu_w, &gu_g, &dn_w, &dn_g)
            .expect("layer 0 step 2");

        // Each step contributes |w*0.5| + |-w*0.25| + |w*-0.25| = |w|; 2 steps = 2 * |w|.
        for j in 0..d_ff {
            let expected = if j >= 20 { (j as f64) * 4.0 } else { 2.0 };
            assert!(
                (acc.scores()[0][j] - expected).abs() < 1e-12,
                "ch {j}: got {} expected {expected}",
                acc.scores()[0][j]
            );
        }

        // Layer 1: all zeros -> tie-break must pick 0..16 in ascending order.
        let (kept, retained) = acc.select_kept_channels(16).expect("select top 16");
        // Layer 0: 12 channels (20..32) + 4 tie-broken lowest indices (0, 1, 2, 3), sorted ascending.
        let mut expected_l0 = vec![0, 1, 2, 3];
        expected_l0.extend(20..32);
        assert_eq!(kept[0], expected_l0);
        assert_eq!(kept[1], (0..16).collect::<Vec<_>>());
        assert!(retained[0] > 0.90 && retained[0] <= 1.0);
        assert_eq!(retained[1], 1.0);
    }

    #[test]
    fn taylor_accumulator_rejects_non_finite_and_invalid_args() {
        let mut acc = TaylorChannelAccumulator::new(2, 32);
        let gu_w = vec![1.0f32; 4 * 64];
        let gu_g = vec![0.5f32; 4 * 64];
        let dn_w = vec![1.0f32; 32 * 4];
        let dn_g = vec![0.5f32; 32 * 4];

        acc.accumulate_layer(0, 4, &gu_w, &gu_g, &dn_w, &dn_g)
            .expect("valid");
        let snapshot = acc.scores()[0].clone();

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_g = gu_g.clone();
            bad_g[7] = bad;
            assert!(acc.accumulate_layer(0, 4, &gu_w, &bad_g, &dn_w, &dn_g).is_err());
            assert_eq!(acc.scores()[0], snapshot, "failed call must not mutate scores");

            let mut bad_dw = dn_w.clone();
            bad_dw[3] = bad;
            assert!(acc.accumulate_layer(0, 4, &gu_w, &gu_g, &bad_dw, &dn_g).is_err());
            assert_eq!(acc.scores()[0], snapshot);
        }

        // Bad lengths & layer index.
        assert!(acc.accumulate_layer(2, 4, &gu_w, &gu_g, &dn_w, &dn_g).is_err());
        assert!(acc.accumulate_layer(0, 0, &[], &[], &[], &[]).is_err());
        assert!(acc.accumulate_layer(0, 4, &gu_w[..10], &gu_g, &dn_w, &dn_g).is_err());
        assert!(acc.accumulate_layer(0, 4, &gu_w, &gu_g, &dn_w, &dn_g[..10]).is_err());

        // Invalid target_d_ff.
        assert!(acc.select_kept_channels(0).is_err());
        assert!(acc.select_kept_channels(12).is_err());
        assert!(acc.select_kept_channels(24).is_err());
        assert!(acc.select_kept_channels(48).is_err());
    }

    #[test]
    fn taylor_prune_identity_and_compact_vs_masked_parity() {
        let cfg = V4Config::tactical_192x3();
        let net = CpuV4Net::deterministic_init(cfg, 12345).expect("init");
        let layout = cfg.layout();
        let mut acc = TaylorChannelAccumulator::new(cfg.n_layers, cfg.d_ff);

        let mut rng = SplitMix64::new(54321);
        for (l_idx, l) in layout.layers.iter().enumerate() {
            let gu_w = &net.weights()[l.gate_up.w_off..l.gate_up.w_off + l.gate_up.d_in * l.gate_up.d_out];
            let dn_w = &net.weights()[l.down.w_off..l.down.w_off + l.down.d_in * l.down.d_out];
            let gu_g: Vec<f32> = (0..gu_w.len()).map(|_| (rng.next_f32() - 0.5) * 0.02).collect();
            let dn_g: Vec<f32> = (0..dn_w.len()).map(|_| (rng.next_f32() - 0.5) * 0.02).collect();
            acc.accumulate_layer(l_idx, cfg.d_model, gu_w, &gu_g, dn_w, &dn_g)
                .expect("acc layer");
        }

        // M == F bit-exact identity.
        let (id_cfg, id_w, id_rep) = acc
            .prune_flat_weights(&cfg, net.weights(), cfg.d_ff)
            .expect("identity prune");
        assert_eq!(id_cfg, cfg);
        assert_eq!(id_w, net.weights());
        assert_eq!(id_rep.param_reduction_pct, 0.0);
        assert!(id_rep.layer_retained_importance.iter().all(|&r| (r - 1.0).abs() < 1e-6));

        // 512 -> 384 (-14.1% params) and 512 -> 256 (-28.1% params).
        for &(target_d_ff, expected_pct) in &[(384usize, 14.07f32), (256usize, 28.14f32)] {
            let prune_cfg = TaylorPruneConfig { target_d_ff };
            let (new_cfg, pruned_w, rep) = acc
                .prune_flat_weights(&cfg, net.weights(), prune_cfg.target_d_ff)
                .expect("prune");
            assert_eq!(new_cfg.d_ff, target_d_ff);
            assert_eq!(rep.old_d_ff, 512);
            assert_eq!(rep.new_d_ff, target_d_ff);
            assert_eq!(rep.old_params, 1_572_287);
            assert!(
                (rep.param_reduction_pct - expected_pct).abs() < 0.05,
                "target={target_d_ff}: pct={}",
                rep.param_reduction_pct
            );

            let masked_w =
                mask_v4_ffn_weights(&cfg, net.weights(), &rep.kept_channels).expect("mask");
            let net_p = CpuV4Net::from_weights(new_cfg, pruned_w).expect("pruned net");
            let net_m = CpuV4Net::from_weights(cfg, masked_w).expect("masked net");

            let ent = vec![0.25f32; 16 * cfg.entity_dim];
            let mask = vec![1.0f32; 16];
            let pairs = vec![0u32; 16 * 16];
            let goal = vec![0.1f32; cfg.goal_dim];
            let mut sp = CpuV4Scratch::for_config(&new_cfg, 16, 4, 2);
            let mut sm = CpuV4Scratch::for_config(&cfg, 16, 4, 2);
            net_p.forward_trunk(&ent, &mask, &pairs, &goal, &mut sp);
            net_m.forward_trunk(&ent, &mask, &pairs, &goal, &mut sm);
            let vp = net_p.forward_value(&mut sp);
            let vm = net_m.forward_value(&mut sm);
            assert!(
                (vp.value_unit - vm.value_unit).abs() < 1e-5,
                "value diff: {}",
                (vp.value_unit - vm.value_unit).abs()
            );
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn taylor_prune_burn_ndarray_end_to_end() {
        use burn_autodiff::Autodiff;
        use burn_core::tensor::{Int, Tensor, TensorData};
        use burn_ndarray::NdArray;
        use cortex_nn::V4Model;

        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        let cfg = V4Config::for_domain(16, 8, 4, 32, 32, 2, 2, 512, 16).with_smolgen(true);
        let model = V4Model::<B>::new(cfg, &device);

        let b = 2usize;
        let n = 6usize;
        let a = 4usize;
        let mut rng = SplitMix64::new(2525);
        let ent = Tensor::<B, 3>::from_data(
            TensorData::new(
                (0..b * n * cfg.entity_dim).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>(),
                [b, n, cfg.entity_dim],
            ),
            &device,
        );
        let mask = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; b * n], [b, n]), &device);
        let pairs = Tensor::<B, 3, Int>::from_data(
            TensorData::new(
                (0..b * n * n).map(|i| (i % 100) as i64).collect::<Vec<_>>(),
                [b, n, n],
            ),
            &device,
        );
        let goal = Tensor::<B, 2>::from_data(
            TensorData::new(
                (0..b * cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>(),
                [b, cfg.goal_dim],
            ),
            &device,
        );
        let acts = Tensor::<B, 3>::from_data(
            TensorData::new(
                (0..b * a * cfg.action_dim).map(|_| rng.next_f32() - 0.5).collect::<Vec<_>>(),
                [b, a, cfg.action_dim],
            ),
            &device,
        );
        let a_idx = Tensor::<B, 2, Int>::from_data(
            TensorData::new((0..b * a).map(|i| (i % n) as i64).collect::<Vec<_>>(), [b, a]),
            &device,
        );
        let t_idx = Tensor::<B, 2, Int>::from_data(
            TensorData::new((0..b * a).map(|i| ((i + 1) % n) as i64).collect::<Vec<_>>(), [b, a]),
            &device,
        );

        let out = model.forward(
            ent.clone(),
            mask.clone(),
            pairs.clone(),
            Some(goal.clone()),
            acts.clone(),
            a_idx.clone(),
            t_idx.clone(),
        );
        let loss = (out.value.hl_logits.clone() * out.value.hl_logits).mean()
            + (out.policy_q.policy_logits.clone() * out.policy_q.policy_logits).mean()
            + (out.policy_q.sibling_q.clone() * out.policy_q.sibling_q).mean();
        let grads = loss.backward();

        let mut acc = TaylorChannelAccumulator::new(cfg.n_layers, cfg.d_ff);
        acc.accumulate_v4_model_grads(&model, &grads)
            .expect("accumulate_v4_model_grads");
        assert_eq!(acc.steps(), 1);
        assert!(acc.scores().iter().all(|ls| ls.iter().any(|&s| s > 0.0)));

        let flat = model.flatten_weights();
        let (pruned_cfg, pruned_flat, report) = acc
            .prune_flat_weights(&cfg, &flat, 384)
            .expect("prune 512 -> 384");
        assert_eq!(pruned_cfg.d_ff, 384);
        assert!(report.param_reduction_pct > 0.0);

        let masked_flat =
            mask_v4_ffn_weights(&cfg, &flat, &report.kept_channels).expect("mask flat");

        type EvalB = NdArray<f32>;
        let m_pruned = V4Model::<EvalB>::new(pruned_cfg, &device)
            .load_weights_from_flat(&pruned_flat, &device)
            .expect("reload pruned V4Model");
        let m_masked = V4Model::<EvalB>::new(cfg, &device)
            .load_weights_from_flat(&masked_flat, &device)
            .expect("reload masked V4Model");

        let op = m_pruned.forward(
            ent.clone().inner(),
            mask.clone().inner(),
            pairs.clone().inner(),
            Some(goal.clone().inner()),
            acts.clone().inner(),
            a_idx.clone().inner(),
            t_idx.clone().inner(),
        );
        let om = m_masked.forward(
            ent.inner(),
            mask.inner(),
            pairs.inner(),
            Some(goal.inner()),
            acts.inner(),
            a_idx.inner(),
            t_idx.inner(),
        );

        let max_diff = |x: Vec<f32>, y: Vec<f32>| -> f32 {
            x.iter()
                .zip(y.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        let d_tok = max_diff(
            op.tokens.into_data().to_vec().unwrap(),
            om.tokens.into_data().to_vec().unwrap(),
        );
        let d_hl = max_diff(
            op.value.hl_logits.into_data().to_vec().unwrap(),
            om.value.hl_logits.into_data().to_vec().unwrap(),
        );
        let d_pol = max_diff(
            op.policy_q.policy_logits.into_data().to_vec().unwrap(),
            om.policy_q.policy_logits.into_data().to_vec().unwrap(),
        );
        let d_q = max_diff(
            op.policy_q.sibling_q.into_data().to_vec().unwrap(),
            om.policy_q.sibling_q.into_data().to_vec().unwrap(),
        );
        assert!(
            d_tok < 1e-5 && d_hl < 1e-5 && d_pol < 1e-5 && d_q < 1e-5,
            "Burn NdArray pruned vs masked diffs: tok={d_tok} hl={d_hl} pol={d_pol} q={d_q}"
        );
    }

    #[test]
    #[ignore]
    fn wave25a_taylor_prune_bench() {
        use std::hint::black_box;
        use std::time::Instant;

        let base_cfg = V4Config::tactical_192x3();
        let base_fp32 = CpuV4Net::deterministic_init(base_cfg, 2026).expect("init");
        let layout = base_cfg.layout();
        let mut acc = TaylorChannelAccumulator::new(base_cfg.n_layers, base_cfg.d_ff);

        let mut rng = SplitMix64::new(9001);
        for (l_idx, l) in layout.layers.iter().enumerate() {
            let gu_w = &base_fp32.weights()
                [l.gate_up.w_off..l.gate_up.w_off + l.gate_up.d_in * l.gate_up.d_out];
            let dn_w = &base_fp32.weights()
                [l.down.w_off..l.down.w_off + l.down.d_in * l.down.d_out];
            let gu_g: Vec<f32> = (0..gu_w.len()).map(|_| (rng.next_f32() - 0.5) * 0.05).collect();
            let dn_g: Vec<f32> = (0..dn_w.len()).map(|_| (rng.next_f32() - 0.5) * 0.05).collect();
            acc.accumulate_layer(l_idx, base_cfg.d_model, gu_w, &gu_g, dn_w, &dn_g)
                .expect("acc");
        }

        let make_state = |n_ent: usize, n_act: usize, seed: u64| {
            let mut r = SplitMix64::new(seed);
            let entities: Vec<f32> = (0..n_ent * base_cfg.entity_dim)
                .map(|_| r.next_f32() * 2.0 - 1.0)
                .collect();
            let mask = vec![1.0f32; n_ent];
            let mut pairs = Vec::with_capacity(n_ent * n_ent);
            for i in 0..n_ent {
                for j in 0..n_ent {
                    pairs.push(PairBiasSpec::pack_pair_code(
                        ((i * 5 + j * 3) % 16) as u8,
                        ((i + j) % 2) as u8,
                        ((i * 2 + j) % 2) as u8,
                        ((i ^ j) % 2) as u8,
                        ((i + 2 * j) % 9) as u8,
                        if i == j || i == 0 || j == 0 { 1 } else { 0 },
                    ));
                }
            }
            let goal: Vec<f32> = (0..base_cfg.goal_dim).map(|_| r.next_f32() - 0.5).collect();
            let actions: Vec<f32> = (0..n_act * base_cfg.action_dim)
                .map(|_| r.next_f32() * 2.0 - 1.0)
                .collect();
            let a_idx: Vec<i16> = (0..n_act).map(|a| (a % n_ent) as i16).collect();
            let t_idx: Vec<i16> = (0..n_act).map(|a| ((a * 3 + 1) % n_ent) as i16).collect();
            (entities, mask, pairs, goal, actions, a_idx, t_idx)
        };

        let a = 16usize;
        let single_inputs = [
            (16usize, make_state(16, a, 11)),
            (32usize, make_state(32, a, 22)),
            (64usize, make_state(64, a, 33)),
        ];
        let batch_n16: Vec<_> = (0..8).map(|i| make_state(16, a, 100 + i as u64)).collect();
        let batch_n32: Vec<_> = (0..4).map(|i| make_state(32, a, 200 + i as u64)).collect();
        let batch_n64: Vec<_> = (0..2).map(|i| make_state(64, a, 300 + i as u64)).collect();

        let targets = [512usize, 384, 256];
        let mut models = Vec::with_capacity(targets.len());
        for &target_d_ff in &targets {
            let (cfg, flat, rep) = acc
                .prune_flat_weights(&base_cfg, base_fp32.weights(), target_d_ff)
                .expect("prune");
            let fp32 = CpuV4Net::from_weights(cfg, flat).expect("fp32");
            let vnni = CpuV4VnniNet::from_cpu_v4(fp32.clone());

            let p_w8 =
                std::env::temp_dir().join(format!("cortex_wave25a_bench_{target_d_ff}_w8.cbin"));
            let p_w4 =
                std::env::temp_dir().join(format!("cortex_wave25a_bench_{target_d_ff}_w4.cbin"));
            fp32.save_cbin_v5_compressed(&p_w8, CbinFormat::W8)
                .expect("save w8");
            fp32.save_cbin_v5_compressed(&p_w4, CbinFormat::W4Group32)
                .expect("save w4");
            let w8_bytes = std::fs::metadata(&p_w8).expect("w8 meta").len();
            let w4_bytes = std::fs::metadata(&p_w4).expect("w4 meta").len();
            let _ = std::fs::remove_file(&p_w8);
            let _ = std::fs::remove_file(&p_w4);

            models.push((target_d_ff, cfg, rep, vnni, w8_bytes, w4_bytes));
        }

        // Tightly interleave 512/384/256 per (mode, N) across 15 rounds so transient background CPU load
        // affects all widths identically and min-of-15 captures the clean steady-state floor.
        let mut single_best = [[f64::INFINITY; 3]; 3];
        let mut batch_best = [[f64::INFINITY; 3]; 3];

        let zero_val = cortex_nn::CpuV4Value {
            value_unit: 0.0,
            aux_probs: [0.0; cortex_nn::MAX_V4_AUX_PROBS],
            aux_probs_len: 0,
            aux_scalars: [0.0; cortex_nn::MAX_V4_AUX_SCALARS],
            aux_scalars_len: 0,
        };

        let mut single_scratches: Vec<_> = models
            .iter()
            .map(|(_, cfg, _, _, _, _)| CpuV4VnniScratch::for_config(cfg, 64, a, 2))
            .collect();

        for (m_idx, (_, _, _, vnni, _, _)) in models.iter().enumerate() {
            let (ent, mask, pairs, goal, acts, a_idx, t_idx) = &single_inputs[0].1;
            for _ in 0..16 {
                vnni.forward_trunk(ent, mask, pairs, goal, &mut single_scratches[m_idx]);
                let v = vnni.forward_value(&mut single_scratches[m_idx]);
                let (p, q) = vnni.forward_policy_q(acts, a_idx, t_idx, &mut single_scratches[m_idx]);
                black_box((v.value_unit, p[0], q[0]));
            }
        }

        for (idx, (n_ent, (ent, mask, pairs, goal, acts, a_idx, t_idx))) in
            single_inputs.iter().enumerate()
        {
            let iters = match *n_ent {
                16 => 160,
                32 => 80,
                _ => 40,
            };
            for _round in 0..15 {
                for (m_idx, (_, _, _, vnni, _, _)) in models.iter().enumerate() {
                    let sc = &mut single_scratches[m_idx];
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        vnni.forward_trunk(
                            black_box(ent),
                            black_box(mask),
                            black_box(pairs),
                            black_box(goal),
                            sc,
                        );
                        let v = vnni.forward_value(sc);
                        let (p, q) = vnni.forward_policy_q(acts, a_idx, t_idx, sc);
                        black_box((v.value_unit, p[0], q[0]));
                    }
                    let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    if us < single_best[m_idx][idx] {
                        single_best[m_idx][idx] = us;
                    }
                }
            }
        }

        for (idx, (n_ent, states, iters)) in [
            (16usize, &batch_n16, 60usize),
            (32usize, &batch_n32, 50usize),
            (64usize, &batch_n64, 40usize),
        ]
        .into_iter()
        .enumerate()
        {
            let refs: Vec<V4StateRef<'_>> = states
                .iter()
                .map(|s| V4StateRef {
                    entities_flat: &s.0,
                    entity_mask: &s.1,
                    pair_codes: &s.2,
                    goal: &s.3,
                })
                .collect();
            let mut batch_scratches: Vec<_> = models
                .iter()
                .map(|(_, _, _, vnni, _, _)| CpuV4VnniBatchScratch::for_net(vnni, refs.len(), n_ent))
                .collect();
            let mut vals = vec![zero_val; refs.len()];
            for _round in 0..15 {
                for (m_idx, (_, _, _, vnni, _, _)) in models.iter().enumerate() {
                    let bsc = &mut batch_scratches[m_idx];
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        vnni.eval_batch(black_box(&refs), bsc, &mut vals);
                        black_box(vals[0].value_unit);
                    }
                    let us_per_state =
                        t0.elapsed().as_secs_f64() * 1e6 / (iters * refs.len()) as f64;
                    if us_per_state < batch_best[m_idx][idx] {
                        batch_best[m_idx][idx] = us_per_state;
                    }
                }
            }
        }

        let base_single = single_best[0];
        let base_batch = batch_best[0];

        println!("=== Wave 25A Taylor Pruning Zen-5 VNNI Bench (tactical_192x3, A={a}, interleaved min-of-15) ===");
        for (m_idx, (target_d_ff, _, rep, vnni, w8_bytes, w4_bytes)) in models.iter().enumerate() {
            let single_us = single_best[m_idx];
            let batch_us = batch_best[m_idx];
            println!(
                "d_ff={target_d_ff:3} | params={:7} (-{:4.1}%) | w8={:7} B | w4g32={:6} B | resident={:7} B",
                rep.new_params,
                rep.param_reduction_pct,
                w8_bytes,
                w4_bytes,
                vnni.resident_bytes()
            );
            println!(
                "  single trunk+pol (us/state): N16={:6.2} ({:.2}x) | N32={:6.2} ({:.2}x) | N64={:6.2} ({:.2}x)",
                single_us[0],
                base_single[0] / single_us[0],
                single_us[1],
                base_single[1] / single_us[1],
                single_us[2],
                base_single[2] / single_us[2],
            );
            println!(
                "  eval_batch val   (us/state): N16xB8={:6.2} ({:.2}x) | N32xB4={:6.2} ({:.2}x) | N64xB2={:6.2} ({:.2}x)",
                batch_us[0],
                base_batch[0] / batch_us[0],
                batch_us[1],
                base_batch[1] / batch_us[1],
                batch_us[2],
                base_batch[2] / batch_us[2],
            );
        }
    }
}
