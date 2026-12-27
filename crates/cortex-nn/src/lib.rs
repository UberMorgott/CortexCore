//! Configurable Entity-Set Soft-MoE neural architecture, `.cbin` binary checkpoints,
//! zero-dep Zen-5 AVX-512F / AVX2 / scalar `CpuNet`, and optional Burn GPU/CPU trainer.

pub mod config;
pub mod cpu_net;
pub mod math;
pub mod simd;

#[cfg(feature = "burn-backend")]
pub mod burn_model;

pub use config::{
    CBIN_MAGIC, CBIN_VERSION, HL_VMAX, HL_VMIN, LAYER_NORM_EPS, ModelConfig, WeightLayout,
    load_cbin, save_cbin,
};
pub use cpu_net::{CpuNet, CpuScratch, CpuValueDecoded};
pub use math::{
    erf_f32, gelu_f32, hl_gauss_bin_centers, hl_gauss_expectation, hl_gauss_target,
    hl_gauss_target_into, router_entropy, sigmoid_f32,
};
pub use simd::{SimdTier, active_tier};

#[cfg(feature = "burn-backend")]
pub use burn_model::{
    EntitySetSoftMoE, GpuEma, MultiTaskLosses, NetOutput, SimBaResBlock, ValueOutput,
    compute_multitask_losses, compute_ranking_loss,
};

#[cfg(test)]
mod tests {
    use super::*;
    use cortex_env::{FeatureSchema, SplitMix64};

    fn test_config() -> ModelConfig {
        let schema = FeatureSchema::new("test_domain", 24, 16, 8);
        ModelConfig {
            entity_dim: schema.entity_dim,
            action_dim: schema.action_dim,
            goal_dim: schema.goal_dim,
            d_model: 64,
            num_heads: 4,
            num_experts: 4,
            value_bins: 51,
            num_aux_heads: 4,
            schema_hash: schema.schema_hash,
        }
    }

    #[test]
    fn cbin_bit_exact_roundtrip_and_schema_validation() {
        let cfg = test_config();
        let net = CpuNet::deterministic_init(cfg, 777).expect("init");
        let path = std::env::temp_dir().join("cortex_core_test_roundtrip.cbin");
        net.save_cbin(&path).expect("save cbin");

        let loaded = CpuNet::load_cbin(&path, Some(cfg.schema_hash)).expect("load matching schema");
        assert_eq!(loaded.config(), net.config());
        assert_eq!(loaded.weights(), net.weights());

        let mismatch = CpuNet::load_cbin(&path, Some(cfg.schema_hash ^ 1));
        assert!(mismatch.is_err(), "schema_hash mismatch must be rejected");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn simd_active_tier_matches_scalar_reference() {
        let cfg = test_config();
        let net_simd = CpuNet::deterministic_init(cfg, 1234).expect("init");
        let net_scalar = net_simd.clone().with_tier(SimdTier::Scalar);

        let mut rng = SplitMix64::new(99);
        let n_ent = 7usize;
        let n_act = 11usize;
        let entities: Vec<f32> = (0..n_ent * cfg.entity_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let mask = vec![1.0f32; n_ent];
        let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32()).collect();
        let actions: Vec<f32> = (0..n_act * cfg.action_dim)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();

        let mut s_simd = CpuScratch::for_config(&cfg, n_ent);
        let mut s_ref = CpuScratch::for_config(&cfg, n_ent);

        let v_simd = net_simd.eval_state_raw(&entities, &mask, &goal, &mut s_simd);
        let v_ref = net_scalar.eval_state_raw(&entities, &mask, &goal, &mut s_ref);

        assert!(
            (v_simd.value_unit - v_ref.value_unit).abs() < 1e-4,
            "value drift: {} vs {} (tier={:?})",
            v_simd.value_unit,
            v_ref.value_unit,
            net_simd.tier()
        );
        for i in 0..cfg.num_aux_heads {
            assert!(
                (v_simd.aux[i] - v_ref.aux[i]).abs() < 1e-4,
                "aux[{i}] drift: {} vs {}",
                v_simd.aux[i],
                v_ref.aux[i]
            );
        }

        let mut p_simd = Vec::new();
        let mut p_ref = Vec::new();
        net_simd.forward_priors_scratch(n_act, &actions, &goal, &mut s_simd, &mut p_simd);
        net_scalar.forward_priors_scratch(n_act, &actions, &goal, &mut s_ref, &mut p_ref);
        assert_eq!(p_simd.len(), n_act);
        for i in 0..n_act {
            assert!(
                (p_simd[i] - p_ref[i]).abs() < 1e-4,
                "prior[{i}] drift: {} vs {}",
                p_simd[i],
                p_ref[i]
            );
        }
    }

    #[test]
    fn hl_gauss_target_recovers_expectation() {
        for &y in &[-0.9f32, -0.35, 0.0, 0.42, 0.85] {
            let probs = hl_gauss_target(y, 51);
            let sum: f32 = probs.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
            let logits: Vec<f32> = probs.iter().map(|&p| p.max(1e-12).ln()).collect();
            let rec = hl_gauss_expectation(&logits);
            assert!((rec - y).abs() < 0.03, "y={y}, recovered={rec}");
        }
    }

    #[cfg(feature = "burn-ndarray")]
    #[test]
    fn burn_model_matches_cpu_net_and_ranking_backprops() {
        use burn::backend::{Autodiff, NdArray};
        use burn::tensor::{Tensor, TensorData};

        type B = Autodiff<NdArray<f32>>;
        let device = Default::default();
        let cfg = test_config();

        let model = EntitySetSoftMoE::<B>::new(cfg, &device);
        let cpu = model.to_cpu_net();

        let mut rng = SplitMix64::new(314);
        let n_ent = 5usize;
        let n_act = 6usize;
        let entities: Vec<f32> = (0..n_ent * cfg.entity_dim)
            .map(|_| rng.next_f32() - 0.5)
            .collect();
        let mask = vec![1.0f32; n_ent];
        let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32()).collect();
        let actions: Vec<f32> = (0..n_act * cfg.action_dim)
            .map(|_| rng.next_f32() - 0.5)
            .collect();

        let mut scratch = CpuScratch::for_config(&cfg, n_ent);
        let cpu_val = cpu.eval_state_raw(&entities, &mask, &goal, &mut scratch);
        let mut cpu_pri = Vec::new();
        cpu.forward_priors_scratch(n_act, &actions, &goal, &mut scratch, &mut cpu_pri);

        let ent_t = Tensor::<B, 3>::from_data(
            TensorData::new(entities.clone(), [1, n_ent, cfg.entity_dim]),
            &device,
        );
        let mask_t = Tensor::<B, 2>::from_data(TensorData::new(mask.clone(), [1, n_ent]), &device);
        let goal_t = Tensor::<B, 2>::from_data(TensorData::new(goal.clone(), [1, cfg.goal_dim]), &device);
        let act_t = Tensor::<B, 3>::from_data(
            TensorData::new(actions, [1, n_act, cfg.action_dim]),
            &device,
        );

        let out = model.forward(ent_t, mask_t, Some(goal_t), act_t);
        let gpu_val_logits = out.value.value_logits.into_data().to_vec::<f32>().unwrap();
        let gpu_val = hl_gauss_expectation(&gpu_val_logits);
        assert!(
            (gpu_val - cpu_val.value_unit).abs() < 1e-4,
            "Burn vs CpuNet value drift: {gpu_val} vs {}",
            cpu_val.value_unit
        );
        let gpu_pri = out.prior_logits.into_data().to_vec::<f32>().unwrap();
        for i in 0..n_act {
            assert!(
                (gpu_pri[i] - cpu_pri[i]).abs() < 1e-4,
                "Burn vs CpuNet prior[{i}] drift: {} vs {}",
                gpu_pri[i],
                cpu_pri[i]
            );
        }

        // Verify GpuEma update + L_rank backward pass.
        let mut ema = GpuEma::new(model.clone());
        ema.update(&model, 0.995);
        assert_eq!(ema.steps(), 1);

        let pair_ent: Vec<f32> = entities.iter().chain(entities.iter()).copied().collect();
        let pair_mask: Vec<f32> = mask.iter().chain(mask.iter()).copied().collect();
        let pair_goal: Vec<f32> = goal.iter().chain(goal.iter()).copied().collect();
        let rk = compute_ranking_loss(
            &model,
            Tensor::from_data(TensorData::new(pair_ent, [2, n_ent, cfg.entity_dim]), &device),
            Tensor::from_data(TensorData::new(pair_mask, [2, n_ent]), &device),
            Some(Tensor::from_data(TensorData::new(pair_goal, [2, cfg.goal_dim]), &device)),
            Tensor::from_data(TensorData::new(vec![12.0f32], [1]), &device),
            Tensor::from_data(TensorData::new(vec![1.0f32], [1]), &device),
            Tensor::from_data(TensorData::new(vec![1.0f32], [1]), &device),
            100.0,
        );
        let rk_val = rk.clone().into_data().to_vec::<f32>().unwrap()[0];
        assert!(rk_val.is_finite() && rk_val > 0.0);
        let grads = rk.backward();
        assert!(model.val_fc2.weight.grad(&grads).is_some());
        assert!(model.enc_linear.weight.grad(&grads).is_some());
    }
}
