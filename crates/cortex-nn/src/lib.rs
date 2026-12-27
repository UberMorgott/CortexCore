//! Configurable Entity-Set Soft-MoE neural architecture, `.cbin` v2 binary checkpoints,
//! legacy `PPNN v3` importer, thin C-ABI, zero-dep Zen-5 AVX-512F / AVX2 / scalar `CpuNet`,
//! and optional Burn GPU/CPU trainer.

pub mod config;
pub mod cpu_net;
pub mod ffi;
pub mod legacy;
pub mod math;
pub mod simd;

#[cfg(feature = "burn-backend")]
pub mod burn_model;

pub use config::{
    CBIN_MAGIC, CBIN_VERSION, CbinDtype, CbinHeader, HL_VMAX, HL_VMIN, LAYER_NORM_EPS, ModelConfig,
    OutputSchema, WeightLayout, bf16_to_f32, f32_to_bf16, load_cbin, load_cbin_with_header,
    read_cbin_header, save_cbin, save_cbin_with_options,
};
pub use cpu_net::{CpuNet, CpuScratch, CpuValueDecoded};
pub use ffi::{
    CORTEX_NN_ERR_ARGS, CORTEX_NN_ERR_IO, CORTEX_NN_ERR_NULL, CORTEX_NN_ERR_PANIC,
    CORTEX_NN_ERR_SCHEMA, CORTEX_NN_OK, CortexNnHandle, cortex_nn_eval_tensors, cortex_nn_free,
    cortex_nn_init,
};
pub use legacy::{
    PPNN_MAGIC, PPNN_V3_FILE_BYTES, PPNN_V3_PARAMS, PPNN_V3_VERSION, import_legacy_ppnn_v3,
    legacy_ppnn_v3_config, write_legacy_ppnn_v3,
};
pub use math::{
    erf_f32, gelu_f32, hl_gauss_bin_centers, hl_gauss_expectation, hl_gauss_target,
    hl_gauss_target_into, router_entropy, sigmoid_f32,
};
pub use simd::{SimdTier, active_tier};

#[cfg(feature = "burn-backend")]
pub use burn_model::{
    EntitySetSoftMoE, GpuEma, MultiTaskLosses, NetOutput, SimBaResBlock, ValueOutput,
    compute_multitask_losses, compute_ranking_loss, compute_ranking_loss_with_centers,
    hl_bin_centers_tensor,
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
    fn cbin_v2_f32_bf16_header_and_validation() {
        let cfg = test_config();
        let net = CpuNet::deterministic_init(cfg, 777).expect("init");
        let path_f32 = std::env::temp_dir().join("cortex_core_test_v2_f32.cbin");
        let path_bf16 = std::env::temp_dir().join("cortex_core_test_v2_bf16.cbin");

        net.save_cbin(&path_f32).expect("save f32 cbin");
        let hdr = read_cbin_header(&path_f32).expect("read header");
        assert_eq!(hdr.version, CBIN_VERSION);
        assert_eq!(hdr.dtype, CbinDtype::F32);
        assert_eq!(hdr.output_schema, OutputSchema::HlGaussWithAux);
        assert_eq!(hdr.payload_len, (net.param_count() * 4) as u64);

        let loaded = CpuNet::load_cbin(&path_f32, Some(cfg.schema_hash)).expect("load matching schema");
        assert_eq!(loaded.config(), net.config());
        assert_eq!(loaded.weights(), net.weights());

        // Strict schema_hash rejection.
        let mismatch = CpuNet::load_cbin(&path_f32, Some(cfg.schema_hash ^ 1));
        assert!(mismatch.is_err(), "schema_hash mismatch must be rejected");

        // Corrupt payload_len in header (bytes 60..68) -> must reject.
        let mut raw = std::fs::read(&path_f32).expect("read bytes");
        let bad_len = hdr.payload_len + 4;
        raw[60..68].copy_from_slice(&bad_len.to_le_bytes());
        let path_bad = std::env::temp_dir().join("cortex_core_test_v2_badlen.cbin");
        std::fs::write(&path_bad, &raw).expect("write corrupt");
        assert!(CpuNet::load_cbin(&path_bad, Some(cfg.schema_hash)).is_err());

        // BF16 roundtrip halves payload size and stays within bf16 mantissa tolerance.
        net.save_cbin_with_options(&path_bf16, CbinDtype::Bf16, OutputSchema::ScalarWithAux)
            .expect("save bf16 cbin");
        let hdr_bf = read_cbin_header(&path_bf16).expect("read bf16 header");
        assert_eq!(hdr_bf.dtype, CbinDtype::Bf16);
        assert_eq!(hdr_bf.output_schema, OutputSchema::ScalarWithAux);
        assert_eq!(hdr_bf.payload_len, (net.param_count() * 2) as u64);

        let loaded_bf = CpuNet::load_cbin(&path_bf16, Some(cfg.schema_hash)).expect("load bf16");
        let max_err = loaded_bf
            .weights()
            .iter()
            .zip(net.weights().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-2, "bf16 max weight error too high: {max_err}");

        let _ = std::fs::remove_file(&path_f32);
        let _ = std::fs::remove_file(&path_bf16);
        let _ = std::fs::remove_file(&path_bad);
    }

    #[test]
    fn legacy_ppnn_v3_synthetic_and_optional_real_model_import() {
        let cfg = legacy_ppnn_v3_config();
        assert_eq!(cfg.param_count(), PPNN_V3_PARAMS);

        // 1. Synthetic PPNN-v3 fixture (CI-safe, deterministic, exact 1,790,996 B).
        let synth = CpuNet::deterministic_init(cfg, 2026).expect("init ppnn v3 config");
        let synth_path = std::env::temp_dir().join("cortex_core_test_legacy_ppnn_v3.bin");
        write_legacy_ppnn_v3(&synth_path, synth.weights()).expect("write legacy v3");
        let meta = std::fs::metadata(&synth_path).expect("metadata");
        assert_eq!(meta.len() as usize, PPNN_V3_FILE_BYTES);

        let imported = import_legacy_ppnn_v3(&synth_path).expect("import synthetic v3");
        assert_eq!(imported.param_count(), PPNN_V3_PARAMS);
        assert_eq!(imported.weights(), synth.weights());

        let mut scratch = CpuScratch::for_config(imported.config(), 8);
        let ent = vec![0.25f32; 4 * 80];
        let mask = vec![1.0f32; 4];
        let goal = vec![0.5f32; 16];
        let acts = vec![0.1f32; 6 * 64];
        let v1 = imported.eval_state_raw(&ent, &mask, &goal, &mut scratch);
        let mut p1 = Vec::new();
        imported.forward_priors_scratch(6, &acts, &goal, &mut scratch, &mut p1);
        assert!(v1.value_unit.is_finite());
        assert_eq!(v1.aux_len, 10);
        assert!(p1.iter().all(|x| x.is_finite()));

        // Convert legacy -> .cbin v2 and verify bit-exact parity.
        let cbin_path = std::env::temp_dir().join("cortex_core_test_legacy_converted.cbin");
        imported.save_cbin(&cbin_path).expect("save converted cbin");
        let reloaded = CpuNet::load_cbin(&cbin_path, Some(cfg.schema_hash)).expect("reload cbin");
        assert_eq!(reloaded.weights(), imported.weights());
        let _ = std::fs::remove_file(&synth_path);
        let _ = std::fs::remove_file(&cbin_path);

        // 2. Smoke-verify real Phoenix Point PPNN-v3 checkpoint if present on this machine.
        let real_path = std::path::Path::new(r"E:\DEV\PhoenixPoint\AI\cortex-rs\models\ppnn-v3-final.bin");
        if real_path.exists() {
            let real_meta = std::fs::metadata(real_path).expect("real metadata");
            assert_eq!(real_meta.len() as usize, PPNN_V3_FILE_BYTES);
            let real_net = import_legacy_ppnn_v3(real_path).expect("import real ppnn-v3-final.bin");
            assert_eq!(real_net.param_count(), PPNN_V3_PARAMS);
            let v = real_net.eval_state_raw(&ent, &mask, &goal, &mut scratch);
            let mut pri = Vec::new();
            real_net.forward_priors_scratch(6, &acts, &goal, &mut scratch, &mut pri);
            assert!(v.value_unit.is_finite() && (-1.0..=1.0).contains(&v.value_unit));
            assert!(pri.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn thin_c_abi_roundtrip_and_error_checks() {
        use std::ffi::CString;

        let cfg = test_config();
        let net = CpuNet::deterministic_init(cfg, 888).expect("init");
        let path = std::env::temp_dir().join("cortex_core_test_ffi.cbin");
        net.save_cbin(&path).expect("save cbin");
        let c_path = CString::new(path.to_str().unwrap()).unwrap();

        let mut handle: *mut CortexNnHandle = core::ptr::null_mut();
        // Null pointer rejected.
        let rc_null = unsafe { cortex_nn_init(core::ptr::null(), 0, 0, &mut handle) };
        assert_eq!(rc_null, CORTEX_NN_ERR_NULL);

        // Schema mismatch rejected.
        let rc_bad = unsafe { cortex_nn_init(c_path.as_ptr(), cfg.schema_hash ^ 7, 1, &mut handle) };
        assert_eq!(rc_bad, CORTEX_NN_ERR_SCHEMA);
        assert!(handle.is_null());

        // Valid load.
        let rc_ok = unsafe { cortex_nn_init(c_path.as_ptr(), cfg.schema_hash, 1, &mut handle) };
        assert_eq!(rc_ok, CORTEX_NN_OK);
        assert!(!handle.is_null());

        let mut rng = SplitMix64::new(321);
        let n_ent = 5usize;
        let n_act = 7usize;
        let entities: Vec<f32> = (0..n_ent * cfg.entity_dim).map(|_| rng.next_f32() - 0.5).collect();
        let mask = vec![1.0f32; n_ent];
        let goal: Vec<f32> = (0..cfg.goal_dim).map(|_| rng.next_f32()).collect();
        let actions: Vec<f32> = (0..n_act * cfg.action_dim).map(|_| rng.next_f32() - 0.5).collect();

        let mut out_val = 0.0f32;
        let mut out_aux = vec![0.0f32; cfg.num_aux_heads];
        let mut out_priors = vec![0.0f32; n_act];
        let rc_eval = unsafe {
            cortex_nn_eval_tensors(
                handle,
                entities.as_ptr(),
                mask.as_ptr(),
                n_ent,
                goal.as_ptr(),
                cfg.goal_dim,
                actions.as_ptr(),
                n_act,
                &mut out_val,
                out_aux.as_mut_ptr(),
                out_aux.len(),
                out_priors.as_mut_ptr(),
            )
        };
        assert_eq!(rc_eval, CORTEX_NN_OK);

        // Bit-exact match against direct CpuNet.
        let mut scratch = CpuScratch::for_config(&cfg, n_ent);
        let ref_val = net.eval_state_raw(&entities, &mask, &goal, &mut scratch);
        let mut ref_priors = Vec::new();
        net.forward_priors_scratch(n_act, &actions, &goal, &mut scratch, &mut ref_priors);
        assert_eq!(out_val, ref_val.value_unit);
        assert_eq!(out_aux.as_slice(), &ref_val.aux[..cfg.num_aux_heads]);
        assert_eq!(out_priors, ref_priors);

        unsafe {
            cortex_nn_free(handle);
            cortex_nn_free(core::ptr::null_mut());
        }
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

        // Also test odd goal_dim + d_model=128 (exercises 2x K-unrolled GEMV remainder, fused LN+GELU+pool, and FiLM).
        let odd_schema = FeatureSchema::new("odd_simd", 25, 17, 9);
        let odd_cfg = ModelConfig {
            entity_dim: odd_schema.entity_dim,
            action_dim: odd_schema.action_dim,
            goal_dim: odd_schema.goal_dim,
            d_model: 128,
            num_heads: 4,
            num_experts: 4,
            value_bins: 51,
            num_aux_heads: 6,
            schema_hash: odd_schema.schema_hash,
        };
        let odd_simd = CpuNet::deterministic_init(odd_cfg, 5678).expect("odd init");
        let odd_ref = odd_simd.clone().with_tier(SimdTier::Scalar);
        let o_ent: Vec<f32> = (0..5 * odd_cfg.entity_dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        let o_mask = vec![1.0, 1.0, 0.0, 1.0, 1.0];
        let o_goal: Vec<f32> = (0..odd_cfg.goal_dim).map(|_| rng.next_f32() - 0.5).collect();
        let mut os_simd = CpuScratch::for_config(&odd_cfg, 5);
        let mut os_ref = CpuScratch::for_config(&odd_cfg, 5);
        let ov_s = odd_simd.eval_state_raw(&o_ent, &o_mask, &o_goal, &mut os_simd);
        let ov_r = odd_ref.eval_state_raw(&o_ent, &o_mask, &o_goal, &mut os_ref);
        assert!(
            (ov_s.value_unit - ov_r.value_unit).abs() < 1e-4,
            "odd d=128 value drift: {} vs {}",
            ov_s.value_unit,
            ov_r.value_unit
        );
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

    #[cfg(feature = "gpu-cuda")]
    #[test]
    fn cuda_model_matches_cpu_net_ema_and_backprops() {
        use burn::backend::{Autodiff, Cuda, cuda::CudaDevice};
        use burn::tensor::{Tensor, TensorData};
        use std::time::Instant;

        type B = Autodiff<Cuda<f32>>;
        let device = CudaDevice::default();
        let cfg = test_config();

        let model = EntitySetSoftMoE::<B>::new(cfg, &device);
        let cpu = model.to_cpu_net();

        let mut rng = SplitMix64::new(5070);
        let n_ent = 6usize;
        let n_act = 8usize;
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
        let goal_t =
            Tensor::<B, 2>::from_data(TensorData::new(goal.clone(), [1, cfg.goal_dim]), &device);
        let act_t = Tensor::<B, 3>::from_data(
            TensorData::new(actions, [1, n_act, cfg.action_dim]),
            &device,
        );

        // 1. Forward parity on real CUDA device vs CpuNet.
        let out = model.forward(ent_t, mask_t, Some(goal_t), act_t);
        let gpu_val_logits = out.value.value_logits.into_data().to_vec::<f32>().unwrap();
        let gpu_val = hl_gauss_expectation(&gpu_val_logits);
        assert!(
            (gpu_val - cpu_val.value_unit).abs() < 1e-3,
            "CUDA vs CpuNet value drift: {gpu_val} vs {}",
            cpu_val.value_unit
        );
        let gpu_pri = out.prior_logits.into_data().to_vec::<f32>().unwrap();
        for i in 0..n_act {
            assert!(
                (gpu_pri[i] - cpu_pri[i]).abs() < 1e-3,
                "CUDA vs CpuNet prior[{i}] drift: {} vs {}",
                gpu_pri[i],
                cpu_pri[i]
            );
        }

        // 2. On-device GpuEma update + export back to CpuNet.
        let mut ema = GpuEma::new(model.clone());
        ema.update(&model, 0.995);
        assert_eq!(ema.steps(), 1);
        let ema_cpu = ema.to_cpu_net();
        assert_eq!(ema_cpu.param_count(), cpu.param_count());

        // 3. Multitask + L_rank backward pass on real CUDA device.
        let pair_ent: Vec<f32> = entities.iter().chain(entities.iter()).copied().collect();
        let pair_mask: Vec<f32> = mask.iter().chain(mask.iter()).copied().collect();
        let pair_goal: Vec<f32> = goal.iter().chain(goal.iter()).copied().collect();
        let rk = compute_ranking_loss(
            &model,
            Tensor::from_data(TensorData::new(pair_ent, [2, n_ent, cfg.entity_dim]), &device),
            Tensor::from_data(TensorData::new(pair_mask, [2, n_ent]), &device),
            Some(Tensor::from_data(
                TensorData::new(pair_goal, [2, cfg.goal_dim]),
                &device,
            )),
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

        // 4. Short warmed-up B=512 (d_model=128, N=16, A=32) forward+backward CUDA throughput check.
        let bench_cfg = legacy_ppnn_v3_config();
        let bench_model = EntitySetSoftMoE::<B>::new(bench_cfg, &device);
        let bs = 512usize;
        let bn = 16usize;
        let ba = 32usize;
        let b_ent = Tensor::<B, 3>::from_data(
            TensorData::new(vec![0.1f32; bs * bn * bench_cfg.entity_dim], [bs, bn, bench_cfg.entity_dim]),
            &device,
        );
        let b_mask = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; bs * bn], [bs, bn]), &device);
        let b_goal = Tensor::<B, 2>::from_data(
            TensorData::new(vec![0.5f32; bs * bench_cfg.goal_dim], [bs, bench_cfg.goal_dim]),
            &device,
        );
        let b_act = Tensor::<B, 3>::from_data(
            TensorData::new(vec![0.1f32; bs * ba * bench_cfg.action_dim], [bs, ba, bench_cfg.action_dim]),
            &device,
        );
        let b_amask = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; bs * ba], [bs, ba]), &device);
        let b_tprobs = Tensor::<B, 2>::from_data(
            TensorData::new(vec![1.0 / ba as f32; bs * ba], [bs, ba]),
            &device,
        );
        let b_pmask = Tensor::<B, 2>::from_data(TensorData::new(vec![1.0f32; bs], [bs, 1]), &device);
        let hl = hl_gauss_target(0.25, bench_cfg.value_bins);
        let mut b_hl_flat = Vec::with_capacity(bs * bench_cfg.value_bins);
        for _ in 0..bs {
            b_hl_flat.extend_from_slice(&hl);
        }
        let b_hl = Tensor::<B, 2>::from_data(
            TensorData::new(b_hl_flat, [bs, bench_cfg.value_bins]),
            &device,
        );

        // Warmup CubeCL autotune.
        for _ in 0..3 {
            let o = bench_model.forward(b_ent.clone(), b_mask.clone(), Some(b_goal.clone()), b_act.clone());
            let l = compute_multitask_losses(
                &o,
                b_amask.clone(),
                b_tprobs.clone(),
                b_pmask.clone(),
                b_hl.clone(),
                None,
                None,
                [1.2, 1.0, 1.0],
                0.05,
            );
            let _ = l.total.clone().into_data().to_vec::<f32>().unwrap();
            let _g = l.total.backward();
        }

        let steps = 5usize;
        let t0 = Instant::now();
        let mut last_loss = None;
        for _ in 0..steps {
            let o = bench_model.forward(b_ent.clone(), b_mask.clone(), Some(b_goal.clone()), b_act.clone());
            let l = compute_multitask_losses(
                &o,
                b_amask.clone(),
                b_tprobs.clone(),
                b_pmask.clone(),
                b_hl.clone(),
                None,
                None,
                [1.2, 1.0, 1.0],
                0.05,
            );
            let _g = l.total.backward();
            last_loss = Some(l.total);
        }
        // Single device sync after all timed steps (zero per-step PCIe stall).
        let v = last_loss.unwrap().into_data().to_vec::<f32>().unwrap()[0];
        assert!(v.is_finite());
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_per_step = elapsed_ms / steps as f64;
        let samples_per_s = (bs as f64) * 1000.0 / ms_per_step;
        eprintln!(
            "[CUDA B={bs} N={bn} A={ba} params={}] {ms_per_step:.2} ms/step | {samples_per_s:.0} samples/s",
            bench_cfg.param_count()
        );
    }
}
